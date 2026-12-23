// src/core/kv_coordinator_wait_test.cpp - the KV tier's bounded wait for a store operation.
//
// A store that never answers (a wedged disk, a wedged network store) must fail the request instead of hanging it:
// `KvTierCoordinator::wait` used to wait on the coordinator's condition variable with no deadline, so a store that
// stopped answering hung the caller forever.  The fault injection is a store whose `get` blocks until the test
// releases it: no device, no wedge, just a store that does not answer.
//
// The success path is checked too: a store that answers still completes the operation, and it completes promptly.
//
// This test is HOST SAFE.  It is registered as the CTest target kv_coordinator_wait_test (CMakeLists.txt) and can
// also be built and run directly with:
//
//   c++ -std=c++20 -Iinclude src/core/kv_coordinator_wait_test.cpp src/core/kv_coordinator.cpp \
//       src/core/kv_tier_session.cpp src/core/kv_file_store.cpp src/core/kv_tier_hooks.cpp \
//       src/core/kv_read_batch.cpp -o build/kv_coordinator_wait_test && build/kv_coordinator_wait_test
#include "strata/core/kv_coordinator.hpp"
#include "strata/core/kv_read_batch.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

/// A store whose reads answer only when the test says so: the fault injection for "the store never answers".
class SilentStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey& key) const override { return memory.contains(key); }
    bool get(const KvBlockRequest& request, std::string& error) override {
        ++gets;
        while (silent.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return memory.get(request, error);
    }
    bool put(const KvBlockPut& put_request, std::string& error) override { return memory.put(put_request, error); }
    bool invalidate(const KvBlockKey& key, std::string& error) override { return memory.invalidate(key, error); }
    void silence() { silent.store(true, std::memory_order_release); }
    void answer() { silent.store(false, std::memory_order_release); }
    uint64_t read_count() const { return gets.load(std::memory_order_acquire); }

private:
    KvMemoryStore memory;
    std::atomic<bool> silent{false};
    std::atomic<uint64_t> gets{0};
};

KvTierCoordinator::Options options() {
    KvTierCoordinator::Options o;
    o.l1_groups = 1;
    o.geometry_id = 0x3333;
    o.format_id = 0x4444;
    o.blocks_per_group = 4;   // a small group, so the test does not need 32 blocks
    o.block_bytes = 64;
    o.runs = {KvBlockRun{32}, KvBlockRun{32}};
    o.async_io = true;
    o.async_workers = 1;
    return o;
}

/// Write one group of four blocks into the coordinator and flush it to the store.
bool fill_group(KvTierCoordinator& c, int32_t layer, int32_t group, uint8_t value, std::string& error) {
    std::vector<uint8_t> block(64, 0);
    for (int32_t i = 0; i < 4; ++i) {
        std::memset(block.data(), value + (uint8_t) i, block.size());
        const int32_t block_index = group * 4 + i;
        if (!c.append(layer, block_index, error)) return false;
        if (!c.write_block(layer, block_index, block.data(), block.size(), error)) return false;
        if (!c.complete(layer, block_index, error)) return false;
    }
    return true;
}

}  // namespace

int main() {
    // A short deadline, so the test does not wait the production default.
    set_env("STRATA_IO_TIMEOUT_MS", "400");

    // 1. The bounded wait: the store stops answering, so the operation never finishes.  The wait must come back
    //    with an error inside its deadline instead of waiting forever.
    {
        SilentStore store;
        KvTierCoordinator c({41, 0, 0}, options(), &store);
        std::string error;
        if (!fill_group(c, 0, 0, 0xa0, error)) { std::printf("fill failed: %s\n", error.c_str()); return 110; }
        if (!c.flush(error)) { std::printf("flush failed: %s\n", error.c_str()); return 111; }
        if (!fill_group(c, 0, 1, 0xb0, error)) { std::printf("fill failed: %s\n", error.c_str()); return 112; }
        if (!c.flush(error)) { std::printf("flush failed: %s\n", error.c_str()); return 113; }
        std::vector<uint8_t> second(64, 0);
        if (!c.read_block(0, 4, second.data(), second.size(), error)) {   // evicts group 0 from the one-slot L1
            std::printf("read_block failed: %s\n", error.c_str());
            return 114;
        }

        store.silence();
        KvReadBatch batch(0, KvReadKind::kForeground);
        if (!batch.add(0, 0, -1)) return 115;
        if (!c.submit_read(batch, error)) { std::printf("submit failed: %s\n", error.c_str()); return 116; }
        const uint64_t operation = batch.items().front().operation;

        const int64_t t0 = now_ms();
        const bool ok = c.wait(operation, error);
        const int64_t dt = now_ms() - t0;
        if (ok) { std::printf("the wait reported success for a store that never answered\n"); return 117; }
        if (dt < 300) { std::printf("the wait gave up after %lld ms, before its deadline\n", (long long)dt); return 118; }
        if (dt > 10000) { std::printf("the wait took %lld ms, past its deadline\n", (long long)dt); return 119; }
        if (error.find("did not finish within") == std::string::npos) {
            std::printf("the wait failed with the wrong message: %s\n", error.c_str());
            return 120;
        }
        std::printf("kv_coordinator_wait: the silent store ended the wait after %lld ms: %s\n", (long long)dt, error.c_str());

        store.answer();   // the store answers again, so the worker and the coordinator can shut down
    }

    // 2. The success path: a store that answers still completes the operation, and it completes promptly.
    {
        SilentStore store;
        KvTierCoordinator c({42, 0, 0}, options(), &store);
        std::string error;
        if (!fill_group(c, 0, 0, 0xc0, error)) { std::printf("fill failed: %s\n", error.c_str()); return 130; }
        if (!c.flush(error)) { std::printf("flush failed: %s\n", error.c_str()); return 131; }
        if (!fill_group(c, 0, 1, 0xd0, error)) { std::printf("fill failed: %s\n", error.c_str()); return 132; }
        if (!c.flush(error)) { std::printf("flush failed: %s\n", error.c_str()); return 133; }
        std::vector<uint8_t> second(64, 0);
        if (!c.read_block(0, 4, second.data(), second.size(), error)) return 134;

        KvReadBatch batch(0, KvReadKind::kForeground);
        if (!batch.add(0, 0, -1)) return 135;
        if (!c.submit_read(batch, error)) { std::printf("submit failed: %s\n", error.c_str()); return 136; }
        const uint64_t operation = batch.items().front().operation;
        const int64_t t0 = now_ms();
        if (!c.wait(operation, error)) { std::printf("the wait failed: %s\n", error.c_str()); return 137; }
        const int64_t dt = now_ms() - t0;
        if (dt > 10000) { std::printf("the wait took %lld ms for a store that answered\n", (long long)dt); return 138; }
        if (store.read_count() == 0) { std::printf("the operation never reached the store\n"); return 139; }
        std::printf("kv_coordinator_wait: the answering store completed the wait in %lld ms\n", (long long)dt);
    }

    return 0;
}
