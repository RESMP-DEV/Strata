// src/core/kv_async_io_test.cpp - the opt-in Phase C background-read and background-publication contracts.
#include "strata/core/kv_coordinator.hpp"
#include "strata/core/kv_read_batch.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

namespace {

KvTierCoordinator::Options options(int32_t groups = 2) {
    KvTierCoordinator::Options o;
    o.l1_groups = groups;
    o.geometry_id = 0x1111;
    o.format_id = 0x2222;
    o.blocks_per_group = 4;
    o.block_bytes = 64;
    o.runs = {KvBlockRun{32}, KvBlockRun{32}};
    o.async_io = true;
    o.async_workers = 1;
    return o;
}

bool fill_group(KvTierCoordinator& c, int32_t layer, int32_t group, uint8_t value, std::string& error) {
    std::vector<uint8_t> block(64, value);
    for (int32_t i = 0; i < 4; ++i) {
        const int32_t block_index = group * 4 + i;
        if (!c.append(layer, block_index, error)) return false;
        if (!c.write_block(layer, block_index, block.data(), block.size(), error)) return false;
        if (!c.complete(layer, block_index, error)) return false;
    }
    return true;
}

/// A store whose first get stays inside the transport until the test releases it. This gives deterministic
/// queued/running states without sleeps or a simulated completion.
class GatedStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey& key) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return groups_.find(key.group) != groups_.end();
    }

    bool get(const KvBlockRequest& request, std::string& error) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++started_;
        }
        started_changed_.notify_all();
        {
            // Poll this test transport gate: the coordinator does not own or wait on this lock while the
            // store call runs. With one worker, a second read cannot start while this first read is gated.
            while (!released_) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = groups_.find(request.key.group);
            if (it == groups_.end() || it->second.size() != request.bytes) {
                error = "gated store: the group is absent";
                return false;
            }
            std::memcpy(request.dst, it->second.data(), it->second.size());
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ++reads_;
        return true;
    }

    bool put(const KvBlockPut& put_request, std::string& error) override {
        (void) error;
        std::lock_guard<std::mutex> lock(mutex_);
        groups_[put_request.key.group].assign(
            static_cast<const uint8_t*>(put_request.src),
            static_cast<const uint8_t*>(put_request.src) + put_request.bytes);
        ++writes_;
        return true;
    }

    bool invalidate(const KvBlockKey& key, std::string& error) override {
        (void) error;
        std::lock_guard<std::mutex> lock(mutex_);
        return groups_.erase(key.group) == 1;
    }

    void release_gets() { released_.store(true); }

    bool wait_started(size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return started_changed_.wait_for(lock, std::chrono::seconds(2), [&] { return started_ >= count; });
    }

    uint64_t reads() {
        std::lock_guard<std::mutex> lock(mutex_);
        return reads_;
    }

    uint64_t writes() {
        std::lock_guard<std::mutex> lock(mutex_);
        return writes_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable started_changed_;
    std::map<int32_t, std::vector<uint8_t>> groups_;
    size_t started_ = 0;
    std::atomic<bool> released_{false};
    uint64_t reads_ = 0;
    uint64_t writes_ = 0;
};

/// The read result depends on the group: one succeeds and one is refused, in the same foreground batch.
class MixedStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey& key) const override { return key.group == good_group; }
    bool get(const KvBlockRequest& request, std::string& error) override {
        ++reads;
        if (request.key.group != good_group) {
            error = "mixed store: the injected read failed";
            return false;
        }
        std::memset(request.dst, 0x61, (size_t) request.bytes);
        return true;
    }
    bool put(const KvBlockPut& put_request, std::string& error) override {
        (void) put_request;
        error = "mixed store: no puts are expected";
        return false;
    }
    bool invalidate(const KvBlockKey& key, std::string& error) override {
        (void) key;
        error = "mixed store: no invalidations are expected";
        return false;
    }
    int32_t good_group = 1;
    uint64_t reads = 0;
};

class ReadFailureStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey&) const override { return false; }
    bool get(const KvBlockRequest&, std::string& error) override {
        ++reads;
        error = "failure store: the read failed";
        return false;
    }
    bool put(const KvBlockPut&, std::string& error) override {
        error = "failure store: the put failed";
        return false;
    }
    bool invalidate(const KvBlockKey&, std::string& error) override {
        error = "failure store: the invalidate failed";
        return false;
    }
    uint64_t reads = 0;
};

class PutFailureStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey&) const override { return false; }
    bool get(const KvBlockRequest&, std::string& error) override {
        error = "put-failure store: no reads are expected";
        return false;
    }
    bool put(const KvBlockPut&, std::string& error) override {
        error = "put-failure store: the publication failed";
        return false;
    }
    bool invalidate(const KvBlockKey&, std::string& error) override {
        error = "put-failure store: nothing to invalidate";
        return false;
    }
};

}  // namespace

int main() {
    // 1. A group with an in-flight background read is not ready and cannot be consumed. After the explicit
    //    wait, it is ready and its bytes are the store's bytes.
    {
        GatedStore store;
        KvTierCoordinator c({1, 0, 0}, options(), &store);
        std::vector<uint8_t> payload(256, 0x31);
        KvBlockKey key;
        key.session_id = 1;
        key.geometry_id = 0x1111;
        key.format_id = 0x2222;
        key.layer = 0;
        key.group = 0;
        KvBlockPut put;
        put.key = key;
        put.src = payload.data();
        put.bytes = payload.size();
        std::string error;
        if (!store.put(put, error)) return 1;

        KvReadBatch batch(0, KvReadKind::kForeground);
        if (!batch.add(0, 0, -1)) return 2;
        if (!c.submit_read(batch, error)) return 3;
        if (!store.wait_started(1)) return 4;
        if (c.group_ready(0, 0)) return 5;
        std::vector<uint8_t> block(64, 0);
        if (c.read_block(0, 0, block.data(), block.size(), error)) return 6;

        store.release_gets();
        if (!c.wait_read(batch, error)) return 7;
        if (!c.group_ready(0, 0)) return 8;
        if (!c.read_block(0, 0, block.data(), block.size(), error)) return 9;
        if (block[0] != 0x31) return 10;
        if (c.pending_operations() != 0) return 11;
    }

    // 2. A duplicate group in one batch is one operation and one store read.
    {
        GatedStore store;
        KvTierCoordinator c({2, 0, 0}, options(), &store);
        std::vector<uint8_t> payload(256, 0x32);
        KvBlockKey key;
        key.session_id = 2;
        key.geometry_id = 0x1111;
        key.format_id = 0x2222;
        key.layer = 0;
        key.group = 4;
        KvBlockPut put;
        put.key = key;
        put.src = payload.data();
        put.bytes = payload.size();
        std::string error;
        if (!store.put(put, error)) return 20;

        KvReadBatch batch(0, KvReadKind::kForeground);
        if (!batch.add(0, 4, -1) || !batch.add(0, 4, -1)) return 21;
        if (!c.submit_read(batch, error)) return 22;
        // The batch DEDUPLICATES the repeated group, so it holds one item and the store is asked once. The
        // item's explicit completion is the background read's identity.
        if (batch.size() != 1 || batch.requested() != 2) return 23;
        if (batch.items()[0].operation == 0) return 24;
        store.release_gets();
        if (!c.wait_read(batch, error)) return 25;
        if (store.reads() != 1) return 26;
        if (!c.group_ready(0, 4)) return 27;
    }

    // 3. A queued read can be canceled. It never exposes bytes and never consumes the second slot.
    {
        GatedStore store;
        KvTierCoordinator c({3, 0, 0}, options(), &store);
        std::vector<uint8_t> payload(256, 0x33);
        std::string error;
        for (const int32_t group : {0, 1}) {
            KvBlockKey key;
            key.session_id = 3;
            key.geometry_id = 0x1111;
            key.format_id = 0x2222;
            key.layer = 0;
            key.group = group;
            KvBlockPut put;
            put.key = key;
            put.src = payload.data();
            put.bytes = payload.size();
            if (!store.put(put, error)) return 30;
        }

        KvReadBatch first(0, KvReadKind::kForeground);
        KvReadBatch second(0, KvReadKind::kPrefetch);
        if (!first.add(0, 0, -1) || !second.add(0, 1, -1)) return 31;
        if (!c.submit_read(first, error)) return 32;
        if (!store.wait_started(1)) return 33;
        if (!c.submit_read(second, error)) return 34;
        if (!c.cancel(second.items()[0].operation, error)) return 35;
        store.release_gets();
        if (!c.wait_read(first, error)) return 36;
        if (c.wait_read(second, error)) return 37;
        KvAsyncCompletion state;
        if (!c.completion(second.items()[0].operation, state)) return 39;
        if (state.state != KvAsyncState::kCanceled) return 40;
        if (c.group_ready(0, 1)) return 41;
        if (c.counters().async_cancellations != 1) return 42;
    }

    // 4. A failed read is an explicit refusal: no bytes, no hit, and the slot is released.
    {
        ReadFailureStore store;
        KvTierCoordinator c({4, 0, 0}, options(), &store);
        KvReadBatch batch(0, KvReadKind::kForeground);
        std::string error;
        if (!batch.add(0, 2, -1)) return 50;
        if (!c.submit_read(batch, error)) return 51;
        if (c.wait_read(batch, error)) return 52;
        if (error.find("read failed") == std::string::npos) return 53;
        if (c.group_ready(0, 2)) return 54;
        if (c.slot_of(0, 2) >= 0) return 55;
        if (c.counters().l2_read_failures != 1 || c.counters().async_read_failures != 1) return 56;
    }

    // 5. A partial foreground completion consumes both operations, keeps the good group ready, and refuses the
    //    bad group. Waiting for the first failure does not strand the second read.
    {
        MixedStore store;
        store.good_group = 1;
        KvTierCoordinator c({5, 0, 0}, options(), &store);
        KvReadBatch batch(0, KvReadKind::kForeground);
        std::string error;
        if (!batch.add(0, 1, -1) || !batch.add(0, 0, -1)) return 60;
        if (!c.submit_read(batch, error)) return 61;
        if (c.wait_read(batch, error)) return 62;
        if (store.reads != 2) return 63;
        if (!c.group_ready(0, 1)) return 64;
        if (c.group_ready(0, 0)) return 65;
        // read_block takes a BLOCK index, and a group is 4 blocks here, so group 1 is blocks 4..7. Reading
        // block 1 would read the FAILED group, which is exactly what must not be readable.
        std::vector<uint8_t> block(64, 0);
        if (!c.read_block(0, 4, block.data(), block.size(), error)) return 66;
        if (block[0] != 0x61) return 67;
        if (c.pending_operations() != 0) return 68;
    }

    // 6. Background publication is explicit: completion succeeds only after the store has the owned snapshot,
    //    and a duplicate publication of the same immutable group is refused.
    {
        GatedStore store;
        KvTierCoordinator c({6, 0, 0}, options(), &store);
        std::string error;
        if (!fill_group(c, 0, 3, 0x36, error)) return 70;
        const uint64_t publication = c.last_publication();
        if (publication == 0) return 71;
        if (!c.wait_publication(publication, error)) return 72;
        if (store.reads() != 0 || c.counters().async_writes_completed != 1) return 73;
        if (!c.group_ready(0, 3)) return 74;

        // The group is IMMUTABLE and already published: writing its blocks again and completing the group a
        // second time must be refused, so the store never holds two different payloads under one key.
        std::vector<uint8_t> changed(64, 0x99);
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t block_index = 12 + i;
            if (!c.append(0, block_index, error)) return 75;
            if (!c.write_block(0, block_index, changed.data(), changed.size(), error)) return 76;
            const bool completed = c.complete(0, block_index, error);
            if (i < 3) {
                if (!completed) return 79;   // the group is not whole yet, so nothing is published
                continue;
            }
            if (completed) return 77;
            if (error.find("already published") == std::string::npos) return 78;
        }
    }

    // 7. A failed publication is explicit and does not increment published groups.
    {
        PutFailureStore store;
        KvTierCoordinator c({7, 0, 0}, options(), &store);
        std::string error;
        if (!fill_group(c, 0, 0, 0x37, error)) return 80;
        // A failed publication is an explicit refusal: the wait FAILS and names the store's reason, and the
        // group is not in the store.
        const uint64_t failed_publication = c.last_publication();
        if (failed_publication == 0) return 81;
        if (c.wait_publication(failed_publication, error)) return 81;
        if (error.find("publication failed") == std::string::npos) return 82;
        if (c.counters().published_groups != 0 || c.counters().async_write_failures != 1) return 83;
    }

    // 8. The default remains synchronous: a complete is durable before it returns and submit is refused.
    {
        GatedStore store;
        KvTierCoordinator::Options o = options();
        o.async_io = false;
        KvTierCoordinator c({8, 0, 0}, o, &store);
        std::string error;
        if (!fill_group(c, 0, 0, 0x38, error)) return 90;
        if (store.reads() != 0 || store.writes() != 1) return 91;
        KvReadBatch batch(0, KvReadKind::kForeground);
        if (!batch.add(0, 0, -1)) return 92;
        if (c.submit_read(batch, error)) return 93;
        if (!c.read(0, 0, error)) return 94;
    }

    std::puts("kv async I/O: OK");
    return 0;
}
