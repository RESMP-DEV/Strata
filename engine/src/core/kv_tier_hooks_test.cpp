// src/core/kv_tier_hooks_test.cpp - the cold tier's cold-miss fallback and the stable session identity.
//
// The prompt path writes K/V outside the tier hooks, so the first decode resolve names a group the store never
// saw. That group is ABSENT, and an absent group is a cold MISS, not a failure: the resolve must continue,
// leave the engine's own pinned host copy alone, and count the miss. A checksum mismatch and an I/O error stay
// fatal, because those are groups the store HAS and cannot serve.
//
// The session identity must also be stable across processes: the id is part of the store's identity, so a random
// id made every process a different session, and the file store rewrote its own bytes instead of reusing them.
//
// This test is HOST SAFE. It uses the tier's own header-only layout functions and plain host buffers, so it needs
// no GPU, no CUDA runtime, and no model.
//
// The test is registered as the CTest target kv_tier_hooks_test (CMakeLists.txt) and runs in
// scripts/check_kv_coordinator.py. It can also be built and run directly with:
//
//   c++ -std=c++20 -Iinclude src/core/kv_tier_hooks_test.cpp src/core/kv_coordinator.cpp \
//       src/core/kv_tier_session.cpp src/core/kv_file_store.cpp src/core/kv_tier_hooks.cpp \
//       src/core/kv_read_batch.cpp -o build/kv_tier_hooks_test && build/kv_tier_hooks_test
#include "strata/core/kv_tier_hooks.hpp"
#include "strata/core/kv_tier_session.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace strata::core;

namespace {

/// The byte offset of the header's payload_offset field. The header is written by the store; the test reads the
/// field it needs instead of transcribing the whole layout. The layout is: magic 8, version 4, header_size 4,
/// session_id 8, layer 4, geometry_id 8, format_id 8, blocks_per_group 8, block_bytes 8, group_bytes 8,
/// run_count 8, max_groups 8, groups 8, entries_offset 8, payload_offset 8.
constexpr size_t kPayloadOffsetField = 8 + 4 + 4 + 8 + 4 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8;

/// The layer's geometry, taken from the engine's own layout functions so the test follows the code.
struct Layer {
    ModelGeometry geometry;
    QsaState state;
    std::vector<uint16_t> k_pool;
    std::vector<uint16_t> v_pool;
    uint64_t run_bytes = 0;
    uint64_t block_bytes = 0;
    int64_t blocks = 0;

    void build(int64_t max_cells) {
        geometry = ModelGeometry();
        state = QsaState();
        state.kv_mode = 1;   // streamed: the authoritative K/V lives in the host copy
        state.max_cells = max_cells;
        const auto shapes = qsa_shapes(geometry);
        if (qsa_kv_format(state) != strata::kernels::kKvF16) {
            std::printf("the test expects the fp16 K/V format\n");
            std::exit(70);
        }
        const uint64_t rows = (uint64_t) (shapes.n_head_kv * shapes.page_size);
        run_bytes = rows * (uint64_t) shapes.head_dim * 2;
        block_bytes = run_bytes * 2;   // the K run and the V run
        blocks = (max_cells + shapes.idx_block - 1) / shapes.idx_block;
        k_pool.assign((size_t) (blocks * run_bytes / 2), 0x1111);
        v_pool.assign((size_t) (blocks * run_bytes / 2), 0x2222);
        state.host.k_pool = k_pool.data();
        state.host.v_pool = v_pool.data();
    }
};

/// The counters of the session's coordinator for one layer. The session's own aggregate lives in
/// kv_tier_session.cpp, which is outside this change's owned paths, so the test reads the coordinator's.
KvTierCounters counters(int32_t layer) {
    KvTierCoordinator* coordinator = KvTierSession::coordinator(layer);
    if (coordinator == nullptr) {
        std::printf("the layer %d has no coordinator\n", layer);
        std::exit(71);
    }
    return coordinator->counters();
}

/// Append a whole group of blocks with a recognizable payload, so the group is published to the store. The
/// group's size is the coordinator's own, so the helper follows the geometry it is given.
bool publish_group(KvTierCoordinator& coordinator, int32_t layer, int32_t group, uint64_t block_bytes,
                   uint8_t value, std::string& error) {
    std::vector<uint8_t> block((size_t) block_bytes, value);
    const int32_t first = group * coordinator.blocks_per_group();
    for (int32_t i = 0; i < coordinator.blocks_per_group(); ++i) {
        const int32_t block_index = first + i;
        if (!coordinator.append(layer, block_index, error)) return false;
        if (!coordinator.write_block(layer, block_index, block.data(), block.size(), error)) return false;
        if (!coordinator.complete(layer, block_index, error)) return false;
    }
    return true;
}

/// Corrupt the payload of group 0 on disk, leaving the valid marker set: the store holds the group and cannot
/// serve it, which is a checksum failure and NOT an absent group.
bool corrupt_payload_on_disk(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "r+b");
    if (file == nullptr) return false;
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t) size, 0);
    if (std::fread(bytes.data(), 1, bytes.size(), file) != bytes.size()) {
        std::fclose(file);
        return false;
    }
    uint64_t payload_offset = 0;
    std::memcpy(&payload_offset, bytes.data() + kPayloadOffsetField, 8);
    if (payload_offset == 0 || payload_offset + 16 > bytes.size()) {
        std::fclose(file);
        return false;
    }
    bytes[(size_t) payload_offset + 5] ^= 0xff;
    std::fseek(file, 0, SEEK_SET);
    const bool written = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    std::fclose(file);
    return written;
}

/// 1. The session identity is a function of the stable tuple, and it is never zero.
int test_stable_session_id() {
    const std::string path = "/tmp/strata-kv-tier-hooks-test";
    const uint64_t a = kv_tier_session_id(path, 2, 256, 24, 4096, 0);
    const uint64_t b = kv_tier_session_id(path, 2, 256, 24, 4096, 0);
    if (a != b) return 1;                                  // the same tuple gives the same id
    if (a == 0) return 2;                                  // the id is never the "no session" identity
    if (kv_tier_session_id(path + "/other", 2, 256, 24, 4096, 0) == a) return 3;   // the store path is part of it
    if (kv_tier_session_id(path, 4, 256, 24, 4096, 0) == a) return 4;             // the K/V head count is part of it
    if (kv_tier_session_id(path, 2, 128, 24, 4096, 0) == a) return 5;             // the head width is part of it
    if (kv_tier_session_id(path, 2, 256, 32, 4096, 0) == a) return 6;             // the head count is part of it
    if (kv_tier_session_id(path, 2, 256, 24, 8192, 0) == a) return 7;             // the context is part of it
    if (kv_tier_session_id(path, 2, 256, 24, 4096, 3) == a) return 8;             // the K/V format is part of it
    return 0;
}

/// 2. The coordinator tells an ABSENT group from a REFUSED one.
int test_absent_versus_refused() {
    KvTierCoordinator::Options options;
    options.l1_groups = 1;
    options.geometry_id = 0x1111;
    options.format_id = 0x2222;
    options.blocks_per_group = 4;
    options.block_bytes = 64;
    options.runs = {KvBlockRun{32}, KvBlockRun{32}};

    // An empty store: the group was never published, so the read finds nothing to read.
    {
        KvMemoryStore store;
        KvTierCoordinator coordinator({21, 0, 0}, options, &store);
        std::string error;
        const KvReadOutcome outcome = coordinator.read_group(0, 0, error);
        if (outcome != KvReadOutcome::kAbsent) return 10;
        if (coordinator.counters().l2_cold_misses != 1) return 11;
        if (coordinator.counters().l2_read_failures != 0) return 12;   // a miss is not a refusal
        if (coordinator.counters().l2_reads != 1) return 13;           // the read really was issued
        if (coordinator.counters().checksum_errors != 0) return 14;
        if (coordinator.tier_of(0, 0) != KvTier::kNone) return 15;    // the group is nowhere
        if (coordinator.read(0, 0, error)) return 16;                 // the plain flag still says "not ready"
    }

    // A corrupted group: the store HAS it and cannot serve it, which stays fatal.
    {
        KvMemoryStore store;
        KvTierCoordinator coordinator({22, 0, 0}, options, &store);
        std::string error;
        if (!publish_group(coordinator, 0, 0, 64, 0x40, error)) return 20;
        KvBlockKey key;
        key.session_id = 22;
        key.geometry_id = 0x1111;
        key.format_id = 0x2222;
        key.layer = 0;
        key.group = 0;
        key.epoch = 0;
        store.corrupt(key);
        // The second group evicts the first from L1, so the next read is a COLD read of the corrupted group.
        if (!publish_group(coordinator, 0, 1, 64, 0x50, error)) return 21;
        if (coordinator.slot_of(0, 0) >= 0) return 22;
        const KvReadOutcome outcome = coordinator.read_group(0, 0, error);
        if (outcome != KvReadOutcome::kFailed) return 23;
        if (coordinator.counters().l2_read_failures != 1) return 24;
        if (coordinator.counters().checksum_errors != 1) return 25;
        if (coordinator.counters().l2_cold_misses != 0) return 26;   // a refusal is not a cold miss
    }
    return 0;
}

/// 3. The resolve hook treats an absent group as a cold miss, and a refused group as a failure.
int test_resolve_hook() {
    const std::string store_dir = "/tmp/strata-kv-tier-hooks-test";
    std::filesystem::remove_all(store_dir);

    Layer layer;
    layer.build(256);

    KvTierSessionConfig config;
    config.store_path = store_dir;
    config.session_id = kv_tier_session_id(store_dir, layer.geometry.n_head_kv, layer.geometry.head_dim,
                                           layer.geometry.n_head, layer.state.max_cells, qsa_kv_format(layer.state));
    config.layer = 0;
    config.l1_groups_per_layer = 1;
    config.geometry_id = 0xabc;
    config.format_id = 0xdef;
    config.blocks_per_group = kKvGroupBlocks;
    config.block_bytes = layer.block_bytes;
    config.max_groups = 16;
    config.runs = {KvBlockRun{layer.run_bytes}, KvBlockRun{layer.run_bytes}};

    std::string error;
    if (!KvTierSession::enable(config, error)) {
        std::printf("the cold tier could not be enabled: %s\n", error.c_str());
        return 30;
    }
    KvTierCoordinator* coordinator = KvTierSession::coordinator(0);
    if (coordinator == nullptr) return 31;

    const int32_t ids[4] = {0, 1, 2, 3};   // the first block of the first group

    // 3a. The group was never published: the resolve must CONTINUE, leave the engine's own copy alone, and
    //     count the cold miss.
    {
        const KvTierCounters before = counters(0);
        error.clear();
        const bool ok = kv_tier_resolve(0, layer.state, layer.geometry, ids, 4, error);
        if (!ok) { std::printf("the absent group failed the resolve: %s\n", error.c_str()); return 32; }
        if (!error.empty()) { std::printf("the absent group left an error: %s\n", error.c_str()); return 33; }
        const KvTierCounters after = counters(0);
        if (after.l2_cold_misses != before.l2_cold_misses + 1) return 34;
        if (after.l2_read_failures != before.l2_read_failures) return 35;   // a miss is not a refusal
        if (after.engine_host_restores != before.engine_host_restores) return 36;   // nothing was scattered
        if (layer.k_pool[0] != 0x1111 || layer.v_pool[0] != 0x2222) return 37;   // the host copy is untouched
    }

    // 3b. The published group IS scattered back into the engine's own host copy.
    {
        if (!publish_group(*coordinator, 0, 0, layer.block_bytes, 0xa5, error)) {
            std::printf("the publish failed: %s\n", error.c_str());
            return 38;
        }
        const KvTierCounters before = counters(0);
        error.clear();
        const bool ok = kv_tier_resolve(0, layer.state, layer.geometry, ids, 4, error);
        if (!ok) { std::printf("the published group failed the resolve: %s\n", error.c_str()); return 39; }
        const KvTierCounters after = counters(0);
        if (after.engine_host_restores != before.engine_host_restores + 1) return 40;
        if (layer.k_pool[0] != 0xa5a5 || layer.v_pool[0] != 0xa5a5) return 41;   // the bytes came back
    }

    // 3c. A group the store HAS but cannot serve stays fatal: the payload is corrupted on disk, and the
    //     resolve must fail instead of continuing on a group whose bytes are wrong.
    {
        if (!publish_group(*coordinator, 0, 1, layer.block_bytes, 0xb6, error)) {
            std::printf("the second publish failed: %s\n", error.c_str());
            return 42;
        }
        if (coordinator->slot_of(0, 0) >= 0) return 43;   // the first group was evicted from L1
        const std::string store_path = store_dir + "/layer-0000";
        if (!corrupt_payload_on_disk(store_path)) {
            std::printf("the payload could not be corrupted\n");
            return 44;
        }
        const KvTierCounters before = counters(0);
        error.clear();
        const bool ok = kv_tier_resolve(0, layer.state, layer.geometry, ids, 4, error);
        if (ok) { std::printf("a corrupted group was served\n"); return 45; }
        if (error.empty()) return 46;
        const KvTierCounters after = counters(0);
        if (after.l2_read_failures != before.l2_read_failures + 1) return 47;
        if (after.checksum_errors != before.checksum_errors + 1) return 48;
        if (after.l2_cold_misses != before.l2_cold_misses) return 49;   // a refusal is not a cold miss
    }

    KvTierSession::shutdown();
    std::filesystem::remove_all(store_dir);
    return 0;
}

}  // namespace

int main() {
    if (const int code = test_stable_session_id()) {
        std::printf("kv tier hooks: the stable session id failed at %d\n", code);
        return code;
    }
    if (const int code = test_absent_versus_refused()) {
        std::printf("kv tier hooks: the absent/refused distinction failed at %d\n", code);
        return code;
    }
    if (const int code = test_resolve_hook()) {
        std::printf("kv tier hooks: the resolve hook failed at %d\n", code);
        return code;
    }
    std::puts("kv tier hooks: OK");
    return 0;
}
