// include/strata/core/kv_coordinator.hpp - the disaggregated KV tier coordinator (docs/KV_DISAGGREGATION.md).
//
// One coordinator owns the KV residency graph for ONE session, stage, and batch slot. It is the only component
// allowed to move a logical block between tiers. Layer-split and batch modes need one coordinator per stage and
// slot: the same layer ordinal refers to different states in those modes, so sharing a coordinator is forbidden.
//
// This header is the engine-neutral half of the design: block identity, the store ABI, the coordinator's state
// machine, readiness, and the counters. It has no CUDA dependency, so every rule here is testable on a host.
#pragma once

#include <cstdint>
#include <functional>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::core {

class KvReadBatch;

/// One immutable group of K/V blocks. `epoch` changes on a rewind or a conversation reset; a new epoch never
/// reinterprets the bytes of an older one, so a stale key can never be served as current data.
struct KvBlockKey {
    uint64_t session_id = 0;
    uint64_t geometry_id = 0;   ///< the model's K/V geometry fingerprint
    uint64_t format_id = 0;     ///< the K/V numeric format fingerprint (fp16, int8, q4_0, K8V4)
    int32_t layer = 0;          ///< the QSA layer ordinal
    int32_t group = 0;          ///< the group index inside the layer
    uint32_t epoch = 0;

    bool operator==(const KvBlockKey& other) const {
        return session_id == other.session_id && geometry_id == other.geometry_id &&
               format_id == other.format_id && layer == other.layer && group == other.group &&
               epoch == other.epoch;
    }
};

/// The identity of a coordinator's own state: a session, a stage, and a batch slot. A layer-split stage and a
/// batch slot each get their own coordinator, so their keys never collide even for the same layer ordinal.
struct KvCoordinatorScope {
    uint64_t session_id = 0;
    int32_t stage = 0;
    int32_t slot = 0;

    bool operator==(const KvCoordinatorScope& other) const {
        return session_id == other.session_id && stage == other.stage && slot == other.slot;
    }
};

/// The stable identity of a cold-tier session.
///
/// The session id is part of the store's identity, so it decides WHICH groups a store holds: a store of another
/// session id is a different set of bytes, and the file store truncates and rewrites itself when the identity
/// does not match. A random id therefore makes every process destroy the previous one's groups, and leaves a
/// second process unable to read what the first one published.
///
/// The id is a hash of the session's STABLE tuple: the store path, the model's K/V geometry, and the K/V
/// format. Two processes that open the same store with the same geometry then agree on the id, and the store
/// survives a restart.
///
/// The hash is FNV-1a over the tuple's bytes and NOT `std::hash`: the C++ standard does not require `std::hash`
/// to be stable across processes or implementations, and an id that moved between runs would defeat the whole
/// point. The result is never zero, because zero is the "no session" identity.
inline uint64_t kv_tier_session_id(const std::string& store_path, int64_t n_head_kv, int64_t head_dim, int64_t n_head,
                                    int64_t max_context, int64_t kv_format) {
    uint64_t hash = 14695981039346656037ull;   // the FNV-1a 64-bit offset basis
    const auto mix = [&hash](uint8_t byte) {
        hash ^= byte;
        hash *= 1099511628211ull;              // the FNV-1a 64-bit prime
    };
    for (char c : store_path) mix((uint8_t) c);
    // The path's LENGTH is mixed as well, so a path can never run into the tuple's bytes.
    const uint64_t path_bytes = (uint64_t) store_path.size();
    for (int i = 0; i < 8; ++i) mix((uint8_t) (path_bytes >> (8 * i)));
    const int64_t tuple[5] = {n_head_kv, head_dim, n_head, max_context, kv_format};
    for (const int64_t value : tuple) {
        // The bytes are written little-endian, so the id does not depend on the host's byte order.
        const uint64_t bits = (uint64_t) value;
        for (int i = 0; i < 8; ++i) mix((uint8_t) (bits >> (8 * i)));
    }
    return hash == 0 ? 1ull : hash;
}

/// The number of blocks in one immutable group. A group is the unit of a store transfer: it is written whole and
/// its valid marker is committed only after the entire payload.
inline constexpr int32_t kKvGroupBlocks = 32;

/// The checksum over a group's payload, in layout order.
///
/// There is exactly ONE checksum function for the KV tiers, and every writer
/// and every reader uses it.  A writer that hashed the bytes differently from
/// the reader that verifies them refuses every group it published, and a cold
/// read can never succeed: the defect is invisible until a group is read back
/// from a store, which is exactly what the hardware gate does.
inline uint64_t kv_payload_checksum(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t crc = 0xffffffffffffffffull;
    for (size_t i = 0; i < bytes; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0x82f63b7833eba0aeULL & (0ULL - (crc & 1ULL)));
        }
    }
    return ~crc;
}

/// The bytes of one K/V block for a format, as the runs that make it up, in layout order. The coordinator never
/// interprets the payload; only the store and the engine do.
struct KvBlockRun {
    uint64_t bytes = 0;
};

/// The geometry a coordinator manages: the block granularity, the group size, and the format's run layout.
struct KvTierGeometry {
    uint64_t geometry_id = 0;
    uint64_t format_id = 0;
    int32_t blocks_per_group = kKvGroupBlocks;
    uint64_t block_bytes = 0;
    std::vector<KvBlockRun> runs;   ///< the block's runs, in layout order

    bool valid() const { return geometry_id != 0 && format_id != 0 && block_bytes > 0 && !runs.empty(); }
};

/// A read of one group. The payload is opaque bytes: the store moves it, the engine interprets it.
struct KvBlockRequest {
    KvBlockKey key;
    int64_t offset = 0;      ///< the byte offset inside the group's payload
    uint64_t bytes = 0;      ///< how many bytes to read
    void* dst = nullptr;     ///< where the bytes go
    /// The checksum the payload is expected to have. A store that can verify what it received checks it; one that
    /// cannot leaves it zero and the caller verifies instead. A shared pool is a place where a group can be
    /// corrupted in transit, and a corrupted group is refused, never returned.
    uint64_t checksum = 0;
};

/// A write of one group. The whole group is submitted at once; the store commits its valid marker only after the
/// entire payload is durable.
struct KvBlockPut {
    KvBlockKey key;
    const void* src = nullptr;
    uint64_t bytes = 0;
    uint64_t checksum = 0;   ///< over the payload, in layout order
};

/// The store's ABI. `get` and `put` are request objects, not synchronous file calls: the first implementation may
/// complete them synchronously behind this ABI, but the ABI must not expose that shortcut as architecture, because
/// the target is asynchronous read batches overlapped with independent GPU work.
class KvBlockStore {
public:
    virtual ~KvBlockStore() = default;

    /// Does the store hold this key? A key from an older epoch is absent, never reinterpreted.
    virtual bool contains(const KvBlockKey& key) const = 0;

    /// Read one group. A group that is absent, whose valid marker is unset, or whose checksum does not match is a
    /// failure with an error, never a zero fill.
    virtual bool get(const KvBlockRequest& request, std::string& error) = 0;

    /// Write one group whole.
    virtual bool put(const KvBlockPut& put_request, std::string& error) = 0;

    /// Drop a key. Used on a rewind or a reset, so a stale group is never served.
    virtual bool invalidate(const KvBlockKey& key, std::string& error) = 0;
};

/// Is this store error an ABSENT group?
///
/// A group that was never written, that was invalidated, or that belongs to an older epoch is ABSENT: there is
/// nothing to read back, so the read did not fail. A checksum mismatch and an I/O error are REAL failures and
/// stay fatal. The store ABI reports a failure with a message and nothing else, so the message is what says
/// which one it was: this helper is the ONE place that decides, so no caller matches the text itself.
inline bool kv_error_is_absent_group(const std::string& error) {
    return error.find("the group is absent") != std::string::npos ||
           error.find("the object is absent") != std::string::npos;
}

/// Where a block's bytes live right now.
enum class KvTier : int {
    kNone = 0,   ///< nowhere: it must be read before use
    kL1 = 1,     ///< the coordinator's pinned host slot
    kL2 = 2,     ///< a local immutable group in the store
    kL3 = 3,     ///< a shared group in the store
};

/// The coordinator's counters. A run that claims to have used a cold tier must show reads here: identical output
/// alone cannot tell the disk path from the host path it replaced.
struct KvTierCounters {
    uint64_t l1_hits = 0;
    uint64_t l1_misses = 0;
    uint64_t l1_evictions = 0;
    uint64_t l2_reads = 0;         ///< cold reads ISSUED to the store, successful or not
    uint64_t l2_read_failures = 0; ///< cold reads the store REFUSED: a checksum mismatch, an I/O error
    uint64_t l2_cold_misses = 0;   ///< cold reads that found the group ABSENT: nothing was published, nothing failed
    uint64_t l2_write_bytes = 0;
    uint64_t l2_read_bytes = 0;
    uint64_t l3_reads = 0;
    uint64_t l3_write_bytes = 0;
    uint64_t engine_host_restores = 0;   ///< cold groups scattered back into the engine's pinned host copy
    uint64_t published_groups = 0;
    uint64_t checksum_errors = 0;
    uint64_t readiness_waits = 0;
    uint64_t async_reads_submitted = 0;
    uint64_t async_writes_submitted = 0;
    uint64_t async_cancellations = 0;
};

/// The outcome of a cold read of one group.
enum class KvReadOutcome : int {
    kReady = 0,   ///< the group is in L1 and its bytes can be read
    kAbsent = 1,  ///< the group is not in the store: a cold MISS, not a failure
    kFailed = 2,  ///< a real failure: a checksum mismatch, an I/O error, or a refused request
};

/// The explicit lifecycle of one background store operation. The store ABI has no hard cancel, so a running
/// operation may finish in the transport and then be discarded; cancellation never exposes its bytes as ready.
enum class KvAsyncState : int {
    kQueued = 0,
    kRunning = 1,
    kSucceeded = 2,
    kFailed = 3,
    kCanceled = 4,
};

/// The current explicit completion of one background operation.
struct KvAsyncCompletion {
    uint64_t operation = 0;
    KvAsyncState state = KvAsyncState::kQueued;
    std::string error;
};

/// One entry of the coordinator's L1: the pinned host slot that holds one group's bytes.
struct KvL1Slot {
    int32_t group = -1;
    int32_t layer = -1;
    uint32_t epoch = 0;
    uint64_t stamp = 0;    ///< the CLOCK reference stamp
    uint32_t pins = 0;     ///< the open tail is pinned and never evicted
};

/// The coordinator for one session, stage, and slot.
///
/// The state machine is deliberately small and explicit:
///
///   append(block)   -> the block is open in L1 (pinned while it is the tail)
///   complete(block) -> the block may be published once its group is whole
///   publish(group)  -> the group is written to the store and becomes evictable
///   read(group)     -> the group is in L1, and the caller waits for readiness
///
/// A group is only readable when it is whole. The tail group is never published and never evicted, so a partially
/// written group can never reach the resolver.
class KvTierCoordinator {
public:
    struct Options {
        int32_t layer = 0;          ///< the QSA layer this coordinator owns
        int32_t l1_groups = 0;      ///< how many groups the L1 cache holds
        uint64_t geometry_id = 0;
        uint64_t format_id = 0;
        int32_t blocks_per_group = kKvGroupBlocks;
        uint64_t block_bytes = 0;
        std::vector<KvBlockRun> runs;
        bool async_io = false;       ///< opt-in Phase C behavior; false keeps the synchronous Phase A/B path
        uint32_t async_workers = 1;  ///< one serialized store worker avoids racing an adapter
    };

    KvTierCoordinator(KvCoordinatorScope scope, Options options, KvBlockStore* store);
    ~KvTierCoordinator();

    KvTierCoordinator(const KvTierCoordinator&) = delete;
    KvTierCoordinator& operator=(const KvTierCoordinator&) = delete;

    /// The scope this coordinator owns. Two coordinators with different scopes never share state.
    const KvCoordinatorScope& scope() const { return scope_; }

    /// The layer this coordinator owns. The layers have different stores and different geometry identities, so a
    /// layer must never share a coordinator with another one.
    int32_t layer() const { return layer_; }

    /// The current epoch. A rewind or a reset advances it, so every earlier key becomes unreachable.
    uint32_t epoch() const { return epoch_; }

    /// Advance the epoch. The L1 cache is dropped and the store's keys of the old epoch are invalidated, so a
    /// rewind never reads bytes that were written before it.
    bool rewind(std::string& error);

    /// Forget everything, including the store's groups of the current epoch. This is the conversation reset.
    bool reset(std::string& error);

    /// The keys the coordinator published in the current epoch, for the tests and for a store sweep.
    std::vector<KvBlockKey> published_keys() const;

    /// Note that a block has been appended. The block stays in L1 and, while it is the open tail, it is pinned.
    bool append(int32_t layer, int32_t block, std::string& error);

    /// Write a block's bytes into the coordinator's L1 slot. The coordinator owns the L1 bytes, so the engine
    /// hands the block over and the coordinator is what serializes, checksums, and publishes it.
    bool write_block(int32_t layer, int32_t block, const void* data, uint64_t bytes, std::string& error);

    /// Is the group free of pending background I/O, so a host consumer or writer may use its bytes?
    bool group_io_ready(int32_t layer, int32_t group) const;

    /// Read a block's bytes back out of L1, for the resolve step that fills the VRAM slot.
    bool read_block(int32_t layer, int32_t block, void* dst, uint64_t bytes, std::string& error);

    /// Note that a block's last cell has been written. When every block of the group is complete, the group is
    /// serialized and submitted to the store; until then it is not readable.
    bool complete(int32_t layer, int32_t block, std::string& error);

    /// Make a group readable in L1, reading it from the store when it is not there. The call returns only when the
    /// group is ready, so the resolver never waits on a missing slot.
    ///
    /// An ABSENT group is a cold MISS, not a failure: the group was never published (the prompt path writes K/V
    /// outside the tier hooks), so there is nothing to read back and nothing to refuse. The outcome says which
    /// it was, so the caller can keep the engine's own copy instead of failing the whole window.
    KvReadOutcome read_group(int32_t layer, int32_t group, std::string& error);

    /// The same read as a plain success flag. An absent group is NOT a success: the group is not ready, and a
    /// caller that only wants to know "is it there" still sees the miss.
    bool read(int32_t layer, int32_t group, std::string& error) {
        return read_group(layer, group, error) == KvReadOutcome::kReady;
    }

    /// Submit the missing groups in a foreground batch. A duplicate group maps to one operation and no second
    /// store read. Every missing group owns a reserved L1 slot until its completion is consumed.
    bool submit_read(KvReadBatch& batch, std::string& error);

    /// Consume one explicit read: wait until it succeeds, fails, or is canceled. A failed or canceled read
    /// releases its slot and does not expose bytes. A group already in L1 succeeds without touching the store.
    bool wait_read(uint64_t operation, int32_t layer, int32_t group, std::string& error);

    /// Consume every operation in the batch, even after a failure, so a foreground resolver never leaves I/O
    /// running behind it. The first error is reported.
    bool wait_read(const KvReadBatch& batch, std::string& error);

    /// Cancel a read cooperatively: queued work never runs; running work is discarded when the store returns.
    bool cancel_read(uint64_t operation, std::string& error);

    /// Poll an operation without blocking.
    bool completion(uint64_t operation, KvAsyncCompletion& state) const;

    /// Wait for one background operation. Failure and cancellation are explicit errors.
    bool wait(uint64_t operation, std::string& error);

    /// Where a group's bytes are right now.
    KvTier tier_of(int32_t layer, int32_t group) const;

    /// The L1 slot that holds a group, or -1.
    int32_t slot_of(int32_t layer, int32_t group) const;

    /// The counters. A run that claims to have used the cold tier must show `l2_reads` here.
    const KvTierCounters& counters() const { return counters_; }
    void reset_counters() { counters_ = KvTierCounters{}; }

    /// The number of groups the L1 cache holds.
    int32_t l1_groups() const { return options_.l1_groups; }

    /// The bytes of one group.
    uint64_t group_bytes() const;

    /// Is opt-in Phase C background I/O enabled? False is the synchronous compatibility path.
    bool async_io() const { return async_enabled_; }

    /// Wait for and consume every background completion. A failure names the first failed store operation.
    bool flush(std::string& error);

    /// Proof that a ready group was scattered into the engine host copy that the CUDA resolver reads.
    void note_engine_host_restore() { ++counters_.engine_host_restores; }

    /// The number of blocks in a group.
    int32_t blocks_per_group() const { return options_.blocks_per_group; }

    /// The number of complete blocks in a group, and whether the group is whole. The caller supplies the block
    /// completion state, because the coordinator learns it through `complete`.
    int32_t completed_blocks(int32_t layer, int32_t group) const;

private:
    int32_t slot_index(int32_t layer, int32_t group) const;
    int32_t find_group(int32_t layer, int32_t group) const;
    int32_t victim_slot(std::string& error) const;
    KvReadOutcome load_group(int32_t layer, int32_t group, int32_t slot, std::string& error);
    bool store_group(int32_t layer, int32_t group, std::string& error);
    bool submit_group(int32_t layer, int32_t group, std::string& error);
    void worker_loop();
    void finish_operation_locked(uint64_t operation, KvAsyncState state, std::string error);
    KvBlockKey operation_key(int32_t layer, int32_t group) const;
    bool has_pending_io_locked() const;
    uint64_t pending_read_locked(int32_t layer, int32_t group) const;
    uint64_t pending_put_locked(int32_t layer, int32_t group) const;
    void clear_slot_locked(int32_t slot);
    bool drain_async_completions(std::string& error);
    void touch(int32_t slot);
    uint64_t group_checksum(int32_t layer, int32_t group) const;
    uint64_t block_bytes() const;
    int32_t group_of(int32_t block) const { return block / options_.blocks_per_group; }

    KvCoordinatorScope scope_;
    int32_t layer_ = 0;
    Options options_;
    KvBlockStore* store_;
    uint32_t epoch_ = 0;
    uint64_t stamp_ = 0;
    std::vector<KvL1Slot> slots_;
    std::vector<uint8_t> slot_bytes_;    ///< the pinned host bytes of each slot
    /// The per-layer completion state of every block: one flag per block index, so a group is whole when all of
    /// its blocks' flags are set. The index is the block itself, not the block inside its group: two groups of the
    /// same layer must never share a flag.
    std::map<int32_t, std::vector<uint8_t>> completed_;
    /// The groups this coordinator published in the current epoch, so a reset can invalidate exactly them.
    std::vector<KvBlockKey> published_;
    /// The checksum of each published group, so a cold read can name the checksum it expects. The coordinator must
    /// send the checksum of the group it PUBLISHED, not the bytes of whatever the L1 slot happens to hold.
    std::map<std::string, uint64_t> published_checksums_;
    KvTierCounters counters_;

    /// The Phase C background owner. One worker serializes this adapter's store calls, does no CUDA work, and
    /// never calls a mutating coordinator method; graph capture still ends before this host readiness phase.
    struct AsyncJob {
        enum class Kind : int { kRead = 0, kPut = 1 };
        Kind kind = Kind::kRead;
        uint64_t operation = 0;
        int32_t layer = 0;
        int32_t group = 0;
        int32_t slot = -1;
        KvBlockKey key;
        std::vector<uint8_t> payload;   ///< an owned put snapshot, independent of the evictable L1 slot
        uint64_t checksum = 0;
    };
    struct AsyncRecord {
        AsyncJob::Kind kind = AsyncJob::Kind::kRead;
        KvAsyncState state = KvAsyncState::kQueued;
        int32_t layer = 0;
        int32_t group = 0;
        int32_t slot = -1;
        KvBlockKey key;
        uint64_t checksum = 0;
        std::vector<uint8_t> payload;
        std::string error;
        bool cancel_requested = false;
    };
    bool async_enabled_ = false;
    bool shutdown_ = false;
    uint64_t next_operation_ = 1;
    std::deque<std::shared_ptr<AsyncJob>> queue_;
    std::map<uint64_t, AsyncRecord> operations_;
    mutable std::mutex io_mutex_;
    std::condition_variable io_ready_;
    std::thread worker_;
};

/// A store that keeps everything in memory. It is the reference implementation of the ABI and the test double for
/// the coordinator's own tests; it is also what the L3 shared store's contract is checked against.
class KvMemoryStore : public KvBlockStore {
public:
    bool contains(const KvBlockKey& key) const override;
    bool get(const KvBlockRequest& request, std::string& error) override;
    bool put(const KvBlockPut& put_request, std::string& error) override;
    bool invalidate(const KvBlockKey& key, std::string& error) override;

    /// The groups the store holds, for the tests.
    size_t size() const { return groups_.size(); }

    /// Force a checksum mismatch on the next read of a key, so the coordinator's refusal path is testable. The
    /// store verifies the payload's checksum on every read, so a corrupted group is refused even when the
    /// coordinator holds a copy: the copy is not trusted over the store's own check.
    void corrupt(const KvBlockKey& key) { corrupt_ = key; has_corrupt_ = true; }

    /// The number of reads and writes the store served.
    uint64_t reads() const { return reads_; }
    uint64_t writes() const { return writes_; }

private:
    struct Entry {
        std::vector<uint8_t> payload;
        uint64_t checksum = 0;
        bool corrupt = false;
    };
    std::map<std::string, Entry> groups_;
    KvBlockKey corrupt_;
    bool has_corrupt_ = false;
    uint64_t reads_ = 0;
    uint64_t writes_ = 0;
};

}  // namespace strata::core
