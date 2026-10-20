// src/core/kv_coordinator.cpp - see include/strata/core/kv_coordinator.hpp.
#include "strata/core/kv_coordinator.hpp"
#include "strata/core/kv_read_batch.hpp"

#include <cstring>
#include <sstream>
#include <utility>

namespace strata::core {

namespace {

}  // namespace

std::string key_string(const KvBlockKey& key) {
    std::ostringstream out;
    out << key.session_id << '/' << key.geometry_id << '/' << key.format_id << '/' << key.layer << '/'
        << key.group << '/' << key.epoch;
    return out.str();
}

namespace {

uint64_t fnv1a(const void* data, size_t bytes);

uint64_t fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

// ---- KvMemoryStore ----

bool KvMemoryStore::contains(const KvBlockKey& key) const {
    const auto it = groups_.find(key_string(key));
    return it != groups_.end() && !it->second.corrupt;
}

bool KvMemoryStore::get(const KvBlockRequest& request, std::string& error) {
    ++reads_;
    const auto it = groups_.find(key_string(request.key));
    if (it == groups_.end()) {
        error = "kv store: the group is absent";
        return false;
    }
    if (it->second.corrupt || (has_corrupt_ && corrupt_ == request.key)) {
        error = "kv store: the group's checksum does not match";
        return false;
    }
    // The store verifies its own payload: a group whose bytes do not match the checksum it was written with is
    // refused, never returned as a zero fill or as the bytes the caller happens to hold.
    {
        const uint64_t actual = fnv1a(it->second.payload.data(), it->second.payload.size());
        if (actual != it->second.checksum) {
            error = "kv store: the group's checksum does not match";
            return false;
        }
    }
    if (request.dst == nullptr || request.bytes == 0) {
        error = "kv store: the request has no destination";
        return false;
    }
    if (request.offset + request.bytes > it->second.payload.size()) {
        error = "kv store: the request runs past the group's payload";
        return false;
    }
    std::memcpy(request.dst, it->second.payload.data() + request.offset, request.bytes);
    return true;
}

bool KvMemoryStore::put(const KvBlockPut& put_request, std::string& error) {
    if (put_request.src == nullptr || put_request.bytes == 0) {
        error = "kv store: the put has no payload";
        return false;
    }
    ++writes_;
    Entry entry;
    entry.payload.assign(static_cast<const uint8_t*>(put_request.src),
                         static_cast<const uint8_t*>(put_request.src) + put_request.bytes);
    entry.checksum = put_request.checksum;
    entry.corrupt = (has_corrupt_ && corrupt_ == put_request.key);
    groups_[key_string(put_request.key)] = std::move(entry);
    return true;
}

bool KvMemoryStore::invalidate(const KvBlockKey& key, std::string& error) {
    const auto it = groups_.find(key_string(key));
    if (it == groups_.end()) {
        error = "kv store: the group is absent";
        return false;
    }
    groups_.erase(it);
    return true;
}

// ---- KvTierCoordinator ----

KvTierCoordinator::KvTierCoordinator(KvCoordinatorScope scope, Options options, KvBlockStore* store)
    : scope_(scope), options_(std::move(options)), store_(store) {
    // The coordinator's layer is its own: the scope names the session, the stage, and the slot, and the layer is
    // a separate dimension because two layers of the same session never share a coordinator.
    layer_ = options_.layer;
    if (options_.l1_groups < 0) options_.l1_groups = 0;
    if (options_.blocks_per_group <= 0) options_.blocks_per_group = kKvGroupBlocks;
    slots_.resize((size_t) options_.l1_groups);
    slot_bytes_.resize((size_t) options_.l1_groups * (size_t) group_bytes());
    async_enabled_ = options_.async_io && store_ != nullptr;
    if (options_.async_workers == 0) options_.async_workers = 1;
    if (async_enabled_) worker_ = std::thread([this] { worker_loop(); });
}

KvTierCoordinator::~KvTierCoordinator() {
    {
        std::unique_lock<std::mutex> lock(io_mutex_);
        io_ready_.wait(lock, [this] {
            for (const auto& entry : operations_) {
                if (entry.second.state == KvAsyncState::kQueued ||
                    entry.second.state == KvAsyncState::kRunning) return false;
            }
            return queue_.empty();
        });
        shutdown_ = true;
    }
    io_ready_.notify_all();
    if (worker_.joinable()) worker_.join();
}

uint64_t KvTierCoordinator::block_bytes() const {
    uint64_t block = 0;
    for (const auto& run : options_.runs) block += run.bytes;
    if (block == 0) block = options_.block_bytes;
    return block;
}

uint64_t KvTierCoordinator::group_bytes() const {
    return block_bytes() * (uint64_t) options_.blocks_per_group;
}

int32_t KvTierCoordinator::slot_index(int32_t layer, int32_t group) const {
    // A slot is a flat LRU over groups; the layer and group identify what the slot holds.
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].group >= 0 && slots_[i].layer == layer && slots_[i].group == group &&
            slots_[i].epoch == epoch_)
            return (int32_t) i;
    }
    return -1;
}

int32_t KvTierCoordinator::find_group(int32_t layer, int32_t group) const { return slot_index(layer, group); }

int32_t KvTierCoordinator::victim_slot(std::string& error) const {
    // CLOCK: the least recently used unpinned slot. A pinned slot is the open tail and is never a victim.
    int32_t best = -1;
    uint64_t best_stamp = UINT64_MAX;
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].pins > 0) continue;
        if (slots_[i].put_pins > 0 || slots_[i].in_flight) continue;
        if (slots_[i].group < 0) return (int32_t) i;   // a free slot
        if (slots_[i].stamp < best_stamp) {
            best_stamp = slots_[i].stamp;
            best = (int32_t) i;
        }
    }
    if (best < 0) {
        error = "kv coordinator: every L1 slot is pinned";
        return -1;
    }
    return best;
}

void KvTierCoordinator::touch(int32_t slot) {
    if (slot < 0 || (size_t) slot >= slots_.size()) return;
    slots_[(size_t) slot].stamp = ++stamp_;
}

void KvTierCoordinator::clear_slot(int32_t slot) {
    if (slot < 0 || (size_t) slot >= slots_.size()) return;
    KvL1Slot& entry = slots_[(size_t) slot];
    entry.group = -1;
    entry.layer = -1;
    entry.epoch = 0;
    entry.stamp = 0;
    entry.pins = 0;
    entry.put_pins = 0;
    entry.in_flight = false;
    entry.tail_serial = 0;
}

uint64_t KvTierCoordinator::group_checksum(int32_t layer, int32_t group) const {
    const int32_t slot = slot_index(layer, group);
    if (slot < 0) return 0;
    const uint64_t bytes = group_bytes();
    if (bytes == 0) return 0;
    return fnv1a(slot_bytes_.data() + (size_t) slot * (size_t) bytes, (size_t) bytes);
}

bool KvTierCoordinator::rewind(std::string& error) {
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        if (has_pending_io_locked()) {
            error = "kv coordinator: background I/O is pending; consume or cancel it before a rewind";
            return false;
        }
    }
    (void) error;
    if (store_ != nullptr) {
        // The store's groups of the old epoch are invalidated BEFORE the epoch advances, so a stale group can
        // never be read as current data and the store's quota is not consumed by an epoch nobody may read.
        for (const KvBlockKey& key : published_) {
            std::string ignored;
            (void) store_->invalidate(key, ignored);
        }
    }
    published_.clear();
    published_checksums_.clear();
    ++epoch_;
    for (auto& slot : slots_) {
        slot.group = -1;
        slot.layer = -1;
        slot.epoch = 0;
        slot.stamp = 0;
        slot.pins = 0;
        slot.put_pins = 0;
        slot.in_flight = false;
        slot.tail_serial = 0;
    }
    completed_.clear();
    stamp_ = 0;
    return true;
}

bool KvTierCoordinator::reset(std::string& error) {
    if (store_ != nullptr) {
        // The store's groups of the current epoch are invalidated before the epoch advances, so a stale group can
        // never be read as current data. A group that is already gone is not an error: the reset still succeeds.
        for (const KvBlockKey& key : published_) {
            std::string ignored;
            store_->invalidate(key, ignored);
        }
    }
    const bool ok = rewind(error);
    completed_.clear();
    return ok;
}

bool KvTierCoordinator::append(int32_t layer, int32_t block, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (store_ == nullptr) {
        error = "kv coordinator: no store is attached";
        return false;
    }
    const int32_t group = block / options_.blocks_per_group;
    const int32_t slot = slot_index(layer, group);
    if (slot < 0) {
        // The open tail must live in L1: it is pinned until the group is published.
        const int32_t victim = victim_slot(error);
        if (victim < 0) return false;
        KvL1Slot& entry = slots_[(size_t) victim];
        if (entry.group >= 0) ++counters_.l1_evictions;
        entry.group = group;
        entry.layer = layer;
        entry.epoch = epoch_;
        entry.pins = 1;
        entry.tail_serial = ++tail_serial_;
        touch(victim);
    } else {
        if (slots_[(size_t) slot].in_flight || slots_[(size_t) slot].put_pins > 0) {
            error = "kv coordinator: the group has background I/O in flight";
            return false;
        }
        slots_[(size_t) slot].pins = 1;
        slots_[(size_t) slot].tail_serial = ++tail_serial_;
        touch(slot);
    }
    auto& bits = completed_[layer];
    const size_t need = (size_t) block + 1;
    if (bits.size() < need) bits.resize(need, 0);
    bits[(size_t) block] = 0;   // the block is open again
    return true;
}

bool KvTierCoordinator::write_block(int32_t layer, int32_t block, const void* data, uint64_t bytes, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (data == nullptr) {
        error = "kv coordinator: the block has no data";
        return false;
    }
    const uint64_t want = block_bytes();
    if (bytes != want) {
        error = "kv coordinator: the block's size does not match the geometry";
        return false;
    }
    const int32_t group = group_of(block);
    int32_t slot = slot_index(layer, group);
    if (slot < 0) {
        const int32_t victim = victim_slot(error);
        if (victim < 0) return false;
        KvL1Slot& entry = slots_[(size_t) victim];
        if (entry.group >= 0) ++counters_.l1_evictions;
        entry.group = group;
        entry.layer = layer;
        entry.epoch = epoch_;
        entry.pins = 0;
        entry.put_pins = 0;
        entry.in_flight = false;
        entry.tail_serial = 0;
        touch(victim);
        slot = victim;
    } else if (slots_[(size_t) slot].in_flight || slots_[(size_t) slot].put_pins > 0) {
        error = "kv coordinator: the group has background I/O in flight";
        return false;
    }
    const uint64_t group_len = group_bytes();
    const uint64_t offset = (uint64_t) (block % options_.blocks_per_group) * want;
    std::memcpy(slot_bytes_.data() + (size_t) slot * (size_t) group_len + offset, data, (size_t) bytes);
    touch(slot);
    return true;
}

bool KvTierCoordinator::read_block(int32_t layer, int32_t block, void* dst, uint64_t bytes, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const uint64_t want = block_bytes();
    if (dst == nullptr) {
        error = "kv coordinator: the block has no destination";
        return false;
    }
    if (bytes != want) {
        error = "kv coordinator: the block's size does not match the geometry";
        return false;
    }
    const int32_t group = group_of(block);
    const int32_t slot = slot_index(layer, group);
    if (slot < 0) {
        error = "kv coordinator: the group is not in L1";
        return false;
    }
    if (slots_[(size_t) slot].in_flight || slots_[(size_t) slot].put_pins > 0) {
        error = "kv coordinator: the group's background I/O is not ready";
        return false;
    }
    const uint64_t group_len = group_bytes();
    const uint64_t offset = (uint64_t) (block % options_.blocks_per_group) * want;
    std::memcpy(dst, slot_bytes_.data() + (size_t) slot * (size_t) group_len + offset, (size_t) bytes);
    return true;
}

bool KvTierCoordinator::complete(int32_t layer, int32_t block, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const int32_t group = block / options_.blocks_per_group;
    auto& bits = completed_[layer];
    const size_t need = (size_t) block + 1;
    if (bits.size() < need) bits.resize(need, 0);
    bits[(size_t) block] = 1;

    // The group is whole when every one of its blocks is complete.
    const int32_t base = group * options_.blocks_per_group;
    bool whole = true;
    for (int32_t i = 0; i < options_.blocks_per_group; ++i) {
        const size_t at = (size_t) (base + i);
        if (at >= bits.size() || bits[at] == 0) { whole = false; break; }
    }
    if (!whole) return true;   // the group is not publishable yet

    // A whole group is published as one store put, and only then does it become evictable. The opt-in Phase C
    // path queues that put with an owned payload snapshot and reports completion explicitly; the synchronous
    // path is unchanged.
    if (async_enabled_) return submit_group(layer, group, error);
    return store_group(layer, group, error);
}

bool KvTierCoordinator::store_group(int32_t layer, int32_t group, std::string& error) {
    const int32_t slot = slot_index(layer, group);
    if (slot < 0) {
        error = "kv coordinator: the group is not in L1";
        return false;
    }
    const uint64_t bytes = group_bytes();
    KvBlockKey key;
    key = operation_key(layer, group);

    if (published_checksums_.find(key_string(key)) != published_checksums_.end()) {
        error = "kv coordinator: the group is already published in this epoch";
        return false;
    }

    KvBlockPut put_request;
    put_request.key = key;
    put_request.src = slot_bytes_.data() + (size_t) slot * (size_t) bytes;
    put_request.bytes = bytes;
    put_request.checksum = group_checksum(layer, group);
    if (!store_->put(put_request, error)) return false;
    ++counters_.published_groups;
    counters_.l2_write_bytes += bytes;
    published_.push_back(key);
    published_checksums_[key_string(key)] = put_request.checksum;

    // The group's blocks are no longer open: the tail is released and the slot becomes evictable.
    auto& bits = completed_[layer];
    const int32_t base = group * options_.blocks_per_group;
    for (int32_t i = 0; i < options_.blocks_per_group; ++i) {
        const size_t at = (size_t) (base + i);
        if (at < bits.size()) bits[at] = 0;
    }
    slots_[(size_t) slot].pins = 0;
    return true;
}

bool KvTierCoordinator::load_group(int32_t layer, int32_t group, int32_t slot, std::string& error) {
    const uint64_t bytes = group_bytes();
    KvBlockKey key;
    key.session_id = scope_.session_id;
    key.geometry_id = options_.geometry_id;
    key.format_id = options_.format_id;
    key.layer = layer;
    key.group = group;
    key.epoch = epoch_;

    KvBlockRequest request;
    request.key = key;
    request.offset = 0;
    request.bytes = bytes;
    request.dst = slot_bytes_.data() + (size_t) slot * (size_t) bytes;
    // The coordinator names the checksum of the group it PUBLISHED, so a store that can verify what it received
    // does. The L1 slot holds whatever was there before, so its bytes are not the group's bytes.
    const auto published = published_checksums_.find(key_string(key));
    request.checksum = published == published_checksums_.end() ? 0 : published->second;

    // The counters move when the read is ISSUED, not when it succeeds: a run that claims to have used the cold
    // tier must show a foreground cold read, and a refused read is still a cold read.
    ++counters_.l2_reads;
    counters_.l2_read_bytes += bytes;
    if (!store_->get(request, error)) {
        ++counters_.l2_read_failures;
        if (error.find("checksum") != std::string::npos) ++counters_.checksum_errors;
        return false;
    }
    return true;
}

bool KvTierCoordinator::read(int32_t layer, int32_t group, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (store_ == nullptr) {
        error = "kv coordinator: no store is attached";
        return false;
    }
    const int32_t existing = slot_index(layer, group);
    if (existing >= 0) {
        // A slot with a background operation in flight holds no readable bytes yet, so it is NOT a hit: the
        // caller must wait for that operation's explicit completion instead of consuming another group's bytes.
        if (slots_[(size_t) existing].in_flight || slots_[(size_t) existing].put_pins > 0) {
            error = "kv coordinator: the group's background I/O is not ready";
            return false;
        }
        ++counters_.l1_hits;
        touch(existing);
        return true;
    }
    ++counters_.l1_misses;
    ++counters_.readiness_waits;

    const int32_t victim = victim_slot(error);
    if (victim < 0) return false;
    // The store call happens under the STORE lock, so it never overlaps the background worker's own store call.
    // The store ABI has no thread-safety promise, and two concurrent calls into one file would race its
    // directory and its payload area.
    bool loaded = false;
    {
        std::lock_guard<std::mutex> store_lock(store_mutex_);
        loaded = load_group(layer, group, victim, error);
    }
    if (!loaded) return false;

    KvL1Slot& entry = slots_[(size_t) victim];
    if (entry.group >= 0) ++counters_.l1_evictions;
    entry.group = group;
    entry.layer = layer;
    entry.epoch = epoch_;
    entry.pins = 0;
    entry.put_pins = 0;
    entry.in_flight = false;
    entry.tail_serial = 0;
    touch(victim);
    return true;
}

KvBlockKey KvTierCoordinator::operation_key(int32_t layer, int32_t group) const {
    KvBlockKey key;
    key.session_id = scope_.session_id;
    key.geometry_id = options_.geometry_id;
    key.format_id = options_.format_id;
    key.layer = layer;
    key.group = group;
    key.epoch = epoch_;
    return key;
}

bool KvTierCoordinator::has_pending_io_locked() const {
    if (!queue_.empty()) return true;
    for (const auto& entry : operations_) {
        if (entry.second.state == KvAsyncState::kQueued ||
            entry.second.state == KvAsyncState::kRunning) return true;
    }
    return false;
}

uint64_t KvTierCoordinator::pending_read_locked(int32_t layer, int32_t group) const {
    for (const auto& entry : operations_) {
        const AsyncRecord& record = entry.second;
        if (record.kind == AsyncJob::Kind::kRead && record.layer == layer && record.group == group &&
            (record.state == KvAsyncState::kQueued || record.state == KvAsyncState::kRunning))
            return entry.first;
    }
    return 0;
}

uint64_t KvTierCoordinator::pending_put_locked(int32_t layer, int32_t group) const {
    for (const auto& entry : operations_) {
        const AsyncRecord& record = entry.second;
        if (record.kind == AsyncJob::Kind::kPut && record.layer == layer && record.group == group &&
            (record.state == KvAsyncState::kQueued || record.state == KvAsyncState::kRunning))
            return entry.first;
    }
    return 0;
}

bool KvTierCoordinator::submit_group(int32_t layer, int32_t group, std::string& error) {
    const int32_t slot = slot_index(layer, group);
    if (slot < 0) {
        error = "kv coordinator: the group is not in L1";
        return false;
    }
    const KvBlockKey key = operation_key(layer, group);
    if (published_checksums_.find(key_string(key)) != published_checksums_.end() ||
        pending_put_locked(layer, group) != 0) {
        error = "kv coordinator: the group is already published or being published";
        return false;
    }

    auto job = std::make_shared<AsyncJob>();
    job->kind = AsyncJob::Kind::kPut;
    job->operation = next_operation_++;
    job->layer = layer;
    job->group = group;
    job->slot = slot;
    job->key = key;
    const uint64_t bytes = group_bytes();
    const uint8_t* src = slot_bytes_.data() + (size_t) slot * (size_t) bytes;
    job->payload.assign(src, src + bytes);
    job->checksum = group_checksum(layer, group);

    AsyncRecord record;
    record.kind = AsyncJob::Kind::kPut;
    record.layer = layer;
    record.group = group;
    record.slot = slot;
    operations_.emplace(job->operation, record);
    queue_.push_back(job);
    slots_[(size_t) slot].put_pins += 1;
    ++counters_.async_writes_submitted;
    last_publication_ = job->operation;

    // The payload is now owned by the job. The blocks are no longer open; the slot remains pinned only until the
    // store has accepted (or refused) the immutable group.
    auto& bits = completed_[layer];
    const int32_t base = group * options_.blocks_per_group;
    for (int32_t i = 0; i < options_.blocks_per_group; ++i) {
        const size_t at = (size_t) (base + i);
        if (at < bits.size()) bits[at] = 0;
    }
    io_ready_.notify_all();
    return true;
}

void KvTierCoordinator::finish_operation(uint64_t operation, KvAsyncState state, std::string job_error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const auto it = operations_.find(operation);
    if (it == operations_.end()) return;
    AsyncRecord& record = it->second;
    if (record.cancel_requested) state = KvAsyncState::kCanceled;
    record.state = state;
    record.error = state == KvAsyncState::kSucceeded ? std::string() : job_error;

    if (record.kind == AsyncJob::Kind::kRead) {
        if (state == KvAsyncState::kSucceeded) {
            if (record.slot >= 0 && (size_t) record.slot < slots_.size()) {
                KvL1Slot& entry = slots_[(size_t) record.slot];
                entry.in_flight = false;
                entry.put_pins = 0;
            }
            ++counters_.async_reads_completed;
        } else {
            clear_slot(record.slot);
            if (state == KvAsyncState::kCanceled) ++counters_.async_cancellations;
            else {
                ++counters_.l2_read_failures;
                ++counters_.async_read_failures;
            }
            if (record.error.find("checksum") != std::string::npos) ++counters_.checksum_errors;
        }
    } else {
        if (record.slot >= 0 && (size_t) record.slot < slots_.size()) {
            KvL1Slot& entry = slots_[(size_t) record.slot];
            if (entry.put_pins > 0) entry.put_pins -= 1;
        }
        if (state == KvAsyncState::kSucceeded) {
            ++counters_.published_groups;
            counters_.l2_write_bytes += group_bytes();
            published_.push_back(operation_key(record.layer, record.group));
            published_checksums_[key_string(operation_key(record.layer, record.group))] =
                // The checksum is recoverable from the completed operation's successful payload identity.
                group_checksum(record.layer, record.group);
            ++counters_.async_writes_completed;
        } else {
            ++counters_.async_write_failures;
            if (state == KvAsyncState::kCanceled) ++counters_.async_cancellations;
        }
    }
    io_ready_.notify_all();
}

void KvTierCoordinator::worker_loop() {
    for (;;) {
        std::shared_ptr<AsyncJob> job;
        {
            std::unique_lock<std::mutex> lock(io_mutex_);
            io_ready_.wait(lock, [this] { return shutdown_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (shutdown_) return;
                continue;
            }
            job = queue_.front();
            queue_.pop_front();
            const auto it = operations_.find(job->operation);
            if (it != operations_.end()) it->second.state = KvAsyncState::kRunning;
        }

        bool ok = false;
        std::string job_error;
        {
            // The store lock is held alone here. The state lock is taken only after the transport returns, so
            // a long store call never blocks foreground state inspection.
            std::lock_guard<std::mutex> store_lock(store_mutex_);
            if (job->kind == AsyncJob::Kind::kRead) {
                KvBlockRequest request;
                request.key = job->key;
                request.offset = 0;
                request.bytes = group_bytes();
                // The destination is the slot's own bytes, and the slot is OWNED by this operation until the
                // completion is consumed: the foreground cannot read it, so the write cannot race a consumer.
                if (job->slot >= 0 && (size_t) job->slot * group_bytes() < slot_bytes_.size())
                    request.dst = slot_bytes_.data() + (size_t) job->slot * (size_t) group_bytes();
                ok = request.dst != nullptr && store_->get(request, job_error);
                if (!ok && job_error.empty()) job_error = "kv coordinator: the background read had no slot";
            } else {
                KvBlockPut put_request;
                put_request.key = job->key;
                put_request.src = job->payload.data();
                put_request.bytes = job->payload.size();
                put_request.checksum = job->checksum;
                ok = store_->put(put_request, job_error);
            }
        }
        finish_operation(job->operation,
                         ok ? KvAsyncState::kSucceeded : KvAsyncState::kFailed, job_error);
    }
}

bool KvTierCoordinator::submit_read(KvReadBatch& batch, std::string& error) {
    if (!async_enabled_) {
        error = "kv coordinator: background reads are not enabled";
        return false;
    }
    if (batch.layer() < 0) {
        error = "kv coordinator: the batch has no layer";
        return false;
    }
    std::lock_guard<std::mutex> lock(io_mutex_);
    for (KvReadItem& item : batch.mutable_items()) {
        if (item.layer != batch.layer()) {
            error = "kv coordinator: a read batch never mixes layers";
            return false;
        }
        const uint64_t pending = pending_read_locked(item.layer, item.group);
        if (pending != 0) {
            item.operation = pending;
            item.slot = slot_index(item.layer, item.group);
            continue;
        }
        const int32_t existing = slot_index(item.layer, item.group);
        if (existing >= 0) {
            item.operation = 0;
            item.slot = existing;
            ++counters_.l1_hits;
            touch(existing);
            continue;
        }

        const int32_t victim = victim_slot(error);
        if (victim < 0) return false;
        KvL1Slot& entry = slots_[(size_t) victim];
        if (entry.group >= 0) ++counters_.l1_evictions;
        entry.group = item.group;
        entry.layer = item.layer;
        entry.epoch = epoch_;
        entry.stamp = ++stamp_;
        entry.pins = 0;
        entry.put_pins = 0;
        entry.in_flight = true;
        entry.tail_serial = 0;

        auto job = std::make_shared<AsyncJob>();
        job->kind = AsyncJob::Kind::kRead;
        job->operation = next_operation_++;
        job->layer = item.layer;
        job->group = item.group;
        job->slot = victim;
        job->key = operation_key(item.layer, item.group);
        const auto published = published_checksums_.find(key_string(job->key));
        job->checksum = published == published_checksums_.end() ? 0 : published->second;

        AsyncRecord record;
        record.kind = AsyncJob::Kind::kRead;
        record.layer = item.layer;
        record.group = item.group;
        record.slot = victim;
        operations_.emplace(job->operation, record);
        queue_.push_back(job);
        ++counters_.l1_misses;
        ++counters_.l2_reads;
        counters_.l2_read_bytes += group_bytes();
        ++counters_.async_reads_submitted;
        item.operation = job->operation;
        item.slot = victim;
    }
    io_ready_.notify_all();
    return true;
}

bool KvTierCoordinator::wait_read(uint64_t operation, int32_t layer, int32_t group, std::string& error) {
    std::unique_lock<std::mutex> lock(io_mutex_);
    if (operation == 0) {
        const int32_t slot = slot_index(layer, group);
        if (slot < 0 || slots_[(size_t) slot].in_flight) {
            error = "kv coordinator: the synchronous read item is not ready";
            return false;
        }
        touch(slot);
        return true;
    }
    const auto it = operations_.find(operation);
    if (it == operations_.end() || it->second.kind != AsyncJob::Kind::kRead ||
        it->second.layer != layer || it->second.group != group) {
        error = "kv coordinator: the read operation does not name this group";
        return false;
    }
    io_ready_.wait(lock, [&it] {
        return it->second.state != KvAsyncState::kQueued && it->second.state != KvAsyncState::kRunning;
    });
    if (it->second.state != KvAsyncState::kSucceeded) {
        error = it->second.error.empty() ? "kv coordinator: the background read did not complete" : it->second.error;
        return false;
    }
    const int32_t slot = slot_index(layer, group);
    if (slot < 0 || slots_[(size_t) slot].in_flight) {
        error = "kv coordinator: the completed read has no ready slot";
        return false;
    }
    touch(slot);
    return true;
}

bool KvTierCoordinator::wait_read(const KvReadBatch& batch, std::string& error) {
    bool ok = true;
    std::string first_error;
    for (const KvReadItem& item : batch.items()) {
        std::string one;
        if (!wait_read(item.operation, item.layer, item.group, one)) {
            if (ok) {
                ok = false;
                first_error = one;
            }
        }
    }
    if (!ok) error = first_error;
    return ok;
}

bool KvTierCoordinator::cancel(uint64_t operation, std::string& error) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const auto it = operations_.find(operation);
    if (it == operations_.end() || it->second.kind != AsyncJob::Kind::kRead) {
        error = "kv coordinator: the operation is not a cancellable read";
        return false;
    }
    if (it->second.state != KvAsyncState::kQueued && it->second.state != KvAsyncState::kRunning) {
        error = "kv coordinator: the read has already completed";
        return false;
    }
    it->second.cancel_requested = true;
    if (it->second.state == KvAsyncState::kQueued) {
        for (auto job = queue_.begin(); job != queue_.end(); ++job) {
            if ((*job)->operation == operation) {
                queue_.erase(job);
                break;
            }
        }
        AsyncRecord& record = it->second;
        record.state = KvAsyncState::kCanceled;
        record.error = "kv coordinator: the read was canceled";
        clear_slot(record.slot);
        ++counters_.async_cancellations;
    }
    io_ready_.notify_all();
    return true;
}

bool KvTierCoordinator::completion(uint64_t operation, KvAsyncCompletion& state) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const auto it = operations_.find(operation);
    if (it == operations_.end()) return false;
    state.operation = operation;
    state.state = it->second.state;
    state.error = it->second.error;
    return true;
}

size_t KvTierCoordinator::pending_operations() const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    size_t pending = 0;
    for (const auto& entry : operations_) {
        if (entry.second.state == KvAsyncState::kQueued ||
            entry.second.state == KvAsyncState::kRunning) ++pending;
    }
    return pending;
}

bool KvTierCoordinator::flush(std::string& error) {
    std::unique_lock<std::mutex> lock(io_mutex_);
    bool ok = true;
    std::string first_error;
    for (;;) {
        bool changed = false;
        for (auto it = operations_.begin(); it != operations_.end();) {
            if (it->second.state == KvAsyncState::kQueued || it->second.state == KvAsyncState::kRunning) {
                ++it;
                continue;
            }
            if (it->second.state != KvAsyncState::kSucceeded && ok) {
                ok = false;
                first_error = it->second.error.empty()
                                  ? "kv coordinator: a background operation failed"
                                  : it->second.error;
            }
            it = operations_.erase(it);
            changed = true;
        }
        if (!changed && queue_.empty() && !has_pending_io_locked()) break;
        io_ready_.wait(lock);
    }
    if (!ok) error = first_error;
    return ok;
}

uint64_t KvTierCoordinator::last_publication() const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    return last_publication_;
}

bool KvTierCoordinator::wait_publication(uint64_t operation, std::string& error) {
    std::unique_lock<std::mutex> lock(io_mutex_);
    const auto it = operations_.find(operation);
    if (it == operations_.end() || it->second.kind != AsyncJob::Kind::kPut) {
        error = "kv coordinator: the operation is not a background publication";
        return false;
    }
    io_ready_.wait(lock, [&it] {
        return it->second.state != KvAsyncState::kQueued && it->second.state != KvAsyncState::kRunning;
    });
    if (it->second.state != KvAsyncState::kSucceeded) {
        error = it->second.error.empty() ? "kv coordinator: the publication did not complete" : it->second.error;
        return false;
    }
    return true;
}

KvTierCounters KvTierCoordinator::counters_snapshot() const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    return counters_;
}

bool KvTierCoordinator::group_ready(int32_t layer, int32_t group) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const int32_t slot = slot_index(layer, group);
    return slot >= 0 && !slots_[(size_t) slot].in_flight && slots_[(size_t) slot].put_pins == 0;
}

std::vector<KvBlockKey> KvTierCoordinator::published_keys() const { return published_; }

KvTier KvTierCoordinator::tier_of(int32_t layer, int32_t group) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (slot_index(layer, group) >= 0) return KvTier::kL1;
    return KvTier::kNone;
}

int32_t KvTierCoordinator::slot_of(int32_t layer, int32_t group) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    return slot_index(layer, group);
}

int32_t KvTierCoordinator::completed_blocks(int32_t layer, int32_t group) const {
    std::lock_guard<std::mutex> lock(io_mutex_);
    const auto it = completed_.find(layer);
    if (it == completed_.end()) return 0;
    const int32_t base = group * options_.blocks_per_group;
    int32_t count = 0;
    for (int32_t i = 0; i < options_.blocks_per_group; ++i) {
        const size_t at = (size_t) (base + i);
        if (at < it->second.size() && it->second[at] == 1) ++count;
    }
    return count;
}

}  // namespace strata::core
