#include "strata/core/kv_disk.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

#ifndef _WIN32
#include <fcntl.h>
#endif

namespace strata::core {
namespace {

#ifdef O_DIRECT
constexpr int kPayloadDirectFlags = O_RDWR | O_CLOEXEC | O_DIRECT;
#else
constexpr int kPayloadDirectFlags = O_RDWR | O_CREAT | O_CLOEXEC;
#endif

uint64_t crc32(const uint8_t* data, size_t bytes) {
    uint64_t crc = 0xffffffffffffffffull;
    for (size_t i = 0; i < bytes; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0x82f63b7833eba0aeULL & (0ULL - (crc & 1ULL)));
    }
    return ~crc;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

struct FileCloser {
    void operator()(int* fd) const {
        if (fd && *fd >= 0) {
            ::close(*fd);
            *fd = -1;
        }
    }
};

}  // namespace

KvDiskPager::KvDiskPager(const std::string& path, int64_t blocks, int64_t host_blocks,
                         const std::vector<uint64_t>& run_bytes)
    : path_(path), blocks_(blocks), host_blocks_(host_blocks), run_bytes_(run_bytes) {
    if (blocks_ <= 0 || host_blocks_ < kBlocksPerGroup || run_bytes_.empty()) throw std::invalid_argument("invalid KV disk geometry");
    groups_ = (blocks_ + kBlocksPerGroup - 1) / kBlocksPerGroup;
    for (uint64_t bytes : run_bytes_) {
        if (bytes == 0 || bytes % 16 != 0) throw std::invalid_argument("KV disk runs must be nonempty and 16-byte aligned");
        block_bytes_ += bytes;
    }
    if (host_blocks_ > blocks_) host_blocks_ = blocks_;
    io_.resize((size_t) group_bytes());
    cache_.resize((size_t) host_blocks_);
    block_valid_.assign((size_t) blocks_, 0);
    slot_of_block_.assign((size_t) blocks_, -1);
    group_building_.assign((size_t) groups_, 0);
}

KvDiskPager::~KvDiskPager() {
    FileCloser closer;
    closer(&payload_fd_);
    closer(&meta_fd_);
}

bool KvDiskPager::reset(std::string& error) {
    FileCloser closer;
    closer(&payload_fd_);
    closer(&meta_fd_);
    std::error_code fs_error;
    std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), fs_error);
    if (fs_error) {
        error = "KV disk: create directory: " + fs_error.message();
        return false;
    }
    meta_fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (meta_fd_ < 0) {
        error = std::string("KV disk: open metadata: ") + std::strerror(errno);
        return false;
    }
    payload_fd_ = ::open(path_.c_str(), kPayloadDirectFlags);
    if (payload_fd_ < 0) {
        payload_fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (payload_fd_ < 0) {
            error = std::string("KV disk: open payload: ") + std::strerror(errno);
            return false;
        }
    }
    if (::ftruncate(meta_fd_, 0) != 0) {
        error = std::string("KV disk: truncate: ") + std::strerror(errno);
        return false;
    }

    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t header_size;
        uint64_t blocks;
        uint64_t groups;
        uint64_t blocks_per_group;
        uint64_t block_bytes;
        uint64_t run_count;
        uint64_t payload_offset;
        uint64_t payload_bytes;
        uint64_t reserved[6];
        uint64_t checksum;
    };
    static_assert(sizeof(Header) == 128, "KV disk header layout changed");
    const uint64_t entries_offset = kHeaderSize;
    const uint64_t payload_offset = align_up(entries_offset + (uint64_t) groups_ * kEntryBytes, 4096);
    Header h{};
    std::memcpy(h.magic, "STRKVD\0\0", 8);
    h.version = 1;
    h.header_size = kHeaderSize;
    h.blocks = (uint64_t) blocks_;
    h.groups = (uint64_t) groups_;
    h.blocks_per_group = (uint64_t) kBlocksPerGroup;
    h.block_bytes = block_bytes_;
    h.run_count = run_bytes_.size();
    payload_offset_ = payload_offset;
    entries_offset_ = entries_offset;
    h.payload_offset = payload_offset_;
    h.payload_bytes = (uint64_t) groups_ * group_bytes();
    h.checksum = crc32(reinterpret_cast<const uint8_t*>(&h), sizeof(h) - sizeof(h.checksum));
    if (!write_exact(meta_fd_, 0, &h, sizeof(h), "header", error)) return false;
    if (::ftruncate(meta_fd_, (off_t) (payload_offset + h.payload_bytes)) != 0) {
        error = std::string("KV disk: size: ") + std::strerror(errno);
        return false;
    }
    if (::fsync(meta_fd_) != 0) {
        error = std::string("KV disk: header flush: ") + std::strerror(errno);
        return false;
    }
    std::fill(block_valid_.begin(), block_valid_.end(), 0);
    std::fill(slot_of_block_.begin(), slot_of_block_.end(), -1);
    std::fill(group_building_.begin(), group_building_.end(), 0);
    std::fill(cache_.begin(), cache_.end(), CacheEntry{});
    next_stamp_ = 0;
    stats_ = Stats{};
    return true;
}

bool KvDiskPager::open(std::string& error) {
    FileCloser closer;
    closer(&payload_fd_);
    closer(&meta_fd_);
    meta_fd_ = ::open(path_.c_str(), O_RDWR | O_CLOEXEC);
    if (meta_fd_ < 0) {
        error = std::string("KV disk: open metadata: ") + std::strerror(errno);
        return false;
    }
    payload_fd_ = ::open(path_.c_str(), kPayloadDirectFlags);
    if (payload_fd_ < 0) payload_fd_ = ::open(path_.c_str(), O_RDWR | O_CLOEXEC);
    if (payload_fd_ < 0) {
        error = std::string("KV disk: open payload: ") + std::strerror(errno);
        return false;
    }
    struct Header {
        char magic[8];
        uint32_t version;
        uint32_t header_size;
        uint64_t blocks, groups, blocks_per_group, block_bytes, run_count, payload_offset, payload_bytes;
        uint64_t reserved[6];
        uint64_t checksum;
    } h{};
    if (!read_exact(meta_fd_, 0, &h, sizeof(h), "header", error)) return false;
    // THE HEADER'S OWN CHECKSUM, FIRST. Without it a corrupted header would be judged against the reader's
    // expectations and rejected as a "mismatch" - which reads like a wrong configuration rather than a damaged
    // file, and would mask a torn header as a refusal to open.
    if (crc32(reinterpret_cast<const uint8_t*>(&h), sizeof(h) - sizeof(h.checksum)) != h.checksum) {
        error = "KV disk: header checksum mismatch";
        return false;
    }
    if (std::memcmp(h.magic, "STRKVD\0\0", 8) != 0 || h.version != 1 ||
        h.blocks != (uint64_t) blocks_ || h.groups != (uint64_t) groups_ ||
        h.blocks_per_group != (uint64_t) kBlocksPerGroup || h.block_bytes != block_bytes_ ||
        h.run_count != run_bytes_.size()) {
        error = "KV disk: header does not match this layer/configuration";
        return false;
    }
    // Adopt the layout the file declares, having proved it is intact and consistent above.
    entries_offset_ = kHeaderSize;
    payload_offset_ = h.payload_offset;
    const uint64_t expect_entries = kHeaderSize + (uint64_t) groups_ * kEntryBytes;
    if (payload_offset_ != align_up(expect_entries, 4096)) {
        error = "KV disk: header payload offset is not the aligned directory end";
        return false;
    }
    for (int64_t g = 0; g < groups_; ++g) {
        uint32_t valid = 0;
        uint64_t checksum = 0;
        if (!read_entry(g, valid, checksum, error)) return false;
        if (valid == 0) continue;
        const int64_t first = g * kBlocksPerGroup;
        const int64_t n = std::min<int64_t>(kBlocksPerGroup, blocks_ - first);
        for (int64_t b = first; b < first + n; ++b) block_valid_[(size_t) b] = 1;
    }
    return true;
}

int64_t KvDiskPager::resident(int64_t block) const {
    const int32_t slot = slot_of_block_[(size_t) block];
    return slot >= 0 && cache_[(size_t) slot].block == block ? slot : -1;
}

int64_t KvDiskPager::victim(std::string& error) const {
    int64_t best = -1;
    for (size_t i = 0; i < cache_.size(); ++i) {
        if (cache_[i].block < 0) return (int64_t) i;
        if (cache_[i].pins != 0) continue;
        if (best < 0 || cache_[i].stamp < cache_[(size_t) best].stamp) best = (int64_t) i;
    }
    if (best < 0) error = "KV disk: every host-cache slot is pinned";
    return best;
}

bool KvDiskPager::read_exact(int fd, uint64_t offset, void* dst, size_t bytes, const char* what,
                             std::string& error) const {
    auto* out = static_cast<uint8_t*>(dst);
    while (bytes != 0) {
        const ssize_t n = ::pread(fd, out, bytes, (off_t) offset);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("KV disk: read ") + what + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            error = std::string("KV disk: read ") + what + ": file ends early";
            return false;
        }
        out += n;
        offset += (uint64_t) n;
        bytes -= (size_t) n;
    }
    return true;
}

bool KvDiskPager::write_exact(int fd, uint64_t offset, const void* src, size_t bytes, const char* what,
                              std::string& error) const {
    const auto* in = static_cast<const uint8_t*>(src);
    while (bytes != 0) {
        const ssize_t n = ::pwrite(fd, in, bytes, (off_t) offset);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            error = std::string("KV disk: write ") + what + ": " + std::strerror(errno);
            return false;
        }
        in += n;
        offset += (uint64_t) n;
        bytes -= (size_t) n;
    }
    return true;
}

bool KvDiskPager::read_entry(int64_t group, uint32_t& valid, uint64_t& checksum, std::string& error) const {
    // `entries_offset_` is the header's own value, not a recomputation of the layout: a file whose header is
    // corrupt must fail on its checksum, and a reader must never derive a second answer about where things live.
    struct Entry {
        uint32_t valid;
        uint32_t reserved;
        uint64_t checksum;
        uint64_t reserved2[2];
    } entry{};
    if (!read_exact(meta_fd_, entries_offset_ + (uint64_t) group * kEntryBytes, &entry, sizeof(entry), "group entry",
                    error))
        return false;
    valid = entry.valid;
    checksum = entry.checksum;
    return true;
}

bool KvDiskPager::write_entry(int64_t group, uint32_t valid, uint64_t checksum, std::string& error) {
    struct Entry {
        uint32_t valid;
        uint32_t reserved;
        uint64_t checksum;
        uint64_t reserved2[2];
    } entry{valid, 0, checksum, {0, 0}};
    return write_exact(meta_fd_, entries_offset_ + (uint64_t) group * kEntryBytes, &entry, sizeof(entry), "group entry",
                       error);
}

void KvDiskPager::gather_group(int64_t group, uint8_t* dst, const std::vector<KvDiskRun>& runs) const {
    const int64_t first = group * kBlocksPerGroup;
    const int64_t n = std::min<int64_t>(kBlocksPerGroup, blocks_ - first);
    size_t at = 0;
    for (int64_t b = 0; b < n; ++b)
        for (size_t r = 0; r < run_bytes_.size(); ++r) {
            const uint64_t bytes = run_bytes_[r];
            const int64_t slot = slot_of_block_[(size_t) (first + b)];
            if (slot < 0) throw std::logic_error("gather an evicted KV block");
            const uint8_t* src = runs[r].data + (uint64_t) slot * bytes;
            std::memcpy(dst + at, src, (size_t) bytes);
            at += (size_t) bytes;
        }
}

void KvDiskPager::scatter_block(int64_t block, int64_t cache_slot, const uint8_t* src,
                                const std::vector<KvDiskRun>& runs) const {
    // `src` already points at THIS block's byte run inside the group payload (the caller adds the block's
    // offset), so it starts at run 0's first byte. Skipping a whole block here, as an earlier revision did, made the
    // writer and the reader agree on a WRONG offset: a group round-tripped perfectly while every block's bytes sat
    // 4,224 bytes away from where the checksum said they were, and a torn payload went unnoticed for that reason.
    (void) block;
    size_t at = 0;
    for (size_t r = 0; r < run_bytes_.size(); ++r) {
        const uint64_t bytes = run_bytes_[r];
        uint8_t* dst = runs[r].data + (uint64_t) cache_slot * bytes;
        std::memcpy(dst, src + at, (size_t) bytes);
        at += (size_t) bytes;
    }
}

bool KvDiskPager::load_block(int64_t block, int64_t cache_slot, const std::vector<KvDiskRun>& runs,
                             std::string& error) {
    const int64_t group = block / kBlocksPerGroup;
    uint32_t valid = 0;
    uint64_t expected = 0;
    if (!read_entry(group, valid, expected, error)) return false;
    if (valid == 0) {
        error = "KV disk: read an unpublished group";
        return false;
    }
    if (!read_exact(payload_fd_, payload_offset_ + (uint64_t) group * group_bytes(), io_.data(), io_.size(), "group",
                    error))
        return false;
    if (crc32(io_.data(), io_.size()) != expected) {
        ++stats_.checksum_errors;
        error = "KV disk: group checksum mismatch";
        return false;
    }
    scatter_block(block, cache_slot, io_.data() + (size_t) ((block % kBlocksPerGroup) * block_bytes_), runs);
    ++stats_.reads;
    stats_.read_bytes += io_.size();
    return true;
}

bool KvDiskPager::store_group(int64_t group, const std::vector<KvDiskRun>& runs, std::string& error) {
    gather_group(group, io_.data(), runs);
    const uint64_t checksum = crc32(io_.data(), io_.size());
    if (payload_fd_ < 0) {
        error = std::string("KV disk: open payload write: ") + std::strerror(errno);
        return false;
    }
    if (!write_exact(payload_fd_, payload_offset_ + (uint64_t) group * group_bytes(), io_.data(), io_.size(), "group",
                     error))
        return false;
    if (!write_entry(group, 1, checksum, error)) return false;
    ++stats_.writes;
    stats_.write_bytes += io_.size();
    return true;
}

int64_t KvDiskPager::ensure(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error) {
    if (block < 0 || block >= blocks_) {
        error = "KV disk: block is outside the context";
        return -1;
    }
    int64_t slot = resident(block);
    if (slot >= 0) {
        CacheEntry& entry = cache_[(size_t) slot];
        entry.stamp = ++next_stamp_;
        return slot;
    }
    slot = victim(error);
    if (slot < 0) return -1;
    const CacheEntry old = cache_[(size_t) slot];
    if (old.block >= 0) {
        slot_of_block_[(size_t) old.block] = -1;
        ++stats_.evictions;
    }
    if (!load_block(block, slot, runs, error)) return -1;
    cache_[(size_t) slot] = {block, ++next_stamp_, 0};
    slot_of_block_[(size_t) block] = (int32_t) slot;
    return slot;
}

int64_t KvDiskPager::writable(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error) {
    const int64_t group = block / kBlocksPerGroup;
    const int64_t first = group * kBlocksPerGroup;
    const int64_t n = std::min<int64_t>(kBlocksPerGroup, blocks_ - first);

    bool group_started = false;
    for (int64_t b = first; b < first + n; ++b)
        if (resident(b) >= 0 || block_valid_[(size_t) b] != 0) group_started = true;

    // A fresh group is installed together, pinned, and kept resident until all
    // 32 blocks can be serialized in one aligned transfer.  On a rewind, import
    // the old group first so untouched cells survive invalidating the record.
    if (!group_started && group_building_[(size_t) group] == 0) {
        for (int64_t b = first; b < first + n; ++b) {
            if (b == block || resident(b) >= 0) continue;
            const int64_t slot = victim(error);
            if (slot < 0) return -1;
            const CacheEntry old = cache_[(size_t) slot];
            if (old.block >= 0) {
                slot_of_block_[(size_t) old.block] = -1;
                ++stats_.evictions;
            }
            cache_[(size_t) slot] = {b, ++next_stamp_, 1};
            slot_of_block_[(size_t) b] = (int32_t) slot;
        }
        group_building_[(size_t) group] = 1;
    } else {
        bool old_group = false;
        for (int64_t b = first; b < first + n; ++b)
            if (block_valid_[(size_t) b] != 0) old_group = true;
        if (old_group && group_building_[(size_t) group] == 0) {
            for (int64_t b = first; b < first + n; ++b)
                if (ensure(b, runs, error) < 0) return -1;
            group_building_[(size_t) group] = 1;
            for (int64_t b = first; b < first + n; ++b) block_valid_[(size_t) b] = 0;
        }
    }

    int64_t slot = resident(block);
    if (slot < 0) {
        slot = victim(error);
        if (slot < 0) return -1;
        const CacheEntry old = cache_[(size_t) slot];
        if (old.block >= 0) {
            slot_of_block_[(size_t) old.block] = -1;
            ++stats_.evictions;
        }
        cache_[(size_t) slot] = {block, ++next_stamp_, 0};
        slot_of_block_[(size_t) block] = (int32_t) slot;
    }
    CacheEntry& entry = cache_[(size_t) slot];
    entry.stamp = ++next_stamp_;
    entry.pins++;
    return slot;
}

bool KvDiskPager::publish(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error) {
    const int64_t slot = resident(block);
    if (slot < 0) {
        error = "KV disk: publish a nonresident block";
        return false;
    }
    CacheEntry& entry = cache_[(size_t) slot];
    if (entry.pins == 0) {
        error = "KV disk: publish an unpinned block";
        return false;
    }
    block_valid_[(size_t) block] = 1;
    ++stats_.published_blocks;

    const int64_t group = block / kBlocksPerGroup;
    const int64_t first = group * kBlocksPerGroup;
    const int64_t n = std::min<int64_t>(kBlocksPerGroup, blocks_ - first);
    for (int64_t b = first; b < first + n; ++b)
        if (!block_valid_[(size_t) b]) return true;

    // Every block in a complete group must remain in the bounded host cache so
    // the aligned group write is a single deterministic transfer.
    for (int64_t b = first; b < first + n; ++b)
        if (resident(b) < 0) {
            error = "KV disk: a complete group is no longer resident in the host cache";
            return false;
        }
    if (!store_group(group, runs, error)) return false;
    group_building_[(size_t) group] = 0;
    for (int64_t b = first; b < first + n; ++b) {
        const int64_t s = resident(b);
        if (s >= 0) cache_[(size_t) s].pins = 0;
    }
    return true;
}

namespace {
std::string g_kv_disk_path;
int64_t g_kv_disk_host_blocks = 0;
}

void qsa_set_kv_disk(const std::string& path, int64_t host_blocks_per_layer) {
    g_kv_disk_path = path;
    g_kv_disk_host_blocks = host_blocks_per_layer;
}

bool qsa_kv_disk_enabled() { return !g_kv_disk_path.empty(); }
int64_t qsa_kv_disk_host_blocks() { return g_kv_disk_host_blocks; }
const std::string& qsa_kv_disk_path() { return g_kv_disk_path; }

}  // namespace strata::core
