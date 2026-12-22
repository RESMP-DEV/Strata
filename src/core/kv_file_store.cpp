// src/core/kv_file_store.cpp - see include/strata/core/kv_file_store.hpp.
#include "strata/core/kv_file_store.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// O_DIRECT is the Linux flag for a transfer that bypasses the page cache. The system does not have to offer it:
// the flag is defined to 0 when it is missing, and a direct request then falls back to buffered I/O with the
// reason recorded. This is the precedent src/core/conversation_file.cpp:335 uses.
#ifndef O_DIRECT
#define O_DIRECT 0
#endif

// The L2 file store uses POSIX file calls (pread, pwrite, ftruncate). The Windows equivalents are not provided
// yet, so on Windows the store REFUSES every operation rather than compiling calls it cannot make. The tier is
// opt-in and off on Windows until this changes; the refusal is explicit so a caller knows why.
#ifndef STRATA_KV_FILE_STORE_POSIX
#if defined(_WIN32)
#define STRATA_KV_FILE_STORE_POSIX 0
#else
#define STRATA_KV_FILE_STORE_POSIX 1
#endif
#endif

namespace strata::core {

namespace {

constexpr uint64_t kHeaderSize = 4096;
constexpr uint64_t kEntryBytes = 40;
constexpr uint32_t kFormatVersion = 1;
/// The alignment a direct transfer needs: the memory, the file offset and the length are all multiples of it.
/// It is the same 4096 the store already aligns its payload area to (the payload offset is aligned up to 4096),
/// so a group that starts on that boundary needs no extra padding.
constexpr uint64_t kDirectAlign = 4096;

uint64_t crc32(const uint8_t* data, size_t bytes) {
    return kv_payload_checksum(data, bytes);
}

uint64_t align_up(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

/// Whether the operator asked for the direct path. The variable is off unless it is set to something that is not
/// a "no", so the default open is the same open as before.
bool direct_requested() {
    const char* value = std::getenv("STRATA_KV_STORE_DIRECT");
    if (value == nullptr || *value == '\0') return false;
    std::string text(value);
    for (char& c : text) c = (char) (c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    return text != "0" && text != "false" && text != "off" && text != "no";
}

/// A buffer aligned for a direct transfer. The kernel requires the memory itself to be aligned, so a plain
/// std::vector's storage is not enough.
class AlignedBuffer {
public:
    explicit AlignedBuffer(size_t bytes) {
#if STRATA_KV_FILE_STORE_POSIX
        // std::aligned_alloc needs the size to be a multiple of the alignment. The direct path only runs when
        // the group's size is a multiple of 4096, so the group's size is always such a multiple here.
        void* memory = std::aligned_alloc((size_t) kDirectAlign, bytes);
        data_ = static_cast<uint8_t*>(memory);
#elif defined(_WIN32)
        // Windows/MSVC omits std::aligned_alloc from <cstdlib>; match src/core/conversation_file.cpp.
        void* memory = _aligned_malloc(bytes, (size_t) kDirectAlign);
        data_ = static_cast<uint8_t*>(memory);
#else
        (void) bytes;
#endif
    }
    ~AlignedBuffer() {
#if STRATA_KV_FILE_STORE_POSIX
        std::free(data_);
#elif defined(_WIN32)
        _aligned_free(data_);
#endif
    }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    uint8_t* data() const { return data_; }

private:
    uint8_t* data_ = nullptr;
};

#pragma pack(push, 1)
struct Header {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    uint64_t session_id;
    int32_t layer;
    uint64_t geometry_id;
    uint64_t format_id;
    uint64_t blocks_per_group;
    uint64_t block_bytes;
    uint64_t group_bytes;
    uint64_t run_count;
    uint64_t max_groups;
    uint64_t groups;
    uint64_t entries_offset;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t reserved[4];
    uint64_t checksum;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 156, "the KV file header layout changed");

#pragma pack(push, 1)
struct GroupEntry {
    uint32_t valid;
    uint32_t epoch;
    uint64_t checksum;
    uint64_t written_at;
    uint64_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(GroupEntry) == kEntryBytes, "the KV group entry layout changed");

}  // namespace

uint64_t KvFileStore::payload_checksum(const void* data, size_t bytes) {
    return crc32(static_cast<const uint8_t*>(data), bytes);
}

void KvFileStore::close() {
#if STRATA_KV_FILE_STORE_POSIX
    if (fd_direct_ >= 0) {
        ::close(fd_direct_);
        fd_direct_ = -1;
    }
    if (fd_ >= 0) {
        // Closing the descriptor releases the exclusive writer lock: the lock lives on the open file
        // description, so every path that closes the file gives the file back to the next writer.
        ::close(fd_);
        fd_ = -1;
    }
#endif
    direct_ = false;
    entries_.clear();
}

void KvFileStore::leave_direct(const std::string& reason) {
#if STRATA_KV_FILE_STORE_POSIX
    if (fd_direct_ >= 0) {
        ::close(fd_direct_);
        fd_direct_ = -1;
    }
#endif
    direct_ = false;
    mode_note_ = "buffered I/O (" + reason + ")";
    std::fprintf(stderr, "kv file store: %s: %s\n", path_.c_str(), mode_note_.c_str());
}

bool KvFileStore::open(const std::string& path, const Identity& identity, const std::vector<KvBlockRun>& runs,
                       std::string& error) {
    close();
#if !STRATA_KV_FILE_STORE_POSIX
    (void) path;
    (void) identity;
    (void) runs;
    error = "kv file store: the local file store is not available on this platform";
    return false;
#else
    path_ = path;
    identity_ = identity;
    runs_ = runs;
    block_bytes_ = 0;
    for (const auto& run : runs_) {
        if (run.bytes == 0) {
            error = "kv file store: a run is empty";
            return false;
        }
        if (run.bytes % 16 != 0) {
            error = "kv file store: a run is not 16-byte aligned";
            return false;
        }
        block_bytes_ += run.bytes;
    }
    if (identity.blocks_per_group <= 0 || identity.group_bytes == 0) {
        error = "kv file store: the geometry is empty";
        return false;
    }
    if (identity.group_bytes != block_bytes_ * (uint64_t) identity.blocks_per_group) {
        error = "kv file store: the group's size does not match the runs";
        return false;
    }
    group_bytes_ = identity.group_bytes;

    std::error_code fs_error;
    const std::filesystem::path parent = std::filesystem::path(path_).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, fs_error);
    if (fs_error) {
        error = "kv file store: the directory could not be created: " + fs_error.message();
        return false;
    }

    // The default open is the same open as before: the direct path, when it is asked for, opens a SECOND
    // descriptor that carries only the group's payload, so these flags never change.
    buffered_open_flags_ = O_RDWR | O_CREAT | O_CLOEXEC;
    fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd_ < 0) {
        error = std::string("kv file store: the file could not be opened: ") + std::strerror(errno);
        return false;
    }

    // The store has ONE writer. The lock is taken without waiting, so a second engine that opens the same file
    // is refused with the path in the message instead of interleaving its writes with this one's. The lock
    // lives on the file, so it is given back on every path that closes the file, the error paths included.
    if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
        error = "kv file store: another writer holds " + path_ + "; refusing to open it";
        close();
        return false;
    }

    // The direct path is opt-in and off by default. The metadata (the header and the group directory) always
    // stays on the buffered descriptor, because a direct transfer needs an aligned length and the directory's
    // entry is 40 bytes. The group's payload is the only thing that can be transferred directly, and only when
    // the group's size is a multiple of 4096.
    mode_note_ = "buffered I/O";
    if (direct_requested()) {
        if (O_DIRECT == 0) {
            mode_note_ = "buffered I/O (this platform has no O_DIRECT)";
        } else if (group_bytes_ % kDirectAlign != 0) {
            mode_note_ = "buffered I/O (the group size is " + std::to_string(group_bytes_) +
                         " B, which is not a multiple of 4096, so a direct transfer cannot be aligned)";
        } else {
            fd_direct_ = ::open(path_.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC);
            if (fd_direct_ < 0) {
                mode_note_ = std::string("buffered I/O (the filesystem refused a direct descriptor: ") +
                             std::strerror(errno) + ")";
            } else {
                direct_ = true;
                mode_note_ = "direct I/O";
            }
        }
    }
    std::fprintf(stderr, "kv file store: %s: %s\n", path_.c_str(), mode_note_.c_str());

    // The file is rewritten when it does not match this identity: a store of another geometry or format is not
    // readable here, and its bytes must not be served as if they were.
    Header header{};
    bool reuse = false;
    if (::pread(fd_, &header, sizeof(header), 0) == (ssize_t) sizeof(header) &&
        std::memcmp(header.magic, "STRATKV1", 8) == 0 && header.version == kFormatVersion &&
        header.header_size == kHeaderSize && header.session_id == identity.session_id &&
        header.layer == identity.layer && header.geometry_id == identity.geometry_id &&
        header.format_id == identity.format_id &&
        header.blocks_per_group == (uint64_t) identity.blocks_per_group &&
        header.block_bytes == block_bytes_ && header.group_bytes == group_bytes_ &&
        header.run_count == runs_.size()) {
        reuse = true;
    }

    if (reuse) {
        // The header is the single source of truth for the layout: the reader adopts ITS offsets.
        entries_offset_ = header.entries_offset;
        payload_offset_ = header.payload_offset;
        group_count_ = header.groups;
        for (uint64_t g = 0; g < group_count_; ++g) {
            GroupEntry entry{};
            if (::pread(fd_, &entry, sizeof(entry), (off_t) (entries_offset_ + g * kEntryBytes)) ==
                (ssize_t) sizeof(entry)) {
                if (entry.valid != 0) {
                    Entry one;
                    one.valid = entry.valid;
                    one.epoch = entry.epoch;
                    one.checksum = entry.checksum;
                    entries_[g] = one;
                }
            }
        }
        return true;
    }

    // A fresh file: a fixed header, then the group directory, then the payload area.
    if (::ftruncate(fd_, 0) != 0) {
        error = std::string("kv file store: the file could not be truncated: ") + std::strerror(errno);
        close();
        return false;
    }
    entries_offset_ = kHeaderSize;
    // The directory is a FIXED area, sized for every group the store can ever hold. A directory that grew with
    // the group count would put a later group's entry into an earlier group's payload.
    payload_offset_ = align_up(entries_offset_ + identity.max_groups * kEntryBytes, 4096);
    group_count_ = 0;   // the store grows as groups are written
    std::memcpy(header.magic, "STRATKV1", 8);
    header.version = kFormatVersion;
    header.header_size = (uint32_t) kHeaderSize;
    header.session_id = identity.session_id;
    header.layer = identity.layer;
    header.geometry_id = identity.geometry_id;
    header.format_id = identity.format_id;
    header.blocks_per_group = (uint64_t) identity.blocks_per_group;
    header.block_bytes = block_bytes_;
    header.group_bytes = group_bytes_;
    header.run_count = runs_.size();
    header.max_groups = identity.max_groups;
    header.groups = group_count_;
    header.entries_offset = entries_offset_;
    header.payload_offset = payload_offset_;
    header.payload_bytes = 0;
    header.checksum = crc32(reinterpret_cast<const uint8_t*>(&header), sizeof(header) - sizeof(header.checksum));
    if (::pwrite(fd_, &header, sizeof(header), 0) != (ssize_t) sizeof(header)) {
        error = std::string("kv file store: the header could not be written: ") + std::strerror(errno);
        close();
        return false;
    }
    return true;
#endif
}

bool KvFileStore::matches(const KvBlockKey& key) const {
    return key.session_id == identity_.session_id && key.geometry_id == identity_.geometry_id &&
           key.format_id == identity_.format_id && key.layer == identity_.layer;
}

uint64_t KvFileStore::group_index(const KvBlockKey& key) const {
    // The store holds ONE layer's groups, so the index is the group number itself. A key of another layer is
    // refused by `matches`, so a mixed index would only make the file's size explode.
    return (uint64_t) (uint32_t) key.group;
}

bool KvFileStore::contains(const KvBlockKey& key) const {
    if (!matches(key)) return false;
    const auto it = entries_.find(group_index(key));
    return it != entries_.end() && it->second.valid != 0 && it->second.epoch == key.epoch;
}

bool KvFileStore::read_exact(uint64_t offset, void* dst, size_t bytes, std::string& error) const {
#if !STRATA_KV_FILE_STORE_POSIX
    (void) offset;
    (void) dst;
    (void) bytes;
    error = "kv file store: the local file store is not available on this platform";
    return false;
#else
    size_t done = 0;
    auto* out = static_cast<uint8_t*>(dst);
    while (done < bytes) {
        const ssize_t got = ::pread(fd_, out + done, bytes - done, (off_t) (offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            error = std::string("kv file store: the read failed: ") + std::strerror(errno);
            return false;
        }
        if (got == 0) {
            error = "kv file store: the read failed: short read";
            return false;
        }
        done += (size_t) got;
    }
    return true;
#endif
}

bool KvFileStore::write_exact(uint64_t offset, const void* src, size_t bytes, std::string& error) {
#if !STRATA_KV_FILE_STORE_POSIX
    (void) offset;
    (void) src;
    (void) bytes;
    error = "kv file store: the local file store is not available on this platform";
    return false;
#else
    size_t done = 0;
    const auto* in = static_cast<const uint8_t*>(src);
    while (done < bytes) {
        const ssize_t put = ::pwrite(fd_, in + done, bytes - done, (off_t) (offset + done));
        if (put < 0) {
            if (errno == EINTR) continue;
            error = std::string("kv file store: the write failed: ") + std::strerror(errno);
            return false;
        }
        if (put == 0) {
            error = "kv file store: the write failed: short write";
            return false;
        }
        done += (size_t) put;
    }
    return true;
#endif
}

bool KvFileStore::read_group_bytes(uint64_t offset, void* dst, size_t bytes, std::string& error) {
#if !STRATA_KV_FILE_STORE_POSIX
    (void) offset;
    (void) dst;
    (void) bytes;
    error = "kv file store: the local file store is not available on this platform";
    return false;
#else
    // The group's payload goes through the direct descriptor when there is one, and through the buffered
    // descriptor otherwise. A filesystem that takes O_DIRECT at open but refuses the transfer (EINVAL) sends
    // the store back to buffered I/O, the way src/core/conversation_file.cpp:392 does.
    if (direct_) {
        size_t done = 0;
        auto* out = static_cast<uint8_t*>(dst);
        while (done < bytes) {
            const ssize_t got = ::pread(fd_direct_, out + done, bytes - done, (off_t) (offset + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL) {
                    leave_direct("the filesystem refused the direct transfer");
                    break;
                }
                error = std::string("kv file store: the read failed: ") + std::strerror(errno);
                return false;
            }
            if (got == 0) {
                error = "kv file store: the read failed: short read";
                return false;
            }
            done += (size_t) got;
        }
        if (done == bytes) return true;
    }
    return read_exact(offset, dst, bytes, error);
#endif
}

bool KvFileStore::write_group_bytes(uint64_t offset, const void* src, size_t bytes, std::string& error) {
#if !STRATA_KV_FILE_STORE_POSIX
    (void) offset;
    (void) src;
    (void) bytes;
    error = "kv file store: the local file store is not available on this platform";
    return false;
#else
    if (direct_) {
        size_t done = 0;
        const auto* in = static_cast<const uint8_t*>(src);
        while (done < bytes) {
            const ssize_t put = ::pwrite(fd_direct_, in + done, bytes - done, (off_t) (offset + done));
            if (put < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL) {
                    leave_direct("the filesystem refused the direct transfer");
                    break;
                }
                error = std::string("kv file store: the write failed: ") + std::strerror(errno);
                return false;
            }
            if (put == 0) {
                error = "kv file store: the write failed: short write";
                return false;
            }
            done += (size_t) put;
        }
        if (done == bytes) return true;
    }
    return write_exact(offset, src, bytes, error);
#endif
}

bool KvFileStore::read_entry(uint64_t group, Entry& entry, std::string& error) const {
    GroupEntry raw{};
    if (!read_exact(entries_offset_ + group * kEntryBytes, &raw, sizeof(raw), error)) return false;
    entry.valid = raw.valid;
    entry.epoch = raw.epoch;
    entry.checksum = raw.checksum;
    return true;
}

bool KvFileStore::write_entry(uint64_t group, const Entry& entry, std::string& error) {
    GroupEntry raw{};
    raw.valid = entry.valid;
    raw.epoch = entry.epoch;
    raw.checksum = entry.checksum;
    raw.written_at = (uint64_t) time(nullptr);
    if (!write_exact(entries_offset_ + group * kEntryBytes, &raw, sizeof(raw), error)) return false;
    return true;
}

bool KvFileStore::get(const KvBlockRequest& request, std::string& error) {
    ++reads_;
    if (fd_ < 0) {
        error = "kv file store: the store is closed";
        return false;
    }
    if (!matches(request.key)) {
        error = "kv file store: the key is not this store's geometry";
        return false;
    }
    const uint64_t group = group_index(request.key);
    const auto it = entries_.find(group);
    if (it == entries_.end() || it->second.valid == 0 || it->second.epoch != request.key.epoch) {
        // A group of an older epoch is absent, not stale data: a rewind must never read the bytes of the
        // sequence before it.
        error = "kv file store: the group is absent";
        return false;
    }
    if (request.dst == nullptr || request.bytes == 0) {
        error = "kv file store: the request has no destination";
        return false;
    }
    if (request.offset + request.bytes > group_bytes_) {
        error = "kv file store: the request runs past the group's payload";
        return false;
    }
    // The group's checksum covers the WHOLE group payload, so a partial read cannot verify it. A whole-group
    // read verifies; a partial read is refused, because an unverifiable read is exactly the torn read the
    // valid marker is there to prevent.
    if (request.offset != 0 || request.bytes != group_bytes_) {
        error = "kv file store: the group's checksum covers the whole group, so a partial read is refused";
        return false;
    }
    const uint64_t offset = payload_offset_ + group * group_bytes_;
    // A direct transfer needs an ALIGNED buffer, so the group's bytes are read into one when the direct path is
    // on, and into an ordinary vector when it is off.
    std::unique_ptr<AlignedBuffer> aligned;
    std::vector<uint8_t> plain;
    uint8_t* data = nullptr;
    if (direct_) {
        aligned = std::make_unique<AlignedBuffer>((size_t) request.bytes);
        if (aligned->data() != nullptr) {
            data = aligned->data();
        } else {
            leave_direct("the aligned buffer could not be allocated");
        }
    }
    if (data == nullptr) {
        plain.resize((size_t) request.bytes);
        data = plain.data();
    }
    if (!read_group_bytes(offset, data, (size_t) request.bytes, error)) return false;
    const uint64_t actual = crc32(data, (size_t) request.bytes);
    if (actual != it->second.checksum) {
        ++checksum_errors_;
        error = "kv file store: the group's checksum does not match";
        return false;
    }
    std::memcpy(request.dst, data, (size_t) request.bytes);
    return true;
}

bool KvFileStore::put(const KvBlockPut& put_request, std::string& error) {
    if (fd_ < 0) {
        error = "kv file store: the store is closed";
        return false;
    }
    if (!matches(put_request.key)) {
        error = "kv file store: the key is not this store's geometry";
        return false;
    }
    if (put_request.src == nullptr || put_request.bytes != group_bytes_) {
        error = "kv file store: the put is not one whole group";
        return false;
    }
    const uint64_t group = group_index(put_request.key);
    if (identity_.max_groups == 0 || group >= identity_.max_groups) {
        error = "kv file store: the group is past the store's directory capacity";
        return false;
    }
    if (group + 1 > group_count_) {
        // The store grows: the group directory and the payload area follow.
#if STRATA_KV_FILE_STORE_POSIX
        const uint64_t old_groups = group_count_;
#endif
        group_count_ = group + 1;
#if STRATA_KV_FILE_STORE_POSIX
        if (::ftruncate(fd_, (off_t) (payload_offset_ + group_count_ * group_bytes_)) != 0) {
            error = std::string("kv file store: the file could not be extended: ") + std::strerror(errno);
            group_count_ = old_groups;
            return false;
        }
        Header header{};
        if (::pread(fd_, &header, sizeof(header), 0) == (ssize_t) sizeof(header)) {
            header.groups = group_count_;
            header.payload_bytes = group_count_ * group_bytes_;
            header.checksum = crc32(reinterpret_cast<const uint8_t*>(&header), sizeof(header) - sizeof(header.checksum));
            if (::pwrite(fd_, &header, sizeof(header), 0) != (ssize_t) sizeof(header)) {
                error = std::string("kv file store: the header could not be updated: ") + std::strerror(errno);
                group_count_ = old_groups;
                return false;
            }
        }
#endif
    }

    // The payload first, and the valid marker only after it: a reader never sees a group whose marker is set but
    // whose payload is incomplete.
    const uint64_t offset = payload_offset_ + group * group_bytes_;
    if (direct_) {
        // A direct transfer needs an ALIGNED buffer AND an aligned length, so the group's bytes are copied into
        // one first. The group's size is a multiple of 4096 in the direct path, so the length is aligned too.
        std::unique_ptr<AlignedBuffer> aligned = std::make_unique<AlignedBuffer>((size_t) put_request.bytes);
        if (aligned->data() != nullptr) {
            std::memcpy(aligned->data(), put_request.src, (size_t) put_request.bytes);
            if (!write_group_bytes(offset, aligned->data(), (size_t) put_request.bytes, error)) return false;
        } else {
            leave_direct("the aligned buffer could not be allocated");
            if (!write_exact(offset, put_request.src, (size_t) put_request.bytes, error)) return false;
        }
    } else {
        if (!write_exact(offset, put_request.src, (size_t) put_request.bytes, error)) return false;
    }
    // The payload must be durable BEFORE the valid marker is committed, so a reader never sees a group whose
    // marker is set but whose payload is incomplete.
#if STRATA_KV_FILE_STORE_POSIX
    if (::fsync(fd_) != 0) {
        error = std::string("kv file store: the payload could not be flushed: ") + std::strerror(errno);
        return false;
    }
#endif
    Entry entry;
    entry.valid = 1;
    entry.checksum = put_request.checksum;
    entry.epoch = put_request.key.epoch;
    if (!write_entry(group, entry, error)) return false;
    entries_[group] = entry;
    ++writes_;
    return true;
}

bool KvFileStore::invalidate(const KvBlockKey& key, std::string& error) {
    if (fd_ < 0) {
        error = "kv file store: the store is closed";
        return false;
    }
    if (!matches(key)) {
        error = "kv file store: the key is not this store's geometry";
        return false;
    }
    const uint64_t group = group_index(key);
    const auto it = entries_.find(group);
    if (it == entries_.end() || it->second.valid == 0) {
        error = "kv file store: the group is absent";
        return false;
    }
    Entry entry;
    entry.valid = 0;
    entry.checksum = it->second.checksum;
    entry.epoch = it->second.epoch;
    if (!write_entry(group, entry, error)) return false;
    entries_[group] = entry;
    return true;
}

}  // namespace strata::core
