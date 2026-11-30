#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// One contiguous run inside a KV block.  A block is the concatenation of these
/// runs in this order, exactly as `kv_block_bytes()` defines it for a format.
struct KvDiskRun {
    uint8_t* data = nullptr;
    uint64_t bytes = 0;
};

/// Bounded host cache plus an immutable-group backing file for one QSA layer.
///
/// The file is deliberately not a whole-session checkpoint.  It is a block
/// addressable cold tier: a block is written once its fourth cell is complete,
/// and a read always covers the containing 32-block group.  For INT8 QSA the
/// group is 32 * 4,224 = 135,168 bytes, exactly 33 * 4,096, so an O_DIRECT
/// payload transfer needs no padding.
class KvDiskPager {
public:
    struct Stats {
        uint64_t reads = 0;
        uint64_t read_bytes = 0;
        uint64_t writes = 0;
        uint64_t write_bytes = 0;
        uint64_t evictions = 0;
        uint64_t published_blocks = 0;
        uint64_t checksum_errors = 0;
    };

    KvDiskPager(const std::string& path, int64_t blocks, int64_t host_blocks,
                const std::vector<uint64_t>& run_bytes);
    ~KvDiskPager();

    KvDiskPager(const KvDiskPager&) = delete;
    KvDiskPager& operator=(const KvDiskPager&) = delete;

    /// Forget the conversation, truncate the backing file, and write a fresh header.
    bool reset(std::string& error);

    /// Open and validate an existing backing file without changing it.
    bool open(std::string& error);

    /// Make a completed disk block readable in the host cache.  Returns its host
    /// cache slot, or -1 after setting `error`.
    int64_t ensure(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error);

    /// Make an append target resident without importing its old published bytes as
    /// authoritative.  A rewind first imports the old block, then invalidates it.
    int64_t writable(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error);

    /// Record that a block's fourth cell has been written.  The containing group is
    /// flushed when every one of its blocks is complete.
    bool publish(int64_t block, const std::vector<KvDiskRun>& runs, std::string& error);

    int64_t blocks() const { return blocks_; }
    int64_t host_blocks() const { return host_blocks_; }
    int32_t slot_for(int64_t block) const { return slot_of_block_[(size_t) block]; }
    uint64_t group_bytes() const { return block_bytes_ * kBlocksPerGroup; }
    const Stats& stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

private:
    static constexpr int64_t kBlocksPerGroup = 32;
    static constexpr uint64_t kHeaderSize = 4096;
    static constexpr uint64_t kEntryBytes = 32;

    struct CacheEntry {
        int64_t block = -1;
        int64_t stamp = 0;
        uint32_t pins = 0;
    };

    int64_t victim(std::string& error) const;
    int64_t resident(int64_t block) const;
    bool load_block(int64_t block, int64_t cache_slot, const std::vector<KvDiskRun>& runs,
                    std::string& error);
    bool store_group(int64_t group, const std::vector<KvDiskRun>& runs, std::string& error);
    bool read_exact(int fd, uint64_t offset, void* dst, size_t bytes, const char* what, std::string& error) const;
    bool write_exact(int fd, uint64_t offset, const void* src, size_t bytes, const char* what, std::string& error) const;
    bool read_entry(int64_t group, uint32_t& valid, uint64_t& checksum, std::string& error) const;
    bool write_entry(int64_t group, uint32_t valid, uint64_t checksum, std::string& error);
    void gather_group(int64_t group, uint8_t* dst, const std::vector<KvDiskRun>& runs) const;
    void scatter_block(int64_t block, int64_t cache_slot, const uint8_t* src,
                       const std::vector<KvDiskRun>& runs) const;

    std::string path_;
    int64_t blocks_ = 0;
    int64_t host_blocks_ = 0;
    int64_t groups_ = 0;
    uint64_t block_bytes_ = 0;
    std::vector<uint64_t> run_bytes_;
    std::vector<uint8_t> io_;
    std::vector<CacheEntry> cache_;
    std::vector<uint32_t> block_valid_;
    std::vector<int32_t> slot_of_block_;
    std::vector<uint8_t> group_building_;
    int64_t next_stamp_ = 0;
    /// Where the header says the group directory and the payload start. Read back from the header on open and
    /// written by reset, so the reader and the writer share ONE source of truth about the file layout instead of
    /// each recomputing it (which is how a corrupt header could pass as a clean one).
    uint64_t entries_offset_ = 0;
    uint64_t payload_offset_ = 0;
    int meta_fd_ = -1;
    int payload_fd_ = -1;
    Stats stats_;
};

/// Global opt-in configuration.  It is set before QSA states are sized.
void qsa_set_kv_disk(const std::string& path, int64_t host_blocks_per_layer);
bool qsa_kv_disk_enabled();
int64_t qsa_kv_disk_host_blocks();
const std::string& qsa_kv_disk_path();

/// The pagers' counters summed over every layer this session created. A run that claims to have used the cold tier
/// must show reads (and evictions, in the small-window arm) here: output equality alone cannot tell the disk path
/// from the RAM path it replaced.
struct KvDiskTotals {
    uint64_t reads = 0, writes = 0, evictions = 0, published_blocks = 0, checksum_errors = 0;
    uint64_t read_bytes = 0, write_bytes = 0;
};
KvDiskTotals qsa_kv_disk_totals();
/// One line on stderr with the same numbers; `tag` names the phase ("start", "end", a request).
void qsa_kv_disk_report(const char* tag);
/// Zeroes every pager's counters, so the next report describes ONE sequence.
void qsa_kv_disk_reset_totals();

}  // namespace strata::core
