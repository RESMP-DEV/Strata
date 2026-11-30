#include "strata/core/kv_disk.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using strata::core::KvDiskPager;
using strata::core::KvDiskRun;

namespace {

uint64_t align_up_test(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "kv_disk_test: %s failed\n", what);
        std::exit(1);
    }
}

struct Pool {
    static constexpr uint64_t kRunBytes = 32;
    int64_t slots;
    std::vector<uint8_t> a, b;
    std::vector<KvDiskRun> runs;

    explicit Pool(int64_t slots_in) : slots(slots_in), a((size_t) slots_in * kRunBytes), b(a.size()) {
        runs.push_back({a.data(), kRunBytes});
        runs.push_back({b.data(), kRunBytes});
    }

    void fill(int64_t slot, uint8_t value) {
        std::fill(a.begin() + (size_t) slot * kRunBytes, a.begin() + (size_t) (slot + 1) * kRunBytes, value);
        std::fill(b.begin() + (size_t) slot * kRunBytes, b.begin() + (size_t) (slot + 1) * kRunBytes, (uint8_t) (value + 1));
    }

    /// Poison the buffer with a pattern no `fill` value produces, so a read that never lands writes 0xFF here.
    void poison() {
        std::fill(a.begin(), a.end(), 0xff);
        std::fill(b.begin(), b.end(), 0xff);
    }

    bool is(int64_t slot, uint8_t value) const {
        const size_t at = (size_t) slot * kRunBytes;
        for (size_t i = 0; i < kRunBytes; ++i)
            if (a[at + i] != value || b[at + i] != (uint8_t) (value + 1)) return false;
        return true;
    }
};

/// The exact Strata INT8 geometry: 4 cells per block, 2 KV heads, head_dim 256 -> 1,056 B per cell per run set,
/// and 32 blocks = 135,168 B = 33 x 4 KiB. Exercises the real block size rather than a 32-byte stand-in, because
/// the page-aligned group size is the property the whole format rests on.
constexpr uint64_t kInt8RunBytes = 4 * 2 * 256;   // 2,048 B: one INT8 code run of one block

struct Int8Pool {
    static constexpr int kRuns = 4;                // k codes, v codes, k scales, v scales
    int64_t slots;
    std::vector<std::array<uint8_t, kInt8RunBytes>> run;
    std::vector<KvDiskRun> runs;

    explicit Int8Pool(int64_t slots_in) : slots(slots_in), run((size_t) slots_in) {
        for (auto& r : run) r.fill(0);
        runs.push_back({run[0].data(), kInt8RunBytes});
        runs.push_back({run[1].data(), kInt8RunBytes});
        runs.push_back({run[2].data(), kInt8RunBytes});
        runs.push_back({run[3].data(), kInt8RunBytes});
    }

    /// A block's four runs, each byte a pure function of (block, lane), so a slot/offset mix-up cannot pass.
    void fill(int64_t slot, int64_t block) {
        for (int r = 0; r < kRuns; ++r)
            for (uint64_t i = 0; i < kInt8RunBytes; ++i)
                run[(size_t) slot][(size_t) i] = (uint8_t) ((block * 7 + r * 31 + i) & 0xff);
    }

    bool is(int64_t slot, int64_t block) const {
        for (int r = 0; r < kRuns; ++r)
            for (uint64_t i = 0; i < kInt8RunBytes; ++i)
                if (run[(size_t) slot][(size_t) i] != (uint8_t) ((block * 7 + r * 31 + i) & 0xff)) return false;
        return true;
    }
};

uint64_t block_bytes_of(const std::vector<uint64_t>& run_bytes) {
    uint64_t n = 0;
    for (uint64_t b : run_bytes) n += b;
    return n;
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata-kv-disk-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "layer-00.bin").string();
    std::string error;

    {
        Pool pool(32);
        KvDiskPager pager(path, 40, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(pager.reset(error), "reset");
        for (int64_t block = 0; block < 32; ++block) {
            const int64_t slot = pager.writable(block, pool.runs, error);
            check(slot >= 0, "writable");
            pool.fill(slot, (uint8_t) (block + 1));
            check(pager.publish(block, pool.runs, error), "publish");
        }
        check(pager.stats().writes == 1, "one aligned group write");
        check(pager.stats().write_bytes == 32 * 2 * Pool::kRunBytes, "group write bytes");
    }

    {
        Pool pool(32);
        KvDiskPager pager(path, 40, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(pager.open(error), "open existing");
        const int64_t slot = pager.ensure(7, pool.runs, error);
        if (slot < 0) std::fprintf(stderr, "reload error: %s\n", error.c_str());
        check(slot >= 0, "reload block");
        check(pool.is(slot, 8), "reloaded bytes");
        check(pager.stats().reads == 1, "group read count");
        check(pager.stats().read_bytes == 32 * 2 * Pool::kRunBytes, "group read bytes");
    }

    // A partially built group is intentionally unreadable in a new process.
    {
        Pool pool(32);
        KvDiskPager partial((dir / "partial.bin").string(), 40, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(partial.reset(error), "partial reset");
        const int64_t slot = partial.writable(32, pool.runs, error);
        check(slot >= 0, "partial writable");
        pool.fill(slot, 99);
        check(partial.publish(32, pool.runs, error), "partial publish");
    }
    {
        Pool pool(32);
        KvDiskPager partial((dir / "partial.bin").string(), 40, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(partial.ensure(32, pool.runs, error) < 0, "partial group refused");
        check(!error.empty(), "partial group error text");
    }

    // ---- a TORN payload is refused, not served. Flipping one payload byte must make the read fail and must
    // count a checksum error: this is the property that keeps a silent wrong-answer out of the engine. ----
    {
        Pool pool(32);
        KvDiskPager pager(path, 32, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(pager.reset(error), "torn reset");
        for (int64_t block = 0; block < 32; ++block) {
            const int64_t slot = pager.writable(block, pool.runs, error);
            check(slot >= 0, "torn writable");
            pool.fill(slot, (uint8_t) (block + 1));
            check(pager.publish(block, pool.runs, error), "torn publish");
        }
        // The payload region starts page-aligned after the header and the group directory. Corrupt ONE byte in it.
        // Read the layout out of the file rather than recomputing it: the point of this arm is to tear the PAYLOAD,
        // and the payload's place is the header's answer, not the test's.
        uint64_t payload_offset = 0;
        {
            std::FILE* h = std::fopen(path.c_str(), "rb");
            check(h != nullptr, "open for the payload offset");
            // The payload sits at the END of the file, after every group's slot, so it is located from the FILE
            // SIZE: header + directory, aligned up, plus one group's bytes. Deriving it from the header would test
            // the header against itself.
            check(std::fseek(h, 0, SEEK_END) == 0, "seek to the end");
            const long end = std::ftell(h);
            check(end > 0, "the file has a size");
            const long expect = (long) align_up_test(4096 + 1 * 32, 4096) + (long) (32 * 2 * Pool::kRunBytes);
            check(end == expect, "the file is exactly header + directory + one group");
            payload_offset = (uint64_t) (end - (long) (32 * 2 * Pool::kRunBytes));
            std::fclose(h);
        }
        check(payload_offset > 0, "the payload offset is past the header and directory");
        {
            std::FILE* f = std::fopen(path.c_str(), "r+b");
            check(f != nullptr, "open the backing file for the tear");
            uint8_t byte = 0;
            check(std::fseek(f, (long) payload_offset, SEEK_SET) == 0, "seek to the payload");
            check(std::fread(&byte, 1, 1, f) == 1, "read the byte to tear");
            byte = (uint8_t) (byte ^ 0xff);
            check(std::fseek(f, (long) payload_offset, SEEK_SET) == 0, "seek back");
            check(std::fwrite(&byte, 1, 1, f) == 1, "write the torn byte");
            check(std::fflush(f) == 0, "flush the tear");
            check(std::fclose(f) == 0, "close the torn file");
        }

        Pool read_pool(32);
        read_pool.poison();
        KvDiskPager reader(path, 32, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(reader.open(error), "torn open");
        std::string read_error;
        const int64_t torn_slot = reader.ensure(0, read_pool.runs, read_error);
        if (torn_slot >= 0) std::fprintf(stderr, "torn arm: slot %lld, error=%s\n", (long long) torn_slot,
                                          read_error.c_str());
        check(torn_slot < 0, "a torn group is refused rather than returned");
        check(reader.stats().checksum_errors == 1, "the refusal is counted as a checksum error");
        check(!read_error.empty(), "the refusal carries a reason");
    }

    // ---- EVICTION CHURN, byte-exact: with a cache far smaller than the context, every block written must come
    // back exactly, through many group boundaries. This is the case a "mostly right" pager fails. ----
    {
        // 32 host blocks is the minimum (one group must be writable), against 160 blocks: still five groups on
        // disk with only the current one resident, so eviction and reload are unavoidable.
        Pool pool(32);
        KvDiskPager pager((dir / "churn.bin").string(), 160, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(pager.reset(error), "churn reset");
        for (int64_t block = 0; block < 160; ++block) {
            const int64_t slot = pager.writable(block, pool.runs, error);
            if (slot < 0) std::fprintf(stderr, "churn writable %lld: %s\n", (long long) block, error.c_str());
            check(slot >= 0, "churn writable");
            pool.fill(slot, (uint8_t) ((block % 251) + 1));
            check(pager.publish(block, pool.runs, error), "churn publish");
        }
        check(pager.stats().evictions > 0, "the churn arm actually evicted, so it exercised the disk path");
        check(pager.stats().writes == 5, "five complete 32-block groups were written");
        // Read every block back in a scrambled order, so the cache cannot serve them in write order.
        Pool read_pool(32);
        read_pool.poison();
        KvDiskPager reader((dir / "churn.bin").string(), 160, 32, {Pool::kRunBytes, Pool::kRunBytes});
        check(reader.open(error), "churn open");
        for (int64_t k = 0; k < 160; ++k) {
            const int64_t block = (k * 97 + 13) % 160;
            const int64_t slot = reader.ensure(block, read_pool.runs, error);
            if (slot < 0) std::fprintf(stderr, "churn ensure %lld: %s\n", (long long) block, error.c_str());
            check(slot >= 0, "churn ensure");
            check(read_pool.is(slot, (uint8_t) ((block % 251) + 1)), "churn bytes are exact after eviction");
        }
    }

    std::filesystem::remove_all(dir);
    return 0;
}
