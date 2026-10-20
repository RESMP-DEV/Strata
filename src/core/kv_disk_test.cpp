#include "strata/core/kv_disk.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using strata::core::KvDiskPager;
using strata::core::KvDiskRun;

namespace {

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

    bool is(int64_t slot, uint8_t value) const {
        const size_t at = (size_t) slot * kRunBytes;
        for (size_t i = 0; i < kRunBytes; ++i)
            if (a[at + i] != value || b[at + i] != (uint8_t) (value + 1)) return false;
        return true;
    }
};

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

    std::filesystem::remove_all(dir);
    return 0;
}
