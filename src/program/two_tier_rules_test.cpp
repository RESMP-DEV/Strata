// Host-only C++20 unit tests for two-tier asymmetric PCIe split rules (no GPU required).
#include "strata/program/split_rules.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::program::split_rules;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "two_tier_rules_test FAIL line %d: %s\n", __LINE__, #cond);    \
            return 1;                                                                           \
        }                                                                                       \
        ++checks;                                                                               \
    } while (0)

static bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

int main() {
    int checks = 0;

    // 1. helper_stream_cap: >= 4x slower helper/peer disables streaming; symmetric/unknown/reverse keep base_frac.
    CHECK(near(helper_stream_cap(26.0, 2.9, 0.35), 0.0));
    CHECK(near(helper_stream_cap(26.0, 2.9, 0.45), 0.0));
    CHECK(near(helper_stream_cap(26.0, 6.5, 0.35), 0.0));     // exact 4.0x boundary
    CHECK(near(helper_stream_cap(26.0, 6.6, 0.35), 0.35));    // below 4.0x stays active
    CHECK(near(helper_stream_cap(26.0, 13.0, 0.41), 0.41));   // x8 beside x16 stays active
    CHECK(near(helper_stream_cap(26.0, 26.0, 0.35), 0.35));   // symmetric
    CHECK(near(helper_stream_cap(2.9, 26.0, 0.35), 0.35));    // slow primary -> fast helper stays active
    CHECK(near(helper_stream_cap(0.0, 2.9, 0.35), 0.35));     // unknown primary
    CHECK(near(helper_stream_cap(26.0, 0.0, 0.35), 0.35));    // unknown helper
    CHECK(near(helper_stream_cap(-1.0, 2.9, 0.35), 0.35));    // probe failed

    // 2. pcie_auto_split_floor: allows floors down to 0.04 when probed < 0.10; preserves 0.10 otherwise.
    CHECK(near(pcie_auto_split_floor(0.08), 0.08));   // Gen3 x4 ~2.9 GB/s probed frac
    CHECK(near(pcie_auto_split_floor(0.05), 0.05));
    CHECK(near(pcie_auto_split_floor(0.04), 0.04));
    CHECK(near(pcie_auto_split_floor(0.02), 0.04));   // clamped at 0.04 floor
    CHECK(near(pcie_auto_split_floor(0.001), 0.04));
    CHECK(near(pcie_auto_split_floor(0.10), 0.10));   // >= 0.10 preserves 0.10
    CHECK(near(pcie_auto_split_floor(0.25), 0.10));
    CHECK(near(pcie_auto_split_floor(0.55), 0.10));
    CHECK(near(pcie_auto_split_floor(0.0), 0.10));    // unprobed/invalid preserves 0.10
    CHECK(near(pcie_auto_split_floor(-1.0), 0.10));

    // 3. link_miss_scale: relative miss cost penalty from >= 4x link asymmetry, capped at 64x.
    {
        const std::vector<double> sym = link_miss_scale({26.0, 26.0});
        CHECK(near(sym[0], 1.0) && near(sym[1], 1.0));

        const std::vector<double> mod = link_miss_scale({26.0, 13.0});
        CHECK(near(mod[0], 1.0) && near(mod[1], 1.0));

        const std::vector<double> asym = link_miss_scale({2.9, 26.0});
        CHECK(near(asym[1], 1.0) && asym[0] > 8.9 && asym[0] < 9.0);

        const std::vector<double> rev = link_miss_scale({26.0, 2.9});
        CHECK(near(rev[0], 1.0) && rev[1] > 8.9 && rev[1] < 9.0);

        const std::vector<double> cap = link_miss_scale({26.0, 0.2, -1.0});
        CHECK(near(cap[0], 1.0) && near(cap[1], 64.0) && near(cap[2], 1.0));

        const std::vector<double> none = link_miss_scale({-1.0, 0.0});
        CHECK(near(none[0], 1.0) && near(none[1], 1.0));
    }

    std::printf("two_tier_rules_test OK (%d checks)\n", checks);
    return 0;
}
