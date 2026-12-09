// src/platform/direct_file_timeout_test.cpp - the storage read's bounded wait.
//
// A read that never completes (a wedged drive) must not hang the reader forever: `DirectFile::wait` with a
// negative timeout used to wait without a deadline.  The fault injection needs no device: the test waits for a
// completion that is never submitted, which is the state a wedged drive leaves behind (the read is in flight and
// nothing comes back).
//
// The success path is checked too: a read that does complete is still delivered, and it is delivered promptly.
//
// This test is HOST SAFE.  It is registered as the CTest target direct_file_timeout_test (CMakeLists.txt) and can
// also be built and run directly with:
//
//   c++ -std=c++20 -Iinclude src/platform/direct_file_timeout_test.cpp src/platform/direct_file.cpp \
//       -o build/direct_file_timeout_test && build/direct_file_timeout_test
#include "strata/platform/direct_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::platform;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

}  // namespace

int main() {
    // A short deadline, so the test does not wait the production default.
    set_env("STRATA_IO_TIMEOUT_MS", "400");

    const std::string path = "direct_file_timeout_test.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) { std::printf("cannot write the test file\n"); return 100; }
        std::vector<char> page(4096, 'x');
        if (std::fwrite(page.data(), 1, page.size(), f) != page.size()) { std::fclose(f); return 101; }
        std::fclose(f);
    }

    DirectFile file;
    std::string err;
    if (!file.open(path, err)) { std::printf("cannot open the test file: %s\n", err.c_str()); return 102; }
    if (!file.is_open() || file.size() != 4096) { std::printf("the test file is not the size the test expects\n"); return 103; }

    // 1. The bounded wait: nothing was submitted, so no completion can arrive.  The unbounded request must come
    //    back inside its deadline with no completion, instead of waiting forever.
    {
        Completion got[8];
        const int64_t t0 = now_ms();
        const int n = file.wait(got, 8, -1);   // the unbounded request: it is bounded now
        const int64_t dt = now_ms() - t0;
        if (n != 0) { std::printf("the wait returned %d completions that were never submitted\n", n); return 104; }
        if (dt < 300) { std::printf("the wait gave up after %lld ms, before its deadline\n", (long long)dt); return 105; }
        if (dt > 10000) { std::printf("the wait took %lld ms, past its deadline\n", (long long)dt); return 106; }
        std::printf("direct_file_timeout: the unbounded wait returned after %lld ms with %d completions\n",
                    (long long)dt, n);
    }

    // 2. The success path: a read that completes is still delivered, and it is delivered promptly.
    {
        void* buf = DirectFile::alloc_aligned(4096);
        if (buf == nullptr) { std::printf("cannot allocate the read buffer\n"); return 107; }
        if (!file.submit(0, buf, 4096, 7, err)) { std::printf("submit failed: %s\n", err.c_str()); return 108; }
        Completion got[8];
        const int64_t t0 = now_ms();
        const int n = file.wait(got, 8, 10000);
        const int64_t dt = now_ms() - t0;
        if (n != 1) { std::printf("the wait returned %d completions for one read\n", n); return 109; }
        if (got[0].tag != 7 || !got[0].ok || got[0].bytes != 4096) {
            std::printf("the completion is not the read's: tag %llu ok %d bytes %u\n",
                        (unsigned long long) got[0].tag, (int) got[0].ok, got[0].bytes);
            return 110;
        }
        if (dt > 10000) { std::printf("the completion took %lld ms\n", (long long)dt); return 111; }
        DirectFile::free_aligned(buf);
        std::printf("direct_file_timeout: the completion path still delivers (%d completion in %lld ms)\n", n,
                    (long long)dt);
    }

    file.close();
    std::remove(path.c_str());
    return 0;
}
