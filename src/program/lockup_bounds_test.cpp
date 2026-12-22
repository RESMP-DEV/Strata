// src/program/lockup_bounds_test.cpp - the engine's bounded waits (the request path).
//
// The engine's program TU (src/program/generate.cpp) is compiled into this test, so the classes under test are the
// ones the engine runs: JobThread (the adaptive tier's background job) and StageThreads (the checkpoint's stage
// threads), and the helper is the engine's own bounded CUDA event wait.  The TU's entry point is renamed, so the
// test provides its own main.
//
// The fault injection needs no wedge: a job that waits for a signal nobody sends, and a CUDA stream held by a host
// function that never returns.  Every wait under test must come back with an error inside its deadline, and the
// teardown must not hang on the thread that never returns.
//
// This test needs a CUDA-capable host: the TU it compiles includes the CUDA runtime headers.  It is registered in
// CMakeLists.txt as the CTest target lockup_bounds_test.
#define main strata_generate_program_main
#include "generate.cpp"
#undef main

#ifndef CUDA_CB
// The host compiler has no __host__ __device__ qualifier: the CUDA headers define CUDA_CB only under __CUDACC__,
// and this TU is compiled by the host compiler, not by nvcc.
#define CUDA_CB
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>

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

/// The signal a wedged job waits for.  It is shared, so a job that outlives the test's scope (a detached one) never
/// reads a dead reference.
using Release = std::shared_ptr<std::atomic<bool>>;

/// A job that never finishes until the test releases it: the fault injection for "the awaited event never fires".
void wedged_job(const Release& release) {
    while (!release->load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

/// The same, as a CUDA host function: it holds the stream, so the event recorded behind it never completes.
void CUDA_CB wedged_host_fn(void* data) {
    wedged_job(*static_cast<Release*>(data));
}

int fail(int code, const char* what) {
    std::printf("lockup_bounds: %s\n", what);
    return code;
}

}  // namespace

int main() {
    // A short deadline, so the test does not wait the production default.
    set_env("STRATA_LOCKUP_TIMEOUT_MS", "400");

    // 1. The adaptive tier's job: a job that never returns must end the wait with an error, not hang the request.
    {
        JobThread job;
        Release release = std::make_shared<std::atomic<bool>>(false);
        job.post([release] { wedged_job(release); });
        const int64_t t0 = now_ms();
        const bool finished = job.wait(300);
        const int64_t dt = now_ms() - t0;
        if (finished) return fail(110, "the wait reported a job that never finished as finished");
        if (dt < 250) return fail(111, "the wait gave up before its deadline");
        if (dt > 10000) return fail(112, "the wait ran past its deadline");
        std::printf("lockup_bounds: the wedged job ended the wait after %lld ms\n", (long long) dt);
        release->store(true, std::memory_order_release);   // the job ends, so the teardown joins it
        for (int i = 0; i < 200 && !job.idle(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // 2. The same, with a job that is never released: the teardown must not hang on it either.
    {
        JobThread job;
        Release release = std::make_shared<std::atomic<bool>>(false);
        job.post([release] { wedged_job(release); });
        if (job.wait(300)) return fail(120, "the wait reported a job that never finished as finished");
        const int64_t t0 = now_ms();
        {   // the destructor waits (bounded) and detaches the thread that never returns
        }
        const int64_t dt = now_ms() - t0;
        if (dt > 10000) return fail(121, "the teardown hung on a job that never returned");
        std::printf("lockup_bounds: the teardown of a wedged job took %lld ms\n", (long long) dt);
        release->store(true, std::memory_order_release);
    }

    // 3. The checkpoint's stage threads: a stage that never returns must end the round with an error.
    {
        StageThreads stages;
        Release release = std::make_shared<std::atomic<bool>>(false);
        const int64_t t0 = now_ms();
        const bool ok = stages.run(2, [release](size_t k) {
            if (k == 1) wedged_job(release);   // the stage thread wedges; the calling thread's stage returns
        }, 300);
        const int64_t dt = now_ms() - t0;
        if (ok) return fail(130, "the round reported a stage that never finished as finished");
        if (dt < 250) return fail(131, "the round gave up before its deadline");
        if (dt > 10000) return fail(132, "the round ran past its deadline");
        std::printf("lockup_bounds: the wedged stage ended the round after %lld ms\n", (long long) dt);
        release->store(true, std::memory_order_release);
    }

    // 4. The device's event wait: an event that never completes must end the wait with an error.
    {
        if (cudaFree(0) != cudaSuccess) return fail(140, "no CUDA device: this test needs one");
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail(141, "no stream");
        cudaEvent_t done = nullptr;
        if (cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) return fail(142, "no event");

        // 4a. The success path: an event on an idle stream completes, and the wait says so at once.
        cudaEventRecord(done, stream);
        cudaError_t err = cudaSuccess;
        const int64_t t0 = now_ms();
        const EvWait w = cuda_event_wait_ms(done, 5000, &err);
        const int64_t dt = now_ms() - t0;
        if (w != EvWait::kDone) return fail(150, "the wait did not see a completed event");
        if (dt > 5000) return fail(151, "the wait of a completed event was slow");
        std::printf("lockup_bounds: the completed event was seen after %lld ms\n", (long long) dt);

        // 4b. The fault injection: the stream is held by a host function that never returns, so the event recorded
        //     behind it never completes.
        Release release = std::make_shared<std::atomic<bool>>(false);
        if (cudaLaunchHostFunc(stream, wedged_host_fn, &release) != cudaSuccess) return fail(160, "no host function");
        cudaEventRecord(done, stream);
        const int64_t t1 = now_ms();
        const EvWait w2 = cuda_event_wait_ms(done, 300, &err);
        const int64_t dt2 = now_ms() - t1;
        if (w2 != EvWait::kTimeout) return fail(161, "the wait did not time out on an event that never completed");
        if (dt2 < 250) return fail(162, "the wait gave up before its deadline");
        if (dt2 > 10000) return fail(163, "the wait ran past its deadline");
        std::printf("lockup_bounds: the event that never landed ended the wait after %lld ms\n", (long long) dt2);

        release->store(true, std::memory_order_release);   // the stream drains, so the teardown can finish
        (void) cudaEventSynchronize(done);
        cudaEventDestroy(done);
        cudaStreamDestroy(stream);
    }

    // 5. The success paths of the two host waits: a job that finishes is finished, and it is finished at once.
    {
        JobThread job;
        job.post([] {});
        if (!job.wait(5000)) return fail(170, "a job that finished was not seen as finished");
        StageThreads stages;
        std::atomic<int> ran{0};
        if (!stages.run(3, [&ran](size_t k) { ran.fetch_add(1); }, 5000)) return fail(171, "a round that finished failed");
        if (ran.load() != 3) return fail(172, "the round did not run every stage");
        std::printf("lockup_bounds: the finished job and the finished round are still seen at once\n");
    }

    return 0;
}
