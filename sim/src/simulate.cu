#include "simulate.h"
#include "scoring.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// CUDA helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            throw std::runtime_error(std::string("CUDA error: ") +        \
                                     cudaGetErrorString(_e));              \
        }                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel — tuned for RTX 4070 Laptop (36 SMs, 4608 cores, cc 8.9)
//
// 128 threads/block × 40 regs/thread = 5120 regs/block → 12 blocks/SM
// (hardware max 1536 threads/SM).  Philox4 RNG for fast counter-based init.
// Cumulative probabilities eliminate per-roll FP additions in roll_die.
// ---------------------------------------------------------------------------

static constexpr int BLOCK_SIZE      = 128;
static constexpr int SIMS_PER_THREAD = 200;
static constexpr int MAX_BATCH       = 500'000;
static constexpr int N_SLOTS         = 2;

__launch_bounds__(BLOCK_SIZE, 12)
__global__ void sim_kernel(
    const float    *all_probs,      // [n_loadouts * 6 * 6] cumulative
    const uint8_t  *all_jokers,     // [n_loadouts * 6]
    int             n_loadouts,
    int             threads_per_loadout,
    int             bank_threshold,
    double         *totals,         // [n_loadouts], zero-initialised
    unsigned long long seed)
{
    int tid         = blockIdx.x * blockDim.x + threadIdx.x;
    int loadout_idx = tid / threads_per_loadout;
    if (loadout_idx >= n_loadouts) return;

    float cum[6][6];
    unsigned int joker_mask = 0;
    int base = loadout_idx * 6;
    #pragma unroll
    for (int d = 0; d < 6; ++d) {
        if (all_jokers[base + d]) joker_mask |= (1u << d);
        int pbase = (base + d) * 6;
        #pragma unroll
        for (int f = 0; f < 6; ++f)
            cum[d][f] = all_probs[pbase + f];
    }

    curandStatePhilox4_32_10_t rng;
    curand_init(seed, static_cast<unsigned long long>(tid), 0, &rng);

    double local_total = 0.0;
    for (int s = 0; s < SIMS_PER_THREAD; ++s)
        local_total += static_cast<double>(
            simulate_turn(cum, joker_mask, bank_threshold, &rng));

    atomicAdd(&totals[loadout_idx], local_total);
}

// ---------------------------------------------------------------------------
// Host wrapper — double-buffered pipeline
//
// Two slots alternate: while the GPU computes batch N on stream[0], the CPU
// prepares batch N+1 into pinned buffers for stream[1], and vice versa.
// Persistent device allocations avoid per-batch cudaMalloc/Free overhead.
// OpenMP parallelises the CPU-side probability packing across cores.
// ---------------------------------------------------------------------------

void run_simulation(
    const std::vector<std::array<const Die *, 6>> &loadouts,
    int total_sims_per_loadout,
    int bank_threshold,
    std::vector<double> &expected_scores)
{
    if (loadouts.empty()) return;

    const int n = static_cast<int>(loadouts.size());
    const int threads_per_loadout =
        (total_sims_per_loadout + SIMS_PER_THREAD - 1) / SIMS_PER_THREAD;
    const double actual_sims =
        static_cast<double>(threads_per_loadout) * SIMS_PER_THREAD;
    const int n_batches = (n + MAX_BATCH - 1) / MAX_BATCH;
    const unsigned long long base_seed =
        static_cast<unsigned long long>(std::time(nullptr));

    expected_scores.assign(n, 0.0);

    // Persistent pinned host + device buffers for double-buffering.
    float        *h_probs  [N_SLOTS];
    uint8_t      *h_jokers [N_SLOTS];
    double       *h_totals [N_SLOTS];
    float        *d_probs  [N_SLOTS];
    uint8_t      *d_jokers [N_SLOTS];
    double       *d_totals [N_SLOTS];
    cudaStream_t  streams  [N_SLOTS];

    for (int s = 0; s < N_SLOTS; ++s) {
        CUDA_CHECK(cudaHostAlloc(&h_probs[s],
            static_cast<size_t>(MAX_BATCH) * 36 * sizeof(float),
            cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_jokers[s],
            static_cast<size_t>(MAX_BATCH) * 6,
            cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_totals[s],
            static_cast<size_t>(MAX_BATCH) * sizeof(double),
            cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_probs[s],
            static_cast<size_t>(MAX_BATCH) * 36 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_jokers[s],
            static_cast<size_t>(MAX_BATCH) * 6));
        CUDA_CHECK(cudaMalloc(&d_totals[s],
            static_cast<size_t>(MAX_BATCH) * sizeof(double)));
        CUDA_CHECK(cudaStreamCreate(&streams[s]));
    }

    // Track which batch occupies each slot so we can harvest after sync.
    int slot_start[N_SLOTS] = {-1, -1};
    int slot_count[N_SLOTS] = {0, 0};

    for (int b = 0; b < n_batches; ++b) {
        const int s     = b % N_SLOTS;
        const int start = b * MAX_BATCH;
        const int batch = std::min(MAX_BATCH, n - start);

        // If this slot was used before, wait for its stream and harvest.
        if (slot_start[s] >= 0) {
            CUDA_CHECK(cudaStreamSynchronize(streams[s]));
            for (int i = 0; i < slot_count[s]; ++i)
                expected_scores[slot_start[s] + i] =
                    h_totals[s][i] / actual_sims;
        }

        slot_start[s] = start;
        slot_count[s] = batch;

        if (n_batches > 1)
            std::fprintf(stderr, "  Batch %d/%d (%d loadouts)...\n",
                         b + 1, n_batches, batch);

        // CPU: pack cumulative probabilities into pinned buffers.
        // OpenMP spreads this across all available cores.
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < batch; ++i) {
            for (int d = 0; d < 6; ++d) {
                const Die *die = loadouts[start + i][d];
                h_jokers[s][i * 6 + d] = die->is_joker ? 1 : 0;
                int pbase = (i * 6 + d) * 6;
                float cum = 0.f;
                for (int f = 0; f < 6; ++f) {
                    cum += die->probs[f];
                    h_probs[s][pbase + f] = cum;
                }
            }
        }

        // Async: H→D, kernel, D→H — all enqueued on this slot's stream.
        const int total_threads = batch * threads_per_loadout;
        const int grid_size =
            (total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE;

        CUDA_CHECK(cudaMemcpyAsync(d_probs[s], h_probs[s],
            static_cast<size_t>(batch) * 36 * sizeof(float),
            cudaMemcpyHostToDevice, streams[s]));
        CUDA_CHECK(cudaMemcpyAsync(d_jokers[s], h_jokers[s],
            static_cast<size_t>(batch) * 6,
            cudaMemcpyHostToDevice, streams[s]));
        CUDA_CHECK(cudaMemsetAsync(d_totals[s], 0,
            static_cast<size_t>(batch) * sizeof(double), streams[s]));

        sim_kernel<<<grid_size, BLOCK_SIZE, 0, streams[s]>>>(
            d_probs[s], d_jokers[s], batch, threads_per_loadout,
            bank_threshold, d_totals[s],
            base_seed + static_cast<unsigned long long>(b) * 1000000ULL);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(h_totals[s], d_totals[s],
            static_cast<size_t>(batch) * sizeof(double),
            cudaMemcpyDeviceToHost, streams[s]));
    }

    // Drain: harvest results from any remaining in-flight batches.
    for (int s = 0; s < N_SLOTS; ++s) {
        if (slot_start[s] >= 0) {
            CUDA_CHECK(cudaStreamSynchronize(streams[s]));
            for (int i = 0; i < slot_count[s]; ++i)
                expected_scores[slot_start[s] + i] =
                    h_totals[s][i] / actual_sims;
        }
    }

    for (int s = 0; s < N_SLOTS; ++s) {
        cudaFreeHost(h_probs[s]);
        cudaFreeHost(h_jokers[s]);
        cudaFreeHost(h_totals[s]);
        cudaFree(d_probs[s]);
        cudaFree(d_jokers[s]);
        cudaFree(d_totals[s]);
        cudaStreamDestroy(streams[s]);
    }
}
