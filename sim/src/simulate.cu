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
// Kernel
// ---------------------------------------------------------------------------
//
// Optimisations applied (RTX 4070 Laptop: 36 SMs, 4608 CUDA cores, cc 8.9):
//   - 128 threads/block: 40 regs/thread × 128 = 5120 regs/block → 12 blocks/SM
//     (max occupancy; 256-thread blocks gave only 6 blocks/SM)
//   - Philox4_32_10 RNG: ~10-op counter-based init vs ~4200 for XORWOW
//   - Cumulative probabilities: removes 5 FP adds per die roll in roll_die
//   - __launch_bounds__(128, 12): register-budget hint matching occupancy target
//   - #pragma unroll on all fixed-size loops (scoring, prob load, active mask)
//
// all_probs layout: [loadout * 6 + die][face] where face values are
// CUMULATIVE: cum[f] = P(result ≤ face f+1), cum[5] = 1.0.

static constexpr int BLOCK_SIZE      = 128;
static constexpr int SIMS_PER_THREAD = 200;

__launch_bounds__(BLOCK_SIZE, 12)
__global__ void sim_kernel(
    const float    *all_probs,        // [n_loadouts * 6 * 6] cumulative
    const uint8_t  *all_jokers,       // [n_loadouts * 6]
    int             n_loadouts,
    int             threads_per_loadout,
    int             bank_threshold,
    double         *totals,           // [n_loadouts], zero-initialised
    unsigned long long seed)
{
    int tid         = blockIdx.x * blockDim.x + threadIdx.x;
    int loadout_idx = tid / threads_per_loadout;
    if (loadout_idx >= n_loadouts) return;

    // Load cumulative probabilities into registers.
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

    // Philox4 init is ~10 ops (counter-based); sequence offset spreads threads.
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, static_cast<unsigned long long>(tid), 0, &rng);

    double local_total = 0.0;
    for (int s = 0; s < SIMS_PER_THREAD; ++s)
        local_total += static_cast<double>(
            simulate_turn(cum, joker_mask, bank_threshold, &rng));

    atomicAdd(&totals[loadout_idx], local_total);
}

// ---------------------------------------------------------------------------
// Host wrapper
// ---------------------------------------------------------------------------

// Maximum loadouts per GPU batch — caps device memory usage to ~700 MB.
static constexpr int MAX_BATCH = 500'000;

static void run_batch(
    const float    *h_probs,   // [batch * 6 * 6] cumulative
    const uint8_t  *h_jokers,  // [batch * 6]
    int             batch,
    int             threads_per_loadout,
    int             bank_threshold,
    unsigned long long seed,
    double         *h_totals)  // [batch], caller-zeroed
{
    int total_threads = batch * threads_per_loadout;

    float    *d_probs  = nullptr;
    uint8_t  *d_jokers = nullptr;
    double   *d_totals = nullptr;

    CUDA_CHECK(cudaMalloc(&d_probs,  (size_t)batch * 6 * 6 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_jokers, (size_t)batch * 6 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_totals, (size_t)batch * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_totals, 0, (size_t)batch * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_probs,  h_probs,
                          (size_t)batch * 6 * 6 * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_jokers, h_jokers,
                          (size_t)batch * 6 * sizeof(uint8_t), cudaMemcpyHostToDevice));

    int grid_size = (total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sim_kernel<<<grid_size, BLOCK_SIZE>>>(
        d_probs, d_jokers, batch, threads_per_loadout,
        bank_threshold, d_totals, seed);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_totals, d_totals,
                          (size_t)batch * sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(d_probs);
    cudaFree(d_jokers);
    cudaFree(d_totals);
}

void run_simulation(
    const std::vector<std::array<const Die *, 6>> &loadouts,
    int total_sims_per_loadout,
    int bank_threshold,
    std::vector<double> &expected_scores)
{
    if (loadouts.empty()) return;

    int n = static_cast<int>(loadouts.size());
    int threads_per_loadout =
        (total_sims_per_loadout + SIMS_PER_THREAD - 1) / SIMS_PER_THREAD;
    double actual_sims =
        static_cast<double>(threads_per_loadout) * SIMS_PER_THREAD;

    expected_scores.assign(n, 0.0);

    unsigned long long base_seed =
        static_cast<unsigned long long>(std::time(nullptr));

    int n_batches = (n + MAX_BATCH - 1) / MAX_BATCH;

    for (int b = 0; b < n_batches; ++b) {
        int start = b * MAX_BATCH;
        int batch = std::min(MAX_BATCH, n - start);

        // Build flat host arrays for this batch.
        std::vector<float>   h_probs (batch * 6 * 6, 0.f);
        std::vector<uint8_t> h_jokers(batch * 6,     0);
        std::vector<double>  h_totals(batch,          0.0);

        for (int i = 0; i < batch; ++i) {
            for (int d = 0; d < 6; ++d) {
                const Die *die = loadouts[start + i][d];
                h_jokers[i * 6 + d] = die->is_joker ? 1 : 0;
                int pbase = (i * 6 + d) * 6;
                // Store CUMULATIVE probabilities: cum[f] = P(face <= f+1).
                float cum = 0.f;
                for (int f = 0; f < 6; ++f) {
                    cum += die->probs[f];
                    h_probs[pbase + f] = cum;
                }
            }
        }

        if (n_batches > 1)
            std::fprintf(stderr, "  Batch %d/%d (%d loadouts)...\n",
                         b + 1, n_batches, batch);

        run_batch(h_probs.data(), h_jokers.data(), batch,
                  threads_per_loadout, bank_threshold,
                  base_seed + (unsigned long long)b * 1000000ULL,
                  h_totals.data());

        for (int i = 0; i < batch; ++i)
            expected_scores[start + i] = h_totals[i] / actual_sims;
    } // end batch loop
}
