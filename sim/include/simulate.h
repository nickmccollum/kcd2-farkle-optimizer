#pragma once
#include "dice.h"
#include <array>
#include <vector>

// For each loadout (array of 6 Die pointers), runs Monte Carlo Farkle
// simulations on the GPU and returns the expected score and farkle rate.
//
// total_sims_per_loadout: number of simulated turns per loadout.
// bank_bases:             per-loadout bank base parameter (one per loadout).
//                         Internally scaled by dice remaining: threshold[n] = base * n^2 / 36.
// expected_scores[i]:     mean score per turn for loadouts[i].
// farkle_rates[i]:        fraction of turns that resulted in farkle (0.0–1.0).
void run_simulation(
    const std::vector<std::array<const Die *, 6>> &loadouts,
    int total_sims_per_loadout,
    const std::vector<int> &bank_bases,
    std::vector<double> &expected_scores,
    std::vector<double> &farkle_rates);
