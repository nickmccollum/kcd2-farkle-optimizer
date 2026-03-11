#pragma once
#include "dice.h"
#include <array>
#include <vector>

// For each loadout (array of 6 Die pointers), runs Monte Carlo Farkle
// simulations on the GPU and returns the expected score per turn.
//
// total_sims_per_loadout: number of simulated turns per loadout.
// bank_threshold:         bank once turn_score >= this value (300–500 is typical).
// expected_scores[i]:     mean score per turn for loadouts[i].
void run_simulation(
    const std::vector<std::array<const Die *, 6>> &loadouts,
    int total_sims_per_loadout,
    int bank_threshold,
    std::vector<double> &expected_scores);
