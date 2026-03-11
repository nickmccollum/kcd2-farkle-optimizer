#pragma once
#include <curand_kernel.h>

// ---------------------------------------------------------------------------
// KCD2 Farkle scoring rules
//
// Singles:          1 = 100 pts,  5 = 50 pts
// n-of-a-kind:      1s: 1000 × 2^(n-3),  others: face×100 × 2^(n-3)  (n≥3)
// Straight 1-6:     1500 pts  (all 6 dice must be active)
// Three pairs:      1500 pts  (all 6 dice)
// Two triplets:     2500 pts  (all 6 dice)
//
// Strategy simulated: greedy-aggressive — always keep every scoring die,
// always continue (never voluntarily bank).  Jokers (Devil's Head Die) are
// assigned to the face value that maximises the marginal score gain.
// ---------------------------------------------------------------------------

// Score for n of face `face` (face in 1-6, n >= 3).
__device__ __forceinline__ int nofakind_score(int face, int n)
{
    int base = (face == 1) ? 1000 : face * 100;
    return base << (n - 3); // base × 2^(n-3)
}

// Score ALL dice described by counts[1..6] in a single roll of n_active dice.
// Full-board combos (straight, two triplets, three pairs) are only checked
// when n_active == 6.
__device__ int score_counts(const int counts[7], int n_active)
{
    if (n_active == 6) {
        // Two triplets (2500) checked before three-pairs (1500) — higher value.
        int trips = 0;
        for (int v = 1; v <= 6; ++v) if (counts[v] == 3) ++trips;
        if (trips == 2) return 2500;

        bool straight = true;
        for (int v = 1; v <= 6; ++v) if (counts[v] != 1) { straight = false; break; }
        if (straight) return 1500;

        int pairs = 0;
        for (int v = 1; v <= 6; ++v) if (counts[v] == 2) ++pairs;
        if (pairs == 3) return 1500;
    }

    int score = 0;
    for (int v = 1; v <= 6; ++v) {
        int n = counts[v];
        if (n >= 3) {
            score += nofakind_score(v, n);
        } else {
            if (v == 1) score += n * 100;
            else if (v == 5) score += n * 50;
        }
    }
    return score;
}

// Determine the optimal set of dice to keep from a roll using a greedy
// strategy.  Returns the score of the kept set and sets *kept_mask_out
// (bit i = keep die i, for i in 0..n_active-1).
//
// faces[i]:       rolled face value (1-6) for the i-th active die.
// n_active:       number of dice in this roll (≤ 6).
// joker_mask:     bitmask — bit i set if die i is a joker (wild).
__device__ int greedy_keep(
    const int faces[6], int n_active,
    unsigned int joker_mask,
    unsigned int *kept_mask_out)
{
    // Step 1: compute effective face values, assigning jokers greedily.
    int eff[6];
    int counts[7] = {0};

    for (int i = 0; i < n_active; ++i) {
        if (joker_mask & (1u << i)) {
            eff[i] = 0; // resolved below
        } else {
            eff[i] = faces[i];
            ++counts[eff[i]];
        }
    }

    // Assign each joker to the face value with the greatest marginal gain.
    for (int i = 0; i < n_active; ++i) {
        if (!(joker_mask & (1u << i))) continue;
        int best_v = 1, best_delta = -1;
        int base_sc = score_counts(counts, n_active);
        for (int v = 1; v <= 6; ++v) {
            ++counts[v];
            int delta = score_counts(counts, n_active) - base_sc;
            if (delta > best_delta) { best_delta = delta; best_v = v; }
            --counts[v];
        }
        eff[i] = best_v;
        ++counts[best_v];
    }

    // Step 2: compute total score from the resolved counts.
    int total_score = score_counts(counts, n_active);

    // Step 3: build kept_mask.
    if (n_active == 6) {
        // Full-board combos keep all dice.
        int trips = 0;
        for (int v = 1; v <= 6; ++v) if (counts[v] == 3) ++trips;
        if (trips == 2) { *kept_mask_out = 0x3Fu; return total_score; }

        bool straight = true;
        for (int v = 1; v <= 6; ++v) if (counts[v] != 1) { straight = false; break; }
        if (straight) { *kept_mask_out = 0x3Fu; return total_score; }

        int pairs = 0;
        for (int v = 1; v <= 6; ++v) if (counts[v] == 2) ++pairs;
        if (pairs == 3) { *kept_mask_out = 0x3Fu; return total_score; }
    }

    // Keep all dice that are part of an n-of-a-kind (≥3) or are scoring singles.
    unsigned int kept = 0;
    for (int i = 0; i < n_active; ++i) {
        int v = eff[i];
        if (counts[v] >= 3) kept |= (1u << i);
        else if (v == 1 || v == 5) kept |= (1u << i);
    }
    *kept_mask_out = kept;
    return total_score;
}

// Roll one die.  probs[f] = P(face f+1) for f in 0..5.  Returns 1-6.
__device__ __forceinline__ int roll_die(const float probs[6], curandState *rng)
{
    float r = curand_uniform(rng);
    float cum = 0.f;
    for (int f = 0; f < 5; ++f) {
        cum += probs[f];
        if (r < cum) return f + 1;
    }
    return 6;
}

// Simulate one full Farkle turn.  Returns the turn score (0 on farkle).
//
// Strategy: keep all scoring dice every roll (greedy), then bank once
// turn_score >= bank_threshold.  This avoids the near-certain farkle that
// results from never banking.  Typical useful range: 300–600.
//
// bank_threshold == 0  →  always continue (aggressive; usually bad).
// MAX_ROLLS caps runaway hot-dice chains with degenerate dice.
__device__ int simulate_turn(
    const float die_probs[6][6],
    unsigned int joker_mask,
    int          bank_threshold,
    curandState *rng)
{
    const int MAX_ROLLS = 60;

    int active[6]  = {0, 1, 2, 3, 4, 5};
    int n_active   = 6;
    int turn_score = 0;
    int roll_count = 0;

    for (;;) {
        if (++roll_count > MAX_ROLLS) break; // safety valve

        // Roll all active dice.
        int faces[6];
        unsigned int roll_joker_mask = 0;
        for (int i = 0; i < n_active; ++i) {
            int d = active[i];
            faces[i] = roll_die(die_probs[d], rng);
            if (joker_mask & (1u << d)) roll_joker_mask |= (1u << i);
        }

        unsigned int kept_mask = 0;
        int roll_score = greedy_keep(faces, n_active, roll_joker_mask, &kept_mask);

        if (kept_mask == 0) return 0; // FARKLE — lose the whole turn

        turn_score += roll_score;

        // Bank once threshold is reached.
        if (bank_threshold > 0 && turn_score >= bank_threshold) break;

        // Build next active list (dice NOT kept this roll).
        int new_active[6];
        int new_n = 0;
        for (int i = 0; i < n_active; ++i)
            if (!(kept_mask & (1u << i))) new_active[new_n++] = active[i];

        if (new_n == 0) {
            // Hot dice: all dice scored — roll all 6 again.
            n_active = 6;
            for (int i = 0; i < 6; ++i) active[i] = i;
        } else {
            n_active = new_n;
            for (int i = 0; i < new_n; ++i) active[i] = new_active[i];
        }
    }
    return turn_score;
}
