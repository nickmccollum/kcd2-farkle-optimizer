#pragma once
#include <curand_kernel.h>
#include <curand_philox4x32_x.h>

// ---------------------------------------------------------------------------
// KCD2 Farkle scoring rules (per IGN, kcd2.org, Reality Remake)
//
// Singles:          1 = 100 pts,  5 = 50 pts
// n-of-a-kind:      1s: 1000 × 2^(n-3),  others: face×100 × 2^(n-3)  (n≥3)
// Straight 1-5:     500 pts  (5 dice)
// Straight 2-6:     750 pts  (5 dice)
// Straight 1-6:     1500 pts  (6 dice)
// Three pairs:      1500 pts  (6 dice; not in all KCD2 guides, kept for compatibility)
// Two triplets:     2500 pts  (6 dice; same)
// ---------------------------------------------------------------------------

// Score for n of face `face` (face in 1-6, n >= 3).
__device__ __forceinline__ int nofakind_score(int face, int n)
{
    int base = (face == 1) ? 1000 : face * 100;
    return base << (n - 3); // base × 2^(n-3)
}

// Score ALL dice described by counts[1..6] in a single roll of n_active dice.
// Full-board combos only checked when n_active == 6; 5-dice straights when n_active == 5.
__device__ __forceinline__ int score_counts(const int counts[7], int n_active)
{
    if (n_active == 6) {
        // Two triplets (2500) before three-pairs (1500).
        int trips = 0;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] == 3) ++trips;
        if (trips == 2) return 2500;

        bool straight = true;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] != 1) { straight = false; break; }
        if (straight) return 1500;

        int pairs = 0;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] == 2) ++pairs;
        if (pairs == 3) return 1500;
    } else if (n_active == 5) {
        // 5-dice straights (per IGN, kcd2.org): 2-6 = 750, 1-5 = 500
        bool straight_26 = (counts[1] == 0 && counts[2] == 1 && counts[3] == 1 &&
                           counts[4] == 1 && counts[5] == 1 && counts[6] == 1);
        if (straight_26) return 750;
        bool straight_15 = (counts[1] == 1 && counts[2] == 1 && counts[3] == 1 &&
                           counts[4] == 1 && counts[5] == 1 && counts[6] == 0);
        if (straight_15) return 500;
    }

    int score = 0;
    #pragma unroll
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

// Determine the optimal set of dice to keep (greedy max-score strategy).
// Returns score of kept set and sets *kept_mask_out (bit i = keep slot i).
//
// faces[i]:      rolled face value 1-6 for the i-th active die.
// n_active:      number of dice in this roll (≤ 6).
// joker_mask:    bit i set if slot i is a joker (wild).
//
// cum_probs layout: cum_probs[die][face] = P(result ≤ face+1),
// but greedy_keep doesn't use probs — they're only used in roll_die.
__device__ __forceinline__ int greedy_keep(
    const int faces[6], int n_active,
    unsigned int joker_mask,
    unsigned int *kept_mask_out)
{
    // Step 1: resolve effective face values, assigning jokers greedily.
    int eff[6];
    int counts[7] = {0, 0, 0, 0, 0, 0, 0};

    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (i >= n_active) break;
        if (joker_mask & (1u << i)) {
            eff[i] = 0; // resolved below
        } else {
            eff[i] = faces[i];
            ++counts[eff[i]];
        }
    }

    // Greedy joker assignment: pick face with highest marginal gain.
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (i >= n_active) break;
        if (!(joker_mask & (1u << i))) continue;
        int best_v = 1, best_delta = -1;
        int base_sc = score_counts(counts, n_active);
        #pragma unroll
        for (int v = 1; v <= 6; ++v) {
            ++counts[v];
            int delta = score_counts(counts, n_active) - base_sc;
            if (delta > best_delta) { best_delta = delta; best_v = v; }
            --counts[v];
        }
        eff[i] = best_v;
        ++counts[best_v];
    }

    // Step 2: compute total score.
    int total_score = score_counts(counts, n_active);

    // Step 3: build kept_mask.
    if (n_active == 6) {
        int trips = 0;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] == 3) ++trips;
        if (trips == 2) { *kept_mask_out = 0x3Fu; return total_score; }

        bool straight = true;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] != 1) { straight = false; break; }
        if (straight) { *kept_mask_out = 0x3Fu; return total_score; }

        int pairs = 0;
        #pragma unroll
        for (int v = 1; v <= 6; ++v) if (counts[v] == 2) ++pairs;
        if (pairs == 3) { *kept_mask_out = 0x3Fu; return total_score; }
    } else if (n_active == 5) {
        bool straight_26 = (counts[1] == 0 && counts[2] == 1 && counts[3] == 1 &&
                            counts[4] == 1 && counts[5] == 1 && counts[6] == 1);
        bool straight_15 = (counts[1] == 1 && counts[2] == 1 && counts[3] == 1 &&
                            counts[4] == 1 && counts[5] == 1 && counts[6] == 0);
        if (straight_26 || straight_15) { *kept_mask_out = 0x1Fu; return total_score; }
    }

    unsigned int kept = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (i >= n_active) break;
        int v = eff[i];
        if (counts[v] >= 3)      kept |= (1u << i);
        else if (v == 1 || v == 5) kept |= (1u << i);
    }
    *kept_mask_out = kept;
    return total_score;
}

// ---------------------------------------------------------------------------
// Roll one die using precomputed CUMULATIVE probabilities.
// cum[f] = P(face ≤ f+1) for f in 0..4; result in [0,1].
// Eliminates the running addition inside the loop.
// Returns face value 1-6.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int roll_die(const float cum[6], curandStatePhilox4_32_10_t *rng)
{
    float r = curand_uniform(rng);
    #pragma unroll
    for (int f = 0; f < 5; ++f)
        if (r < cum[f]) return f + 1;
    return 6;
}

// ---------------------------------------------------------------------------
// Simulate one full Farkle turn.
//
// cum_probs[d][f]: cumulative P(face ≤ f+1) for die d.  cum_probs[d][5] = 1.
// joker_mask:      bitmask of joker dice (0-5).
// bank_base:       base banking parameter. Scaled by dice remaining:
//                  threshold[n] = bank_base * n^2 / 36
//                  (0 = always continue, never bank).
// ---------------------------------------------------------------------------
__device__ int simulate_turn(
    const float cum_probs[6][6],
    unsigned int joker_mask,
    int          bank_base,
    curandStatePhilox4_32_10_t *rng)
{
    const int MAX_ROLLS = 60;

    // Precompute banking thresholds for each dice-remaining count (1..6).
    // Index 0 = 1 die remaining, index 5 = 6 dice remaining.
    int thresholds[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i)
        thresholds[i] = bank_base * (i + 1) * (i + 1) / 36;

    int active[6]  = {0, 1, 2, 3, 4, 5};
    int n_active   = 6;
    int turn_score = 0;
    int roll_count = 0;

    for (;;) {
        if (++roll_count > MAX_ROLLS) break;

        int faces[6];
        unsigned int roll_joker_mask = 0;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (i >= n_active) break;
            int d = active[i];
            faces[i] = roll_die(cum_probs[d], rng);
            if (joker_mask & (1u << d)) roll_joker_mask |= (1u << i);
        }

        unsigned int kept_mask = 0;
        int roll_score = greedy_keep(faces, n_active, roll_joker_mask, &kept_mask);

        if (kept_mask == 0) return 0; // FARKLE

        turn_score += roll_score;

        if (bank_base > 0 && turn_score >= thresholds[n_active - 1]) break;

        int new_active[6];
        int new_n = 0;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (i >= n_active) break;
            if (!(kept_mask & (1u << i))) new_active[new_n++] = active[i];
        }

        if (new_n == 0) {
            n_active = 6;
            #pragma unroll
            for (int i = 0; i < 6; ++i) active[i] = i;
        } else {
            n_active = new_n;
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                if (i >= new_n) break;
                active[i] = new_active[i];
            }
        }
    }
    return turn_score;
}
