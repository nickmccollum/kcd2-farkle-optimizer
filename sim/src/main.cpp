#include "dice.h"
#include "simulate.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Combination enumeration
// ---------------------------------------------------------------------------

static void enumerate(
    const std::vector<std::pair<const Die *, int>> &pool,
    int idx, int remaining,
    std::vector<std::pair<const Die *, int>> &current,
    std::vector<std::array<const Die *, 6>> &out)
{
    if (remaining == 0) {
        std::array<const Die *, 6> loadout;
        int slot = 0;
        for (auto &[die, cnt] : current)
            for (int k = 0; k < cnt; ++k)
                loadout[slot++] = die;
        out.push_back(loadout);
        return;
    }
    if (idx >= static_cast<int>(pool.size())) return;
    int max_future = 0;
    for (int j = idx + 1; j < static_cast<int>(pool.size()); ++j)
        max_future += pool[j].second;

    int max_take = std::min(remaining, pool[idx].second);
    int min_take = std::max(0, remaining - max_future);

    for (int take = min_take; take <= max_take; ++take) {
        current.push_back({pool[idx].first, take});
        enumerate(pool, idx + 1, remaining - take, current, out);
        current.pop_back();
    }
}

// ---------------------------------------------------------------------------
// Argument parsing helpers
// ---------------------------------------------------------------------------

static void usage(const char *prog)
{
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --dice PATH          Path to dice.yaml  (default: ../data/dice.yaml)\n"
        "  --have \"Die:N,...\"   Dice you own with counts\n"
        "  --all                Use every die in dice.yaml (1 of each, 6 needed)\n"
        "  --sims N             Simulations per loadout  (default: 100000)\n"
        "  --bank N             Bank base parameter (default: 350)\n"
        "  --sweep              Optimize bank threshold per loadout (overrides --bank)\n"
        "  --top N              Print top N results      (default: 10)\n"
        "  --json               Output JSON instead of plain text\n"
        "  --out-bin PATH       Write binary results file (v2 with farkle rates)\n"
        "\n"
        "If neither --have nor --all is given, --all is assumed.\n"
        "\n"
        "Sweep mode runs simulations at multiple bank thresholds, picks the\n"
        "optimal one per loadout, then does a final high-accuracy run.\n"
        "\n"
        "Examples:\n"
        "  %s --have \"Lucky Die:3,Weighted Die:2,Ordinary Die:2\" --sims 200000\n"
        "  %s --all --sweep --out-bin ../data/results_all.bin\n"
        "  %s --all --top 20\n",
        prog, prog, prog, prog);
}

static std::map<std::string, int> parse_have(const std::string &s)
{
    std::map<std::string, int> result;
    std::istringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        auto colon = token.rfind(':');
        if (colon == std::string::npos) {
            std::string name = token;
            while (!name.empty() && name.front() == ' ') name.erase(0, 1);
            while (!name.empty() && name.back()  == ' ') name.pop_back();
            result[name] = 1;
        } else {
            std::string name  = token.substr(0, colon);
            std::string count = token.substr(colon + 1);
            while (!name.empty()  && name.front()  == ' ') name.erase(0, 1);
            while (!name.empty()  && name.back()   == ' ') name.pop_back();
            while (!count.empty() && count.front() == ' ') count.erase(0, 1);
            try { result[name] = std::stoi(count); }
            catch (...) { result[name] = 1; }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Loadout description
// ---------------------------------------------------------------------------

static std::string describe_loadout(const std::array<const Die *, 6> &loadout)
{
    std::map<std::string, int> counts;
    for (const Die *d : loadout) ++counts[d->name];
    std::string s;
    bool first = true;
    for (auto &[name, cnt] : counts) {
        if (!first) s += " + ";
        if (cnt > 1) s += std::to_string(cnt) + "× ";
        s += name;
        first = false;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Binary export (v2 format: includes farkle rate)
//
// Header: uint32 version(2), uint32 n_entries, uint32 n_dice_types
// Names:  n_dice_types null-terminated strings
// Entries (sorted by score desc):
//   uint8[6] die_indices + float32 score + float32 farkle_rate = 14 bytes
// ---------------------------------------------------------------------------

static void write_binary(
    const std::string &path,
    const std::vector<std::array<const Die *, 6>> &loadouts,
    const std::vector<double> &scores,
    const std::vector<double> &farkle_rates,
    const std::vector<int> &order,
    const std::vector<std::pair<const Die *, int>> &pool)
{
    // Build die name -> index mapping from the pool.
    std::vector<std::string> die_names;
    std::map<const Die *, uint8_t> die_to_idx;
    for (auto &[die, _cnt] : pool) {
        die_to_idx[die] = static_cast<uint8_t>(die_names.size());
        die_names.push_back(die->name);
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open " + path + " for writing");

    uint32_t version     = 2;
    uint32_t n_entries   = static_cast<uint32_t>(order.size());
    uint32_t n_die_types = static_cast<uint32_t>(die_names.size());

    out.write(reinterpret_cast<const char *>(&version), 4);
    out.write(reinterpret_cast<const char *>(&n_entries), 4);
    out.write(reinterpret_cast<const char *>(&n_die_types), 4);

    for (auto &name : die_names) {
        out.write(name.c_str(), name.size() + 1);
    }

    for (int idx : order) {
        uint8_t indices[6];
        for (int d = 0; d < 6; ++d)
            indices[d] = die_to_idx.at(loadouts[idx][d]);
        out.write(reinterpret_cast<const char *>(indices), 6);

        float score_f = static_cast<float>(scores[idx]);
        out.write(reinterpret_cast<const char *>(&score_f), 4);

        float farkle_f = static_cast<float>(farkle_rates[idx]);
        out.write(reinterpret_cast<const char *>(&farkle_f), 4);
    }

    std::fprintf(stderr, "Wrote %u entries to %s (%.1f MB)\n",
                 n_entries, path.c_str(),
                 static_cast<double>(out.tellp()) / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// Sweep: bank_base values to test
// ---------------------------------------------------------------------------

static const int SWEEP_BASES[] = {
    200, 300, 400, 500, 650, 800, 1000, 1500, 2000, 3000, 5000, 8000
};
static constexpr int N_SWEEP = sizeof(SWEEP_BASES) / sizeof(SWEEP_BASES[0]);

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char *argv[])
{
    std::string dice_path = "../data/dice.yaml";
    std::string have_str;
    std::string out_bin_path;
    bool use_all   = false;
    bool use_json  = false;
    bool use_sweep = false;
    bool sims_set  = false;
    int  sims      = 100'000;
    int  top_n     = 10;
    int  bank      = 350;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dice") == 0 && i + 1 < argc) {
            dice_path = argv[++i];
        } else if (std::strcmp(argv[i], "--have") == 0 && i + 1 < argc) {
            have_str = argv[++i];
        } else if (std::strcmp(argv[i], "--all") == 0) {
            use_all = true;
        } else if (std::strcmp(argv[i], "--sims") == 0 && i + 1 < argc) {
            sims = std::stoi(argv[++i]);
            sims_set = true;
        } else if (std::strcmp(argv[i], "--top") == 0 && i + 1 < argc) {
            top_n = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bank") == 0 && i + 1 < argc) {
            bank = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--sweep") == 0) {
            use_sweep = true;
        } else if (std::strcmp(argv[i], "--json") == 0) {
            use_json = true;
        } else if (std::strcmp(argv[i], "--out-bin") == 0 && i + 1 < argc) {
            out_bin_path = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 ||
                   std::strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (have_str.empty() && !use_all) use_all = true;

    // ------------------------------------------------------------------
    // Load dice
    // ------------------------------------------------------------------
    std::vector<Die> all_dice;
    try {
        std::string resolved = dice_path;
        if (!std::filesystem::exists(resolved)) {
            auto bin_dir = std::filesystem::path(argv[0]).parent_path();
            resolved = (bin_dir / dice_path).string();
        }
        all_dice = load_dice_yaml(resolved);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Error loading dice: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "Loaded %zu dice from %s\n",
                 all_dice.size(), dice_path.c_str());

    // ------------------------------------------------------------------
    // Build pool
    // ------------------------------------------------------------------
    std::vector<std::pair<const Die *, int>> pool;
    std::map<std::string, std::vector<std::string>> die_aliases;

    if (use_all) {
        struct Profile {
            std::array<int, 6> w;
            bool joker;
            bool operator<(const Profile &o) const {
                if (w != o.w) return w < o.w;
                return joker < o.joker;
            }
        };
        std::map<Profile, std::vector<const Die *>> groups;
        for (const Die &d : all_dice)
            groups[{d.weights, d.is_joker}].push_back(&d);

        for (auto &[prof, members] : groups) {
            std::sort(members.begin(), members.end(),
                      [](const Die *a, const Die *b) {
                          return a->name < b->name;
                      });
            pool.push_back({members[0], 6});
            if (members.size() > 1) {
                std::vector<std::string> names;
                for (const Die *m : members) names.push_back(m->name);
                die_aliases[members[0]->name] = std::move(names);
            }
        }
        std::fprintf(stderr, "Deduplicated %zu → %zu distinct die profiles\n",
                     all_dice.size(), groups.size());
        for (auto &[rep, aliases] : die_aliases) {
            std::fprintf(stderr, "  %s", aliases[0].c_str());
            for (size_t i = 1; i < aliases.size(); ++i)
                std::fprintf(stderr, " = %s", aliases[i].c_str());
            std::fprintf(stderr, "\n");
        }
    } else {
        auto wanted = parse_have(have_str);
        for (auto &[name, cnt] : wanted) {
            bool found = false;
            for (const Die &d : all_dice) {
                if (d.name == name) {
                    pool.push_back({&d, cnt});
                    found = true;
                    break;
                }
            }
            if (!found)
                std::fprintf(stderr, "Warning: die \"%s\" not found in dice.yaml\n",
                             name.c_str());
        }
    }

    int total_available = 0;
    for (auto &[d, cnt] : pool) total_available += cnt;
    if (total_available < 6) {
        std::fprintf(stderr,
            "Error: only %d dice available; need at least 6.\n"
            "Tip: add more --have entries or use --all.\n",
            total_available);
        return 1;
    }

    // ------------------------------------------------------------------
    // Enumerate loadouts
    // ------------------------------------------------------------------
    std::vector<std::array<const Die *, 6>> loadouts;
    {
        std::vector<std::pair<const Die *, int>> current;
        enumerate(pool, 0, 6, current, loadouts);
    }

    const int LARGE_SET = 100'000;
    if (!sims_set && !use_sweep &&
        static_cast<int>(loadouts.size()) > LARGE_SET) {
        int auto_sims = std::max(500, 100'000'000 / static_cast<int>(loadouts.size()));
        if (auto_sims < sims) {
            std::fprintf(stderr,
                "Note: auto-scaling sims from %d to %d for %zu loadouts.\n"
                "      Use --sims N to override.\n",
                sims, auto_sims, loadouts.size());
            sims = auto_sims;
        }
    }

    const int n = static_cast<int>(loadouts.size());

    // ------------------------------------------------------------------
    // Run simulation (sweep or single)
    // ------------------------------------------------------------------
    std::vector<double> scores;
    std::vector<double> farkle_rates;
    std::vector<int> best_bank_bases(n, bank);

    try {
        if (use_sweep) {
            // Phase 1: Coarse sweep across bank_base values.
            int coarse_sims = sims_set ? sims : 20'000;
            std::fprintf(stderr,
                "\n=== SWEEP MODE: %d bank_base values × %zu loadouts × %d sims ===\n",
                N_SWEEP, loadouts.size(), coarse_sims);

            std::vector<double> best_scores(n, -1.0);

            for (int si = 0; si < N_SWEEP; ++si) {
                int base = SWEEP_BASES[si];
                std::fprintf(stderr, "\n--- Sweep %d/%d: bank_base = %d ---\n",
                             si + 1, N_SWEEP, base);

                std::vector<int> banks(n, base);
                std::vector<double> sweep_scores, sweep_farkles;
                run_simulation(loadouts, coarse_sims, banks,
                               sweep_scores, sweep_farkles);

                for (int i = 0; i < n; ++i) {
                    if (sweep_scores[i] > best_scores[i]) {
                        best_scores[i]      = sweep_scores[i];
                        best_bank_bases[i]   = base;
                    }
                }
            }

            // Report sweep statistics.
            std::map<int, int> base_histogram;
            for (int i = 0; i < n; ++i)
                ++base_histogram[best_bank_bases[i]];
            std::fprintf(stderr,
                "\nSweep results — optimal bank_base distribution:\n");
            for (auto &[base, count] : base_histogram)
                std::fprintf(stderr, "  bank_base %5d: %d loadouts (%.1f%%)\n",
                             base, count, 100.0 * count / n);

            // Phase 2: Final run with per-loadout optimal thresholds.
            int final_sims = sims_set ? sims : 100'000;
            std::fprintf(stderr,
                "\n=== FINAL RUN: %zu loadouts × %d sims (per-loadout optimal thresholds) ===\n",
                loadouts.size(), final_sims);

            run_simulation(loadouts, final_sims, best_bank_bases,
                           scores, farkle_rates);

        } else {
            // Single-threshold run.
            std::fprintf(stderr,
                "Evaluating %zu loadout(s) × %d simulations each "
                "(bank_base: %d)...\n",
                loadouts.size(), sims, bank);

            std::vector<int> banks(n, bank);
            run_simulation(loadouts, sims, banks, scores, farkle_rates);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Simulation error: %s\n", e.what());
        return 1;
    }

    // ------------------------------------------------------------------
    // Sort results
    // ------------------------------------------------------------------
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);

    if (!out_bin_path.empty()) {
        // Full sort for binary export.
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return scores[a] > scores[b]; });
    } else {
        int show = std::min(top_n, n);
        std::partial_sort(order.begin(), order.begin() + show, order.end(),
                          [&](int a, int b) { return scores[a] > scores[b]; });
    }

    // ------------------------------------------------------------------
    // Binary export
    // ------------------------------------------------------------------
    if (!out_bin_path.empty()) {
        try {
            write_binary(out_bin_path, loadouts, scores, farkle_rates,
                         order, pool);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "Binary export error: %s\n", e.what());
            return 1;
        }
    }

    // ------------------------------------------------------------------
    // Print results (text or JSON)
    // ------------------------------------------------------------------
    int show = std::min(top_n, n);

    if (use_json) {
        std::cout << "[\n";
        for (int rank = 0; rank < show; ++rank) {
            int i = order[rank];
            std::map<std::string, int> counts;
            for (const Die *d : loadouts[i]) ++counts[d->name];
            std::cout << "  {\"rank\": " << rank + 1
                      << ", \"expected_score\": " << std::fixed
                      << std::setprecision(1) << scores[i]
                      << ", \"farkle_rate\": " << std::setprecision(4)
                      << farkle_rates[i]
                      << ", \"bank_base\": " << best_bank_bases[i]
                      << ", \"loadout\": [";
            bool first = true;
            for (auto &[name, cnt] : counts) {
                if (!first) std::cout << ", ";
                std::cout << "{\"name\": \"" << name
                          << "\", \"count\": " << cnt << "}";
                first = false;
            }
            std::cout << "]}";
            if (rank + 1 < show) std::cout << ",";
            std::cout << "\n";
        }
        std::cout << "]\n";
    } else {
        std::cout << "\nRank  Expected Score  Farkle%  Bank  Loadout\n";
        std::cout << "----  --------------  -------  ----  ";
        std::cout << std::string(50, '-') << "\n";
        for (int rank = 0; rank < show; ++rank) {
            int i = order[rank];
            std::cout << std::setw(4) << rank + 1 << "  "
                      << std::setw(14) << std::fixed << std::setprecision(1)
                      << scores[i] << "  "
                      << std::setw(6) << std::setprecision(1)
                      << (farkle_rates[i] * 100.0) << "%  "
                      << std::setw(4) << best_bank_bases[i] << "  "
                      << describe_loadout(loadouts[i]) << "\n";
        }
    }

    if (!use_json && !die_aliases.empty()) {
        std::cout << "\nEquivalent dice (same weight distribution):\n";
        for (auto &[rep, aliases] : die_aliases) {
            std::cout << "  " << aliases[0];
            for (size_t i = 1; i < aliases.size(); ++i)
                std::cout << " = " << aliases[i];
            std::cout << "\n";
        }
    }

    return 0;
}
