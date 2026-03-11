#include "dice.h"
#include "simulate.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

// Enumerate all multisets of size 6 drawn from `pool`, respecting per-die
// count limits.  `pool[i]` = (Die pointer, max available count).
// Results are appended to `out`.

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
    // Must take enough from this die to leave remaining slots fillable.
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
        "  --have \"Die:N,...\"   Dice you own with counts, e.g. \"Weighted Die:2,Lucky Die:1\"\n"
        "  --all                Use every die in dice.yaml (1 of each, 6 needed)\n"
        "  --sims N             Simulations per loadout  (default: 100000)\n"
        "  --bank N             Bank when turn score >= N (default: 350)\n"
        "  --top N              Print top N results      (default: 10)\n"
        "  --json               Output JSON instead of plain text\n"
        "\n"
        "If neither --have nor --all is given, --all is assumed.\n"
        "\n"
        "Examples:\n"
        "  %s --have \"Lucky Die:3,Weighted Die:2,Ordinary Die:2\" --sims 200000\n"
        "  %s --all --top 20\n",
        prog, prog, prog);
}

static std::map<std::string, int> parse_have(const std::string &s)
{
    std::map<std::string, int> result;
    std::istringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        auto colon = token.rfind(':');
        if (colon == std::string::npos) {
            // No count given — default 1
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
// main
// ---------------------------------------------------------------------------

int main(int argc, char *argv[])
{
    std::string dice_path = "../data/dice.yaml";
    std::string have_str;
    bool use_all   = false;
    bool use_json  = false;
    bool sims_set  = false;
    int  sims      = 100'000;
    int  top_n     = 10;
    int  bank      = 350;  // bank once turn_score >= this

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
        } else if (std::strcmp(argv[i], "--json") == 0) {
            use_json = true;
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
        // Resolve path relative to the binary's location if relative.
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
    // Build pool (die pointer + available count)
    // ------------------------------------------------------------------
    std::vector<std::pair<const Die *, int>> pool;
    std::map<std::string, std::vector<std::string>> die_aliases;

    if (use_all) {
        // Deduplicate: dice with identical weights + joker status are
        // statistically interchangeable.  Collapse them to one representative
        // and record the equivalences for display.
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

    // Check that the pool has at least 6 dice total.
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
    // Auto-scale sims for large combination sets (only when not explicitly set).
    const int LARGE_SET = 100'000;
    if (!sims_set && static_cast<int>(loadouts.size()) > LARGE_SET) {
        int auto_sims = std::max(500, 100'000'000 / static_cast<int>(loadouts.size()));
        if (auto_sims < sims) {
            std::fprintf(stderr,
                "Note: auto-scaling sims from %d to %d for %zu loadouts.\n"
                "      Use --sims N to override.\n",
                sims, auto_sims, loadouts.size());
            sims = auto_sims;
        }
    }

    std::fprintf(stderr, "Evaluating %zu loadout(s) × %d simulations each "
                         "(bank threshold: %d)...\n",
                 loadouts.size(), sims, bank);

    // ------------------------------------------------------------------
    // Run simulation
    // ------------------------------------------------------------------
    std::vector<double> scores;
    try {
        run_simulation(loadouts, sims, bank, scores);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Simulation error: %s\n", e.what());
        return 1;
    }

    // ------------------------------------------------------------------
    // Sort and print results
    // ------------------------------------------------------------------
    std::vector<int> order(loadouts.size());
    std::iota(order.begin(), order.end(), 0);
    int show = std::min(top_n, static_cast<int>(loadouts.size()));
    std::partial_sort(order.begin(), order.begin() + show, order.end(),
                      [&](int a, int b) { return scores[a] > scores[b]; });

    if (use_json) {
        std::cout << "[\n";
        for (int rank = 0; rank < show; ++rank) {
            int i = order[rank];
            std::map<std::string, int> counts;
            for (const Die *d : loadouts[i]) ++counts[d->name];
            std::cout << "  {\"rank\": " << rank + 1
                      << ", \"expected_score\": " << std::fixed
                      << std::setprecision(1) << scores[i]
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
        std::cout << "\nRank  Expected Score  Loadout\n";
        std::cout << "----  --------------  ";
        std::cout << std::string(50, '-') << "\n";
        for (int rank = 0; rank < show; ++rank) {
            int i = order[rank];
            std::cout << std::setw(4) << rank + 1 << "  "
                      << std::setw(14) << std::fixed << std::setprecision(1)
                      << scores[i] << "  "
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
