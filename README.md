# KCD2 Farkle Optimizer

Choose the best combination of weighted dice for the Farkle mini-game in **Kingdom Come: Deliverance 2**.

## What This Does

1. **Dice data** — Extracted from KCD2 game files (pak) or community sources as fallback
2. **Simulation** — GPU-accelerated Monte Carlo simulation to rank loadouts
3. **Web UI** — Interactive GitHub Page where you select your dice and see top combinations

## Phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | Done | Project init, repo structure |
| 2 | Done | Dice data extracted from KCD2 pak files (39 dice) |
| 3 | Done | CUDA Monte Carlo simulation engine |
| 4 | Planned | GitHub Page with dice selector |

## Requirements

- **Phase 2:** KCD2 installed (Steam) for pak extraction, or use fallback community data
- **Phase 3:** NVIDIA GPU (sm_75+), CUDA Toolkit ≥ 11, CMake ≥ 3.18
- **Phase 4:** None (static site)

## Building the Simulator (Phase 3)

```bash
cd sim
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### Usage

```
# Rank every possible 6-die combination from the full dice set:
./build/farkle_sim --all --top 20

# Rank combinations from only the dice you own:
./build/farkle_sim --have "Lucky Die:3,Weighted Die:2,Ordinary Die:2"

# More simulations for higher accuracy, JSON output:
./build/farkle_sim --all --sims 500000 --json > results.json
```

The simulator uses a **greedy-aggressive strategy**: always keep every scoring
die and keep rolling until farkle.  Joker dice (Devil's Head Die) are assigned
to the face value that maximises score each roll.

## Data Sources

- **Primary:** Extracted from KCD2 `Tables.pak` — canonical, reflects latest patches (e.g., Saint Antiochus' die was nerfed)
- **Fallback:** [kcddice.com](https://kcddice.com/blog/all-kcd2-dice-explained), community wikis

## Contributing

Dice data can be updated via pull request. See [data/README.md](data/README.md) for structure.

---

*Fan project. Not affiliated with Warhorse Studios or Deep Silver.*
