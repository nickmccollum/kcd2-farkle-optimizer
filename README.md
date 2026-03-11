# KCD2 Farkle Optimizer

Choose the best combination of weighted dice for the Farkle mini-game in **Kingdom Come: Deliverance 2**.

## What This Does

1. **Dice data** — Extracted from KCD2 game files (pak) or community sources as fallback
2. **Simulation** — GPU-accelerated Monte Carlo simulation to rank loadouts
3. **Web UI** — Interactive site where you select your dice and see top combinations

## Phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | Done | Project init, repo structure |
| 2 | Done | Dice data extracted from KCD2 pak files (39 dice) |
| 3 | Done | CUDA Monte Carlo simulation engine |
| 4 | Done | Web UI with dice selector, rankings, and upgrade suggestions |

## Requirements

- **Phase 2:** KCD2 installed (Steam) for pak extraction, or use fallback community data
- **Phase 3:** NVIDIA GPU (sm_75+), CUDA Toolkit ≥ 11, CMake ≥ 3.18
- **Phase 4:** None (static site, runs in browser)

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

The simulator uses a **greedy-aggressive strategy** with dice-remaining-aware
banking thresholds (optimized per loadout via sweep). Joker dice (Devil's Head Die)
are assigned to the face value that maximises score each roll.

### Full re-simulation (e.g. after scoring changes)

```bash
cd sim/build
./farkle_sim --dice ../../data/dice.yaml --all --sweep --out-bin ../../data/results_all.bin
cd ../../data && gzip -f -k results_all.bin
```

## Running the Web UI

```bash
# From repo root; serves site/ and data/
python3 -m http.server 8080
# Open http://localhost:8080 (redirects to site/)
```

For GitHub Pages: enable Pages on the repo (Source: branch root or /docs).
The root `index.html` redirects to `site/`.

## Data Sources

- **Primary:** Extracted from KCD2 `Tables.pak` — canonical, reflects latest patches (e.g., Saint Antiochus' die was nerfed)
- **Fallback:** [kcddice.com](https://kcddice.com/blog/all-kcd2-dice-explained), community wikis

## Contributing

Dice data can be updated via pull request. See [data/README.md](data/README.md) for structure.

---

*Fan project. Not affiliated with Warhorse Studios or Deep Silver.*
