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
| 2 | Planned | Dice data curation from pak files |
| 3 | Planned | C++ CUDA simulation engine |
| 4 | Planned | GitHub Page with dice selector |

## Requirements

- **Phase 2:** KCD2 installed (Steam) for pak extraction, or use fallback community data
- **Phase 3:** NVIDIA GPU, CUDA toolkit, CMake
- **Phase 4:** None (static site)

## Data Sources

- **Primary:** Extracted from KCD2 `Tables.pak` — canonical, reflects latest patches (e.g., Saint Antiochus' die was nerfed)
- **Fallback:** [kcddice.com](https://kcddice.com/blog/all-kcd2-dice-explained), community wikis

## Contributing

Dice data can be updated via pull request. See [data/README.md](data/README.md) for structure.

---

*Fan project. Not affiliated with Warhorse Studios or Deep Silver.*
