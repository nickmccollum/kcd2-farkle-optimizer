#!/usr/bin/env python3
"""
Fallback: When pak extraction fails, import dice from community data (e.g. kcddice.com).
Run extract_dice_from_pak.py first; use this only if KCD2 is not installed.

Usage: python import_dice.py
Output: data/dice.yaml (with metadata unverified: true)
"""

import sys
from pathlib import Path

# Minimal fallback data from kcddice.com (post-patch Saint Antiochus)
# Format: name -> weights [1-6]
FALLBACK_DICE = {
    "Weighted Die": [10, 1, 1, 1, 1, 1],
    "Ordinary Die": [1, 1, 1, 1, 1, 1],
    "Saint Antiochus' Die": [3, 1, 6, 1, 1, 3],
    "Pie Die": [6, 1, 3, 3, 0, 0],
    "Devil's Head Die": [1, 1, 1, 1, 1, 1],  # special joker
}


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# KCD2 Farkle dice - FALLBACK (community source)",
        "# Run extract_dice_from_pak.py when KCD2 is installed for canonical data",
        "# Source: kcddice.com (unverified)",
        "",
        "metadata:",
        "  source: community_fallback",
        "  unverified: true",
        f"  die_count: {len(FALLBACK_DICE)}",
        "",
        "dice:",
    ]

    for name, weights in FALLBACK_DICE.items():
        slug = name.lower().replace(" ", "_").replace("'", "")
        lines.append(f"  {slug}:")
        lines.append(f'    name: "{name}"')
        lines.append(f"    weights: {weights}")
        if "Devil" in name:
            lines.append("    special: joker")
        lines.append("")

    (out_dir / "dice.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Imported {len(FALLBACK_DICE)} dice (fallback) to {out_dir / 'dice.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
