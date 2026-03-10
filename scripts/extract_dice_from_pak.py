#!/usr/bin/env python3
"""
Extract dice weights from KCD2 Tables.pak (item.xml).
Output: data/dice.yaml

Dice are <Die> elements with SideWeights="w0 w1 w2 w3 w4 w5" (faces 1-6)
and SideValues (usually 0-5 or 6 for joker). Formula: P(face) = weight/sum.
"""

import hashlib
import re
import sys
import zipfile
from pathlib import Path

# Default KCD2 install paths (Linux Steam)
KCD2_PATHS = [
    Path.home() / ".steam/debian-installation/steamapps/common/KingdomComeDeliverance2",
    Path.home() / ".steam/steam/steamapps/common/KingdomComeDeliverance2",
    Path.home() / ".local/share/Steam/steamapps/common/KingdomComeDeliverance2",
]

TABLES_PAK = "Data/Tables.pak"
ITEM_XML = "Libs/Tables/item/item.xml"

# Map internal names to friendly display names (from kcddice.com, yekbot)
NAME_MAP = {
    "dieNormal": "Ordinary Die",
    "dieSkull": "Hugo's Die",
    "dieDevil": "Devil's Head Die",
    "dieTeeth_a": "Molar Die",
    "dieTeeth_b": "Premolar Die",
    "dieTeeth_c": "Wisdom Tooth Die",
    "die_sarlatan": "St. Stephen's Die",
    "dieDevil": "Devil's Head Die",
    "zikmunduvTabor_grozavGotchaDie": "Grozav's Lucky Die",
    "dieAdversity": "Unlucky Die",
    "zachranaPtacka_die_mud": "Grimy Die",
    "dieUnlucky": "Die of Misfortune",
    "die_Vozkova": "Wagoner's Die",
    "die_Tengri": "Tengri's Die",
    "dieBalanced": "Shrinking Die",
    "zachranaPtacka_die_trojak": "Three Die",
    "die_Gamblerova_bad": "Lousy Gambler's Die",
    "dieEven": "Even Die",
    "problemovejParchant_pearlDice": "Mother-of-Pearl Die",
    "dieBlue": "Painted Die",
    "die_Antiocha": "Saint Antiochus' Die",
    "zachranaPtacka_die_klobas": "Greasy Die",
    "die_e": "Fer Die",
    "die_Ci": "Ci Die",
    "die_Lu": "Lu Die",
    "dieUnbalanced": "Unbalanced Die",
    "dieStripping": "Strip Die",
    "die_Matematikova": "Mathematician's Die",
    "dieHolyTrinity": "Holy Trinity Die",
    "die_Kralova": "King's Die",
    "die_Gamblerova_good": "Cautious Cheater's Die",
    "dieFavourable": "Favourable Die",
    "dieLucky": "Lucky Die",
    "dieLuckyQuest": "Lucky Die",
    "die_Kolacova": "Pie Die",
    "die_aranka ": "Aranka's Die",
    "die_aranka": "Aranka's Die",
    "zachranaPtacka_die_sad_sergeant": "Sad Greaser's Die",
    "dieKingdomCome": "Heavenly Kingdom Die",
    "dieOdd": "Odd Die",
    "dieCursed": "Monk's Die",
    "prepadeni_dieBarn": "Weighted Die",
}


def find_kcd2_install() -> Path | None:
    for base in KCD2_PATHS:
        pak = base / TABLES_PAK
        if pak.exists():
            return base
    return None


def get_pak_checksum(pak_path: Path) -> str:
    with open(pak_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def parse_die_weights(s: str) -> list[int]:
    return [int(x.strip()) for x in s.strip().split() if x.strip()]


def weights_to_probabilities(weights: list[int]) -> list[float]:
    total = sum(weights)
    if total == 0:
        return [0.0] * 6
    return [w / total for w in weights[:6]]


def extract_dice(item_xml_content: str) -> list[dict]:
    # Match <Die ... SideWeights="..." ... Name="..." Id="..." ... />
    pattern = r'<Die\s+([^>]+)>'
    dice = []
    for match in re.finditer(pattern, item_xml_content):
        attrs = match.group(1)
        sw = re.search(r'SideWeights="([^"]+)"', attrs)
        sv = re.search(r'SideValues="([^"]+)"', attrs)
        name = re.search(r'\bName="([^"]+)"', attrs)  # \b to avoid UIName
        uid = re.search(r'\bId="([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"', attrs, re.I)  # UUID only
        if not all([sw, name]):
            continue
        weights = parse_die_weights(sw.group(1))
        if len(weights) < 6:
            continue
        # SideValues: 0,1,2,3,4,5 = faces 1-6. Value 6 in slot 0 = Devil's Head joker
        side_values = parse_die_weights(sv.group(1)) if sv else list(range(6))
        probs = weights_to_probabilities(weights)
        internal_name = name.group(1).strip()
        display_name = NAME_MAP.get(internal_name, internal_name.replace("_", " ").strip().title())
        # Devil's Head: SideValues "6 1 2 3 4 5" means position 0 is joker (value 6)
        sv_parts = sv.group(1).split() if sv else []
        special = "joker" if sv_parts and sv_parts[0] == "6" and weights == [1] * 6 else None
        dice.append({
            "id": uid.group(1) if uid else "",
            "name": display_name,
            "internal_name": internal_name,
            "weights": weights,
            "probabilities": [round(p, 4) for p in probs],
            "special": special,
        })
    return dice


def deduplicate_dice(dice: list[dict]) -> list[dict]:
    """Remove Quest duplicates (dieLuckyQuest vs dieLucky) - keep main, drop Quest."""
    seen = {}
    for d in dice:
        base_name = d["internal_name"].replace("Quest", "").strip()
        key = base_name
        if key not in seen:
            seen[key] = d
        elif "Quest" in d["internal_name"]:
            pass  # Skip quest variant
        else:
            seen[key] = d  # Prefer non-Quest
    return list(seen.values())


def main() -> int:
    base = find_kcd2_install()
    if not base:
        print("KCD2 not found. Install paths checked:", file=sys.stderr)
        for p in KCD2_PATHS:
            print(f"  {p}", file=sys.stderr)
        return 1

    pak_path = base / TABLES_PAK
    checksum = get_pak_checksum(pak_path)

    with zipfile.ZipFile(pak_path, "r") as zf:
        item_content = zf.read(ITEM_XML).decode("utf-8", errors="replace")

    dice = extract_dice(item_content)
    dice = deduplicate_dice(dice)
    dice.sort(key=lambda d: d["name"])

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    yaml_lines = [
        "# KCD2 Farkle dice - extracted from game pak files",
        f"# Source: Tables.pak (checksum: {checksum})",
        f"# Game path: {base}",
        "# Formula: P(face) = weight / sum(weights); faces 1-6",
        "",
        "metadata:",
        f"  source: pak_extraction",
        f"  pak_checksum: {checksum}",
        f"  die_count: {len(dice)}",
        "",
        "dice:",
    ]

    seen_slugs = set()
    for d in dice:
        base_slug = re.sub(r"[^a-z0-9]+", "_", d["internal_name"].lower().strip()).strip("_")
        slug = base_slug
        n = 0
        while slug in seen_slugs:
            n += 1
            slug = f"{base_slug}_{n}"
        seen_slugs.add(slug)
        if not slug:
            slug = "die_" + (d["id"][:8] if d["id"] else "unknown")
        yaml_lines.append(f'  {slug}:')
        yaml_lines.append(f'    name: "{d["name"]}"')
        yaml_lines.append(f'    weights: {d["weights"]}')
        if d["special"]:
            yaml_lines.append(f'    special: {d["special"]}')
        yaml_lines.append(f'    id: "{d["id"]}"')

    (out_dir / "dice.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"Extracted {len(dice)} dice to {out_dir / 'dice.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
