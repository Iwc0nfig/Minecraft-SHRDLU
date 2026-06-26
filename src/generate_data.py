"""
Συνθετική γεννήτρια συνόλου δεδομένων για το Στάδιο 2.

Παράγει πλειάδες (κείμενο, πρόθεση, ετικέτες_θέσης) που καλύπτουν όλα τα μοτίβα εντολών
που υποστηρίζει ο αναλυτής βασισμένος σε κανόνες — καθώς και παραφράσεις που ο βασισμένος
σε κανόνες δεν μπορεί να χειριστεί, οι οποίες αποτελούν το αντικείμενο αξιολόγησης του εκπαιδευμένου μοντέλου.

Slot labels follow BIO tagging:
  O          — outside any slot
  B-ITEM     — first token of an item name
  I-ITEM     — continuation token of an item name
  B-ZONE     — first token of a zone name
  I-ZONE     — continuation token of a zone name
  B-QTY      — quantity number
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Vocabulary used in the dataset
# ---------------------------------------------------------------------------

ZONES = {
    "forest":  ["forest", "woods"],
    "plains":  ["plains", "field", "fields"],
    "cave":    ["cave", "mines"],
    "base":    ["base", "camp", "home"],
}

ITEMS = {
    "oak_tree":       ["oak tree", "oak"],
    "pine_tree":      ["pine tree", "pine"],
    "tree":           ["tree"],
    "wood_log":       ["wood log", "wood logs", "log", "logs", "wood"],
    "planks":         ["planks", "plank"],
    "stick":          ["stick", "sticks"],
    "wool":           ["wool"],
    "wheat":          ["wheat"],
    "bread":          ["bread"],
    "mutton":         ["mutton", "meat"],
    "stone":          ["stone", "stones"],
    "coal":           ["coal"],
    "surface_coal":   ["coal", "surface coal"],
    "torch":          ["torch", "torches"],
    "wooden_axe":     ["wooden axe", "wood axe"],
    "stone_axe":      ["stone axe"],
    "wooden_pickaxe": ["wooden pickaxe", "wood pickaxe"],
    "stone_pickaxe":  ["stone pickaxe"],
    "wooden_sword":   ["wooden sword", "wood sword"],
    "stone_sword":    ["stone sword"],
    "sword":          ["sword"],
    "axe":            ["axe"],
    "pickaxe":        ["pickaxe"],
    "bed":            ["bed"],
    "food":           ["food"],
    "sheep":          ["sheep"],
    "stone_deposit":  ["stone deposit", "stones"],
    "coal_vein":      ["coal vein", "coal deposit"],
    "wheat_plant":    ["wheat plant", "wheat"],
}

ARTICLES = ["", "the ", "a ", "an "]


# ---------------------------------------------------------------------------
# Templates per intent
# ---------------------------------------------------------------------------

# Each template returns (token_list, slot_list) given filler values.
# We tokenise as whitespace-split, lowercase.

def _bio_for(phrase: str, label: str) -> Tuple[List[str], List[str]]:
    """Return tokens and BIO labels for a multi-word slot phrase."""
    toks = phrase.split()
    labels = [f"B-{label}"] + [f"I-{label}"] * (len(toks) - 1)
    return toks, labels


def _make_command(
    leading: List[str],
    slot_phrase: str,
    slot_label: str,
    trailing: List[str] = None,
    qty: int = None,
) -> Tuple[List[str], List[str]]:
    """Build a command by joining leading words + slot + trailing words."""
    tokens, labels = [], []

    for w in leading:
        for t in w.split():
            tokens.append(t)
            labels.append("O")

    if qty is not None:
        tokens.append(str(qty))
        labels.append("B-QTY")

    slot_toks, slot_labs = _bio_for(slot_phrase, slot_label)
    tokens.extend(slot_toks)
    labels.extend(slot_labs)

    if trailing:
        for w in trailing:
            for t in w.split():
                tokens.append(t)
                labels.append("O")

    return tokens, labels


# ---------------------------------------------------------------------------
# Generators per intent
# ---------------------------------------------------------------------------

GO_TO_VERBS    = ["go to", "travel to", "head to", "move to", "walk to", "run to"]
CHOP_VERBS     = ["chop", "chop down", "cut down", "cut", "fell"]
MINE_VERBS     = ["mine", "dig", "excavate", "extract"]
HARVEST_VERBS  = ["harvest", "pick", "collect", "gather"]
CRAFT_VERBS    = ["craft", "make", "create", "build", "forge", "construct"]
PLACE_VERBS    = ["place", "put down", "set down", "deploy", "set up"]
EAT_VERBS      = ["eat", "consume", "devour"]
DROP_VERBS     = ["drop", "discard", "throw away", "toss", "leave"]
COLLECT_VERBS  = ["pick up", "take", "grab", "collect"]
FIGHT_VERBS    = ["fight", "attack", "battle", "kill", "strike", "hit"]
SLEEP_PHRASES  = ["sleep", "rest", "go to sleep", "take a nap"]
INSPECT_PHRASES= ["inspect", "status", "inventory", "check",
                  "what am i carrying", "what do i have",
                  "look around", "show inventory", "show status"]


def gen_go_to(rng: random.Random):
    verb = rng.choice(GO_TO_VERBS)
    zone_key = rng.choice(list(ZONES.keys()))
    zone_phrase = rng.choice(ZONES[zone_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, zone_phrase, "ZONE")


def gen_chop(rng: random.Random):
    verb = rng.choice(CHOP_VERBS)
    target_key = rng.choice(["oak_tree", "pine_tree", "tree"])
    target_phrase = rng.choice(ITEMS[target_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")


def gen_mine(rng: random.Random):
    verb = rng.choice(MINE_VERBS)
    target_key = rng.choice(["stone", "coal", "stone_deposit", "coal_vein"])
    target_phrase = rng.choice(ITEMS[target_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")


def gen_shear(rng: random.Random):
    options = [
        (["shear"], "sheep"),
        (["shear", "the"], "sheep"),
        (["get", "wool", "from", "the"], "sheep"),
    ]
    leading, slot = rng.choice(options)
    return _make_command(leading, slot, "ITEM")

def gen_harvest(rng: random.Random):
    verb = rng.choice(HARVEST_VERBS)
    target_phrase = rng.choice(ITEMS["wheat"] + ITEMS["wheat_plant"])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")



def gen_craft(rng: random.Random):
    verb = rng.choice(CRAFT_VERBS)
    craftables = ["planks", "stick", "bed", "torch", "bread",
                  "wooden_axe", "stone_axe", "wooden_pickaxe", "stone_pickaxe",
                  "wooden_sword", "stone_sword", "axe", "pickaxe", "sword"]
    target_key = rng.choice(craftables)
    target_phrase = rng.choice(ITEMS[target_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")




def gen_place(rng: random.Random):
    verb = rng.choice(PLACE_VERBS)
    target_phrase = rng.choice(ITEMS["bed"])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")





def gen_sleep(rng: random.Random):
    phrase = rng.choice(SLEEP_PHRASES)
    toks = phrase.split()
    return toks, ["O"] * len(toks)


def gen_eat(rng: random.Random):
    verb = rng.choice(EAT_VERBS)
    target_key = rng.choice(["bread", "wheat", "mutton", "food"])
    target_phrase = rng.choice(ITEMS[target_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")


def gen_drop(rng: random.Random):
    verb = rng.choice(DROP_VERBS)
    item_key = rng.choice(["wood_log", "planks", "stick", "stone", "coal",
                           "wool", "wheat", "bread"])
    
    target_phrase = rng.choice(ITEMS[item_key])
    qty = rng.choice([None, None, 1, 2, 3, 5])  # bias toward no-qty
    art = "" if qty is not None else rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM", qty=qty)


def gen_collect(rng: random.Random):
    verb = rng.choice(COLLECT_VERBS)
    target_key = rng.choice(["surface_coal", "coal"])
    target_phrase = rng.choice(ITEMS[target_key])
    art = rng.choice(ARTICLES)
    leading = [verb] + ([art.strip()] if art.strip() else [])
    return _make_command(leading, target_phrase, "ITEM")


def gen_fight(rng: random.Random):
    options = [
        rng.choice(FIGHT_VERBS),
        rng.choice(FIGHT_VERBS) + " the enemy",
        rng.choice(FIGHT_VERBS) + " it",
    ]
    phrase = rng.choice(options)
    toks = phrase.split()
    return toks, ["O"] * len(toks)


def gen_inspect(rng: random.Random):
    phrase = rng.choice(INSPECT_PHRASES)
    toks = phrase.split()
    return toks, ["O"] * len(toks)


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

INTENT_GENERATORS = {
    "go_to":   gen_go_to,
    "chop":    gen_chop,
    "mine":    gen_mine,
    "shear":   gen_shear,
    "harvest": gen_harvest,
    "craft":   gen_craft,
    "place":   gen_place,
    "sleep":   gen_sleep,
    "eat":     gen_eat,
    "drop":    gen_drop,
    "collect": gen_collect,
    "fight":   gen_fight,
    "inspect": gen_inspect,
}


def generate_dataset(n_per_intent: int = 60, seed: int = 42) -> list:
    rng = random.Random(seed)
    rows = []

    for intent, gen in INTENT_GENERATORS.items():
        seen = set()
        attempts = 0
        while len(seen) < n_per_intent and attempts < n_per_intent * 10:
            attempts += 1
            tokens, labels = gen(rng)
            key = " ".join(tokens)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "text": " ".join(tokens),
                "tokens": tokens,
                "labels": labels,
                "intent": intent,
            })
    rng.shuffle(rows)
    return rows


def save_dataset(rows: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":

    out_path = Path(__file__).parent.parent / "data" / "commands.jsonl"
    rows = generate_dataset(n_per_intent=60)
    save_dataset(rows, out_path)

    print(f"Generated {len(rows)} examples -> {out_path}")
    print()
    print("Sample rows:")

    for r in rows[:8]:
        print(f"  intent={r['intent']:<8}  text={r['text']}")
        print(f"             labels={r['labels']}")



    from collections import Counter
    intent_counts = Counter(r["intent"] for r in rows)
    print()
    print("Per-intent counts:")
    for intent, count in sorted(intent_counts.items()):
        print(f"  {intent:<10} {count}")
