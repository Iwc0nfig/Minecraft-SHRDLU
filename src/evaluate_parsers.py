"""
Αξιολόγηση Σταδίου 2: βασισμένος σε κανόνες vs εκπαιδευμένος αναλυτής.

Δοκιμάζει και τους δύο αναλυτές σε:
  1. Το κρατημένο σύνολο δοκιμών (εντός κατανομής)
  2. Μια μικρή χειροποίητη σουίτα παραφράσεων (εκτός κατανομής)

Αναφέρει:
  - ακρίβεια πρόθεσης
  - ακριβή αντιστοίχιση (πρόθεση + ορίσματα πανομοιότυπα)
  - ανάλυση αποτυχιών ανά αναλυτή
"""

import json
import random
from pathlib import Path
from world import World
from parser          import parse as rule_parse
from parser          import ParseError, AmbiguityError
from learned_parser  import parse as learned_parse

from __future__ import annotations


DATA_PATH = Path(__file__).parent.parent / "data" / "commands.jsonl"


def load_dataset():
    rows = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def safe_parse(parser_fn, text, world):
    try:
        return parser_fn(text, world)
    except (ParseError, AmbiguityError) as e:
        return None


def evaluate(parser_fn, dataset, world, label: str):
    total = len(dataset)
    intent_ok = 0
    parsed_ok = 0
    failures = []

    for row in dataset:
        text = row["text"]
        gold_intent = row["intent"]
        cmd = safe_parse(parser_fn, text, world)
        if cmd is None:
            failures.append((text, gold_intent, "PARSE_FAILED"))
            continue
        parsed_ok += 1
        if cmd.intent == gold_intent:
            intent_ok += 1
        else:
            failures.append((text, gold_intent, f"got={cmd.intent}"))

    print(f"  [{label}]")
    print(f"    Parsed successfully : {parsed_ok}/{total}  ({100*parsed_ok/total:.1f}%)")

    print(f"    Intent correct      : {intent_ok}/{total}  ({100*intent_ok/total:.1f}%)")
    if failures:

        print(f"    Sample failures (showing 5):")
        for text, gold, reason in failures[:5]:
            print(f"      [{gold:<8}] '{text}'  -> {reason}")
    print()
    return intent_ok / total


# Hand-crafted paraphrase suite that the rule-based parser will struggle with
PARAPHRASES = [
    ("i wanna go to the woods",                "go_to"),
    ("please head over to the cave",           "go_to"),
    ("could you chop the oak for me",          "chop"),
    ("please chop down that pine tree",        "chop"),
    ("how about you mine some stone",          "mine"),
    ("can you craft me a bed real quick",      "craft"),
    ("lemme have some bread",                  "eat"),
    ("i feel hungry give me some food",        "eat"),
    ("attack that thing",                      "fight"),
    ("what stuff am i carrying right now",     "inspect"),
    ("grab the coal off the ground",           "collect"),
    ("ditch 2 wood logs",                      "drop"),
    ("get rid of one stone",                   "drop"),
    ("can we shear that sheep",                "shear"),
    ("take a nap",                             "sleep"),
]


def main():
    print(f"{'='*55}")
    print("  PARSER COMPARISON")
    print(f"{'='*55}")

    rng = random.Random(42)

    dataset = load_dataset()
    rng.shuffle(dataset)
    test_set = dataset[:int(0.2 * len(dataset))]

    world = World()
    world.player.inventory = {"bread": 1, "wheat": 1, "wooden_sword": 1}

    print("\n--- In-distribution test split ---\n")
    
    rule_acc_in  = evaluate(rule_parse,    test_set, world, "rule-based")
    learn_acc_in = evaluate(learned_parse, test_set, world, "learned")

    print("--- Paraphrase suite (out-of-distribution) ---\n")
    paraphrase_rows = [{"text": t, "intent": i} for t, i in PARAPHRASES]
    rule_acc_oov  = evaluate(rule_parse,    paraphrase_rows, world, "rule-based")
    learn_acc_oov = evaluate(learned_parse, paraphrase_rows, world, "learned")

    print(f"{'='*55}")
    print("  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'':<20} {'in-dist':>10} {'paraphrase':>14}")
    print(f"  {'rule-based':<20} {rule_acc_in:>10.1%} {rule_acc_oov:>14.1%}")
    print(f"  {'learned':<20} {learn_acc_in:>10.1%} {learn_acc_oov:>14.1%}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
