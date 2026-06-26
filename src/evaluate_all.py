"""
Σύγκριση τριών αναλυτών: βασισμένος σε κανόνες vs εκπαιδευμένος (Στάδιο 2) vs HF (Στάδιο 3).

Εκτελεί και τους τρεις αναλυτές σε:
  1. Κρατημένο σύνολο δοκιμών (εντός κατανομής)
  2. Χειροποίητη σουίτα παραφράσεων (εκτός κατανομής)
  3. Αντίξοες / ασυνήθιστες διατυπώσεις (δυσκολότερες από τη σουίτα Σταδίου 2)

Αναφέρει ακρίβεια πρόθεσης, ποσοστό επιτυχίας ανάλυσης και αποτυχίες δίπλα-δίπλα.
"""
from __future__ import annotations
import json
import random
from pathlib import Path

from world import World
from parser         import parse as rule_parse
from parser         import ParseError, AmbiguityError
from learned_parser import parse as learned_parse
from hf_parser      import parse as hf_parse


DATA_PATH = Path(__file__).parent.parent / "data" / "commands.jsonl"


PARSERS = {
    "rule-based": rule_parse,
    "learned":    learned_parse,
    "hf":         hf_parse,
}


def load_dataset():
    rows = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    return rows


def safe_parse(parser_fn, text, world):
    try:
        return parser_fn(text, world)
    except (ParseError, AmbiguityError):
        return None


def evaluate(parser_fn, dataset, world):
    total = len(dataset)
    intent_ok = 0
    parsed_ok = 0

    failures = []


    for row in dataset:
        cmd = safe_parse(parser_fn, row["text"], world)
        if cmd is None:
            failures.append((row["text"], row["intent"], "FAILED"))
            continue
        parsed_ok += 1
        if cmd.intent == row["intent"]:
            intent_ok += 1
        else:
            failures.append((row["text"], row["intent"], f"got={cmd.intent}"))


    return {
        "total": total,
        "parsed": parsed_ok,
        "intent_ok": intent_ok,
        "failures": failures,
    }


PARAPHRASES_EASY = [
    ("i wanna go to the woods",                "go_to"),
    ("please head over to the cave",           "go_to"),
    ("could you chop the oak for me",          "chop"),
    ("how about you mine some stone",          "mine"),
    ("can you craft me a bed real quick",      "craft"),
    ("lemme have some bread",                  "eat"),
    ("attack that thing",                      "fight"),
    ("what stuff am i carrying right now",     "inspect"),
    ("ditch 2 wood logs",                      "drop"),
    ("can we shear that sheep",                "shear"),
    ("take a nap",                             "sleep"),
    ("grab some coal from the ground",         "collect"),
]

PARAPHRASES_HARD = [
    ("im freaking starving need food now",     "eat"),
    ("smack that creature with my sword",      "fight"),
    ("i need to rest for a bit",               "sleep"),
    ("got any food on me",                     "inspect"),
    ("set me up a bed at base",                "place"),
    ("toss out the extra planks",              "drop"),
    ("hop into the cave",                      "go_to"),
    ("scoop up the wheat",                     "harvest"),
    ("knock down a tree real quick",           "chop"),
    ("dig me up some coal",                    "mine"),
    ("snag that surface coal",                 "collect"),
    ("forge a sword for me",                   "craft"),
]


def print_report(name, results):
    p = results["parsed"]
    i = results["intent_ok"]
    t = results["total"]

    print(f"  [{name:<11}]  parsed: {p:>2}/{t:<3} ({100*p/t:5.1f}%)   intent: {i:>2}/{t:<3} ({100*i/t:5.1f}%)")


def section(title, dataset, world):
    print(f"\n--- {title} ({len(dataset)} examples) ---")

    all_results = {}

    for name, parser_fn in PARSERS.items():
        all_results[name] = evaluate(parser_fn, dataset, world)
        print_report(name, all_results[name])

    return all_results


def show_disagreements(title, dataset, results, max_show=8):
    """Show items where parsers disagree."""
    print(f"\n  Disagreements on {title}:")

    rows_shown = 0
    for i, (text, gold) in enumerate(dataset):
        preds = {}
        for name, res in results.items():
            # find the prediction (or FAILED)
            for f in res["failures"]:
                if f[0] == text:
                    preds[name] = f[2]
                    break
            else:
                preds[name] = gold  # got it right


        if len(set(preds.values())) > 1 and rows_shown < max_show:
            print(f"    '{text}'  [gold={gold}]")
            for name, p in preds.items():
                marker = "OK" if p == gold else "!!"
                print(f"      {name:<11} [{marker}] {p}")
            rows_shown += 1


def main():
    rng = random.Random(42)
    dataset = load_dataset()
    rng.shuffle(dataset)
    test_set = dataset[:int(0.2 * len(dataset))]

    world = World()
    world.player.inventory = {"bread": 1, "wheat": 1, "wooden_sword": 1}

    print(f"{'='*65}")
    print("  THREE-WAY PARSER COMPARISON")
    print(f"{'='*65}")


    r_in = section("In-distribution test split", test_set, world)
    easy_data = [(t, i) for t, i in PARAPHRASES_EASY]
    easy_rows = [{"text": t, "intent": i} for t, i in easy_data]
    r_easy = section("Easy paraphrases", easy_rows, world)
    show_disagreements("easy paraphrases", easy_data, r_easy)

    hard_data = [(t, i) for t, i in PARAPHRASES_HARD]
    hard_rows = [{"text": t, "intent": i} for t, i in hard_data]
    r_hard = section("Hard paraphrases (adversarial)", hard_rows, world)
    show_disagreements("hard paraphrases", hard_data, r_hard)

    print()
    print(f"{'='*65}")
    print("  FINAL SUMMARY (intent accuracy)")
    print(f"{'='*65}")
    print(f"  {'parser':<12} {'in-dist':>10} {'easy para':>12} {'hard para':>12}")

    for name in PARSERS:
        acc_in   = r_in[name]["intent_ok"]   / r_in[name]["total"]
        acc_easy = r_easy[name]["intent_ok"] / r_easy[name]["total"]
        acc_hard = r_hard[name]["intent_ok"] / r_hard[name]["total"]
        
        print(f"  {name:<12} {acc_in:>10.1%} {acc_easy:>12.1%} {acc_hard:>12.1%}")

    print(f"{'='*65}")


if __name__ == "__main__":
    main()
