"""
Στάδιο 2: Εκπαιδευμένος αναλυτής.

Συνδυάζει τον εκπαιδευμένο ταξινομητή προθέσεων και τον προσδιοριστή θέσεων σε μια
αδιάλειπτη υποκατάσταση της συνάρτησης `parse()` βασισμένης σε κανόνες. Επιστρέφει σε
ανάλυση ψευδωνύμων και διαχείριση ασάφειας που μοιράζεται με τον αναλυτή βασισμένο σε κανόνες.

"""
from typing import List
from __future__ import annotations
import pickle
import re
from pathlib import Path


from world import World
from parser import (
    ALIASES, ParsedCommand, ParseError, AmbiguityError,
    _resolve_ambiguous_item,
)
from train_slots import token_features


MODELS_DIR = Path(__file__).parent.parent / "models"
INTENT_PATH = MODELS_DIR / "intent_clf.pkl"
SLOTS_PATH  = MODELS_DIR / "slot_tagger.pkl"


# ---------------------------------------------------------------------------
# Lazy model loading
# ---------------------------------------------------------------------------

_intent_model = None
_slot_model = None

def _load_models():
    global _intent_model, _slot_model
    if _intent_model is None:
        with open(INTENT_PATH, "rb") as f:
            _intent_model = pickle.load(f)
    if _slot_model is None:
        with open(SLOTS_PATH, "rb") as f:
            _slot_model = pickle.load(f)
    return _intent_model, _slot_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[.,!?]", "", text)
    return text.split()


def _extract_slot_phrases(tokens: List[str], labels: List[str]):
    """Walk BIO labels and group contiguous spans by their slot type."""
    spans = []
    current_type = None
    current_toks: List[str] = []

    for tok, lab in zip(tokens, labels):
        if lab == "O":
            if current_type:
                spans.append((current_type, " ".join(current_toks)))
                current_type, current_toks = None, []
        elif lab.startswith("B-"):
            if current_type:
                spans.append((current_type, " ".join(current_toks)))
            current_type = lab[2:]
            current_toks = [tok]
        elif lab.startswith("I-") and current_type == lab[2:]:
            current_toks.append(tok)
        else:
            # malformed I- without preceding B- — treat as B-
            if current_type:
                spans.append((current_type, " ".join(current_toks)))
            current_type = lab[2:]
            current_toks = [tok]

    if current_type:
        spans.append((current_type, " ".join(current_toks)))

    return spans


def _resolve_phrase(phrase: str) -> str:
    """Resolve a slot phrase to a canonical alias id."""
    if phrase in ALIASES:
        return ALIASES[phrase]
    # try progressively shorter prefixes (handles trailing noise)
    toks = phrase.split()
    for length in range(len(toks), 0, -1):
        candidate = " ".join(toks[:length])
        if candidate in ALIASES:
            return ALIASES[candidate]
    return phrase


# ---------------------------------------------------------------------------
# Main parse function
# ---------------------------------------------------------------------------

def parse(text: str, world: World) -> ParsedCommand:
    intent_model, slot_model = _load_models()

    tokens = _tokenise(text)
    if not tokens:
        raise ParseError("Empty command.")

    intent = intent_model.predict([" ".join(tokens)])[0]

    # tag tokens for slots
    feats = [token_features(tokens, i) for i in range(len(tokens))]
    labels = slot_model.predict(feats)

    spans = _extract_slot_phrases(tokens, list(labels))

    # parse the spans into typed args
    item_phrases = [p for t, p in spans if t == "ITEM"]
    zone_phrases = [p for t, p in spans if t == "ZONE"]
    qty_phrases  = [p for t, p in spans if t == "QTY"]

    # --- arg-less intents ---
    if intent in ("inspect", "sleep", "shear", "harvest", "fight"):
        # harvest and shear can take arguments but treat as arg-less
        return ParsedCommand(intent=intent, args={})

    # --- go_to ---
    if intent == "go_to":
        if not zone_phrases:
            raise ParseError(f"I didn't catch the destination in: '{text}'.")
        

        zone = _resolve_phrase(zone_phrases[0])
        if zone not in world.zones:
            raise ParseError(f"'{zone}' is not a valid zone.")
        
        return ParsedCommand(intent="go_to", args={"zone": zone})

    # all remaining intents expect an ITEM argument
    if not item_phrases:
        raise ParseError(f"I didn't catch the target in: '{text}'.")

    raw_item = _resolve_phrase(item_phrases[0])

    # --- chop ---
    if intent == "chop":
        if raw_item == "tree":
            resolved = _resolve_ambiguous_item("tree", world)
        else:
            resolved = raw_item

        return ParsedCommand(intent="chop", args={"tree": resolved})

    # --- mine ---
    if intent == "mine":
        deposit_map = {
            "stone": "stone_deposit",
            "coal":  "coal_vein",
            "stone_deposit": "stone_deposit",
            "coal_vein":     "coal_vein",
        }
        deposit = deposit_map.get(raw_item, raw_item)
        return ParsedCommand(intent="mine", args={"deposit": deposit})

    # --- craft ---
    if intent == "craft":
        if raw_item == "axe":
            raw_item = "wooden_axe"
        elif raw_item == "pickaxe":
            raw_item = "wooden_pickaxe"
        elif raw_item == "sword":
            raw_item = _resolve_ambiguous_item("sword", world)

        return ParsedCommand(intent="craft", args={"item": raw_item})

    # --- place ---
    if intent == "place":
        return ParsedCommand(intent="place", args={"item": raw_item})

    # --- eat ---
    if intent == "eat":
        if raw_item == "food":
            raw_item = _resolve_ambiguous_item("food", world)
        return ParsedCommand(intent="eat", args={"item": raw_item})

    # --- drop ---
    if intent == "drop":
        qty = int(qty_phrases[0]) if qty_phrases else 1
        return ParsedCommand(intent="drop", args={"item": raw_item, "qty": qty})

    # --- collect ---
    if intent == "collect":
        source_map = {"coal": "surface_coal"}
        resolved = source_map.get(raw_item, raw_item)
        return ParsedCommand(intent="collect", args={"item": resolved})

    raise ParseError(f"Unhandled intent: {intent}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    world = World()
    world.player.inventory = {"bread": 1, "wheat": 1}

    samples = [
        "go to the forest",
        "i wanna head to the cave",
        "chop down the oak",
        "please mine some stone",
        "could you craft a bed",
        "lemme eat some bread",
        "fight the enemy",
        "what do i have",
        "pick up the coal",
        "drop 3 logs",
        "shear sheep",
    ]

    print(f"{'='*55}")
    print("  LEARNED PARSER — drop-in test")
    print(f"{'='*55}")
    
    for s in samples:
        try:
            cmd = parse(s, world)
            print(f"  {s:<40} -> intent={cmd.intent:<8} args={cmd.args}")
        except (ParseError, AmbiguityError) as e:
            print(f"  {s:<40} -> ERROR: {e}")
