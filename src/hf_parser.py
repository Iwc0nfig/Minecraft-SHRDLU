"""
Στάδιο 3: Hugging Face parser.

Χρησιμοποιεί ένα μοντέλο sentence-transformer (all-MiniLM-L6-v2) για intent classification
via semantic similarity. Κάθε intent αντιπροσωπεύεται από ένα σύνολο exemplar
sentences των οποίων τα embeddings είναι pre-computed· στο runtime κάνουμε embed το user
input και επιλέγουμε το intent με την υψηλότερη mean cosine similarity προς τα
exemplars του.

Το slot extraction επαναχρησιμοποιεί τον εκπαιδευμένο Stage 2 slot tagger.
Γιατί sentence-transformers (all-MiniLM-L6-v2):
80MB model, runs on CPU in ms
trained on >1B sentence pairs για semantic similarity
generalises σε παραφράσεις που οι rule-based και TF-IDF parsers χάνουν
no fine-tuning required — leverages pre-trained knowledge directly
"""



import pickle
import re
from pathlib import Path
from typing import List, Dict
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer, util

from world import World
from parser import (
    ALIASES, ParsedCommand, ParseError, AmbiguityError,
    _resolve_ambiguous_item,
)
from train_slots import token_features
from learned_parser import _extract_slot_phrases, _resolve_phrase


MODEL_NAME  = "sentence-transformers/all-MiniLM-L6-v2"
MODELS_DIR  = Path(__file__).parent.parent / "models"
SLOTS_PATH  = MODELS_DIR / "slot_tagger.pkl"
EXEMPLAR_CACHE = MODELS_DIR / "hf_exemplars.npz"


# ---------------------------------------------------------------------------
# Κανονικά παραδείγματα ανά πρόθεση
# Κάθε πρόθεση έχει 6-10 φυσικούς τρόπους έκφρασης της ενέργειας.
# Αυτά ΔΕΝ είναι πανομοιότυπα με τα δεδομένα εκπαίδευσης — δίνουν έμφαση στην
# παραφραστική ποικιλία ώστε το μοντέλο embeddings να μπορεί να γενικεύει.
# ---------------------------------------------------------------------------

EXEMPLARS: Dict[str, List[str]] = {
    "go_to": [
        "go to the forest",
        "travel to the cave",
        "head over to the plains",
        "walk to my base",
        "let's move to another zone",
        "i want to go somewhere else",
        "navigate to the woods",
    ],
    "chop": [
        "chop down the tree",
        "cut the oak",
        "fell the pine tree",
        "chop wood from a tree",
        "harvest wood by cutting trees",
    ],
    "mine": [
        "mine some stone",
        "dig out coal",
        "excavate the stone deposit",
        "extract ore from the rock",
        "mine the cave wall",
    ],
    "shear": [
        "shear the sheep",
        "get wool from the sheep",
        "shave the sheep",
        "collect wool",
    ],
    "harvest": [
        "harvest wheat",
        "gather the wheat plants",
        "pick wheat from the field",
        "reap the crops",
    ],
    "craft": [
        "craft a bed",
        "make planks",
        "build a wooden axe",
        "create a torch",
        "forge a stone sword",
        "construct a pickaxe",
        "i want to make something",
    ],
    "place": [
        "place the bed",
        "put down the bed at my base",
        "deploy the bed",
        "set up the bed",
        "install the furniture",
    ],
    "sleep": [
        "sleep",
        "rest in my bed",
        "take a nap",
        "go to sleep now",
        "i need to rest",
        "let me sleep for a while",
    ],
    "eat": [
        "eat some bread",
        "consume food",
        "have a snack",
        "i'm hungry give me food",
        "eat the mutton",
        "lemme have some bread",
        "feed me",
    ],
    "drop": [
        "drop the stone",
        "discard 2 wood logs",
        "throw away the coal",
        "get rid of these stones",
        "ditch the wheat",
        "leave it behind",
    ],
    "collect": [
        "pick up the coal",
        "grab the surface coal",
        "take the coal off the ground",
        "collect that item",
        "pick that up",
    ],
    "fight": [
        "fight the enemy",
        "attack the monster",
        "kill it",
        "strike the creature",
        "battle the enemy",
        "engage in combat",
    ],
    "inspect": [
        "what do i have",
        "show my inventory",
        "check my status",
        "what am i carrying",
        "look around",
        "tell me my stats",
        "how is my health",
    ],
}


# ---------------------------------------------------------------------------
# Lazy loading
# ---------------------------------------------------------------------------

_st_model = None
_exemplar_embeddings = None
_exemplar_intents = None
_slot_model = None


def _load():
    global _st_model, _exemplar_embeddings, _exemplar_intents, _slot_model

    if _st_model is None:
        print(f"[hf_parser] loading {MODEL_NAME}...")
        _st_model = SentenceTransformer(MODEL_NAME)

    if _exemplar_embeddings is None:
        # flatten exemplars with their intent labels
        sentences, intents = [], []
        for intent, examples in EXEMPLARS.items():
            for ex in examples:
                sentences.append(ex)
                intents.append(intent)
        _exemplar_embeddings = _st_model.encode(
            sentences, convert_to_numpy=True, normalize_embeddings=True
        )
        _exemplar_intents = intents

    if _slot_model is None:
        with open(SLOTS_PATH, "rb") as f:
            _slot_model = pickle.load(f)

    return _st_model, _exemplar_embeddings, _exemplar_intents, _slot_model


# ---------------------------------------------------------------------------
# Intent prediction by mean cosine similarity to exemplars
# ---------------------------------------------------------------------------

def _predict_intent(text: str) -> tuple[str, float]:
    model, emb_matrix, intents, _ = _load()
    query_emb = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    # cosine similarity = dot product (already normalised)
    sims = (query_emb @ emb_matrix.T)[0]

    # aggregate by intent — take MAX similarity (best matching exemplar)
    intent_scores: Dict[str, float] = {}

    for intent, score in zip(intents, sims):
        intent_scores[intent] = max(intent_scores.get(intent, -1.0), float(score))

    best_intent = max(intent_scores, key=intent_scores.get)
    return best_intent, intent_scores[best_intent]


# ---------------------------------------------------------------------------
# Slot extraction (same as Stage 2)
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[.,!?]", "", text)
    return text.split()


# ---------------------------------------------------------------------------
# Public parse function
# ---------------------------------------------------------------------------

def parse(text: str, world: World) -> ParsedCommand:
    _, _, _, slot_model = _load()

    tokens = _tokenise(text)
    if not tokens:
        raise ParseError("Empty command.")

    intent, confidence = _predict_intent(text)

    # reject if confidence too low
    if confidence < 0.3:
        raise ParseError(
            f"I'm not sure what you mean (best guess: {intent}, score {confidence:.2f})."
        )

    # tag slots
    feats = [token_features(tokens, i) for i in range(len(tokens))]
    labels = slot_model.predict(feats)
    spans = _extract_slot_phrases(tokens, list(labels))

    item_phrases = [p for t, p in spans if t == "ITEM"]
    zone_phrases = [p for t, p in spans if t == "ZONE"]
    qty_phrases  = [p for t, p in spans if t == "QTY"]

    # ---- arg-less intents ----
    if intent in ("inspect", "sleep", "shear", "harvest", "fight"):
        return ParsedCommand(intent=intent, args={})

    # ---- go_to ----
    if intent == "go_to":
        if not zone_phrases:
            raise ParseError(f"I didn't catch the destination in: '{text}'.")
        zone = _resolve_phrase(zone_phrases[0])
        if zone not in world.zones:
            raise ParseError(f"'{zone}' is not a valid zone.")
        
        return ParsedCommand(intent="go_to", args={"zone": zone})

    # ---- intents that need an ITEM ----
    if not item_phrases:
        # for some intents we can still infer (e.g. "eat" with no item -> food)
        if intent == "eat":
            return ParsedCommand(intent="eat", args={"item": _resolve_ambiguous_item("food", world)})
        if intent == "chop":
            return ParsedCommand(intent="chop", args={"tree": _resolve_ambiguous_item("tree", world)})
        raise ParseError(f"I didn't catch the target in: '{text}'.")

    raw_item = _resolve_phrase(item_phrases[0])

    if intent == "chop":
        if raw_item == "tree":

            raw_item = _resolve_ambiguous_item("tree", world)
        return ParsedCommand(intent="chop", args={"tree": raw_item})

    if intent == "mine":
        deposit_map = {
            "stone": "stone_deposit", "coal": "coal_vein",
            "stone_deposit": "stone_deposit", "coal_vein": "coal_vein",
        }
        return ParsedCommand(intent="mine", args={"deposit": deposit_map.get(raw_item, raw_item)})

    if intent == "craft":
        if raw_item == "axe":      
            raw_item = "wooden_axe"
        if raw_item == "pickaxe":  
            raw_item = "wooden_pickaxe"
        if raw_item == "sword":    
            raw_item = _resolve_ambiguous_item("sword", world)
            
        return ParsedCommand(intent="craft", args={"item": raw_item})

    if intent == "place":
        return ParsedCommand(intent="place", args={"item": raw_item})

    if intent == "eat":
        if raw_item == "food":
            raw_item = _resolve_ambiguous_item("food", world)
        return ParsedCommand(intent="eat", args={"item": raw_item})

    if intent == "drop":
        qty = int(qty_phrases[0]) if qty_phrases else 1
        return ParsedCommand(intent="drop", args={"item": raw_item, "qty": qty})

    if intent == "collect":
        source_map = {"coal": "surface_coal"}
        return ParsedCommand(intent="collect", args={"item": source_map.get(raw_item, raw_item)})

    raise ParseError(f"Unhandled intent: {intent}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    world = World()
    world.player.inventory = {"bread": 1, "wheat": 1, "wooden_sword": 1}

    samples = [
        "go to the forest",
        "i wanna head over to the woods",
        "please chop down that pine tree",
        "could you mine some stone for me",
        "lemme have some bread",
        "i'm starving give me food",
        "smack that monster",
        "what stuff do i have right now",
        "take a nap please",
        "ditch 2 stones",
        "grab the coal",
        "build me a torch",
    ]

    print(f"{'='*55}")
    print("  HF PARSER (sentence-transformers) — smoke test")
    print(f"{'='*55}")
    for s in samples:
        try:
            cmd = parse(s, world)
            print(f"  {s:<45} -> {cmd.intent:<8} {cmd.args}")
        except (ParseError, AmbiguityError) as e:
            print(f"  {s:<45} -> ERROR: {e}")
