# 🌲 Minecraft-SHRDLU

> A grounded natural-language interface for a Minecraft-inspired survival microworld — built in three progressive NLP stages, from hand-written symbolic parsing to pretrained sentence transformers.

---

## Overview

The player issues natural-language commands to a survival microworld spanning four zones (forest, plains, cave, base). The system parses the command, grounds it against the world state, checks action preconditions, and updates the simulation accordingly.

The system is implemented in **three stages of increasing sophistication**:

| Stage | Approach | Key idea |
|---|---|---|
| **1 — Symbolic** | Rule-based parser + hand-written world model | Full control, zero ambiguity tolerance |
| **2 — Classical ML** | TF-IDF + Logistic Regression intent + BIO slot tagger | Learned surface patterns from synthetic data |
| **3 — Hugging Face** | `all-MiniLM-L6-v2` sentence-transformers | Semantic generalisation over meaning, not form |

---

## Quick Start

All commands run inside the `llm_env` conda environment.

```powershell
# Interactive dialogue — pick a parser
conda run -n llm_env python src/dialogue.py --parser rule       # Stage 1: Rule-based
conda run -n llm_env python src/dialogue.py --parser learned    # Stage 2: Classical ML
conda run -n llm_env python src/dialogue.py --parser hf         # Stage 3: Hugging Face

# Regenerate dataset and retrain Stage 2 models
conda run -n llm_env python src/generate_data.py
conda run -n llm_env python src/train_intent.py
conda run -n llm_env python src/train_slots.py

# Run playability simulation (500 AI runs)
conda run -n llm_env python src/simulate.py

# Side-by-side parser comparison
conda run -n llm_env python src/evaluate_all.py
```

---

## Repository Layout

```
project/
├── data/
│   └── commands.jsonl            # 478 labelled examples (text, intent, BIO tags)
├── models/
│   ├── intent_clf.pkl            # Stage 2: logistic regression intent classifier
│   ├── slot_tagger.pkl           # Stage 2: feature-based BIO tagger
│   └── hf_exemplars.npz          # Optional cache for HF embeddings
├── src/
│   ├── world.py                  # World, Player, Item, Recipe — symbolic state
│   ├── executor.py               # 12 actions with preconditions & side-effects
│   ├── parser.py                 # Stage 1: rule-based parser + alias/ambiguity logic
│   ├── learned_parser.py         # Stage 2: intent classifier + slot tagger
│   ├── hf_parser.py              # Stage 3: sentence-transformers parser
│   ├── dialogue.py               # Game loop with --parser switch
│   ├── generate_data.py          # Synthetic labelled command generator
│   ├── train_intent.py           # Train + save intent classifier
│   ├── train_slots.py            # Train + save slot tagger
│   ├── evaluate_parsers.py       # Rule-based vs. learned comparison
│   ├── evaluate_all.py           # Three-way parser comparison (Stage 3)
│   ├── demo_dialogue.py          # Non-interactive demo script
│   └── simulate.py               # Greedy-AI playability simulation (500 runs)
└── README.md
```

---

## World Design

The world is a **survival/economic Minecraft microworld** chosen for its natural crafting hierarchy, planning depth, and rich everyday-language vocabulary.

### Ontology

| Concept | Details |
|---|---|
| **Objects (22)** | trees, logs, planks, sticks, wool, wheat, bread, mutton, stone, coal, surface coal, torch, wooden/stone axe, wooden/stone pickaxe, wooden/stone sword, bed, sheep, stone deposit, coal vein |
| **Attributes (5)** | `type` · `material` · `state` · `weight` · `location` |
| **Relations (4)** | `located_in` · `carried_by` · `placed_at` · `requires` |
| **Zones (4)** | forest · plains · cave · base |

### Survival Mechanics

These mechanics create *implicit goals* the parser cannot solve directly — the player must reason about them:

| Mechanic | Behaviour |
|---|---|
| **Hunger** | −1 every 5 actions |
| **Energy** | −1 every 10 actions |
| **Carry weight** | ≤30 units total |
| **Tool yield bonus** | bare = 2 logs · wooden axe = 4 · stone axe = 6 |
| **Tool break chance** | wooden 20% / stone 10% per use |
| **Cave torch** | required to enter, destroyed on exit |
| **Enemy spawn** | 0.1/action after action 15 (0.2 in cave) |
| **Sword durability** | wooden = 2 fights · stone = 4 fights |
| **Flee penalty** | −1 hunger · 25% follow chance |
| **Harvest probability** | 75% success |
| **Shear probability** | 50% (sheep may flee) |

### Balance Verification (`simulate.py`)

A greedy AI played 500 runs of up to 300 actions, prioritising eat-when-hungry → sleep-when-tired → fight-with-sword → flee-otherwise:

| Metric | Result |
|---|---|
| Survived to 300 actions | 100% |
| Built the bed (main goal) | 80% |
| Enemy encounters per run | 12.4 |
| Fights per run | 1.9 |
| Times fled | 15.8 |
| Hunger crises per run | 0.8 |
| Min hunger seen (avg) | 3.7 |

The 80% bed-completion rate is intentional — the game is hard enough to be interesting and easy enough to be completable.

---

## Stage 1 — Symbolic Baseline

### Pipeline

```
text  →  parse()  →  ParsedCommand(intent, args)  →  dispatch()  →  executor.<action>()  →  world mutation + ActionResult
```

### `world.py`

- `Item` dataclass: name, weight, type, material, state
- `Recipe` dataclass: inputs dict + output + output quantity
- `ITEMS`, `RECIPES`, `ZONES`: declarative catalogues
- `Player` class: location, inventory, weight, hunger, energy, health, action counter, enemy flag, sword durability
- `World` class: wraps zones and player

`Player.tick()` is the single place that decrements survival meters and rolls for enemy spawns. It is always called **after** a successful state mutation — a failed action never advances time.

### `parser.py` — Rule-Based

Three passes in order:

1. **Normalisation** — lowercase, strip punctuation
2. **Intent detection** — longest-match scan over hand-written trigger phrases per intent (`"chop"`, `"chop down"`, `"cut down"`, `"fell"`)
3. **Argument extraction** — longest-match against `ALIASES` (e.g. `"oak tree"` → `oak_tree`)

Three **ambiguity sources** raise `AmbiguityError` (not `ParseError`) so the dialogue manager can ask a clarifying question rather than fail:

- `"chop the tree"` — two trees in the forest
- `"eat"` — multiple food items in inventory
- `"craft sword"` — both swords are craftable

### `executor.py` — 12 Actions

`go_to` · `chop` · `mine` · `shear` · `harvest` · `craft` · `place` · `sleep` · `eat` · `drop` · `collect` · `fight` · `inspect`

Each action follows a consistent guard chain:

```python
def action(world, args) -> ActionResult:
    err = _check_enemy(world)        # block if enemy present (most actions)
    if err: return failure
    err = _require_location(...)     # zone preconditions
    if err: return failure
    err = _check_weight(...)         # carry capacity
    if err: return failure
    # mutate state
    warnings = world.player.tick()   # always the last step
    return ActionResult(True, message, warnings)
```

### `dialogue.py` — Game Loop

```
input → parse()
      → catch AmbiguityError → show choices → re-parse
      → catch ParseError     → print error, continue
      → dispatch()           → print result + survival warnings
      → check is_alive()     → if dead, end
```

The clarification flow mirrors classic SHRDLU behaviour: ambiguous commands trigger a dialogue, not a crash.

---

## Stage 2 — Classical ML

### Dataset

478 synthetic examples generated by `generate_data.py` using per-intent template grammars with variation across verb forms, aliases, articles, and quantity slots. Each example carries token-level BIO labels:

| Tag | Meaning |
|---|---|
| `O` | outside any slot |
| `B-ITEM` / `I-ITEM` | item phrase start / continuation |
| `B-ZONE` / `I-ZONE` | zone phrase start / continuation |
| `B-QTY` | quantity digit |

### Intent Classifier

`Pipeline(TfidfVectorizer(ngram_range=(1,2)), LogisticRegression(class_weight="balanced"))` — stratified 80/20 split.

| Metric | Score |
|---|---|
| Accuracy | **0.990** |
| Macro F1 | 0.92 |

Logistic regression is lightweight and interpretable; n-gram features capture multi-word triggers without needing a sequence model. Class weights balance the rare intents (sleep, fight, inspect).

### Slot Tagger

Per-token logistic regression with lexical features: `tok`, `is_digit`, `prefix2`, `suffix2`, `is_first`, `is_last`, `prev_tok`, `next_tok`. Vectorised with `DictVectorizer`.

| Metric | Score |
|---|---|
| Per-token accuracy | **0.99** |
| B-ITEM F1 | 0.98 |
| B-ZONE F1 | 0.96 |
| B-QTY F1 | 1.00 |

### Learned Parser Pipeline

```
text → tokenise
     → intent_model.predict(text)            # sentence-level
     → slot_model.predict(per-token feats)   # BIO tag per token
     → walk BIO labels → (type, phrase) tuples
     → resolve through rule-based ALIASES map
     → handle intent-specific quirks (e.g. craft sword → ambiguity check)
     → ParsedCommand
```

The slot resolution **reuses** the rule-based `ALIASES` intentionally: the learned model handles language variation, the alias map handles lexical normalisation.

### Stage 2 Results (vs. Rule-Based)

| Metric | Rule-based | Learned |
|---|---:|---:|
| In-distribution intent accuracy | 89.5% | **94.7%** |
| Easy-paraphrase intent accuracy | 25.0% | **83.3%** |

The learned parser correctly handles politeness (*"please"*, *"could you"*), informal phrasings (*"i wanna"*, *"lemme"*), and filler words the rule-based parser rejects outright.

#### Known Failure Cases

- `"take a nap"` → fires `collect` because `"take"` dominates over the under-represented `sleep` class
- `"get rid of one stone"` → `"get"` is not strongly associated with `drop`
- `"devour food"` → verb too rare in training data

---

## Stage 3 — Hugging Face (`all-MiniLM-L6-v2`)

### Why Sentence-Transformers

The failures in Stage 2 are fundamentally **semantic** — `"take a nap"` and `"sleep"` mean the same thing despite zero word overlap. Embedding models capture exactly this, are lightweight (~80 MB, CPU-fast), and require no fine-tuning — only a small set of canonical exemplar sentences per intent.

### Architecture

```
text  →  SentenceTransformer.encode(text)
      →  cosine-similarity against pre-computed exemplar embeddings
      →  group by intent, take max similarity per intent
      →  pick argmax intent  (reject if confidence < 0.3)
      →  reuse Stage 2 slot tagger for arguments
      →  resolve aliases (rule-based ALIASES map)
      →  ParsedCommand
```

4–10 **paraphrastic exemplars** per intent steer the embedding space toward semantic clusters rather than surface patterns. Out-of-domain inputs (nonsense, off-topic) are rejected at the 0.3 confidence threshold.

### Three-Way Results

| Parser | In-distribution | Easy paraphrases | Hard paraphrases |
|---|---:|---:|---:|
| Rule-based | 89.5% | 25.0% | 8.3% |
| Learned (Stage 2) | 94.7% | 83.3% | 66.7% |
| **HF (Stage 3)** | 83.2% | **100.0%** | 58.3% |

### Reading the Trade-Off

- **Rule-based** is fastest and most predictable when input matches templates, but collapses outside them.
- **Learned classifier** wins in-distribution because it memorises the surface patterns of the training data.
- **HF model** wins on paraphrases because it generalises by *meaning*, not surface form. It loses in-distribution because pretrained embeddings can be misled by individual cue words (e.g. `"stone"` in `"ditch 2 stones"` steers it toward `mine`).

The HF parser is essentially a nearest-neighbour classifier in embedding space. With only 4–10 exemplars per intent, a trained classifier that has seen hundreds of examples of each pattern will outperform it in-distribution. With ~1000 exemplars per intent, the HF parser would likely dominate both axes simultaneously — that gap is the deliberate cost of "no fine-tuning needed."

### Production Recommendation

A **hybrid**: HF for hard paraphrases (when learned-classifier confidence is low), the learned model as the default, rule-based as a safety net. Alternatively, fine-tune a DistilBERT on `commands.jsonl` to get both in-distribution accuracy and semantic generalisation in a single model.

---

## Failure Modes

### Rule-Based
- Any politeness or filler word: `"please"`, `"could you"`, `"i wanna"`
- Any verb outside the trigger list: `"smack"`, `"snag"`, `"scoop"`, `"hop"`
- Indirect phrasings: `"i'm hungry give me food"`

### Classical ML (Stage 2)
- Intents with few unique training forms: sleep, fight, inspect
- Semantically novel verbs: `"devour"`, `"snag"`, `"smack"`
- Lexical conflicts: `"take"` → `collect`, not `sleep`

### HF (Stage 3)
- Context-blind alias resolution: `"ditch 2 stones"` → `stone_deposit` via alias map
- Adversarial phrasings: `"scoop up the wheat"` — surface form looks like `collect`, not `harvest`

### Common Across All Parsers
- Inventory ambiguity: `"craft a sword"` when both swords are craftable — handled by design via clarification dialogue

---

## Feature Coverage

| Feature | Implementation |
|---|---|
| ≥12 objects | `world.py:ITEMS` — 22 items |
| ≥4 attribute types | type / material / state / weight / location |
| ≥3 relation types | located_in / carried_by / placed_at / requires |
| ≥2 zones | 4 zones: forest / plains / cave / base |
| ≥1 ambiguity source | 3 sources: tree / food / sword |
| ≥5 action types | 12 actions |
| Structured world model | `world.py` |
| Rule-based parser | `parser.py` |
| Reference resolution | `parser._best_alias`, `_resolve_ambiguous_item` |
| Planning / ordered execution | `executor.py` — precondition chains + state update |
| Meaningful error messages | `ActionResult.message` for every failure case |
| Example commands | `demo_dialogue.py` |
| Labelled dataset | `data/commands.jsonl` (478 examples) |
| Learned model | intent classifier + BIO slot tagger |
| Symbolic vs. learned comparison | `evaluate_parsers.py` |
| Hugging Face model | `hf_parser.py` (`all-MiniLM-L6-v2`) |
| Language variation evaluation | `evaluate_all.py` — paraphrase test suites |

---

## Tech Stack

- **Python 3.x** with `conda` environment (`llm_env`)
- `scikit-learn` — TF-IDF, logistic regression, BIO tagger
- `sentence-transformers` (`all-MiniLM-L6-v2`) — semantic intent matching
- `dataclasses` — world ontology
- Pure Python — no external game engine
