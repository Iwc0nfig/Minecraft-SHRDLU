from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from world import ITEMS, RECIPES, World


# ---------------------------------------------------------------------------
# Parse result
# ---------------------------------------------------------------------------

@dataclass
class ParsedCommand:
    intent: str
    args: dict


class ParseError(Exception):
    pass

class AmbiguityError(Exception):
    """Raised when the command matches more than one candidate."""
    def __init__(self, message: str, candidates: list):
        super().__init__(message)
        self.candidates = candidates


# ---------------------------------------------------------------------------
# Alias map  (natural language phrase -> internal item/zone id)
# ---------------------------------------------------------------------------

ALIASES: dict[str, str] = {
    # zones
    "forest":           "forest",
    "woods":            "forest",
    "wood":             "forest",
    "plains":           "plains",
    "field":            "plains",
    "fields":           "plains",
    "cave":             "cave",
    "mines":            "cave",
    "mine":             "cave",
    "base":             "base",
    "camp":             "base",
    "home":             "base",

    # world objects
    "oak tree":         "oak_tree",
    "oak":              "oak_tree",
    "pine tree":        "pine_tree",
    "pine":             "pine_tree",
    "tree":             "tree",            # ambiguous — handled separately
    "sheep":            "sheep",
    "wheat plant":      "wheat_plant",
    "wheat":            "wheat_plant",
    "stone deposit":    "stone_deposit",
    "stones":           "stone_deposit",
    "coal vein":        "coal_vein",
    "coal deposit":     "coal_vein",

    # inventory items
    "wood log":         "wood_log",
    "wood logs":        "wood_log",
    "log":              "wood_log",
    "logs":             "wood_log",
    "planks":           "planks",
    "plank":            "planks",
    "stick":            "stick",
    "sticks":           "stick",
    "wool":             "wool",
    "bread":            "bread",
    "mutton":           "mutton",
    "meat":             "mutton",
    "stone":            "stone",
    "coal":             "coal",
    "torch":            "torch",
    "torches":          "torch",
    "wooden axe":       "wooden_axe",
    "wood axe":         "wooden_axe",
    "stone axe":        "stone_axe",
    "wooden pickaxe":   "wooden_pickaxe",
    "wood pickaxe":     "wooden_pickaxe",
    "stone pickaxe":    "stone_pickaxe",
    "wooden sword":     "wooden_sword",
    "wood sword":       "wooden_sword",
    "stone sword":      "stone_sword",
    "bed":              "bed",
    "axe":              "axe",             # ambiguous
    "pickaxe":          "pickaxe",         # ambiguous
    "sword":            "sword",           # ambiguous
    "food":             "food",            # ambiguous
}

# Intent trigger words grouped by action
INTENT_TRIGGERS: dict[str, list[str]] = {
    "go_to":   ["go to", "travel to", "move to", "head to", "walk to", "run to"],
    "chop":    ["chop", "cut down", "chop down", "cut", "fell"],
    "mine":    ["mine", "dig", "excavate", "extract"],
    "shear":   ["shear", "get wool from", "shave"],
    "harvest": ["harvest", "pick", "collect", "gather"],
    "craft":   ["craft", "make", "create", "build", "forge", "construct"],
    "place":   ["place", "put down", "set down", "deploy", "set up"],
    "sleep":   ["sleep", "rest", "go to sleep", "take a nap"],
    "eat":     ["eat", "consume", "devour", "drink"],
    "drop":    ["drop", "discard", "throw away", "toss", "leave"],
    "fight":   ["fight", "attack", "battle", "kill", "strike", "hit"],
    "collect": ["pick up", "take", "grab", "collect", "pick"],
    "inspect": ["inspect", "status", "inventory", "check",
                "what am i carrying", "what do i have", "look around",
                "show inventory", "show status"],
}


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

STRIP_WORDS = {"the", "a", "an", "some", "my"}

def _normalise(text: str) -> str:
    text = text.lower().strip()
    for ch in ".,!?":
        text = text.replace(ch, "")
    return text

def _strip_articles(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STRIP_WORDS]

def _resolve_alias(phrase: str) -> Optional[str]:
    return ALIASES.get(phrase.strip())

def _extract_quantity(tokens: list[str]) -> tuple[int, list[str]]:
    """Pull a leading number out of token list, default 1."""
    if tokens and tokens[0].isdigit():
        return int(tokens[0]), tokens[1:]
    return 1, tokens


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------

def _detect_intent(text: str) -> tuple[Optional[str], str]:
    """Return (intent, remainder_text) or (None, text)."""
    for intent, triggers in INTENT_TRIGGERS.items():
        triggers_sorted = sorted(triggers, key=len, reverse=True)
        for trigger in triggers_sorted:
            if text.startswith(trigger):
                remainder = text[len(trigger):].strip()
                return intent, remainder
    return None, text


# ---------------------------------------------------------------------------
# Argument extraction
# ---------------------------------------------------------------------------

def _best_alias(remainder: str) -> Optional[str]:
    """Try longest-match alias on the remainder string."""
    tokens = _strip_articles(remainder.split())
    phrase = " ".join(tokens)

    # try full phrase, then progressively shorter
    for length in range(len(tokens), 0, -1):
        candidate = " ".join(tokens[:length])
        resolved = _resolve_alias(candidate)
        if resolved:
            return resolved
    return None


def _resolve_ambiguous_item(alias: str, world: World) -> str:
    """Resolve generic aliases like 'tree', 'food', 'sword' against world/inventory."""
    if alias == "tree":
        trees = [o for o in world.objects_in_zone(world.player.location)
                 if o in ("oak_tree", "pine_tree")]
        if len(trees) == 0:
            raise ParseError("There are no trees here.")
        if len(trees) > 1:
            raise AmbiguityError(
                "Which tree do you mean? (oak tree / pine tree)",
                trees
            )
        return trees[0]

    if alias == "food":
        food_items = [i for i in world.player.inventory
                      if ITEMS[i].type == "food"]
        if len(food_items) == 0:
            raise ParseError("You have no food in your inventory.")
        if len(food_items) > 1:
            raise AmbiguityError(
                f"Which food do you mean? ({' / '.join(food_items)})",
                food_items
            )
        return food_items[0]

    if alias == "axe":
        options = [i for i in ("stone_axe", "wooden_axe")
                   if world.player.has(i)]
        if not options:
            raise ParseError("You don't have an axe.")
        return options[0]

    if alias == "pickaxe":
        options = [i for i in ("stone_pickaxe", "wooden_pickaxe")
                   if world.player.has(i)]
        if not options:
            raise ParseError("You don't have a pickaxe.")
        return options[0]

    if alias == "sword":
        options = [i for i in ("stone_sword", "wooden_sword")
                   if world.player.has(i)]
        if len(options) == 0:
            raise ParseError("You don't have a sword.")
        if len(options) > 1:
            raise AmbiguityError(
                f"Which sword? ({' / '.join(options)})",
                options
            )
        return options[0]

    # ambiguous craft targets (no world context needed)
    if alias in ("wooden_axe", "stone_axe", "wooden_pickaxe",
                 "stone_pickaxe", "wooden_sword", "stone_sword"):
        
        return alias

    return alias


# ---------------------------------------------------------------------------
# Main parse function
# ---------------------------------------------------------------------------

def parse(text: str, world: World) -> ParsedCommand:
    normalised = _normalise(text)
    intent, remainder = _detect_intent(normalised)

    if intent is None:
        raise ParseError(f"I don't understand: '{text}'")

    # --- fight ---
    if intent == "fight":
        return ParsedCommand(intent="fight", args={})

    # --- collect ---
    if intent == "collect":
        alias = _best_alias(remainder)
        if alias is None:
            raise ParseError(f"I don't know what '{remainder}' is.")
        source_map = {"coal": "surface_coal", "surface_coal": "surface_coal"}
        resolved = source_map.get(alias, alias)
        return ParsedCommand(intent="collect", args={"item": resolved})

    # --- intents with no arguments ---
    if intent == "inspect":
        return ParsedCommand(intent="inspect", args={})

    if intent == "sleep":
        return ParsedCommand(intent="sleep", args={})

    if intent == "shear":
        return ParsedCommand(intent="shear", args={})

    if intent == "harvest":
        return ParsedCommand(intent="harvest", args={})

    # --- go_to ---
    if intent == "go_to":
        alias = _best_alias(remainder)
        if alias is None:
            raise ParseError(f"I don't know where '{remainder}' is.")
        if alias not in world.zones:
            raise ParseError(f"'{alias}' is not a valid zone.")
        return ParsedCommand(intent="go_to", args={"zone": alias})

    # --- chop ---
    if intent == "chop":
        if not remainder:
            # no target specified — check for ambiguity
            alias = "tree"
        else:
            alias = _best_alias(remainder) or "tree"

        resolved = _resolve_ambiguous_item(alias, world)
        return ParsedCommand(intent="chop", args={"tree": resolved})

    # --- mine ---
    if intent == "mine":
        deposit_map = {
            "stone_deposit": "stone_deposit",
            "coal_vein":     "coal_vein",
            "stone":         "stone_deposit",
            "coal":          "coal_vein",
        }
        alias = _best_alias(remainder)
        if alias is None:
            # infer from what is in the cave
            deposits = [o for o in world.objects_in_zone("cave")]
            if len(deposits) == 1:
                alias = deposits[0]
            elif len(deposits) > 1:
                raise AmbiguityError(
                    f"What do you want to mine? ({' / '.join(deposits)})",
                    deposits
                )
            else:
                raise ParseError("Nothing to mine here.")
        resolved = deposit_map.get(alias, alias)
        return ParsedCommand(intent="mine", args={"deposit": resolved})

    # --- craft ---
    if intent == "craft":
        alias = _best_alias(remainder)
        if alias is None:
            raise ParseError(f"I don't know how to craft '{remainder}'.")

        # check for ambiguous craft (sword without material specified)
        if alias == "sword":
            can_make = []
            for item in ("wooden_sword", "stone_sword"):
                recipe = next((r for r in RECIPES if r.output == item), None)
                if recipe and all(world.player.has(ing, qty)
                                  for ing, qty in recipe.inputs.items()):
                    can_make.append(item)
            if len(can_make) > 1:
                raise AmbiguityError(
                    f"Which sword? ({' / '.join(can_make)})",
                    can_make
                )
            if len(can_make) == 1:
                alias = can_make[0]
            else:
                alias = "wooden_sword"  # default, recipe check will catch missing mats

        if alias == "axe":
            alias = "wooden_axe"
        if alias == "pickaxe":
            alias = "wooden_pickaxe"

        return ParsedCommand(intent="craft", args={"item": alias})

    # --- place ---
    if intent == "place":
        alias = _best_alias(remainder)
        if alias is None:
            raise ParseError(f"I don't know what '{remainder}' is.")
        
        return ParsedCommand(intent="place", args={"item": alias})

    # --- eat ---
    if intent == "eat":
        if not remainder:
            alias = "food"
        else:
            alias = _best_alias(remainder) or "food"
        resolved = _resolve_ambiguous_item(alias, world)
        
        return ParsedCommand(intent="eat", args={"item": resolved})

    # --- drop ---
    if intent == "drop":
        tokens = _strip_articles(remainder.split())
        qty, tokens = _extract_quantity(tokens)
        phrase = " ".join(tokens)
        alias = _resolve_alias(phrase) or _best_alias(phrase)
        if alias is None:
            raise ParseError(f"I don't know what '{phrase}' is.")
        return ParsedCommand(intent="drop", args={"item": alias, "qty": qty})

    raise ParseError(f"Unhandled intent: {intent}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from world import World

    world = World()
    world.player.inventory = {"bread": 1, "wheat": 1, "wooden_sword": 1, "stone_sword": 1}

    commands = [
        "go to the forest",
        "go to base",
        "chop the oak tree",
        "chop the tree",          # ambiguous — two trees in forest
        "chop",                   # ambiguous
        "mine stone",
        "harvest",
        "shear",
        "craft a bed",
        "craft planks",
        "craft sword",            # ambiguous — has both swords
        "eat",                    # ambiguous — has bread and wheat
        "eat the bread",
        "drop 3 wood logs",
        "drop stone",
        "inspect",
        "status",
        "what am i carrying",
        "gibberish command",
    ]

    print("=" * 55)
    for cmd in commands:
        print(f"\n>>> {cmd}")
        try:
            result = parse(cmd, world)
            print(f"    intent={result.intent}  args={result.args}")
        except AmbiguityError as e:
            print(f"    AMBIGUOUS: {e}  candidates={e.candidates}")
        except ParseError as e:
            print(f"    ERROR: {e}")
    print("=" * 55)
