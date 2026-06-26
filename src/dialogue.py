from __future__ import annotations
import sys
from world import World
from parser import ParsedCommand, ParseError, AmbiguityError


from executor import (

    go_to, chop, mine, shear, harvest,
    craft, place, sleep, eat, drop, collect, fight, inspect,
    ActionResult,
)


# ---------------------------------------------------------------------------
# Parser selection
# ---------------------------------------------------------------------------

def load_parser(name: str):

    if name == "rule":
        from parser import parse as parse_fn
    elif name == "learned":
        from learned_parser import parse as parse_fn
    elif name == "hf":
        from hf_parser import parse as parse_fn
    else:
        raise ValueError(f"Unknown parser: {name}. Choose rule / learned / hf.")
    return parse_fn


# ---------------------------------------------------------------------------
# Dispatch: ParsedCommand -> executor call
# ---------------------------------------------------------------------------

def dispatch(command: ParsedCommand, world: World) -> ActionResult:
    intent = command.intent
    a = command.args

    if intent == "go_to":   return go_to(world, a["zone"])
    if intent == "chop":    return chop(world, a["tree"])
    if intent == "mine":    return mine(world, a["deposit"])
    if intent == "shear":   return shear(world)
    if intent == "harvest": return harvest(world)
    if intent == "craft":   return craft(world, a["item"])
    if intent == "place":   return place(world, a["item"])
    if intent == "sleep":   return sleep(world)
    if intent == "eat":     return eat(world, a["item"])
    if intent == "drop":    return drop(world, a["item"], a.get("qty", 1))
    if intent == "fight":   return fight(world)
    if intent == "collect": return collect(world, a["item"])
    if intent == "inspect": return inspect(world)


    return ActionResult(False, f"Unknown intent: {intent}")


# ---------------------------------------------------------------------------
# Clarification helper
# ---------------------------------------------------------------------------

def ask_clarification(prompt: str, candidates: list[str]) -> str:
    """Print candidates and ask the player to pick one."""
    print(f"\n  [?] {prompt}")
    for i, c in enumerate(candidates, 1):
        print(f"      {i}. {c}")


    while True:

        raw = input("  Your choice (number or name): ").strip()
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(candidates):
                return candidates[idx]
        elif raw in candidates:
            return raw
        print("  Invalid choice, try again.")


# ---------------------------------------------------------------------------
# Main game loop
# ---------------------------------------------------------------------------

HELP_TEXT = """
Commands you can use:
  go to <zone>           — forest / plains / cave / base
  chop <tree>            — oak tree / pine tree
  mine <deposit>         — stone / coal
  shear                  — shear the sheep (plains)
  harvest                — collect wheat (plains)
  craft <item>           — planks, stick, bed, axe, pickaxe, sword, torch, bread
  place <item>           — place an item at base
  sleep                  — sleep in your bed (base)
  eat <food>             — bread / wheat
  drop [N] <item>        — drop items from inventory
  inspect / status       — show location, inventory, and survival meters
  help                   — show this message
  quit                   — exit the game
"""

def print_header(parser_name: str):



    print("=" * 55)
    print("       MINECRAFT-SHRDLU  —  Survive & Build")
    print(f"       Parser: {parser_name}")
    print("=" * 55)
    print("You wake up in a forest with nothing but your hands.")
    print("Your goal: survive, gather resources, and build a bed.")
    print('Type "help" for a list of commands.\n')


def run(parser_name: str = "rule"):
    parse = load_parser(parser_name)
    world = World()
    print_header(parser_name)
    print(inspect(world))

    while True:
        # survival check before next input
        if not world.player.is_alive():
            print("\nYou have died. Game over.")
            break

        print()
        try:
            raw = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFarewell.")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            print("You leave the world. Goodbye.")
            break


        if raw.lower() in ("help", "h", "?"):
            print(HELP_TEXT)
            continue

        # --- parse ---
        try:
            command = parse(raw, world)

        except AmbiguityError as e:
            choice = ask_clarification(str(e), e.candidates)
            # rebuild the command with the resolved choice and re-parse
            try:
                command = parse(f"{raw.split()[0]} {choice.replace('_', ' ')}", world)
            except ParseError as e2:
                print(f"  [!] {e2}")
                continue

        except ParseError as e:
            print(f"  [!] {e}")
            continue


        # --- dispatch ---
        result = dispatch(command, world)
        print(result)

        # survival check after action
        if not world.player.is_alive():
            print("\nYou have died. Game over.")
            break


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()


    ap.add_argument(
        "--parser", choices=["rule", "learned", "hf"], default="rule",
        help="Which parser to use for command understanding."
    )
    
    args = ap.parse_args()
    run(parser_name=args.parser)
