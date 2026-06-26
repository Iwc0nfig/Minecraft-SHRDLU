"""
Αυτό το test file δημιουργήθηκε εξολοκλήρου από το Claude.


Greedy AI simulation to test whether the game rules are survivable.

Strategy:
  1. If enemy present  -> fight if sword available, else flee to plains
  2. If hunger <= 4    -> eat if food in inventory, else go get food
  3. If energy <= 3    -> go to base and sleep (if bed placed)
  4. Follow a simple goal sequence: build axe -> build sword -> build bed -> mine cave
"""

from __future__ import annotations
import random
import statistics
from world import World
from executor import (
    go_to, chop, mine, shear, harvest,
    craft, place, sleep, eat, drop, collect, fight,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def best_food(world: World):
    for item in ("bread", "mutton", "wheat"):
        if world.player.has(item):
            return item
    return None


def has_sword(world: World) -> bool:
    return world.player.has("stone_sword") or world.player.has("wooden_sword")


def do(action_fn, *args):
    """Call an action and return the result silently."""
    return action_fn(*args)


# ---------------------------------------------------------------------------
# One game simulation
# ---------------------------------------------------------------------------

def simulate_game(max_actions: int = 300, seed: int = None) -> dict:
    if seed is not None:
        random.seed(seed)

    world = World()
    log = []
    stats = {
        "enemy_encounters": 0,
        "fled": 0,
        "fights": 0,
        "swords_broken": 0,
        "hunger_crises": 0,   # times hunger hit <= 3
        "harvest_fails": 0,
        "shear_fails": 0,
        "min_hunger": 10,
        "min_energy": 10,
    }

    def act(fn, *args):
        r = fn(world, *args)
        log.append((world.player.action_count, fn.__name__, r.success, r.message[:60]))
        # track stats
        if fn.__name__ == "fight":
            if r.success:
                stats["fights"] += 1
                if "broke" in r.message or any("broke" in w for w in r.warnings):
                    stats["swords_broken"] += 1
            else:
                stats["fled"] += 1
        if fn.__name__ in ("go_to",) and "flee" in r.message:
            stats["fled"] += 1
        if fn.__name__ == "harvest" and not r.success and "not ready" in r.message:
            stats["harvest_fails"] += 1
        if fn.__name__ == "shear" and not r.success and "runs away" in r.message:
            stats["shear_fails"] += 1
        stats["min_hunger"] = min(stats["min_hunger"], world.player.hunger)
        stats["min_energy"] = min(stats["min_energy"], world.player.energy)
        return r

    bed_placed = False
    goal = "build_axe"

    for step in range(max_actions):
        p = world.player

        if not p.is_alive():
            return {"survived": False, "actions": p.action_count,
                    "cause": "health", "log": log, "stats": stats}

        # --- track enemy ---
        if p.enemy_present and step > 0:
            prev_enemy = getattr(world, "_prev_enemy", False)
            if not prev_enemy:
                stats["enemy_encounters"] += 1
        world._prev_enemy = p.enemy_present

        # --- handle enemy ---
        if p.enemy_present:
            if has_sword(world):
                act(fight)
            else:
                target = "plains" if p.location != "plains" else "forest"
                act(go_to, target)
            continue

        # --- critical hunger: eat or get food now ---
        if p.hunger <= 3:
            stats["hunger_crises"] += 1
            food = best_food(world)
            if food:
                act(eat, food)
                continue
            # no food — go get some
            if p.location != "plains":
                act(go_to, "plains")
            else:
                r = act(harvest, )
                if not r.success:
                    act(shear)
            continue

        # --- low energy: sleep ---
        if p.energy <= 2 and bed_placed:
            if p.location != "base":
                act(go_to, "base")
            else:
                act(sleep)
            continue

        # --- eat proactively when hunger <= 6 and food available ---
        if p.hunger <= 6:
            food = best_food(world)
            if food:
                act(eat, food)
                continue

        # ----------------------------------------------------------------
        # Goal-driven behaviour
        # ----------------------------------------------------------------

        if goal == "build_axe":
            # need: 3 planks + 2 sticks -> need wood logs
            if p.has("wooden_axe") or p.has("stone_axe"):
                goal = "build_sword"
                continue
            if p.has("planks", 3) and p.has("stick", 2):
                act(craft, "wooden_axe")
            elif p.has("planks", 2):
                act(craft, "stick")
            elif p.has("wood_log", 3):
                act(craft, "planks")
            else:
                if p.location != "forest":
                    act(go_to, "forest")
                else:
                    act(chop, "oak_tree")

        elif goal == "build_sword":
            if p.has("wooden_sword") or p.has("stone_sword"):
                goal = "build_bed"
                continue
            if p.has("planks", 2) and p.has("stick", 1):
                act(craft, "wooden_sword")
            elif p.has("planks", 2):
                act(craft, "stick")
            elif p.has("wood_log", 3):
                act(craft, "planks")
            else:
                if p.location != "forest":
                    act(go_to, "forest")
                else:
                    act(chop, "oak_tree")

        elif goal == "build_bed":
            if bed_placed:
                goal = "mine_cave"
                continue
            needs_planks = not p.has("planks", 3)
            needs_wool   = not p.has("wool", 3)

            if p.has("planks", 3) and p.has("wool", 3):
                if p.has("bed"):
                    if p.location != "base":
                        act(go_to, "base")
                    else:
                        act(place, "bed")
                        bed_placed = True
                else:
                    act(craft, "bed")
            elif needs_planks:
                if p.has("wood_log", 3):
                    act(craft, "planks")
                else:
                    if p.location != "forest":
                        act(go_to, "forest")
                    else:
                        act(chop, "oak_tree")
            elif needs_wool:
                if p.location != "plains":
                    act(go_to, "plains")
                else:
                    r = act(shear)
                    if not r.success:
                        act(harvest)

        elif goal == "mine_cave":
            # need torch to enter cave
            if not p.has("torch"):
                # gather coal from surface then craft
                if p.has("coal", 2) and p.has("stick", 1):
                    act(craft, "torch")
                elif p.has("stick", 1):
                    if p.location != "forest":
                        act(go_to, "forest")
                    else:
                        act(collect, "surface_coal")
                elif p.has("wood_log", 1):
                    act(craft, "planks")
                else:
                    if p.location != "forest":
                        act(go_to, "forest")
                    else:
                        act(chop, "oak_tree")
                continue

            if p.location != "cave":
                act(go_to, "cave")
            else:
                if p.has("wooden_pickaxe") or p.has("stone_pickaxe"):
                    act(mine, "stone_deposit")
                else:
                    # craft pickaxe
                    if p.has("planks", 2) and p.has("stick", 1):
                        act(craft, "wooden_pickaxe")
                    else:
                        act(go_to, "forest")  # leave cave, get materials

        # fallback: gather food if nothing urgent
        else:
            if p.location != "plains":
                act(go_to, "plains")
            else:
                act(harvest)

    return {"survived": True, "actions": world.player.action_count,
            "cause": "timeout", "log": log, "stats": stats}


# ---------------------------------------------------------------------------
# Run many simulations and report
# ---------------------------------------------------------------------------

def run_simulation(n: int = 500):
    results = [simulate_game(max_actions=300) for _ in range(n)]

    survived   = [r for r in results if r["survived"]]
    died       = [r for r in results if not r["survived"]]
    death_actions = [r["actions"] for r in died]
    surv_actions  = [r["actions"] for r in survived]

    print(f"{'='*55}")
    print(f"  GAME BALANCE SIMULATION  ({n} runs, max 300 actions)")
    print(f"{'='*55}")
    print(f"  Survived (reached 300): {len(survived):>4}  ({100*len(survived)/n:.1f}%)")
    print(f"  Died                  : {len(died):>4}  ({100*len(died)/n:.1f}%)")
    if death_actions:
        print(f"  Avg actions before death : {statistics.mean(death_actions):.1f}")
        print(f"  Earliest death           : {min(death_actions)}")
        print(f"  Latest death             : {max(death_actions)}")
    print()

    # goal progress (check log for key milestones)
    axe_built   = sum(1 for r in results if any("wooden_axe" in e[3] for e in r["log"]))
    sword_built = sum(1 for r in results if any("wooden_sword" in e[3] or "stone_sword" in e[3] for e in r["log"]))
    bed_built   = sum(1 for r in results if any("bed" in e[3] for e in r["log"]))

    def avg_stat(key):
        vals = [r["stats"][key] for r in results]
        return statistics.mean(vals)

    print(f"  Milestone reach rate (out of {n}):")
    print(f"    Built an axe   : {axe_built:>4}  ({100*axe_built/n:.1f}%)")
    print(f"    Built a sword  : {sword_built:>4}  ({100*sword_built/n:.1f}%)")
    print(f"    Built a bed    : {bed_built:>4}  ({100*bed_built/n:.1f}%)")
    print()
    print(f"  Averages per run:")
    print(f"    Enemy encounters : {avg_stat('enemy_encounters'):.1f}")
    print(f"    Fights won       : {avg_stat('fights'):.1f}")
    print(f"    Times fled       : {avg_stat('fled'):.1f}")
    print(f"    Swords broken    : {avg_stat('swords_broken'):.1f}")
    print(f"    Hunger crises    : {avg_stat('hunger_crises'):.1f}")
    print(f"    Harvest failures : {avg_stat('harvest_fails'):.1f}")
    print(f"    Shear failures   : {avg_stat('shear_fails'):.1f}")
    print(f"    Min hunger seen  : {avg_stat('min_hunger'):.1f}")
    print(f"    Min energy seen  : {avg_stat('min_energy'):.1f}")
    print(f"{'='*55}")

    # sample a death log
    if died:
        sample = min(died, key=lambda r: r["actions"])
        print(f"\n  Earliest death — action {sample['actions']}:")
        for entry in sample["log"][-8:]:
            status = "OK" if entry[2] else "!!"
            print(f"    [{status}] {entry[1]:<12} {entry[3]}")


if __name__ == "__main__":
    run_simulation(500)
