"""
Για τη δημιουργία αυτού του αρχείου χρησιμοποιήθηκε αρκετά η βοήθεια του Claude. 
Η ιδέα καθώς και οι κανόνες είναι αυθεντικοί.
"""



from __future__ import annotations
import random
from typing import Optional
from world import World, ITEMS, RECIPES

TOOL_BREAK_CHANCE = {
    "wooden_axe":      0.2,
    "stone_axe":       0.1,
    "wooden_pickaxe":  0.2,
    "stone_pickaxe":   0.1,
}

def _roll_tool_break(world: World, tool: str) -> Optional[str]:
    """Roll for tool destruction. Returns a warning message if broken, else None."""
    chance = TOOL_BREAK_CHANCE.get(tool, 0)
    if chance and random.random() < chance:
        world.player.remove_item(tool)
        return f"Your {tool.replace('_', ' ')} broke!"
    return None


# ---------------------------------------------------------------------------
# Result returned by every action
# ---------------------------------------------------------------------------

class ActionResult:
    def __init__(self, success: bool, message: str, warnings: list[str] = None):
        self.success = success
        self.message = message
        self.warnings = warnings or []

    def __str__(self) -> str:
        lines = [self.message]
        lines.extend(self.warnings)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Precondition helpers
# ---------------------------------------------------------------------------

def _require_location(world: World, zone: str) -> Optional[str]:
    if world.player.location != zone:
        return f"You must be in the {zone} to do that. You are in the {world.player.location}."
    return None

def _require_item_in_zone(world: World, item: str) -> Optional[str]:
    if not world.find_object(world.player.location, item):
        return f"There is no {item} in the {world.player.location}."
    return None

def _check_weight(world: World, item_name: str, qty: int) -> Optional[str]:
    if not world.player.can_carry(item_name, qty):
        free = world.player.carry_capacity - world.player.current_weight
        needed = ITEMS[item_name].weight * qty
        return (
            f"Too heavy! You need {needed} weight units but only have {free} free. "
            f"Drop something first."
        )
    return None


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

ENEMY_BLOCK_MSG = "An enemy blocks your way! You must fight or flee (go to another zone) first."

def _check_enemy(world: World) -> Optional[str]:
    if world.player.enemy_present:
        return ENEMY_BLOCK_MSG
    return None


WOODEN_SWORD_OUTCOMES = [-4, -3, -2, -1, 0]
WOODEN_SWORD_WEIGHTS  = [0.30, 0.25, 0.20, 0.15, 0.10]

STONE_SWORD_OUTCOMES  = [-2, -1, 0]
STONE_SWORD_WEIGHTS   = [0.30, 0.20, 0.50]


def fight(world: World) -> ActionResult:
    if not world.player.enemy_present:
        return ActionResult(False, "There is no enemy here.")

    sword = world.player.has_tool("sword")
    if sword is None:
        return ActionResult(
            False,
            "You have no sword! You can only flee — go to another zone."
        )

    if sword == "stone_sword":
        delta = random.choices(STONE_SWORD_OUTCOMES, STONE_SWORD_WEIGHTS)[0]
    else:
        delta = random.choices(WOODEN_SWORD_OUTCOMES, WOODEN_SWORD_WEIGHTS)[0]

    world.player.hunger = max(0, world.player.hunger + delta)
    world.player.enemy_present = False

    # sword durability
    world.player.sword_durability[sword] -= 1
    sword_broke = world.player.sword_durability[sword] <= 0
    if sword_broke:
        world.player.remove_item(sword)
        world.player.sword_durability[sword] = (
            2 if sword == "wooden_sword" else 4
        )

    warnings = world.player.tick()
    if sword_broke:
        warnings.append(f"Your {sword.replace('_', ' ')} broke from the battle!")

    if delta < 0:
        result_msg = (
            f"You fight the enemy with your {sword.replace('_', ' ')} and win! "
            f"But the battle drained you. Hunger: {world.player.hunger}/10 ({delta})."
        )
    else:
        result_msg = (
            f"You fight the enemy with your {sword.replace('_', ' ')} "
            f"and win without a scratch!"
        )

    return ActionResult(True, result_msg, warnings)


def go_to(world: World, zone: str) -> ActionResult:
    if zone not in world.zones:
        return ActionResult(False, f"Unknown location: {zone}.")
    if world.player.location == zone:
        return ActionResult(False, f"You are already in the {zone}.")
    if zone == "cave" and not world.player.has("torch"):
        return ActionResult(False, "It is too dark to enter the cave without a torch. Craft one first.")

    fled = world.player.enemy_present
    leaving_cave = world.player.location == "cave"

    world.player.enemy_present = False
    world.player.location = zone
    warnings = world.player.tick()

    if leaving_cave:
        world.player.remove_item("torch")
        warnings.append("Your torch burns out as you leave the cave.")

    objects = world.describe_zone()
    flee_msg = ""
    if fled:
        world.player.hunger = max(0, world.player.hunger - 1)
        if random.random() < 0.25:
            world.player.enemy_present = True
            flee_msg = f" You flee — but the enemy follows you! Hunger: {world.player.hunger}/10."
        else:
            flee_msg = f" You flee from the enemy and lose it. Hunger: {world.player.hunger}/10."

    return ActionResult(True, f"You travel to the {zone}.{flee_msg} {objects}", warnings)


def chop(world: World, tree: str) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "forest")
    if err:
        return ActionResult(False, err)

    err = _require_item_in_zone(world, tree)
    if err:
        return ActionResult(False, err)

    if tree not in ("oak_tree", "pine_tree"):
        return ActionResult(False, f"{tree} is not a tree you can chop.")

    axe = world.player.has_tool("axe")
    if axe == "stone_axe":
        qty = 6
        tool_msg = "Your stone axe is efficient."
    elif axe == "wooden_axe":
        qty = 4
        tool_msg = "Your wooden axe helps."
    else:
        qty = 2
        tool_msg = "Chopping bare-handed is slow."

    err = _check_weight(world, "wood_log", qty)
    if err:
        free_units = world.player.carry_capacity - world.player.current_weight
        max_carry = free_units // ITEMS["wood_log"].weight
        if max_carry <= 0:
            return ActionResult(False, err)
        qty = max_carry
        tool_msg += f" You can only carry {qty} log(s) right now."

    world.player.add_item("wood_log", qty)
    warnings = world.player.tick()
    if axe:
        broke = _roll_tool_break(world, axe)
        if broke:
            warnings.append(broke)
    return ActionResult(True, f"You chop the {tree}. {tool_msg} +{qty} wood_log.", warnings)


def mine(world: World, deposit: str) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "cave")
    if err:
        return ActionResult(False, err)

    err = _require_item_in_zone(world, deposit)
    if err:
        return ActionResult(False, err)

    deposit_map = {
        "stone_deposit": "stone",
        "coal_vein":     "coal",
    }
    if deposit not in deposit_map:
        return ActionResult(False, f"{deposit} is not something you can mine.")

    pickaxe = world.player.has_tool("pickaxe")
    if pickaxe is None:
        return ActionResult(False, "You need a pickaxe to mine. Craft one first.")

    output = deposit_map[deposit]
    if output == "coal":
        base = random.randint(1, 2)
        qty = base * 2 if pickaxe == "stone_pickaxe" else base
    else:
        qty = 4 if pickaxe == "stone_pickaxe" else 2

    err = _check_weight(world, output, qty)
    if err:
        free_units = world.player.carry_capacity - world.player.current_weight
        max_carry = free_units // ITEMS[output].weight
        if max_carry <= 0:
            return ActionResult(False, err)
        qty = max_carry

    world.player.add_item(output, qty)
    warnings = world.player.tick()
    broke = _roll_tool_break(world, pickaxe)
    if broke:
        warnings.append(broke)
    return ActionResult(True, f"You mine the {deposit}. +{qty} {output}.", warnings)


def shear(world: World) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "plains")
    if err:
        return ActionResult(False, err)

    err = _require_item_in_zone(world, "sheep")
    if err:
        return ActionResult(False, err)

    warnings = world.player.tick()

    if random.random() > 0.5:
        return ActionResult(
            False,
            "The sheep runs away before you can shear it. Try again.",
            warnings
        )

    wool_qty = 2
    err = _check_weight(world, "wool", wool_qty)
    if err:
        return ActionResult(False, err, warnings)

    world.player.add_item("wool", wool_qty)

    mutton_qty = 1
    if world.player.can_carry("mutton", mutton_qty):
        world.player.add_item("mutton", mutton_qty)
        food_msg = f" +{mutton_qty} mutton."
    else:
        food_msg = " (no room for mutton)."

    return ActionResult(True, f"You shear the sheep. +{wool_qty} wool.{food_msg}", warnings)


def harvest(world: World) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "plains")
    if err:
        return ActionResult(False, err)

    err = _require_item_in_zone(world, "wheat_plant")
    if err:
        return ActionResult(False, err)

    warnings = world.player.tick()

    if random.random() > 0.75:
        return ActionResult(
            False,
            "The wheat is not ready yet. You wait. Try again next turn.",
            warnings
        )

    qty = 3
    err = _check_weight(world, "wheat", qty)
    if err:
        return ActionResult(False, err, warnings)

    world.player.add_item("wheat", qty)
    return ActionResult(True, f"You harvest the wheat. +{qty} wheat.", warnings)


def craft(world: World, item_name: str) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    recipe = next((r for r in RECIPES if r.output == item_name), None)
    if recipe is None:
        return ActionResult(False, f"No recipe known for {item_name}.")

    for ingredient, qty_needed in recipe.inputs.items():
        if not world.player.has(ingredient, qty_needed):
            have = world.player.inventory.get(ingredient, 0)
            return ActionResult(
                False,
                f"Not enough {ingredient}: need {qty_needed}, have {have}."
            )

    freed = sum(ITEMS[ing].weight * qty for ing, qty in recipe.inputs.items())
    output_weight = ITEMS[item_name].weight * recipe.output_qty
    net = output_weight - freed
    if world.player.current_weight + net > world.player.carry_capacity:
        return ActionResult(False, f"Crafting {item_name} would exceed your carry limit.")

    for ingredient, qty_needed in recipe.inputs.items():
        world.player.remove_item(ingredient, qty_needed)

    world.player.add_item(item_name, recipe.output_qty)
    warnings = world.player.tick()
    return ActionResult(
        True,
        f"You craft {recipe.output_qty}x {item_name}.",
        warnings
    )


def place(world: World, item_name: str) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "base")
    if err:
        return ActionResult(False, err)

    if not world.player.has(item_name):
        return ActionResult(False, f"You don't have a {item_name} to place.")

    world.player.remove_item(item_name)
    world.player.placed_items[item_name] = "base"
    warnings = world.player.tick()
    return ActionResult(True, f"You place the {item_name} at your base.", warnings)


def sleep(world: World) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    err = _require_location(world, "base")
    if err:
        return ActionResult(False, err)

    if world.player.placed_items.get("bed") != "base":
        return ActionResult(False, "There is no bed here. Build and place one first.")

    if world.player.energy == 10:
        return ActionResult(False, "You are not tired yet.")

    world.player.energy = 10
    warnings = world.player.tick()
    return ActionResult(True, "You sleep in your bed. Energy fully restored.", warnings)


def eat(world: World, item_name: str) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    food_values = {"bread": 7, "wheat": 4, "mutton": 5}

    if item_name not in food_values:
        return ActionResult(False, f"{item_name} is not edible.")

    if not world.player.has(item_name):
        return ActionResult(False, f"You don't have any {item_name}.")

    if world.player.hunger == 10:
        return ActionResult(False, "You are not hungry.")

    world.player.remove_item(item_name)
    restore = food_values[item_name]
    world.player.hunger = min(10, world.player.hunger + restore)
    warnings = world.player.tick()
    return ActionResult(
        True,
        f"You eat the {item_name}. Hunger: {world.player.hunger}/10.",
        warnings
    )


def drop(world: World, item_name: str, qty: int = 1) -> ActionResult:
    err = _check_enemy(world)
    if err:
        return ActionResult(False, err)
    if not world.player.has(item_name, qty):
        have = world.player.inventory.get(item_name, 0)
        return ActionResult(False, f"You only have {have}x {item_name}.")

    world.player.remove_item(item_name, qty)
    warnings = world.player.tick()
    return ActionResult(True, f"You drop {qty}x {item_name}.", warnings)


def collect(world: World, item: str) -> ActionResult:
    """Pick up a surface resource (currently only surface_coal in forest)."""
    SURFACE_SOURCES = {
        "surface_coal": ("forest", "coal", 1),
    }
    if item not in SURFACE_SOURCES:
        return ActionResult(False, f"You can't collect {item} by hand.")

    required_zone, output, qty = SURFACE_SOURCES[item]
    err = _require_location(world, required_zone)
    if err:
        return ActionResult(False, err)

    err = _require_item_in_zone(world, item)
    if err:
        return ActionResult(False, err)

    err = _check_weight(world, output, qty)
    if err:
        return ActionResult(False, err)

    world.player.add_item(output, qty)
    warnings = world.player.tick()
    return ActionResult(True, f"You pick up surface coal. +{qty} coal.", warnings)


def inspect(world: World) -> ActionResult:
    zone_desc = world.describe_zone()
    player_desc = world.player.status()
    return ActionResult(True, f"{zone_desc}\n\n{player_desc}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    world = World()

    tests = [
        ("go_to forest",       lambda: go_to(world, "forest")),
        ("chop oak_tree",      lambda: chop(world, "oak_tree")),
        ("go_to base",         lambda: go_to(world, "base")),
        ("craft planks",       lambda: craft(world, "planks")),
        ("craft stick",        lambda: craft(world, "stick")),
        ("craft wooden_axe",   lambda: craft(world, "wooden_axe")),
        ("go_to forest",       lambda: go_to(world, "forest")),
        ("chop oak_tree again",lambda: chop(world, "oak_tree")),
        ("go_to plains",       lambda: go_to(world, "plains")),
        ("shear sheep",        lambda: shear(world)),
        ("go_to base",         lambda: go_to(world, "base")),
        ("craft planks again", lambda: craft(world, "planks")),
        ("craft bed",          lambda: craft(world, "bed")),
        ("place bed",          lambda: place(world, "bed")),
        ("sleep",              lambda: sleep(world)),
        ("inspect",            lambda: inspect(world)),
    ]

    print("=" * 55)
    for label, action in tests:
        print(f"\n>>> {label}")
        result = action()
        print(result)
    print("=" * 55)
