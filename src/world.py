from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Item definition
# ---------------------------------------------------------------------------

@dataclass
class Item:
    name: str
    weight: int
    type: str       # resource, tool, food, furniture, animal
    material: str   # wood, stone, wool, coal, plant
    state: str      # raw, crafted, placed, equipped


# ---------------------------------------------------------------------------
# Crafting recipe
# ---------------------------------------------------------------------------

@dataclass
class Recipe:
    inputs: Dict[str, int]   # item_name -> quantity needed
    output: str              # item_name produced
    output_qty: int = 1


# ---------------------------------------------------------------------------
# Item catalogue  (all items that can exist in the world)
# ---------------------------------------------------------------------------

ITEMS: Dict[str, Item] = {
    # --- resources (world objects, not in inventory yet) ---
    "oak_tree":        Item("oak_tree",        0,  "resource",  "wood",  "raw"),
    "pine_tree":       Item("pine_tree",        0,  "resource",  "wood",  "raw"),
    "sheep":           Item("sheep",            0,  "animal",    "wool",  "raw"),
    "wheat_plant":     Item("wheat_plant",      0,  "resource",  "plant", "raw"),
    "stone_deposit":   Item("stone_deposit",    0,  "resource",  "stone", "raw"),
    "coal_vein":       Item("coal_vein",        0,  "resource",  "coal",  "raw"),
    "surface_coal":    Item("surface_coal",     0,  "resource",  "coal",  "raw"),

    # --- inventory resources ---
    "wood_log":        Item("wood_log",         5,  "resource",  "wood",  "raw"),
    "planks":          Item("planks",           2,  "resource",  "wood",  "crafted"),
    "stick":           Item("stick",            1,  "resource",  "wood",  "crafted"),
    "wool":            Item("wool",             2,  "resource",  "wool",  "raw"),
    "wheat":           Item("wheat",            1,  "food",      "plant", "raw"),
    "bread":           Item("bread",            1,  "food",      "plant", "crafted"),
    "mutton":          Item("mutton",           2,  "food",      "meat",  "raw"),
    "stone":           Item("stone",            8,  "resource",  "stone", "raw"),
    "coal":            Item("coal",             3,  "resource",  "coal",  "raw"),

    # --- tools ---
    "wooden_axe":      Item("wooden_axe",       3,  "tool",      "wood",  "crafted"),
    "stone_axe":       Item("stone_axe",        5,  "tool",      "stone", "crafted"),
    "wooden_pickaxe":  Item("wooden_pickaxe",   3,  "tool",      "wood",  "crafted"),
    "stone_pickaxe":   Item("stone_pickaxe",    5,  "tool",      "stone", "crafted"),
    "wooden_sword":    Item("wooden_sword",     4,  "tool",      "wood",  "crafted"),
    "stone_sword":     Item("stone_sword",      6,  "tool",      "stone", "crafted"),
    "torch":           Item("torch",            1,  "tool",      "coal",  "crafted"),

    # --- furniture ---
    "bed":             Item("bed",             10,  "furniture", "wood",  "crafted"),
}


# ---------------------------------------------------------------------------
# Crafting recipes
# ---------------------------------------------------------------------------

RECIPES: List[Recipe] = [
    Recipe({"wood_log": 3},                      "planks",         6),
    Recipe({"planks": 2},                         "stick",          4),
    Recipe({"planks": 3, "stick": 2},             "wooden_axe",     1),
    Recipe({"stone": 3, "stick": 2},              "stone_axe",      1),
    Recipe({"planks": 2, "stick": 1},             "wooden_pickaxe", 1),
    Recipe({"stone": 3, "stick": 2},              "stone_pickaxe",  1),
    Recipe({"planks": 2, "stick": 1},             "wooden_sword",   1),
    Recipe({"stone": 2, "stick": 1},              "stone_sword",    1),
    Recipe({"coal": 2, "stick": 1},               "torch",          4),
    Recipe({"planks": 3, "wool": 3},              "bed",            1),
    Recipe({"wheat": 3},                          "bread",          1),
]


# ---------------------------------------------------------------------------
# World zones and their available objects
# ---------------------------------------------------------------------------

ZONES: Dict[str, List[str]] = {
    "forest": ["oak_tree", "pine_tree", "surface_coal"],
    "plains": ["sheep", "wheat_plant"],
    "cave":   ["stone_deposit", "coal_vein"],
    "base":   [],
}


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

@dataclass
class Player:
    location: str = "forest"
    inventory: Dict[str, int] = field(default_factory=dict)
    carry_capacity: int = 30
    hunger: int = 10
    energy: int = 10
    health: int = 10
    action_count: int = 0
    placed_items: Dict[str, str] = field(default_factory=dict)  # item -> zone
    enemy_present: bool = False
    sword_durability: Dict[str, int] = field(default_factory=lambda: {
        "wooden_sword": 2,
        "stone_sword":  4,
    })

    @property
    def current_weight(self) -> int:
        return sum(ITEMS[item].weight * qty for item, qty in self.inventory.items())

    def can_carry(self, item_name: str, qty: int = 1) -> bool:
        extra = ITEMS[item_name].weight * qty
        return self.current_weight + extra <= self.carry_capacity

    def has(self, item_name: str, qty: int = 1) -> bool:
        return self.inventory.get(item_name, 0) >= qty

    def has_tool(self, tool_type: str) -> Optional[str]:
        """Return the best tool of a given type the player has, or None."""
        if tool_type == "axe":
            if self.has("stone_axe"):
                return "stone_axe"
            if self.has("wooden_axe"):
                return "wooden_axe"
        if tool_type == "pickaxe":
            if self.has("stone_pickaxe"):
                return "stone_pickaxe"
            if self.has("wooden_pickaxe"):
                return "wooden_pickaxe"
        if tool_type == "sword":
            if self.has("stone_sword"):
                return "stone_sword"
            if self.has("wooden_sword"):
                return "wooden_sword"
        return None

    def add_item(self, item_name: str, qty: int = 1) -> None:
        self.inventory[item_name] = self.inventory.get(item_name, 0) + qty

    def remove_item(self, item_name: str, qty: int = 1) -> None:
        if not self.has(item_name, qty):
            raise RuntimeError(f"Not enough {item_name} in inventory.")
        self.inventory[item_name] -= qty
        if self.inventory[item_name] == 0:
            del self.inventory[item_name]

    def tick(self) -> List[str]:
        """Called after every action. Returns warning messages."""
        self.action_count += 1
        warnings = []

        if self.action_count % 5 == 0:
            self.hunger = max(0, self.hunger - 1)
            if self.hunger == 0:
                self.health = max(0, self.health - 1)
                warnings.append(f"You are starving! Health is now {self.health}.")
            else:
                warnings.append(f"You are hungry. Hunger: {self.hunger}/10.")

        if self.action_count % 10 == 0:
            self.energy = max(0, self.energy - 1)
            if self.energy == 0:
                warnings.append("You are exhausted! You must sleep.")
            else:
                warnings.append(f"You are tired. Energy: {self.energy}/10.")

        if self.action_count > 15 and not self.enemy_present:
            encounter_chance = 0.2 if self.location == "cave" else 0.1
            if random.random() < encounter_chance:
                self.enemy_present = True
                warnings.append("ENEMY! A wild creature appears! Fight or flee!")

        return warnings

    def is_alive(self) -> bool:
        return self.health > 0

    def status(self) -> str:
        lines = [
            f"Location : {self.location}",
            f"Health   : {self.health}/10",
            f"Hunger   : {self.hunger}/10",
            f"Energy   : {self.energy}/10",
            f"Weight   : {self.current_weight}/{self.carry_capacity}",
            f"Actions  : {self.action_count}",
            "Inventory:",
        ]
        if self.inventory:
            for item, qty in self.inventory.items():
                lines.append(f"  {item} x{qty}  (weight: {ITEMS[item].weight * qty})")
        else:
            lines.append("  (empty)")
        if self.placed_items:
            lines.append("Placed:")
            for item, zone in self.placed_items.items():
                lines.append(f"  {item} at {zone}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

@dataclass
class World:
    zones: Dict[str, List[str]] = field(default_factory=lambda: {
        k: list(v) for k, v in ZONES.items()
    })
    player: Player = field(default_factory=Player)

    def objects_in_zone(self, zone: str) -> List[str]:
        return self.zones.get(zone, [])

    def find_object(self, zone: str, name: str) -> bool:
        return name in self.zones.get(zone, [])

    def describe_zone(self) -> str:
        zone = self.player.location
        objects = self.zones.get(zone, [])
        if objects:
            return f"You are in the {zone}. You can see: {', '.join(objects)}."
        return f"You are in the {zone}. It is empty here."


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    world = World()
    print(world.describe_zone())
    print()
    print(world.player.status())
