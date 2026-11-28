"""
The technology tree of the era world. Knowing how is never enough: a technology also needs its
materials, the right land, enough people and, later on, enough people who do not grow food. A
single table drives the rules, so a new technology is a new row and not new code.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Set, Tuple


@dataclass(frozen=True)
class Tech:
    name: str
    era: int
    route: str  # common, hunt, fish, farm, herd, craft, move or society
    needs: Tuple[str, ...] = ()  # every one of these first
    any_of: Tuple[str, ...] = ()  # and at least one of these
    takes: Tuple[str, ...] = ()  # materials
    site: str = ""  # land it must happen on
    people: int = 1  # people working together
    free_share: float = 0.0  # share of the group not producing food
    gives: str = ""


TECHS: Sequence[Tech] = (
    # era 0: foraging
    Tech("gather", 0, "common", gives="wild food"),
    Tech("fire", 0, "common", ("gather",), takes=("wood",), gives="warmth and cooked food"),
    Tech("stone_tool", 0, "common", ("gather",), takes=("stone",), gives="faster gathering"),
    Tech("cordage", 0, "common", ("gather",), takes=("fiber",), gives="rope"),
    Tech("shelter", 0, "common", ("stone_tool", "cordage"), takes=("wood",), gives="fewer winter deaths"),
    Tech("cooking", 0, "common", ("fire",), gives="more energy from food"),
    Tech("clothing", 0, "common", ("stone_tool", "cordage"), takes=("hide",), gives="survive cold land"),
    # era 1: hunting and fishing
    Tech("spear", 1, "hunt", ("stone_tool", "cordage"), takes=("wood", "stone"), gives="small game"),
    Tech("group_hunt", 1, "hunt", ("spear",), site="steppe", people=3, gives="large game"),
    Tech("bow", 1, "hunt", ("spear",), takes=("wood", "fiber"), gives="hunt from afar"),
    Tech("hook", 1, "fish", ("stone_tool", "cordage"), site="water", gives="catch fish"),
    Tech("net", 1, "fish", ("hook",), takes=("fiber",), site="water", gives="catch many fish"),
    Tech("raft", 1, "move", ("stone_tool", "cordage"), takes=("wood",), site="water", gives="cross calm water"),
    Tech("smoking", 1, "fish", ("fire", "shelter"), takes=("wood",), gives="food keeps through winter"),
    Tech("basket", 1, "common", ("cordage",), takes=("fiber",), gives="carry more"),
    Tech("pottery", 1, "common", ("fire",), takes=("clay",), site="valley", gives="store and boil food"),
    # era 2: farming and herding
    Tech("sowing", 2, "farm", ("basket",), takes=("seed",), site="valley", gives="grow crops"),
    Tech("hoe", 2, "farm", ("sowing", "stone_tool"), takes=("wood", "stone"), gives="larger fields"),
    Tech("weeding", 2, "farm", ("hoe",), gives="weeds stop taking the field"),
    Tech("irrigation", 2, "farm", ("hoe", "pottery"), site="valley", people=6, gives="fields away from the river"),
    Tech("fallow", 2, "farm", ("hoe",), gives="soil recovers"),
    Tech("granary", 2, "farm", ("sowing", "pottery"), takes=("wood", "clay"), gives="grain keeps for years"),
    Tech("fence", 2, "herd", ("spear", "cordage"), takes=("wood",), site="steppe", gives="keep animals in"),
    Tech("domestication", 2, "herd", ("group_hunt", "fence"), site="steppe", people=3, gives="herds that breed"),
    Tech("dairy_wool", 2, "herd", ("domestication", "pottery"), gives="protein and wool without killing"),
    Tech("pack_animal", 2, "move", ("domestication",), gives="carry goods over land"),
    Tech("dugout", 2, "move", ("raft", "stone_tool"), takes=("wood",), site="water", gives="travel along the coast"),
    Tech("village", 2, "society", ("granary", "shelter"), people=15, gives="people stay and share a store"),
    # era 3: bronze
    Tech("mining", 3, "craft", ("hoe", "village"), site="hill", people=4, gives="ore from hills"),
    Tech("kiln", 3, "craft", ("pottery", "village"), takes=("clay", "wood"), gives="high heat"),
    Tech("charcoal", 3, "craft", ("kiln",), takes=("wood",), gives="fuel, and fewer trees"),
    Tech("copper_smelting", 3, "craft", ("charcoal", "mining"), takes=("copper",), free_share=0.05, gives="copper"),
    Tech("bronze", 3, "craft", ("copper_smelting",), takes=("copper", "tin"), free_share=0.1, gives="bronze"),
    Tech("bronze_tools", 3, "craft", ("bronze",), gives="faster work"),
    Tech("ard", 3, "farm", ("hoe", "pack_animal"), gives="animals pull the plough"),
    Tech("wheel", 3, "move", ("pack_animal",), takes=("wood",), gives="carts carry much more"),
    Tech("weaving", 3, "craft", ("cordage", "dairy_wool"), gives="cloth"),
    Tech("sail", 3, "move", ("dugout", "weaving"), takes=("wood",), site="water", gives="cross open sea"),
    Tech("writing", 3, "society", ("granary", "village"), free_share=0.05, gives="knowledge outlives people"),
    Tech("exchange", 3, "society", ("village",), any_of=("wheel", "sail"), gives="groups swap goods"),
    # era 4: iron and water power
    Tech("bloomery", 4, "craft", ("charcoal", "bronze_tools"), takes=("iron",), free_share=0.15, gives="iron"),
    Tech("iron_tools", 4, "craft", ("bloomery",), gives="much faster work"),
    Tech("iron_plough", 4, "farm", ("ard", "iron_tools"), gives="heavy soil can be farmed"),
    Tech("crop_rotation", 4, "farm", ("fallow", "iron_plough"), gives="no year lost to fallow"),
    Tech("water_mill", 4, "craft", ("wheel", "iron_tools"), site="river", people=6, gives="work without people"),
    Tech("road", 4, "move", ("wheel", "iron_tools"), people=20, gives="fast land transport"),
    Tech("sailing_ship", 4, "move", ("sail", "iron_tools"), takes=("wood",), site="water", gives="large sea cargo"),
    Tech("currency", 4, "society", ("exchange", "writing"), gives="trade without barter"),
    Tech("workshop", 4, "society", ("exchange", "iron_tools"), free_share=0.2, gives="full-time craftsmen"),
    Tech("town", 4, "society", ("workshop", "granary"), people=40, free_share=0.2, gives="larger groups"),
    Tech("school", 4, "society", ("writing", "town"), free_share=0.2, gives="more knowledge per child"),
    # era 5: industry
    Tech("coal_mining", 5, "craft", ("mining", "iron_tools"), takes=("coal",), people=8, gives="coal"),
    Tech("coke", 5, "craft", ("coal_mining", "kiln"), gives="fuel that spares the forest"),
    Tech("blast_furnace", 5, "craft", ("coke", "bloomery"), takes=("iron", "coal"), free_share=0.3, gives="cheap iron"),
    Tech("mine_pump", 5, "craft", ("water_mill", "coal_mining"), gives="deep mines"),
    Tech("steam_engine", 5, "craft", ("mine_pump", "blast_furnace"), free_share=0.35, gives="power from coal"),
    Tech("power_loom", 5, "craft", ("weaving", "steam_engine"), gives="machines make cloth"),
    Tech("factory", 5, "society", ("steam_engine", "workshop"), people=30, free_share=0.4, gives="mass production"),
    Tech("railway", 5, "move", ("steam_engine", "road"), takes=("iron", "coal"), people=30, gives="carry coal and grain"),
    Tech("steamship", 5, "move", ("steam_engine", "sailing_ship"), takes=("iron", "coal"), gives="carry goods by sea"),
    Tech("city", 5, "society", ("factory", "town"), any_of=("railway", "steamship"), people=50, free_share=0.5,
         gives="an industrial city"),
)
BY_NAME: Dict[str, Tech] = {t.name: t for t in TECHS}


def closure(sites: Iterable[str], materials: Iterable[str]) -> Set[str]:
    """Every technology within reach of a group that only has these lands and materials."""
    sites, materials = set(sites), set(materials)
    known: Set[str] = set()
    while True:
        new = {t.name for t in TECHS if t.name not in known and set(t.needs) <= known
               and (not t.any_of or set(t.any_of) & known) and set(t.takes) <= materials and (not t.site or t.site in sites)}
        if not new:
            return known
        known |= new
