"""
The era world. A world goes on while its civilisation lives. Each world has seven groups with a
fixed block of slots, so a birth fills an empty slot of its group and a death empties one. All
agents share one network; what a person knows lives in `knows` and dies with them.

A year is four seasons, and age is counted in the same years. A person's lifespan and their risk of
illness follow the latest era they know. The body changes with age: children are weak and eat little,
and from about three fifths of a life strength fades. Skill comes from practice, so a person's best
years come out of the two together.

Everything runs in batches over (world, slot) with no per-agent Python loop, so the cost of a step
grows with the number of slots and not with the number of worlds times a loop.

Actions: 0-3 move, 4 gather food, 5 work on a technology, 6 plant or pen animals, 7 store, 8 eat,
9 teach, 10 reproduce, 11 take from the store, 12 watch for other groups, 13 seize land, 14 trade,
15 collect materials, 16 give food to the hungriest person nearby. A person also says which
technology they work on or teach, and which item they store or take.

Farmers, fishers and herders differ in their land and in the skills their founders start with.
Nobody is given a job: skill grows with practice, is passed on in
part to a child, and fades without use, so people specialise only if it pays.
"""

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import maps
from .techtree import TECHS

MATERIALS = ("wood", "stone", "fiber", "hide", "clay", "seed", "copper", "tin", "iron", "coal")
MAT = {m: i for i, m in enumerate(MATERIALS)}
TECH = {t.name: i for i, t in enumerate(TECHS)}
ORE_CODE = {"tin": 1, "copper": 2, "iron": 3, "coal": 4}
STAPLE, PROTEIN = 0, 1
GROUP_SIZE, START = 200, 4  # slots per group, people per group at the start
NUM_GROUPS = len(maps.GROUPS)
SLOTS = GROUP_SIZE * NUM_GROUPS
MAP_SIZE = 128
YEAR = 16  # four seasons of four steps
SEASON = YEAR // 4
AGE_YEAR = YEAR
ADULT = 14 * YEAR
RIPE = 6  # steps of growing weather a crop needs
BIRTH_GAP = 3 * YEAR  # steps between two children of one person
LIFE_YEARS = (30, 35, 40, 50, 60, 80)  # lifespan by the latest era a person knows
BASE_LIFE = LIFE_YEARS[0] * YEAR
FOUNDER_AGES = (16.0, 22.0)  # the founders of a group are spread over these years of age
GROWTH_YEARS = (5, 10, 14)  # a child grows through three stages, ending at these ages
CHILD_STRENGTH = (0.15, 0.4, 0.7)  # share of an adult's work and walking
CHILD_FOOD = (0.4, 0.6, 0.9)  # share of an adult's food
CHILD_PUPIL = (1.0, 1.5, 1.5)  # how much more readily than an adult they take in what they are taught
OLD_FROM = 0.6  # share of a life after which the body fades
OLD_STRENGTH, OLD_FOOD, OLD_PUPIL = 0.5, 0.85, 0.75  # at the end of a life
LAST_BIRTH_YEAR, LAST_BIRTH_SHARE = 45, 0.8  # no children after this age or this share of a life, whichever comes first
STAPLE_BURN, PROTEIN_BURN = 1 / 20, 1 / 40  # food used per step: a full stomach lasts about a year, protein about two
HUNGRY = 0.5  # below this people eat what they have without giving up the step
CHILD_RISK = 0.0045  # extra chance per step that a child under five dies, in the first era; about three in ten die
CHILD_YEARS = 5
BAD_YEAR, BAD_HARVEST = 0.1, 0.5  # share of years when plants and crops fail, and what is left of them
TIRED_SOIL, POOR_SOIL = 0.97, 0.4  # each harvest takes this much of the fertility, down to this share of the usual
ENERGY_MEMORY = 120  # steps over which a world's energy is judged: about the last quarter of a first-era life
FRUIT_STAPLE, FRUIT_PROTEIN = 0.25, 0.125  # a fruit feeds both needs for the same time
FED_PER_GROUP = 10  # a map grows enough fruit each year to feed this many people per group
FRUITS_A_YEAR = FED_PER_GROUP * NUM_GROUPS * YEAR * STAPLE_BURN / FRUIT_STAPLE
BARE_CHANCE = 0.2  # chance per step of a catch without a hook or a spear
ILLNESS = (1 / 2000, 1 / 2500, 1 / 3300, 1 / 5000, 1 / 10000, 1 / 50000)  # fatal illness per step, by the latest era a person knows
ROT = 1 / 32  # share of carried or stored food lost each step
STORE_RANGE = 4
PACK_LIMIT = 8
TEACH_CHANCE = 0.25  # chance per step that someone next to a teacher learns, so teaching takes time
WATCH_RANGE = 15
CLAIM_RADIUS = 2  # seizing land takes the square of this radius around a person
FIGHT_COST, FIGHT_LOSS = 0.1, 0.2  # food lost by an attacker and by each defender nearby
LOOT = 0.25  # share of a store taken when its home is seized
TILL_STEPS, TUNDRA_RIPE = 3, 9  # frozen ground takes three steps to break and a longer time to ripen
TRADE_RATE = 1.0  # goods a pair can swap in one step
READ_CHANCE = 0.05  # chance per step of working at home that a person learns something from the group's writing
SHRUB = 0.05  # share of the grassland of dry maps with bushes that give wood
FOREST = 0.6  # share of the forest with trees
SEA_REACH = {"raft": 2, "dugout": 6, "sail": 98}  # how far from land each craft can go
MEAT_STAPLE = 0.5  # fish and meat also give energy, at this share of their protein
CROP_PROTEIN = 0.3  # grain also gives protein, at this share of its energy
COOKED_GAIN, BOILED_GAIN = 0.25, 0.1  # a cooked meal feeds this much more, and a pot adds to it
RAW_RISK = {"fruit": 0.0002, "crop": 0.0005, "fish": 0.002, "game": 0.002, "herd": 0.001}  # chance that a raw meal kills
KINDS = ("farm", "fish", "herd")
ROLES = ("forage", "farm", "fish", "herd", "craft", "cook")
ROLE = {r: i for i, r in enumerate(ROLES)}
FOUNDER_SKILL = 0.6  # in the work of their own civilisation
HERD_YIELD, HERD_TAKE, HERD_GROWTH = 0.3, 0.15, 0.16  # a pen on grass feeds far fewer people than a field
SKILL_BONUS = 0.5  # a full skill adds this share to the yield
PRACTICE, RUSTING = 0.01, 0.9995
FIRST_ROUTES = {"farm": ("farm",), "fish": ("fish", "move"), "herd": ("hunt", "herd")}  # what each civilisation tries first
# What the technologies of eras 3-5 give. Each value adds up over the technologies known.
PERSONAL_EFFECTS = {
    # A worker of eras 3, 4 and 5 gets 1.4, 2 and 6 times what one of era 2 gets, as in the energy index 2.5, 3.5, 5, 15.
    "tool": {"copper_smelting": 0.05, "bronze": 0.05, "bronze_tools": 0.3, "bloomery": 0.1, "iron_tools": 0.5,
             "blast_furnace": 1.0, "steam_engine": 3.0},  # more food from the same work
    "crop": {"ard": 0.25, "iron_plough": 0.25, "crop_rotation": 0.25},  # more from a field
    "comfort": {"fire": 1, "shelter": 1, "clothing": 1, "kiln": 1, "weaving": 1, "power_loom": 1},  # each cuts illness by a fifth
    "haul": {"cordage": 1, "charcoal": 1, "coke": 1, "coal_mining": 1, "mine_pump": 2},  # more materials a trip
    "carry": {"basket": 4, "pack_animal": 8, "wheel": 8, "sailing_ship": 8, "steamship": 16},
}
GROUP_EFFECTS = {  # one person who knows is enough
    "range": {"village": 4, "road": 8, "railway": 64, "steamship": 64},  # how far from home the store can be reached
    "trade": {"exchange": 1, "currency": 2},
    "invent": {"workshop": 0.5, "water_mill": 0.25, "factory": 1.0},
    "teach": {"school": 0.25},
    "lessons": {"school": 8},
    "output": {"water_mill": 0.024, "factory": 0.08, "city": 0.08},  # food per head per step that needs nobody's hands
    "keep": {"town": 1.0, "railway": 1.0},  # food in the store rots this much slower
}
WINTER = {"temperate": 0.25, "arid": 0.25, "tropical": 0.0, "cold": 0.25, "belts": 0.25}  # one season of four, or none in the tropics
CROP_YIELD = {"temperate": 1.0, "arid": 1.0, "tropical": 1.0, "cold": 0.5, "belts": 1.0}
REGROW = {"temperate": 0.008, "arid": 0.003, "tropical": 0.012, "cold": 0.004, "belts": 0.008}  # wild land feeds few people
SITES = {"steppe": (maps.STEPPE, maps.TUNDRA), "water": (maps.SHORE, maps.RIVER), "valley": (maps.VALLEY,),
         "hill": (maps.HILL,), "river": (maps.RIVER, maps.VALLEY)}
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])
NUM_CELL_CHANNELS = 21
OWN_YEARS = 2 + 1 + 1 + 2 + 2 + (2 + len(MATERIALS)) + 1  # where a person's age in years sits among their own values (see observe)
NUM_ITEMS = 2 + len(MATERIALS)  # the two foods, then the materials
NUM_SEEN = 5  # how recent, where, how many, how much they know
NUM_SELF = 2 + 2 + 2 + 2 + 2 + len(MATERIALS) + 2 + len(KINDS) + len(ROLES) + 1 + NUM_SEEN + len(TECHS)


class EraWorld:
    ACTIONS = 17

    def __init__(self, names: Sequence[str], copies: int = 4, size: int = MAP_SIZE, device=torch.device("cpu"), seed=None,
                 view_radius: int = 3, teach_limit: int = 10 ** 9, history: int = 0, show_birth_gap: bool = True,
                 show_team: bool = False, solo_reward: bool = False, restart: bool = True, critic_team: bool = False,
                 kin_reward: bool = False, lifespan: float = LIFE_YEARS[0]):
        """`history` > 0 ends each world after that many steps, at evenly spread times, so that training
        always sees civilisations at every stage. Testing leaves it at 0. `show_birth_gap` adds to what a
        person sees how long ago they last had a child, and `show_team` how well fed their group is.
        `critic_team` adds how well fed their group is as the last value, for the critic alone (see Policy's
        `critic_extra`): the actor does not see it, and the reward is unchanged. `solo_reward` is a
        diagnostic only: it pays each person for themselves, to measure how much of the noise in the
        team's reward comes from the others. `kin_reward` pays each person for themselves and for
        their children who are not yet grown, in place of the group's reward (instinct stage). With `restart` off a world stays empty after
        its last death, so that testing can measure how long civilisations last. `lifespan` sets the base
        lifespan in years (defaulting to LIFE_YEARS[0] = 30) and scales `life_steps` proportionately."""
        assert lifespan > 0, "lifespan must be positive"
        self.lifespan = float(lifespan)
        self.device, self.r, self.teach_limit, self.history = device, view_radius, teach_limit, history
        self.show_birth_gap, self.show_team, self.solo_reward = show_birth_gap, show_team, solo_reward
        self.critic_columns = 1 if critic_team else 0
        self.kin_reward = kin_reward
        self.restart = restart
        self.living_only = False  # observe only the living: most slots are empty, and training has no use for them
        self.effects = None  # what people's knowledge gives them, worked out once during a step
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(seed) if seed is not None else 0)
        self.k = 2 * view_radius + 1
        self.layouts = [maps.build_map(name, size) for name in names]
        self.source = torch.arange(len(names), device=device).repeat_interleave(copies)  # map of each world
        self.W, self.A, self.L = len(self.source), SLOTS, size + 2 * view_radius
        self.N = self.W * self.A
        self._load_maps(size)
        self._load_tech_table()
        offs = torch.arange(-self.r, self.r + 1, device=device)
        self.win_dy, self.win_dx = offs.view(1, self.k, 1), offs.view(1, 1, self.k)
        claim = torch.arange(-CLAIM_RADIUS, CLAIM_RADIUS + 1, device=device)
        self.claim_dy, self.claim_dx = (c.reshape(1, -1) for c in torch.meshgrid(claim, claim, indexing="ij"))
        ring = torch.arange(-1, 2, device=device)
        self.ring_dy, self.ring_dx = (c.reshape(1, -1) for c in torch.meshgrid(ring, ring, indexing="ij"))  # a cell and the eight around it
        self.moves = MOVES.to(device)
        self.w_idx = torch.arange(self.W, device=device).unsqueeze(1).expand(self.W, self.A)
        self.group = (torch.arange(self.A, device=device) // GROUP_SIZE).unsqueeze(0).expand(self.W, self.A)
        kinds = torch.tensor([KINDS.index(kind) for kind in maps.GROUPS], device=device)
        self.group_kind = kinds
        self.kind = kinds[self.group]
        self.t = 0
        self.born = torch.zeros(self.W, dtype=torch.long, device=device)
        self.reset_worlds(torch.ones(self.W, dtype=torch.bool, device=device))
        self.born = -(torch.arange(self.W, device=device) * history // self.W)
        self._body_by_age()

    # ---------------- static tables

    def _load_maps(self, size):
        r = self.r
        terrain, homes, ores, home_land = [], [], [], []
        for layout in self.layouts:
            terrain.append(np.pad(layout.terrain, r, constant_values=maps.SEA))
            homes.append([(y + r, x + r) for _, y, x in layout.homes])
            grid = np.zeros_like(terrain[-1])
            for ore, cells in layout.ores.items():
                for y, x in cells:
                    grid[y + r - 1:y + r + 2, x + r - 1:x + r + 2] = ORE_CODE[ore]
            ores.append(grid)
            held = np.full_like(terrain[-1], -1)
            for group, (y, x) in enumerate(homes[-1]):
                held[max(y - STORE_RANGE, 0):y + STORE_RANGE + 1, max(x - STORE_RANGE, 0):x + STORE_RANGE + 1] = group
            home_land.append(held)
        device = self.device
        self.terrain = torch.tensor(np.stack(terrain), dtype=torch.long, device=device)[self.source]
        self.homes = torch.tensor(homes, dtype=torch.long, device=device)[self.source]
        self.ore = torch.tensor(np.stack(ores), dtype=torch.long, device=device)[self.source]
        self.home_land = torch.tensor(np.stack(home_land), dtype=torch.long, device=device)[self.source]
        t = self.terrain
        self.walkable = (t != maps.SEA) & (t != maps.MOUNTAIN)
        self.plant_land = (t == maps.VALLEY) | (t == maps.FOREST) | (t == maps.STEPPE) | (t == maps.JUNGLE)
        self.tree_land = (t == maps.FOREST) | (t == maps.JUNGLE)
        dry = torch.tensor([layout.spec[2] == "arid" for layout in self.layouts], device=device)[self.source].view(-1, 1, 1)
        self.tree_share = FOREST * self.tree_land.float() + SHRUB * (dry & (t == maps.STEPPE)).float()
        self.pasture = (t == maps.STEPPE) | (t == maps.TUNDRA)
        self.fishing = (t == maps.SHORE) | (t == maps.RIVER)
        self.farmland = t == maps.VALLEY
        self.frozen = t == maps.TUNDRA
        self.ripe_at = torch.where(self.frozen, TUNDRA_RIPE, RIPE).float()
        self.usual_fertility = self.farmland.float() + 0.6 * ((self.plant_land | self.frozen) & ~self.farmland).float()
        self.rock = t == maps.HILL
        climates = [layout.spec[2] for layout in self.layouts]
        self.winter_share = torch.tensor([WINTER[c] for c in climates], device=device)[self.source]
        usual = torch.tensor([REGROW[c] for c in climates], device=device)[self.source]
        growing_steps = YEAR * (1 - self.winter_share)
        needed = FRUITS_A_YEAR / (self.plant_land.sum((1, 2)).float() * growing_steps)
        self.regrow = torch.maximum(usual, needed).view(-1, 1, 1)
        self.crop_yield = torch.tensor([CROP_YIELD[c] for c in climates], device=device)[self.source]
        self._load_sea()

    def _load_sea(self):
        """Steps from each sea cell to the nearest land. Land, mountains and the map's edge are out of reach."""
        reached = self.walkable.float().unsqueeze(1)
        gap = torch.full_like(self.terrain, 99)
        for step in range(1, 7):
            grown = F.max_pool2d(reached, 3, 1, 1)
            gap = torch.where((grown > reached).squeeze(1) & (self.terrain == maps.SEA), torch.full_like(gap, step), gap)
            reached = grown
        gap = torch.where((self.terrain == maps.SEA) & (gap == 99), torch.full_like(gap, 98), gap)
        inside = torch.zeros_like(gap, dtype=torch.bool)
        inside[:, self.r:-self.r, self.r:-self.r] = True
        self.sea_gap = torch.where(inside, gap, torch.full_like(gap, 99))

    def _load_tech_table(self):
        T, device = len(TECHS), self.device
        self.needs = torch.zeros(T, T, device=device)
        self.any_of = torch.zeros(T, T, device=device)
        self.takes = torch.zeros(T, len(MATERIALS), device=device)
        self.site_mask = torch.ones(T, 11, dtype=torch.bool, device=device)
        self.people = torch.zeros(T, device=device)
        self.free_share = torch.zeros(T, device=device)
        for i, tech in enumerate(TECHS):
            for name in tech.needs:
                self.needs[i, TECH[name]] = 1
            for name in tech.any_of:
                self.any_of[i, TECH[name]] = 1
            for material in tech.takes:
                self.takes[i, MAT[material]] = 1
            if tech.site:
                self.site_mask[i] = False
                self.site_mask[i, list(SITES[tech.site])] = True
            self.people[i], self.free_share[i] = tech.people, tech.free_share
        self.need_count = self.needs.sum(1)
        self.has_any = self.any_of.sum(1) > 0
        self.tech_era = torch.tensor([tech.era for tech in TECHS], device=device)
        self.illness = torch.tensor(ILLNESS, device=device)
        self.base_life = self.lifespan * YEAR
        self.life_steps = torch.tensor(LIFE_YEARS, device=device).float() * YEAR
        if self.lifespan != LIFE_YEARS[0]:
            self.life_steps = self.life_steps * (self.lifespan / LIFE_YEARS[0])
        self.child_risk = CHILD_RISK * self.illness / self.illness[0]
        working = [tech.era if tech.name in PERSONAL_EFFECTS["tool"] or tech.name in PERSONAL_EFFECTS["crop"] else 0 for tech in TECHS]
        self.working_era = torch.tensor(working, device=device)
        vector = lambda values: torch.tensor([float(values.get(tech.name, 0)) for tech in TECHS], device=device)
        self.personal = {key: vector(values) for key, values in PERSONAL_EFFECTS.items()}
        self.communal = {key: vector(values) for key, values in GROUP_EFFECTS.items()}
        self.growth = torch.tensor(GROWTH_YEARS, device=device, dtype=torch.float) * YEAR
        self.grow_strength = torch.tensor((*CHILD_STRENGTH, 1.0), device=device)
        self.grow_food = torch.tensor((*CHILD_FOOD, 1.0), device=device)
        self.grow_pupil = torch.tensor((*CHILD_PUPIL, 1.0), device=device)
        self.first_tried = torch.stack([torch.tensor([tech.route in FIRST_ROUTES[kind] for tech in TECHS], device=device) for kind in KINDS])

    # ---------------- state

    def reset_worlds(self, which: torch.Tensor):
        """Start the chosen worlds again from wilderness."""
        W, A, device = self.W, self.A, self.device
        fresh = lambda value: torch.full_like(self.terrain, value, dtype=torch.float)
        if self.t == 0:
            self.wild, self.tree, self.fish, self.game = fresh(0), fresh(0), fresh(0), fresh(0)
            self.crop, self.fertility, self.herd, self.tilled = fresh(-1), fresh(0), fresh(0), fresh(0)
            self.owner = torch.full_like(self.terrain, -1)
            self.skill = torch.zeros(W, A, len(ROLES), device=device)
            self.library = torch.zeros(W, NUM_GROUPS, len(TECHS), dtype=torch.bool, device=device)
            self.alive = torch.zeros(W, A, dtype=torch.bool, device=device)
            self.pos = torch.zeros(W, A, 2, dtype=torch.long, device=device)
            self.age = torch.zeros(W, A, device=device)
            self.life = torch.full((W, A), self.base_life, device=device)
            self.body = torch.zeros(W, A, 2, device=device)  # how fed a person is, 0-1
            self.health = torch.ones(W, A, device=device)
            self.pack = torch.zeros(W, A, 2, device=device)  # food carried
            self.bag = torch.zeros(W, A, len(MATERIALS), device=device)
            self.knows = torch.zeros(W, A, len(TECHS), dtype=torch.bool, device=device)
            self.learned = torch.zeros(W, A, device=device)
            self.last_birth = torch.full((W, A), -float(BIRTH_GAP), device=device)
            self.parent = torch.full((W, A), -1, dtype=torch.long, device=device)  # the slot of the person who bore them
            self.food_work = torch.ones(W, A, device=device)  # recent share of time spent getting food
            self.seen = torch.zeros(W, A, NUM_SEEN, device=device)  # what a person last saw of another group
            self.store = torch.zeros(W, NUM_GROUPS, 2 + len(MATERIALS), device=device)
            self.first_seen = torch.full((W, len(TECHS)), -1, dtype=torch.long, device=device)
            self.fell_ill = torch.zeros(W, A, dtype=torch.bool, device=device)
            # For the logs only: no agent sees these and no rule or reward reads them.
            self.made, self.put, self.took = (torch.zeros(W, A, device=device) for _ in range(3))
            self.did = torch.zeros(W, A, dtype=torch.bool, device=device)
            self.tried, self.worked = (torch.zeros(self.ACTIONS, device=device) for _ in range(2))
            self.raids, self.trades = (torch.zeros(W, device=device) for _ in range(2))
            self.catches = torch.zeros(len(KINDS), 5, device=device)  # by civilisation: fruit, crop, fish, game, herd
            self.meals = torch.zeros(2, device=device)  # raw, cooked
            self.energy = torch.zeros(W, 6, device=device)  # food won lately in each world, by the era of the means
            self.harvest = torch.ones(W, device=device)  # 1, or less in a bad year
            self.raw_risk = torch.zeros(W, A, device=device)  # this step's danger from raw food
        grid = which.view(-1, 1, 1)
        spots = torch.rand(self.terrain.shape, generator=self.gen, device=device)
        self.wild = torch.where(grid, (spots < 0.15) & self.plant_land, self.wild.bool()).float()
        self.tree = torch.where(grid, (spots > 1 - self.tree_share).float(), self.tree)
        self.fish = torch.where(grid, self.fishing.float(), self.fish)
        self.game = torch.where(grid, self.pasture.float() * 0.5, self.game)
        self.crop = torch.where(grid, torch.full_like(self.crop, -1.0), self.crop)
        self.herd = torch.where(grid, torch.zeros_like(self.herd), self.herd)
        self.tilled = torch.where(grid, torch.zeros_like(self.tilled), self.tilled)
        self.fertility = torch.where(grid, self.usual_fertility, self.fertility)
        self.owner = torch.where(grid, self.home_land, self.owner)

        one = which.unsqueeze(1)
        start = one & (torch.arange(A, device=device) % GROUP_SIZE < START).unsqueeze(0)
        home = self.homes[:, :, None, :].expand(W, NUM_GROUPS, GROUP_SIZE, 2).reshape(W, A, 2)
        self.pos = torch.where(start.unsqueeze(2), home, self.pos)
        self.alive = (self.alive & ~one) | start
        ages = torch.full((GROUP_SIZE,), float(ADULT), device=device)
        ages[:START] = torch.linspace(*FOUNDER_AGES, START, device=device) * AGE_YEAR
        self.age = torch.where(one, ages.repeat(NUM_GROUPS), self.age)
        self.life = torch.where(one, torch.full_like(self.life, self.base_life), self.life)
        self.body = torch.where(one.unsqueeze(2), torch.full_like(self.body, 0.7), self.body)
        self.health = torch.where(one, torch.ones_like(self.health), self.health)
        for field in (self.pack, self.bag, self.made, self.put, self.took, self.seen, self.skill):
            field[which] = 0
        own_work = torch.tensor([ROLE[kind] for kind in KINDS], device=device)[self.kind]
        self.skill[start, own_work[start]] = FOUNDER_SKILL
        self.library[which] = False
        self.knows[which] = False
        self.knows[:, :, TECH["gather"]] |= start
        self.learned[which] = 0
        self.last_birth[which] = -float(BIRTH_GAP)
        self.parent[which] = -1
        self.food_work[which] = 1
        self.store[which] = 0
        self.energy[which] = 0
        self.harvest[which] = 1
        self.first_seen[which] = -1
        self.born[which] = self.t

    def observe(self) -> torch.Tensor:
        """One flat vector per slot, shape (N, D), or per living person in slot order with `living_only`. Cell channels first, then the person's own variables."""
        w, slot = self.alive.nonzero(as_tuple=True)
        y, x = self.pos[w, slot, 0], self.pos[w, slot, 1]
        group = self.group[w, slot]
        occupied = torch.full_like(self.terrain, -1)
        occupied[w, y, x] = group
        hungry, child = torch.zeros_like(self.terrain, dtype=torch.float), torch.zeros_like(self.terrain, dtype=torch.float)
        hungry.index_put_((w, y, x), (self.body[w, slot].min(1).values < 0.6).float(), accumulate=True)
        child.index_put_((w, y, x), (self.age[w, slot] < ADULT).float(), accumulate=True)
        ys = y.view(-1, 1, 1) + self.win_dy
        xs = x.view(-1, 1, 1) + self.win_dx
        worlds = w.view(-1, 1, 1)
        at = lambda grid: grid[worlds, ys, xs]  # only the cells someone sees
        terrain, crop = at(self.terrain), at(self.crop)
        cells = torch.stack([
            terrain == maps.SEA, at(self.fishing), at(self.farmland), at(self.pasture), at(self.tree_land), at(self.rock),
            terrain == maps.MOUNTAIN, at(self.wild) > 0, crop >= at(self.ripe_at), at(self.tree) > 0, at(self.fish), at(self.game),
            at(self.ore) > 0, crop >= 0, at(self.herd) > 0,
        ], dim=3).float()
        mine = group.view(-1, 1, 1)
        person, land = occupied[worlds, ys, xs], self.owner[worlds, ys, xs]
        ally = person == mine
        relations = torch.stack([ally, (person >= 0) & (person != mine), land == mine, (land >= 0) & (land != mine),
                                 ally & (hungry[worlds, ys, xs] > 0), ally & (child[worlds, ys, xs] > 0)], dim=3)
        window = torch.cat([cells, relations.float()], dim=3)  # (people, k, k, C)
        place = self.pos[w, slot].float()
        away = 0.5 + (place - self.homes[w, group].float()) / (2 * self.L)  # 0.5 is home; every value is 0-1
        heads = self._heads()[w, group].unsqueeze(1) / GROUP_SIZE
        season = ((self.t % YEAR) // SEASON) / 3
        seen = self.seen[w, slot]
        seen[:, 1:3] = (0.5 + (seen[:, 1:3] - place) / (2 * self.L)) * (seen[:, :1] > 0)
        stored = self.store[w, group].clamp(max=20) / 20
        fertile = self.can_have_child()[w, slot].unsqueeze(1)
        years = (self.age[w, slot] / (LIFE_YEARS[-1] * YEAR)).clamp(max=1).unsqueeze(1)
        own = torch.cat([self.body[w, slot], (self.age[w, slot] / self.life[w, slot]).clamp(max=1).unsqueeze(1), self.health[w, slot].unsqueeze(1), away,
                         self.pack[w, slot].clamp(max=4) / 4, stored, fertile, years, self.bag[w, slot].clamp(max=4) / 4, self._winter()[w].unsqueeze(1),
                         torch.full((len(w), 1), season, device=self.device), F.one_hot(self.kind[w, slot], len(KINDS)).float(), self.skill[w, slot],
                         heads, seen, self.knows[w, slot].float()], dim=1)
        if self.show_birth_gap:
            since = ((self.t - self.last_birth[w, slot]) / BIRTH_GAP).clamp(max=1).unsqueeze(1)
            own = torch.cat([own, since], dim=1)
        if self.show_team:
            team = torch.zeros(self.W, NUM_GROUPS, device=self.device).scatter_add(1, self.group, self.body.prod(2).sqrt() * self.alive)
            own = torch.cat([own, (team[w, group] / GROUP_SIZE).unsqueeze(1)], dim=1)
        if self.critic_columns:  # last, so that the actor can leave it out
            team = torch.zeros(self.W, NUM_GROUPS, device=self.device).scatter_add(1, self.group, self.body.prod(2).sqrt() * self.alive)
            own = torch.cat([own, (team[w, group] / GROUP_SIZE).unsqueeze(1)], dim=1)
        rows = torch.cat([window.flatten(1), own], dim=1)
        if self.living_only:
            return rows
        everyone = torch.zeros(self.N, rows.shape[1], device=self.device)
        everyone[w * self.A + slot] = rows
        return everyone

    def _ready(self, w: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """The technologies these people could work on here and now."""
        known = self.knows[w, slot].float()
        ready = known @ self.needs.T == self.need_count
        ready &= ~self.has_any | (known @ self.any_of.T > 0)
        ready &= ~self.knows[w, slot]
        ready &= (self.bag[w, slot].unsqueeze(1) >= self.takes).all(2)
        land = self.terrain[w, self.pos[w, slot, 0], self.pos[w, slot, 1]]
        ready &= self.site_mask[:, land].T
        free = torch.zeros(self.W, NUM_GROUPS, device=self.device).scatter_add(1, self.group, (self.alive & (self.food_work < 0.1)).float())
        people = self._heads()[w, self.group[w, slot]]
        share = free[w, self.group[w, slot]] / people.clamp(min=1)
        return ready & (people.unsqueeze(1) >= self.people) & (share.unsqueeze(1) >= self.free_share)

    def options(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each living person in slot order: what they could work on, teach, store and take."""
        w, slot = self.alive.nonzero(as_tuple=True)
        held = torch.cat([self.pack[w, slot], self.bag[w, slot]], dim=1) > 0
        return self._ready(w, slot), self.knows[w, slot], held, self.store[w, self.group[w, slot]] > 0

    def can_have_child(self) -> torch.Tensor:
        """Old enough, not too old, and long enough since the last child. Food is checked apart."""
        fertile = (self.age >= ADULT) & (self.age < (LAST_BIRTH_SHARE * self.life).clamp(max=LAST_BIRTH_YEAR * YEAR))
        return fertile & (self.t - self.last_birth >= BIRTH_GAP)

    def _around(self, grid: torch.Tensor, rows: torch.Tensor, y: torch.Tensor, x: torch.Tensor, how: str) -> torch.Tensor:
        """What max_pool2d(grid, 3, 1, 1) (`how` "max") or a 3 by 3 sum with zero padding ("sum") gives at each
        (row, y, x) of `grid` (rows, 1, L, L), read from the nine cells there instead of worked out for the whole map.
        The grid holds no negative values, so cells off the edge count as 0 either way."""
        yy, xx = y.unsqueeze(1) + self.ring_dy, x.unsqueeze(1) + self.ring_dx
        inside = (yy >= 0) & (yy < self.L) & (xx >= 0) & (xx < self.L)
        values = grid[rows.unsqueeze(1), 0, yy.clamp(0, self.L - 1), xx.clamp(0, self.L - 1)] * inside
        return values.amax(1) if how == "max" else values.sum(1)

    def child_in_need(self) -> torch.Tensor:
        """Is a hungry child of the person's group on or next to their cell? For hand-written people only: nobody is shown this."""
        w, slot = (self.alive & (self.age < 10 * YEAR) & (self.body.min(2).values < 0.6)).nonzero(as_tuple=True)
        grid = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
        grid[w * NUM_GROUPS + self.group[w, slot], 0, self.pos[w, slot, 0], self.pos[w, slot, 1]] = 1
        rows = (self.w_idx * NUM_GROUPS + self.group).reshape(-1)
        near = self._around(grid, rows, self.pos[..., 0].reshape(-1), self.pos[..., 1].reshape(-1), "max")
        return near.view(self.W, self.A) > 0

    def _body_by_age(self) -> None:
        stage = torch.bucketize(self.age, self.growth)
        late = ((self.age / self.life - OLD_FROM) / (1 - OLD_FROM)).clamp(0, 1)
        self.strength = self.grow_strength[stage] * (1 - (1 - OLD_STRENGTH) * late)
        self.food_need = self.grow_food[stage] * (1 - (1 - OLD_FOOD) * late)
        self.pupil = torch.where(late > 0, OLD_PUPIL * torch.ones_like(late), self.grow_pupil[stage])

    def _heads(self) -> torch.Tensor:
        """Living people of each group, (W, groups)."""
        return torch.zeros(self.W, NUM_GROUPS, device=self.device).scatter_add(1, self.group, self.alive.float())

    def _winter(self) -> torch.Tensor:
        phase = (self.t % YEAR) / YEAR
        return phase >= 1 - self.winter_share

    def _know(self, name: str) -> torch.Tensor:
        return self.knows[..., TECH[name]]

    def _group_knows(self, name: str) -> torch.Tensor:
        """Does anyone of each group know this? (W, groups)"""
        return self._know(name).view(self.W, NUM_GROUPS, GROUP_SIZE).any(2)

    def _once(self, key, work) -> torch.Tensor:
        """Work something out once a step, until `_learnt` says it may have changed. Nobody may write to the result."""
        if self.effects is None:
            return work()
        if key not in self.effects:
            self.effects[key] = work()
        return self.effects[key]

    def _learnt(self) -> None:
        if self.effects is not None:
            self.effects.clear()

    def _personal(self, key: str) -> torch.Tensor:
        """A person's total of one kind of effect, from what they know. (W, A)"""
        return self._once(("personal", key), lambda: self.knows.float() @ self.personal[key])

    def _communal(self, key: str) -> torch.Tensor:
        """A group's total of one kind of effect, from what anyone of it knows. (W, groups)"""
        return self._once(("communal", key), lambda: self.knows.view(self.W, NUM_GROUPS, GROUP_SIZE, -1).any(2).float() @ self.communal[key])

    def _practise(self, role: str, who: torch.Tensor) -> None:
        self.skill[..., ROLE[role]] += PRACTICE * (1 - self.skill[..., ROLE[role]]) * who

    def _skilled(self, role: str) -> torch.Tensor:
        return 1 + SKILL_BONUS * self.skill[..., ROLE[role]]

    def _cooked(self) -> torch.Tensor:
        """Is this person's meal cooked this step? It takes the technology, and a practised cook manages it more often."""
        chance = self._know("cooking").float() * (0.3 + 0.7 * self.skill[..., ROLE["cook"]])
        return torch.rand(self.alive.shape, generator=self.gen, device=self.device) < chance

    def _meal(self, cooked: torch.Tensor) -> torch.Tensor:
        return 1 + cooked.float() * (COOKED_GAIN + BOILED_GAIN * self._know("pottery").float())

    def _raw(self, who: torch.Tensor, source: str) -> None:
        self.raw_risk += RAW_RISK[source] * who.float()

    def _credit(self, got: torch.Tensor, amount: torch.Tensor, level) -> None:
        """Book food won under the era of the means: the source itself, or better tools."""
        era = torch.maximum(self.tool_era, level * torch.ones_like(self.tool_era))
        self.energy.view(-1).scatter_add_(0, (self.w_idx * 6 + era).reshape(-1), (amount * got).reshape(-1))

    def energy_era(self) -> torch.Tensor:
        """The latest era that gives more than half of each world's recent food."""
        share = self.energy.flip(1).cumsum(1).flip(1) / self.energy.sum(1, keepdim=True).clamp(min=1e-6)
        return ((share > 0.5) * torch.arange(6, device=self.device)).amax(1)

    # ---------------- rules

    def step(self, action: torch.Tensor, topic: torch.Tensor = None, item: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """action: (N,) in slot order. `topic` is the technology a person works on or teaches and `item` what they
        store or take, also (N,); left out, or -1, the world picks. Returns observation, reward and dead-or-empty
        mask, all per slot."""
        act = action.view(self.W, self.A)
        self.topic = topic.view(self.W, self.A) if topic is not None else torch.full_like(act, -1)
        self.item = item.view(self.W, self.A) if item is not None else torch.full_like(act, -1)
        self._body_by_age()
        was_alive = self.alive.clone()
        self.did = torch.zeros_like(self.did)
        self.births = None  # this step's (world, child slot, parent slot), for lineages (tensorworld/heritable.py); no rule reads it
        self.raw_risk = torch.zeros_like(self.raw_risk)
        self.effects = {}
        tried = torch.bincount(act[was_alive], minlength=self.ACTIONS)
        chosen = (tried > 0).tolist()  # one wait for the GPU, to leave out rules that do nothing when nobody chose them
        self._move(act)
        self._gather(act)
        self._materials(act)
        self._work(act)
        if chosen[6]:
            self._plant(act)
        if chosen[7]:
            self._store(act)
        if chosen[11]:
            self._take(act)
        self._eat(act)
        self._give(act)
        self._teach(act)
        self._watch(act)
        self._seize(act)
        if chosen[14]:
            self._trade(act)
        self._reproduce(act)
        self.tried += tried.float()
        self.worked += torch.bincount(act[was_alive & self.did], minlength=self.ACTIONS).float()
        self._seasons()
        self._live()
        self.effects = None
        self.t += 1

        fed = self.body.prod(2).sqrt() * self.alive  # both foods are needed; a full person scores 1
        team = torch.zeros(self.W, NUM_GROUPS, device=self.device).scatter_add(1, self.group, fed)
        reward = (team[self.w_idx, self.group] / START) * was_alive
        if self.solo_reward:
            reward = fed * was_alive
        if self.kin_reward:
            reward = (fed + self._children_fed(fed)) / START * was_alive
        done = was_alive & ~self.alive  # read before a restart brings the same slots back to life
        ended = ~self.alive.any(1)
        aged_out = (self.t - self.born >= self.history) if self.history else torch.zeros_like(ended)
        cut = self.alive & aged_out.unsqueeze(1)  # still alive, but their history stops here
        over = (ended & self.restart) | aged_out
        if over.any():
            self.reset_worlds(over)
        return self.observe(), reward.reshape(-1), {"done": done.reshape(-1), "alive": self.alive.reshape(-1).clone(),
                                                    "ended": ended, "cut": cut.reshape(-1)}

    def _children_fed(self, fed: torch.Tensor) -> torch.Tensor:
        """How well fed each person's living children under ADULT are, added up. A slot is filled again only by
        someone born later, so a parent older than the child is the one who bore them."""
        mother = self.parent.clamp(min=0)
        theirs = (self.parent >= 0) & (self.age < ADULT) & (self.age.gather(1, mother) > self.age) & self.alive.gather(1, mother)
        return torch.zeros_like(fed).scatter_add(1, mother, fed * theirs)

    def _claim(self, wanted: torch.Tensor) -> torch.Tensor:
        """When several people want the same cell's item this step, one of them gets it."""
        w, slot = wanted.nonzero(as_tuple=True)
        y, x = self.pos[w, slot, 0], self.pos[w, slot, 1]
        order = torch.randperm(len(w), generator=self.gen, device=self.device)
        holder = torch.full_like(self.terrain, -1)
        holder[w[order], y[order], x[order]] = order
        won = torch.zeros_like(wanted)
        hit = holder[w, y, x] == torch.arange(len(w), device=self.device)
        won[w[hit], slot[hit]] = True
        return won

    def _foreign_land(self) -> torch.Tensor:
        """Is this person on another group's land with one of its people on or next to the cell? Unwatched land is open."""
        def guarded():
            held = self.owner[self.w_idx, self.pos[..., 0], self.pos[..., 1]]
            rival = (held >= 0) & (held != self.group)
            w, slot = rival.nonzero(as_tuple=True)
            out = torch.zeros_like(rival)
            if len(w):
                out[w, slot] = self._heads_near(w * NUM_GROUPS + held[w, slot], self.pos[w, slot, 0], self.pos[w, slot, 1]) > 0
            return out
        return self._once("guarded", guarded)

    def _carry(self) -> torch.Tensor:
        return self._once("carry", lambda: PACK_LIMIT + self._personal("carry"))

    def _move(self, act):
        walking = (act < 4) & self.alive
        delta = self.moves[act.clamp(max=3)]
        target = self.pos + delta
        reach = torch.zeros_like(self.age)
        for craft, cells in SEA_REACH.items():
            reach = torch.maximum(reach, cells * self._know(craft).float())
        ty, tx = target[..., 0], target[..., 1]
        allowed = self.walkable[self.w_idx, ty, tx] | (self.sea_gap[self.w_idx, ty, tx] <= reach)
        allowed &= torch.rand(self.alive.shape, generator=self.gen, device=self.device) < 0.3 + self.strength  # the small and the frail do not always manage
        self.pos = torch.where((walking & allowed).unsqueeze(2), target, self.pos)
        self.did |= walking & allowed

    def _gather(self, act):
        doing = (act == 4) & self.alive & ~self._foreign_land()
        food_before, goods_before = self.body.sum(2) + self.pack.sum(2), self.bag.sum(2)
        w, y, x = self.w_idx, self.pos[..., 0], self.pos[..., 1]
        team_hunt = self._know("group_hunt") & (self._crew() >= 3) if self._know("group_hunt").any() else torch.zeros_like(self.alive)
        ripe = self.crop[w, y, x] >= self.ripe_at[w, y, x]
        plant = self.wild[w, y, x] > 0
        penned = self.herd[w, y, x] > 0.2
        fishing = self.fishing[w, y, x] & (self.fish[w, y, x] > 0.2)
        hunting = self.pasture[w, y, x] & (self.game[w, y, x] > 0.2)
        luck = torch.rand(self.alive.shape, generator=self.gen, device=self.device)
        tools = (1 + self._personal("tool")) * self.strength
        cooked = self._cooked()
        meal = self._meal(cooked)
        self.tool_era = (self.knows * self.working_era).amax(2)
        food_action = doing & (ripe | plant | penned | fishing | hunting)

        # Each source below is skipped when nobody can take it this step: it would only add zeros. Its feeding would still
        # have trimmed what everyone carries to what they can carry (only trade can leave more), so that is done here.
        self.pack = torch.minimum(self.pack, self._carry().unsqueeze(2))
        if (doing & ripe).any():
            self._gather_crop(doing & ripe, w, y, x, tools, meal, cooked)
        if (doing & ~ripe & plant).any():
            self._gather_wild(doing & ~ripe & plant, y, x, tools, meal, cooked)
        if (doing & ~ripe & ~plant & penned).any():
            self._gather_herd(doing & ~ripe & ~plant & penned, y, x, tools, meal, cooked)
        bare = BARE_CHANCE + 0.3 * self.skill[..., ROLE["fish"]]  # the skilled catch more without tools too
        got = doing & ~ripe & ~plant & ~penned & fishing & (self._know("hook") | (luck < bare))
        if got.any():
            self._gather_fish(got, y, x, tools, meal, cooked)
        bare = BARE_CHANCE + 0.3 * self.skill[..., ROLE["herd"]]
        got = doing & ~ripe & ~plant & ~penned & ~fishing & hunting & (self._know("spear") | (luck < bare))
        if got.any():
            self._gather_game(got, y, x, tools, meal, cooked, team_hunt)

        self.food_work = 0.98 * self.food_work + 0.02 * food_action.float()
        food = self.body.sum(2) + self.pack.sum(2) - food_before
        self.made += food * doing
        self.did |= doing & ((food > 0) | (self.bag.sum(2) > goods_before))
        ate = doing & (food > 0)
        self._practise("cook", ate & cooked)
        self.meals += torch.stack([(ate & ~cooked).sum(), (ate & cooked).sum()]).float()

    def _gather_crop(self, wanted, w, y, x, tools, meal, cooked):
        got = self._claim(wanted)
        tool = 1 + self._know("hoe").float() + 0.5 * self._know("weeding").float() + self._personal("crop")
        amount = 1.5 * tool * tools * self._skilled("farm") * self.fertility[w, y, x] * self.crop_yield[w] * self.harvest[w]
        self._feed(STAPLE, got, amount * meal)
        self._feed(PROTEIN, got, CROP_PROTEIN * amount * meal)
        self._credit(got, (1 + CROP_PROTEIN) * amount * meal, 2)
        self._raw(got & ~cooked, "crop")
        self._practise("farm", got)
        self._count(got, 1)
        self.bag[..., MAT["seed"]] += got.float()
        wg, sg = got.nonzero(as_tuple=True)
        self.crop[wg, y[wg, sg], x[wg, sg]] = -1
        tired = ~(self.knows[wg, sg, TECH["fallow"]] | self.knows[wg, sg, TECH["crop_rotation"]])
        wt, yt, xt = wg[tired], y[wg, sg][tired], x[wg, sg][tired]
        self.fertility[wt, yt, xt] = torch.maximum(self.fertility[wt, yt, xt] * TIRED_SOIL, self.usual_fertility[wt, yt, xt] * POOR_SOIL)

    def _gather_wild(self, wanted, y, x, tools, meal, cooked):
        got = self._claim(wanted)
        gain = tools * self._skilled("forage") * meal
        self._feed(STAPLE, got, gain * (FRUIT_STAPLE + 0.1 * self._know("stone_tool").float()))
        self._feed(PROTEIN, got, gain * FRUIT_PROTEIN)  # nuts, insects and eggs: foragers need no tool for these
        self._credit(got, gain * (FRUIT_STAPLE + FRUIT_PROTEIN), 0)
        self._raw(got & ~cooked, "fruit")
        self._practise("forage", got)
        self._count(got, 0)
        self.bag[..., MAT["seed"]] += got.float()
        wg, sg = got.nonzero(as_tuple=True)
        self.wild[wg, y[wg, sg], x[wg, sg]] = 0

    def _gather_herd(self, got, y, x, tools, meal, cooked):
        rate = HERD_YIELD * tools * self._skilled("herd") * meal
        self._feed(PROTEIN, got, rate)
        self._feed(STAPLE, got, MEAT_STAPLE * rate)
        self._credit(got, rate * (1 + MEAT_STAPLE), 2)
        self._raw(got & ~cooked, "herd")
        self._practise("herd", got)
        self._count(got, 4)
        self.bag[..., MAT["hide"]] += got.float() * 0.25
        self.bag[..., MAT["fiber"]] += (got & self._know("dairy_wool")).float() * 0.25
        killed = got & ~self._know("dairy_wool")  # milk and wool leave the animal alive
        wg, sg = killed.nonzero(as_tuple=True)
        self._take_stock(self.herd, wg, y[wg, sg], x[wg, sg], torch.full_like(wg, HERD_TAKE, dtype=torch.float))

    def _gather_fish(self, got, y, x, tools, meal, cooked):
        rate = (0.25 + 0.5 * self._know("net").float()) * tools * self._skilled("fish") * meal
        self._feed(PROTEIN, got, rate)
        self._feed(STAPLE, got, MEAT_STAPLE * rate)
        self._credit(got, rate * (1 + MEAT_STAPLE), self._know("hook").long())
        self._raw(got & ~cooked, "fish")
        self._practise("fish", got)
        self._count(got, 2)
        wg, sg = got.nonzero(as_tuple=True)
        self._take_stock(self.fish, wg, y[wg, sg], x[wg, sg], torch.full_like(wg, 0.15, dtype=torch.float))

    def _gather_game(self, got, y, x, tools, meal, cooked, team_hunt):
        rate = (0.2 + 0.2 * self._know("bow").float() + 0.6 * team_hunt.float()) * tools * self._skilled("herd") * meal
        self._feed(PROTEIN, got, rate)
        self._feed(STAPLE, got, MEAT_STAPLE * rate)
        self._credit(got, rate * (1 + MEAT_STAPLE), self._know("spear").long())
        self._raw(got & ~cooked, "game")
        self._practise("herd", got)
        self._count(got, 3)
        self.bag[..., MAT["hide"]] += (got.float() * 0.25)
        wg, sg = got.nonzero(as_tuple=True)
        self._take_stock(self.game, wg, y[wg, sg], x[wg, sg], 0.15 * (1 - 0.5 * self._know("fence")[wg, sg].float()))

    def _materials(self, act):
        """Collect what the ground offers: wood, stone, clay, fibre or ore."""
        doing = (act == 15) & self.alive & ~self._foreign_land()
        goods_before = self.bag.sum(2)
        w, y, x = self.w_idx, self.pos[..., 0], self.pos[..., 1]
        tree = self.tree[w, y, x] > 0
        rock = self.rock[w, y, x]
        ore = (self.ore[w, y, x] > 0) & self._know("mining")
        clay = self.farmland[w, y, x]
        haul = (1 + self._personal("haul")) * self.strength
        got = self._claim(doing & tree)
        self.bag[..., MAT["wood"]] += got.float() * haul
        wg, sg = got.nonzero(as_tuple=True)
        self.tree[wg, y[wg, sg], x[wg, sg]] = 0
        self.bag[..., MAT["stone"]] += (doing & ~tree & rock & ~ore).float() * haul
        self.bag[..., MAT["clay"]] += (doing & ~tree & clay).float() * haul
        self.bag[..., MAT["fiber"]] += (doing & ~tree & ~clay & ~rock & (self.plant_land[w, y, x] | self.fishing[w, y, x])).float() * haul
        for code, name in ((1, "tin"), (2, "copper"), (3, "iron"), (4, "coal")):
            self.bag[..., MAT[name]] += (doing & ~tree & ore & (self.ore[w, y, x] == code)).float() * haul
        self.bag = torch.minimum(self.bag, self._carry().unsqueeze(2))
        self.did |= doing & (self.bag.sum(2) > goods_before)

    def _count(self, got, source):
        """For the logs only: what each civilisation lives on."""
        self.catches[:, source] += torch.zeros(len(KINDS), device=self.device).index_add_(0, self.kind.reshape(-1), got.reshape(-1).float())

    def _take_stock(self, stock, w, y, x, amount):
        """Every catch on a cell takes from its stock, however many people catch there."""
        stock.index_put_((w, y, x), -amount, accumulate=True)
        stock.clamp_(min=0)

    def _heads_grid(self) -> torch.Tensor:
        """People of each group on each cell, (W * groups, 1, L, L)."""
        heads = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
        w, slot = self.alive.nonzero(as_tuple=True)
        y, x = self.pos[w, slot, 0], self.pos[w, slot, 1]
        heads.index_put_((w * NUM_GROUPS + self.group[w, slot], torch.zeros_like(w), y, x), torch.ones_like(y, dtype=torch.float), accumulate=True)
        return heads

    def _heads_near(self, rows: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """People of group `rows % groups` of world `rows // groups` on or next to each cell (y, x)."""
        return self._around(self._heads_grid(), rows, y, x, "sum")

    def _crew(self) -> torch.Tensor:
        """People of the same group on or next to this cell, the person included."""
        w, slot = self.alive.nonzero(as_tuple=True)
        out = torch.zeros(self.W, self.A, device=self.device)
        out[w, slot] = self._heads_near(w * NUM_GROUPS + self.group[w, slot], self.pos[w, slot, 0], self.pos[w, slot, 1])
        return out

    def _feed(self, food: int, who: torch.Tensor, amount) -> None:
        amount = amount * who if torch.is_tensor(amount) else amount * who.float()
        new = self.body[..., food] + amount
        spare = (new - 1).clamp(min=0)
        self.body[..., food] = new.clamp(max=1)
        self.pack[..., food] = torch.minimum(self.pack[..., food] + spare, self._carry())

    def _work(self, act):
        """Try the first technology this person lacks and could learn here. Success takes practice."""
        w, slot = ((act == 5) & self.alive).nonzero(as_tuple=True)
        if len(w) == 0:
            return
        self._read(act)
        ready = self._ready(w, slot)
        pick = (ready.float() * (1 + self.first_tried[self.kind[w, slot]].float())).argmax(1)  # if the person names nothing, their own line of work
        named = self.topic[w, slot]
        pick = torch.where(named >= 0, named, pick)
        able = ready[torch.arange(len(w), device=self.device), pick]
        self.did[w, slot] = able
        chance = 0.05 * (1 + 2 * self.skill[w, slot, ROLE["craft"]]) * (1 + self._communal("invent")[w, self.group[w, slot]])
        self.skill[w, slot, ROLE["craft"]] += PRACTICE * (1 - self.skill[w, slot, ROLE["craft"]]) * able
        hit = able & (torch.rand(len(w), generator=self.gen, device=self.device) < chance)
        w, slot, pick = w[hit], slot[hit], pick[hit]
        self.knows[w, slot, pick] = True
        self._learnt()
        self.bag[w, slot] = (self.bag[w, slot] - self.takes[pick]).clamp(min=0)
        new = self.first_seen[w, pick] < 0
        self.first_seen[w[new], pick[new]] = self.t

    def _read(self, act):
        """People working at home can learn what the group has written down."""
        w, slot = ((act == 5) & self.alive & self._near_home()).nonzero(as_tuple=True)
        lucky = torch.rand(len(w), generator=self.gen, device=self.device) < READ_CHANCE
        w, slot = w[lucky], slot[lucky]
        gap = self.library[w, self.group[w, slot]] & ~self.knows[w, slot]
        score = gap.float() * torch.rand(gap.shape, generator=self.gen, device=self.device)
        some = gap.any(1)
        self.knows[w[some], slot[some], score.argmax(1)[some]] = True
        self._learnt()
        self.did[w[some], slot[some]] = True

    def _plant(self, act):
        """Sow a field, or with domestication pen wild animals on pasture. Frozen ground must be broken first."""
        doing = (act == 6) & self.alive & ~self._foreign_land()
        w, y, x = self.w_idx, self.pos[..., 0], self.pos[..., 1]
        frozen = self.frozen[w, y, x]
        field = self.farmland[w, y, x] | frozen | (self._know("irrigation") & self.plant_land[w, y, x])
        able = doing & self._know("sowing") & (self.bag[..., MAT["seed"]] > 0) & field & (self.crop[w, y, x] < 0)
        hard = frozen & (self.tilled[w, y, x] < TILL_STEPS) & ~self._know("iron_plough")
        breaking = able & hard
        wg, sg = breaking.nonzero(as_tuple=True)
        self.tilled.index_put_((wg, y[wg, sg], x[wg, sg]), torch.ones_like(wg, dtype=torch.float), accumulate=True)
        self.did |= breaking
        self._practise("farm", breaking)
        sowing = able & ~hard
        got = self._claim(sowing)
        wg, sg = got.nonzero(as_tuple=True)
        self.crop[wg, y[wg, sg], x[wg, sg]] = 0
        self.bag[..., MAT["seed"]] -= got.float()
        self.did |= got
        self._practise("farm", got)
        pen = doing & ~able & self._know("domestication") & self.pasture[w, y, x] & (self.herd[w, y, x] <= 0) & (self.game[w, y, x] > 0.2)
        wg, sg = pen.nonzero(as_tuple=True)
        self.herd[wg, y[wg, sg], x[wg, sg]] = 0.5
        self._take_stock(self.game, wg, y[wg, sg], x[wg, sg], torch.full_like(wg, 0.2, dtype=torch.float))
        self.did |= pen
        self._practise("herd", pen)

    def _near_home(self) -> torch.Tensor:
        def near():
            gap = (self.pos - self.homes[self.w_idx, self.group]).abs().max(2).values
            return gap <= STORE_RANGE + self._communal("range")[self.w_idx, self.group]
        return self._once("near_home", near)

    def _store(self, act):
        doing = (act == 7) & self.alive & self._near_home()
        chosen = (self.item < 0).unsqueeze(2) | F.one_hot(self.item.clamp(min=0), NUM_ITEMS).bool()
        held = torch.cat([self.pack, self.bag], dim=2) * (doing.unsqueeze(2) & chosen)
        self.store.scatter_add_(1, self.group.unsqueeze(2).expand_as(held), held)
        self.put += held[..., :2].sum(2)
        self.did |= held.sum(2) > 0
        self.pack = self.pack - held[..., :2]
        self.bag = self.bag - held[..., 2:]

    def _take(self, act):
        """Take up to one of the chosen material or food from the group's store, or one of each material."""
        doing = (act == 11) & self.alive & self._near_home()
        for food in (STAPLE, PROTEIN):
            room = (self._carry() - self.pack[..., food]).clamp(0, 1) * (doing & (self.item == food))
            pool = self.store[..., food]
            wanted = torch.zeros_like(pool).scatter_add(1, self.group, room)
            given = room * (pool / wanted.clamp(min=1e-6)).clamp(max=1)[self.w_idx, self.group]
            self.pack[..., food] += given
            self.store[..., food] -= torch.zeros_like(pool).scatter_add(1, self.group, given)
            self.took += given
            self.did |= given > 0
        chosen = (self.item < 0).unsqueeze(2) | F.one_hot(self.item.clamp(min=0), NUM_ITEMS)[..., 2:].bool()
        room = (self._carry().unsqueeze(2) - self.bag).clamp(0, 1) * (doing.unsqueeze(2) & chosen)
        group = self.group.unsqueeze(2).expand_as(room)
        wanted = torch.zeros(self.W, NUM_GROUPS, len(MATERIALS), device=self.device).scatter_add(1, group, room)
        pool = self.store[..., 2:]
        scale = (pool / wanted.clamp(min=1e-6)).clamp(max=1)
        given = room * scale.gather(1, group)
        self.bag += given
        self.store[..., 2:] -= torch.zeros_like(pool).scatter_add(1, group, given)
        self.did |= given.sum(2) > 0

    def _eat(self, act):
        """People who are hungry eat what they carry, or from the store near home, as they go. Choosing to eat tops them up."""
        doing = ((act == 8) | (self.body.min(2).values < HUNGRY)) & self.alive
        cooked = self._cooked()
        meal = self._meal(cooked)
        cooks = (self.skill[..., ROLE["cook"]] * self._know("cooking")).view(self.W, NUM_GROUPS, GROUP_SIZE).amax(2)
        served = torch.rand(self.alive.shape, generator=self.gen, device=self.device) < (self._group_knows("cooking").float() * (0.3 + 0.7 * cooks))[self.w_idx, self.group]
        for food in (STAPLE, PROTEIN):
            take = (1 - self.body[..., food]).clamp(max=0.5) * doing
            own = torch.minimum(self.pack[..., food], take)
            self.pack[..., food] -= own
            self.body[..., food] = (self.body[..., food] + own * meal).clamp(max=1)
            self._raw((own > 0) & ~cooked, "crop")
            self._practise("cook", (own > 0) & cooked)
            left = (take - own) * self._near_home()
            pool = self.store[..., food]
            have = pool[self.w_idx, self.group]
            wanted = torch.zeros_like(pool).scatter_add(1, self.group, left)
            scale = (pool / wanted.clamp(min=1e-6)).clamp(max=1)
            given = left * scale[self.w_idx, self.group] * (have > 0)
            self.body[..., food] = (self.body[..., food] + given * self._meal(served)).clamp(max=1)  # the group's best cook serves the store
            self._raw((given > 0) & ~served, "crop")
            self.store[..., food] -= torch.zeros_like(pool).scatter_add(1, self.group, given)
            self.took += given
            self.did |= (act == 8) & ((own + given) > 0)

    def _give(self, act):
        """Hand food from one's pack to the hungriest person of the group on or next to one's cell, if they are hungrier."""
        w, slot = ((act == 16) & self.alive).nonzero(as_tuple=True)
        if len(w) == 0:
            return
        pw, ps = self.alive.nonzero(as_tuple=True)
        code = ((1 - self.body[pw, ps].min(1).values) * 255).long() * self.A + ps + 1
        order = code.argsort()
        pw, ps, code = pw[order], ps[order], code[order]
        hungry = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
        hungry[pw * NUM_GROUPS + self.group[pw, ps], 0, self.pos[pw, ps, 0], self.pos[pw, ps, 1]] = code.float()
        found = self._around(hungry, w * NUM_GROUPS + self.group[w, slot], self.pos[w, slot, 0], self.pos[w, slot, 1], "max").long() - 1
        other = found % self.A
        w, slot, other = w[other != slot], slot[other != slot], other[other != slot]
        for food in (STAPLE, PROTEIN):
            given = torch.minimum(self.pack[w, slot, food], (1 - self.body[w, other, food]).clamp(max=0.5))
            self.pack[w, slot, food] -= given
            self.body[..., food].index_put_((w, other), given, accumulate=True)
            self.did[w, slot] |= given > 0
        self.body.clamp_(max=1)

    def _teach(self, act):
        """A teacher spends the step showing what they choose to the group's people on or next to their cell."""
        w, slot = ((act == 9) & self.alive).nonzero(as_tuple=True)
        if len(w) == 0:
            return
        teachers = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
        teachers[w * NUM_GROUPS + self.group[w, slot], 0, self.pos[w, slot, 0], self.pos[w, slot, 1]] = slot.float() + 1
        limit = self.teach_limit + self._communal("lessons")[self.w_idx, self.group]
        pw, ps = (self.alive & (self.learned < limit)).nonzero(as_tuple=True)
        teacher = self._around(teachers, pw * NUM_GROUPS + self.group[pw, ps], self.pos[pw, ps, 0], self.pos[pw, ps, 1], "max").long() - 1
        chance = (TEACH_CHANCE + self._communal("teach")[pw, self.group[pw, ps]]) * self.pupil[pw, ps]
        lucky = torch.rand(len(pw), generator=self.gen, device=self.device) < chance
        taught = (teacher >= 0) & (teacher != ps) & lucky
        pw, ps, teacher = pw[taught], ps[taught], teacher[taught]
        if len(pw) == 0:
            return
        gap = self.knows[pw, teacher] & ~self.knows[pw, ps]
        score = gap.float() * torch.rand(gap.shape, generator=self.gen, device=self.device)
        named = self.topic[pw, teacher]
        pick = torch.where(named >= 0, named, score.argmax(1))
        some = gap[torch.arange(len(pw), device=self.device), pick]
        self.knows[pw[some], ps[some], pick[some]] = True
        self._learnt()
        self.learned[pw[some], ps[some]] += 1
        self.did[pw[some], teacher[some]] = True

    def _watch(self, act):
        """Spend the step looking far around for the nearest person of another group, and remember what they saw."""
        w, slot = ((act == 12) & self.alive).nonzero(as_tuple=True)
        if len(w) == 0:
            return
        gap = (self.pos[w] - self.pos[w, slot].unsqueeze(1)).abs().amax(2).float()
        others = self.alive[w] & (self.group[w] != self.group[w, slot].unsqueeze(1))
        gap = gap.masked_fill(~others, float("inf"))
        nearest, who = gap.min(1)
        found = nearest <= WATCH_RANGE
        self.seen[w, slot, 0] = found.float()
        w, slot, who = w[found], slot[found], who[found]
        group = self.group[w, who]
        known = self.knows.view(self.W, NUM_GROUPS, GROUP_SIZE, -1).any(2).float().mean(2)
        self.seen[w, slot, 1:3] = self.pos[w, who].float()
        self.seen[w, slot, 3] = self._heads()[w, group] / GROUP_SIZE
        self.seen[w, slot, 4] = known[w, group]
        self.did[w, slot] = True

    def _seize(self, act):
        """Take the land around a person. Unheld land is free. Held land needs more people here than its holders."""
        w, slot = ((act == 13) & self.alive).nonzero(as_tuple=True)
        if len(w) == 0:
            return
        y, x, group = self.pos[w, slot, 0], self.pos[w, slot, 1], self.group[w, slot]
        heads = self._heads_grid()
        held = self.owner[w, y, x]
        rival = (held >= 0) & (held != group)
        theirs = self._around(heads, w * NUM_GROUPS + held.clamp(min=0), y, x, "sum") * rival
        ours = self._around(heads, w * NUM_GROUPS + group, y, x, "sum")
        fought = rival & (theirs > 0)
        if fought.any():
            struck = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
            struck[w[fought] * NUM_GROUPS + held[fought], 0, y[fought], x[fought]] = 1
            pw, ps = self.alive.nonzero(as_tuple=True)
            hurt = self._around(struck, pw * NUM_GROUPS + self.group[pw, ps], self.pos[pw, ps, 0], self.pos[pw, ps, 1], "max")
            self.body[pw, ps] = (self.body[pw, ps] - FIGHT_LOSS * hurt.unsqueeze(1)).clamp(min=0)
            self.body[w[fought], slot[fought]] = (self.body[w[fought], slot[fought]] - FIGHT_COST).clamp(min=0)
        win = ours > theirs
        w, slot, y, x, group, held, rival = w[win], slot[win], y[win], x[win], group[win], held[win], rival[win]
        self._loot(w, y, x, group, held, rival)
        wy = (y.unsqueeze(1) + self.claim_dy).clamp(0, self.L - 1)
        wx = (x.unsqueeze(1) + self.claim_dx).clamp(0, self.L - 1)
        self.owner[w.unsqueeze(1).expand_as(wy), wy, wx] = group.unsqueeze(1).expand_as(wy)
        self.did[w, slot] = True

    def _loot(self, w, y, x, group, held, rival):
        """Taking the land around another group's home takes a share of its store, once a step."""
        at_home = rival.clone()
        at_home[rival] = (torch.stack([y[rival], x[rival]], 1) - self.homes[w[rival], held[rival]]).abs().max(1).values <= STORE_RANGE
        w, group, held = w[at_home], group[at_home], held[at_home]
        first = torch.full((self.W, NUM_GROUPS), -1, device=self.device)
        order = torch.arange(len(w), device=self.device)
        first[w, held] = order
        one = first[w, held] == order
        w, group, held = w[one], group[one], held[one]
        taken = self.store[w, held] * LOOT
        self.store[w, held] -= taken
        self.store.index_put_((w, group), taken, accumulate=True)
        self.raids.index_put_((w,), torch.ones_like(w, dtype=torch.float), accumulate=True)

    def _trade(self, act):
        """Two people of different groups next to each other, both trading, swap what each has more of.
        A deal is fair: each side gives as much as it gets."""
        w, slot = ((act == 14) & self.alive).nonzero(as_tuple=True)
        if len(w) < 2:
            return
        y, x, group = self.pos[w, slot, 0], self.pos[w, slot, 1], self.group[w, slot]
        traders = torch.zeros(self.W * NUM_GROUPS, 1, self.L, self.L, device=self.device)
        traders[w * NUM_GROUPS + group, 0, y, x] = slot.float() + 1
        near = F.max_pool2d(traders, 3, 1, 1).view(self.W, NUM_GROUPS, self.L, self.L)
        others = near[w, :, y, x]
        others[torch.arange(len(w), device=self.device), group] = 0
        partner = others.max(1).values.long() - 1
        wants = torch.full((self.W, self.A), -1, device=self.device)
        wants[w, slot] = partner
        pair = (partner >= 0) & (slot < partner)
        pair[pair.clone()] = wants[w[pair], partner[pair]] == slot[pair]
        w, a, b = w[pair], slot[pair], partner[pair]
        if len(w) == 0:
            return
        goods_a = torch.cat([self.pack[w, a], self.bag[w, a]], dim=1)
        goods_b = torch.cat([self.pack[w, b], self.bag[w, b]], dim=1)
        terms = self._communal("trade")
        rate = TRADE_RATE * (1 + torch.maximum(terms[w, self.group[w, a]], terms[w, self.group[w, b]])).unsqueeze(1)
        flow = torch.minimum(((goods_a - goods_b) / 2).abs(), rate) * (goods_a - goods_b).sign()
        give, get = flow.clamp(min=0), (-flow).clamp(min=0)
        deal = torch.minimum(give.sum(1), get.sum(1)).unsqueeze(1)
        give = give * deal / give.sum(1, keepdim=True).clamp(min=1e-6)
        get = get * deal / get.sum(1, keepdim=True).clamp(min=1e-6)
        goods_a, goods_b = goods_a - give + get, goods_b + give - get
        self.pack[w, a], self.bag[w, a] = goods_a[:, :2], goods_a[:, 2:]
        self.pack[w, b], self.bag[w, b] = goods_b[:, :2], goods_b[:, 2:]
        done = deal.squeeze(1) > 0
        self.did[w[done], a[done]] = True
        self.did[w[done], b[done]] = True
        self.trades.index_put_((w[done],), torch.ones_like(w[done], dtype=torch.float), accumulate=True)

    def _reproduce(self, act):
        ready = (act == 10) & self.alive & self.can_have_child() & (self.body.min(2).values > 0.6)
        w, slot = ready.nonzero(as_tuple=True)
        if len(w) == 0:
            return
        empty = ~self.alive
        block = empty.view(self.W, NUM_GROUPS, GROUP_SIZE).float()
        first = block.argmax(2)
        has_room = block.any(2)
        group = self.group[w, slot]
        keep = has_room[w, group]
        w, slot, group = w[keep], slot[keep], group[keep]
        order = torch.randperm(len(w), generator=self.gen, device=self.device)
        one = torch.full((self.W, NUM_GROUPS), -1, dtype=torch.long, device=self.device)
        one[w[order], group[order]] = slot[order]  # one birth per group per step
        wc, gc = (one >= 0).nonzero(as_tuple=True)
        parent = one[wc, gc]
        child = gc * GROUP_SIZE + first[wc, gc]
        self.alive[wc, child] = True
        self.pos[wc, child] = self.pos[wc, parent]
        self.age[wc, child] = 0
        self.life[wc, child] = self.base_life
        self.body[wc, child] = 0.5
        self.health[wc, child] = 1
        self.pack[wc, child] = 0
        self.bag[wc, child] = 0
        self.seen[wc, child] = 0
        self.knows[wc, child] = False
        self.knows[wc, child, TECH["gather"]] = True
        self._learnt()
        self.learned[wc, child] = 0
        self.food_work[wc, child] = 1
        self.made[wc, child], self.put[wc, child], self.took[wc, child] = 0, 0, 0
        self.skill[wc, child] = 0.5 * self.skill[wc, parent]  # a child grows up around its parent's work
        self.body[wc, parent] -= 0.3
        self.last_birth[wc, parent] = self.t
        self.last_birth[wc, child] = self.t
        self.parent[wc, child] = parent
        self.did[wc, parent] = True
        self.births = (wc, child, parent)

    def _seasons(self):
        winter = self._winter().view(-1, 1, 1)
        if self.t % 4 == 0:
            noise = torch.rand(self.terrain.shape, generator=self.gen, device=self.device)
            growth = 4 * self.regrow * self.harvest.view(-1, 1, 1)
            self.wild = torch.where(~winter & (noise < growth) & self.plant_land, torch.ones_like(self.wild), self.wild)
            self.tree = torch.where(noise > 1 - 0.002 * self.tree_share / FOREST, torch.ones_like(self.tree), self.tree)
        growing = self.crop >= 0
        self.crop = torch.where(growing & ~winter, self.crop + 1, self.crop)
        frost = winter & growing & (self.crop < self.ripe_at)
        self.crop = torch.where(frost, torch.full_like(self.crop, -1.0), self.crop)
        if self.t % 8 == 0:
            self.fish = (self.fish + 0.16 * self.fish.clamp(min=0.05) * (1 - self.fish)) * self.fishing
            spread = F.avg_pool2d(self.game.unsqueeze(1), 3, 1, 1).squeeze(1)
            self.game = (0.7 * self.game + 0.3 * spread + 0.16 * self.game.clamp(min=0.02) * (1 - self.game)) * self.pasture
            self.herd = self.herd + HERD_GROWTH * self.herd * (1 - self.herd)
        if self.t % YEAR == 0:
            bad = torch.rand(self.W, generator=self.gen, device=self.device) < BAD_YEAR
            self.harvest = torch.where(bad, torch.full_like(self.harvest, BAD_HARVEST), torch.ones_like(self.harvest))
            self.fertility = torch.minimum(self.fertility + 0.02 * (self.usual_fertility > 0).float(), self.usual_fertility)
            writers = self._group_knows("writing").unsqueeze(2)
            known = self.knows.view(self.W, NUM_GROUPS, GROUP_SIZE, -1).any(2)
            self.library |= writers & known
            empty = self._heads() == 0
            held = self.owner >= 0
            gone = empty.gather(1, self.owner.clamp(min=0).flatten(1)).view_as(self.owner)
            self.owner = self.owner.masked_fill(held & gone, -1)  # the land of a group that died out is free again
        carried = ROT / (1 + 7 * self._know("smoking").float())
        self.pack = self.pack * (1 - carried).unsqueeze(2)
        kept = ROT / (1 + self._group_knows("pottery").float() + 14 * self._group_knows("granary").float() + self._communal("keep"))
        self.store[..., :2] *= (1 - kept).unsqueeze(2)
        heads = self._heads()
        self.store[..., :2] += (self._communal("output") * heads).unsqueeze(2)
        for name, era in (("water_mill", 4), ("factory", 5), ("city", 5)):
            self.energy[:, era] += (self._group_knows(name) * heads).sum(1) * 2 * GROUP_EFFECTS["output"][name]
        self.energy *= 1 - 1 / ENERGY_MEMORY

    def _live(self):
        burn = torch.tensor([STAPLE_BURN, PROTEIN_BURN], device=self.device)
        self.body = (self.body - burn * self.food_need.unsqueeze(2)).clamp(min=0) * self.alive.unsqueeze(2)
        self.age += self.alive.float()
        fed = self.body.min(2).values
        self.health = 0.99 * self.health + 0.01 * (fed > 0.1).float()
        era = (self.knows * (self.tech_era + 1)).amax(2).clamp(min=1) - 1
        self.life = self.life_steps[era] * (0.7 + 0.3 * self.health)
        chance = 0.02 * (self.age / self.life) ** 8 + 0.03 * (fed <= 0).float()
        death = torch.rand(self.alive.shape, generator=self.gen, device=self.device) < chance
        best = (self.knows * (self.tech_era + 1)).view(self.W, NUM_GROUPS, GROUP_SIZE, -1).amax((2, 3)).clamp(min=1) - 1
        young = self.age < CHILD_YEARS * YEAR
        illness = self.illness[era] * 0.8 ** self._personal("comfort") + self.raw_risk + young * self.child_risk[best[self.w_idx, self.group]]
        self.skill *= torch.where(self.age < ADULT, torch.ones_like(self.age), torch.full_like(self.age, RUSTING)).unsqueeze(2)  # what a child learns stays
        self.fell_ill = self.alive & (torch.rand(self.alive.shape, generator=self.gen, device=self.device) < illness)
        self.seen[..., 0] *= 0.98  # what was seen goes out of date
        self.alive &= ~(death | self.fell_ill)
        self.knows &= self.alive.unsqueeze(2)

    def labour_stats(self) -> Dict[str, float]:
        """Who does the work since the last call, for the logs only."""
        grown = self.alive & (self.age >= ADULT)
        adults = grown.sum().clamp(min=1).float()
        ordered = (self.made / self.age.clamp(min=1) * grown).view(-1, GROUP_SIZE).sort(1).values
        n = grown.view(-1, GROUP_SIZE).sum(1).float()
        rank = (torch.arange(1, GROUP_SIZE + 1, device=self.device) - (GROUP_SIZE - n).unsqueeze(1)).clamp(min=0)
        total = ordered.sum(1)
        some = (n >= 2) & (total > 0)
        gini = 2 * (rank * ordered).sum(1)[some] / (n[some] * total[some]) - (n[some] + 1) / n[some]  # 0 is equal shares
        effect = self.worked[4:] / self.tried[4:].clamp(min=1)
        stats = {"idle": 1 - (self.worked[4:].sum() / self.tried[4:].sum().clamp(min=1)).item(),
                 "made_nothing": ((self.made <= 0) & grown).sum().item() / adults.item(),
                 "only_took": ((self.took > 0) & (self.put <= 0) & grown).sum().item() / adults.item(),
                 "food_gini": ((gini * n[some]).sum() / n[some].sum().clamp(min=1)).item(),
                 "specialists": ((self.skill.amax(2) > 0.5) & grown).sum().item() / adults.item(),
                 "raids": self.raids.sum().item(), "trades": self.trades.sum().item(),
                 "cooked_share": (self.meals[1] / self.meals.sum().clamp(min=1)).item(),
                 "effect": effect.tolist()}
        self.tried.zero_()
        self.worked.zero_()
        self.meals.zero_()
        return stats
