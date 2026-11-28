"""Can every map be climbed by people who know what they are doing? Two checks on the world, not on learning:
which technologies each group can reach on foot, and hand-written people who collect, research and share what
they find on the way to farming and herding. If these fail the fault is in the world.
Usage: era_route.py [years] [device]
"""
import sys

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.eraworld import ADULT, MAT, NUM_GROUPS, SITES, TECH, YEAR, EraWorld
from tensorworld.techtree import TECHS, closure

PLAN = ("stone_tool", "cordage", "fire", "basket", "hook", "spear", "sowing", "group_hunt", "fence", "domestication")
GOALS = ("hook", "sowing", "domestication")


def material_cells(env):
    """Cells that can give each thing a person needs at the start of history."""
    fiber = (env.plant_land | env.fishing) & ~env.farmland & ~env.rock
    return {"wood": env.tree_share > 0, "stone": env.rock, "clay": env.farmland, "fiber": fiber, "seed": env.plant_land}


def site_cells(env):
    return {name: sum((env.terrain == land for land in lands), torch.zeros_like(env.walkable)) > 0 for name, lands in SITES.items()}


def walk_field(env, target):
    """Steps on foot from each cell to the nearest target cell, for each world. (W, L, L)"""
    far = 10 ** 6
    field = torch.where(target & env.walkable, 0, far)
    for _ in range(2 * env.L):
        neighbours = torch.stack([field.roll(1, 1), field.roll(-1, 1), field.roll(1, 2), field.roll(-1, 2)]).amin(0) + 1
        moved = torch.where(env.walkable, torch.minimum(field, neighbours), field)
        if torch.equal(moved, field):
            break
        field = moved
    return field


def reachable_technologies(env):
    """For each world and group, the technologies within reach of its home on foot."""
    home = env.homes
    wanted = {**material_cells(env), **site_cells(env)}
    fields = {name: walk_field(env, cells) for name, cells in wanted.items()}
    result = []
    for w in range(env.W):
        groups = []
        for g in range(NUM_GROUPS):
            y, x = home[w, g].tolist()
            near = {name for name, field in fields.items() if field[w, y, x] < 10 ** 6}
            sites = near & set(SITES)
            materials = (near - set(SITES)) | {"hide"}  # hides come from game, ores only matter later
            groups.append(closure(sites, materials))
        result.append(groups)
    return result


def hand_policy(env, fields, gen):
    device = env.device
    w, slot = env.alive.nonzero(as_tuple=True)
    known = env.knows.view(env.W, NUM_GROUPS, -1, env.knows.shape[2]).any(2)
    group = env.group[w, slot]
    plan = torch.tensor([TECH[name] for name in PLAN], device=device)
    missing = ~known[w, group][:, plan]
    next_step = missing.float().argmax(1)
    wanted = plan[next_step]
    action = torch.randint(0, 4, (env.N,), generator=gen, device=device)
    topic = torch.full((env.N,), -1, device=device)
    y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
    choice = torch.randint(0, 4, y.shape, generator=gen, device=device)
    done = ~missing.any(1)
    need = env.takes[wanted] * (env.bag[w, slot] < 1).float()
    lacking = need.sum(1) > 0
    material = need.argmax(1)
    terrain_ok = env.site_mask[wanted, env.terrain[w, y, x]]
    grown = env.age[w, slot] >= 10 * YEAR
    by_name = {name: i for i, name in enumerate(fields)}
    target = torch.full_like(y, -1)
    for name, index in MAT.items():
        if name in by_name:
            target = torch.where(lacking & (material == index), by_name[name], target)
    for tech in plan.tolist():
        site = next((t.site for t in TECHS if TECH[t.name] == tech), "")
        if site:
            target = torch.where(~lacking & ~terrain_ok & (wanted == tech), by_name[site], target)
    stack = torch.stack(list(fields.values()), 1)
    going = (target >= 0).nonzero().squeeze(1)
    if len(going):
        gw, gt, gy, gx = w[going], target[going], y[going], x[going]
        around = torch.stack([stack[gw, gt, gy - 1, gx], stack[gw, gt, gy + 1, gx], stack[gw, gt, gy, gx - 1], stack[gw, gt, gy, gx + 1]], 1).float()
        step = (around + torch.rand(around.shape, generator=gen, device=device) * 0.5).argmin(1)
        here = stack[gw, gt, gy, gx] == 0
        collect = torch.where(env.takes[wanted[going]][:, MAT["seed"]] * (env.bag[gw, slot[going], MAT["seed"]] < 1) > 0, 4, 15)
        choice[going] = torch.where(here & lacking[going], collect, torch.where(here, 5, step))
    ready = ~lacking & terrain_ok
    choice = torch.where(ready, torch.full_like(choice, 5), choice)
    ys, xs = y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx
    plant = env.wild[w.view(-1, 1, 1), ys, xs] > 0
    dy, dx = env.win_dy.expand_as(plant), env.win_dx.expand_as(plant)
    cost = (dy.abs() + dx.abs()).float() + 100 * (~plant).float()
    best = cost.flatten(1).argmin(1)
    ty, tx = dy.flatten(1).gather(1, best[:, None])[:, 0], dx.flatten(1).gather(1, best[:, None])[:, 0]
    go = torch.where(ty != 0, torch.where(ty < 0, 0, 1), torch.where(tx < 0, 2, 3))
    forage = torch.where(plant.flatten(1).any(1), torch.where((ty == 0) & (tx == 0), torch.full_like(go, 4), go), torch.randint(0, 4, go.shape, generator=gen, device=device))
    fed = env.body[w, slot].min(1).values
    packed = env.pack[w, slot].sum(1) > 0
    busy = (fed > 0.6) & grown & ~done & (slot % 3 == 0)  # one in three goes, and forages on the way when hungry
    choice = torch.where(busy, choice, forage)
    choice = torch.where((fed < 0.6) & packed, torch.full_like(choice, 8), choice)
    choice = torch.where(env.can_have_child()[w, slot] & (fed > 0.75), torch.full_like(choice, 10), choice)
    choice = torch.where((fed >= 0.6) & packed & env.child_in_need()[w, slot], torch.full_like(choice, 16), choice)
    action[w * env.A + slot] = choice
    topic[w * env.A + slot] = wanted
    return action, topic


if __name__ == "__main__":
    years = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    device = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cuda")
    names = list(maps.MAPS)
    env = EraWorld(names, 2, device=device, seed=7)
    print("on foot, the technologies each group can reach, smallest and largest")
    reached = reachable_technologies(env)
    for i, name in enumerate(names):
        tally = [len(group) for group in reached[2 * i]]
        lacks = [goal for goal in GOALS if goal not in set().union(*reached[2 * i])]
        print(f"  {name:32s} {min(tally):3d} {max(tally):3d}  {'out of reach: ' + ', '.join(lacks) if lacks else 'all goals in reach'}", flush=True)
    wanted = {**material_cells(env), **site_cells(env)}
    fields = {name: walk_field(env, cells) for name, cells in wanted.items()}
    gen = torch.Generator(device=device).manual_seed(7)
    first = torch.full((env.W, len(GOALS)), -1, device=device)
    ended = torch.zeros(env.W, device=device)
    goals = torch.tensor([TECH[g] for g in GOALS], device=device)
    for t in range(years * YEAR):
        if t % 32 == 0:  # bushes and trees are cut and grow back
            fields["wood"] = walk_field(env, env.tree > 0)
        action, topic = hand_policy(env, fields, gen)
        # teaching is taken as perfect and the searchers do not go hungry here: this tests the land, not the lessons or the food
        env.body[env.alive & (env.age >= 10 * YEAR) & (torch.arange(env.A, device=device) % 3 == 0)] = 1
        shared = env.knows.view(env.W, NUM_GROUPS, -1, env.knows.shape[2]).any(2, keepdim=True)
        env.knows |= shared.expand(env.W, NUM_GROUPS, env.A // NUM_GROUPS, env.knows.shape[2]).reshape(env.knows.shape) & env.alive.unsqueeze(2)
        _, _, info = env.step(action, topic)
        ended += info["ended"].float()
        have = env.knows[..., goals].any(1)
        first = torch.where((first < 0) & have, torch.full_like(first, t // YEAR), first)
    print(f"\nhand-written people over {years} years: first year each goal was reached, in either world of the map")
    print(f"  {'map':32s}" + "".join(f"{g:>15s}" for g in GOALS) + "  worlds ended")
    passed = 0
    for i, name in enumerate(names):
        pair = first[2 * i:2 * i + 2]
        best = torch.where(pair < 0, torch.full_like(pair, 10 ** 6), pair).amin(0)
        passed += bool((best < 10 ** 6).all())
        row = "".join(f"{'never' if v >= 10 ** 6 else v:>15}" for v in best.tolist())
        print(f"  {name:32s}{row}  {int(ended[2 * i:2 * i + 2].sum())}", flush=True)
    print(f"\n{passed} of {len(names)} maps reached all goals")
