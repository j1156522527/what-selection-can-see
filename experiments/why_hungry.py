"""Why do people starve under a trained policy? Same worlds as era_diagnose (restart on, seed 7); nothing in the world is changed."""
import sys
from collections import Counter

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.erappo import EraConfig, decide
from tensorworld.eraworld import (ADULT, BIRTH_GAP, GROUP_SIZE, LIFE_YEARS, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, OLD_FROM, PROTEIN, PROTEIN_BURN,
                                  STAPLE, STAPLE_BURN, START, YEAR, EraWorld)
from tensorworld.heritable import bind, care_split_masks, checkpoint_path, load_pool
from tensorworld.techtree import TECHS


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


device = torch.device(option("--device", "cuda"))
lifespan = option("--lifespan", float(LIFE_YEARS[0]))
names = list(maps.MAPS)
ACTS = ["N", "S", "W", "E", "gather", "work", "plant", "store", "eat", "teach", "birth", "take", "watch", "seize", "trade", "materials", "give"]
BANDS = ["under 5", "5-9", "10-13", "adult", "fading"]
HUNGER = ["fed<.25", ".25-.6", ">=.6"]
STATES = ["on plant", "plant in view", "no plant in view"]
EARLY = 25 * YEAR
critic_team = "--critic-team" in sys.argv  # for policies trained with a critic that sees how well fed the group is


def forager(env, obs, idx, gen):
    w, slot = env.alive.nonzero(as_tuple=True)
    act = torch.randint(0, 4, (env.N,), generator=gen, device=device)
    y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
    ys, xs = y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx
    plant = env.wild[w.view(-1, 1, 1), ys, xs] > 0
    dy, dx = env.win_dy.expand_as(plant), env.win_dx.expand_as(plant)
    cost = (dy.abs() + dx.abs()).float() + 100 * (~plant).float() + torch.rand(plant.shape, generator=gen, device=device) * 0.5
    best = cost.flatten(1).argmin(1)
    ty, tx = dy.flatten(1).gather(1, best[:, None])[:, 0], dx.flatten(1).gather(1, best[:, None])[:, 0]
    seen = plant.flatten(1).any(1)
    go = torch.where(ty != 0, torch.where(ty < 0, 0, 1), torch.where(tx < 0, 2, 3))
    choice = torch.where(seen & (ty == 0) & (tx == 0), torch.full_like(go, 4), go)
    choice = torch.where(seen, choice, torch.randint(0, 4, choice.shape, generator=gen, device=device))
    hungry = env.body[w, slot].min(1).values < 0.6
    packed = env.pack[w, slot].sum(1) > 0
    choice = torch.where(hungry & packed, torch.full_like(choice, 8), choice)
    choice = torch.where(env.can_have_child()[w, slot] & (env.body[w, slot].min(1).values > 0.75), torch.full_like(choice, 10), choice)
    choice = torch.where(~hungry & packed & env.child_in_need()[w, slot], torch.full_like(choice, 16), choice)
    act[w * env.A + slot] = choice
    return act, None, None


def trained(policy):
    def choose(env, obs, idx, gen):
        act = torch.zeros(env.N, dtype=torch.long, device=device)
        topic, item = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
        bind(policy, env)
        if len(idx):
            act[idx], topic[idx], item[idx], *_ = decide(policy, env, obs[idx], None)
        return act, topic, item
    return choose


def bands(env, age, life):
    young = torch.bucketize(age, torch.tensor([5.0 * YEAR, 10.0 * YEAR, float(ADULT)], device=device))
    return torch.where((young == 3) & (age / life >= OLD_FROM), 4, young)


def share(row):
    total = row.sum().clamp(min=1)
    return {ACTS[i]: f"{v:.0%}" for i, v in enumerate((row / total).tolist()) if v >= 0.015}


def run(label, choose, steps):
    env = EraWorld(names, 4, device=device, seed=7, critic_team=critic_team, lifespan=lifespan)
    gen = torch.Generator(device=device).manual_seed(7)
    counts = torch.zeros(2, 5, 3, 3, 17, device=device)  # world stage, age band, hunger, what is around, action
    toward = torch.zeros(2, 3, 2, device=device)  # children or grown, hunger: steps with a plant in view, steps walking to the nearest one
    made, lived = torch.zeros(5, device=device), torch.zeros(5, device=device)
    deaths, last_scene, founder = Counter(), torch.zeros(env.W, env.A, dtype=torch.long, device=device), None
    pack_at_death, ate_nothing = [0, 0], [0, 0]
    births = 0
    parents_low = [0, 0]
    care = torch.zeros(5, device=device)  # adult steps near a hungry child, of those with food, of those giving; child hungry steps, of those with someone near
    split_counts = torch.zeros(3, 2, 2, device=device)  # own / only other / no child x not starving / starving x [chances, gave]
    blocked = torch.zeros(2, device=device)
    burn = torch.tensor([STAPLE_BURN, PROTEIN_BURN], device=device)
    original = env._live
    is_founder = (torch.arange(env.A, device=device) % GROUP_SIZE < START).unsqueeze(0).expand(env.W, env.A).clone()

    def live():
        nonlocal births
        before = env.alive.clone()
        next_body = (env.body - burn * env.food_need.unsqueeze(2)).clamp(min=0)
        age, life = env.age.clone(), env.life.clone()
        original()
        born = before & (age == 0)
        births += born.sum().item()
        is_founder[born] = False
        dead = before & ~env.alive
        w, s = dead.nonzero(as_tuple=True)
        if len(w) == 0:
            return
        band = bands(env, age[w, s], life[w, s]).tolist()
        stage = ((env.t - env.born[w]) >= EARLY).long().tolist()
        staple, protein = next_body[w, s, STAPLE] <= 0, next_body[w, s, PROTEIN] <= 0
        ill, old = env.fell_ill[w, s], age[w, s] / life[w, s] >= 0.75
        for i in range(len(w)):
            hungry = not ill[i] and (staple[i] or protein[i])
            cause = "illness" if ill[i] else "hunger" if hungry else "old age" if old[i] else "other"
            deaths[(stage[i], band[i], "founder" if is_founder[w[i], s[i]] else "born", cause)] += 1
            if hungry:
                pack_at_death[0] += int(env.pack[w[i], s[i]].sum() > 0)
                pack_at_death[1] += 1
                ate_nothing[0] += int(last_scene[w[i], s[i]] < 2)
                ate_nothing[1] += 1
                if band[i] >= 3:
                    parents_low[0] += int(env.t - env.last_birth[w[i], s[i]] < 5 * YEAR)
                    parents_low[1] += 1

    env._live = live
    obs = env.observe()
    with torch.no_grad():
        for t in range(steps):
            idx = env.alive.reshape(-1).nonzero().squeeze(1)
            act, topic, item = choose(env, obs, idx, gen)
            grid = act.view(env.W, env.A)
            w, slot = env.alive.nonzero(as_tuple=True)
            y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
            chosen = grid[w, slot]
            fed = env.body[w, slot].min(1).values
            hunger = torch.bucketize(fed, torch.tensor([0.25, 0.6], device=device), right=True)
            band = bands(env, env.age[w, slot], env.life[w, slot])
            stage = ((env.t - env.born[w]) >= EARLY).long()
            on = env.wild[w, y, x] > 0
            ys, xs = y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx
            plants = env.wild[w.view(-1, 1, 1), ys, xs] > 0
            view = plants.flatten(1).any(1)
            scene = torch.where(on, 0, torch.where(view, 1, 2))
            last_scene[w, slot] = scene
            key = ((((stage * 5 + band) * 3 + hunger) * 3 + scene) * 17 + chosen)
            counts += torch.bincount(key, minlength=counts.numel()).view(counts.shape).float()
            lookout = scene == 1
            if lookout.any():
                dist = (env.win_dy.abs() + env.win_dx.abs()).expand_as(plants).float() + 100 * (~plants).float()
                best = dist.flatten(1).argmin(1)
                ty = env.win_dy.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
                tx = env.win_dx.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
                right = ((chosen == 0) & (ty < 0)) | ((chosen == 1) & (ty > 0)) | ((chosen == 2) & (tx < 0)) | ((chosen == 3) & (tx > 0))
                who = (band >= 3).long() * 3 + hunger  # grown people are the adult and fading bands
                toward[..., 0] += torch.bincount(who[lookout], minlength=6).view(2, 3).float()
                toward[..., 1] += torch.bincount(who[lookout & right], minlength=6).view(2, 3).float()
            near_child = env.child_in_need()[w, slot] & (band >= 3)
            packed = env.pack[w, slot].sum(1) > 0
            care[0] += near_child.sum()
            care[1] += (near_child & packed).sum()
            care[2] += (near_child & packed & (chosen == 16)).sum()
            groups, low = care_split_masks(env, obs, w, slot)
            for gi, (_, gmask) in enumerate(groups):
                for hi, hmask in enumerate((~low, low)):
                    m = gmask & hmask
                    split_counts[gi, hi, 0] += m.sum()
                    split_counts[gi, hi, 1] += (m & (chosen == 16)).sum()
            hungry_child = (env.age[w, slot] < 10 * YEAR) & (fed < 0.6)
            care[3] += hungry_child.sum()
            care[4] += (hungry_child & (env._crew()[w, slot] > 1)).sum()
            gathering = on & (chosen == 4)
            blocked[0] += gathering.sum()
            blocked[1] += (gathering & env._foreign_land()[w, slot]).sum()
            lived += torch.bincount(band, minlength=5).float()
            made_before = env.made.clone()
            was = t
            obs, _, info = env.step(act, topic, item)
            if info["ended"].any():
                is_founder[info["ended"]] = (torch.arange(env.A, device=device) % GROUP_SIZE < START)
            gained = (env.made - made_before).clamp(min=0)[w, slot]
            made += torch.zeros(5, device=device).scatter_add(0, band, gained)
            parent = env.alive & (env.last_birth == was)
            if parent.any():
                low = env.body.min(2).values[parent] < 0.5
                care[:0]
                births_low[0] += low.sum().item()
                births_low[1] += parent.sum().item()

    print(f"\n========== {label}: {steps} steps, births {births}")
    total = sum(deaths.values())
    print(f"deaths {total}")
    for key_stage, name in ((0, f"world under {EARLY // YEAR} years old"), (1, "older worlds")):
        print(f" {name}")
        for b, band_name in enumerate(BANDS):
            for origin in ("founder", "born"):
                row = {c: deaths[(key_stage, b, origin, c)] for c in ("hunger", "illness", "old age", "other")}
                if sum(row.values()):
                    print(f"   {band_name:8s} {origin:8s} {row}  share of all deaths {sum(row.values()) / total:.1%}")
    young = sum(v for (st, b, o, c), v in deaths.items() if b < 3)
    baby = sum(v for (st, b, o, c), v in deaths.items() if b == 0)
    print(f" deaths before 14 per birth {young / max(births, 1):.2f}, before 5 per birth {baby / max(births, 1):.2f}")
    print(f" of hunger deaths: still carrying food {pack_at_death[0] / max(pack_at_death[1], 1):.1%}, a plant on their cell or in view on the last step {ate_nothing[0] / max(ate_nothing[1], 1):.1%}")
    print(f" adult hunger deaths within 5 years of having a child {parents_low[0] / max(parents_low[1], 1):.1%}")
    print(f" parents below .5 fed right after a birth {births_low[0] / max(births_low[1], 1):.1%} of {births_low[1]}")
    every = counts.sum(0)
    print("hunger, share of living steps by age band")
    for b, band_name in enumerate(BANDS):
        row = every[b].sum((1, 2, 3)) if False else every[b].sum((1, 2))
        print(f"  {band_name:8s} {int(row.sum()):8d} steps  " + "  ".join(f"{HUNGER[h]} {v:.0%}" for h, v in enumerate((row / row.sum().clamp(min=1)).tolist())))
    need = {b: (STAPLE_BURN + PROTEIN_BURN) for b in range(5)}
    print("food won per living step (both foods; a full-grown adult uses %.3f)" % need[3])
    print("  " + "  ".join(f"{BANDS[b]} {made[b] / lived[b].clamp(min=1):.3f}" for b in range(5)))
    print("what is around, by hunger (grown people)")
    grown = every[3:].sum(0)
    for h in range(3):
        row = grown[h].sum(1)
        print(f"  {HUNGER[h]:8s} " + "  ".join(f"{STATES[s]} {v:.0%}" for s, v in enumerate((row / row.sum().clamp(min=1)).tolist())))
    print("what grown people do, by hunger and what is around")
    for h in range(3):
        for s in range(3):
            print(f"  {HUNGER[h]:8s} {STATES[s]:17s} {int(grown[h, s].sum()):8d}  {share(grown[h, s])}")
    print("what children of 5-13 do when hungry")
    print(f"  {share(every[1:3].sum(0)[:2].sum((0, 1)))}")
    print("what children under 5 do when hungry")
    print(f"  {share(every[0][:2].sum((0, 1)))}")
    walk = lambda t: "  ".join(f"{HUNGER[h]} {t[h, 1] / t[h, 0].clamp(min=1):.1%} of {int(t[h, 0])}" for h in range(3))
    print("walking to the nearest plant in view, by hunger: " + walk(toward.sum(0)))
    print("  grown people: " + walk(toward[1]))
    print("  children under 14: " + walk(toward[0]))
    print(f"grown people beside a hungry child: {int(care[0])} steps, with food {care[1] / care[0].clamp(min=1):.1%}, gave when they had food {care[2] / care[1].clamp(min=1):.1%}")
    names_split = ("own hungry child", "only other child", "no hungry child")
    for gi, name in enumerate(names_split):
        all_n, all_g = int(split_counts[gi, :, 0].sum()), int(split_counts[gi, :, 1].sum())
        fed_n, fed_g = int(split_counts[gi, 0, 0]), int(split_counts[gi, 0, 1])
        low_n, low_g = int(split_counts[gi, 1, 0]), int(split_counts[gi, 1, 1])
        print(f"  {name:17s} all {all_g / max(all_n, 1):.1%} ({all_n}) | not starving {fed_g / max(fed_n, 1):.1%} ({fed_n}) | starving {low_g / max(low_n, 1):.1%} ({low_n})")
    print(f"hungry children: {int(care[3])} steps, group member on or beside their cell {care[4] / care[3].clamp(min=1):.1%}")
    print(f"gathering on a plant blocked as guarded foreign land {blocked[1] / blocked[0].clamp(min=1):.1%}")
    print(f"mean carried food {env.pack[env.alive].sum(1).mean().item():.2f}, stored food per group {env.store[..., :2].sum(2).mean().item():.2f}", flush=True)


births_low = [0, 0]
cfg = EraConfig()
env0 = EraWorld(names[:1], 1, device=device, seed=0, critic_team=critic_team, lifespan=lifespan)
# --instinct: the policies were trained in the stage before culture and are tested with the same masks
instinct = "--instinct" in sys.argv
steps = option("--steps", 4000)
values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--lifespan", "--device", "--steps")}
for label in [a for a in sys.argv[1:] if a not in ("--instinct", "--critic-team") and not a.startswith("--") and a not in values] or ["world3_civ", "world3_person"]:
    births_low[:] = [0, 0]
    if label == "forager":
        run("hand forager", forager, steps)  # as long as the trained policies, so the measures compare
        continue
    weights = checkpoint_path(label)
    state = torch.load(weights, map_location=device)
    policy = Policy(env0.observe().shape[1], env0.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                    window=(env0.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, critic_extra=env0.critic_columns, **heads_of(state)).to(device)
    policy.load_state_dict(state)
    load_pool(policy, weights, device)
    if instinct:
        from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS
        policy.allowed = torch.zeros(env0.ACTIONS, dtype=torch.bool, device=device)
        policy.allowed[list(INSTINCT_ACTIONS)] = True
        policy.allowed_topics = torch.tensor([tech.name in INSTINCT_TECHS for tech in TECHS], device=device)
    run(label, trained(policy), steps)
