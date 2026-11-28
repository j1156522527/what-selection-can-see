"""
Can evolution see that giving to a hungry child pays? Take a policy (one that does not read the hungry-child cue is given
a direct head that reads it, at zero) and set by hand how strongly the cue pushes towards giving, nothing else changed. Each
setting is one member, run exactly as a generation of evolution runs them (tensorworld.evolution.run_members):
every group follows one member from its founders for the same years, and a member's fitness is its groups'
reward per group and step. Nothing is learned. If fitness rises with the setting by more than its noise, the
gain is there to be found by the evolution's own measure; if not, that measure does not ask for it.

    python experiments/cue_scan.py t4_instinct_cue_y100 [--years 100] [--copies 32] [--repeats 3] [--weights 0,1,2,3,5,10] [--chunk 1]

With --plant the setting is instead how strongly each of the four plant-direction values (agent.plant_cue) pushes
towards its own step (the same number for all four), and the last column is how often hungry grown people with a
plant in view, not on one, step towards the nearest.

With --starving the setting is how strongly starving_cue (the person's less food below agent.STARVING) pushes towards
giving; a policy that does not read it reads it at zero, last. The columns are, for starving grown people: on a plant,
how often they gather and give; with a plant in view, not on one, how often they step towards the nearest; and for all
grown people carrying food beside a hungry child, how often they give.
"""
import sys

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.agent import PLANT_CUES, SPLIT_CUES, STARVING, Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig
from tensorworld.eraworld import ADULT, LIFE_YEARS, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, YEAR, EraWorld
from tensorworld.evolution import actor_names, batched_actor, member_of_groups, run_members
from tensorworld.heritable import checkpoint_path
from tensorworld.techtree import TECHS

GIVE = 16


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--years", "--warmup-years", "--copies", "--repeats", "--weights", "--chunk", "--lifespan", "--device")}
label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
plant = "--plant" in sys.argv
starving = "--starving" in sys.argv
GATHER = 4
years, warmup_years = option("--years", 100), option("--warmup-years", 0)
copies, repeats = option("--copies", 32), option("--repeats", 3)
lifespan = option("--lifespan", float(LIFE_YEARS[0]))
device = torch.device(option("--device", "cuda"))
chunk = option("--chunk", 0)  # members choosing at a time: less memory, the same choices (run_members)
# the first setting is the one the others are compared with; giving it twice shows how far two identical members differ
weights = [float(v) for v in option("--weights", "0,0,-1,-2,-3,-5,-10" if starving else "0,0,1,2,3,5,10").split(",")]
cfg = EraConfig()
env = EraWorld(list(maps.MAPS), copies, device=device, seed=11, restart=False, lifespan=lifespan)
env.living_only = True
state = torch.load(checkpoint_path(label), map_location=device)
heads = heads_of(state)
D = env.observe().shape[1]
if not heads["cue"]:  # a policy that does not read the cue is given a direct head that reads it, at zero: it acts as before
    weight = state.get("direct_head.weight", torch.zeros(env.ACTIONS, D, device=device))
    state["direct_head.weight"] = torch.cat([weight, torch.zeros(env.ACTIONS, 1, device=device)], dim=1)
    state.setdefault("direct_head.bias", torch.zeros(env.ACTIONS, device=device))
    heads = dict(heads, direct=True, cue=True)
if plant and not heads.get("plant"):  # nor the plant cue: it reads it at zero, after the hungry-child cue
    state["direct_head.weight"] = torch.cat([state["direct_head.weight"], torch.zeros(env.ACTIONS, PLANT_CUES, device=device)], dim=1)
    heads = dict(heads, plant=True)
if starving and not heads.get("starving"):  # nor whether they are starving: it reads it at zero, last
    assert heads.get("cue"), "the starving cue is read after the hungry-child cue"
    state["direct_head.weight"] = torch.cat([state["direct_head.weight"], torch.zeros(env.ACTIONS, 1, device=device)], dim=1)
    heads = dict(heads, starving=True)
policy = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, **heads).to(device)
policy.load_state_dict(state)
allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
allowed[list(INSTINCT_ACTIONS)] = True
allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)
members = len(weights)
params = dict(policy.named_parameters())
stacked = {name: params[name].detach().unsqueeze(0).repeat(members, *[1] * params[name].dim()) for name in actor_names(policy)}
if starving:
    stacked["direct_head.weight"][:, GIVE, -1] = torch.tensor(weights, device=device)  # the starving cue is the last value
    print(f"{label}: starving weight on giving as evolved {params['direct_head.weight'][GIVE, -1].item():.3f}; "
          f"{years} years, {env.W} worlds, {repeats} runs", flush=True)
elif plant:
    plant_end = -1 if heads.get("starving") else 0
    for move in range(PLANT_CUES):  # the plant cue comes after child_cue, before starving_cue if present
        stacked["direct_head.weight"][:, move, move - PLANT_CUES + plant_end] = torch.tensor(weights, device=device)
    print(f"{label}: plant cue weights as evolved {[round(params['direct_head.weight'][m, m - PLANT_CUES + plant_end].item(), 3) for m in range(PLANT_CUES)]}; "
          f"{years} years, {env.W} worlds, {repeats} runs", flush=True)
else:
    cue_col = -1 - (SPLIT_CUES if heads.get("split_cues") else 0) - (PLANT_CUES if heads.get("plant") else 0) - (1 if heads.get("starving") else 0) - int(heads.get("distractors", 0))
    stacked["direct_head.weight"][:, GIVE, cue_col] = torch.tensor(weights, device=device)  # child_cue column index
    warm = f" after {warmup_years}y warmup" if warmup_years else ""
    print(f"{label}: cue weight on giving as evolved {params['direct_head.weight'][GIVE, cue_col].item():.3f}; "
          f"{years} years{warm}, {env.W} worlds, {repeats} runs", flush=True)
act_all = batched_actor(policy)
base_stacked = {name: v[:1] for name, v in stacked.items()}

pooled = [[] for _ in range(members)]
num_maps = len(maps.MAPS)
map_scores = torch.zeros(members, repeats, num_maps, device=device)
counts = torch.zeros(7, members, device=device)  # chances, gave; carrying food with no child near, gave
for run in range(repeats):
    torch.manual_seed(run)
    env.reset_worlds(torch.ones(env.W, dtype=torch.bool, device=device))
    if warmup_years > 0:
        warm_follows = torch.zeros(env.W, NUM_GROUPS, dtype=torch.long, device=device)
        with torch.no_grad():
            run_members(env, act_all, base_stacked, warm_follows, 1, warmup_years * YEAR, allowed, allowed_topics, chunk=0)
    follows = member_of_groups(env.W, members, torch.Generator(device=device).manual_seed(1000 + run), device)

    def watch(w, slot, move):
        who = follows[w, env.group[w, slot]]
        if starving:  # starving grown people: on a plant, gather and give; a plant in view, step towards it; and giving beside a hungry child
            y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
            grown = env.age[w, slot] >= ADULT
            low = grown & (env.body[w, slot].min(1).values < STARVING)
            on = env.wild[w, y, x] > 0
            plants = env.wild[w.view(-1, 1, 1), y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx] > 0
            look = low & plants.flatten(1).any(1) & ~on
            dist = (env.win_dy.abs() + env.win_dx.abs()).expand_as(plants).float() + 100 * (~plants).float()
            best = dist.flatten(1).argmin(1)
            ty = env.win_dy.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
            tx = env.win_dx.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
            right = ((move == 0) & (ty < 0)) | ((move == 1) & (ty > 0)) | ((move == 2) & (tx < 0)) | ((move == 3) & (tx > 0))
            chance = grown & (env.pack[w, slot].sum(1) > 0) & env.child_in_need()[w, slot]
            for row, mask in enumerate((low & on, low & on & (move == GATHER), low & on & (move == GIVE), look, look & right,
                                        chance, chance & (move == GIVE))):
                counts[row].index_add_(0, who, mask.float())
            return
        if plant:  # hungry grown people with a plant in view, not on one: steps, steps towards the nearest (as why_hungry.py)
            y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
            plants = env.wild[w.view(-1, 1, 1), y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx] > 0
            look = (env.age[w, slot] >= ADULT) & (env.body[w, slot].min(1).values < 0.6) & plants.flatten(1).any(1) & ~(env.wild[w, y, x] > 0)
            dist = (env.win_dy.abs() + env.win_dx.abs()).expand_as(plants).float() + 100 * (~plants).float()
            best = dist.flatten(1).argmin(1)
            ty = env.win_dy.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
            tx = env.win_dx.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
            right = ((move == 0) & (ty < 0)) | ((move == 1) & (ty > 0)) | ((move == 2) & (tx < 0)) | ((move == 3) & (tx > 0))
            counts[0].index_add_(0, who, look.float())
            counts[1].index_add_(0, who, (look & right).float())
            return
        food = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0)
        near = env.child_in_need()[w, slot]
        gave = move == GIVE
        for row, mask in enumerate((food & near, food & near & gave, food & ~near, food & ~near & gave)):
            counts[row].index_add_(0, who, mask.float())

    with torch.no_grad():
        per_group = run_members(env, act_all, stacked, follows, members, years * YEAR, allowed, allowed_topics, watch, chunk=chunk) / (years * YEAR)
    line = []
    for m in range(members):
        mask_m = follows == m
        mine = per_group[mask_m]
        pooled[m].append(mine)
        for mi in range(num_maps):
            m_cells = mask_m & (env.source.unsqueeze(1) == mi)
            if m_cells.any():
                map_scores[m, run, mi] = per_group[m_cells].mean()
        line.append(f"{weights[m]:g}: {mine.mean():.4f}")
    print(f"  run {run + 1}: " + "  ".join(line), flush=True)

print("\n" + ("starving weight" if starving else "plant weight" if plant else "cue weight") + "  fitness  ± s.e.   vs weight 0      "
      + ("starving grown people on a plant: gather / give;  a plant in view: towards it;  grown with food beside a hungry child: give"
         if starving else "hungry grown people stepping towards the nearest plant" if plant else "give with a hungry child near / without"))
base = torch.cat(pooled[0])
map_base = map_scores[0].mean(0)
for m in range(members):
    mine = torch.cat(pooled[m])
    se = mine.std() / len(mine) ** 0.5
    diff_se = (mine.var() / len(mine) + base.var() / len(base)) ** 0.5
    map_diff = map_scores[m].mean(0) - map_base
    map_se = map_diff.std(unbiased=True) / (num_maps ** 0.5) if num_maps > 1 else torch.tensor(0.0)
    pct = 100.0 * (mine.mean() - base.mean()) / base.mean().clamp(min=1e-8)
    print(f"  {weights[m]:6g}    {mine.mean():.4f}  ± {se:.4f}  {mine.mean() - base.mean():+.4f} ({(mine.mean() - base.mean()) / diff_se:+.1f} s.e., {pct:+.1f}%, map-paired {map_diff.mean():+.4f}±{map_se:.4f} [{map_diff.mean()/map_se.clamp(min=1e-8):+.1f} m.s.e.])"
          + (f"     {counts[1, m] / counts[0, m].clamp(min=1):.1%} / {counts[2, m] / counts[0, m].clamp(min=1):.1%};  "
             f"{counts[4, m] / counts[3, m].clamp(min=1):.1%};  {counts[6, m] / counts[5, m].clamp(min=1):.1%}" if starving else
             f"     {counts[1, m] / counts[0, m].clamp(min=1):.1%}" + ("" if plant else f" / {counts[3, m] / counts[2, m].clamp(min=1):.1%}")))
