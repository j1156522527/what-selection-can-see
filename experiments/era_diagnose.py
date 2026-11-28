"""Why do worlds die out? Death causes by policy, map and season, without changing any world rule."""
import json
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.erappo import EraConfig, decide, highest_era, train_era
from tensorworld.eraworld import ADULT, BIRTH_GAP, FRUIT_PROTEIN, FRUIT_STAPLE, GROUP_SIZE, LIFE_YEARS, PROTEIN, PROTEIN_BURN, STAPLE, STAPLE_BURN, YEAR, EraWorld
from tensorworld.techtree import TECHS

device = torch.device(sys.argv[sys.argv.index("--device") + 1]) if "--device" in sys.argv else torch.device("cuda")
names = list(maps.MAPS)
STEPS = int(sys.argv[sys.argv.index("--years") + 1]) * YEAR if "--years" in sys.argv else 4000
lifespan = float(sys.argv[sys.argv.index("--lifespan") + 1]) if "--lifespan" in sys.argv else float(LIFE_YEARS[0])
show_gap = "--no-gap" not in sys.argv
show_team = "--team" in sys.argv
critic_team = "--critic-team" in sys.argv  # the critic alone sees how well fed the group is


def forager(env, gen):
    """A hand-written competent forager: walk to the nearest visible plant, pick it, eat, have children."""
    W, A = env.W, env.A
    w, slot = env.alive.nonzero(as_tuple=True)
    act = torch.randint(0, 4, (env.N,), generator=gen, device=device)
    y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
    ys = y.view(-1, 1, 1) + env.win_dy
    xs = x.view(-1, 1, 1) + env.win_dx
    plant = env.wild[w.view(-1, 1, 1), ys, xs] > 0
    dy = env.win_dy.expand_as(plant)
    dx = env.win_dx.expand_as(plant)
    cost = (dy.abs() + dx.abs()).float() + 100 * (~plant).float() + torch.rand(plant.shape, generator=gen, device=device) * 0.5
    best = cost.flatten(1).argmin(1)
    ty, tx = dy.flatten(1).gather(1, best[:, None])[:, 0], dx.flatten(1).gather(1, best[:, None])[:, 0]
    seen = plant.flatten(1).any(1)
    go = torch.where(ty != 0, torch.where(ty < 0, 0, 1), torch.where(tx < 0, 2, 3))
    choice = torch.where(seen & (ty == 0) & (tx == 0), torch.full_like(go, 4), go)
    random_step = torch.randint(0, 4, choice.shape, generator=gen, device=device)
    choice = torch.where(seen, choice, random_step)
    hungry = env.body[w, slot].min(1).values < 0.6
    packed = env.pack[w, slot].sum(1) > 0
    choice = torch.where(hungry & packed, torch.full_like(choice, 8), choice)
    can_breed = env.can_have_child()[w, slot] & (env.body[w, slot].min(1).values > 0.75)
    choice = torch.where(can_breed, torch.full_like(choice, 10), choice)
    giving = ~hungry & packed & env.child_in_need()[w, slot]
    choice = torch.where(giving, torch.full_like(choice, 16), choice)
    act[w * A + slot] = choice
    return act


class Chronicle:
    """What happened in each world, year by year, written as one JSON line per event."""

    def __init__(self, env, path):
        self.env, self.rows = env, open(path, "w", encoding="utf-8")
        self.known = env.first_seen >= 0
        self.owner = env.owner.clone()
        self.groups = env._heads() > 0
        self.fields = torch.zeros(env.W, dtype=torch.bool, device=device)
        self.herds = torch.zeros(env.W, dtype=torch.bool, device=device)
        self.raids, self.trades = env.raids.clone(), env.trades.clone()

    def note(self, world, kind, **details):
        row = {"world": world, "map": names[int(self.env.source[world])], "year": self.env.t // YEAR, "kind": kind, **details}
        self.rows.write(json.dumps(row) + "\n")

    def ended(self, world):
        self.note(world, "civilisation_ended")
        self.known[world], self.fields[world], self.herds[world] = False, False, False
        self.owner[world] = self.env.owner[world]
        self.groups[world] = self.env._heads()[world] > 0
        self.raids[world], self.trades[world] = self.env.raids[world], self.env.trades[world]

    def year(self):
        env = self.env
        known = env.first_seen >= 0
        for w, tech in (known & ~self.known).nonzero().tolist():
            holders = env.knows[w, :, tech].nonzero().squeeze(1).tolist()
            group = holders[0] // GROUP_SIZE if holders else None
            self.note(w, "invented", tech=TECHS[tech].name, era=TECHS[tech].era, group=group, people=maps.GROUPS[group] if group is not None else None)
        self.known = known
        heads = env._heads()
        for w, group in (self.groups & (heads == 0)).nonzero().tolist():
            self.note(w, "group_died", group=group, people=maps.GROUPS[group])
        self.groups = heads > 0
        fields, herds = (env.crop >= 0).sum((1, 2)), (env.herd > 0).sum((1, 2))
        for w in ((fields > 0) & ~self.fields).nonzero().squeeze(1).tolist():
            self.note(w, "first_field")
        for w in ((herds > 0) & ~self.herds).nonzero().squeeze(1).tolist():
            self.note(w, "first_herd")
        self.fields |= fields > 0
        self.herds |= herds > 0
        changed = (env.owner != self.owner).nonzero(as_tuple=True)
        moves = Counter(zip(changed[0].tolist(), self.owner[changed].tolist(), env.owner[changed].tolist()))
        for (w, old, new), cells in moves.items():
            if new >= 0:
                self.note(w, "land_taken" if old >= 0 else "land_claimed", group=new, from_group=old, cells=cells)
        self.owner = env.owner.clone()
        for label, now, before in (("raids", env.raids, self.raids), ("trades", env.trades, self.trades)):
            for w in (now > before).nonzero().squeeze(1).tolist():
                self.note(w, label, count=int(now[w] - before[w]))
        self.raids, self.trades = env.raids.clone(), env.trades.clone()
        if env.t % (25 * YEAR) < YEAR:
            eras = env.energy_era()
            land = torch.stack([(env.owner == g).sum((1, 2)) for g in range(len(maps.GROUPS))], dim=1)
            for w in range(env.W):
                self.note(w, "census", energy_era=int(eras[w]), people=heads[w].long().tolist(), technologies=int(known[w].sum()), fields=int(fields[w]), herds=int(herds[w]),
                          land=land[w].tolist(), stored_food=round(env.store[w, :, :2].sum().item(), 1))
        self.rows.flush()


def survival(label, policy_fn):
    """How long do civilisations last with no second chance? Empty worlds stay empty, so nobody is handed new people."""
    env = EraWorld(names, 4, device=device, seed=11, show_birth_gap=show_gap, show_team=show_team, restart=False, critic_team=critic_team, lifespan=lifespan)
    gen = torch.Generator(device=device).manual_seed(11)
    last = torch.full((env.W,), STEPS, device=device)
    obs = env.observe()
    for t in range(STEPS):
        idx = env.alive.reshape(-1).nonzero().squeeze(1)
        if len(idx) == 0:
            break
        act = policy_fn(env, obs, idx, gen)
        act, topic, item = act if isinstance(act, tuple) else (act, None, None)
        obs, _, info = env.step(act, topic, item)
        last = torch.where(info["ended"] & (last == STEPS), torch.full_like(last, t), last)
    left = [(last >= y * YEAR).float().mean().item() for y in (25, 50, 100, 150, 200, 250)]
    alive = last == STEPS
    people = env.alive.sum(1).float()[alive].mean().item() if alive.any() else 0.0
    print(f"\n== {label}, no restart: worlds still going at 25, 50, 100, 150, 200, 250 years {[f'{v:.0%}' for v in left]}; median life {last.float().median().item()/YEAR:.0f} years; people in the worlds left {people:.1f}")


def run(label, policy_fn, chronicle=None):
    env = EraWorld(names, 4, device=device, seed=7, show_birth_gap=show_gap, show_team=show_team, critic_team=critic_team, lifespan=lifespan)
    gen = torch.Generator(device=device).manual_seed(7)
    history = Chronicle(env, chronicle) if chronicle else None
    causes, by_map, by_kind, phase = Counter(), Counter(), Counter(), Counter()
    ages, ended = [], Counter()
    lives = torch.zeros(env.W, device=device)
    world_life = []
    original = env._live
    burn = torch.tensor([STAPLE_BURN, PROTEIN_BURN], device=device)

    def live():
        before = env.alive.clone()
        next_body = (env.body - burn * env.food_need.unsqueeze(2)).clamp(min=0)
        ratio = env.age / env.life
        ages_now = env.age.clone()
        original()
        dead = before & ~env.alive
        w, s = dead.nonzero(as_tuple=True)
        if len(w) == 0:
            return
        staple = next_body[w, s, STAPLE] <= 0
        protein = next_body[w, s, PROTEIN] <= 0
        aged = ratio[w, s] >= 0.75
        winter = env._winter()[w]
        ill = env.fell_ill[w, s]
        kinds = np.array(maps.GROUPS)[(s // GROUP_SIZE).cpu().numpy()]
        for i in range(len(w)):
            c = "illness" if ill[i] else "both foods" if staple[i] and protein[i] else "no staple" if staple[i] else "no protein" if protein[i] else "old age" if aged[i] else "other"
            causes[c] += 1
            by_kind[(kinds[i], c)] += 1
            phase["winter" if winter[i] else "summer"] += 1
        ages.extend(ages_now[w, s].tolist())

    env._live = live
    acts = torch.zeros(env.ACTIONS, device=device)
    pop, fed_s, fed_p, wild, births = [], [], [], [], 0
    able, chose = torch.zeros(3, device=device), torch.zeros(3, device=device)  # by size of the group: under 10, 10-24, 25 and more
    obs = env.observe()
    for t in range(STEPS):
        idx = env.alive.reshape(-1).nonzero().squeeze(1)
        act = policy_fn(env, obs, idx, gen)
        act, topic, item = act if isinstance(act, tuple) else (act, None, None)
        acts += torch.bincount(act[idx], minlength=env.ACTIONS).float()
        ready = env.alive & (env.age >= ADULT) & (env.body.min(2).values > 0.6) & (env.t - env.last_birth >= BIRTH_GAP)
        band = torch.bucketize(env._heads()[env.w_idx, env.group], torch.tensor([9.5, 24.5], device=device))
        able += torch.bincount(band[ready], minlength=3).float()
        chose += torch.bincount(band[ready & (act.view(env.W, env.A) == 10)], minlength=3).float()
        obs, _, info = env.step(act, topic, item)
        lives += 1
        for w in info["ended"].nonzero().squeeze(1).tolist():
            ended[int(env.source[w])] += 1
            world_life.append(lives[w].item())
            lives[w] = 0
            if history:
                history.ended(w)
        if history and env.t % YEAR == 0:
            history.year()
        if t % 20 == 0:
            pop.append(env.alive.sum().item() / env.W)
            fed_s.append(env.body[..., 0][env.alive].mean().item() if env.alive.any() else 0)
            fed_p.append(env.body[..., 1][env.alive].mean().item() if env.alive.any() else 0)
            wild.append((env.wild.sum() / env.W).item())
    total = sum(causes.values())
    print(f"\n== {label}: {STEPS} steps ==")
    print(f"people per world {np.mean(pop):.1f} (start 28), worlds ended {sum(ended.values())}, mean world life {np.mean(world_life) if world_life else float('inf'):.0f}")
    print(f"people per world in the last quarter of the run {np.mean(pop[-len(pop)//4:]):.1f}")
    print(f"mean fed staple {np.mean(fed_s):.2f} protein {np.mean(fed_p):.2f}, wild plants per world {np.mean(wild):.0f}")
    print("death causes", {k: f"{v/total:.0%}" for k, v in causes.most_common()}, "deaths", total, "mean age at death", round(float(np.mean(ages)), 0) if ages else None)
    print("deaths by season", dict(phase))
    print("by group", {k: sum(v for (g, _), v in by_kind.items() if g == k) for k in ("farm", "fish", "herd")})
    names_a = ["N", "S", "W", "E", "gather", "work", "plant", "store", "eat", "teach", "birth", "take", "watch", "seize", "trade", "materials", "give"]
    print("actions", {n: f"{v:.0%}" for n, v in zip(names_a, (acts / acts.sum()).tolist())})
    print("chose birth when able, by group size", dict(zip(("under 10", "10-24", "25+"), [f"{v:.1%} of {int(n)}" for v, n in zip((chose / able.clamp(min=1)).tolist(), able.tolist())])))
    era = highest_era(env).float()
    print(f"energy era mean {env.energy_era().float().mean():.2f} max {env.energy_era().max()}")
    print(f"era mean {era.mean():.2f} max {era.max():.0f}, technologies known per world {env.knows.any(1).float().sum(1).mean():.1f}, "
          f"fields per world {(env.crop >= 0).float().sum((1, 2)).mean():.1f}, herds per world {(env.herd > 0).float().sum((1, 2)).mean():.1f}, "
          f"land held per world {(env.owner >= 0).float().sum((1, 2)).mean():.0f} cells")
    print("what each civilisation lives on (fruit, crop, fish, game, herd):",
          {kind: [int(n) for n in row] for kind, row in zip(("farm", "fish", "herd"), env.catches.tolist())})
    labour = env.labour_stats()
    print("labour", {k: round(v, 3) for k, v in labour.items() if k != "effect"},
          "effect", {n: f"{v:.0%}" for n, v in zip(names_a[4:], labour["effect"])})
    print("ended by map:")
    for i, name in enumerate(names):
        if ended[i]:
            print(f"  {i+1:2d} {name:30s} {ended[i]}")
    return dict(ended)


random_policy = lambda env, obs, idx, gen: torch.randint(0, env.ACTIONS, (env.N,), generator=gen, device=device)
print("capacity estimate: people one map can feed from wild plants alone, year round, perfect harvest")
sample = EraWorld(names, 1, device=device, seed=0, lifespan=lifespan)
for i, name in enumerate(names):
    cells = sample.plant_land[i].sum().item()
    per_step = cells * sample.regrow[i].item() * (1 - sample.winter_share[i].item())
    print(f"  {name:30s} plant cells {cells:4d} rate {sample.regrow[i].item():.4f} plants/step {per_step:5.2f} staple feeds {per_step*FRUIT_STAPLE/STAPLE_BURN:6.0f} protein feeds {per_step*FRUIT_PROTEIN/PROTEIN_BURN:6.0f}")

if "--trained-only" not in sys.argv:
    run("random actions", random_policy)
    survival("random actions", random_policy)
    run("hand-written forager", lambda env, obs, idx, gen: forager(env, gen))
    survival("hand-written forager", lambda env, obs, idx, gen: forager(env, gen))
steps = float(sys.argv[1])
if steps == 0 and "--evaluate" not in sys.argv:
    sys.exit()


def progress(row):
    peak = torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else 0.0
    extra = ""
    if "weights" in row:
        w_vals = list(row["weights"].values())
        extra = f" w_cue {w_vals[0]:+.3f} b16 {w_vals[1]:+.3f}"
    print(f"  {row['lived']/1e6:6.1f}M people {row['alive']:6.1f} reward {row['reward']:.2f} ended {row['ended']} "
          f"birth {row['actions'][10]:.1%} idle {row['idle']:.0%} made_nothing {row['made_nothing']:.0%} only_took {row['only_took']:.0%} "
          f"gini {row['food_gini']:.2f}{extra} {row['sps']/1e3:.0f}k/s peak {peak:.1f}GB")


memory = "--memory" in sys.argv
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
civilisation = "--civilisation" in sys.argv
lam = float(sys.argv[sys.argv.index("--lam") + 1]) if "--lam" in sys.argv else EraConfig.gae_lambda
instinct = "--instinct" in sys.argv
print("\ntraining", "with memory" if memory else "without memory", "civilisation" if civilisation else "person", "lambda", lam,
      "instinct stage" if instinct else "all actions", "from " + sys.argv[sys.argv.index("--start-from") + 1] if "--start-from" in sys.argv else "from scratch")
if "--evaluate" in sys.argv:
    print("no training: evaluating", sys.argv[sys.argv.index("--evaluate") + 1])


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


from tensorworld.heritable import checkpoint_path, out_dir_path
start_from_arg = option("--start-from", EraConfig.start_from)
eval_arg = option("--evaluate", "")
save_dir = out_dir_path() if out else "results/era_diag"
config = EraConfig(total_steps=int(steps), memory=memory, civilisation=civilisation, gae_lambda=lam, gamma=option("--gamma", EraConfig.gamma),
                   lr=option("--lr", EraConfig.lr), history=option("--history", EraConfig.history), show_birth_gap=show_gap,
                   show_team=show_team, solo_reward="--solo" in sys.argv, critic_team=critic_team, kin_reward="--kin" in sys.argv, imitate_share=option("--imitate", 0.0), imitate_coef=option("--imitate-coef", EraConfig.imitate_coef), aux_coef=option("--aux", EraConfig.aux_coef), seed=option("--seed", EraConfig.seed), minibatches=option("--minibatches", EraConfig.minibatches),
                   entropy_coef=option("--entropy", EraConfig.entropy_coef), rollout=option("--rollout", EraConfig.rollout),
                   hidden=option("--hidden", EraConfig.hidden), epochs=option("--epochs", EraConfig.epochs), copies=option("--copies", EraConfig.copies), team_norm="--plain-norm" not in sys.argv, conv="--flat" not in sys.argv, popart="--popart" in sys.argv,
                   save_every=option("--save-every", EraConfig.save_every), save_to=f"{save_dir}/{option('--save-to', '')}" if option("--save-to", "") else "", resume=option("--resume", EraConfig.resume),
                   instinct=instinct, start_from=checkpoint_path(start_from_arg) if start_from_arg else "", direct="--direct" in sys.argv, cue="--cue" in sys.argv,
                   two_weights="--two-weights" in sys.argv)
if "--evaluate" in sys.argv:  # test saved weights, such as an evolved instinct stage, without training them
    from tensorworld.agent import Policy, heads_of
    from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS
    from tensorworld.heritable import load_pool
    probe = EraWorld(names[:1], 1, device=device, seed=0, critic_team=critic_team, lifespan=lifespan)
    eval_path = checkpoint_path(eval_arg)
    state = torch.load(eval_path, map_location=device, weights_only=True)
    policy = Policy(probe.observe().shape[1], probe.ACTIONS, recurrent=False, writes=False, hidden=config.hidden, critic_hidden=config.critic_hidden,
                    window=(probe.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, critic_extra=probe.critic_columns, **heads_of(state)).to(device)
    policy.load_state_dict(state)
    load_pool(policy, eval_path, device)
    if instinct:
        policy.allowed = torch.zeros(probe.ACTIONS, dtype=torch.bool, device=device)
        policy.allowed[list(INSTINCT_ACTIONS)] = True
        policy.allowed_topics = torch.tensor([tech.name in INSTINCT_TECHS for tech in TECHS], device=device)
    history = []
else:
    policy, history, _ = train_era(config, device, progress)
if out and "--evaluate" not in sys.argv:
    torch.save(policy.state_dict(), f"{save_dir}/{out}.pt")
    with open(f"{save_dir}/{out}.jsonl", "w", encoding="utf-8") as rows:
        rows.writelines(json.dumps(row) + "\n" for row in history)
if history and history[-1].get("collapsed"):
    print(f"\nthe population collapsed at {history[-1]['lived']/1e6:.1f}M; testing the policy from its peak of {max(r['alive'] for r in history):.1f} people")
print("\ntraining curve (lived M, people, reward, ended per rollout)")
for r in history[:: max(len(history) // 8, 1)]:
    print(f"  {r['lived']/1e6:6.1f}M {r['alive']:6.1f} {r['reward']:.2f} {r['ended']}")


from tensorworld.heritable import bind

states = {}


def trained(env, obs, idx, gen):
    act = torch.zeros(env.N, dtype=torch.long, device=device)
    topic, item = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
    h = None
    bind(policy, env)
    if len(idx) == 0:
        return act, topic, item
    if memory:
        h = states.setdefault(id(env), torch.zeros(1, env.N, policy.hidden, device=device))
        h[:, ~env.alive.reshape(-1) | (env.born == env.t).repeat_interleave(env.A)] = 0
    act[idx], topic[idx], item[idx], _, _, state, _, _ = decide(policy, env, obs[idx], h[:, idx] if memory else None)
    if memory:
        h[:, idx] = state
    return act, topic, item


run(f"trained {steps/1e6:.0f}M", trained, f"{save_dir}/{out}_chronicle.jsonl" if out else None)
survival(f"trained {steps/1e6:.0f}M", trained)
