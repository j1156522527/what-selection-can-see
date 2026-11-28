"""
Does giving food to a hungry child pay under the reward a policy was trained on? Each group of each world is
put at random into one of three arms for the whole run: its people act as the trained policy chooses; or they
always give when they carry food and a hungry child of their group is on or next to their cell; or they never
give (a choice of giving is drawn again without it). Nothing else in the world changes. If the always-give
groups get more reward per person and step, giving pays and the policy has not learned it; if not, the reward
does not ask for it.

    python experiments/why_no_give.py t4_instinct [--critic-team] [--steps 4000] [--repeats 5] [--lifespan 30]
"""
import sys

import torch
from torch.distributions import Categorical

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.heritable import bind, care_split_masks, checkpoint_path, load_pool
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, decide
from tensorworld.eraworld import ADULT, GROUP_SIZE, LIFE_YEARS, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, YEAR, EraWorld
from tensorworld.techtree import TECHS

GIVE = 16
ARMS = ["as trained", "always give", "never give"]


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def world_se(num: torch.Tensor, den: torch.Tensor, scale: float = 1.0, pct: bool = False) -> str:
    valid = den > 0
    n = int(valid.sum())
    if n == 0:
        return "n/a (0w)"
    vals = scale * num[valid].float() / den[valid].float()
    se = (vals.std(unbiased=True) / n ** 0.5).item() if n > 1 else 0.0
    m = vals.mean().item()
    return (f"{m:.1%}±{se:.1%} ({n}w)" if pct else f"{m:.4f}±{se:.4f} ({n}w)")


values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--steps", "--repeats", "--lifespan", "--device")}
label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
steps = option("--steps", 4000)
repeats = option("--repeats", 5)
lifespan = option("--lifespan", float(LIFE_YEARS[0]))
device = torch.device(option("--device", "cuda"))
critic_team = "--critic-team" in sys.argv
cfg = EraConfig()
probe = EraWorld(list(maps.MAPS)[:1], 1, device=device, seed=0, critic_team=critic_team, lifespan=lifespan)
weights = checkpoint_path(label)
state = torch.load(weights, map_location=device)
policy = Policy(probe.observe().shape[1], probe.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                window=(probe.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, critic_extra=probe.critic_columns, **heads_of(state)).to(device)
policy.load_state_dict(state)
load_pool(policy, weights, device)
policy.allowed = torch.zeros(probe.ACTIONS, dtype=torch.bool, device=device)
policy.allowed[list(INSTINCT_ACTIONS)] = True
policy.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)

reward_sum, person_steps = torch.zeros(3, device=device), torch.zeros(3, device=device)
births, young_deaths, hunger_deaths_grown, grown_steps = (torch.zeros(3, device=device) for _ in range(4))
chances, gave, fed_no_child, gave_no_child = (torch.zeros(3, device=device) for _ in range(4))
child_fed, child_steps = torch.zeros(3, device=device), torch.zeros(3, device=device)
arm_groups, arm_groups_left, arm_people_sum = torch.zeros(3, device=device), torch.zeros(3, device=device), torch.zeros(3, device=device)
w_reward_all, w_psteps_all, w_births_all, w_ydeaths_all = [], [], [], []
w_chances_all, w_gave_all, w_nochild_all, w_gnochild_all = [], [], [], []
w_split_all = []

for rep in range(repeats):
    if hasattr(policy, "lineages"):
        policy.lineages.clear()
    env = EraWorld(list(maps.MAPS), 4, device=device, seed=7 + rep, critic_team=critic_team, lifespan=lifespan)
    env.living_only = True
    gen = torch.Generator(device=device).manual_seed(3 + rep)
    arm = torch.randint(0, 3, (env.W, NUM_GROUPS), generator=gen, device=device)  # fixed for the whole run
    slot_arm = arm.repeat_interleave(GROUP_SIZE, dim=1)  # (W, A)
    wr_sum, wp_steps, wb, wyd = (torch.zeros(env.W, 3, device=device) for _ in range(4))
    wch, wgv, wnc, wgnc = (torch.zeros(env.W, 3, device=device) for _ in range(4))
    wsplit = torch.zeros(env.W, 3, 2, 2, device=device)
    obs = env.observe()
    with torch.no_grad():
        for t in range(steps):
            w, slot = env.alive.nonzero(as_tuple=True)
            a = slot_arm[w, slot]
            bind(policy, env)
            move, topic, item, *_ = decide(policy, env, obs, None)
            logits = policy(obs.unsqueeze(0), None)[0][0]
            grown = env.age[w, slot] >= ADULT
            packed = env.pack[w, slot].sum(1) > 0
            chance = grown & packed & env.child_in_need()[w, slot]
            # the arms
            always = chance & (a == 1)
            move = torch.where(always, torch.full_like(move, GIVE), move)
            redraw = (a == 2) & (move == GIVE)
            if redraw.any():
                other = Categorical(logits=logits[redraw].masked_fill(torch.arange(env.ACTIONS, device=device) == GIVE, -1e8)).sample()
                move[redraw] = other
                topic[redraw], item[redraw] = -1, -1
            groups_m, low = care_split_masks(env, obs, w, slot)
            arm0 = a == 0
            for gi, (_, gmask) in enumerate(groups_m):
                for hi, hmask in enumerate((~low, low)):
                    m = arm0 & gmask & hmask
                    wsplit[:, gi, hi, 0].index_add_(0, w, m.float())
                    wsplit[:, gi, hi, 1].index_add_(0, w, (m & (move == GIVE)).float())
            # what the trained choice does, in every arm before the arm's change
            for k in range(3):
                mine = a == k
                c_m, nc_m = chance & mine, grown & packed & ~env.child_in_need()[w, slot] & mine
                chances[k] += c_m.sum()
                gave[k] += (c_m & (move == GIVE)).sum()
                fed_no_child[k] += nc_m.sum()
                gave_no_child[k] += (nc_m & (move == GIVE)).sum()
                wch[:, k].index_add_(0, w, c_m.float())
                wgv[:, k].index_add_(0, w, (c_m & (move == GIVE)).float())
                wnc[:, k].index_add_(0, w, nc_m.float())
                wgnc[:, k].index_add_(0, w, (nc_m & (move == GIVE)).float())
            act = torch.zeros(env.N, dtype=torch.long, device=device)
            tp, it = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
            idx = w * env.A + slot
            act[idx], tp[idx], it[idx] = move, topic, item
            age_before = env.age.clone()
            alive_before = env.alive.clone()
            hungry_before = env.body.min(2).values
            obs, reward, info = env.step(act, tp, it)
            reward = reward.view(env.W, env.A)
            kept = ~info["ended"].unsqueeze(1)  # worlds that start again are left out of births and deaths
            dead = info["done"].view(env.W, env.A) & kept
            born = env.alive & ~alive_before & kept & (env.age <= 1)
            for k in range(3):
                mine = slot_arm == k
                r_w = (reward * alive_before * mine).sum(1)
                ps_w = (alive_before & mine).sum(1).float()
                b_w = (born & mine).sum(1).float()
                yd_w = (dead & mine & (age_before < 5 * YEAR)).sum(1).float()
                reward_sum[k] += r_w.sum()
                person_steps[k] += ps_w.sum()
                births[k] += b_w.sum()
                young_deaths[k] += yd_w.sum()
                wr_sum[:, k] += r_w
                wp_steps[:, k] += ps_w
                wb[:, k] += b_w
                wyd[:, k] += yd_w
                grown_now = alive_before & mine & (age_before >= ADULT)
                grown_steps[k] += grown_now.sum()
                hunger_deaths_grown[k] += (dead & grown_now & (hungry_before < 0.1)).sum()
                kids = alive_before & mine & (age_before < 10 * YEAR)
                child_fed[k] += (hungry_before * kids).sum()
                child_steps[k] += kids.sum()
    alive_g = env.alive.view(env.W, NUM_GROUPS, GROUP_SIZE).any(2)
    ppl_g = env.alive.view(env.W, NUM_GROUPS, GROUP_SIZE).sum(2).float()
    for k in range(3):
        arm_groups[k] += (arm == k).sum()
        arm_groups_left[k] += (alive_g & (arm == k)).sum()
        arm_people_sum[k] += (ppl_g * (arm == k)).sum()
    w_reward_all.append(wr_sum)
    w_psteps_all.append(wp_steps)
    w_births_all.append(wb)
    w_ydeaths_all.append(wyd)
    w_chances_all.append(wch)
    w_gave_all.append(wgv)
    w_nochild_all.append(wnc)
    w_gnochild_all.append(wgnc)
    w_split_all.append(wsplit)

wr_t, wp_t = torch.cat(w_reward_all), torch.cat(w_psteps_all)
wb_t, wyd_t = torch.cat(w_births_all), torch.cat(w_ydeaths_all)
wch_t, wgv_t = torch.cat(w_chances_all), torch.cat(w_gave_all)
wnc_t, wgnc_t = torch.cat(w_nochild_all), torch.cat(w_gnochild_all)
wsplit_t = torch.cat(w_split_all)
total_worlds = repeats * len(maps.MAPS) * 4
groups_left = [(arm_groups_left[k] / arm_groups[k].clamp(min=1)).item() for k in range(3)]
people = [(arm_people_sum[k] / arm_groups[k].clamp(min=1)).item() for k in range(3)]
print(f"\n========== {label}: {steps} steps x {repeats} repeats ({total_worlds} worlds, lifespan {lifespan:g}y), groups per arm {[int(x) for x in arm_groups.tolist()]}")
for k, name in enumerate(ARMS):
    print(f"  {name:12s} reward per person-step {reward_sum[k] / person_steps[k].clamp(min=1):.4f} (world {world_se(wr_t[:, k], wp_t[:, k])})"
          f"  person-steps {int(person_steps[k])}  births {int(births[k])}  deaths under 5 per birth {young_deaths[k] / births[k].clamp(min=1):.2f} (world {world_se(wyd_t[:, k], wb_t[:, k])})"
          f"  grown hunger deaths per 1000 grown steps {1000 * hunger_deaths_grown[k] / grown_steps[k].clamp(min=1):.2f}"
          f"  children's mean least food {child_fed[k] / child_steps[k].clamp(min=1):.3f}"
          f"  groups still there {groups_left[k]:.0%}  people per group {people[k]:.1f}")
for k, name in enumerate(ARMS):
    print(f"  {name:12s} chances to give (food, hungry child near) {int(chances[k])}, given {gave[k] / chances[k].clamp(min=1):.1%} (world {world_se(wgv_t[:, k], wch_t[:, k], pct=True)});"
          f"  carrying food, no hungry child near {int(fed_no_child[k])}, given {gave_no_child[k] / fed_no_child[k].clamp(min=1):.1%} (world {world_se(wgnc_t[:, k], wnc_t[:, k], pct=True)})")
tot_split = wsplit_t.sum(0)
split_names = ("own hungry child", "only other child", "no hungry child")
print("  split by hungry child (grown with food, as trained):")
for gi, sname in enumerate(split_names):
    all_c, all_g = tot_split[gi, :, 0].sum(), tot_split[gi, :, 1].sum()
    fed_c, fed_g = tot_split[gi, 0, 0], tot_split[gi, 0, 1]
    low_c, low_g = tot_split[gi, 1, 0], tot_split[gi, 1, 1]
    w_all = wsplit_t[:, gi].sum(1)
    print(f"    {sname:17s} all {all_g / all_c.clamp(min=1):.1%} ({int(all_c)}, world {world_se(w_all[:, 1], w_all[:, 0], pct=True)})"
          f" | not starving {fed_g / fed_c.clamp(min=1):.1%} ({int(fed_c)}, world {world_se(wsplit_t[:, gi, 0, 1], wsplit_t[:, gi, 0, 0], pct=True)})"
          f" | starving {low_g / low_c.clamp(min=1):.1%} ({int(low_c)}, world {world_se(wsplit_t[:, gi, 1, 1], wsplit_t[:, gi, 1, 0], pct=True)})")
