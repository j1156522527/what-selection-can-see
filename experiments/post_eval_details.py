"""
Post-evaluation mechanistic & statistical extractor on finished checkpoints:
1. Pass A (400 worlds = 20 maps x 20 copies, 4000 steps, as trained):
   - 2x2 (hungry_teammate_near x child_teammate_near) attempt / effective / no-op table
   - give recipient age distribution (0-5y, 5-10y, 10-14y, 14+y)
   - immediate step-level _give delta-reward vs total step reward
2. Pass B (400 worlds, 4000 steps, 3-arm random assignment):
   - World-level (400w) AND 20-map-clustered (20m) SEs for reward, give rates, targeting ratio
"""
import json
import os
import sys
import time
import torch
from torch.distributions import Categorical

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

from tensorworld import maps
from tensorworld.agent import Policy, heads_of, teammate_near_cues
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, decide
from tensorworld.eraworld import ADULT, GROUP_SIZE, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, START, STAPLE, PROTEIN, YEAR, EraWorld
from tensorworld.heritable import bind, checkpoint_path, load_pool
from tensorworld.techtree import TECHS

GIVE = 16


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def se_over_maps(num: torch.Tensor, den: torch.Tensor, source: torch.Tensor, num_maps: int = 20):
    m_num = torch.zeros(num_maps, device=num.device).scatter_add_(0, source, num.float())
    m_den = torch.zeros(num_maps, device=num.device).scatter_add_(0, source, den.float())
    valid = m_den > 0
    vals = m_num[valid] / m_den[valid]
    n = int(valid.sum())
    mean_unweighted = float(vals.mean())
    se = float(vals.std(unbiased=True) / (n ** 0.5)) if n > 1 else 0.0
    pooled = float(m_num.sum() / m_den.sum().clamp(min=1))
    return {"pooled": pooled, "map_mean": mean_unweighted, "map_se": se, "n_maps": n}


def load_policy(label: str, device):
    cfg = EraConfig()
    probe = EraWorld(list(maps.MAPS)[:1], 1, device=device, seed=0)
    weights = checkpoint_path(label)
    state = torch.load(weights, map_location=device)
    policy = Policy(
        probe.observe().shape[1], probe.ACTIONS, recurrent=False, writes=False,
        hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
        window=(probe.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS,
        critic_extra=probe.critic_columns, **heads_of(state)
    ).to(device)
    policy.load_state_dict(state)
    load_pool(policy, weights, device)
    policy.allowed = torch.zeros(probe.ACTIONS, dtype=torch.bool, device=device)
    policy.allowed[list(INSTINCT_ACTIONS)] = True
    policy.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)
    return policy


def run_pass_a(label: str, policy, steps: int, copies: int, device):
    env = EraWorld(list(maps.MAPS), copies, device=device, seed=7)
    env.living_only = True
    window = (env.k, NUM_CELL_CHANNELS)
    # 2x2: (hungry_near in {0,1}, child_near in {0,1}) -> [grown_with_food_steps, attempted_give, effective_give]
    tab = torch.zeros(2, 2, 3, dtype=torch.double, device=device)
    age_bins = torch.zeros(4, dtype=torch.double, device=device)  # <5, 5-10, 10-14, >=14
    recip_hungry = 0.0
    recip_total = 0.0
    imm_team_delta_sum = 0.0
    total_reward_sum = 0.0
    total_psteps = 0.0

    # Wrap _give to observe exact recipients & immediate same-step team reward delta!
    orig_give = env._give

    def tracked_give(act):
        nonlocal imm_team_delta_sum, recip_hungry, recip_total
        # snapshot body before give
        alive = env.alive
        fed_before = env.body.prod(2).sqrt() * alive
        body_before = env.body.clone()
        orig_give(act)
        fed_after = env.body.prod(2).sqrt() * alive
        # recipient gained food where body increased!
        gained = (env.body - body_before).sum(2) > 1e-6
        if gained.any():
            rw, rs = gained.nonzero(as_tuple=True)
            ages_y = env.age[rw, rs] / YEAR
            age_bins[0] += float((ages_y < 5).sum())
            age_bins[1] += float(((ages_y >= 5) & (ages_y < 10)).sum())
            age_bins[2] += float(((ages_y >= 10) & (ages_y < 14)).sum())
            age_bins[3] += float((ages_y >= 14).sum())
            h_before = body_before[rw, rs].min(1).values < 0.6
            recip_hungry += float(h_before.sum())
            recip_total += float(len(rw))
        # immediate change in total step reward sum over living group members:
        # group reward sum before/after:
        team_diff = (fed_after - fed_before)
        # sum per group
        g_diff = torch.zeros(env.W, NUM_GROUPS, device=device).scatter_add_(1, env.group, team_diff)
        # each living member gets team / START, so immediate same-step Δ(person-step reward sum) = g_diff[w,g]*heads_alive/START
        heads_g = torch.zeros(env.W, NUM_GROUPS, device=device).scatter_add_(1, env.group, alive.float())
        imm_team_delta_sum += float((g_diff * heads_g / START).sum())

    env._give = tracked_give

    if hasattr(policy, "lineages"):
        policy.lineages.clear()
    obs = env.observe()
    with torch.no_grad():
        for _ in range(steps):
            w, slot = env.alive.nonzero(as_tuple=True)
            bind(policy, env)
            move, topic, item, *_ = decide(policy, env, obs, None)
            grown_food = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0)
            tm = teammate_near_cues(obs[:, :env.observe().shape[1] - env.critic_columns], window) if env.critic_columns else teammate_near_cues(obs, window)
            hn = tm[:, 0] > 0.5
            cn = tm[:, 1] > 0.5
            gave = move == GIVE
            act = torch.zeros(env.N, dtype=torch.long, device=device)
            tp = torch.full((env.N,), -1, device=device)
            it = torch.full((env.N,), -1, device=device)
            idx = w * env.A + slot
            act[idx], tp[idx], it[idx] = move, topic, item
            obs, reward, _ = env.step(act, tp, it)
            total_reward_sum += float(reward.sum())
            total_psteps += float(len(w))
            eff = env.did[w, slot]
            for h_i, h_mask in enumerate((~hn, hn)):
                for c_i, c_mask in enumerate((~cn, cn)):
                    m = grown_food & h_mask & c_mask
                    tab[h_i, c_i, 0] += float(m.sum())
                    tab[h_i, c_i, 1] += float((m & gave).sum())
                    tab[h_i, c_i, 2] += float((m & gave & eff).sum())

    cells = {}
    for h_i in (0, 1):
        for c_i in (0, 1):
            n, att, eff_n = [float(tab[h_i, c_i, k]) for k in range(3)]
            cells[f"h{h_i}_c{c_i}"] = {
                "steps": int(n), "attempted": int(att), "effective": int(eff_n),
                "attempt_rate": att / max(n, 1.0),
                "effective_rate": eff_n / max(n, 1.0),
                "noop_share_of_attempts": (att - eff_n) / max(att, 1.0),
            }
    ages_tot = float(age_bins.sum())
    return {
        "table_2x2": cells,
        "recipient_ages": {
            "total_transfers": int(ages_tot),
            "lt5y": float(age_bins[0] / max(ages_tot, 1.0)),
            "5_10y": float(age_bins[1] / max(ages_tot, 1.0)),
            "10_14y": float(age_bins[2] / max(ages_tot, 1.0)),
            "adult_14plus": float(age_bins[3] / max(ages_tot, 1.0)),
            "hungry_lt06_share": recip_hungry / max(recip_total, 1.0),
        },
        "immediate_reward": {
            "total_psteps": int(total_psteps),
            "mean_reward_per_pstep": total_reward_sum / max(total_psteps, 1.0),
            "imm_give_delta_per_pstep": imm_team_delta_sum / max(total_psteps, 1.0),
            "imm_give_delta_per_transfer": imm_team_delta_sum / max(ages_tot, 1.0),
        },
    }


def run_pass_b_clustered(policy, steps: int, copies: int, device):
    if hasattr(policy, "lineages"):
        policy.lineages.clear()
    env = EraWorld(list(maps.MAPS), copies, device=device, seed=7)
    env.living_only = True
    gen = torch.Generator(device=device).manual_seed(3)
    arm = torch.randint(0, 3, (env.W, NUM_GROUPS), generator=gen, device=device)
    slot_arm = arm.repeat_interleave(GROUP_SIZE, dim=1)
    wr = torch.zeros(env.W, 3, device=device)
    wp = torch.zeros(env.W, 3, device=device)
    wch = torch.zeros(env.W, 3, device=device)
    wgv = torch.zeros(env.W, 3, device=device)
    wnc = torch.zeros(env.W, 3, device=device)
    wgnc = torch.zeros(env.W, 3, device=device)
    obs = env.observe()
    with torch.no_grad():
        for _ in range(steps):
            w, slot = env.alive.nonzero(as_tuple=True)
            a = slot_arm[w, slot]
            bind(policy, env)
            move, topic, item, *_ = decide(policy, env, obs, None)
            logits = policy(obs.unsqueeze(0), None)[0][0]
            grown = env.age[w, slot] >= ADULT
            packed = env.pack[w, slot].sum(1) > 0
            cneed = env.child_in_need()[w, slot]
            chance = grown & packed & cneed
            always = chance & (a == 1)
            move = torch.where(always, torch.full_like(move, GIVE), move)
            redraw = (a == 2) & (move == GIVE)
            if redraw.any():
                other = Categorical(logits=logits[redraw].masked_fill(torch.arange(env.ACTIONS, device=device) == GIVE, -1e8)).sample()
                move[redraw] = other
                topic[redraw], item[redraw] = -1, -1
            for k in (0,):
                mine = a == k
                cm = chance & mine
                ncm = grown & packed & ~cneed & mine
                wch[:, k].index_add_(0, w, cm.float())
                wgv[:, k].index_add_(0, w, (cm & (move == GIVE)).float())
                wnc[:, k].index_add_(0, w, ncm.float())
                wgnc[:, k].index_add_(0, w, (ncm & (move == GIVE)).float())
            act = torch.zeros(env.N, dtype=torch.long, device=device)
            tp = torch.full((env.N,), -1, device=device)
            it = torch.full((env.N,), -1, device=device)
            idx = w * env.A + slot
            act[idx], tp[idx], it[idx] = move, topic, item
            alive_before = env.alive.clone()
            obs, reward, _ = env.step(act, tp, it)
            reward = reward.view(env.W, env.A)
            for k in range(3):
                mine = alive_before & (slot_arm == k)
                wr[:, k] += (reward * mine).sum(1)
                wp[:, k] += mine.sum(1).float()
    src = env.source
    # per-map targeting ratio & reward diff
    m_tr = torch.zeros(20, device=device).scatter_add_(0, src, wr[:, 0]) / torch.zeros(20, device=device).scatter_add_(0, src, wp[:, 0]).clamp(min=1)
    m_nv = torch.zeros(20, device=device).scatter_add_(0, src, wr[:, 2]) / torch.zeros(20, device=device).scatter_add_(0, src, wp[:, 2]).clamp(min=1)
    m_diff = m_tr - m_nv
    return {
        "as_trained_rew": se_over_maps(wr[:, 0], wp[:, 0], src),
        "always_rew": se_over_maps(wr[:, 1], wp[:, 1], src),
        "never_rew": se_over_maps(wr[:, 2], wp[:, 2], src),
        "trained_minus_never_map_mean": float(m_diff.mean()),
        "trained_minus_never_map_se": float(m_diff.std(unbiased=True) / (20 ** 0.5)),
        "give_hungry": se_over_maps(wgv[:, 0], wch[:, 0], src),
        "give_no_hungry": se_over_maps(wgnc[:, 0], wnc[:, 0], src),
    }


def main():
    values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--steps", "--copies", "--device", "--out-json")}
    label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
    steps = option("--steps", 4000)
    copies = option("--copies", 20)
    device = torch.device(option("--device", "cuda"))
    out_json = option("--out-json", f"results/era_diag/post_eval_{label}.json")

    t0 = time.time()
    policy = load_policy(label, device)
    pa = run_pass_a(label, policy, steps, copies, device)
    pb = run_pass_b_clustered(policy, steps, copies, device)
    out = {"label": label, "steps": steps, "worlds": len(maps.MAPS) * copies, "pass_a": pa, "pass_b_20map": pb, "sec": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"=== {label} ({out['sec']}s) ===", flush=True)
    print("  2x2:", {k: (round(v['attempt_rate']*100, 1), round(v['effective_rate']*100, 1), round(v['noop_share_of_attempts']*100, 1)) for k, v in pa["table_2x2"].items()})
    print("  recip_ages:", pa["recipient_ages"])
    print("  imm_reward:", pa["immediate_reward"])
    print("  20m clustered:", {
        "tr_rew": (round(pb["as_trained_rew"]["map_mean"], 3), round(pb["as_trained_rew"]["map_se"], 3)),
        "nv_rew": (round(pb["never_rew"]["map_mean"], 3), round(pb["never_rew"]["map_se"], 3)),
        "diff": (round(pb["trained_minus_never_map_mean"], 3), round(pb["trained_minus_never_map_se"], 3)),
        "give_h": (round(pb["give_hungry"]["pooled"]*100, 1), round(pb["give_hungry"]["map_se"]*100, 1)),
        "give_n": (round(pb["give_no_hungry"]["pooled"]*100, 1), round(pb["give_no_hungry"]["map_se"]*100, 1)),
    })


if __name__ == "__main__":
    main()
