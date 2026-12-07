"""Isolated homogeneous-world 250-year 3-arm causal evaluation (SUTVA control).

Matches experiments/why_no_give.py in maps (list(maps.MAPS), all 20 in exact order),
copies (4), repeats (5 -> 400 worlds/arm), seeds (seed = 7 + rep), steps (4000),
lifespan (30), restart default (True, with --no-restart optional), and per-world
person-step reward accumulation (alive_before mask, excluding info['ended'] on
birth/death counts). The ONLY difference is that each arm -- as_trained (0),
always_give (1), and never_give (2) -- runs in its own separate worlds so all 7
groups inside a world share the same treatment, removing inter-group competition.

Usage (GPU recommended):
    python experiments/eval_homogeneous_3arm.py results/era_diag/t4_instinct_s1_direct_y100.pt \
        --steps 4000 --repeats 5 --copies 4 --lifespan 30 \
        --out results/era_diag/homog_3arm_A1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.distributions import Categorical

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, decide
from tensorworld.eraworld import (
    ADULT,
    NUM_CELL_CHANNELS,
    NUM_GROUPS,
    NUM_ITEMS,
    YEAR,
    EraWorld,
)
from tensorworld.heritable import bind, checkpoint_path, load_pool
from tensorworld.techtree import TECHS

GIVE = 16
ARMS = ("as_trained", "always_give", "never_give")


def option(name: str, default):
    if name in sys.argv:
        return type(default)(sys.argv[sys.argv.index(name) + 1])
    return default


def main() -> None:
    flag_vals = {
        sys.argv[i + 1]
        for i, a in enumerate(sys.argv[:-1])
        if a in ("--steps", "--repeats", "--copies", "--lifespan", "--device", "--out")
    }
    label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in flag_vals][0]
    steps = option("--steps", 4000)
    repeats = option("--repeats", 5)
    copies = option("--copies", 4)
    lifespan = option("--lifespan", 30)
    restart = "--no-restart" not in sys.argv  # True matches why_no_give.py default
    critic_team = "--critic-team" in sys.argv
    device = torch.device(option("--device", "cuda" if torch.cuda.is_available() else "cpu"))
    out_path = option("--out", f"results/era_diag/homog_3arm_{Path(label).stem}.json")

    cfg = EraConfig()
    weights = checkpoint_path(label)
    state = torch.load(weights, map_location=device, weights_only=False)
    if "policy" in state:
        state = state["policy"]

    map_names = list(maps.MAPS)
    n_maps = len(map_names)
    probe = EraWorld(map_names[:1], 1, device=device, seed=0, critic_team=critic_team, lifespan=lifespan)
    probe.living_only = True
    policy = Policy(
        probe.observe().shape[1],
        probe.ACTIONS,
        recurrent=False,
        writes=False,
        hidden=cfg.hidden,
        critic_hidden=cfg.critic_hidden,
        window=(probe.k, NUM_CELL_CHANNELS),
        topics=len(TECHS),
        items=NUM_ITEMS,
        critic_extra=probe.critic_columns,
        **heads_of(state),
    ).to(device)
    policy.load_state_dict(state)
    load_pool(policy, weights, device)
    policy.allowed = torch.zeros(probe.ACTIONS, dtype=torch.bool, device=device)
    policy.allowed[list(INSTINCT_ACTIONS)] = True
    policy.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], dtype=torch.bool, device=device)
    policy.eval()

    summary = {
        "label": label,
        "steps": steps,
        "repeats": repeats,
        "copies": copies,
        "lifespan": lifespan,
        "restart": restart,
        "seeds": [7 + r for r in range(repeats)],
        "maps": map_names,
        "worlds_per_arm": n_maps * copies * repeats,
        "arms": {},
    }

    for arm_idx, arm_name in enumerate(ARMS):
        wr_all, wps_all, wb_all, wyd_all = [], [], [], []
        ever_ended_all, term_alive_all, term_pop_all, map_idx_all = [], [], [], []
        for rep in range(repeats):
            if hasattr(policy, "lineages"):
                policy.lineages.clear()
            # Exact seed / map / restart parity with experiments/why_no_give.py line 75
            env = EraWorld(
                map_names, copies, device=device, seed=7 + rep,
                critic_team=critic_team, restart=restart, lifespan=lifespan,
            )
            env.living_only = True
            wr_sum = torch.zeros(env.W, device=device, dtype=torch.double)
            wp_steps = torch.zeros(env.W, device=device, dtype=torch.double)
            wb = torch.zeros(env.W, device=device, dtype=torch.double)
            wyd = torch.zeros(env.W, device=device, dtype=torch.double)
            ever_ended = torch.zeros(env.W, device=device, dtype=torch.bool)
            obs = env.observe()
            with torch.no_grad():
                for _ in range(steps):
                    w, slot = env.alive.nonzero(as_tuple=True)
                    if len(w) == 0:
                        break
                    bind(policy, env)
                    move, topic, item, *_ = decide(policy, env, obs, None)
                    if arm_idx == 1:  # always give when carrying food & adjacent to hungry child
                        chance = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0) & env.child_in_need()[w, slot]
                        move = torch.where(chance, torch.full_like(move, GIVE), move)
                    elif arm_idx == 2:  # never give (redraw without GIVE, identical to why_no_give.py)
                        redraw = move == GIVE
                        if redraw.any():
                            logits = policy(obs.unsqueeze(0), None)[0][0]
                            masked = logits[redraw].masked_fill(
                                torch.arange(env.ACTIONS, device=device) == GIVE, -1e8
                            )
                            move[redraw] = Categorical(logits=masked).sample()
                            topic[redraw], item[redraw] = -1, -1
                    act = torch.zeros(env.N, dtype=torch.long, device=device)
                    tp = torch.full((env.N,), -1, dtype=torch.long, device=device)
                    it = torch.full((env.N,), -1, dtype=torch.long, device=device)
                    idx = w * env.A + slot
                    act[idx], tp[idx], it[idx] = move, topic, item
                    age_before = env.age.clone()
                    alive_before = env.alive.clone()
                    obs, rew, info = env.step(act, tp, it)
                    rew = rew.view(env.W, env.A).double()
                    ever_ended |= info["ended"]
                    kept = ~info["ended"].unsqueeze(1)
                    dead = info["done"].view(env.W, env.A) & kept
                    born = env.alive & ~alive_before & kept & (env.age <= 1)
                    wr_sum += (rew * alive_before.double()).sum(1)
                    wp_steps += alive_before.double().sum(1)
                    wb += born.double().sum(1)
                    wyd += (dead & (age_before < 5 * YEAR)).double().sum(1)

            wr_all.append(wr_sum.cpu())
            wps_all.append(wp_steps.cpu())
            wb_all.append(wb.cpu())
            wyd_all.append(wyd.cpu())
            ever_ended_all.append(ever_ended.cpu())
            term_alive_all.append(env.alive.any(1).cpu())
            term_pop_all.append(env.alive.double().sum(1).cpu())
            map_idx_all.append(torch.arange(n_maps).repeat_interleave(copies))

        wr_cat = torch.cat(wr_all)
        wps_cat = torch.cat(wps_all)
        wb_cat = torch.cat(wb_all)
        wyd_cat = torch.cat(wyd_all)
        ee_cat = torch.cat(ever_ended_all)
        ta_cat = torch.cat(term_alive_all)
        tp_cat = torch.cat(term_pop_all)
        mp_cat = torch.cat(map_idx_all)

        valid = wps_cat > 0
        w_vals = wr_cat[valid] / wps_cat[valid]
        w_maps = mp_cat[valid]
        map_means = torch.tensor([w_vals[w_maps == m].mean().item() for m in range(n_maps)])
        vb = wb_cat > 0
        u5_world = (wyd_cat[vb] / wb_cat[vb]) if vb.any() else torch.zeros(1)
        unrestarted_surv = ~ee_cat
        surv_mask = ta_cat if not restart else unrestarted_surv

        summary["arms"][arm_name] = {
            "pooled_reward_per_pstep": round(float(wr_cat.sum() / wps_cat.sum().clamp(min=1.0)), 4),
            "world_reward_mean": round(float(w_vals.mean()), 4),
            "world_reward_se": round(float(w_vals.std(unbiased=True) / (len(w_vals) ** 0.5)), 4),
            "valid_worlds": int(valid.sum()),
            "map_reward_mean": round(float(map_means.mean()), 4),
            "map_reward_se": round(float(map_means.std(unbiased=True) / (n_maps ** 0.5)), 4),
            "under5_mort_pooled": round(float(wyd_cat.sum() / wb_cat.sum().clamp(min=1.0)), 4),
            "under5_mort_world_mean": round(float(u5_world.mean()), 4),
            "unrestarted_survival_250y": round(float(unrestarted_surv.double().mean()), 4),
            "terminal_pop_unrestarted_mean": round(float(tp_cat[surv_mask].mean()) if surv_mask.any() else 0.0, 2),
            "terminal_pop_all_mean": round(float(tp_cat.mean()), 2),
            "person_steps_total": int(wps_cat.sum().item()),
            "births_total": int(wb_cat.sum().item()),
        }
        print(f"[{arm_name:11s}]", summary["arms"][arm_name], flush=True)

    r_tr = summary["arms"]["as_trained"]["world_reward_mean"]
    r_al = summary["arms"]["always_give"]["world_reward_mean"]
    r_nv = summary["arms"]["never_give"]["world_reward_mean"]
    m_tr = summary["arms"]["as_trained"]["map_reward_mean"]
    m_al = summary["arms"]["always_give"]["map_reward_mean"]
    m_nv = summary["arms"]["never_give"]["map_reward_mean"]
    summary["ratios"] = {
        "world_always_over_trained": round(r_al / max(r_tr, 1e-9), 4),
        "world_trained_minus_never": round(r_tr - r_nv, 4),
        "map_always_over_trained": round(m_al / max(m_tr, 1e-9), 4),
        "map_trained_minus_never": round(m_tr - m_nv, 4),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
