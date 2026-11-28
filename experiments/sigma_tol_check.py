"""
Zero-training perturbation tolerance test (sigma_tol) for high-dim move_head+direct_head (d=23,783).
Tests P=64 (32 antithetic pairs) perturbations at sigma in {0, 0.02, 0.05, 0.1, 0.2, 0.5} over 100y.
"""
import json
import os
import sys
import time
import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig
from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, YEAR, EraWorld
from tensorworld.evolution import actor_names, batched_actor, member_of_groups, run_members
from tensorworld.heritable import checkpoint_path
from tensorworld.techtree import TECHS


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in (
        "--sigmas", "--years", "--copies", "--population", "--seed", "--chunk", "--device", "--out-json"
    )}
    label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
    sigmas = [float(s) for s in option("--sigmas", "0,0.02,0.05,0.1,0.2,0.5").split(",")]
    years = option("--years", 100)
    copies = option("--copies", 16)
    pop = option("--population", 64)
    seed = option("--seed", 1)
    chunk = option("--chunk", 16)
    device = torch.device(option("--device", "cuda"))
    out_json = option("--out-json", f"results/era_diag/sigma_tol_{label}.json")

    cfg = EraConfig()
    env = EraWorld(list(maps.MAPS), copies, device=device, seed=seed, restart=False)
    env.living_only = True
    state = torch.load(checkpoint_path(label), map_location=device)
    heads = heads_of(state)
    policy = Policy(
        env.observe().shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
        window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, **heads
    ).to(device)
    policy.load_state_dict(state)
    allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
    allowed[list(INSTINCT_ACTIONS)] = True
    allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)

    evolve_prefixes = ("move_head", "direct_head")
    params = dict(policy.named_parameters())
    evolve_names = [n for n in actor_names(policy) if n.startswith(evolve_prefixes)]
    fixed_names = [n for n in actor_names(policy) if not n.startswith(evolve_prefixes)]
    d_evolve = sum(params[n].numel() for n in evolve_names)
    theta = torch.cat([params[n].detach().flatten() for n in evolve_names])
    sizes = [params[n].numel() for n in evolve_names]
    shapes = [params[n].shape for n in evolve_names]
    act_all = batched_actor(policy)

    gen = torch.Generator(device=device).manual_seed(seed)
    half = pop // 2
    eps_half = torch.randn(half, d_evolve, generator=gen, device=device)
    eps = torch.cat([eps_half, -eps_half], dim=0)

    print(f"{label}: sigma_tol over {evolve_prefixes} (d={d_evolve}), years={years}, worlds={env.W}, pop={pop}", flush=True)
    rows = []
    base_mean = None
    for sigma in sigmas:
        t0 = time.time()
        torch.manual_seed(seed)
        env.reset_worlds(torch.ones(env.W, dtype=torch.bool, device=device))
        follows = member_of_groups(env.W, pop, torch.Generator(device=device).manual_seed(1000 + seed), device)
        stacked = {n: params[n].detach().unsqueeze(0).expand(pop, *params[n].shape) for n in fixed_names}
        pop_theta = theta.unsqueeze(0) + sigma * eps
        pos = 0
        for n, sz, sh in zip(evolve_names, sizes, shapes):
            stacked[n] = pop_theta[:, pos:pos + sz].reshape(pop, *sh)
            pos += sz
        with torch.no_grad():
            scores = run_members(env, act_all, stacked, follows, pop, years * YEAR, allowed, allowed_topics, chunk=chunk) / (years * YEAR)
        member_scores = torch.tensor([scores[follows == m].mean().item() for m in range(pop)])
        mean_fit = float(member_scores.mean())
        se_fit = float(member_scores.std(unbiased=True) / (pop ** 0.5))
        best_fit = float(member_scores.max())
        ppl = float(env.alive.sum(1).float().mean())
        alive_frac = float(env.alive.any(1).float().mean())
        if sigma == 0.0 or base_mean is None:
            base_mean = mean_fit if sigma == 0.0 else base_mean
        rel = (mean_fit / base_mean) if base_mean else None
        dt = time.time() - t0
        print(f"  sigma={sigma:5.2f}  sqrt(d)*sigma={sigma*(d_evolve**0.5):6.2f}  mean={mean_fit:.4f}±{se_fit:.4f}  best={best_fit:.4f}  people={ppl:5.1f}  worlds_alive={alive_frac:.0%}  rel={rel:.1%}  ({dt:.0f}s)", flush=True)
        rows.append({
            "sigma": sigma, "sigma_sqrt_d": sigma * (d_evolve ** 0.5),
            "mean": mean_fit, "se": se_fit, "best": best_fit,
            "people": ppl, "worlds_alive": alive_frac, "rel_vs_0": rel, "sec": round(dt, 1),
        })
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"label": label, "d_evolve": d_evolve, "years": years, "worlds": env.W, "rows": rows}, f, indent=2)
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
