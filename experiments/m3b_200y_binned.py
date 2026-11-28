"""
M3b continuous 100y->200y horizon-binning check:
After 100y warmup under baseline (w_cue=0), evaluates weights [0,0,1,2,3,5,10] continuously
over four 25y bins (100-125, 125-150, 150-175, 175-200) without world resets between bins.
"""
import json
import os
import sys
import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")

from tensorworld import maps
from tensorworld.agent import PLANT_CUES, SPLIT_CUES, Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig
from tensorworld.eraworld import ADULT, LIFE_YEARS, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, YEAR, EraWorld
from tensorworld.evolution import actor_names, batched_actor, member_of_groups, run_members
from tensorworld.heritable import checkpoint_path
from tensorworld.techtree import TECHS

GIVE = 16


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in (
        "--warmup-years", "--years", "--bin-years", "--copies", "--repeats", "--weights", "--chunk", "--device", "--out-json"
    )}
    label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
    warmup_years = option("--warmup-years", 100)
    years = option("--years", 100)
    bin_years = option("--bin-years", 25)
    assert years % bin_years == 0
    n_bins = years // bin_years
    copies = option("--copies", 32)
    repeats = option("--repeats", 3)
    chunk = option("--chunk", 1)
    device = torch.device(option("--device", "cuda"))
    weights = [float(v) for v in option("--weights", "0,0,1,2,3,5,10").split(",")]
    out_json = option("--out-json", f"results/era_diag/m3b_200y_{label}.json")

    cfg = EraConfig()
    env = EraWorld(list(maps.MAPS), copies, device=device, seed=11, restart=False, lifespan=float(LIFE_YEARS[0]))
    env.living_only = True
    state = torch.load(checkpoint_path(label), map_location=device)
    heads = heads_of(state)
    D = env.observe().shape[1]
    if not heads["cue"]:
        weight = state.get("direct_head.weight", torch.zeros(env.ACTIONS, D, device=device))
        state["direct_head.weight"] = torch.cat([weight, torch.zeros(env.ACTIONS, 1, device=device)], dim=1)
        state.setdefault("direct_head.bias", torch.zeros(env.ACTIONS, device=device))
        heads = dict(heads, direct=True, cue=True)
    policy = Policy(
        D, env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
        window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, **heads
    ).to(device)
    policy.load_state_dict(state)
    allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
    allowed[list(INSTINCT_ACTIONS)] = True
    allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)

    members = len(weights)
    params = dict(policy.named_parameters())
    stacked = {name: params[name].detach().unsqueeze(0).repeat(members, *[1] * params[name].dim()) for name in actor_names(policy)}
    cue_col = -1 - (SPLIT_CUES if heads.get("split_cues") else 0) - (PLANT_CUES if heads.get("plant") else 0) - (1 if heads.get("starving") else 0) - int(heads.get("distractors", 0))
    stacked["direct_head.weight"][:, GIVE, cue_col] = torch.tensor(weights, device=device)
    act_all = batched_actor(policy)
    base_stacked = {name: v[:1] for name, v in stacked.items()}

    num_maps = len(maps.MAPS)
    pooled_bins = [[[] for _ in range(members)] for _ in range(n_bins)]
    pooled_total = [[] for _ in range(members)]
    map_bins = torch.zeros(n_bins, members, repeats, num_maps, device=device)
    map_total = torch.zeros(members, repeats, num_maps, device=device)
    counts_bins = torch.zeros(n_bins, 4, members, device=device)

    print(f"{label}: 100->{warmup_years+years}y binned ({n_bins}x{bin_years}y) after {warmup_years}y warmup, {env.W} worlds, {repeats} runs", flush=True)
    for run in range(repeats):
        torch.manual_seed(run)
        env.reset_worlds(torch.ones(env.W, dtype=torch.bool, device=device))
        if warmup_years > 0:
            warm_follows = torch.zeros(env.W, NUM_GROUPS, dtype=torch.long, device=device)
            with torch.no_grad():
                run_members(env, act_all, base_stacked, warm_follows, 1, warmup_years * YEAR, allowed, allowed_topics, chunk=0)
        follows = member_of_groups(env.W, members, torch.Generator(device=device).manual_seed(1000 + run), device)
        run_sum = torch.zeros(env.W, NUM_GROUPS, device=device)
        for bi in range(n_bins):
            def watch(w, slot, move, b_idx=bi):
                who = follows[w, env.group[w, slot]]
                food = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0)
                near = env.child_in_need()[w, slot]
                gave = move == GIVE
                for row, mask in enumerate((food & near, food & near & gave, food & ~near, food & ~near & gave)):
                    counts_bins[b_idx, row].index_add_(0, who, mask.float())

            with torch.no_grad():
                bin_raw = run_members(env, act_all, stacked, follows, members, bin_years * YEAR, allowed, allowed_topics, watch, chunk=chunk)
            run_sum += bin_raw
            per_group = bin_raw / (bin_years * YEAR)
            for m in range(members):
                mask_m = follows == m
                pooled_bins[bi][m].append(per_group[mask_m])
                for map_i in range(num_maps):
                    sel = mask_m & (env.source == map_i).unsqueeze(1)
                    map_bins[bi, m, run, map_i] = per_group[sel].mean()
        tot_per_group = run_sum / (years * YEAR)
        for m in range(members):
            mask_m = follows == m
            pooled_total[m].append(tot_per_group[mask_m])
            for map_i in range(num_maps):
                sel = mask_m & (env.source == map_i).unsqueeze(1)
                map_total[m, run, map_i] = tot_per_group[sel].mean()
        print(f"  run {run+1}/{repeats} done", flush=True)

    summary = {"label": label, "warmup_years": warmup_years, "bin_years": bin_years, "weights": weights, "bins": {}, "total": []}

    def summarize(title, pooled_list, map_tensor, counts_tensor):
        print(f"\n== {title} ==")
        base = torch.cat(pooled_list[0])
        map_base = map_tensor[0].mean(0)
        rows_out = []
        for m in range(members):
            mine = torch.cat(pooled_list[m])
            se = mine.std() / len(mine) ** 0.5
            diff_se = (mine.var() / len(mine) + base.var() / len(base)) ** 0.5
            map_diff = map_tensor[m].mean(0) - map_base
            map_se = map_diff.std(unbiased=True) / (num_maps ** 0.5)
            pct = 100.0 * (mine.mean() - base.mean()) / base.mean().clamp(min=1e-8)
            gh = (counts_tensor[1, m] / counts_tensor[0, m].clamp(min=1)).item()
            gn = (counts_tensor[3, m] / counts_tensor[2, m].clamp(min=1)).item()
            print(f"  w={weights[m]:4g}  {mine.mean():.4f}±{se:.4f}  {mine.mean()-base.mean():+.4f} ({(mine.mean()-base.mean())/diff_se:+.1f} s.e., {pct:+.1f}%, map {map_diff.mean():+.4f}±{map_se:.4f} [{map_diff.mean()/map_se.clamp(min=1e-8):+.1f} m.s.e.])  give={gh:.1%}/{gn:.1%}")
            rows_out.append({
                "w": weights[m], "mean": float(mine.mean()), "se": float(se),
                "diff": float(mine.mean() - base.mean()), "pct": float(pct),
                "map_diff": float(map_diff.mean()), "map_se": float(map_se),
                "map_t": float(map_diff.mean() / map_se.clamp(min=1e-8)),
                "give_hungry": gh, "give_no": gn,
            })
        return rows_out

    for bi in range(n_bins):
        lo = warmup_years + bi * bin_years
        hi = lo + bin_years
        bname = f"{lo}-{hi}y"
        summary["bins"][bname] = summarize(bname, pooled_bins[bi], map_bins[bi], counts_bins[bi])
    summary["total"] = summarize(f"{warmup_years}-{warmup_years+years}y total", pooled_total, map_total, counts_bins.sum(0))

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
