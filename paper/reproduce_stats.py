"""Recompute the paper's headline statistics.

[1], [2] and [5] are computed directly from the raw logs and JSON files in results/.
[3] and [4] start from per-lineage values transcribed from the paper's tables (each was
checked against the logs and checkpoints); the tests themselves are computed here.
"""
from itertools import product
import json
import math
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ERA = ROOT / "results/era_diag"
VC = ROOT / "results/colab/v2_ctrl_l4/era_diag"


def parse_cue_c(stem: str, years: int):
    fp = ERA / f"cue_c_{stem}_y{years}.log"
    rows = []
    for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(\d+)\s+([-\d.]+)\s+±\s+([-\d.]+)\s+([+-][\d.]+)\s+\(([+-][\d.]+)\s+s\.e\.\)", line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
    w0 = rows[0][1]
    best = max(rows[2:], key=lambda r: r[3])  # peak by % gain, as in Table 3 (rows 0-1 are the two w=0 runs)
    return 100.0 * best[3] / w0, best[4], best[0]


def ols_interaction():
    surv = {
        "t4_instinct": 0.00, "t4_instinct_s1": 0.16, "t4_instinct_s2": 0.36,
        "t4_instinct_s3": 0.11, "t4_instinct_s4": 0.25,
        "t4_instinct_s0_direct_y100": 0.59, "t4_instinct_s1_direct_y100": 0.81,
        "t4_instinct_s2_direct_y100": 0.86, "t4_instinct_s3_direct_y100": 0.76,
        "t4_instinct_s4_direct_y100": 0.81,
    }
    X, y = [], []
    for st, s250 in surv.items():
        for yr in (25, 50, 100, 200):
            pct, _, _ = parse_cue_c(st, yr)
            ly = math.log(yr)
            X.append([1.0, ly, s250, ly * s250])
            y.append(pct)
    X = np.array(X); y = np.array(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    dof = len(y) - X.shape[1]
    cov = (ss_res / dof) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_inter = beta[3] / se[3]
    print(f"[1] 40-cell Landscape OLS (% gain ~ log(y) * surv250): R^2 = {r2:.4f}, interaction t = {t_inter:+.2f}")


def mature_compounding():
    bins = ["100-125y", "125-150y", "150-175y", "175-200y"]
    print("\n[2] Mature-ecology 100->200y four-bin compounding (w = 3):")
    mono = 0
    for k in range(5):
        obj = json.loads((VC / f"m3b_200y_t4_instinct_s{k}_direct_y100.json").read_text())
        vals = [[r for r in obj["bins"][b] if r["w"] == 3.0][0]["pct"] for b in bins]
        is_mono = all(vals[i] < vals[i + 1] for i in range(3))
        mono += int(is_mono)
        ratio = vals[-1] / vals[0]
        print(f"    A_{k}: " + " -> ".join(f"{v:+.1f}%" for v in vals) + f"  ({ratio:.2f}x, monotonic={is_mono})")
    print(f"    Monotonic chains: {mono}/5")


def pages_trend_and_paired_t():
    # Net cue log-odds increment w + delta_b at Generation 40 for (25y, 50y, 100y), lineages s0..s4
    # (Table 5; read from the t4_instinct_s{k}_two_y{25,50,100} checkpoints and .jsonl logs)
    net = np.array([
        [+0.593, +2.334, +2.536],
        [-0.656, +0.567, +4.391],
        [+0.802, +3.679, +4.190],
        [-1.524, +2.010, +3.476],
        [+0.167, +2.749, +2.487],
    ])
    ranks = np.argsort(np.argsort(net, axis=1), axis=1) + 1  # 1, 2, 3
    L_obs = int(np.sum(ranks * np.array([1, 2, 3])))
    perms = [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]
    ge = sum(1 for combo in product(perms, repeat=5) if sum(r[0] + 2 * r[1] + 3 * r[2] for r in combo) >= L_obs)
    p_exact = ge / (6 ** 5)
    diff = net[:, 2] - net[:, 0]
    t_val = diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff)))
    print(f"\n[3] Cross-horizon Page's trend test (25 < 50 < 100y): L = {L_obs}, exact one-sided p = {p_exact:.4f} ({ge}/{6**5})")
    print(f"    Paired 100y - 25y net increment: {diff.mean():+.2f}, t(4) = {t_val:.2f}")


def mann_whitney_holm():
    # Selectivity ratio (giving rate next to a hungry child / elsewhere), Tables 6 and 8.
    # U = n1*n2 = 25 exactly when every 100-year ES lineage is more selective than every control lineage.
    es_100y = [12.2, 9.0, 11.8, 8.1, 8.9]
    control_max = {  # most selective lineage in each 5-lineage control group
        "matched PPO (40M)": max([1.25, 1.05, 1.28, 0.89, 1.05]),
        "PPO + PopArt (40M)": max([1.27, 0.94, 1.24, 0.85, 1.09]),
        "cued full head": 1.00,
        "bias-only": 1.033,
        "zero-correlation sham cue": 1.030,
    }
    n1 = n2 = 5
    total = math.comb(n1 + n2, n1)
    print("\n[4] Exact one-sided Mann-Whitney U, 100-year ES (5) vs each control (5), on selectivity:")
    for name, cmax in control_max.items():
        u = n1 * n2 if min(es_100y) > cmax else None
        assert u == 25, f"{name}: groups overlap, U < 25; compute U from the per-lineage values"
        print(f"    vs {name:28s}: U = {u}, p = 1/{total} = {1 / total:.5f}")
    print(f"    Holm-Bonferroni over {len(control_max)} comparisons: smallest p_adj = {min(1.0, len(control_max) / total):.4f}")


def map_clustered_causal():
    print("\n[5] 20-map-clustered causal reward gain (trained - never) & recipient age (<5y / adult >=14y):")
    stems = [f"t4_instinct_s{k}_two_y100" for k in range(5)] + [
        "t4_instinct_s1_split_y100", "t4_instinct_s2_split_y100",
        "t4_instinct_s1_dist_y100", "t4_instinct_s2_dist_y100",
        "t4_instinct_s1_ppo_two_g9999", "t4_instinct_s4_ppo_two_g9999",
    ]
    for st in stems:
        obj = json.loads((VC / f"post_eval_{st}.json").read_text())
        pb = obj["pass_b_20map"]
        ages = obj["pass_a"]["recipient_ages"]
        m, se = pb["trained_minus_never_map_mean"], pb["trained_minus_never_map_se"]
        t = m / se if se > 0 else float("nan")
        print(f"    {st:32s}: delta={m:+.3f} +/- {se:.3f} (t={t:.2f}) | <5y={ages['lt5y']*100:4.1f}%  adult={ages['adult_14plus']*100:4.1f}%")


if __name__ == "__main__":
    ols_interaction()
    mature_compounding()
    pages_trend_and_paired_t()
    mann_whitney_holm()
    map_clustered_causal()
