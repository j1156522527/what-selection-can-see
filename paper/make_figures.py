"""Generate all 6 publication-grade figures for the manuscript directly from verified raw logs & JSONs.

Figure 1 (fig0_framework.png): Conceptual overview & diagnostic protocol (via make_framework_fig.py)
Figure 2 (fig1_horizon_and_compounding.png): Horizon landscape & mature-start compounding
Figure 3 (fig2_evolution_and_trajectories.png): Cross-horizon monotonicity & 80-gen trajectories
Figure 4 (fig3_ppo_vs_es_isolation.png): Matched-condition PPO vs. ES isolation
Figure 5 (fig4_scale_boundary_and_m6.png): Dimensionality-scale boundary & 2x2 context targeting
Figure 6 (fig5_demography_and_probes.png): 20-map causal gain, recipient age, & layer probes
"""
from pathlib import Path
import sys
import json
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_framework_fig import make_fig0

ROOT = Path(__file__).resolve().parents[1]  # repository root
ERA = ROOT / "results/era_diag"
COLAB = ROOT / "results/colab"
KAGGLE = ROOT / "results/kaggle"
OUT = Path(__file__).resolve().parent / "latex/figures"  # where main.tex looks for them
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "es": "#1b6ca8",
    "es_dark": "#0f436b",
    "ppo": "#d1495b",
    "ppo_alt": "#edae49",
    "null": "#7a8288",
    "green": "#2a9d8f",
    "purple": "#7b2cbf",
    "orange": "#e76f51",
}


def parse_cue_c(stem: str, years: int):
    fp = ERA / f"cue_c_{stem}_y{years}.log"
    rows = []
    for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(\d+)\s+([-\d.]+)\s+±\s+([-\d.]+)\s+([+-][\d.]+)\s+\(([+-][\d.]+)\s+s\.e\.\)", line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
    w0 = rows[0][1]
    best = max(rows[2:], key=lambda r: r[3])  # peak by % gain, matching reproduce_stats.py and Table 3
    return 100.0 * best[3] / w0, best[4], best[0]


def load_jsonl_w(path: Path):
    gens, ws, bs = [], [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        w = r.get("weights", {})
        if "direct_head.weight[16][-1]" in w:
            gens.append(r["generation"])
            ws.append(w["direct_head.weight[16][-1]"])
            bs.append(w["direct_head.bias[16]"])
    return np.array(gens), np.array(ws), np.array(bs)


# =============================================================================
# FIGURE 1: Horizon Landscape (Exp C) & Mature-Start Compounding (M3b 200y)
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.7), gridspec_kw={"wspace": 0.28})
    horizons = np.array([25, 50, 100, 200])
    gens_lbl = ["25y\n(~1.4 gen)", "50y\n(~2.8 gen)", "100y\n(~5.7 gen)", "200y\n(~11.4 gen)"]
    x_pos = np.arange(len(horizons))

    a_stems = ["t4_instinct_s0_direct_y100", "t4_instinct_s1_direct_y100", "t4_instinct_s2_direct_y100",
               "t4_instinct_s3_direct_y100", "t4_instinct_s4_direct_y100"]
    p_stems = ["t4_instinct", "t4_instinct_s1", "t4_instinct_s2", "t4_instinct_s3", "t4_instinct_s4"]

    a_mat = np.zeros((5, 4))
    p_mat = np.zeros((5, 4))
    for i, st in enumerate(a_stems):
        for j, y in enumerate(horizons):
            a_mat[i, j] = parse_cue_c(st, y)[0]
    for i, st in enumerate(p_stems):
        for j, y in enumerate(horizons):
            p_mat[i, j] = parse_cue_c(st, y)[0]

    for i in range(5):
        ax1.plot(x_pos, a_mat[i], color=PALETTE["es"], alpha=0.35, lw=1.3, marker="o", ms=4.5)
        ax1.plot(x_pos, p_mat[i], color=PALETTE["ppo"], alpha=0.35, lw=1.3, marker="s", ms=4.0)

    ax1.plot(x_pos, a_mat.mean(axis=0), color=PALETTE["es_dark"], lw=2.6, marker="o", ms=7,
             label="High-survival $A_0$–$A_4$ (mean ± range)")
    ax1.fill_between(x_pos, a_mat.min(axis=0), a_mat.max(axis=0), color=PALETTE["es"], alpha=0.12)

    ax1.plot(x_pos, p_mat.mean(axis=0), color=PALETTE["ppo"], lw=2.4, ls="--", marker="s", ms=6.5,
             label="Low-survival $\\mathrm{PPO}_0$–$\\mathrm{PPO}_4$ (mean)")
    ax1.fill_between(x_pos, p_mat.min(axis=0), p_mat.max(axis=0), color=PALETTE["ppo"], alpha=0.10)

    # Overlay budget-matched 25y x 12 (A_1..A_3: +1.0%, +1.7%, +0.6%)
    eq25 = [1.0, 1.7, 0.6]
    ax1.scatter(np.full(3, -0.06), eq25, color=PALETTE["orange"], marker="D", s=45, zorder=6,
                edgecolor="black", lw=0.6, label="Budget-matched 25y×12 ($A_1$–$A_3$: +0.6–1.7%)")

    ax1.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(gens_lbl)
    ax1.set_ylabel("Peak Fitness Gain vs. $w = 0$ (%)")
    ax1.set_title("(a) Horizon × baseline survival", loc="left")
    ax1.set_ylim(-10, 165)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.text(0.03, 0.72,
             "Lineage paired ($n=5$, 200y$-$25y):\n"
             "peak $t_4 = 4.57$ ($p = 0.010$)\n"
             "fixed $w=3$: $t_4 = 4.63$ ($p = 0.010$)\n"
             "Desc. OLS $R^2 = 0.834$ (CR1 $t_4 = 4.82$)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=6.2,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.94))

    # Panel (b): Mature-start 100->200y binned compounding across all 5 chains (w=3)
    vc = COLAB / "v2_ctrl_l4/era_diag"
    bins = ["100-125y", "125-150y", "150-175y", "175-200y"]
    bin_lbls = ["100–125y\n(Bin 1)", "125–150y\n(Bin 2)", "150–175y\n(Bin 3)", "175–200y\n(Bin 4)"]
    xb = np.arange(4)
    w3_mat = np.zeros((5, 4))
    colors_k = ["#1b6ca8", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for k in range(5):
        obj = json.loads((vc / f"m3b_200y_t4_instinct_s{k}_direct_y100.json").read_text())
        for j, b in enumerate(bins):
            r3 = [r for r in obj["bins"][b] if r["w"] == 3.0][0]
            w3_mat[k, j] = r3["pct"]
        ax2.plot(xb, w3_mat[k], marker="o", ms=5.5, lw=1.6, color=colors_k[k], alpha=0.85,
                 label=f"$A_{k}$ ({w3_mat[k,0]:+.1f}% → {w3_mat[k,-1]:+.1f}%)")

    ax2.plot(xb, w3_mat.mean(axis=0), color="black", lw=2.6, ls="--", marker="D", ms=6,
             label=f"5-lineage mean ({w3_mat[:,0].mean():+.1f}% → {w3_mat[:,-1].mean():+.1f}%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bin_lbls)
    ax2.set_ylabel("Fitness Gain at $w = 3$ vs. $w = 0$ (%)")
    ax2.set_title("(b) Mature-start compounding (100–200y)", loc="left")
    ax2.set_ylim(0, 98)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)
    ax2.text(0.97, 0.06, "All 5/5 mature lineages compound\nmonotonically (~2.3×–4.9× Bin 1→4)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))

    fig.savefig(OUT / "fig1_horizon_and_compounding.png")
    plt.close(fig)


# =============================================================================
# FIGURE 2: Exp D Horizon Monotonicity & Extended 80-Gen Trajectories
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.7), gridspec_kw={"wspace": 0.28})

    # Verified w + delta_b for D 25y, 50y, 100y (5 chains)
    net_logit = np.array([
        [+0.593, +2.334, +2.536],  # s0
        [-0.656, +0.567, +4.391],  # s1
        [+0.802, +3.679, +4.190],  # s2
        [-1.524, +2.010, +3.476],  # s3
        [+0.167, +2.749, +2.487],  # s4
    ])
    xh = np.arange(3)
    colors_k = ["#1b6ca8", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    ax1.axhspan(-1.975, 1.931, color=PALETTE["null"], alpha=0.18,
                label="95% null-drift band [-1.98, +1.93]")
    ax1.axhline(0, color="black", lw=0.8, alpha=0.5)

    for k in range(5):
        ax1.plot(xh, net_logit[k], marker="o", ms=6.5, lw=1.8, color=colors_k[k],
                 label=f"Lineage $k={k}$")

    ax1.plot(xh, net_logit.mean(axis=0), color="black", lw=2.6, ls="--", marker="D", ms=6.5,
             label="5-lineage mean")
    ax1.set_xticks(xh)
    ax1.set_xticklabels(["25y\n(~1.4 gen)", "50y\n(~2.8 gen)", "100y\n(~5.7 gen)"])
    ax1.set_ylabel("Net Cue Logit Increment $w + \\Delta b$ (Gen 40)")
    ax1.set_title("(a) Net cue increment by horizon", loc="left")
    ax1.set_ylim(-2.4, 7.4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=6.7)
    ax1.text(0.97, 0.05, "Page's $L = 69$, exact $p = 0.0014$\nPaired $100\\mathrm{y}-25\\mathrm{y} = +3.54$ ($t = 5.44$)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))

    # Panel (b): w(gen) trajectories: D 100y extended 80g (s2, s3), D 25y extended 80g (s0), D 100y L4 vs T4 (s1)
    # Concatenate 1..40 + 41..80 for s2, s3, s0_25y
    def concat_w(p1: Path, p2: Path):
        g1, w1, _ = load_jsonl_w(p1)
        g2, w2, _ = load_jsonl_w(p2)
        if len(g2) and g2[0] <= (g1[-1] if len(g1) else 0):
            return g2, w2
        return np.concatenate([g1, g2]), np.concatenate([w1, w2])

    g_s2_80, w_s2_80 = concat_w(KAGGLE / "gf_d_100y/results/era_diag/t4_instinct_s2_two_y100.jsonl",
                                KAGGLE / "m4_d80_23/results/era_diag/t4_instinct_s2_two_y100_g80.jsonl")
    g_s3_80, w_s3_80 = concat_w(KAGGLE / "gf_d_100y/results/era_diag/t4_instinct_s3_two_y100.jsonl",
                                KAGGLE / "m4_d80_23/results/era_diag/t4_instinct_s3_two_y100_g80.jsonl")
    g_s0_25, w_s0_25 = concat_w(KAGGLE / "gf_a4_d25/results/era_diag/t4_instinct_s0_two_y25.jsonl",
                                COLAB / "v2_ctrl_l4/era_diag/t4_instinct_s0_two_y25_g80.jsonl")
    # New 25y 80-gen extensions (rebuttal job3, Kaggle T4)
    g_s3_25, w_s3_25 = concat_w(ERA / "t4_instinct_s3_two_y25.jsonl",
                                KAGGLE / "rebuttal_25y_g80/results/era_diag/t4_instinct_s3_two_y25_g80.jsonl")
    g_s1_25_ext, w_s1_25_ext, _ = load_jsonl_w(KAGGLE / "rebuttal_25y_g80/results/era_diag/t4_instinct_s1_two_y25_g80.jsonl")
    g_s1_25_ext = np.concatenate([[40], g_s1_25_ext + 40])
    w_s1_25_ext = np.concatenate([[0.4716], w_s1_25_ext])

    ax2.plot(g_s2_80, w_s2_80, color=PALETTE["es"], lw=2.0, label="100y lineage 2 (80g → +5.07)")
    ax2.plot(g_s3_80, w_s3_80, color=PALETTE["green"], lw=2.0, label="100y lineage 3 (80g → +5.71)")
    ax2.plot(g_s0_25, w_s0_25, color=PALETTE["orange"], lw=1.9, ls="-.", label="25y lineage 0 (resumed → +4.18, 36.7%)")
    ax2.plot([0, 40], [0.0, 0.4716], color=PALETTE["ppo"], lw=1.2, ls=":", alpha=0.65)
    ax2.plot(g_s1_25_ext, w_s1_25_ext, color=PALETTE["ppo"], lw=1.8, ls="--",
             label="25y lineage 1 (warm-start → +1.55, 1.7%)")
    ax2.plot(g_s3_25, w_s3_25, color="#5c677d", lw=1.8, ls="-.",
             label="25y lineage 3 (resumed → +0.01, 0.2%)")
    ax2.scatter([40], [0.4716], color=PALETTE["ppo"], marker="o", s=24, zorder=6)
    ax2.scatter([40], [3.73], color="black", marker="D", s=50, zorder=7, label="100y lineage 1 primary (+3.73)")
    ax2.scatter([40], [3.6693], color=PALETTE["purple"], marker="*", s=98, zorder=8, edgecolor="black", lw=0.45,
                label="100y lineage 1 cross-GPU rep. (+3.67)")

    ax2.axvline(40, color="gray", lw=1.0, ls=":", alpha=0.7)
    ax2.axhline(1.5, color=PALETTE["ppo"], lw=0.9, ls="--", alpha=0.45)
    ax2.text(41.2, -0.32, "Gen 40", fontsize=6.5, color="gray")
    ax2.text(58.0, 1.66, "Threshold $w = 1.5$", fontsize=6.2, color=PALETTE["ppo"], ha="center")
    ax2.set_xlabel("ES Generation")
    ax2.set_ylabel("Cue Weight $w_{\\mathrm{cue}}$")
    ax2.set_title("(b) Extended 80-gen runs & replication", loc="left")
    ax2.set_xlim(0, 82)
    ax2.set_ylim(-0.55, 9.65)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=5.85, labelspacing=0.30, borderpad=0.35)

    fig.savefig(OUT / "fig2_evolution_and_trajectories.png")
    plt.close(fig)


# =============================================================================
# FIGURE 3: Matched-Condition PPO vs ES Mechanism Isolation
# =============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={"wspace": 0.28})

    groups = [
        ("PPO\n40M", [1.25, 1.05, 1.28, 0.89, 1.05], PALETTE["ppo"]),
        ("PopArt\n40M", [1.27, 0.94, 1.24, 0.85, 1.09], PALETTE["ppo"]),
        ("Civ.\n40M", [1.27, 1.00, 1.06], "#c9184a"),
        ("Ent=0\n40M", [1.23, 0.91, 0.94], "#5c677d"),
        ("Monte\nCarlo", [0.94, 1.01], "#800f2f"),
        ("Tuned\nHP", [1.41, 1.13, 1.22], PALETTE["ppo_alt"]),
        ("PopArt\n400M", [2.16, 1.71], PALETTE["orange"]),
        ("100y ES\n(5/5)", [12.2, 9.0, 11.8, 8.1, 8.9], PALETTE["es"]),
        ("ES rep.\n(k=1)", [9.4], PALETTE["purple"]),
    ]

    xs = np.arange(len(groups))
    for i, (lbl, vals, col) in enumerate(groups):
        arr = np.array(vals)
        ax1.bar(i, arr.mean(), width=0.58, color=col, alpha=0.28, edgecolor=col, lw=1.3)
        jitter = np.linspace(-0.15, 0.15, len(arr)) if len(arr) > 1 else np.array([0.0])
        ax1.scatter(i + jitter, arr, color=col, edgecolor="black", lw=0.55, s=36, zorder=5)

    ax1.axhline(2.0, color="black", lw=1.1, ls="--", alpha=0.75)
    ax1.text(0.05, 2.35, "Selectivity threshold (2.0×)", fontsize=6.8, color="black")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=5.35)
    ax1.set_ylabel("Selectivity Ratio (Give w/ Hungry Child ÷ Without)")
    ax1.set_title("(a) Selectivity: matched PPO vs. ES", loc="left")
    ax1.set_ylim(0, 14.0)
    ax1.text(0.03, 0.83, "100y ES vs. PPO & PPO+PopArt:\nMann–Whitney $U=25$, $p=0.00397$\n(Holm $p_{\\mathrm{adj}}=0.0198$)\nCiv. & Ent=0 (40M): 0/3 pass",
             transform=ax1.transAxes, fontsize=6.3, va="top",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.92))

    # Panel (b): Parameter-space (w, delta_b) separating entropy-driven bias from ent=0 & targeted ES
    b0 = {0: -0.0045, 1: 0.1019, 2: -0.0431, 3: -0.0573, 4: 0.0947}
    f3_w = [0.3352, 0.3992, 0.2737, 0.2839, 0.2560]
    f3_db = [-0.0840, 0.4562, 0.4580, 0.3377, 0.2356]
    pa_w = [0.3708, 0.2434, 0.2399, 0.2138, 0.3101]
    pa_db = [-0.0768 - b0[0], 0.4465 - b0[1], 0.3411 - b0[2], 0.2652 - b0[3], 0.3794 - b0[4]]
    civ_w = [0.4087, 0.3495, 0.2663]
    civ_db = [0.1013 - b0[0], 0.5784 - b0[1], 0.4047 - b0[4]]
    ent0_w = [0.2282, 0.1678, 0.0705]
    ent0_db = [-0.4923 - b0[0], 0.0121 - b0[1], -0.1946 - b0[4]]
    f3_400_w = [1.6319, 0.9330]
    f3_400_db = [1.8039 - b0[1], 0.3347 - b0[4]]
    f3_hp_w = [1.0489, 0.3786, 0.8520]
    f3_hp_db = [2.0573 - b0[1], 0.5973 - b0[4], 2.1140 - b0[1]]
    f3_mc_w = [0.2314, 0.1975]
    f3_mc_db = [0.4961 - b0[1], 0.3327 - b0[4]]
    d100_w = [3.76, 3.73, 3.53, 3.39, 3.30]
    d100_db = [-1.22, 0.67, 0.66, 0.085, -0.81]
    d25_w = [1.956, 0.4716, 1.734, 0.375, 1.228]
    d25_db = [-1.363, -1.128, -0.931, -1.899, -1.061]

    ax2.axhline(0, color="gray", lw=0.8, alpha=0.6)
    ax2.axvline(1.5, color="gray", lw=0.9, ls="--", alpha=0.6)
    ax2.scatter(f3_w, f3_db, color=PALETTE["ppo"], marker="o", s=44, edgecolor="black", lw=0.45, label="Matched PPO (40M)")
    ax2.scatter(pa_w, pa_db, color="#ff6b6b", marker="^", s=46, edgecolor="black", lw=0.45, label="PPO + PopArt (40M)")
    ax2.scatter(civ_w, civ_db, color="#c9184a", marker="P", s=58, edgecolor="black", lw=0.5, zorder=6, label="PPO + PopArt + civ. (40M)")
    ax2.scatter(ent0_w, ent0_db, color="#2b2d42", marker="o", s=52, edgecolor="white", lw=0.65, zorder=7, label="PPO + PopArt, ent=0 (40M)")
    ax2.scatter(f3_mc_w, f3_mc_db, color="#800f2f", marker="v", s=48, edgecolor="black", lw=0.45, label="PPO + Monte Carlo")
    ax2.scatter(f3_hp_w, f3_hp_db, color=PALETTE["ppo_alt"], marker="s", s=48, edgecolor="black", lw=0.45, label="PPO tuned (lr / ent)")
    ax2.scatter(f3_400_w, f3_400_db, color=PALETTE["orange"], marker="D", s=56, edgecolor="black", lw=0.65, label="PPO + PopArt (400M)")
    ax2.scatter(d25_w, d25_db, color=PALETTE["null"], marker="x", s=52, lw=1.7, label="25y ES (40 gens)")
    ax2.scatter(d100_w, d100_db, color=PALETTE["es"], marker="*", s=125, edgecolor="black", lw=0.5, label="100y ES (40 gens)")

    ax2.annotate("Entropy pulls bias up\n($\\Delta b \\approx +1.7$ to $+2.0$)",
                 xy=(1.08, 1.96), xytext=(1.78, 2.04), fontsize=6.4, color="#8a2a00",
                 arrowprops=dict(arrowstyle="->", color="#8a2a00", lw=0.95))
    ax2.annotate("ent=0 flips $\\Delta b < 0$ (3/3)\n& halves $w_{\\mathrm{cue}}$",
                 xy=(0.23, -0.49), xytext=(0.68, -0.58), fontsize=6.1, color="#2b2d42",
                 arrowprops=dict(arrowstyle="->", color="#2b2d42", lw=0.95))
    ax2.annotate("25y ES suppresses\nbias ($\\Delta b < 0$)",
                 xy=(1.25, -1.25), xytext=(1.95, -2.02), fontsize=6.4, color="#444444",
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95))

    ax2.set_xlabel("Evolved / Learned Cue Weight $w_{\\mathrm{cue}}$")
    ax2.set_ylabel("Indiscriminate Bias Shift $\\Delta b_{16}$")
    ax2.set_title("(b) Cue weight vs. bias shift", loc="left")
    ax2.set_xlim(-0.18, 4.35)
    ax2.set_ylim(-2.35, 2.55)
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, framealpha=0.95,
               fontsize=6.15, borderpad=0.55, handletextpad=0.6, labelspacing=0.45, ncol=1)

    fig.savefig(OUT / "fig3_ppo_vs_es_isolation.png", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# =============================================================================
# FIGURE 4: Dimensionality–Scale Boundary & M6 2x2 Targeting
# =============================================================================
def make_fig4():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.6, 3.9), gridspec_kw={"wspace": 0.36, "width_ratios": [1.05, 1.12, 1.15]})

    # (a) Zero-training sigma tolerance curve at d=23,766
    vc = COLAB / "v2_ctrl_l4/era_diag"
    for idx, (s_lbl, col, mk) in enumerate([("s1", PALETTE["es"], "o"), ("s2", PALETTE["green"], "s")]):
        obj = json.loads((vc / f"sigma_tol_t4_instinct_{s_lbl}_direct_y100.json").read_text())
        rows = obj["rows"]
        sigs = [r["sigma"] for r in rows]
        rel = [r["rel_vs_0"] * 100 for r in rows]
        alive = [r["worlds_alive"] * 100 for r in rows]
        xp = np.arange(len(sigs))
        ax1.plot(xp, rel, color=col, lw=2.0, marker=mk, ms=5.5, label=f"$A_{idx+1}$ fitness")
        ax1.plot(xp, alive, color=col, lw=1.5, ls="--", marker=mk, ms=4.0, alpha=0.65, label=f"$A_{idx+1}$ survival")

    ax1.set_xticks(np.arange(6))
    ax1.set_xticklabels(["0\n(0)", "0.02\n(3.1)", "0.05\n(7.7)", "0.10\n(15.4)", "0.20\n(30.8)", "0.50\n(77.1)"], fontsize=6.8)
    ax1.set_xlabel("Isotropic Perturbation $\\sigma$ (top) & $\\sigma\\sqrt{d}$ (bottom)")
    ax1.set_ylabel("Retention (% of Unperturbed / Survival %)")
    ax1.set_title("(a) Perturbation tolerance", loc="left")
    ax1.set_ylim(-5, 110)
    ax1.axvline(1, color="gray", ls=":", lw=1.0)
    ax1.text(1.06, 42, "safe $\\sigma \\leq 0.02$", fontsize=6.0, color="#333333", ha="left", va="center")
    ax1.text(4.6, 42, "Collapse\n(0% alive\nat $\\sigma=0.5$)", fontsize=6.6, color=PALETTE["ppo"], ha="center")
    ax1.legend(loc="lower left", fontsize=6.3, frameon=True, framealpha=0.92)

    # (b) Scale separation control comparison (w_cue)
    scale_groups = [
        ("Full\nhead", [-0.030, 0.122, 0.049, -0.207, 0.012], PALETTE["null"]),
        ("2D\n$\\sigma$=0.02", [-0.044, 0.075], PALETTE["ppo"]),
        ("2D\n$\\sigma$=0.02\nhigh lr", [-0.8470, 0.4137], "#a4133c"),
        ("2D\n$\\sigma$=0.5", [3.76, 3.73, 3.53, 3.39, 3.30], PALETTE["es"]),
        ("Mixed\nscale", [6.997, 6.721], PALETTE["green"]),
    ]
    xs = np.arange(len(scale_groups))
    for i, (lbl, vals, col) in enumerate(scale_groups):
        arr = np.array(vals)
        ax2.bar(i, arr.mean(), width=0.54, color=col, alpha=0.30, edgecolor=col, lw=1.4)
        jit = np.linspace(-0.12, 0.12, len(arr)) if len(arr) > 1 else np.array([0.0])
        ax2.scatter(i + jit, arr, color=col, edgecolor="black", lw=0.6, s=42, zorder=5)

    ax2.axhline(0, color="black", lw=0.8)
    ax2.axhline(1.5, color=PALETTE["ppo"], lw=1.0, ls="--", alpha=0.65)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([g[0] for g in scale_groups], fontsize=6.5)
    ax2.set_ylabel("Final Cue Weight $w_{\\mathrm{cue}}$")
    ax2.set_title("(b) Search-scale controls", loc="left")
    ax2.set_ylim(-1.3, 8.2)
    ax2.text(4.0, 7.35, "45× / 57×", ha="center", fontsize=6.8, fontweight="bold", color=PALETTE["green"])

    # (c) 2x2 Targeting matrix (attempt rate %) across D 100y, Split Cues, 6 Distractors, F3 PPO
    def mean_2x2(labels):
        cells = ["h0_c0", "h1_c0", "h0_c1", "h1_c1"]
        att = {c: [] for c in cells}
        eff = {c: [] for c in cells}
        for lb in labels:
            o = json.loads((vc / f"post_eval_{lb}.json").read_text())
            t2 = o["pass_a"]["table_2x2"]
            for c in cells:
                att[c].append(t2[c]["attempt_rate"] * 100)
                eff[c].append(t2[c]["effective_rate"] * 100)
        return [np.mean(att[c]) for c in cells], [np.mean(eff[c]) for c in cells]

    d_att, _ = mean_2x2([f"t4_instinct_s{k}_two_y100" for k in range(5)])
    sp_att, _ = mean_2x2(["t4_instinct_s1_split_y100", "t4_instinct_s2_split_y100"])
    di_att, _ = mean_2x2(["t4_instinct_s1_dist_y100", "t4_instinct_s2_dist_y100"])
    f3_att, _ = mean_2x2(["t4_instinct_s1_ppo_two_g9999", "t4_instinct_s4_ppo_two_g9999"])

    xc = np.arange(4)
    w_bar = 0.20
    ax3.bar(xc - 1.5*w_bar, f3_att, width=w_bar, color=PALETTE["ppo"], alpha=0.85, label="Matched PPO ($k=1, 4$)")
    ax3.bar(xc - 0.5*w_bar, d_att, width=w_bar, color=PALETTE["es"], alpha=0.85, label="100y ES (5/5)")
    ax3.bar(xc + 0.5*w_bar, sp_att, width=w_bar, color=PALETTE["orange"], alpha=0.85, label="Split cues (3D, 2/2)")
    ax3.bar(xc + 1.5*w_bar, di_att, width=w_bar, color=PALETTE["green"], alpha=0.85, label="6 Distractors (8D, 2/2)")

    ax3.set_xticks(xc)
    ax3.set_xticklabels(["Neither\n(0,0)", "Hungry\n(1,0)", "Child\n(0,1)", "Hungry\nchild (1,1)"], fontsize=6.7)
    ax3.set_ylabel("Give Attempt Rate (%)")
    ax3.set_xlabel("Context ($h$ = hungry near, $c$ = child near)", fontsize=6.8)
    ax3.set_title("(c) Giving by context", loc="left")
    ax3.set_ylim(0, 38)
    ax3.legend(loc="upper left", fontsize=6.3, frameon=True, framealpha=0.92)

    fig.savefig(OUT / "fig4_scale_boundary_and_m6.png", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# =============================================================================
# FIGURE 5: 20-Map Clustered Causal Benefit, Recipient Age, & Exp B Probes
# =============================================================================
def make_fig5():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.6, 3.8), gridspec_kw={"wspace": 0.34})
    vc = COLAB / "v2_ctrl_l4/era_diag"

    # (a) 20-map clustered trained - never reward difference (+- map SE)
    items = [
        ("PPO ($k=1$)", "t4_instinct_s1_ppo_two_g9999", PALETTE["ppo"]),
        ("PPO ($k=4$)", "t4_instinct_s4_ppo_two_g9999", PALETTE["ppo"]),
        ("ES ($k=0$)", "t4_instinct_s0_two_y100", PALETTE["es"]),
        ("ES ($k=1$)", "t4_instinct_s1_two_y100", PALETTE["es"]),
        ("ES ($k=1$, rep.)", None, PALETTE["purple"]),
        ("ES ($k=2$)", "t4_instinct_s2_two_y100", PALETTE["es"]),
        ("ES ($k=3$)", "t4_instinct_s3_two_y100", PALETTE["es"]),
        ("ES ($k=4$)", "t4_instinct_s4_two_y100", PALETTE["es"]),
        ("Split ($k=1$)", "t4_instinct_s1_split_y100", PALETTE["orange"]),
        ("Split ($k=2$)", "t4_instinct_s2_split_y100", PALETTE["orange"]),
        ("Distr. ($k=1$)", "t4_instinct_s1_dist_y100", PALETTE["green"]),
        ("Distr. ($k=2$)", "t4_instinct_s2_dist_y100", PALETTE["green"]),
    ]
    means, ses, cols, lbls = [], [], [], []
    for lbl, stem, col in items:
        lbls.append(lbl); cols.append(col)
        if stem is None:
            means.append(1.789); ses.append(0.459)
        else:
            pb = json.loads((vc / f"post_eval_{stem}.json").read_text())["pass_b_20map"]
            means.append(pb["trained_minus_never_map_mean"])
            ses.append(pb["trained_minus_never_map_se"])

    yi = np.arange(len(items))
    hom_dir = KAGGLE / "rebuttal_homog_es100/results/era_diag"
    hom_diffs = {}
    for k in range(5):
        hp = hom_dir / f"homog_3arm_ES100_s{k}.json"
        if hp.exists():
            hd = json.loads(hp.read_text())
            hom_diffs[f"ES ($k={k}$)"] = hd["ratios"]["world_trained_minus_never"]

    ax1.barh(yi, means, xerr=ses, height=0.66, color=cols, alpha=0.72, edgecolor="black", lw=0.5,
             error_kw=dict(ecolor="black", lw=0.9, capsize=2.2))
    hy, hv = [], []
    for i, lbl in enumerate(lbls):
        if lbl in hom_diffs:
            hy.append(i)
            hv.append(hom_diffs[lbl])
    if hy:
        ax1.scatter(hv, hy, color="#0b2545", marker="D", s=34, zorder=6, edgecolor="white", lw=0.55,
                    label="Isolated homog.\n(400w/arm, mean 61%)")
        ax1.legend(loc="upper right", fontsize=5.6, frameon=True, framealpha=0.93, borderpad=0.28, handletextpad=0.35)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_yticks(yi)
    ax1.set_yticklabels(lbls, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("$\\Delta$Reward (Trained − Never; bars ± map SE)")
    ax1.set_title("(a) Shared vs. isolated gain", loc="left")
    ax1.set_xlim(0, 2.85)

    # (b) Recipient age distribution stacked bars
    age_groups = [
        ("PPO\n($k=1,4$)", ["t4_instinct_s1_ppo_two_g9999", "t4_instinct_s4_ppo_two_g9999"]),
        ("ES\n(5/5)", [f"t4_instinct_s{k}_two_y100" for k in range(5)]),
        ("Split\n(2/2)", ["t4_instinct_s1_split_y100", "t4_instinct_s2_split_y100"]),
        ("Distr.\n(2/2)", ["t4_instinct_s1_dist_y100", "t4_instinct_s2_dist_y100"]),
    ]
    lt5, a510, a1014, adlt = [], [], [], []
    for _, stems in age_groups:
        v = [json.loads((vc / f"post_eval_{st}.json").read_text())["pass_a"]["recipient_ages"] for st in stems]
        lt5.append(np.mean([x["lt5y"]*100 for x in v]))
        a510.append(np.mean([x["5_10y"]*100 for x in v]))
        a1014.append(np.mean([x["10_14y"]*100 for x in v]))
        adlt.append(np.mean([x["adult_14plus"]*100 for x in v]))

    xa = np.arange(len(age_groups))
    b1 = np.array(lt5); b2 = np.array(a510); b3 = np.array(a1014); b4 = np.array(adlt)
    ax2.bar(xa, b1, width=0.56, color="#1b6ca8", label="Infant (<5y)")
    ax2.bar(xa, b2, width=0.56, bottom=b1, color="#52b788", label="Child (5–9y)")
    ax2.bar(xa, b3, width=0.56, bottom=b1+b2, color="#f4a261", label="Youth (10–13y)")
    ax2.bar(xa, b4, width=0.56, bottom=b1+b2+b3, color="#d1495b", label="Adult (≥14y)")
    for i in range(len(xa)):
        ax2.text(i, b1[i]/2, f"{b1[i]:.1f}%", ha="center", va="center", color="white", fontsize=5.4)
        if b4[i] >= 3.0:
            ax2.text(i, 100 - b4[i]/2, f"{b4[i]:.1f}%", ha="center", va="center", color="white", fontsize=5.4)
    ax2.set_xticks(xa)
    ax2.set_xticklabels([g[0] for g in age_groups], fontsize=7.0)
    ax2.set_ylabel("Share of Effective Food Transfers (%)")
    ax2.set_title("(b) Recipient age", loc="left")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="lower right", fontsize=6.3, frameon=True, framealpha=0.92)

    # (c) Exp B Representation Hierarchy (Supplementary, 5/5 chains, same-batch random)
    layers = ["Raw\nMLP", "Raw\nlin.", "Conv", "Enc.", "Core.0", "Core"]
    xl = np.arange(len(layers))
    ppo_b = np.array([
        [96.9, 93.9, 76.6, 66.5, 63.1, 58.4],
        [98.6, 96.4, 80.6, 65.8, 63.8, 58.0],
        [99.3, 97.8, 86.0, 67.7, 67.6, 63.7],
        [97.7, 95.0, 83.7, 72.4, 71.1, 61.1],
        [99.1, 97.4, 82.7, 66.6, 64.9, 59.8],
    ])
    rnd_b = np.array([
        [96.9, 93.9, 86.4, 86.7, 86.5, 85.1],
        [98.6, 96.4, 92.6, 83.8, 83.2, 81.2],
        [99.3, 97.8, 91.8, 83.7, 83.5, 81.7],
        [97.7, 95.0, 88.0, 85.8, 85.3, 83.8],
        [99.1, 97.4, 93.9, 85.1, 84.7, 83.7],
    ])
    for i in range(5):
        ax3.plot(xl[2:], ppo_b[i, 2:], color=PALETTE["ppo"], alpha=0.28, lw=1.2)
        ax3.plot(xl[2:], rnd_b[i, 2:], color=PALETTE["null"], alpha=0.28, lw=1.2)

    ax3.plot(xl, ppo_b.mean(axis=0), color=PALETTE["ppo"], lw=2.3, marker="o", ms=5.5, label="Trained PPO (5-lineage mean)")
    ax3.plot(xl, rnd_b.mean(axis=0), color="#444444", lw=2.1, ls="--", marker="s", ms=5.0, label="Untrained random (same batch)")
    ax3.axhline(50, color="gray", lw=0.8, ls=":")
    ax3.set_xticks(xl)
    ax3.set_xticklabels(layers, fontsize=6.7)
    ax3.set_ylabel("Balanced Probe Accuracy (%)")
    ax3.set_title("(c) Layer probes (5/5)", loc="left")
    ax3.set_ylim(48, 103)
    ax3.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.92)
    ax3.annotate("−18 to −27 pp\nvs. random", xy=(5, 61.5), xytext=(3.15, 73.5), fontsize=6.8, color=PALETTE["ppo"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["ppo"], lw=1.0))

    fig.savefig(OUT / "fig5_demography_and_probes.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig0(OUT)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated 6 figures in", OUT)
