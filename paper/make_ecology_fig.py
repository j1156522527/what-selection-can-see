"""Generate Figure 2 (EraWorld spatial ecosystem snapshot + exact life-history curves).

Runs a single temperate EraWorld instance for 20 simulated years (320 steps) on CPU
(~2-3 seconds) using evolved lineage A_1 / ES s1 to render an authentic spatial snapshot,
paired with the exact age-dependent physiological and mortality schedules from
tensorworld/eraworld.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "latex/figures/fig_eraworld_ecology.png"
sys.path.insert(0, str(ROOT))

from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, decide
from tensorworld.eraworld import (
    ADULT,
    CHILD_FOOD,
    CHILD_RISK,
    CHILD_STRENGTH,
    CHILD_YEARS,
    GROWTH_YEARS,
    ILLNESS,
    LAST_BIRTH_SHARE,
    LIFE_YEARS,
    NUM_CELL_CHANNELS,
    NUM_ITEMS,
    OLD_FOOD,
    OLD_FROM,
    OLD_STRENGTH,
    YEAR,
    EraWorld,
)
from tensorworld.techtree import TECHS


def capture_snapshot(map_name: str = "lake_plain_temperate", years: int = 20):
    torch.manual_seed(11)
    device = torch.device("cpu")
    env = EraWorld([map_name], 1, device=device, seed=11, restart=False, lifespan=30)
    env.living_only = True
    ck_candidates = [
        ROOT / "results/colab/v2_ctrl_l4/era_diag/t4_instinct_s1_two_y100_l4.pt",
        ROOT / "results/era_diag/t4_instinct_s1_direct_y100.pt",
    ]
    ck_path = next((p for p in ck_candidates if p.exists()), None)
    if ck_path is None:
        ck_path = next(ROOT.joinpath("results").rglob("t4_instinct_s1_direct_y100.pt"))
    sd = torch.load(ck_path, map_location="cpu", weights_only=False)
    if "policy" in sd:
        sd = sd["policy"]
    obs = env.observe()
    pol = Policy(
        obs.shape[1], env.ACTIONS, False, False, hidden=256, critic_hidden=256,
        window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS,
        **heads_of(sd),
    ).to(device)
    pol.load_state_dict(sd)
    pol.allowed = torch.zeros(env.ACTIONS, dtype=torch.bool)
    pol.allowed[list(INSTINCT_ACTIONS)] = True
    pol.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], dtype=torch.bool)
    pol.eval()

    with torch.no_grad():
        for _ in range(years * YEAR):
            w, slot = env.alive.nonzero(as_tuple=True)
            if len(w) == 0:
                break
            move, topic, item, *_ = decide(pol, env, obs, None)
            act = torch.zeros(env.N, dtype=torch.long)
            tp = torch.full((env.N,), -1, dtype=torch.long)
            it = torch.full((env.N,), -1, dtype=torch.long)
            idx = w * env.A + slot
            act[idx], tp[idx], it[idx] = move, topic, item
            obs, _, _ = env.step(act, tp, it)

    terrain = env.terrain[0].numpy()
    wild = env.wild[0].numpy()
    owner = env.owner[0].numpy()
    homes = env.homes[0].numpy()  # (7, 2) y, x
    alive = env.alive[0].numpy()
    pos = env.pos[0, alive].numpy()  # (M, 2) y, x
    age_y = env.age[0, alive].numpy() / float(YEAR)
    body_min = env.body[0, alive].min(dim=1).values.numpy()
    grp = env.group[0, alive].numpy()
    return terrain, wild, owner, homes, pos, age_y, body_min, grp


def make_ecology_fig(out_path: Path = OUT) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    terrain, wild, owner, homes, pos, age_y, body_min, grp = capture_snapshot()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.35), dpi=300,
                                   gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.27})

    # ------------------------------------------------------------------
    # Panel (a): Spatial ecosystem snapshot (128 x 128 grid)
    # ------------------------------------------------------------------
    H, W = terrain.shape
    rgb = np.full((H, W, 3), [0.91, 0.92, 0.85], dtype=float)  # plain land
    rgb[terrain == maps.SEA] = [0.76, 0.87, 0.95]
    rgb[terrain == maps.SHORE] = [0.89, 0.88, 0.77]
    rgb[terrain == maps.RIVER] = [0.68, 0.82, 0.93]
    rgb[terrain == maps.FOREST] = [0.81, 0.88, 0.77]
    rgb[terrain == maps.JUNGLE] = [0.75, 0.85, 0.72]
    rgb[terrain == maps.VALLEY] = [0.85, 0.91, 0.80]
    rgb[terrain == maps.HILL] = [0.84, 0.82, 0.75]
    rgb[terrain == maps.MOUNTAIN] = [0.65, 0.65, 0.67]
    rgb[terrain == maps.DESERT] = [0.94, 0.90, 0.76]
    rgb[terrain == maps.TUNDRA] = [0.87, 0.89, 0.90]

    # Subtle group territory tint (7 muted colors)
    g_colors = np.array([
        [0.18, 0.45, 0.70], [0.84, 0.37, 0.00], [0.17, 0.62, 0.56],
        [0.64, 0.34, 0.64], [0.80, 0.47, 0.65], [0.55, 0.45, 0.25],
        [0.35, 0.58, 0.30],
    ])
    for g in range(7):
        mask = (owner == g) & (terrain != maps.SEA)
        rgb[mask] = 0.76 * rgb[mask] + 0.24 * g_colors[g]

    # Overlay wild plants in crisp botanical green
    plant_mask = wild > 0
    plant_int = np.clip(wild[plant_mask] / max(wild.max(), 1.0), 0.35, 1.0)[:, None]
    rgb[plant_mask] = (1 - 0.55 * plant_int) * rgb[plant_mask] + 0.55 * plant_int * np.array([0.16, 0.55, 0.24])

    ax1.imshow(rgb, origin="lower", interpolation="nearest")

    # Group home markers
    ax1.scatter(homes[:, 1], homes[:, 0], marker="^", s=34, facecolors="white",
                edgecolors="#1e293b", linewidths=0.8, zorder=4)

    # Living agents split by life stage
    inf_m = age_y < 5
    juv_m = (age_y >= 5) & (age_y < 14)
    adu_m = age_y >= 14
    ax1.scatter(pos[adu_m, 1], pos[adu_m, 0], s=14, c="#1b4965", edgecolors="white", lw=0.3, zorder=5)
    ax1.scatter(pos[juv_m, 1], pos[juv_m, 0], s=13, c="#e9a020", edgecolors="#422006", lw=0.3, zorder=6)
    ax1.scatter(pos[inf_m, 1], pos[inf_m, 0], s=18, c="#d1495b", edgecolors="white", lw=0.35, zorder=7)

    # Pick a focal adult near an infant in the upper half (y >= 65) when available so lower-right inset never collides
    focal_yx = None
    if inf_m.any() and adu_m.any():
        inf_pts = pos[inf_m]
        adu_pts = pos[adu_m]
        dmat = np.max(np.abs(adu_pts[:, None, :] - inf_pts[None, :, :]), axis=2)  # Chebyshev
        min_d = dmat.min(axis=1)
        upper_pref = np.where(adu_pts[:, 0] >= 65, 0, 50)
        best_i = int(np.argmin(min_d + upper_pref))
        focal_yx = adu_pts[best_i]
    elif len(pos) > 0:
        focal_yx = pos[0]

    if focal_yx is not None:
        fy, fx = int(focal_yx[0]), int(focal_yx[1])
        r_zoom = 8
        y0, y1 = max(0, fy - r_zoom), min(H, fy + r_zoom + 1)
        x0, x1 = max(0, fx - r_zoom), min(W, fx + r_zoom + 1)
        # Zoom inset anchored strictly away from focal_yx
        ins_rect = [0.59, 0.04, 0.37, 0.37] if fy >= 65 else [0.59, 0.56, 0.37, 0.37]
        axins = ax1.inset_axes(ins_rect)
        axins.imshow(rgb[y0:y1, x0:x1], origin="lower", interpolation="nearest",
                     extent=[x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5])
        axins.scatter(pos[adu_m, 1], pos[adu_m, 0], s=32, c="#1b4965", edgecolors="white", lw=0.5, zorder=5)
        axins.scatter(pos[juv_m, 1], pos[juv_m, 0], s=28, c="#e9a020", edgecolors="#422006", lw=0.5, zorder=6)
        axins.scatter(pos[inf_m, 1], pos[inf_m, 0], s=42, c="#d1495b", edgecolors="white", lw=0.6, zorder=7)
        # 7x7 egocentric observation window
        axins.add_patch(patches.Rectangle((fx - 3.5, fy - 3.5), 7, 7,
                                          fill=False, edgecolor="#1b4965", lw=1.4, ls="--", zorder=8))
        # 3x3 give neighborhood
        axins.add_patch(patches.Rectangle((fx - 1.5, fy - 1.5), 3, 3,
                                          fill=False, edgecolor="#d1495b", lw=1.5, ls="-", zorder=9))
        axins.set_xlim(x0 - 0.5, x1 - 0.5)
        axins.set_ylim(y0 - 0.5, y1 - 0.5)
        axins.set_xticks([])
        axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor("#0f172a")
            sp.set_linewidth(1.1)
        ax1.indicate_inset_zoom(axins, edgecolor="#0f172a", lw=0.9, alpha=0.8)
        axins.set_title("7×7 obs. / 3×3 give", fontsize=6.5, fontweight="bold",
                        pad=2, color="#0f172a", backgroundcolor=(1, 1, 1, 0.88))

    ax1.set_xlim(-0.5, W - 0.5)
    ax1.set_ylim(-0.5, H - 0.5)
    ax1.set_xlabel("Grid X (cells)")
    ax1.set_ylabel("Grid Y (cells)")
    ax1.set_title(f"(a) EraWorld snapshot (128×128, year 20, N={len(pos)})", loc="left")

    leg_items = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d1495b", markeredgecolor="white", ms=5.5, label="Infant (0–4y)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#e9a020", markeredgecolor="#422006", ms=5.0, label="Juvenile (5–13y)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1b4965", markeredgecolor="white", ms=5.2, label="Adult (14+y)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor="#1e293b", ms=5.2, label="Group home"),
        patches.Patch(facecolor="#4d9957", edgecolor="none", label="Wild plants"),
    ]
    ax1.legend(handles=leg_items, loc="upper left", frameon=True, framealpha=0.9,
               fontsize=6.4, handletextpad=0.35, borderpad=0.35, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel (b): Exact life-history schedule & credit-horizon gap
    # ------------------------------------------------------------------
    L = float(LIFE_YEARS[0])  # 30y nominal
    ages = np.linspace(0, L, 600)
    strength = np.ones_like(ages)
    food_need = np.ones_like(ages)
    for i, a in enumerate(ages):
        if a < GROWTH_YEARS[0]:
            gs, gf = CHILD_STRENGTH[0], CHILD_FOOD[0]
        elif a < GROWTH_YEARS[1]:
            gs, gf = CHILD_STRENGTH[1], CHILD_FOOD[1]
        elif a < GROWTH_YEARS[2]:
            gs, gf = CHILD_STRENGTH[2], CHILD_FOOD[2]
        else:
            gs, gf = 1.0, 1.0
        late = np.clip((a / L - OLD_FROM) / (1.0 - OLD_FROM), 0.0, 1.0)
        strength[i] = gs * (1.0 - (1.0 - OLD_STRENGTH) * late)
        food_need[i] = gf * (1.0 - (1.0 - OLD_FOOD) * late)

    # Non-starvation mortality hazard per step (disease + extra infant risk + senescence)
    haz_step = np.full_like(ages, ILLNESS[0])
    haz_step[ages < CHILD_YEARS] += CHILD_RISK
    haz_step += 0.02 * (ages / L) ** 8
    # Convert to annual hazard percentage: 1 - (1 - h)^16
    haz_yr_pct = 100.0 * (1.0 - (1.0 - haz_step) ** YEAR)

    # Shaded developmental / fertile zones
    ax2.axvspan(0, 5, color="#fee2e2", alpha=0.55, zorder=0, label="Dependent infancy (0–4y)")
    ax2.axvspan(14, L * LAST_BIRTH_SHARE, color="#dcfce7", alpha=0.45, zorder=0, label="Fertile window (14–24y)")

    l1, = ax2.plot(ages, strength, color="#1b4965", lw=2.2, label="Work / movement stamina")
    l2, = ax2.plot(ages, food_need, color="#2a9d8f", lw=1.9, ls="--", label="Intake / metabolic scaling")
    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 1.24)
    ax2.set_xlabel("Agent Age (simulated years; 16 steps/year)")
    ax2.set_ylabel("Relative Capacity (fraction of adult max)")
    ax2.spines["top"].set_visible(False)
    ax2.grid(True, alpha=0.25, ls="--")

    ax2_r = ax2.twinx()
    l3, = ax2_r.plot(ages, haz_yr_pct, color="#c9404b", lw=1.9, ls="-.", label="Annual non-starvation risk (%)")
    ax2_r.set_ylabel("Annual Non-Starvation Risk (%)", color="#991b1b")
    ax2_r.tick_params(axis="y", colors="#991b1b")
    ax2_r.set_ylim(0, 32)
    ax2_r.spines["top"].set_visible(False)

    # Annotate mean parental age at birth (18.1y) vs remaining life (~11.9y nominal) vs 14y maturation lag
    ax2.axvline(14.0, color="#15803d", lw=0.9, ls=":", zorder=2)
    ax2.axvline(18.1, color="#475569", lw=1.0, ls="--", zorder=2)
    ax2.text(18.3, 1.155, "Mean birth\nage 18.1y", fontsize=6.4, color="#334155", va="top")

    # Horizontal bracket: 14y maturation lag (0 -> 14)
    ax2.annotate("", xy=(14, 1.07), xytext=(0, 1.07),
                 arrowprops=dict(arrowstyle="<->", color="#92400e", lw=1.25))
    ax2.text(7.0, 1.09, "14y maturation lag", ha="center", va="bottom",
             fontsize=6.5, fontweight="bold", color="#92400e")

    # Horizontal bracket: remaining nominal life after 18.1y (18.1 -> 30.0 = 11.9y < 14y!)
    ax2.annotate("", xy=(30, 0.36), xytext=(18.1, 0.36),
                 arrowprops=dict(arrowstyle="<->", color="#991b1b", lw=1.25))
    ax2.text(22.4, 0.39, "≤11.9y left (L=30y)\n(~2.9y if L=21y)", ha="center", va="bottom",
             fontsize=5.9, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#fca5a5", alpha=0.92))

    # Combined legend placed cleanly in empty upper-left/mid-left canvas above stamina curves
    handles = [
        patches.Patch(facecolor="#fee2e2", edgecolor="none", label="Infancy (0–4y)"),
        patches.Patch(facecolor="#dcfce7", edgecolor="none", label="Fertile (14–24y)"),
        l1, l2, l3,
    ]
    ax2.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.185, 0.055),
               frameon=True, framealpha=0.94, fontsize=5.7, borderpad=0.30, labelspacing=0.20)
    ax2.set_title("(b) Life-history schedule & mortality horizon", loc="left")

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated {out_path}")
    return out_path


if __name__ == "__main__":
    make_ecology_fig()
