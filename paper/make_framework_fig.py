"""Generate Figure 1 (conceptual overview of EraWorld and three-boundary diagnostic framework)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent / "latex/figures"


def make_fig0(out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(12.4, 5.1), dpi=300)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    C_NAVY = "#1b4965"
    C_BLUE = "#2b6cb0"
    C_TEAL = "#2a9d8f"
    C_CORAL = "#c9404b"
    C_AMBER = "#d97706"
    C_SLATE = "#334155"
    C_MUTED = "#64748b"
    C_BG_BLUE = "#eff6ff"
    C_BG_TEAL = "#f0fdfa"
    C_BG_CORAL = "#fef2f2"
    C_BG_AMBER = "#fffbeb"
    C_BG_GRAY = "#f8fafc"
    C_BORDER = "#cbd5e1"

    def box(x, y, w, h, title="", body="", fc="#ffffff", ec=C_BORDER, lw=1.1,
            title_color=C_NAVY, title_size=8.4, body_size=7.3, radius=0.10,
            title_y_offset=0.22, align="center"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(p)
        if title and body:
            ax.text(
                x + (w / 2 if align == "center" else 0.12),
                y + h - title_y_offset,
                title,
                ha=align, va="top", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=3,
            )
            ax.text(
                x + (w / 2 if align == "center" else 0.12),
                y + h - title_y_offset - 0.25,
                body,
                ha=align, va="top", fontsize=body_size, color=C_SLATE,
                linespacing=1.32, zorder=3,
            )
        elif title:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, linespacing=1.25, zorder=3,
            )

    def arrow(x1, y1, x2, y2, color=C_SLATE, lw=1.2, rad=0.0, style="-|>", ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=style,
            mutation_scale=11,
            color=color, linewidth=lw, linestyle=ls, zorder=4,
        )
        ax.add_patch(arr)

    panels = [
        (0.12, 0.15, 3.65, 4.78, "(a) Ecological World & Cross-Generational Delay"),
        (3.98, 0.15, 4.18, 4.78, "(b) Policy & Zero-Init Residual Channel"),
        (8.37, 0.15, 3.91, 4.78, "(c) Three-Boundary Diagnostic Protocol"),
    ]
    for px, py, pw, ph, ptitle in panels:
        bg = FancyBboxPatch(
            (px, py), pw, ph,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=C_BG_GRAY, edgecolor="#cbd5e1", linewidth=1.0, zorder=0,
        )
        ax.add_patch(bg)
        ax.text(px + 0.14, py + ph - 0.16, ptitle, ha="left", va="top",
                fontsize=8.8, fontweight="bold", color="#0f172a", zorder=1)

    # Panel (a)
    box(0.30, 3.62, 3.29, 0.86,
        title="EraWorld Continuous Ecology",
        body="20 climate-terrain maps (128×128), 7 groups\n16 steps/yr; winter scarcity & 10% famine yrs\nFixed group satiation reward $r_{w,g,t}$ (Eq. 2)",
        fc="#ffffff", ec=C_BLUE, lw=1.2, title_color=C_NAVY, title_y_offset=0.11)

    box(0.30, 2.50, 3.29, 0.80,
        title="Unrestricted Local Food Transfer (give)",
        body="Auto-targets hungriest 3×3 group neighbor\nNo age rule; lossless no-op if none\n$\\Delta r_{w,g,t} \\leq 0.125$ (copy sum $1.10$–$2.15$)",
        fc=C_BG_CORAL, ec=C_CORAL, lw=1.1, title_color="#991b1b", title_y_offset=0.10)

    box(0.30, 1.38, 3.29, 0.78,
        title="Juvenile Rescue & Maturation Lag",
        body="Infants (0–4y) cannot forage independently\nProvisioning cuts under-5 mortality (4.9–8.8 pp)\n14-year delay to adult foraging & reproduction",
        fc=C_BG_AMBER, ec=C_AMBER, lw=1.1, title_color="#92400e", title_y_offset=0.10)

    box(0.30, 0.34, 3.29, 0.72,
        title="Multi-Generational Demographic Compounding",
        body="1.95×–3.04× within-world relative return\nCompounds monotonically over 3–6+ generations",
        fc=C_BG_TEAL, ec=C_TEAL, lw=1.2, title_color="#115e59", title_y_offset=0.10)

    arrow(1.95, 3.60, 1.95, 3.33, color=C_SLATE)
    arrow(1.95, 2.48, 1.95, 2.19, color=C_SLATE)
    arrow(1.95, 1.36, 1.95, 1.09, color=C_TEAL, lw=1.4)

    # Panel (b)
    box(4.18, 3.74, 3.78, 0.74,
        title=r"Local Observation $o \in \mathbb{R}^{1{,}140}$",
        body="Egocentric 7×7×21 spatial grid (hungry & juvenile channels)\n+ 111 internal physiological, age, inventory & seasonal features",
        fc="#ffffff", ec=C_SLATE, lw=1.1, title_color=C_NAVY, title_y_offset=0.10)

    box(4.18, 2.34, 1.78, 1.12,
        title="Frozen Backbone $A_k$",
        body="797,242 params\nConv (21→32→32)\n+ MLP (111→256)\n+ Core (256→512→256)\n→ Base logits $f_{\\mathrm{head}}(h)$",
        fc=C_BG_BLUE, ec=C_BLUE, lw=1.2, title_color=C_NAVY, title_size=7.9, body_size=6.85, title_y_offset=0.09)

    box(6.14, 2.34, 1.82, 1.12,
        title="Residual Channel",
        body="Linear $W_d x_d + b_d$\nZero-init new cue weights\n(inherited $b_d^{(0)}$ on $A_k$)\nIdentical initial policy\n(Eq. 1; Table 1)",
        fc=C_BG_TEAL, ec=C_TEAL, lw=1.2, title_color="#115e59", title_size=7.9, body_size=6.7, title_y_offset=0.09)

    circ = patches.Circle((6.07, 1.92), 0.16, facecolor="#ffffff", edgecolor=C_NAVY, linewidth=1.3, zorder=3)
    ax.add_patch(circ)
    ax.text(6.07, 1.92, "+", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_NAVY, zorder=4)

    eq_box = FancyBboxPatch(
        (4.42, 1.38), 3.30, 0.28,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#ffffff", edgecolor=C_NAVY, linewidth=0.8, zorder=3,
    )
    ax.add_patch(eq_box)
    ax.text(6.07, 1.52, r"$\ell_\theta(o) = f_{\mathrm{head}}(h_\phi(o)) + W_d x_d(o) + b_d$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0f172a", zorder=4)

    box(4.18, 0.32, 3.78, 0.84,
        title="Five Controlled Channel Subspaces (Table 1)",
        body="• 2D Hungry-child cue ($w_{\\mathrm{cue}}, b_{16}$)  • 1D Bias / 2D Sham controls\n• 3D Split cues ($h, c, b_{16}$)  • 8D Multi-distractor (6 distractors)\n• 23,783D Full head: isotropic ($\\sigma=0.02$) vs. mixed-scale ($\\sigma_{\\mathrm{cue}}=0.5$)",
        fc="#ffffff", ec=C_BORDER, lw=1.0, title_color=C_SLATE, title_size=7.7, body_size=6.85,
        title_y_offset=0.09, align="left")

    arrow(5.07, 3.72, 5.07, 3.49, color=C_BLUE)
    arrow(7.05, 3.72, 7.05, 3.49, color=C_TEAL)
    arrow(5.07, 2.32, 5.92, 1.99, color=C_BLUE)
    arrow(7.05, 2.32, 6.22, 1.99, color=C_TEAL)
    arrow(6.07, 1.75, 6.07, 1.67, color=C_NAVY, style="-|>", lw=1.1)
    arrow(6.07, 1.37, 6.07, 1.19, color=C_NAVY, style="-|>", lw=1.1)

    # Panel (c)
    box(8.55, 3.30, 3.55, 1.18,
        title="Boundary 1: Persistence & Horizon",
        body="• Direct fitness scans: 10 baselines × 25–200y\n• Equal-budget 25y×12 & mature 100–200y bins\n• Cross-horizon 2D ES (25/50/100y; 40–80 gens)\n→ Paired $n=5$ slope $t_4=4.57$ (desc. $R^2=0.83$)",
        fc=C_BG_BLUE, ec=C_BLUE, lw=1.2, title_color=C_NAVY, title_size=8.0, body_size=6.9,
        title_y_offset=0.10, align="left")

    box(8.55, 1.82, 3.55, 1.24,
        title="Boundary 2: Credit Assignment",
        body="• Frozen $A_k$ + 2D cue + $\\gamma=0.9999$ vs. 100y ES\n• Default, PopArt, civ. inheritance, ent=0, 64y MC,\n  tuning sweeps, 10× budget (400M)\n→ Civ. fails (0/3); ent=0 flips $\\Delta b<0$; ES learns",
        fc=C_BG_CORAL, ec=C_CORAL, lw=1.2, title_color="#991b1b", title_size=8.0, body_size=6.8,
        title_y_offset=0.10, align="left")

    box(8.55, 0.34, 3.55, 1.24,
        title="Boundary 3: Exploration Scale",
        body="• Direct perturbation curve ($d=23{,}766$)\n• Stability cap $\\sigma\\sqrt{d}$ forces $\\sigma\\leq 0.02$ (low SNR)\n• Oracle mixed-scale ES + split/distractor cues\n→ Local mutation scale, not fixed rules, unlocks care",
        fc=C_BG_TEAL, ec=C_TEAL, lw=1.2, title_color="#115e59", title_size=8.0, body_size=6.9,
        title_y_offset=0.10, align="left")

    arrow(8.02, 2.55, 8.51, 3.85, color=C_MUTED, lw=1.0, ls="--")
    arrow(8.02, 2.45, 8.51, 2.45, color=C_MUTED, lw=1.0, ls="--")
    arrow(8.02, 2.35, 8.51, 1.00, color=C_MUTED, lw=1.0, ls="--")

    plt.tight_layout(pad=0.25)
    out_path = out_dir / "fig0_framework.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = make_fig0()
    print("Generated", p)
