import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MultipleLocator

OUTPUT_DIR = "figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

STYLE = {
    "navy":     "#0077BB",
    "coral":    "#CC3311",
    "teal":     "#009988",
    "amber":    "#EE7733",
    "sage":     "#228833",
    "navy_lt":  "#66AADD",
    "teal_lt":  "#55CCBB",
    "coral_dk": "#992200",
    "teal_dk":  "#007766",
    "navy_dk":  "#005588",
    "amber_dk": "#BB5500",
    "sage_dk":  "#115522",
    "chance":   "#BBBBBB",
    "grid":     "#EBEBEB",
    "spine":    "#BBBBBB",
    "text":     "#1A1A1A",
    "subtext":  "#555555",
}

import matplotlib.font_manager as fm
_available = {f.name for f in fm.fontManager.ttflist}
_serif_candidates = ["Times New Roman", "cmr10"]
FONT_SERIF = next((f for f in _serif_candidates if f in _available), "serif")
_sans_pref = ["Helvetica Neue", "Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"]
FONT_SANS  = next((f for f in _sans_pref if f in _available or f in ("sans-serif",)), "DejaVu Sans")
_mathtext_fontset = "stix" if "Times New Roman" in _available else "cm"

plt.rcParams.update({
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
    "savefig.facecolor":   "white",
    "figure.dpi":          150,
    "savefig.dpi":         600,
    "savefig.bbox":        "tight",
    "savefig.pad_inches":  0.12,
    "font.family":         "serif",
    "font.serif":          ["Times New Roman","cmr10","Computer Modern Roman",
                            "DejaVu Serif","Palatino Linotype","Georgia","serif"],
    "font.size":           9,
    "text.color":          STYLE["text"],
    "mathtext.fontset":    _mathtext_fontset,
    "axes.labelsize":      10,
    "axes.titlesize":      11,
    "axes.titleweight":    "bold",
    "axes.labelcolor":     STYLE["text"],
    "axes.titlecolor":     STYLE["text"],
    "axes.titlepad":       7,
    "axes.linewidth":      0.7,
    "axes.edgecolor":      STYLE["spine"],
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.spines.left":    True,
    "axes.spines.bottom":  True,
    "xtick.color":         STYLE["subtext"],
    "ytick.color":         STYLE["subtext"],
    "xtick.labelsize":     8.5,
    "ytick.labelsize":     8.5,
    "xtick.direction":     "out",
    "ytick.direction":     "out",
    "xtick.major.size":    3.5,
    "ytick.major.size":    3.5,
    "xtick.major.width":   0.7,
    "ytick.major.width":   0.7,
    "axes.grid":           True,
    "axes.axisbelow":      True,
    "grid.color":          STYLE["grid"],
    "grid.linestyle":      "-",
    "grid.linewidth":      0.55,
    "grid.alpha":          1.0,
    "lines.linewidth":     1.8,
    "lines.markersize":    5.5,
    "legend.fontsize":     8,
    "legend.frameon":      True,
    "legend.framealpha":   0.92,
    "legend.edgecolor":    STYLE["spine"],
    "legend.facecolor":    "white",
    "legend.labelcolor":   STYLE["text"],
    "legend.borderpad":    0.4,
    "legend.labelspacing": 0.3,
})

C = {
    "fb":    STYLE["navy"],
    "tb":    STYLE["teal"],
    "lstm":  STYLE["navy"],
    "mamba1": STYLE["sage"],
    "mamba2": STYLE["teal"],
    "trans": STYLE["amber"],
    "fixed": STYLE["sage"],
    "naive": STYLE["coral"],
    "chance": STYLE["chance"],
}

def _style_ax(ax, grid_axis="y"):
    ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(STYLE["spine"])
    ax.spines["left"].set_visible(True);   ax.spines["left"].set_color(STYLE["spine"])
    ax.grid(True,  axis=grid_axis, color=STYLE["grid"], linewidth=0.55, linestyle="-")
    ax.grid(False, axis="x" if grid_axis == "y" else "y")
    ax.set_axisbelow(True)

def _style_ax_h(ax):
    ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(STYLE["spine"])
    ax.spines["left"].set_visible(True);   ax.spines["left"].set_color(STYLE["spine"])
    ax.grid(True, axis="x", color=STYLE["grid"], linewidth=0.55, linestyle="-")
    ax.grid(False, axis="y"); ax.set_axisbelow(True)

def _panel_label(ax, label, x=0.03, y=0.97):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=STYLE["text"], fontfamily="serif")

def _annot(ax, text, xy, xytext, color, fontsize=8.0, rad=0.20):
    ax.annotate(
        text, xy=xy, xytext=xytext, fontsize=fontsize,
        fontstyle="italic", color=color, fontfamily="serif",
        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9,
                        connectionstyle=f"arc3,rad={rad}", mutation_scale=8),
        bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.1",
                  fc="white", ec=color, alpha=0.85, linewidth=0.7),
        zorder=10)

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, facecolor="white", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  OK {name}")


# ── Fig 1: Training curves ────────────────────────────────────────────────────
# CHECK: all correct. Mean±std bands, markers, LSTM annotation in lower-right.
def fig01():
    steps = np.array([0, 500, 1000, 1500, 2000, 2500, 3000])
    data = {
        "Transformer 1L": {
            "fb": np.array([[0,.863,1,1,1,1,1],[0,.626,.751,.721,.797,.823,.897],[0,.370,.544,.642,.574,.683,.788]]),
            "tb": np.array([[0,.701,.762,.693,.813,.738,.793],[0,.449,.718,.749,.847,1,1],[0,.563,.801,.799,.805,.748,.823]]),
        },
        "Transformer 2L": {
            "fb": np.array([[0,.938,1,1,1,1,1],[0,.695,1,1,1,1,1],[0,.859,.975,.976,.980,.976,1]]),
            "tb": np.array([[.143,.918,1,1,1,1,1],[0,.665,.830,.882,.944,1,1],[0,.933,.973,.980,.992,1,1]]),
        },
        "LSTM 2L": {
            "fb": np.array([[0,.273,.395,.544,1,1,1],[0,.614,1,1,1,1,1],[0,.309,.791,.976,1,1,.989]]),
            "tb": np.array([[0,.279,.313,.479,1,1,1],[0,.823,1,1,1,1,1],[0,.290,1,.988,1,1,1]]),
        },
    }
    arch_colors = {
        "Transformer 1L": STYLE["amber"],
        "Transformer 2L": STYLE["teal"],
        "LSTM 2L":        STYLE["navy"],
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, constrained_layout=True)

    for idx, (ax, (arch, d)) in enumerate(zip(axes, data.items())):
        c = arch_colors[arch]
        fbm, fbs = d["fb"].mean(0), d["fb"].std(0)
        tbm, tbs = d["tb"].mean(0), d["tb"].std(0)

        ax.fill_between(steps, tbm-tbs, tbm+tbs, alpha=0.10, color=c, linewidth=0)
        ax.fill_between(steps, fbm-fbs, fbm+fbs, alpha=0.16, color=c, linewidth=0)
        ax.plot(steps, tbm, "--", color=c, lw=1.6, alpha=0.70,
                marker="o", markersize=5.5, markerfacecolor="white",
                markeredgecolor=c, markeredgewidth=1.6, label="TrueBelief", zorder=4)
        ax.plot(steps, fbm, "-",  color=c, lw=2.0, alpha=0.95,
                marker="s", markersize=5.5, markerfacecolor="white",
                markeredgecolor=c, markeredgewidth=1.6, label="FalseBelief", zorder=5)

        ax.set_title(arch, fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Training steps", fontsize=10)
        ax.set_xticks([0,1000,2000,3000]); ax.set_xticklabels(["0","1k","2k","3k"], fontsize=8.5)
        ax.set_ylim(-0.04, 1.12); ax.set_yticks([0,.25,.5,.75,1])
        _style_ax(ax, grid_axis="y")
        _panel_label(ax, ["A","B","C"][idx])

    axes[0].set_ylabel("Accuracy (mean ± std, 3 seeds)", fontsize=10)



    handles = [
        Line2D([0],[0], color="#333", lw=2.0, ls="-",  marker="s", markersize=5.5,
               markerfacecolor="white", markeredgecolor="#333", markeredgewidth=1.6,
               label="FalseBelief (mean ± std)"),
        Line2D([0],[0], color="#333", lw=1.6, ls="--", marker="o", markersize=5.5,
               markerfacecolor="white", markeredgecolor="#333", markeredgewidth=1.6,
               label="TrueBelief (mean ± std)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.07), frameon=True,
               framealpha=0.92, edgecolor=STYLE["spine"], fontsize=8.5)
    save(fig, "exp02_training_curves.pdf")


# ── Fig 2: Mechanistic probing ────────────────────────────────────────────────
#      so it cannot overlap Head 1 bars (which are centred at x=1).
def fig02():
    pos_accs = [
        .515,.488,.475,.488,.448,.487,.513,.468,.655,.537,.540,.515,.507,.705,.495,.738,
        .827,.627,.793,.733,.843,1,.812,.878,.837,1,1,1,1,1,1,1,1,1,1,1,
        np.nan,np.nan,np.nan,np.nan,
    ]
    pa = np.array(pos_accs); px = np.arange(len(pa), dtype=float); valid = ~np.isnan(pa)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    ax1, ax2, ax3 = axes

    # Panel A ── Linear Probing
    ck = ["Embedding", "Post-Attn", "Post-MLP"]
    ba = [1, 1, 1]; aa = [.254, .432, .494]
    x_a = np.arange(3); bw = 0.32

    ax1.bar(x_a - bw/2, ba, width=bw*0.9, color=STYLE["navy"],  alpha=0.85,
            edgecolor=STYLE["navy_dk"], linewidth=0.5, zorder=3, label="Belief type")
    ax1.bar(x_a + bw/2, aa, width=bw*0.9, color=STYLE["teal"],  alpha=0.85,
            edgecolor=STYLE["teal_dk"], hatch="///", linewidth=0.5, zorder=3,
            label="Answer ID")

    for xi, bv in enumerate(ba):
        ax1.text(xi - bw/2, bv+.020, f"{bv:.2f}", ha="center",
                 fontsize=8, fontweight="bold", color=STYLE["navy_dk"])
    for xi, av in enumerate(aa):
        ax1.text(xi + bw/2, av+.020, f"{av:.3f}", ha="center",
                 fontsize=8, color=STYLE["teal_dk"])

    ax1.axhline(.5,  color=STYLE["subtext"], lw=0.8, ls=":", alpha=0.55, zorder=2)
    ax1.axhline(.25, color=STYLE["subtext"], lw=0.8, ls=":", alpha=0.55, zorder=2)
    ax1.set_xticks(x_a); ax1.set_xticklabels(ck, fontsize=8.5)
    ax1.set_xlim(-0.55, 2.55); ax1.set_ylim(0, 1.30); ax1.set_yticks([0,.25,.5,.75,1])
    ax1.set_ylabel("Probe accuracy (5-fold CV)", fontsize=10)
    ax1.set_title("Linear Probing", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)
    _panel_label(ax1, "A"); _style_ax(ax1, grid_axis="y")

    # Panel B ── Positional Probing (real data)
    ax2.plot(px[valid], pa[valid], color=STYLE["navy"], lw=1.8, zorder=3)
    ax2.plot(px[valid], pa[valid], "o", color=STYLE["navy"], markersize=4.5,
             markerfacecolor="white", markeredgewidth=1.5, zorder=4, alpha=0.8)
    ax2.axhline(.65, color=STYLE["chance"], lw=1.2, ls="--",
                label="Threshold (0.65)", zorder=2)
    ax2.axvline(8, color=STYLE["coral"], lw=1.0, ls=":", zorder=2)
    ax2.scatter([8], [pa[8]], color=STYLE["coral"], s=50, zorder=5,
                edgecolors="white", linewidths=1.4)
    ax2.fill_between(px[valid], .65, pa[valid], where=(pa[valid] >= .65),
                     alpha=0.09, color=STYLE["navy"], linewidth=0)
    _annot(ax2, "Position 8\n(departure token)",
           xy=(8, pa[8]), xytext=(16, pa[8]-.17), color=STYLE["coral"])
    ax2.set_xlabel("Token position", fontsize=10)
    ax2.set_ylabel("Belief-type probe accuracy", fontsize=10)
    ax2.set_title("Positional Probing", fontsize=11, fontweight="bold")
    ax2.set_ylim(.28, 1.08); ax2.set_xlim(-.5, 36.5); ax2.set_xticks([0,8,15,25,35])
    ax2.legend(loc="upper right", fontsize=8)
    _panel_label(ax2, "B"); _style_ax(ax2, grid_axis="y")

    # Panel C ── Head Ablation
    # so it is completely clear of Head 1 bars at x=1 ± 0.135.
    heads = ["Head 0\n(FB-specific)", "Head 1\n(general)"]
    dfb = [.622, .575]; dtb = [.053, .607]
    x_c = np.arange(2); bw3 = 0.30

    ax3.bar(x_c - bw3/2, dfb, width=bw3*0.9, color=STYLE["navy"], alpha=0.85,
            edgecolor=STYLE["navy_dk"], linewidth=0.5, zorder=3, label="FB drop")
    ax3.bar(x_c + bw3/2, dtb, width=bw3*0.9, color=STYLE["teal"], alpha=0.85,
            edgecolor=STYLE["teal_dk"], hatch="///", linewidth=0.5, zorder=3,
            label="TB drop")

    for xi, fb in enumerate(dfb):
        ax3.text(xi - bw3/2, fb+.018, f"+{fb:.3f}", ha="center",
                 fontsize=8, fontweight="bold", color=STYLE["navy_dk"])
    for xi, tb in enumerate(dtb):
        ax3.text(xi + bw3/2, tb+.018, f"+{tb:.3f}", ha="center",
                 fontsize=8, color=STYLE["teal_dk"])

    ax3.axhline(.05, color=STYLE["chance"], lw=0.9, ls="--", label="5pp threshold")

    # Label sits to the LEFT of Head 0 FB bar (which is at x = 0 - 0.135 = -0.135).
    # xytext=(-0.45, 0.50) puts the box in the left margin, clear of both heads.
    # Arrow curves right-and-up to the top of the Head 0 FB bar.
    _annot(ax3, "Head 0: large FB drop\nsmall TB drop →\nFB-specialist",
           xy=(0 - bw3/2, .622), xytext=(0.0, 0.75),
           color=STYLE["navy"], rad=-0.25, fontsize=8)

    ax3.set_xticks(x_c); ax3.set_xticklabels(heads, fontsize=8.5)
    ax3.set_xlim(-0.65, 1.55)   # left margin added to accommodate annotation
    ax3.set_ylabel("Accuracy drop (mean ablation)", fontsize=10)
    ax3.set_title("Head Ablation", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, .88)
    ax3.legend(loc="upper right", fontsize=8)
    _panel_label(ax3, "C"); _style_ax(ax3, grid_axis="y")

    save(fig, "exp08_mechanistic.pdf")


# ── Fig 3: Scaling laws ───────────────────────────────────────────────────────
# The |——| in this figure are error bars (capsize lines) on the F3 grouped bars.
# They show ± 1 std across 3 seeds. Consistent with standard academic practice.
def fig03():
    scales = ["Nano\n9k","Micro\n209k","Small\n1.2M","Medium\n6.4M","Large\n37.9M"]
    x = np.arange(5); bw = 0.32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)

    ax1.bar(x, [1.0]*5, width=0.55, color=STYLE["coral"], alpha=0.85,
            edgecolor="none", zorder=3)
    for xi in range(5):
        ax1.text(xi, 1.032, "1.000", ha="center", fontsize=8,
                 fontweight="bold", color=STYLE["coral_dk"])
    ax1.axhline(.333, color=STYLE["chance"], lw=1.2, ls="--",
                label="Chance (0.333)", zorder=2)
    ax1.set_xticks(x); ax1.set_xticklabels(scales, fontsize=8.5)
    ax1.set_xlim(-0.6, 4.6); ax1.set_ylabel("Shortcut exploitation rate", fontsize=10)
    ax1.set_ylim(0, 1.28); ax1.set_yticks([0,.333,.5,.75,1])
    ax1.set_yticklabels(["0","0.33\n(chance)","0.50","0.75","1.00"], fontsize=8.5)
    ax1.set_title("Shortcut is Universal\n(3 seeds, mean ± 0.000)",
                  fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)
    _panel_label(ax1, "A"); _style_ax(ax1, grid_axis="y")

    fbm = [0.517,0.495,0.687,0.780,1]; tbm = [0.443,0.511,0.684,0.780,1]
    fbs = [0.030,0.064,0.221,0.219,0]; tbs = [0.011,0.006,0.227,0.200,0]

    ax2.bar(x - bw/2, fbm, width=bw*0.9, color=STYLE["navy"], alpha=0.85,
            edgecolor="none", zorder=3, label="FalseBelief")
    ax2.bar(x + bw/2, tbm, width=bw*0.9, color=STYLE["teal"], alpha=0.85,
            edgecolor="none", zorder=3, label="TrueBelief")

    for xi, (fm, fe) in enumerate(zip(fbm, fbs)):
        ax2.errorbar(xi-bw/2, fm, yerr=fe, fmt="none",
                     ecolor=STYLE["navy_dk"], capsize=3, elinewidth=0.9, zorder=5)
    for xi, (tm, te) in enumerate(zip(tbm, tbs)):
        ax2.errorbar(xi+bw/2, tm, yerr=te, fmt="none",
                     ecolor=STYLE["teal_dk"], capsize=3, elinewidth=0.9, zorder=5)

    ax2.axhline(.5, color=STYLE["chance"], lw=1.2, ls="--", label="Chance", zorder=2)
    for xi, (fm, fs) in enumerate(zip(fbm, fbs)):
        if 0 < fm < .95 and fs > .10:
            ax2.text(xi, fm+fs+.05, "†", ha="center", fontsize=12,
                     color=STYLE["navy"])
    _annot(ax2, "3/3 seeds solve\nat Large scale",
           xy=(4, 1), xytext=(2.6, 1.2), color=STYLE["sage"])
    ax2.set_xticks(x); ax2.set_xticklabels(scales, fontsize=8.5)
    ax2.set_xlim(-0.6, 4.6)
    ax2.set_ylabel("4-character dual-agent accuracy", fontsize=10)
    ax2.set_ylim(0, 1.40)
    ax2.set_title("Dual-Agent Phase Transition (3 seeds)\n† = 1/3 seeds solve",
                  fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)
    _panel_label(ax2, "B"); _style_ax(ax2, grid_axis="y")

    save(fig, "exp09_scaling.pdf")


def fig04():
    """
    Benchmark comparison bar chart.
    Shortcut rate: Naive=1.000, ToMi=0.412, Hi-ToM=0.511, Fixed=0.320
    Saved as: exp10_11_benchmark_comparison.pdf
    """
    benchmarks = ["Naive\n(ours)", "ToMi\n(Le et al.\n2019)", "Hi-ToM\n(Wu et al.\n2023)", "Fixed\n(ToMForge)"]
    rates      = [1.000, 0.412, 0.511, 0.320]
    colors     = [STYLE["coral"], STYLE["amber"], STYLE["amber"], STYLE["sage"]]

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    x = np.arange(len(benchmarks))

    bars = ax.bar(x, rates, width=0.52, color=colors, alpha=0.85,
                  edgecolor=[STYLE["coral_dk"], STYLE["amber_dk"],
                              STYLE["amber_dk"], STYLE["sage_dk"]],
                  linewidth=0.7, zorder=3)

    ax.axhline(0.333, color=STYLE["chance"], lw=1.4, ls="--",
               label="Random chance (0.333)", zorder=2)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2,
                rate + 0.025, f"{rate:.3f}",
                ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=9)
    ax.set_ylabel("First-container shortcut rate (FB questions)", fontsize=10)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.333, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.333\n(chance)", "0.50", "0.75", "1.00"], fontsize=8.5)
    ax.set_title("Positional Shortcut Rate Across Benchmarks\n"
                 "ToMForge is the only format at chance level",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    _style_ax(ax, grid_axis="y")

    save(fig, "exp10_11_benchmark_comparison.pdf")


# ── Run ────────────────────────────────────────────────────────────────────────

def fig05():
    # All 7 architectures ordered by empirical d (largest positive → most negative)
    # Exp04 data (Transformers) + Exp13-v2 (Kaggle T4: Mamba-1, Mamba-2, LSTM)
    models = [
        "LSTM 2L\n(62k)",
        "Mamba-1 Small\n(138k)",
        "Mamba-1 Tiny\n(24k)",
        "Mamba-2 Small\n(148k)",
        "Mamba-2 Tiny\n(27k)",
        "Transformer 2L\n(9k)",
        "Transformer 1L\n(5k)",
    ]
    gaps = [110,  40,  50,  40, -10, -100, -180]
    sds  = [ 74,  52,  85,  84,  32,  320,  789]
    sigs = ["p<0.01**", "p=0.018*", "p=0.048*",
            "p=0.084", "p=0.828",
            "p=0.826", "p=0.756"]
    dvs  = [1.49, 0.77, 0.59, 0.47, -0.32, -0.31, -0.23]
    bar_colors = [
        C["lstm"],          # LSTM
        C["mamba1"],         # Mamba-1 Small
        C["mamba1"],         # Mamba-1 Tiny
        C["mamba2"],     # Mamba-2 Small
        C["mamba2"],     # Mamba-2 Tiny
        C["trans"],         # Transformer 2L
        C["trans"],         # Transformer 1L
    ]

    X_LEFT  = -1500
    X_RIGHT =  1100

    fig, ax = plt.subplots(figsize=(9.5, 5.6), constrained_layout=True)
    y = np.arange(len(models))

    for i, (g, bc) in enumerate(zip(gaps, bar_colors)):
        ax.barh(i, g, height=0.46,
                color=bc, alpha=0.82, edgecolor="none", zorder=3)

    for i, (g, sd) in enumerate(zip(gaps, sds)):
        lo = max(g - sd, X_LEFT + 50)
        hi = min(g + sd, X_RIGHT - 50)
        ax.errorbar(g, i, xerr=[[g - lo], [hi - g]],
                    fmt="none", ecolor=STYLE["subtext"],
                    capsize=3.5, elinewidth=0.9, zorder=4)

    ax.axvline(0, color=STYLE["subtext"], lw=1.2, zorder=4)

    for i, (g, sd, sig, d) in enumerate(zip(gaps, sds, sigs, dvs)):
        if g >= -30:
            xpos, ha, yoff = max(g, 0) + max(sd, 50) + 20, "left", 0.0
        else:
            if (g + sd) > 200:
                xpos, ha, yoff = 55, "left", -0.28
            else:
                xpos, ha, yoff = g - sd - 20, "right", 0.0
        ax.text(xpos, i + yoff,
                f"{g:+d}   {sig}   d={d:.2f}",
                va="center", ha=ha, fontsize=8.0, color=STYLE["text"])

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=8.8)
    ax.set_xlabel(
        "Mean convergence gap (steps)\n"
        "Positive = TrueBelief learned before FalseBelief",
        fontsize=10)
    ax.set_xlim(X_LEFT, X_RIGHT)
    ax.set_title(
        "Architecture-Dependent Developmental Ordering\n"
        "10 seeds per architecture, one-tailed t-test + Wilcoxon",
        fontsize=11, fontweight="bold")

    bracket_x, label_x = 850, 885
    for (y0, y1), label, lc in [
        ((-0.24, 0.24),  "LSTM",        C["lstm"]),
        ((0.76,  2.24),  "Mamba-1",     C["mamba1"]),
        ((2.76,  4.24),  "Mamba-2",     C["mamba2"]),
        ((4.76,  6.24),  "Transformer", C["trans"]),
    ]:
        ax.annotate("", xy=(bracket_x, y0), xytext=(bracket_x, y1),
                    arrowprops=dict(arrowstyle="-", color=lc, lw=2.5))
        ax.text(label_x, (y0 + y1) / 2, label,
                va="center", ha="left", fontsize=8,
                color=lc, fontweight="bold")

    ax.annotate("", xy=(-1280, 0.0), xytext=(-1280, 6.0),
                arrowprops=dict(arrowstyle="<->", color=STYLE["subtext"], lw=1.2))
    ax.text(-1390, 3, "Sequential\nconstraint\nincreases",
            va="center", ha="center", fontsize=8.0,
            color=STYLE["subtext"], rotation=90)

    _style_ax_h(ax)
    save(fig, "exp13_mamba_gradient.pdf")


print(f"Generating → {os.path.abspath(OUTPUT_DIR)}/\n")
print("1/5  exp02_training_curves.pdf")
fig01()
print("2/5  exp08_mechanistic.pdf")
fig02()
print("3/5  exp09_scaling.pdf")
fig03()
print("4/5  exp10_11_benchmark_comparison.pdf")
fig04()
print("5/5  exp13_mamba_gradient.pdf")
fig05()
print("\nAll done. Copy to paper/figures/:")
print(f"  Figures saved to figures/ — include in paper with \\includegraphics")
