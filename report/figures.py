"""Draw the final report's figures from the committed result files, in the style of the final slides.

Each figure redraws one results chart of the presentation with the same data, names, colors and value labels, so the
report and the slides show the same thing. Every value is read from `results/`; nothing is typed in by hand.

    rank_bins.pdf   where B ranks each credited paper (RQ1)    results/rq1_credited_ranks_B.csv          (slide 8)
    auc.pdf         the two AUCs on core shortlists, C vs D    results/stats_auc.csv                     (slide 10)
    forest.pdf      core Recall@20 of every condition          results/stats_summary.csv, stats_comparisons.csv (slide 13)

Usage (from the repository root):
    uv run python report/figures.py            # writes report/figures/*.pdf
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

# The slide theme's colors (theme1.xml of the deck): text, navy, blue, orange, gray, muted gray.
TEXT, NAVY, BLUE, ORANGE, GRAY, MUTED = "#262626", "#1F4E79", "#2E75B6", "#C55A11", "#8C8C8C", "#595959"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": "#BFBFBF", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,  # embed TrueType so the text stays selectable in the PDF
})




def rank_bins():
    """RQ1: share of credited (question, paper) pairs by B's rank bin, core and subfield."""
    r = pd.read_csv(RESULTS / "rq1_credited_ranks_B.csv")
    share = pd.crosstab(r.kind, r.bin, normalize="index").loc[["subfield", "core"], ["1 to 20", "21 to 100", "beyond 100"]]
    names = ["Ranks 1 to 20 (found)", "Ranks 21 to 100 (a reranker can fix)", "Beyond 100 (only retrieval can fix)"]
    fig, ax = plt.subplots(figsize=(6.2, 2.0))
    left = np.zeros(2)
    for col, color, name in zip(share.columns, [NAVY, BLUE, ORANGE], names):
        vals = share[col].to_numpy() * 100
        ax.barh(["Subfield", "Core"], vals, left=left, color=color, height=0.62, label=name)
        for i, v in enumerate(vals):
            ax.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=9)
        left += vals
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8, handlelength=1)
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=TEXT)
    return fig



def auc():
    """RQ2: the chance a credited paper outscores a rejected or an unlabeled paper of B's core shortlist, C vs D."""
    a = pd.read_csv(RESULTS / "stats_auc.csv").query("kind == 'core'").set_index("condition")
    cols = ["credited > rejected", "credited > unlabeled"]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    for dx, cond, color, name in [(-0.2, "C", GRAY, "C: untrained"), (0.2, "D", ORANGE, "D: trained")]:
        vals = a.loc[cond, cols].to_numpy(dtype=float)
        bars = ax.bar(x + dx, vals, 0.4, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=2, fontsize=8, color=TEXT)
    ax.set_xticks(x, ["Credited beats rejected", "Credited beats unlabeled"])
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    return fig



def forest():
    """Core Recall@20 of every condition: dot = held-out mean, bar = 95% interval, dashed line = B."""
    rows = [  # (condition, label, color): gray baselines, navy planned rerankers, blue second round, orange best
        ("A", "A  BM25", GRAY), ("B", "B  frozen 4B retriever", GRAY),
        ("C", "C  + 0.6B reranker, untrained", NAVY), ("D", "D  + 0.6B reranker, trained", NAVY),
        ("E", "E  + mined negatives", NAVY), ("C4B", "C4B  + 4B reranker, untrained", BLUE),
        ("Fuse_B_C4B", "B + C4B, scores fused", BLUE), ("RQ3_4B", "RQ3_4B  trained 4B retriever", BLUE),
        ("Fuse_rq3_4b_C4B", "Pipeline: RQ3_4B + C4B, fused", ORANGE),
    ]
    s = pd.read_csv(RESULTS / "stats_summary.csv").query("metric == 'recall@20' and kind == 'core'").set_index("condition")
    c = pd.read_csv(RESULTS / "stats_comparisons.csv")
    gain = c[(c.a == "B") & (c.b == "Fuse_rq3_4b_C4B") & (c.kind == "core") & (c.metric == "recall@20")].iloc[0]

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for i, (cond, label, color) in enumerate(rows):
        y = len(rows) - 1 - i
        m, lo, hi = s.loc[cond, ["mean", "lo", "hi"]]
        best = cond == "Fuse_rq3_4b_C4B"
        ax.plot([lo, hi], [y, y], color=color, lw=2.2 if best else 1.6, solid_capstyle="butt")
        ax.plot(m, y, "o", color=color, ms=8 if best else 6)
        ax.text(0.135, y, label, ha="right", va="center", color=color, fontsize=9, fontweight="bold" if best else None)
        ax.text(0.565, y, f"{m:.3f} [{lo:.3f}, {hi:.3f}]", ha="left", va="center", color=color, fontsize=9,
                fontweight="bold" if best else None)
    ax.axvline(s.loc["B", "mean"], color=MUTED, ls="--", lw=0.8)
    ax.text(s.loc["B", "mean"] + 0.006, -0.75,
            f"{gain['diff']:+.3f} over B  [{gain.lo:+.3f}, {gain.hi:+.3f}]",
            ha="left", va="center", color=ORANGE, fontsize=9, fontweight="bold")
    ax.set_xlim(0.15, 0.55)
    ax.set_ylim(-1.2, len(rows) - 0.4)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax.xaxis.tick_top()
    ax.set_yticks([])
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.spines["top"].set_visible(True)
    ax.text(0.135, len(rows) - 0.1, "Recall@20, core questions (207)", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.text(0.565, len(rows) - 0.1, "mean [95% interval]", ha="left", va="bottom", color=MUTED, fontsize=8)
    fig.subplots_adjust(left=0.34, right=0.73, top=0.9, bottom=0.03)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in [rank_bins, auc, forest]:
        fig = make()
        if make is not forest:
            fig.tight_layout()
        fig.savefig(OUT / f"{make.__name__}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{make.__name__}.pdf")
