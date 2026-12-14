"""Draw the README and docs figures, in a light and a dark version.

The numbers are the recorded results (Kaggle public scores and local validation); see docs/experiments.md.
Run from the repository root:  python3 docs/figures/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", series="#257de0",
                  neutral="#9c9c9c"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d", series="#338ced",
                 neutral="#6e6e6e"),
}

# Public leaderboard MAP@5 of every uploaded version, in version order.
# Main steps are joined by the line; side branches (not carried forward) sit next to the step they came from.
PROGRESS = [
    ("v1", 0.76892, "main"), ("v1.1", 0.78436, "main"), ("v1.2", 0.78742, "main"), ("v1.3", 0.80290, "main"),
    ("v1.4", 0.82790, "main"), ("v1.5", 0.83486, "main"), ("v1.5a", 0.82998, "side"), ("v1.5b", 0.83815, "side"),
    ("v2", 0.84707, "main"), ("v2.2", 0.86495, "main"), ("v2.4", 0.86809, "main"), ("v2.5", 0.87052, "main"),
    ("v2.6", 0.87308, "main"), ("v3", 0.88238, "main"),
]
MILESTONES = {"v1": "v1 baseline", "v2": "v2 evidence fusion", "v3": "v3 final"}

# Final model, local thinned-ruler MAP@5 by type of query.
GROUPS = [
    ("All queries", 0.876),
    ("New animals", 0.957),
    ("Known animals", 0.839),
    ("Known, 10+ matched spots", 0.987),
    ("Known, 1–2 catalogue photos", 0.427),
    ("Known, no same-flank photo", 0.371),
]

# Where the right animal sits in the first-stage ranking (v2.6 audit, 6,248 known validation photos).
SHORTLIST = [("1st", 81.0), ("2nd–4th", 6.7), ("5th–10th", 3.5), ("11th–20th", 2.4), ("outside\ntop 20", 6.4)]


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, ax, t, title, caveat, name, mode):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=t["text"], pad=14)
    fig.text(0.01, 0.01, caveat, fontsize=8, color=t["muted"], ha="left", va="bottom")
    fig.savefig(OUT / f"{name}_{mode}.png", dpi=200, facecolor=t["surface"])
    plt.close(fig)


def progress(mode):
    t = THEMES[mode]
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=t["surface"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.14)
    style(ax, t)
    xs = {name: i for i, (name, _, _) in enumerate(PROGRESS)}
    main = [(xs[n], s) for n, s, kind in PROGRESS if kind == "main"]
    side = [(xs[n], s) for n, s, kind in PROGRESS if kind == "side"]
    ax.plot(*zip(*main), color=t["series"], linewidth=2, zorder=2)
    ax.scatter(*zip(*main), s=40, color=t["series"], edgecolor=t["surface"], linewidth=2, zorder=3,
               label="kept step")
    ax.scatter(*zip(*side), s=40, facecolor=t["surface"], edgecolor=t["neutral"], linewidth=2, zorder=3,
               label="side branch, not carried forward")
    placement = {"v1": ((10, -30), "left"), "v2": ((-8, 10), "right"), "v3": ((0, 12), "center")}
    for name, score, _ in PROGRESS:
        if name in MILESTONES:
            offset, ha = placement[name]
            ax.annotate(f"{MILESTONES[name]}\n{score:.3f}", (xs[name], score), xytext=offset,
                        textcoords="offset points", ha=ha, va="bottom", fontsize=9, color=t["text"],
                        fontweight="bold" if name == "v3" else "normal")
    mid = (xs["v2"] + xs["v2.2"]) / 2
    ax.annotate("learned re-ranker (v2.1)", (mid, 0.856), xytext=(14, -26), textcoords="offset points",
                ha="left", va="top", fontsize=9, color=t["muted"],
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=1))
    ax.set_xticks(range(len(PROGRESS)), [n for n, _, _ in PROGRESS])
    ax.set_ylim(0.74, 0.915)
    ax.set_xlim(-0.6, len(PROGRESS) - 0.4)
    ax.set_ylabel("Kaggle public MAP@5", color=t["muted"], fontsize=9)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(t["text"])
    finish(fig, ax, t, "Public MAP@5 of every uploaded version",
           "Public leaderboard = 30% of test photos. v1.6, v2.1, v2.3 and v2.7 were scored locally only.",
           "progress", mode)


def groups(mode):
    t = THEMES[mode]
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor=t["surface"])
    fig.subplots_adjust(left=0.27, right=0.95, top=0.85, bottom=0.14)
    style(ax, t)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    labels = [g for g, _ in GROUPS][::-1]
    values = [v for _, v in GROUPS][::-1]
    bars = ax.barh(labels, values, height=0.6, color=t["series"])
    for bar, v in zip(bars, values):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=t["text"])
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", colors=t["text"])
    finish(fig, ax, t, "v3 MAP@5 by type of query",
           "Local validation on training photos (thinned ruler), both animal halves.", "by_group", mode)


def shortlist(mode):
    t = THEMES[mode]
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor=t["surface"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.2)
    style(ax, t)
    labels = [s for s, _ in SHORTLIST]
    values = [v for _, v in SHORTLIST]
    colors = [t["neutral"], t["series"], t["series"], t["series"], t["neutral"]]
    bars = ax.bar(labels, values, width=0.6, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, color=t["text"])
    ax.text(2, 22, "ranks 2–20: what the\nre-ranker can fix (12.6%)", ha="center", fontsize=9, color=t["text"])
    ax.set_ylim(0, 95)
    ax.set_ylabel("% of known-animal queries", color=t["muted"], fontsize=9)
    ax.tick_params(axis="x", colors=t["text"])
    finish(fig, ax, t, "Rank of the right animal before re-ranking",
           "v2.6 first-stage ranking, 6,248 known-animal validation queries.", "shortlist", mode)


if __name__ == "__main__":
    for mode in THEMES:
        progress(mode)
        groups(mode)
        shortlist(mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
