"""Draw figures from the audit CSV files."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out = Path("results/uq_audit")


def load(name):
    with (out / name).open() as f:
        return {
            (r["setting"], r["metric"]): tuple(
                float(r[k]) for k in ["estimate", "low", "high"]
            )
            for r in csv.DictReader(f)
            if r["family"] == "all"
            and r.get("min_class", "30") == "30"
            and r.get("model", "all") == "all"
            and r["low"]
        }


targets = load("targets.csv")
summary = load("exact/summaries.csv")
settings = ["rq1", "cross", "multiturn"]
titles = ["RQ1  Individual", "RQ2  Static", "RQ2  Repeated"]
colors = ["#0c6583", "#be511b", "#776694"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bcc8cd",
        "axes.titleweight": "bold",
    }
)


def setup():
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True)
    for ax, s, t in zip(axes, settings, titles):
        ax.set_title(t, fontsize=11, pad=10)
        ax.grid(axis="y", color="#e6eaee", lw=0.8)
        ax.tick_params(length=0, pad=6)
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.075, right=0.98, wspace=0.18)
    return fig, axes


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(out / (name + "." + ext), dpi=210, bbox_inches="tight")


fig, axes = setup()
for ax, s in zip(axes, settings):
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(0.44, 0.94)
    ax.axhline(0.5, color="#939da5", ls="--", lw=1)
    ax.set_xticks([0, 1, 2], ["Shared refs", "Mean log P", "Shorter"])
    for i, key in enumerate(["same_prompt", "paired_lp", "paired_length"]):
        y, lo, hi = summary[s, key]
        ax.errorbar(
            i, y, yerr=[[y - lo], [hi - y]], capsize=4, fmt="o", color=colors[i], ms=7
        )
        ax.text(i, hi + 0.021, f"{y:.1%}", ha="center", color=colors[i], weight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
axes[0].set_ylabel("Correct pairwise choices")
save(fig, "paired")
fig, axes = setup()
for ax, s in zip(axes, settings):
    ax.set_ylim(0.39, 0.86)
    ax.set_xlim(2.75, 6.35)
    ax.set_xticks([3, 4, 5, 6])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    xs = [3, 4, 6]
    ax.plot(
        xs,
        [summary[s, "uniform" + str(i)][0] for i in xs],
        lw=0,
        marker="o",
        color="#687589",
        label="Fixed sample count",
    )
    for metric, l, col, marker in [
        ("adaptive", "Agreement routing", colors[0], "D"),
        ("matched", "Matched budget", colors[1], "s"),
        ("route_lp", "Log probability routing", colors[2], "^"),
    ]:
        y, lwr, upr = summary[s, metric]
        x = summary[s, "samples"][0] + (
            0.055 if metric == "route_lp" else -0.055 if metric == "matched" else 0
        )
        ax.errorbar(
            x, y, yerr=[[y - lwr], [upr - y]], fmt=marker, color=col, label=l, ms=5
        )
        if metric == "adaptive":
            ax.text(x, y + 0.024, f"{y:.1%}", ha="center", color=col, weight="bold")
    ax.set_xlabel("Samples per decision")
axes[0].set_ylabel("Success rate")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=4,
    frameon=False,
    fontsize=9,
)
save(fig, "sampling")
