"""Two-column RQ3 figure based on saved pointwise cluster intervals."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

out = Path("results/common_value_auctions/audit_4m")
t = pd.concat(
    [pd.read_csv(out / (name + ".csv"), index_col=0) for name in ["intervals", "pool"]]
)
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.18))
c = ["#007067", "#bc4c21"]


def panel(ax, title, labels, ids, colors, lim, baseline, xlabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(len(labels) - 0.55, -0.45)
    ax.set_xlim(lim)
    ax.axvline(baseline, ls="--", color="#848c91", lw=1, zorder=0)
    for i, (key, j) in enumerate(zip(ids, colors)):
        x, l, h = t.loc[key].values[:3]
        ax.errorbar(
            x, i, xerr=[[x - l], [h - x]], fmt="o", ms=5, color=c[j], lw=1.8, capsize=3
        )
        ax.text(
            h + 0.022 * (lim[1] - lim[0]),
            i,
            f"{x:+.2f}" if baseline == 0 else f"{x:.2f}",
            va="center",
            fontsize=9,
            color=c[j],
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
        )
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#bdc2c5")
    ax.tick_params(length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(xlabel, fontsize=9, labelpad=8)
    ax.grid(axis="y", lw=0.5, color="#e2e6e8")
    ax.set_axisbelow(True)


panel(
    axes[0],
    "A   What agreement predicts",
    ["Posterior mean", "Realized value"],
    ["correct E", "close E"],
    [0, 1],
    (0.4, 1.1),
    0.5,
    "AUROC for error ≤ 1",
)
axes[0].set_xticks([0.5, 0.7, 0.9])
panel(
    axes[1],
    "B   Who knows more?",
    ["Unequal noise", "One uninformed"],
    ["information_asymmetric E", "information_uninformed E"],
    [0, 1],
    (0.3, 0.7),
    0.5,
    "Accuracy for lower variance",
)
panel(
    axes[2],
    "C   Weighting by agreement",
    ["Equal noise", "Unequal noise", "One uninformed"],
    [
        "information_" + s + " change E"
        for s in ["symmetric", "asymmetric", "uninformed"]
    ],
    [0, 0, 1],
    (-0.85, 1.95),
    0,
    "Change in MAE vs. equal weights",
)
axes[2].set_xticks([-0.5, 0, 0.5, 1, 1.5])
fig.subplots_adjust(left=0.115, bottom=0.25, top=0.8, right=0.99, wspace=0.85)
fig.savefig(out / "agreement.png", dpi=230, bbox_inches="tight")
fig.savefig(out / "agreement.svg", bbox_inches="tight")
