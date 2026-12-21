"""Cross agreement tolerances with assessment targets on common valid cases and cells."""

from collections import defaultdict
import csv
import numpy as np
from uq_decisions import weights, out
from rq1_paper_eval import joint, MODELS, GAMES

results = {}


def cell(setting, g, m, valid, strict, loose, scores, t):
    labels = [strict[valid], loose[valid]]
    small = min(min(y.sum(), len(y) - y.sum()) for y in labels)
    if not small:
        return
    w = weights(g, len(valid) // t, t)[:, valid]
    record = {}
    for name, x in scores.items():
        _, idx = np.unique(x[valid], return_inverse=True)
        matrix = np.eye(idx.max() + 1)[idx] if idx.max() < 150 else None
        for key, y in zip(["strict", "payoff"], labels):
            if matrix is None:
                record[key + "_" + name] = joint.weighted_auc(x[valid], y, w)
                continue
            pos = w @ (matrix * y[:, None])
            neg = w @ (matrix * (1.0 - y[:, None]))
            with np.errstate(invalid="ignore"):
                record[key + "_" + name] = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(
                    1
                ) / (pos.sum(1) * neg.sum(1))
    for key in ["strict", "payoff"]:
        record[key + "_gain"] = record[key + "_rounded"] - record[key + "_exact"]
        for col in ["rounded", "exact"]:
            record[key + "_" + col + "_vs_ent"] = (
                record[key + "_" + col] - record[key + "_ent"]
            )
    record["interaction"] = record["payoff_gain"] - record["strict_gain"]
    results[setting, g, m] = small, record


for setting in ["rq1", "cross", "multiturn"]:
    for g in [x[0] for x in GAMES[2:]] if setting == "rq1" else ["cournot", "bertrand"]:
        tag = (
            g
            if setting == "rq1"
            else ("singleturn" if setting == "cross" else setting) + "_" + g
        )
        d = np.load(out / (tag + ".npz"))
        z = np.load(out / ("precision_" + tag + ".npz"))
        n = d["y"].shape[1]
        t = 5 if setting == "multiturn" else 1
        k = 1 if setting == "rq1" else 2
        a = {
            label: z[label].reshape(5, n, t, k, 6, 6)[..., 0, 1:].sum(-1) / 5
            for label in ["exact", "rounded"]
        }
        a["ent"] = d["ent"].reshape(5, n, t, k)
        hit = z["strict"].reshape(5, n, t, k, 6)
        valid = d["valid"].reshape(5, n, t, k, 6).astype(bool)
        if k == 2:
            for label, x in a.items():
                a[label] = np.stack(
                    [
                        np.stack(
                            [
                                joint.midrank(x[i, :, j, :].ravel()).reshape(n, 2)
                                for j in range(t)
                            ],
                            axis=1,
                        )
                        for i in range(5)
                    ]
                )
        if setting == "cross":
            cross = np.load(out / ("cross_" + g + ".npz"))["y"]
        for i, (m, _) in enumerate(MODELS):
            if k == 1:
                reg = d["reg"][i, :, 0]
                cell(
                    setting,
                    g,
                    m,
                    np.isfinite(reg),
                    d["y"][i, :, 0],
                    reg <= 0.001,
                    {l: x[i].ravel() for l, x in a.items()},
                    1,
                )
                continue
            for j, (b, _) in enumerate(MODELS):
                if setting != "cross" and i != j:
                    continue
                y = (
                    cross[i, j, :, 0, 0]
                    if setting == "cross"
                    else d["y"][i, ..., 0].ravel()
                ).astype(bool)
                strict = (hit[i, :, :, 0, 0] & hit[j, :, :, 1, 0]).ravel()
                keep = (valid[i, :, :, 0, 0] & valid[j, :, :, 1, 0]).ravel()
                cell(
                    setting,
                    g,
                    m + "__" + b,
                    keep,
                    strict,
                    y,
                    {
                        l: ((x[i, :, :, 0] + x[j, :, :, 1]) / 2).ravel()
                        for l, x in a.items()
                    },
                    t,
                )
with (out / "targets.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(
        [
            "setting",
            "family",
            "min_class",
            "cells",
            "metric",
            "estimate",
            "low",
            "high",
            "defined",
        ]
    )
    for s in ["rq1", "cross", "multiturn"]:
        for g in ["all", *sorted(set(k[1] for k in results if k[0] == s))]:
            for limit in [1, 30]:
                sel = [
                    rr
                    for (t, h, m), (small, rr) in results.items()
                    if t == s and g in ["all", h] and small >= limit
                ]
                if not sel:
                    continue
                for name in sel[0]:
                    vals = np.array([r[name] for r in sel])
                    # Retain the identical set of cells in every defined replicate.
                    z = vals.mean(0)
                    wr.writerow(
                        [
                            s,
                            g,
                            limit,
                            len(vals),
                            name,
                            z[0],
                            *np.nanquantile(z[1:], [0.025, 0.975]),
                            np.isfinite(z[1:]).sum(),
                        ]
                    )
