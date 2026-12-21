"""Matched comparisons for exact agreement, rounding compatibility and entailment."""

import numpy as np
import csv
from collections import defaultdict
from uq_decisions import out, weights, GAMES, MODELS
from rq1_paper_eval import joint
from uq_audit_data import read, root

data = defaultdict(dict)
old = defaultdict(list)
with (out / "precision_counts.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(
        [
            "name",
            "extra_1pct_matches",
            "round_compatible",
            "valid_originals",
            "strict_misses",
            "round_compatible_misses",
        ]
    )
    for file in sorted(out.glob("precision_*.npz")):
        g = file.stem[len("precision_") :]
        z = np.load(file)
        d = np.load(out / (g + ".npz"))
        correct = (d["y"] if g in dict(GAMES) else z["strict"]).reshape(-1, 6)[:, 0]
        valid = d["valid"].reshape(-1, 6)[:, 0]
        miss = (valid == 1) & (correct == 0)
        wr.writerow(
            [
                g,
                z["extra"].sum(),
                z["consistent"].sum(),
                int(valid.sum()),
                miss.sum(),
                (miss & z["compatible"].reshape(-1, 6)[:, 0]).sum(),
            ]
        )
for fn in ["singleturn_profiles", "multiturn_turns"]:
    for r in read(root / "evaluation" / (fn + ".jsonl.gz")):
        old[r["family"], r.get("pair", r.get("pairing")), fn].append(
            (
                r.get("instance", r.get("trajectory")),
                r.get("turn"),
                r["nash_by_tolerance"]["0"]
                if r["family"] != "normal_form"
                else r["nash"],
            )
        )
for s in ["rq1", "cross", "multiturn"]:
    for g in dict(GAMES) if s == "rq1" else ["normal_form", "cournot", "bertrand"]:
        tag = g if s == "rq1" else ("singleturn" if s == "cross" else s) + "_" + g
        d = np.load(out / (tag + ".npz"))
        discrete = g in ("normal_form", "bayesian_normal_form", "colonel_blotto")
        z = None if discrete else np.load(out / ("precision_" + tag + ".npz"))
        roles = 1 if s == "rq1" else 2
        n = d["y"].shape[1]
        t = 5 if s == "multiturn" else 1
        w = weights(g, n, t)
        a = {
            label: (d["agr"] if discrete else z[label])
            .reshape(5, n, t, roles, 6, 6)[..., 0, 1:]
            .sum(-1)
            / 5
            for label in ["exact", "rounded"]
        }
        a["ent"] = d["ent"].reshape(5, n, t, roles)
        if roles == 2:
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
        if s == "cross":
            cross = np.load(out / ("cross_" + g + ".npz"))["y"]
        for i, (m, _) in enumerate(MODELS):
            for j, (b, _) in enumerate(MODELS):
                if s != "cross" and i != j:
                    continue
                name = m + "__" + b
                y = (
                    cross[i, j, :, 0, 0] if s == "cross" else d["y"][i, ..., 0].ravel()
                ).astype(bool)
                if roles == 2:
                    strict = np.array(
                        [
                            r[2]
                            for r in sorted(
                                old[
                                    g,
                                    name,
                                    "singleturn_profiles"
                                    if s == "cross"
                                    else "multiturn_turns",
                                ]
                            )
                        ]
                    )
                    if not discrete:
                        hit = z["strict"].reshape(5, n, t, 2, 6)
                        assert np.array_equal(
                            strict, (hit[i, :, :, 0, 0] & hit[j, :, :, 1, 0]).ravel()
                        )
                    else:
                        assert np.array_equal(strict, y)
                else:
                    strict = y
                for outcome, target in [("paper", y), ("strict", strict)]:
                    if target.all() or not target.any():
                        continue
                    key = s, g, name, outcome
                    row = data[key]
                    for label, x in a.items():
                        v = (
                            x[i].ravel()
                            if roles == 1
                            else ((x[i, :, :, 0] + x[j, :, :, 1]) / 2).ravel()
                        )
                        row[label] = joint.weighted_auc(v, target, w)
                    for u, v in [
                        ("rounded", "exact"),
                        ("exact", "ent"),
                        ("rounded", "ent"),
                    ]:
                        row[u + "-" + v] = row[u] - row[v]
with (out / "comparisons.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(
        ["setting", "family", "target", "metric", "cells", "estimate", "low", "high"]
    )
    for s in ["rq1", "cross", "multiturn"]:
        for group in ["all", "continuous", "discrete"]:
            for outcome in ["paper", "strict"]:
                subset = [
                    row
                    for (setting, g, m, target), row in data.items()
                    if setting == s
                    and outcome == target
                    and (
                        group == "all"
                        or (group == "discrete")
                        == (
                            g
                            in ("normal_form", "bayesian_normal_form", "colonel_blotto")
                        )
                    )
                ]
                for name in subset[0]:
                    draws = np.nanmean([r[name] for r in subset], axis=0)
                    wr.writerow(
                        [
                            s,
                            group,
                            outcome,
                            name,
                            len(subset),
                            draws[0],
                            *np.quantile(draws[1:], [0.025, 0.975]),
                        ]
                    )
