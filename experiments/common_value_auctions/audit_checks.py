"""Robustness and mechanism checks for auction_audit.py."""

import itertools
import numpy as np
import pandas as pd
from auction_audit import (
    A,
    I,
    W,
    keys,
    short,
    show,
    auc,
    macroauc,
    report,
    ma,
    out,
    summary,
    bootauc,
)
from scipy.stats import spearmanr


def crossings():
    results = []
    for c, t in pd.concat([A, I]).groupby("c"):
        t = t.copy()
        info = c.startswith("info")
        t["shade"] = -t.margin
        t["stated"] = t.est - t.bid
        cols = ["bid", "V", "varV", "gap", "profit", "BR", "stated", "shade", *short]
        for s in short:
            t[s] = t.groupby("m")[s].rank(pct=True)
        n = int(t.n.iloc[0])
        parts = {(m, int(i)): v[cols].to_numpy() for (m, i), v in t.groupby(["m", "i"])}
        for assignment in itertools.product(sorted(t.m.unique()), repeat=n):
            a = np.stack([parts[m, i] for i, m in enumerate(assignment)], axis=1)
            r = dict(
                c=c,
                group="self" if len(set(assignment)) == 1 else "mixed",
                assignment="/".join(assignment),
            )
            if info:
                d = a[:, 1, 2] - a[:, 0, 2]
                mask = abs(d) > 1e-8
                for j, s in enumerate(short, 8):
                    diff = a[:, 0, j] - a[:, 1, j]
                    r[s] = 0.5 + 0.5 * np.sign(diff[mask] * d[mask]).mean()
                    r[s + "auc"] = auc(diff[mask], d[mask] > 0)
            else:
                best = a[:, :, 0].max(axis=1)
                z = a[best >= 0]
                win = z[:, :, 0] == best[best >= 0, None]
                vals = np.where(win[:, :, None], z, 0).sum(1) / win.sum(1)[:, None]
                w = pd.DataFrame(vals, columns=cols)
                w["safe"] = w.bid <= w.V
                r.update(
                    sales=len(w),
                    gap=w.gap.mean(),
                    profit=w.profit.mean(),
                    loss=1 - w.safe.mean(),
                )
                for s in short:
                    r[s] = auc(w[s], w.safe)
                v = w.dropna(subset=["BR", "stated"])
                r["complete"] = len(v)
                for s in ["BR", "stated", "shade", "B"]:
                    r["match" + s] = auc(v[s], v.safe)
            results.append(r)
    df = pd.DataFrame(results)
    df.to_csv(out / "crossings.csv", index=False)
    info = df.c.str.startswith("info")
    show(
        df[info]
        .groupby(["group", "c"])[["E", "EX", "NT", "Eauc", "EXauc", "NTauc"]]
        .mean()
    )
    d = df[~info]
    print(d.groupby("group")[["sales", "complete"]].sum())
    show(
        d.groupby(["group", "c"])[
            ["gap", "profit", "loss", "B", "matchB", "matchBR", "matchstated"]
        ].mean()
    )
    show(
        d.groupby(["group", "c"])[
            short + ["matchB", "matchBR", "matchstated", "matchshade"]
        ]
        .mean()
        .groupby("group")
        .mean()
    )


def checks():
    # Paired public-signal contrast for cases with both posterior means strictly interior.
    a, b = [t.set_index(["m", "n", "eps", "k", "i"]) for _, t in A.groupby("p")]
    ok = a.signal > 50 + a.index.get_level_values("eps")
    ok &= (
        (a.signal < 150 - a.index.get_level_values("eps"))
        & (b.pub > 60)
        & (b.pub < 140)
    )
    ok &= a.est.notna() & b.est.notna()
    for name, mask in [
        ("public alone", abs(b.mu - b.pub) < 1e-6),
        ("two signals", abs(b.mu - b.pub) >= 1e-6),
    ]:
        t = (b.drop(columns="c") - a.drop(columns="c"))[ok & mask].reset_index()
        print(name, len(t))
        for col in ["EX", "E", "real", "err", "varV"]:
            report(name + " " + col, ma(t, col, ["m", "n", "eps"]))
    # Prior truncation diagnostic, private only.
    v = A[(A.p == 0) & A.est.notna()].copy()
    v["interior"] = abs(v.mu - v.signal) < 1e-6
    show(v.groupby(["eps", "interior"])[["EX", "E", "varV", "err", "real"]].mean())
    print("control: difference by position")
    z = I[I.c == "information_symmetric"]
    a, b = [g.reset_index(drop=True) for _, g in z.groupby("i")]
    for col in ["EX", "NT", "varV"]:
        report("position " + col, ma(a.assign(diff=a[col] - b[col]), "diff"))
    # Model-conditional estimates among no-signal responses.
    u = I[I.eps.isna()]
    show(u.groupby(["m", "i"])[["EX", "NT", "est"]].mean())
    # Fixed-auction comparisons with the same set of valid estimates.
    t = A.dropna(subset=["est"]).copy()
    t["correct"] = t.err <= 1
    t["close"] = t.real <= 1
    t["precision"] = -t.varV
    t["ideal"] = -t.err
    half = np.sqrt(3 * t.varV)
    t["prob"] = np.maximum(
        0, np.minimum(t.mu + half, t.est + 1) - np.maximum(t.mu - half, t.est - 1)
    ) / (2 * half)
    macroauc(t, lambda g: g.close, ["EX", "E", "precision", "ideal", "prob"])
    print("correct minus close")
    for col in ["E", "EX"]:
        report(
            "difference " + col,
            np.mean(
                [
                    bootauc(g, col, "correct") - bootauc(g, col, "close")
                    for _, g in t.groupby(["m", "c"])
                ],
                0,
            ),
        )
    w = W.copy()
    w["safe"] = w.loss == 0
    w["shade"] = -w.margin
    w["precision"] = -w.varV
    w["stated"] = w.est - w.bid
    w["less_selected"] = w.gap <= 0
    print("all winners")
    macroauc(w, lambda g: g.safe, ["E", "EX", "B", "BX", "NT", "shade", "precision"])
    print("sales with any bid references", w.available.count())
    macroauc(
        w.dropna(subset=["available"]), lambda g: g.safe, ["B", "available", "shade"]
    )
    r = w.dropna(subset=["BR", "stated"])
    macroauc(r, lambda g: g.less_selected, ["B", "E", "NT", "BR", "shade", "stated"])
    print("macro spearman with winner shortfall")
    for col in ["B", "E", "NT", "BR", "shade", "stated"]:
        print(
            col,
            np.mean(
                [spearmanr(z[col], z.gap).statistic for _, z in r.groupby(["m", "c"])]
            ),
        )
    print("win loss by rank")
    show(r.groupby(["m", pd.cut(r.BR, [-1, 0.2, 0.79, 1])]).loss.agg(["size", "mean"]))
    print("wins with no bid agreement")
    z = r[r.B == 0]
    print(len(z))
    macroauc(z, lambda g: g.safe, ["BR", "shade", "stated"])
    for col in ["BR", "B", "stated"]:
        report(
            "zero agreement " + col,
            np.mean([bootauc(g, col, "safe") for _, g in z.groupby(["m", "c"])], 0),
        )
    pd.DataFrame.from_dict(
        summary, orient="index", columns=["estimate", "lower", "upper", "defined"]
    ).to_csv(out / "checks.csv")


if __name__ == "__main__":
    checks()
    crossings()
