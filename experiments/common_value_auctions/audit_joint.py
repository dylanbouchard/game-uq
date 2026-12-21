"""Evaluator-only pooling and held-out bid risk checks. Self-play."""

import numpy as np
import pandas as pd
from auction_audit import (
    A,
    W,
    keys,
    report,
    ma,
    out,
    summary,
    aucs,
    macroauc,
    logistic_predict,
    show,
)
from scipy.stats import spearmanr


def pooled():
    a = A.copy()
    g = a.groupby(keys)
    a = a[g.est.transform("count") == a.n].copy()
    a["lo"] = np.maximum.reduce(
        [np.full(len(a), 50), a.signal - a.eps, a.pub.fillna(0) - 10]
    )
    a["hi"] = np.minimum.reduce(
        [np.full(len(a), 150), a.signal + a.eps, a.pub.fillna(200) + 10]
    )
    g = a.groupby(keys)
    p = g.agg(
        avg=("est", "mean"),
        maxest=("est", "max"),
        minest=("est", "min"),
        avgE=("E", "mean"),
        avgB=("B", "mean"),
        upper=("hi", "min"),
        lower=("lo", "max"),
    )
    p["bayes"] = (p.upper + p.lower) / 2
    for col in ["E", "EX", "NT"]:
        w = a[col] if col != "NT" else a.groupby(["m", "c"]).NT.rank(pct=True)
        p["pool" + col] = (a.est * w).groupby([a[k] for k in keys]).sum() / w.groupby(
            [a[k] for k in keys]
        ).sum()
        p["pool" + col] = p["pool" + col].fillna(p.avg)
    t = W.join(p, on=keys, how="inner").copy()
    print("all estimates observed", len(t))
    t["safe"] = t.loss == 0
    t["lowgap"] = t.gap <= 0
    t["disagreement"] = t.avg - t.est
    t["benchmark"] = t.bayes - t.mu
    t["spread"] = t.minest - t.maxest
    t["relative"] = t.E - t.avgE
    t["relativeB"] = t.B - t.avgB
    for c in ["avg", "est", "poolE", "poolEX", "poolNT", "bayes"]:
        t[c + "Error"] = abs(t[c] - t.V)
        t[c + "Margin"] = t[c] - t.bid
        report(c + " MAE", ma(t, c + "Error"))
        t["improve"] = t.avgError - t[c + "Error"]
        report(c + " MAE reduction", ma(t, "improve"))
    show(
        t.groupby("m")[
            [
                "estError",
                "avgError",
                "poolEError",
                "poolEXError",
                "poolNTError",
                "bayesError",
            ]
        ].mean()
    )
    cols = [
        "E",
        "avgE",
        "B",
        "avgB",
        "relative",
        "relativeB",
        "spread",
        "disagreement",
        "benchmark",
    ]
    macroauc(t, lambda x: x.lowgap, cols)
    aucs(t, "lowgap", cols, "nonpositive gap")
    for c in cols:
        print(
            c,
            "spearman with shortfall",
            np.mean(
                [spearmanr(-z[c], z.gap).statistic for _, z in t.groupby(["m", "c"])]
            ),
        )
    cols = [
        "estMargin",
        "avgMargin",
        "poolEMargin",
        "poolEXMargin",
        "poolNTMargin",
        "bayesMargin",
    ]
    macroauc(t, lambda x: x.safe, cols)
    r = aucs(t, "safe", cols, "safe")
    for c in cols:
        report(c + " over mean", r[c] - r["avgMargin"])
    for p, v in t.groupby("p"):
        print("public", p)
        macroauc(v, lambda x: x.lowgap, ["disagreement", "benchmark"])
    print(
        "paired public sales",
        len(W.drop_duplicates(["m", "k", "n", "eps"], keep=False)),
        "unmatched",
    )
    print("baseline metrics")
    for c in ["varV", "real", "err", "EX", "E"]:
        print(c, ma(A, c)[0])
    print("matched same winners rank count", len(W.dropna(subset=["BR"])))
    print(
        "ties",
        sum(
            A.groupby(keys).bid.apply(
                lambda s: s.notna().all() and s.max() >= 0 and (s == s.max()).sum() > 1
            )
        ),
    )


def extra():
    t = pd.read_csv(out / "predictions.csv", float_precision="round_trip")
    folds = np.random.default_rng(173).permutation(200) % 5
    t["pos"] = np.maximum(0, t.stated)
    t["abs"] = abs(t.stated)
    t["near"] = (abs(t.stated) < 0.01) * 1.0
    for _, g in t.groupby("m"):
        for name, cols in [
            ("flex", ["bid", "stated", "pos", "near"]),
            ("simple", ["stated"]),
        ]:
            for suffix, extra in [("", []), ("rank", ["BR"])]:
                x = np.column_stack([g[cols + extra], pd.get_dummies(g.c, dtype=float)])
                for f in range(5):
                    test = folds[g.k] == f
                    t.loc[g.index[test], name + suffix] = logistic_predict(
                        x[~test], g.safe.values[~test], x[test]
                    )
    u = aucs(
        t,
        "safe",
        ["flex", "flexrank", "simple", "simplerank", "stated", "baserank"],
        "held out",
    )
    for name in ["simple", "flex"]:
        report(name + " gain", u[name + "rank"] - u[name])
        report(name + " over raw", u[name + "rank"] - u["stated"])
    report("baserank over raw", u["baserank"] - u["stated"])
    print("count by model")
    print(W.groupby("m").size())
    print("by public signal")
    show(A.groupby(["p", "n"])[["EX", "varV", "err", "real"]].mean())


if __name__ == "__main__":
    pooled()
    extra()
    pd.DataFrame.from_dict(
        summary, orient="index", columns=["estimate", "lower", "upper", "defined"]
    ).to_csv(out / "joint.csv")
