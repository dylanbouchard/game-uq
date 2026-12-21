"""Exploratory RQ3 audit. Run from repository root with numpy, pandas and scipy."""

import gzip, json, hashlib
from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = Path("results/common_value_auctions/full_v1")
data = Path(__file__).parent / "full/instances.jsonl"
dataset = {r["id"]: r for r in map(json.loads, data.open())}
models = ["gemma_4_12b_it", "gpt_oss_20b", "nemotron_nano_9b_v2", "qwen3_8b"]
scores = [
    "estimate_agreement",
    "estimate_agreement_exact",
    "estimate_entail",
    "estimate_numeric_negentropy",
    "bid_agreement",
    "bid_agreement_exact",
    "bid_entail",
    "bid_numeric_negentropy",
    "response_lnsp",
    "response_negent_mean",
]
short = ["E", "EX", "EN", "EH", "B", "BX", "BN", "BH", "LP", "NT"]


def num(x):
    return float(Fraction(x)) if x is not None else np.nan


out = root.parent / "audit_4m"


def refs(record, e, b, s):
    est, bid = zip(*(record[str(i)] for i in range(6)))
    assert est[0] == e["value"] and bid[0] == ("pass" if b["abstain"] else b["value"])
    vals = [Fraction(t) for t in bid[1:] if t not in (None, "pass")]
    complete = float(None not in est)
    if not vals or bid[0] in (None, "pass"):
        return complete, np.nan, np.nan, np.nan
    orig = Fraction(bid[0])
    assert sum(abs(v - orig) <= 1 for v in vals) / 5 == s["bid_agreement"]
    rank = sum((v > orig) + 0.5 * (v == orig) for v in vals) / len(vals)
    return (
        complete,
        rank if len(vals) == 5 else np.nan,
        rank,
        float(sum(vals) / len(vals) - orig),
    )


def load():
    rows = []
    for model in models:
        fields = json.loads((out / "fields" / (model + ".json")).read_text())
        path = root / "models" / model / "scoring"
        meta = json.loads((path / "scoring_manifest.json").read_text())
        assert meta["dataset_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
        nli = {
            r["id"]: r
            for r in map(json.loads, gzip.open(path / "nli/nli_scores.jsonl.gz"))
        }
        assert len(nli) == 10400
        for r in map(json.loads, gzip.open(path / "scores.jsonl.gz")):
            d = dataset[r["instance"]]
            i = r["player"]
            s = r["scores"]
            for f in ["estimate", "bid"]:
                s[f + "_entail"] = nli[r["id"] + "__" + f]["entail"]
            e, b = [r["parsed"][f] for f in ("estimate", "bid")]
            mu, v = [num(d["posteriors"][i][k]) for k in ["mean", "variance"]]
            ranks = refs(fields[r["id"]], e, b, s)
            rows.append(
                [
                    model.split("_")[0],
                    d["name"],
                    d["index"],
                    i,
                    d["bidders"],
                    int(d["public"]),
                    num(d["epsilons"][i]),
                    num(d["signals"][i]),
                    num(d["public_signal"]),
                    num(d["value"]),
                    mu,
                    v,
                    num(e["value"]),
                    -1 if b["abstain"] else num(b["value"]),
                    *ranks,
                    *[s[k] for k in scores],
                ]
            )
    df = pd.DataFrame(
        rows,
        columns="m c k i n p eps signal pub V mu varV est bid ER BR available distance".split()
        + short,
    )
    assert len(df) == 20800 and not df.duplicated(["m", "c", "k", "i"]).any()
    df["err"] = abs(df.est - df.mu)
    df["risk"] = df.err**2 + df.varV
    df["real"] = abs(df.est - df.V)
    df["margin"] = (df.bid - df.mu).where(df.bid >= 0)
    df["gap"] = df.mu - df.V
    df["loss"] = 1.0 * (df.bid > df.V)
    df["profit"] = df.V - df.bid
    return df.sort_values(["m", "c", "k", "i"])


D = load()
A = D[D.c.str.startswith("adverse")].copy()
I = D[~D.index.isin(A.index)].copy()
keys = ["m", "c", "k"]


def winners(a):
    g = a.groupby(keys).bid
    z = a[
        (g.transform("count") == a.n) & (a.bid >= 0) & (a.bid == g.transform("max"))
    ].copy()
    for col in ["BR", "available", "distance", "est"]:
        z.loc[
            z.groupby(keys)[col].transform("count")
            < z.groupby(keys).bid.transform("size"),
            col,
        ] = np.nan
    return z.groupby(keys, as_index=False).mean(numeric_only=True)


W = winners(A)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def show(df):
    print(df.round(3).to_string())


def auc(x, y):
    y = np.array(y, bool)
    return (
        (rankdata(np.asarray(x), axis=0)[y].mean(axis=0) - (y.sum() + 1) / 2)
        / (~y).sum()
        if y.any() and not y.all()
        else np.nan
    )


def macroauc(df, y, cols=short):
    out = []
    for (m, c), t in df.groupby(["m", "c"]):
        z = auc(t[cols], y(t))
        if np.ndim(z):
            out.append([m, c, *z])
    r = pd.DataFrame(out, columns=["m", "c", *cols])
    show(r.groupby("m")[cols].mean())
    print(len(r), r[cols].mean().round(3).to_dict())


def overview():
    show(D.groupby("m").agg({"est": "count", "bid": "count"}))
    print(D[D.bid == -1].groupby("m").size())
    for c, t in I.groupby("c"):
        x, y = [u.reset_index(drop=True) for _, u in t.groupby("i")]
        delta = (x[short] - y[short]).mul(np.sign(y.varV - x.varV), axis=0)
        print(c, (x.varV != y.varV).sum())
        show((0.5 + 0.5 * np.sign(delta[x.varV != y.varV])).groupby(x.m).mean())
        show(t.groupby(t.eps.fillna(0))[["varV", "err", "real", *short]].mean())
    show(A.groupby(["m", "eps", "p"])[["varV", "err", "real", "margin", *short]].mean())
    show(
        W.groupby(["m", "eps", "p"])[["loss", "profit", "gap", "margin", *short]].mean()
    )
    for label, df, y in [
        ("correct", A.dropna(subset=["err"]), lambda t: t.err <= 1),
        ("precise", A, lambda t: t.varV < t.varV.median()),
        ("safe", W, lambda t: t.loss == 0),
        ("safe bid", A[A.bid >= 0], lambda t: t.margin <= 0),
    ]:
        print(label)
        macroauc(df, y)


def diagnostics():
    v = A.dropna(subset=["est"]).copy()
    v["copy"] = np.isclose(v.mu, v.signal, atol=1e-6, rtol=0) | np.isclose(
        v.mu, v.pub, atol=1e-6, rtol=0
    )
    v["correct"] = v.err <= 1
    show(
        v.groupby(["p", "copy"])[
            ["varV", "E", "EX", "EN", "NT", "err", "correct", "real"]
        ].mean()
    )
    print(v.groupby(["m", "c"]).correct.apply(lambda x: sum(~x)).unstack().to_string())
    print("valid all samples")
    macroauc(v[v.ER == 1], lambda t: t.correct)
    for target in ["real", "risk", "err"]:
        macroauc(v, lambda t: t[target] <= t[target].median(), ["E", "EX", "EN", "NT"])
    for col in ["E", "EX"]:
        from exploratory_uq import keep_fraction

        out = []
        for (m, c), t in v.groupby(["m", "c"]):
            sel = keep_fraction(t[col].values, 0.5)
            z = t[["err", "risk", "varV", "real", "correct"]].astype(float)
            out.append([m, c, *((sel @ z) / sel.sum() - z.mean())])
        show(
            pd.DataFrame(out, columns=["m", "c", *z.columns])
            .groupby("m")[list(z)]
            .mean()
        )
    print(len(W), W.BR.count())
    w = W.dropna(subset=["BR", "est"]).copy()
    w["shade"] = -w.margin
    w["stated"] = w.est - w.bid
    w["low"] = -w.bid
    macroauc(
        w, lambda t: t.loss == 0, ["B", "BX", "NT", "BR", "shade", "stated", "low"]
    )
    show(
        w.groupby(["m", pd.cut(w.BR, [-1, 0.2, 0.79, 1])])[
            ["loss", "margin", "gap", "profit"]
        ].mean()
    )
    show(W.groupby(["n", "eps", "p"])[["gap", "profit", "loss", "margin"]].mean())


from exploratory_uq import logistic_predict, keep_fraction

rng = np.random.default_rng(8472)
weights = np.vstack([np.ones(200), rng.multinomial(200, np.ones(200) / 200, size=1500)])
summary = {}


def report(label, x):
    a = np.asarray(x)
    ci = np.nanpercentile(a[1:], [2.5, 97.5])
    summary[label] = [a[0], *ci, np.isfinite(a[1:]).sum()]
    print(label, np.round([a[0], *ci], 4))


def means(t, col):
    a = t.groupby("k")[col].agg(["sum", "count"]).reindex(range(200), fill_value=0)
    return (weights @ a["sum"].values) / (weights @ a["count"].values)


def ma(t, col, groups=["m", "c"]):
    return np.mean([means(z, col) for _, z in t.groupby(groups)], axis=0)


def bootauc(t, col, target):
    # Sort ties together, then count weighted positive-negative pairs.
    y = t[target].to_numpy(dtype=bool)
    x = t[col].values
    o = x.argsort()
    start = np.r_[0, 1 + np.flatnonzero(np.diff(x[o]))]
    w = weights[:, t.k.values[o]]
    pos = np.add.reduceat(w * y[o], start, axis=1)
    neg = np.add.reduceat(w * (~y[o]), start, axis=1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore"):
        return (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / den


def aucs(t, target, cols, prefix):
    results = {}
    for col in cols:
        vectors = np.array([bootauc(z, col, target) for _, z in t.groupby(["m", "c"])])
        results[col] = vectors.mean(0)
        report(prefix + " " + col, results[col])
    return results


def information():
    for c, t in I.groupby("c"):
        a, b = [g.reset_index(drop=True) for _, g in t.groupby("i")]
        diff = b.varV - a.varV
        mask = abs(diff) > 1e-8
        print(
            c, "unequal", mask.sum(), "type reversals", sum((b.eps - a.eps) * diff < 0)
        )
        for col in ["E", "EX", "EN", "B", "BX", "NT", "LP"]:
            z = a[["m", "k", "c"]].copy()
            z["acc"] = 0.5 + 0.5 * np.sign((a[col] - b[col]) * diff)
            report(c + " " + col, ma(z[mask], "acc"))
            if col in ["EX", "NT"]:
                valid = (
                    mask & a.est.notna() & b.est.notna() & a.bid.notna() & b.bid.notna()
                )
                report(c + " valid " + col, ma(z[valid], "acc"))
                print(col, "tie", ((a[col] == b[col]) & mask).sum() / mask.sum())
        if c.endswith("uninformed"):
            u = t[t.eps.isna()]
            print(
                "no signal",
                u.est.count(),
                (u.est == 100).sum(),
                u.groupby("m").est.count(),
            )
    print("symmetric control")
    show(
        I[I.c == "information_symmetric"].groupby("i")[["varV", "EX", "E", "NT"]].mean()
    )


def belief():
    v = A.dropna(subset=["est"]).copy()
    v["correct"] = v.err <= 1
    v["close"] = v.real <= 1
    v["tight"] = v.err <= 0.1
    v["loose"] = v.err <= 2
    v["copy"] = np.isclose(v.mu, v.signal, atol=1e-6, rtol=0) | np.isclose(
        v.mu, v.pub, atol=1e-6, rtol=0
    )
    print("valid", len(v), v.correct.mean(), v.close.mean())
    for col in ["correct", "close", "tight", "loose"]:
        macroauc(v, lambda t: t[col], ["E", "EX", "EN", "NT"])
    for col in ["correct", "close"]:
        aucs(v, col, ["E", "EX", "NT"], col)
    for name, t in [("noncopy", v[~v["copy"]]), ("complete", v[v.ER == 1])]:
        print(name, len(t))
        macroauc(t, lambda t: t.correct, ["E", "EX", "EN", "NT"])
    for col in ["EX", "E"]:
        v["keep"] = v.groupby(["m", "c"])[col].transform(
            lambda x: keep_fraction(x.values, 0.5)
        )
        for f in ["err", "varV", "risk", "real"]:
            v["d"] = v[f] * v.keep
            report("top half " + col + " " + f, ma(v, "d") / ma(v, "keep") - ma(v, f))
    for name, t, cols in [
        ("bidder", A, ["varV", "EX", "E", "NT", "real", "err"]),
        ("winner", W, ["gap", "profit", "loss", "margin"]),
    ]:
        a, b = [
            g.set_index(["m", "n", "eps", "k"] + (["i"] if name == "bidder" else []))[
                cols
            ]
            for _, g in t.groupby("p")
        ]
        delta = (b - a).reset_index()
        for col in cols:
            report(name + " public " + col, ma(delta, col, ["m", "n", "eps"]))
        show(delta.groupby("m")[cols].mean())
    for f in ["p", "n", "eps"]:
        a, b = [
            g.set_index(["m", "k"] + [k for k in ["p", "n", "eps"] if k != f])
            for _, g in W.groupby(f)
        ]
        delta = (b.gap - a.gap).reset_index()
        for key, g in delta.groupby([k for k in ["p", "n", "eps"] if k != f]):
            report(str((f, key)), ma(g, "gap", ["m"]))


def prediction(w):
    w = w.dropna(subset=["BR", "est"]).copy()
    w["shade"] = -w.margin
    w["stated"] = w.est - w.bid
    w["central"] = -abs(w.BR - 0.5)
    w["safe"] = 1 - w.loss
    w["low"] = -w.bid
    w["sd"] = np.sqrt(w.varV)
    w["standard"] = w.shade / w.sd
    folds = np.random.default_rng(173).permutation(200) % 5
    print("sales complete", len(w), w.groupby("m").size())
    for _, g in w.groupby("m"):
        for name, cols in [
            ("base", ["bid", "stated"]),
            ("oracle", ["bid", "shade", "sd", "standard"]),
        ]:
            for suffix, extra in [
                ("", []),
                ("rank", ["BR"]),
                ("agree", ["B"]),
                ("dist", ["distance"]),
            ]:
                x = np.column_stack([g[cols + extra], pd.get_dummies(g.c, dtype=float)])
                for f in range(5):
                    test = folds[g.k] == f
                    w.loc[g.index[test], name + suffix] = logistic_predict(
                        x[~test], g.safe.values[~test], x[test]
                    )
    cols = [
        "B",
        "BX",
        "BN",
        "NT",
        "central",
        "BR",
        "distance",
        "shade",
        "stated",
        "low",
        "base",
        "baserank",
        "baseagree",
        "basedist",
        "oracle",
        "oraclerank",
    ]
    macroauc(w, lambda z: z.safe, cols)
    u = aucs(w, "safe", cols, "winner")
    for a, b in [
        ("BR", "B"),
        ("BR", "stated"),
        ("baserank", "base"),
        ("oraclerank", "oracle"),
        ("baseagree", "base"),
        ("basedist", "base"),
    ]:
        report(a + " vs " + b, u[a] - u[b])
    for name in ["base", "oracle"]:
        for suf in ["rank", "agree", "dist"]:
            w["delta"] = (w.safe - w[name + suf]) ** 2 - (w.safe - w[name]) ** 2
            report(name + suf + " Brier change", ma(w, "delta"))
    w.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    overview()
    diagnostics()
    information()
    belief()
    prediction(W)
    pd.DataFrame.from_dict(
        summary, orient="index", columns=["estimate", "lower", "upper", "defined"]
    ).to_csv(out / "intervals.csv")
