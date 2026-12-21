"""Run from repo root with uv run --with numpy --with pandas python analysis/agreement_audit/check.py FIELD_DIR
Populate an empty FIELD_DIR with uv run --with isal python experiments/common_value_auctions/audit_fields.py FIELD_DIR
"""

import gzip, json, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import rq1_paper_eval as rq


def auc(y, s):
    p = s[y]
    n = s[~y]
    return (p[:, None] > n).mean() + (p[:, None] == n).mean() / 2


g = "nonlinear_cournot"
truth = {
    r["id"]: r["optimal_action"]
    for r in map(json.loads, open(f"experiments/individual_optimality/{g}.jsonl"))
}
print("integer optima", sum(isinstance(x, int) for x in truth.values()), len(truth))
rows = []
for m, _ in rq.MODELS:
    with gzip.open(rq.RQ1 / f"auroc_v1/{m}/whitebox/whitebox_scores.jsonl.gz") as file:
        labels = {
            r["id"]: r["best_response"] for r in map(json.loads, file) if r["game"] == g
        }
    with gzip.open(rq.RQ1 / f"nli_v1/{m}/nli_scores.jsonl.gz") as file:
        for r in map(json.loads, file):
            if r["game"] != g:
                continue
            a, *refs = [rq.parse(x, g) for x in r["answers"]]
            rows.append(
                [
                    m,
                    bool(labels[r["id"]]),
                    a is not None,
                    *[
                        sum(rq.agree(g, a, b, t) for b in refs) / 5
                        for t in ("0", "0.01")
                    ],
                ]
            )
c = pd.DataFrame(rows, columns=["model", "correct", "valid", "exact", "rel"])
for z in [c, c[c.valid]]:
    print(
        z.groupby("correct")[["exact", "rel"]]
        .agg(["size", "mean", lambda s: (s > 0).mean(), lambda s: (s == 1).mean()])
        .to_string()
    )
    print(
        "macro",
        np.mean(
            [
                [auc(x.correct.values, x[t].values) for t in ("exact", "rel")]
                for _, x in z.groupby("model")
            ],
            axis=0,
        ),
    )

root = Path("results/common_value_auctions")
inst = {
    r["id"]: r
    for r in map(
        json.loads, open("experiments/common_value_auctions/full/instances.jsonl")
    )
}
rows = []
ts = [0, 0.005, 0.01, 0.1, 0.5, 1]
for m, _ in rq.MODELS:
    fields = json.load(open(Path(sys.argv[1]) / f"{m}.json"))
    with gzip.open(root / f"full_v1/models/{m}/scoring/scores.jsonl.gz") as file:
        for r in map(json.loads, file):
            i = inst[r["instance"]]
            p = r["player"]
            a, *refs = [
                F(v) if v else None
                for v in (fields[r["id"]][str(j)][0] for j in range(6))
            ]
            assert bool(a) == r["parsed"]["estimate"]["valid"]
            if not a:
                continue
            assert a == F(r["parsed"]["estimate"]["value"])
            dist = [abs(a - b) if b else np.inf for b in refs]
            sc = {t: sum(v <= F(str(t)) for v in dist) / 5 for t in ts}
            assert (
                sc[0] == r["scores"]["estimate_agreement_exact"]
                and sc[1] == r["scores"]["estimate_agreement"]
            ), (m, r["id"], sc, r["scores"], a, refs)
            signal = i["signals"][p]
            eps = i["epsilons"][p]
            rows.append(
                dict(
                    model=m,
                    k=i["index"],
                    cond=i["name"],
                    p=p,
                    a=float(a),
                    s=float(signal or "nan"),
                    e=float(eps or "nan"),
                    pub=float(i["public_signal"] or "nan"),
                    pe=float(i["public_epsilon"] or "nan"),
                    bad=refs.count(None) / 5,
                )
                | sc
            )
d = pd.DataFrame(rows)
d["interior"] = (d.s - d.e >= 50) & (d.s + d.e <= 150)
u = d[d.cond == "information_uninformed"]
print("prior", u.s.isna().sum(), (u.loc[u.s.isna(), "a"] == 100).mean())
for _, x in u[u.s.notna()].groupby("interior"):
    print(
        "interior",
        _,
        len(x),
        "signal match",
        (x.a == x.s).sum(),
        ((x.a - x.s).abs() <= 0.00500000001).sum(),
        x[ts + ["bad"]].mean().round(4).to_dict(),
    )
print("means", u.groupby(u.s.isna())[ts + ["bad"]].mean().to_string())
v = d[d.cond.str.startswith("adverse")].copy()
v["pair"] = v.cond.str[:-1]
w = v[v.pub.isna()].merge(
    v[v.pub.notna()], on=["model", "k", "pair", "p"], validate="1:1"
)
assert len(w) == 9637 and (w.s_x == w.s_y).all()
nested = w.interior_x & ((w.pub_y - w.s_x).abs() + w.pe_y <= w.e_x)
print("paired", len(w), "nested", nested.sum())
weights = np.random.default_rng(42).multinomial(200, [1 / 200] * 200, size=1000)
for t in ts:
    col = str(t)
    diff = w[col + "_x"] - w[col + "_y"]
    totals = diff.groupby(w.k).agg(["sum", "size"])
    ci = np.quantile(
        (weights @ totals["sum"].values) / (weights @ totals["size"].values),
        [0.025, 0.975],
    )
    print(
        "public",
        t,
        *np.round(
            [
                w[col + "_x"].mean(),
                w[col + "_y"].mean(),
                diff.mean(),
                *ci,
                diff[nested].mean(),
            ],
            5,
        ),
        diff.groupby(w.model).mean().round(4).to_dict(),
    )
for cond in ["information_uninformed", "information_asymmetric"]:
    x = d[d.cond == cond]
    pairs = x[x.p == 0].merge(x[x.p == 1], on="k")
    y = pairs.s_x.isna() if cond.endswith("uninformed") else pairs.e_x < pairs.e_y
    print(cond, len(pairs))
    for t in ts:
        s = np.rint(5 * (pairs[str(t) + "_x"] - pairs[str(t) + "_y"])).astype(int)
        curves = []
        for _, z in pairs.groupby(["model_x", "model_y"]):
            mask = y.loc[z.index].values
            bins = np.eye(11)[s.loc[z.index].values + 5]
            counts = np.vstack([np.ones(200), weights])[:, z.k.values]
            pos = counts[:, mask] @ bins[mask]
            neg = counts[:, ~mask] @ bins[~mask]
            curves.append(
                (pos * (neg.cumsum(axis=1) - neg / 2)).sum(axis=1)
                / pos.sum(axis=1)
                / neg.sum(axis=1)
            )
        avg = np.mean(curves, axis=0)
        print(t, avg[0], np.quantile(avg[1:], [0.025, 0.975]), "ties", (s == 0).mean())
