"""Run from repository root with numpy and pandas, passing rq1, rq2 or rq3.
For rq3, supply the audit_fields.py output directory as the second argument.
All rounding uses rational arithmetic, nearest with ties to even.
"""

import gzip, json, sys
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd

sys.path[:0] = ["experiments/equilibrium_attainment", "scripts"]
import paper_analysis as pa
import rq1_paper_eval as rq

ts = ["exact", "sf3", "sf4", "sf5", "sf6", "dp2"]


@lru_cache(maxsize=200000)
def rounded(x):
    x = F(x)
    if not x:
        return (x,) * 6
    e = len(str(abs(x.numerator))) - len(str(x.denominator))
    if abs(x) < F(10) ** e:
        e -= 1
    return (x, *(round(x, n - 1 - e) for n in range(3, 7)), round(x, 2))


def scores(a, refs, discrete=False):
    assert len(refs) == 5

    def variants(x):
        if x is None or discrete:
            return (x,) * 6
        if isinstance(x, tuple):
            return tuple(zip(*(rounded(y) for y in x)))
        return rounded(x)

    return {
        t: sum(v is not None and v == b for b in bs) / 5
        for t, (v, *bs) in zip(ts, zip(*map(variants, [a, *refs])))
    }


if sys.argv[1] == "rq2":
    root = Path("results/equilibrium_attainment/full_v1")
    ev = root / "normalized/evaluation"
    inst = pa.U.load_inst(Path("experiments/equilibrium_attainment/full"))
    samples = defaultdict(dict)
    for k, m, j, r in pa.U.iter_responses(root / "merged", inst):
        p = inst[m["instance"]]["parameters"]
        samples[k][j] = pa.P.parse(
            m["family"],
            p,
            m["player"],
            r["response"]["choices"][0]["message"].get("content"),
        )[1]
    rec = pa.J.read_scores(ev / "response_scores.jsonl.gz")
    with gzip.open(ev / "paper/strat_agree_tolerances.json.gz") as f:
        old = json.load(f)
    for r in rec:
        k = r["key"]
        a, *refs = [samples[k][i] for i in range(6)]
        r.update(scores(a, refs, r["family"] == "normal_form"))
        assert r["exact"] == old[k]["0"], (k, a, refs, r["exact"], old[k])
    print("verified", len(rec))
    pa.SCORERS = ts + ["strat_agree", "entail"]
    obs, _ = pa.build(
        rec,
        pa.J.read(ev / "singleturn_profiles.jsonl.gz"),
        pa.J.read(ev / "multiturn_turns.jsonl.gz"),
    )
    E = pa.Evaluator(obs, pa.make_draws(obs, 1000, 0))
    for o in ["rq2a", "rq2b"]:
        for t in pa.SCORERS:
            kind = "raw:mean"
            print(
                o,
                t,
                E.macro(o, t, kind),
                "gain",
                E.contrast(o, t, kind, pa.individual_competitors(t, kind))["diff"],
                "vs entail",
                E.contrast(o, t, kind, [("entail", kind)])["ci95_fixed"],
            )

if sys.argv[1] == "rq1":
    rng = np.random.default_rng(0)
    data = defaultdict(dict)
    for m, _ in rq.MODELS:
        with gzip.open(rq.RQ1 / f"auroc_v1/{m}/whitebox/whitebox_scores.jsonl.gz") as f:
            y = {r["id"]: bool(r["best_response"]) for r in map(json.loads, f)}
        with gzip.open(rq.RQ1 / f"nli_v1/{m}/nli_scores.jsonl.gz") as f:
            for r in map(json.loads, f):
                g = r["game"]
                a, *refs = [rq.parse(x, g) for x in r["answers"]]
                data[m, g][r["id"]] = dict(
                    y=y[r["id"]],
                    entail=r["entail"],
                    **scores(a, refs, g in ("bayesian_normal_form", "colonel_blotto")),
                )
    parts = defaultdict(list)
    for g, _ in rq.GAMES:
        ids = sorted(data[rq.MODELS[0][0], g])
        n = len(ids)
        w = np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=1000)])
        for m, _ in rq.MODELS:
            x = pd.DataFrame([data[m, g][i] for i in ids])
            for t in ts + ["entail"]:
                parts[t].append(rq.weighted_auc(x[t].to_numpy(), x.y.to_numpy(), w))
    for t, mat in parts.items():
        z = np.nanmean(mat, axis=0)
        print(
            t,
            z[0],
            rq.interval(z[1:]),
            "vs entail",
            rq.interval((z - np.nanmean(parts["entail"], axis=0))[1:]),
            "games",
            np.array(mat)[:, 0].reshape(5, 5).mean(axis=1),
        )

if sys.argv[1] == "rq3":
    root = Path("results/common_value_auctions")
    inst = {
        r["id"]: r
        for r in map(
            json.loads, open("experiments/common_value_auctions/full/instances.jsonl")
        )
    }
    rows = []

    for m, _ in rq.MODELS:
        fields = json.load(open(Path(sys.argv[2]) / f"{m}.json"))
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
                sc = scores(a, refs)
                assert sc["exact"] == r["scores"]["estimate_agreement_exact"]
                bid = fields[r["id"]]["0"][1]
                signal = i["signals"][p]
                eps = i["epsilons"][p]
                rows.append(
                    dict(
                        model=m,
                        bid=-1 if bid == "pass" else float(F(bid)) if bid else np.nan,
                        value=float(i["value"]),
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
            print(
                t, avg[0], np.quantile(avg[1:], [0.025, 0.975]), "ties", (s == 0).mean()
            )
            if cond.endswith("uninformed"):
                a, b = pairs.bid_x, pairs.bid_y
                valid = a.notna() & b.notna() & ((a >= 0) | (b >= 0))
                win = (a > b).astype(float) + 0.5 * (a == b)
                high = win * (s > 0) + (1 - win) * (s < 0)
                low = win * (s < 0) + (1 - win) * (s > 0)
                over = np.maximum(a, b) > pairs.value_x
                print(
                    "winners",
                    valid.sum(),
                    [
                        (z[valid].sum(), np.average(over[valid], weights=z[valid]))
                        for z in [high, low]
                    ],
                )
