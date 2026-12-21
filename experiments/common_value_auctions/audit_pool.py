"""Same-model information block. Pool two valid estimates without observing the types."""

import numpy as np
import pandas as pd
from auction_audit import I, ma, report, summary, show, out, keys

for c, g in I.groupby("c"):
    v = g.copy()
    v["pct"] = v.groupby("m").NT.rank(pct=True)
    a, b = [z.set_index(["m", "c", "k"]) for _, z in v.groupby("i")]
    keep = a.est.notna() & b.est.notna()
    a, b = a[keep], b[keep]
    mid = (a.est + b.est) / 2
    t = pd.DataFrame(
        {
            "mid": mid,
            "V": a.V,
            "better": np.where(
                a.varV < b.varV, a.est, np.where(a.varV > b.varV, b.est, mid)
            ),
        }
    )
    t["priorRule"] = np.where(a.est == 100, b.est, np.where(b.est == 100, a.est, mid))
    if c.endswith("uninformed"):
        informed = np.where(a.eps.isna(), b.est, a.est)
        other = np.where(a.eps.isna(), a.est, b.est)
        t["cueAcc"] = 0.5 + 0.5 * (
            (other == 100).astype(float) - (informed == 100).astype(float)
        )
        report("prior detector accuracy", ma(t.reset_index(), "cueAcc"))
        t = t.drop(columns="cueAcc")
    full = (a.ER == 1) & (b.ER == 1) & (a.varV != b.varV)
    tmp = a[full].copy()
    tmp["acc"] = 0.5 + 0.5 * np.sign((a.EX - b.EX) * (b.varV - a.varV))
    print("all estimates valid", len(tmp))
    report(c + " complete EX acc", ma(tmp.reset_index(), "acc"))
    for s in ["EX", "E", "NT", "pct"]:
        x, y = a[s], b[s]
        if s != "NT":
            t[s] = (a.est * x + b.est * y).div(x + y).fillna(mid)
        t[s + "pick"] = np.where(x > y, a.est, np.where(x < y, b.est, mid))
    z = t.drop(columns="V").sub(t.V, axis=0).abs().reset_index()
    print(c, len(z))
    show(z.groupby("m").mean(numeric_only=True))
    report(c + " mean", ma(z, "mid"))
    for col in ["EX", "E", "pct", "EXpick", "Epick", "NTpick", "better", "priorRule"]:
        z["delta"] = z[col] - z.mid
        report(c + " change " + col, ma(z, "delta"))
pd.DataFrame.from_dict(
    summary, orient="index", columns=["estimate", "lower", "upper", "defined"]
).to_csv(out / "pool.csv")
