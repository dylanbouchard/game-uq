"""Align all six token likelihoods and completion lengths with cached decisions."""

from uq_audit_data import read, models, root, out, q, np


def values(r):
    assert r["n_tokens"] > 0
    return r["n_tokens"], r["lp_sum"], len(r["answer"])


for g, _ in q.GAMES:
    items = []
    for m in models:
        t = {
            (r["id"], r["sample"]): values(r)
            for r in read(q.RQ1 / "nli_v1/records" / (m + ".jsonl.gz"))
            if r["game"] == g
        }
        assert len(t) == 6000
        items.append([t[k] for k in sorted(t)])
    np.save(out / ("tokens_" + g + ".npy"), np.array(items).reshape(5, 1000, 1, 6, 3))
d = {
    (r["id"], r["sample"]): values(r)
    for f in (root / "nli_inputs").glob("*.gz")
    for r in read(f)
}
assert len(d) == 360000
for setting in ["singleturn", "multiturn"]:
    for g in ["normal_form", "cournot", "bertrand"]:
        ids = np.load(out / (setting + "_" + g + ".npz"))["ids"]
        rows = []
        for m in models:
            for k in ids:
                for t in range(1, 6) if setting == "multiturn" else [0]:
                    for i in [1, 2]:
                        key = (
                            f"multiturn|{m}__{m}|{k}|t{t}|p{i}"
                            if t
                            else f"singleturn|{m}|{k}__p{i}"
                        )
                        rows.append([d[key, j] for j in range(6)])
        np.save(
            out / ("tokens_" + setting + "_" + g + ".npy"),
            np.array(rows).reshape(5, -1, 2, 6, 3),
        )
