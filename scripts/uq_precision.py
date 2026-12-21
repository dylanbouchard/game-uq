"""Rebuild exact and nearest-rounding matches, preserving literal precision."""

from uq_audit_data import uq, root, out, models, q, read, np, Path, G
import re, csv, gzip, json
from fractions import Fraction


def compatible(x, y):
    a, p = x
    b, r = y
    if a == b:
        return True
    if r is not None and (p is None or r < p):
        a, b, p, r = b, a, r, p
    return (
        p is not None
        and p >= 2
        and (r is None or r > p)
        and 2 * 10**p * abs(a - b) <= 1
    )


def matrices(items, truth):
    exact = np.zeros((6, 6), bool)
    rounded = exact.copy()
    for i, x in enumerate(items):
        for j in range(i + 1):
            y = items[j]
            if x is None or y is None:
                continue
            exact[i, j] = exact[j, i] = all(u[0] == v[0] for u, v in zip(x, y))
            rounded[i, j] = rounded[j, i] = exact[i, j] or all(
                compatible(u, v) for u, v in zip(x, y)
            )
    correct = [
        x is not None and all(compatible(u, (v, None)) for u, v in zip(x, truth))
        for x in items
    ]
    strict = [x is not None and all(u[0] == v for u, v in zip(x, truth)) for x in items]
    return exact, rounded, correct, strict


def save(tag, rows, shape):
    exact, rounded, compatible_y, strict = map(np.array, zip(*rows))
    x = np.load(out / (tag + ".npz"))
    v = x["valid"].reshape(-1, 6)
    assert np.array_equal(v, np.diagonal(exact, axis1=1, axis2=2))
    loose = x["soft" if "soft" in x else "agr"].reshape(-1, 6, 6)
    extra = (loose[:, 0, 1:] > 0) & ~exact[:, 0, 1:]
    print(
        tag,
        "extra",
        extra.sum(),
        "roundable",
        np.sum(extra & rounded[:, 0, 1:]),
        flush=True,
    )
    if "soft" in x:
        assert np.array_equal(exact, x["agr"].reshape(-1, 6, 6))
    np.savez_compressed(
        out / ("precision_" + tag + ".npz"),
        exact=exact.reshape(*shape, -1),
        rounded=rounded.reshape(*shape, -1),
        compatible=compatible_y.reshape(*shape, -1),
        strict=strict.reshape(*shape, -1),
        extra=extra,
        consistent=extra & rounded[:, 0, 1:],
    )


for g, _ in q.GAMES[2:]:
    truths = {
        x["id"]: x
        for x in read(Path("experiments/individual_optimality") / (g + ".jsonl"))
    }
    rows = []
    for m in models:
        nl = {
            r["id"]: r
            for r in read(q.RQ1 / "nli_v1" / m / "nli_scores.jsonl.gz")
            if r["game"] == g
        }
        for k in sorted(truths):
            d = truths[k]
            target = q.grader.exact_optimum(g, d["parameters"], d["optimal_action"])
            items = []
            for ans in nl[k]["answers"]:
                _, x, e = q.grader.parse_answer("ANSWER: " + ans, g)
                items.append(None if e else x if g == "multi_product_pricing" else [x])
            rows.append(
                matrices(items, target if isinstance(target, tuple) else [target])
            )
    save(g, rows, (5, 1000))

inst = uq.load_inst(Path("experiments/equilibrium_attainment/full"))
records = {
    (r["id"], r["sample"]): r["answer"]
    for f in (root / "nli_inputs").glob("*.gz")
    for r in read(f)
}
tols = json.load(gzip.open(root / "evaluation/paper/strat_agree_tolerances.json.gz"))
for setting in ["singleturn", "multiturn"]:
    for g in ["cournot", "bertrand"]:
        tag = setting + "_" + g
        ids = np.load(out / (tag + ".npz"))["ids"]
        rows = []
        for m in models:
            for k in ids:
                d = inst[k]
                for t in range(1, 6) if setting == "multiturn" else [0]:
                    for i in [1, 2]:
                        key = (
                            f"multiturn|{m}__{m}|{k}|t{t}|p{i}"
                            if t
                            else f"singleturn|{m}|{k}__p{i}"
                        )
                        items = []
                        for j in range(6):
                            raw = records[key, j]
                            _, x, e = uq.P.parse(
                                g, d["parameters"], i - 1, "ANSWER: " + raw
                            )
                            literal = re.fullmatch(r"[+-]?\d*\.(\d+)", raw.strip())
                            places = len(literal[1]) if literal else None
                            items.append(None if e else [(x, places)])
                        z = matrices(items, [Fraction(d["nash"][i - 1])])
                        assert z[0][0, 1:].sum() / 5 == tols[key]["0"], key
                        rows.append(z)
        save(tag, rows, (5, len(ids), 5 if setting == "multiturn" else 1))
