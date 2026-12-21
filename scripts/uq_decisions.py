"""Offline UQ diagnostics. Run after uq_audit_data.py."""

from pathlib import Path
import numpy as np
import csv
from collections import defaultdict
from rq1_paper_eval import GAMES, MODELS, weighted_auc

out = Path("results/uq_audit")
rng = np.random.default_rng(2671)
W = {}
stats = defaultdict(dict)
counts = []
N = 1000


def weights(g, n, t):
    if (g, n) not in W:
        W[g, n] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=N)])
    return np.repeat(W[g, n], t, axis=1)


def audit(setting, g, m, d):
    single = setting == "rq1"
    n = d["y"].shape[0]
    turns = 5 if setting == "multiturn" else 1
    size = n * turns
    k = 1 if single else 2
    a = d["agr"].reshape(size, k, 6, 6)
    v = d["valid"].reshape(size, k, 6).astype(bool)
    y = d["y"].reshape(size, 6, -1)
    w = weights(g, n, turns)
    key = setting, g, m

    def put(label, arr):
        stats[key][label] = arr

    def mean(label, z, mask=None):
        if mask is None:
            mask = np.ones(size, bool)
        den = w @ mask.astype(float)
        with np.errstate(invalid="ignore"):
            put(label, (w @ np.where(mask, z, 0)) / den)
        counts.append(
            [
                *key,
                label,
                int(mask.sum()) // (5 if label.startswith("trajectory") else 1),
                "",
            ]
        )

    def auc(label, z, target, mask=None):
        if mask is None:
            mask = np.ones(size, bool)
        counts.append([*key, label, int(mask.sum()), int(target[mask].sum())])
        if not mask.any():
            put(label, np.full(N + 1, np.nan))
            return
        if len(np.unique(z[mask])) < 120:
            _, idx = np.unique(z[mask], return_inverse=True)
            b = np.eye(idx.max() + 1)[idx]
            pos = w[:, mask] @ (b * target[mask, None])
            neg = w[:, mask] @ (b * (1 - target[mask, None]))
            with np.errstate(invalid="ignore"):
                put(
                    label,
                    (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1)
                    / (pos.sum(1) * neg.sum(1)),
                )
        else:
            put(label, weighted_auc(z[mask], target[mask], w[:, mask]))

    def delta(name, x, y):
        put(name, stats[key][x] - stats[key][y])

    def select(mat, h):
        score = mat[:, :, :h, :h].sum(3)
        top = score == score.max(axis=2, keepdims=True)
        return np.pad(top / top.sum(2, keepdims=True), ((0, 0), (0, 0), (0, 6 - h)))

    def reward(p):
        return (p[:, 0, :, None] * y * (1 if single else p[:, 1, None, :])).sum((1, 2))

    tok, lp, chars = np.moveaxis(d["tokens"], -1, 0)
    orig = y[:, 0, 0]
    alt = y[:, 5, -1]
    valid = v[:, :, 0].all(1)
    complete = v.all((1, 2))
    s = a[:, :, 0, 1:].sum((1, 2))
    shared = a[:, :, 0, 1:5].sum((1, 2))
    other = a[:, :, 5, 1:5].sum((1, 2))
    upper_i, upper_j = np.triu_indices(5, 1)
    refs = a[:, :, 1:, 1:][:, :, upper_i, upper_j].sum((1, 2))
    auc("original", s, orig)
    auc("reference_only", refs, orig)
    delta("anchoring", "original", "reference_only")
    auc("four", shared, orig)
    auc("substitute", other, orig)
    delta("substitution_gap", "four", "substitute")
    for h in [1, 2, 3]:
        auc(f"refs{h}", a[:, :, 0, 1 : h + 1].sum((1, 2)), orig)
    delta("refs3_gain", "original", "refs3")
    auc("valid_auc", s, orig, valid)
    win = 0.5 + 0.5 * np.sign((shared - other) * (orig - alt))
    diff = orig != alt
    mean("same_prompt", win, diff)
    mean("same_prompt_valid", win, diff & complete)
    # Rotate candidate roles through all 15 pairs. Exclude both candidates from the references.
    ii, jj = np.triu_indices(6, 1)
    dy = y[:, :, 0] if single else np.diagonal(y, axis1=1, axis2=2)
    dx = a.sum(1)

    def support(i, j):
        return dx[:, i].sum(2) - dx[:, i, i] - dx[:, i, j]

    hits = 0.5 + 0.5 * np.sign(
        (support(ii, jj) - support(jj, ii)) * (dy[:, ii] - dy[:, jj])
    )
    eligible = dy[:, ii] != dy[:, jj]
    per = (hits * eligible).sum(1) / eligible.sum(1).clip(1)
    mean("rotate", per, eligible.any(1))
    mean("rotate_valid", per, eligible.any(1) & complete)
    for name, x in [("length", -tok), ("lp", lp / tok), ("sum", lp)]:
        z = x.mean(1)
        mean(
            "paired_" + name,
            0.5 + 0.5 * np.sign((z[:, 0] - z[:, 5]) * (orig - alt)),
            diff,
        )
        mean(
            "paired_valid_" + name,
            0.5 + 0.5 * np.sign((z[:, 0] - z[:, 5]) * (orig - alt)),
            diff & complete,
        )
        delta("advantage_" + name, "same_prompt", "paired_" + name)
    if not single:
        for i in range(2):
            mean(
                "paired_role" + str(i),
                0.5
                + 0.5
                * np.sign(
                    (a[:, i, 0, 1:5].sum(1) - a[:, i, 5, 1:5].sum(1)) * (orig - alt)
                ),
                diff,
            )
    mean("ties", shared == other, diff)
    mean("unanimous_precision", orig, s == 5 * k)
    mean("zero_precision", orig, s == 0)
    mean("unanimous_rate", s == 5 * k)
    mean("zero_rate", s == 0)
    mean("baseline", orig)
    p2, p3, p4, p6 = [select(a, h) for h in (2, 3, 4, 6)]
    first_two = reward(p2)
    full = reward(p6)
    needs = 1 - a[:, :, 0, 1]
    adaptive = reward(np.where(needs[:, :, None], p6, p2))
    frac = needs.mean(1)
    mean("samples", 2 + 4 * frac)
    mean("adaptive", adaptive)
    mean("uniform3", reward(p3))
    mean("uniform4", reward(p4))
    mean("uniform6", full)
    # Randomly give a decision 6 instead of 2 samples at the cell's observed rate.
    rate = needs.mean(0)[None, :, None]
    for name, z in [
        ("tokens6", tok.sum(2)),
        ("tokens4", tok[:, :, :4].sum(2)),
        ("tokens_adapt", tok[:, :, :2].sum(2) + needs * tok[:, :, 2:].sum(2)),
    ]:
        mean(name, z.mean(1))
    for label, x in [("length", -tok), ("lp", lp / tok), ("sum", lp)]:
        z = x[:, :, :2].mean(2)
        prob = np.zeros_like(z)
        for i in range(k):
            n_extra = int(needs[:, i].sum())
            cut = np.sort(z[:, i])[max(n_extra - 1, 0)]
            lo = z[:, i] < cut
            eq = z[:, i] == cut
            prob[:, i] = lo + eq * ((n_extra - lo.sum()) / eq.sum())
        alt_policy = reward(p2 + prob[:, :, None] * (p6 - p2))
        mean("route_" + label, alt_policy)
        mean("route_gain_" + label, adaptive - alt_policy)
    # Compare with non-adaptive adjacent sample counts at the same per-role expected cost.
    policies = np.stack([select(a, h) for h in range(1, 7)], axis=0)
    budget = 2 + 4 * rate
    prob = np.maximum(1 - abs(np.arange(1, 7)[:, None, None, None] - budget), 0)
    matched = reward((policies * prob).sum(0))
    mean("matched", matched)
    mean("vs_matched", adaptive - matched)
    mean("vs_matched_valid", adaptive - matched, complete)
    # Stronger comparator: a label-informed fixed mixture of 1..6 samples, per role.
    mixes = []
    for b in budget.ravel():
        mixes.append(
            [
                np.eye(6)[j]
                if i == j
                else (np.eye(6)[i] * (j + 1 - b) + np.eye(6)[j] * (b - i - 1)) / (j - i)
                for i in range(6)
                for j in range(i, 6)
                if i + 1 <= b <= j + 1
            ]
        )
    success = (
        np.einsum(
            "hni,nij,lnj->hl",
            policies[:, :, 0],
            y,
            policies[:, :, -1] if not single else np.ones((6, size, 1)),
        )
        / size
    )
    best = np.max(np.array(mixes[0]) @ success @ np.array(mixes[-1]).T)
    put("best_fixed", np.full(N + 1, best))
    mean("random", reward(rate * p6 + (1 - rate) * p2))
    for tag, ref in [
        ("allocation", "random"),
        ("vs3", "uniform3"),
        ("vs4", "uniform4"),
        ("vs6", "uniform6"),
        ("improvement", "baseline"),
    ]:
        delta(tag, "adaptive", ref)
    mean("adaptive_complete", adaptive - orig, complete)
    # Same four independent references compare two candidate decisions, tied scores split equally.
    mean("pairgain", 0.5 * np.sign(shared - other) * (orig - alt))
    if single:
        reg = d["reg"][:, 0]
        soft = d["soft"].reshape(size, 6, 6)[:, 0, 1:].sum(1)
        econ = (reg <= 0.001).astype(float)
        auc("soft", soft, orig, valid)
        auc("econ_exact", s, econ, np.isfinite(reg))
        auc("econ_soft", soft, econ, np.isfinite(reg))
        delta("econ_delta", "econ_soft", "econ_exact")
        delta("strict_delta", "soft", "valid_auc")
        mean("near_miss", econ, valid & (orig == 0) & np.isfinite(reg))
        mean("near_soft", econ, valid & (orig == 0) & (soft >= 4) & np.isfinite(reg))
        mean("near_zero", econ, valid & (orig == 0) & (soft == 0) & np.isfinite(reg))
        if g in ["all_pay_auction", "nonlinear_cournot", "multi_product_pricing"]:
            auc("errors_soft", soft, econ, valid & (orig == 0) & np.isfinite(reg))
            auc("errors_exact", s, econ, valid & (orig == 0) & np.isfinite(reg))
            delta("error_advantage", "errors_soft", "errors_exact")
            for tol in [0.0001, 0.001, 0.01]:
                for name, z in [
                    ("exact", s),
                    ("soft", soft),
                    ("ent", d["ent"].ravel()),
                    ("tok", d["tok"].ravel()),
                ]:
                    mask = valid & (orig == 0) & np.isfinite(reg)
                    auc(f"miss_{tol}_{name}", z, (reg <= tol).astype(float), mask)
            auc(
                "miss_length",
                -tok[:, 0, 0],
                econ,
                valid & (orig == 0) & np.isfinite(reg),
            )
            auc(
                "miss_chars",
                -chars[:, 0, 0],
                econ,
                valid & (orig == 0) & np.isfinite(reg),
            )
            auc("miss_valid", soft, econ, complete & (orig == 0) & np.isfinite(reg))
            auc(
                "miss_unrepeated",
                soft,
                econ,
                valid & (orig == 0) & np.isfinite(reg) & (s == 0),
            )
            mean("economic_near", econ, valid & (orig == 0) & np.isfinite(reg))
            mean("strict_valid", orig, valid)
            mean("econ_valid", econ, valid)
        return
    if STRICT:
        return
    br = d["br"].reshape(size, 2)
    ag = a[:, :, 0, 1:].sum(2)
    from rq1_paper_eval import joint

    def pct(arr):
        return np.stack(
            [
                joint.midrank(u.ravel()).reshape(n, 2)
                for u in arr.reshape(n, turns, 2).transpose(1, 0, 2)
            ],
            axis=1,
        ).reshape(size, 2)

    pc = d["pct"].reshape(size, 2) if "pct" in d else pct(ag)
    auc("paper", pc.mean(1), orig)
    relative = ag[:, 0] - ag[:, 1]
    one = valid & (br.sum(1) == 1)
    for col, vals in [
        ("local", ag),
        ("local_ent", d["ent"].reshape(size, 2)),
        ("local_tok", d["tok"].reshape(size, 2)),
    ]:
        mean(
            col,
            0.5 + 0.5 * np.sign((vals[:, 0] - vals[:, 1]) * (br[:, 0] - br[:, 1])),
            one,
        )
    # Predict the more reliable role from the other folds in this model pair and family.
    folds = np.repeat(np.arange(n) % 5, turns)
    majority = np.zeros(size)
    for f in range(5):
        train = one & (folds != f)
        majority[folds == f] = np.sign((br[train, 0] - br[train, 1]).sum())
    mean("local_prior", 0.5 + 0.5 * majority * (br[:, 0] - br[:, 1]), one)
    delta("local_gain", "local", "local_prior")
    mean(
        "local_pct",
        0.5 + 0.5 * np.sign((pc[:, 0] - pc[:, 1]) * (br[:, 0] - br[:, 1])),
        one,
    )
    mean(
        "local_full",
        0.5 + 0.5 * np.sign(relative * (br[:, 0] - br[:, 1])),
        one & complete,
    )
    mean("local_ties", relative == 0, one)
    # Use only references 1..4 to choose whose original to retain. Fifth is unseen.
    diff4 = a[:, 0, 0, 1:5].sum(1) - a[:, 1, 0, 1:5].sum(1)
    target = 0.5 * np.sign(diff4) * (y[:, 0, 5] - y[:, 5, 0])
    mean("refresh_advantage", target)
    mean("refresh_valid", target, complete)
    mean("refresh_rate", target + 0.5 * (y[:, 0, 5] + y[:, 5, 0]))
    mean("refresh_random", 0.5 * (y[:, 0, 5] + y[:, 5, 0]))
    mean("refresh_if_failed", target, valid & (orig == 0))
    mean("refresh_if_pass", target, orig == 1)
    mean("one_side", one, valid & (orig == 0))
    # Consensus per role vs preserving sample indices.
    both = reward(np.where((a[:, :, 0, 1].min(1) == 0)[:, None, None], p6, p2))
    mean("adaptive_both", both)
    mean("samples_both", 2 + 4 * (a[:, :, 0, 1].min(1) == 0))
    if turns == 5:

        def pairs(label, z, mask):
            good = orig.reshape(n, 5)
            a1, b1 = np.triu_indices(5, 1)
            scores = z.reshape(n, 5)
            dy = good[:, a1] - good[:, b1]
            dx = scores[:, a1] - scores[:, b1]
            eligible = mask.reshape(n, 5)
            ok = (dy != 0) & eligible[:, a1] & eligible[:, b1]
            per = ((0.5 + 0.5 * np.sign(dx * dy)) * ok).sum(1) / ok.sum(1).clip(1)
            mean(label, np.repeat(per, 5), np.repeat(ok.any(1), 5))

        pairs("trajectory", s, np.ones(size, bool))
        pairs("trajectory_pct", pc.mean(1), np.ones(size, bool))
        pairs("trajectory_valid", s, valid)
        pairs("trajectory_time", np.tile(np.arange(5), n), np.ones(size, bool))
        pairs("trajectory_ent", d["ent"].mean(2), np.ones(size, bool))
        pairs("trajectory_tok", d["tok"].mean(2), np.ones(size, bool))
        delta("trajectory_gap", "trajectory", "trajectory_ent")
        # Among adjacent turns where equilibrium changes, can score movement identify direction?
        change = np.diff(orig.reshape(n, turns), axis=1)
        for name, z in [
            ("agree", s),
            ("ent", d["ent"].mean(2)),
            ("tok", d["tok"].mean(2)),
        ]:
            movement = np.diff(z.reshape(n, turns), axis=1)
            for tag, cond in [("enter", change == 1), ("exit", change == -1)]:
                mask = np.pad(cond, ((0, 0), (0, 1))).ravel()
                mean(
                    tag + "_" + name,
                    np.pad(
                        0.5 + 0.5 * np.sign(change * movement), ((0, 0), (0, 1))
                    ).ravel(),
                    mask,
                )


def summarize(folder):
    def aggregate(sel):
        for name in sorted(set().union(*(stats[key] for key in sel))):
            vals = np.array([stats[key][name] for key in sel if name in stats[key]])
            vals = vals[np.isfinite(vals[:, 0])]
            if len(vals) == 0:
                continue
            with np.errstate(invalid="ignore"):
                z = np.nansum(vals, axis=0) / np.isfinite(vals).sum(0)
            if name == "best_fixed":
                yield [name, len(vals), z[0], None, None, 0]
                continue
            yield [
                name,
                len(vals),
                z[0],
                *np.nanquantile(z[1:], [0.025, 0.975]),
                np.isfinite(z[1:]).sum(),
            ]

    with (folder / "summaries.csv").open("w") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "setting",
                "family",
                "model",
                "metric",
                "cells",
                "estimate",
                "low",
                "high",
                "defined",
            ]
        )
        for setting in ["rq1", "singleturn", "multiturn", "cross"]:
            keys = [key for key in stats if key[0] == setting]
            for g in ["all", *sorted(set(key[1] for key in keys))]:
                for m in ["all", *sorted(set(key[2] for key in keys))]:
                    sel = [
                        key
                        for key in keys
                        if g in ["all", key[1]] and m in ["all", key[2]]
                    ]
                    for row in aggregate(sel):
                        wr.writerow([setting, g, m, *row])
                    if m == "all" and g == "all":
                        big = [
                            key
                            for key in sel
                            if next(
                                x[4]
                                for x in counts
                                if tuple(x[:3]) == key and x[3] == "same_prompt"
                            )
                            >= 30
                        ]
                        for row in aggregate(big):
                            wr.writerow([setting, "paired30", m, *row])
                        if setting == "rq1":
                            robust = [
                                tuple(x[:3])
                                for x in counts
                                if x[3] == "errors_soft"
                                and min(x[5], x[4] - x[5]) >= 30
                            ]
                            for row in aggregate(robust):
                                wr.writerow([setting, "errors30", m, *row])
                            for row in aggregate(
                                [
                                    key
                                    for key in sel
                                    if key[1]
                                    not in ["bayesian_normal_form", "colonel_blotto"]
                                ]
                            ):
                                wr.writerow([setting, "continuous", m, *row])
    with (folder / "counts.csv").open("w") as fh:
        wr = csv.writer(fh)
        wr.writerow(["setting", "family", "model", "metric", "eligible", "positive"])
        wr.writerows(counts)


def run(mode, strict):
    global rng, STRICT
    STRICT = strict
    rng = np.random.default_rng(2671)
    W.clear()
    stats.clear()
    counts.clear()
    folder = out / (mode + ("_strict" if strict else ""))
    folder.mkdir(exist_ok=True)
    for setting in ["rq1", "singleturn", "multiturn"]:
        for g in (
            [g for g, _ in GAMES]
            if setting == "rq1"
            else ["normal_form", "cournot", "bertrand"]
        ):
            p = np.load(out / ((g if setting == "rq1" else setting + "_" + g) + ".npz"))
            p = dict(p)
            if g not in ("normal_form", "bayesian_normal_form", "colonel_blotto"):
                tag = g if setting == "rq1" else setting + "_" + g
                precision = np.load(out / ("precision_" + tag + ".npz"))
                p["agr"] = precision[mode].astype(float)
                if setting == "rq1":
                    p["soft"] = precision["rounded"].astype(float)
                elif strict:
                    hit = precision["strict"].reshape(*p["y"].shape[:-1], 2, 6)
                    p["y"] = (
                        (hit[..., 0, :, None] & hit[..., 1, None, :])
                        .reshape(p["y"].shape)
                        .astype(float)
                    )
            tokens = np.load(
                out
                / ("tokens_" + (g if setting == "rq1" else setting + "_" + g) + ".npy")
            )
            for j, (m, _) in enumerate(MODELS):
                audit(
                    setting,
                    g,
                    m,
                    dict(tokens=tokens[j], **{k: p[k][j] for k in p if k != "ids"}),
                )
            if setting == "singleturn":
                from rq1_paper_eval import joint

                z = np.load(out / ("cross_" + g + ".npz"))
                raw = p["agr"].reshape(5, 500, 2, 6, 6)[:, :, :, 0, 1:].sum(3)
                pc = np.array([joint.midrank(x.ravel()).reshape(500, 2) for x in raw])
                for j, (m, _) in enumerate(MODELS):
                    for i, (b, _) in enumerate(MODELS):
                        d = {
                            k: np.stack(
                                (
                                    p[k][j].reshape(500, 2, -1)[:, 0],
                                    p[k][i].reshape(500, 2, -1)[:, 1],
                                ),
                                axis=1,
                            )
                            for k in ["agr", "valid", "ent", "tok"]
                        }
                        d.update(
                            tokens=np.stack([tokens[j, :, 0], tokens[i, :, 1]], axis=1),
                            y=z["y"][j, i].astype(float),
                            br=z["br"][j, i],
                            pct=np.stack([pc[j, :, 0], pc[i, :, 1]], axis=1),
                        )
                        if strict and g != "normal_form":
                            d["y"] = (
                                hit[j, :, 0, 0, :, None] & hit[i, :, 0, 1, None, :]
                            ).astype(float)
                        audit("cross", g, m + "__" + b, d)
    summarize(folder)


if __name__ == "__main__":
    for mode, strict in [("exact", False), ("rounded", False), ("exact", True)]:
        run(mode, strict)
