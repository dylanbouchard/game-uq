"""Reconstruct the six actions and their labels. Run from repository root."""

import gzip, json, sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import rq1_paper_eval as q

sys.path.insert(0, "experiments/equilibrium_attainment")
import uq
import games as G

root = Path("results/equilibrium_attainment/full_v1/merged")
out = Path("results/uq_audit")
out.mkdir(exist_ok=True)
models = [m for m, _ in q.MODELS]


def read(p):
    return map(json.loads, gzip.open(p) if p.suffix == ".gz" else p.open())


def rq1():
    for g, _ in q.GAMES:
        truth = {
            x["id"]: x
            for x in read(Path("experiments/individual_optimality") / (g + ".jsonl"))
        }
        rec = []
        for m in models:
            wb = {
                r["id"]: r
                for r in read(
                    q.RQ1 / "auroc_v1" / m / "whitebox/whitebox_scores.jsonl.gz"
                )
                if r["game"] == g
            }
            nl = {
                r["id"]: r
                for r in read(q.RQ1 / "nli_v1" / m / "nli_scores.jsonl.gz")
                if r["game"] == g
            }
            for k in sorted(truth):
                r = nl[k]

                def grade(a):
                    return q.grader.grade(
                        dict(
                            id=k,
                            game=g,
                            response=dict(
                                choices=[
                                    dict(
                                        message=dict(content="ANSWER: " + a),
                                        finish_reason="stop",
                                    )
                                ]
                            ),
                        ),
                        truth[k],
                    )

                z = [grade(a) for a in r["answers"]]
                actions = [q.parse(a, g) for a in r["answers"]]
                agr = [[u is not None and u == v for v in actions] for u in actions]
                soft = [[q.agree(g, u, v, "0.01") for v in actions] for u in actions]
                rec.append(
                    dict(
                        y=[a["best_response"] for a in z],
                        valid=[a["valid"] for a in z],
                        reg=[a["relative_regret"] for a in z],
                        agr=agr,
                        soft=soft,
                        original=wb[k]["best_response"],
                        ent=r["entail"],
                        tok=wb[k]["negent_mean"],
                    )
                )
        print(
            g,
            "grade mismatches",
            sum(v["original"] != v["y"][0] for v in rec),
            flush=True,
        )
        np.savez_compressed(
            out / (g + ".npz"),
            **{
                k: np.asarray([v[k] for v in rec], dtype=float).reshape(5, 1000, -1)
                for k in rec[0]
            },
        )


def rq2():
    inst = uq.load_inst(Path("experiments/equilibrium_attainment/full"))
    scores = {r["key"]: r for r in read(root / "evaluation/response_scores.jsonl.gz")}
    acts = {k: {} for k in scores}
    for key, meta, j, r in uq.iter_responses(root, inst):
        x = uq.P.parse(
            meta["family"],
            inst[meta["instance"]]["parameters"],
            meta["player"],
            r["response"]["choices"][0]["message"].get("content"),
        )[1]
        assert j not in acts[key]
        acts[key][j] = x
    assert len(acts) == 60000 and all(len(x) == 6 for x in acts.values())
    print("Parsed 360k", flush=True)
    for setting in ["singleturn", "multiturn"]:
        mt = setting == "multiturn"
        profiles = {}
        for r in read(
            root
            / "evaluation"
            / ("multiturn_turns.jsonl.gz" if mt else "singleturn_profiles.jsonl.gz")
        ):
            if not mt and r["model1"] != r["model2"]:
                continue
            profiles[
                (r["pairing"].split("__")[0], r["trajectory"], r["turn"])
                if mt
                else (r["model1"], r["instance"], None)
            ] = r
        for g in ["normal_form", "cournot", "bertrand"]:
            ids = sorted(
                k
                for k, v in inst.items()
                if v["family"] == g and (models[0], k, 1 if mt else None) in profiles
            )
            rec = []
            for k in ids:
                p = inst[k]["parameters"]
                eq = G.decode_instance(inst[k])

                @lru_cache(None)
                def label(x, y):
                    return int(
                        x is not None
                        and y is not None
                        and G.label_profile(g, p, (x, y), eq["nash_payoffs"])["nash"]
                    )

                for m in models:
                    for turn in range(1, 6) if mt else [None]:
                        r = profiles[m, k, turn]
                        keys = [
                            f"multiturn|{m}__{m}|{k}|t{turn}|p{i}"
                            if mt
                            else f"singleturn|{m}|{k}__p{i}"
                            for i in [1, 2]
                        ]
                        a = [[acts[key][j] for j in range(6)] for key in keys]
                        agr = [
                            [[uq.agrees(g, p, x, y) for x in b] for y in b] for b in a
                        ]
                        assert all(
                            sum(z[0][1:]) / 5 == scores[key]["strat_agree"]
                            for z, key in zip(agr, keys)
                        )
                        mat = [[label(x, y) for y in a[1]] for x in a[0]]
                        assert mat[0][0] == r["nash"]
                        br = [np.nan, np.nan]
                        if r["valid"]:
                            br = [
                                (
                                    v["new_best_response"]
                                    if mt
                                    else (
                                        v["regret"] == 0
                                        if g == "normal_form"
                                        else v["normalized_regret"] <= 0.001
                                    )
                                )
                                for v in r["players"]
                            ]
                            assert all(br) == r["nash"]
                        rec.append(
                            dict(
                                agr=agr,
                                y=mat,
                                valid=[[x is not None for x in b] for b in a],
                                br=br,
                                ent=[scores[key]["entail"] for key in keys],
                                tok=[scores[key]["negent_mean"] for key in keys],
                            )
                        )
            print(setting, g, len(rec), flush=True)
            np.savez_compressed(
                out / (setting + "_" + g + ".npz"),
                ids=ids,
                **{
                    k: np.asarray([v[k] for v in rec], dtype=float)
                    .reshape(len(ids), 5, 5 if mt else 1, -1)
                    .transpose(1, 0, 2, 3)
                    for k in rec[0]
                },
            )


if __name__ == "__main__":
    rq1()
    rq2()
