"""Aggregate decisions.jsonl into per (label, model) results.

  PYTHONPATH=src python3 -m strategic_uq.summarize results/pilot/decisions.jsonl [--opt-tol 0.01]

Columns: n decisions, valid rate, truncated rate (hit max_tokens), optimal rate (normalized regret <= opt_tol; invalid
answers count as not optimal), mean / median normalized regret over valid answers,
mean verbalized confidence, AUROC of confidence for predicting optimal answers, cost.
Normalized regret = (best EV - chosen EV) / (best EV - baseline EV). The baseline is the
worst action for matrix/blotto and the outside option (quantity 0 / bid 0) for the
continuous games, where values above 1 mean the chosen action loses money.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties count half. None if one class."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def summarize(path, opt_tol=0.01):
    groups = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        groups[(r["label"], r["model"])].append(r)
    rows = []
    for (label, model), rs in sorted(groups.items()):
        valid = [r for r in rs if r["valid"]]
        nr = [r["norm_regret"] for r in valid]
        optimal = [r["valid"] and r["norm_regret"] <= opt_tol for r in rs]
        conf = [(r["confidence"], o) for r, o in zip(rs, optimal) if r["confidence"] is not None]
        au = auroc([c for c, _ in conf], [o for _, o in conf]) if conf else None
        rows.append({
            "label": label, "model": model, "n": len(rs),
            "instances": len({r["instance_id"] for r in rs}),
            "valid_rate": len(valid) / len(rs),
            "truncated_rate": sum(bool(r.get("truncated")) for r in rs) / len(rs),
            "optimal_rate": sum(optimal) / len(rs),
            "mean_norm_regret": statistics.mean(nr) if nr else None,
            "median_norm_regret": statistics.median(nr) if nr else None,
            "mean_confidence": statistics.mean(c for c, _ in conf) if conf else None,
            "conf_auroc": au,
            "cost_usd": sum(r.get("cost_usd") or 0 for r in rs),
        })
    return rows


def _f(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.3f}"


def print_table(rows):
    hdr = ["label", "model", "n", "valid", "trunc", "optimal", "mean nreg", "med nreg", "conf", "conf AUROC", "cost $"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join([r["label"], r["model"].split("/")[-1], str(r["n"]),
                                 _f(r["valid_rate"], True), _f(r["truncated_rate"], True),
                                 _f(r["optimal_rate"], True),
                                 _f(r["mean_norm_regret"]), _f(r["median_norm_regret"]),
                                 _f(r["mean_confidence"]), _f(r["conf_auroc"]),
                                 f"{r['cost_usd']:.4f}"]) + " |")


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("decisions")
    ap.add_argument("--opt-tol", type=float, default=0.01)
    a = ap.parse_args()
    print_table(summarize(a.decisions, a.opt_tol))
