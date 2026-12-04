"""Parameter specs: fixed values or per-instance random draws.

A spec is resolved with `draw(spec, rng)`:
  5, 0.3, "linear", true    -> used as is
  [lo, hi]  (two numbers)   -> uniform draw per instance (integer draw if both are ints)
  {"choice": [a, b, ...]}   -> one option picked at random (options may themselves be specs)
  {"uniform": [lo, hi]}     -> float draw, even if lo/hi are ints
  {"randint": [lo, hi]}     -> integer draw
  {"value": anything}       -> literal (use this to pass a fixed two-number list)
  {other keys...}           -> each value resolved recursively
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any, List


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def draw(spec: Any, rng: random.Random) -> Any:
    if isinstance(spec, dict):
        if "choice" in spec:
            return draw(rng.choice(spec["choice"]), rng)
        if "uniform" in spec:
            lo, hi = spec["uniform"]
            return rng.uniform(lo, hi)
        if "randint" in spec:
            lo, hi = spec["randint"]
            return rng.randint(lo, hi)
        if "value" in spec:
            return copy.deepcopy(spec["value"])
        return {k: draw(v, rng) for k, v in spec.items()}
    if isinstance(spec, list) and len(spec) == 2 and all(_is_num(x) for x in spec):
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return rng.randint(lo, hi)
        return rng.uniform(lo, hi)
    return copy.deepcopy(spec)


def deep_merge(*dicts: dict) -> dict:
    """Merge left to right; nested dicts merge, everything else is replaced."""
    out: dict = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict) and not _is_spec(v):
                out[k] = deep_merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
    return out


def _is_spec(d: dict) -> bool:
    return bool({"choice", "uniform", "randint", "value"} & set(d))


def dirichlet(rng: random.Random, n: int, alpha: float) -> List[float]:
    g = [rng.gammavariate(alpha, 1.0) for _ in range(n)]
    s = sum(g) or 1.0
    return [x / s for x in g]


def round_probs(p: List[float], digits: int = 2) -> List[float]:
    """Round to `digits` decimals so the shown numbers sum exactly to 1."""
    unit = 10 ** digits
    cents = [int(math.floor(x * unit)) for x in p]
    short = unit - sum(cents)
    order = sorted(range(len(p)), key=lambda i: p[i] * unit - cents[i], reverse=True)
    for i in order[:short]:
        cents[i] += 1
    return [c / unit for c in cents]


def random_probs(rng: random.Random, n: int, alpha: float, digits: int = 2) -> List[float]:
    """Dirichlet(alpha) probabilities, rounded, with every entry > 0."""
    for _ in range(100):
        p = round_probs(dirichlet(rng, n, alpha), digits)
        if min(p) > 0:
            return p
    return round_probs([1.0 / n] * n, digits)


def bisect_root(f, lo: float, hi: float, iters: int = 200) -> float:
    """Root of a function with f(lo) > 0 > f(hi)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def maximize_1d(f, lo: float, hi: float, coarse: int = 2000, fine: int = 400):
    """Grid search then local refinement; robust to mild non-concavity. Returns (x, f(x))."""
    if hi <= lo:
        return lo, f(lo)
    step = (hi - lo) / coarse
    best_x, best_v = lo, f(lo)
    for i in range(1, coarse + 1):
        x = lo + i * step
        v = f(x)
        if v > best_v:
            best_x, best_v = x, v
    if fine <= 0:
        return best_x, best_v
    a, b = max(lo, best_x - step), min(hi, best_x + step)
    for i in range(fine + 1):
        x = a + (b - a) * i / fine
        v = f(x)
        if v > best_v:
            best_x, best_v = x, v
    return best_x, best_v


def golden_max(f, lo: float, hi: float, iters: int = 80) -> float:
    """Argmax of a unimodal function on [lo, hi] (endpoints checked too)."""
    if hi <= lo:
        return lo
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return max((lo, hi, x), key=f)
