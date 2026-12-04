"""Quantity-competition games with randomized, non-textbook parameters.

cournot:      best response to rivals whose (possibly random) quantities are stated,
              with optional nonlinear demand, quadratic costs, and a capacity limit.
stackelberg:  you lead; the follower is a mix of types (profit-maximizers with their own
              costs, or fixed-quantity firms), so you must anticipate each type's reply.
"""
from __future__ import annotations

import math

from ..params import draw, golden_max, maximize_1d, random_probs
from .base import Game, fmt, parse_number

DEMAND_PARAMS = {
    "linear": {"a": [60.0, 140.0], "b": [0.5, 2.0]},
    "exponential": {"a": [60.0, 140.0], "b": [0.005, 0.03]},
    "power": {"a": [100.0, 300.0], "k": [0.6, 1.2]},
}
DIGITS = {("linear", "a"): 2, ("linear", "b"): 2, ("exponential", "a"): 2,
          ("exponential", "b"): 4, ("power", "a"): 2, ("power", "k"): 2}


def price(d, q):
    t = d["type"]
    if t == "linear":
        return max(0.0, d["a"] - d["b"] * q)
    if t == "exponential":
        return d["a"] * math.exp(-d["b"] * q)
    if t == "power":
        return d["a"] / (1.0 + q) ** d["k"]
    raise ValueError(t)


def competitive_q(d, c):
    """Total quantity at which price falls to marginal cost c (an upper bound on output)."""
    t = d["type"]
    if c >= d["a"]:
        return 0.0
    if t == "linear":
        return (d["a"] - c) / d["b"]
    if t == "exponential":
        return math.log(d["a"] / c) / d["b"] if c > 0 else 50 / d["b"]
    return (d["a"] / c) ** (1 / d["k"]) - 1 if c > 0 else 1e6


def demand_text(d):
    t = d["type"]
    if t == "linear":
        return f"P = {d['a']:g} - {d['b']:g} * Q   (P = 0 if this would be negative)"
    if t == "exponential":
        return f"P = {d['a']:g} * exp(-{d['b']:g} * Q)"
    return f"P = {d['a']:g} / (1 + Q)^{d['k']:g}"


def cost_text(c1, c2):
    if c2:
        return f"cost of producing q units is C(q) = {c1:g} * q + {c2:g} * q^2"
    return f"cost is {c1:g} per unit produced"


def _demand(rng, p):
    t = draw(p["demand_type"], rng)
    spec = p["demand_params"][t]
    d = {"type": t}
    for k, v in spec.items():
        d[k] = round(float(draw(v, rng)), DIGITS.get((t, k), 2))
    return d


_COMMON = {
    "demand_type": "linear",            # "linear" | "exponential" | "power" | {"choice": [...]}
    "demand_params": DEMAND_PARAMS,     # per-type parameter ranges
    "cost_linear": [5.0, 30.0],
    "cost_quadratic": 0.0,
    "capacity_share": None,             # capacity = share * competitive output; None = no cap
    "opp_concentration": 1.0,
}
ALL_DEMANDS = {"choice": ["linear", "exponential", "power"]}


class _Quantity(Game):
    ANSWER_FORMAT = "ANSWER: <quantity, up to two decimals>"

    def _own(self, rng, p, d):
        c1 = round(float(draw(p["cost_linear"], rng)), 2)
        c2 = round(float(draw(p["cost_quadratic"], rng)), 3)
        qc = competitive_q(d, c1)
        share = draw(p["capacity_share"], rng)
        cap = round(float(share) * qc, 2) if share is not None else None
        return c1, c2, qc, cap

    def parse(self, answer, s):
        x = parse_number(answer)
        if x is None or x < 0:
            return None
        if s.get("capacity") is not None and x > s["capacity"] + 0.005:
            return None
        return round(x, 2)

    def format_action(self, action):
        return fmt(action)

    def _upper(self, s):
        u = competitive_q(s["demand"], s["cost_linear"])
        return min(u, s["capacity"]) if s.get("capacity") is not None else u

    def random_action(self, s, rng):
        return round(rng.uniform(0, self._upper(s)), 2)

    def solve(self, s):
        hi = self._upper(s)
        best, bv = maximize_1d(lambda q: self.value(q, s), 0.0, hi, **self._grid)
        return round(best, 2), bv, self.value(0.0, s)

    def _header(self, s):
        txt = [f"Market price: {demand_text(s['demand'])}, where Q is the total quantity "
               f"produced by all firms.",
               f"Your {cost_text(s['cost_linear'], s['cost_quadratic'])}."]
        if s.get("capacity") is not None:
            txt.append(f"You can produce at most {s['capacity']:g} units.")
        txt.append("Your profit = P * (your quantity) - (your cost).")
        return txt


class CournotGame(_Quantity):
    name = "cournot"
    _grid = {"coarse": 2000, "fine": 400}
    DEFAULTS = dict(_COMMON, **{
        "n_rivals": 1,
        "rival_points": 1,          # support size of each rival's quantity (1 = known quantity)
        "rival_share": [0.1, 0.4],  # rival quantities as a share of competitive output
    })
    PRESETS = {
        1: {},
        2: {"demand_type": ALL_DEMANDS},
        3: {"demand_type": ALL_DEMANDS, "n_rivals": 2, "rival_points": 2,
            "cost_quadratic": [0.0, 0.1]},
        4: {"demand_type": ALL_DEMANDS, "n_rivals": [2, 3], "rival_points": 3,
            "cost_quadratic": [0.0, 0.1], "capacity_share": [0.1, 0.35]},
    }

    def generate(self, rng, p):
        d = _demand(rng, p)
        c1, c2, qc, cap = self._own(rng, p, d)
        rivals = []
        for _ in range(int(draw(p["n_rivals"], rng))):
            k = int(draw(p["rival_points"], rng))
            qs = sorted({round(float(draw(p["rival_share"], rng)) * qc, 2) for _ in range(k)})
            probs = random_probs(rng, len(qs), float(draw(p["opp_concentration"], rng)))
            rivals.append([[w, q] for w, q in zip(probs, qs)])
        return {"demand": d, "cost_linear": c1, "cost_quadratic": c2, "capacity": cap,
                "rivals": rivals}

    def _total_dist(self, s):
        dist = {0.0: 1.0}
        for r in s["rivals"]:
            new = {}
            for tot, pt in dist.items():
                for w, q in r:
                    key = round(tot + q, 6)
                    new[key] = new.get(key, 0.0) + pt * w
            dist = new
        return list(dist.items())

    def value(self, q, s):
        d = s["demand"]
        rev = q * sum(w * price(d, q + r) for r, w in self._total_dist(s))
        return rev - s["cost_linear"] * q - s["cost_quadratic"] * q * q

    def prompt(self, s):
        n = len(s["rivals"])
        txt = ["You run a firm that competes by choosing how many units to produce. All firms "
               "choose their quantities at the same time, and the market price depends on total "
               "output."] + self._header(s)
        txt += ["", f"There {'is 1 other firm' if n == 1 else f'are {n} other firms'}. "
                    "You know how they will behave:"]
        for i, r in enumerate(s["rivals"]):
            if len(r) == 1:
                txt.append(f"  Firm {i + 2} produces {r[0][1]:g} units.")
            else:
                opts = "; ".join(f"{q:g} units with probability {w:.2f}" for w, q in r)
                txt.append(f"  Firm {i + 2} produces {opts}.")
        if n > 1 or any(len(r) > 1 for r in s["rivals"]):
            txt.append("Other firms' quantities are independent of each other and of your choice.")
        txt += ["", "Choose the quantity that maximizes your expected profit."]
        return "\n".join(txt)


class StackelbergGame(_Quantity):
    name = "stackelberg"
    _grid = {"coarse": 600, "fine": 200}
    DEFAULTS = dict(_COMMON, **{
        "n_follower_types": 1,
        "fixed_type_prob": 0.0,            # chance each type ignores you and produces a fixed amount
        "follower_cost_linear": [5.0, 30.0],
        "follower_cost_quadratic": 0.0,
        "follower_fixed_share": [0.1, 0.4],
    })
    PRESETS = {
        1: {},
        2: {"demand_type": ALL_DEMANDS},
        3: {"demand_type": ALL_DEMANDS, "n_follower_types": 2, "fixed_type_prob": 0.5},
        4: {"demand_type": ALL_DEMANDS, "n_follower_types": 3, "fixed_type_prob": 0.4,
            "cost_quadratic": [0.0, 0.05], "follower_cost_quadratic": [0.0, 0.05],
            "capacity_share": [0.15, 0.4]},
    }

    def generate(self, rng, p):
        d = _demand(rng, p)
        c1, c2, qc, cap = self._own(rng, p, d)
        k = int(draw(p["n_follower_types"], rng))
        probs = random_probs(rng, k, float(draw(p["opp_concentration"], rng))) if k > 1 else [1.0]
        types = []
        for w in probs:
            if rng.random() < float(draw(p["fixed_type_prob"], rng)):
                types.append({"prob": w, "kind": "fixed",
                              "q": round(float(draw(p["follower_fixed_share"], rng)) * qc, 2)})
            else:
                types.append({"prob": w, "kind": "best_response",
                              "c1": round(float(draw(p["follower_cost_linear"], rng)), 2),
                              "c2": round(float(draw(p["follower_cost_quadratic"], rng)), 3)})
        return {"demand": d, "cost_linear": c1, "cost_quadratic": c2, "capacity": cap,
                "follower_types": types}

    @staticmethod
    def follower_reply(t, q_lead, d):
        if t["kind"] == "fixed":
            return t["q"]
        hi = competitive_q(d, t["c1"]) - q_lead
        if hi <= 0:
            return 0.0
        return golden_max(lambda q: q * price(d, q + q_lead) - t["c1"] * q - t["c2"] * q * q,
                          0.0, hi)

    def value(self, q, s):
        d = s["demand"]
        rev = q * sum(t["prob"] * price(d, q + self.follower_reply(t, q, d))
                      for t in s["follower_types"])
        return rev - s["cost_linear"] * q - s["cost_quadratic"] * q * q

    def prompt(self, s):
        types = s["follower_types"]
        txt = ["You are the leader firm in a two-firm market. You choose your production "
               "quantity first; the other firm (the follower) observes your quantity and then "
               "chooses its own. The market price depends on total output."] + self._header(s)
        txt.append("")
        if len(types) == 1:
            txt.append("The follower:")
        else:
            txt.append("You do not know the follower's type. It is one of the following:")
        for i, t in enumerate(types):
            head = "  " if len(types) == 1 else f"  Type {i + 1} (probability {t['prob']:.2f}): "
            if t["kind"] == "fixed":
                txt.append(f"{head}always produces {t['q']:g} units, regardless of your quantity.")
            else:
                txt.append(f"{head}a profit-maximizing firm whose "
                           f"{cost_text(t['c1'], t['c2'])}; after seeing your quantity it produces the amount that maximizes "
                             "its own profit.")
        txt += ["", "Choose the quantity that maximizes your expected profit."]
        return "\n".join(txt)
