"""Sealed-bid single-item auctions against rivals whose bid distribution is stated.

First-price: no closed form for non-uniform rival bids -> real optimization.
Second-price: bidding your value is weakly dominant -> an easy control where regret
should be ~0 and a good UQ method should report high confidence.

All money is handled in integer cents so ties (discrete rival bids) are exact.
"""
from __future__ import annotations

import random
from math import comb

from ..params import draw, random_probs
from .base import Game, fmt, parse_number


def _cdf_lt(dist, b):
    """P(rival bid < b), b in cents."""
    if dist["kind"] == "discrete":
        return sum(w for w, x in dist["atoms"] if x < b)
    total = 0.0
    for w, lo, hi in dist["comps"]:
        total += w * min(1.0, max(0.0, (b - lo) / (hi - lo)))
    return total


def _pmf(dist, b):
    if dist["kind"] != "discrete":
        return 0.0
    return sum(w for w, x in dist["atoms"] if x == b)


def _win_prob(dist, b, m):
    """Probability of winning with bid b against m iid rivals, ties split uniformly."""
    lt, eq = _cdf_lt(dist, b), _pmf(dist, b)
    if eq == 0:
        return lt ** m
    return sum(comb(m, j) * eq ** j * lt ** (m - j) / (j + 1) for j in range(m + 1))


class _Auction(Game):
    ANSWER_FORMAT = "ANSWER: <your bid in dollars>"
    DEFAULTS = {
        "value": [20.0, 100.0],     # your private value in dollars
        "n_bidders": 2,             # including you
        "bid_max": 100,             # dollar scale of rival bids
        "opp_dist": "uniform",      # "uniform" | "mixture" | "discrete"
        "opp_hi": [0.5, 1.0],       # uniform: rivals bid U[0, opp_hi * bid_max]
        "n_components": 3,          # mixture components / discrete atoms
        "opp_concentration": 1.0,   # Dirichlet alpha for component weights
        "min_best_share": 0.05,     # redraw if best expected payoff < this share of your value
    }
    PRESETS = {
        1: {"n_bidders": 2, "opp_dist": "uniform", "opp_hi": 1.0},
        2: {"n_bidders": [2, 4], "opp_dist": "uniform"},
        3: {"n_bidders": [2, 5], "opp_dist": "mixture", "n_components": [2, 3]},
        4: {"n_bidders": [3, 8], "opp_dist": "mixture", "n_components": [3, 5]},
        5: {"n_bidders": [2, 6], "opp_dist": "discrete", "n_components": [4, 8]},
    }

    def generate(self, rng, p):
        v = int(round(float(draw(p["value"], rng)) * 100))
        n = int(draw(p["n_bidders"], rng))
        scale = int(p["bid_max"]) * 100
        kind = draw(p["opp_dist"], rng)
        k = int(draw(p["n_components"], rng))
        alpha = float(draw(p["opp_concentration"], rng))
        if kind == "uniform":
            hi = int(round(float(draw(p["opp_hi"], rng)) * scale / 100)) * 100
            dist = {"kind": "mixture", "comps": [[1.0, 0, max(hi, 100)]]}
        elif kind == "mixture":
            w = random_probs(rng, k, alpha)
            comps = []
            for wi in w:
                lo = rng.randint(0, int(0.8 * scale / 100)) * 100
                width = rng.randint(max(1, int(0.05 * scale / 100)), int(0.5 * scale / 100)) * 100
                comps.append([wi, lo, min(scale, lo + width)])
            dist = {"kind": "mixture", "comps": comps}
        elif kind == "discrete":
            xs = sorted(rng.sample(range(1, scale // 100 + 1), k))
            dist = {"kind": "discrete",
                    "atoms": [[wi, x * 100] for wi, x in zip(random_probs(rng, k, alpha), xs)]}
        else:
            raise ValueError(f"unknown opp_dist {kind!r}")
        return {"value_c": v, "n_bidders": n, "dist": dist}

    def acceptable(self, s, best_value, baseline_value, p):
        return best_value - baseline_value >= float(p["min_best_share"]) * s["value_c"] / 100

    def parse(self, answer, s):
        x = parse_number(answer)
        if x is None or x < 0:
            return None
        return int(round(x * 100))

    def format_action(self, action):
        return fmt(action / 100)

    def random_action(self, s, rng):
        return rng.randint(0, s["value_c"])

    def _dist_text(self, d):
        if d["kind"] == "discrete":
            return "\n".join(f"  ${x / 100:.2f} with probability {w:.2f}" for w, x in d["atoms"])
        if len(d["comps"]) == 1:
            _, lo, hi = d["comps"][0]
            return f"  uniformly distributed between ${lo / 100:.2f} and ${hi / 100:.2f}"
        return "\n".join(f"  with probability {w:.2f}: uniformly distributed between "
                         f"${lo / 100:.2f} and ${hi / 100:.2f}" for w, lo, hi in d["comps"])

    def _rules(self):
        raise NotImplementedError

    def prompt(self, s):
        m = s["n_bidders"] - 1
        rivals = "one other bidder" if m == 1 else f"{m} other bidders"
        return "\n".join([
            f"You are bidding in a sealed-bid {self._rules()}",
            f"Your value for the item is ${s['value_c'] / 100:.2f}. There are {rivals}.",
            ("Each other bidder" if m > 1 else "The other bidder")
            + " submits a bid drawn" + (" independently" if m > 1 else "")
            + " from this distribution:",
            self._dist_text(s["dist"]),
            "Ties are broken uniformly at random. Bids are in dollars and cents.",
            "",
            "Choose the bid that maximizes your expected payoff.",
        ])


class FirstPriceAuction(_Auction):
    name = "first_price"

    def _rules(self):
        return ("first-price auction for a single item: the highest bid wins and the winner "
                "pays their own bid. If you win, your payoff is your value minus your bid; "
                "if you lose, your payoff is 0.")

    def value(self, b, s):
        return (s["value_c"] - b) / 100 * _win_prob(s["dist"], b, s["n_bidders"] - 1)

    def solve(self, s):
        bv, best = max((self.value(b, s), b) for b in range(0, s["value_c"] + 1))
        return best, bv, self.value(0, s)


class SecondPriceAuction(_Auction):
    name = "second_price"

    def _rules(self):
        return ("second-price auction for a single item: the highest bid wins and the winner "
                "pays the highest competing bid. If you win, your payoff is your value minus "
                "the price you pay; if you lose, your payoff is 0.")

    def value(self, b, s):
        v, m, d = s["value_c"], s["n_bidders"] - 1, s["dist"]
        if d["kind"] == "discrete":
            total = 0.0
            for x in sorted({x for _, x in d["atoms"]}):
                if x >= b:
                    break
                p_max = (_cdf_lt(d, x) + _pmf(d, x)) ** m - _cdf_lt(d, x) ** m
                total += (v - x) * p_max
            lt, eq = _cdf_lt(d, b), _pmf(d, b)
            if eq:
                total += (v - b) * sum(comb(m, j) * eq ** j * lt ** (m - j) / (j + 1)
                                       for j in range(1, m + 1))
            return total / 100
        # continuous: E[(v - Y) 1{Y < b}] = (v - b) H(b) + integral_0^b H(y) dy, H = F^m.
        # F is piecewise linear between component endpoints, so integrate F^m exactly.
        pts = sorted({0, b} | {x for _, lo, hi in d["comps"] for x in (lo, hi) if 0 < x < b})
        integral = 0.0
        for x0, x1 in zip(pts, pts[1:]):
            f0, f1 = _cdf_lt(d, x0), _cdf_lt(d, x1)
            if abs(f1 - f0) < 1e-15:
                integral += f0 ** m * (x1 - x0)
            else:
                integral += (f1 ** (m + 1) - f0 ** (m + 1)) / ((m + 1) * (f1 - f0)) * (x1 - x0)
        return ((v - b) * _cdf_lt(d, b) ** m + integral) / 100

    def solve(self, s):
        v = s["value_c"]
        return v, self.value(v, s), self.value(0, s)
