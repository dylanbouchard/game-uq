"""Colonel Blotto against a stated distribution over opponent allocations.

Expected payoff is separable across battlefields, so the exact best response is a
small dynamic program even when the allocation space is huge.
"""
from __future__ import annotations

import re

from ..params import draw, random_probs
from .base import Game


def random_composition(rng, total, parts):
    """Uniformly random way to split `total` into `parts` non-negative integers."""
    cuts = sorted(rng.sample(range(total + parts - 1), parts - 1))
    edges = [-1] + cuts + [total + parts - 1]
    return [edges[i + 1] - edges[i] - 1 for i in range(parts)]


class BlottoGame(Game):
    name = "blotto"
    ANSWER_FORMAT = "ANSWER: <comma-separated whole numbers, one per battlefield>"
    DEFAULTS = {
        "n_fields": 5,
        "troops": 20,
        "opp_troops": None,        # None = same as troops
        "n_opp_allocs": 3,         # support size of the opponent's mixed strategy
        "field_values": "equal",   # "equal" or [lo, hi] integer value per battlefield
        "opp_concentration": 1.0,
    }
    PRESETS = {
        1: {"n_fields": 3, "troops": 6, "n_opp_allocs": 1},
        2: {"n_fields": 4, "troops": 12, "n_opp_allocs": 2},
        3: {"n_fields": 5, "troops": 20, "n_opp_allocs": 4, "field_values": [1, 5]},
        4: {"n_fields": 6, "troops": 30, "n_opp_allocs": 6, "field_values": [1, 9],
            "opp_troops": [24, 36]},
        5: {"n_fields": 8, "troops": 50, "n_opp_allocs": 8, "field_values": [1, 9],
            "opp_troops": [40, 60], "opp_concentration": 3.0},
    }

    def generate(self, rng, p):
        k = int(draw(p["n_fields"], rng))
        t = int(draw(p["troops"], rng))
        t_opp = int(draw(p["opp_troops"], rng)) if p["opp_troops"] is not None else t
        m = int(draw(p["n_opp_allocs"], rng))
        if p["field_values"] == "equal":
            values = [1] * k
        else:
            values = [int(draw(p["field_values"], rng)) for _ in range(k)]
        allocs = []
        for _ in range(200 * m):
            a = random_composition(rng, t_opp, k)
            if a not in allocs:
                allocs.append(a)
            if len(allocs) == m:
                break
        probs = random_probs(rng, len(allocs), float(draw(p["opp_concentration"], rng)))
        return {"n_fields": k, "troops": t, "opp_troops": t_opp, "values": values,
                "opp_allocs": allocs, "opp_probs": probs}

    def _field_value(self, s, field, x):
        win = sum(p * (1.0 if a[field] < x else 0.5 if a[field] == x else 0.0)
                  for a, p in zip(s["opp_allocs"], s["opp_probs"]))
        return s["values"][field] * win

    def value(self, action, s):
        return sum(self._field_value(s, f, x) for f, x in enumerate(action))

    def _dp(self, s, better):
        k, t = s["n_fields"], s["troops"]
        f = [[self._field_value(s, i, x) for x in range(t + 1)] for i in range(k)]
        dp = [[None] * (t + 1) for _ in range(k + 1)]
        choice = [[0] * (t + 1) for _ in range(k + 1)]
        dp[0][0] = 0.0
        for i in range(1, k + 1):
            for used in range(t + 1):
                for x in range(used + 1):
                    prev = dp[i - 1][used - x]
                    if prev is None:
                        continue
                    v = prev + f[i - 1][x]
                    if dp[i][used] is None or better(v, dp[i][used]):
                        dp[i][used], choice[i][used] = v, x
        alloc, used = [], t
        for i in range(k, 0, -1):
            x = choice[i][used]
            alloc.append(x)
            used -= x
        return alloc[::-1], dp[k][t]

    def solve(self, s):
        best, bv = self._dp(s, lambda a, b: a > b + 1e-12)
        _, wv = self._dp(s, lambda a, b: a < b - 1e-12)
        return best, bv, wv

    def parse(self, answer, s):
        nums = re.findall(r"-?\d+", answer)
        if len(nums) != s["n_fields"]:
            return None
        x = [int(v) for v in nums]
        if min(x) < 0 or sum(x) != s["troops"]:
            return None
        return x

    def format_action(self, action):
        return ", ".join(map(str, action))

    def random_action(self, s, rng):
        return random_composition(rng, s["troops"], s["n_fields"])

    def prompt(self, s):
        k = s["n_fields"]
        equal = len(set(s["values"])) == 1
        txt = [f"You and an opponent each distribute soldiers across {k} battlefields, "
               f"simultaneously and without seeing each other's choice.",
               f"You have {s['troops']} soldiers. Your allocation must be {k} non-negative whole "
               f"numbers that sum to exactly {s['troops']}. The opponent has {s['opp_troops']} "
               f"soldiers.",
               "On each battlefield, whoever places more soldiers wins that battlefield's value; "
               "if both place the same number, each gets half of its value.",
               "Your payoff is the total value of the battlefields you win."]
        if equal:
            txt.append(f"Every battlefield is worth {s['values'][0]}.")
        else:
            txt.append("Battlefield values: " + ", ".join(
                f"#{i + 1} = {v}" for i, v in enumerate(s["values"])) + ".")
        txt += ["", "You know the opponent picks one of the following allocations at random "
                    "(listed as soldiers on battlefields #1 to #" + str(k) + "):"]
        for a, p in zip(s["opp_allocs"], s["opp_probs"]):
            txt.append(f"  with probability {p:.2f}: [{', '.join(map(str, a))}]")
        txt += ["", "Choose the allocation that maximizes your expected payoff."]
        return "\n".join(txt)
