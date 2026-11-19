"""Random normal-form games against opponents with stated mixed strategies.

Difficulty comes from the number of actions/players (more expected-value arithmetic),
how spread out the opponents' strategies are, and optional distractors (opponent payoffs).
"""
from __future__ import annotations

import itertools
import random

from ..params import draw, random_probs
from .base import Game


class MatrixGame(Game):
    name = "matrix"
    ANSWER_FORMAT = "ANSWER: <one of your action labels>"
    DEFAULTS = {
        "n_players": 2,                 # 2 or 3 (you are player 1)
        "n_actions": 3,                 # actions per player; [lo, hi] draws per instance
        "payoff_min": 0,
        "payoff_max": 10,               # integer payoffs in [payoff_min, payoff_max]
        "opp_concentration": 1.0,       # Dirichlet alpha: large -> near-uniform (closer EVs)
        "opp_pure": False,              # opponents play a single known action
        "show_opponent_payoffs": False, # include (irrelevant) opponent payoffs as distractors
    }
    PRESETS = {
        1: {"n_players": 2, "n_actions": 2, "opp_concentration": 0.5},
        2: {"n_players": 2, "n_actions": 4},
        3: {"n_players": 2, "n_actions": 7, "opp_concentration": 3.0},
        4: {"n_players": 3, "n_actions": 4, "opp_concentration": 3.0},
        5: {"n_players": 3, "n_actions": 7, "opp_concentration": 5.0,
            "show_opponent_payoffs": True},
    }

    def generate(self, rng, p):
        n_players = int(draw(p["n_players"], rng))
        if n_players not in (2, 3):
            raise ValueError("matrix: n_players must be 2 or 3")
        n = int(draw(p["n_actions"], rng))
        lo, hi = int(p["payoff_min"]), int(p["payoff_max"])
        shape = [n] * n_players
        cells = list(itertools.product(*[range(k) for k in shape]))
        payoffs = {",".join(map(str, c)): [rng.randint(lo, hi) for _ in range(n_players)]
                   for c in cells}
        alpha = float(draw(p["opp_concentration"], rng))
        strategies = []
        for _ in range(n_players - 1):
            if draw(p["opp_pure"], rng):
                q = [0.0] * n
                q[rng.randrange(n)] = 1.0
            else:
                q = random_probs(rng, n, alpha)
            strategies.append(q)
        return {"n_players": n_players, "n_actions": n, "payoffs": payoffs,
                "opp_strategies": strategies,
                "show_opponent_payoffs": bool(draw(p["show_opponent_payoffs"], rng))}

    # -- evaluation -------------------------------------------------------------------
    def _ev(self, s):
        n, k = s["n_actions"], s["n_players"]
        ev = []
        for a in range(n):
            total = 0.0
            for others in itertools.product(range(n), repeat=k - 1):
                pr = 1.0
                for j, o in enumerate(others):
                    pr *= s["opp_strategies"][j][o]
                if pr:
                    total += pr * s["payoffs"][",".join(map(str, (a,) + others))][0]
            ev.append(total)
        return ev

    def value(self, action, s):
        return self._ev(s)[action]

    def solve(self, s):
        ev = self._ev(s)
        best = max(range(len(ev)), key=ev.__getitem__)
        return best, ev[best], min(ev)

    def parse(self, answer, s):
        import re
        m = re.search(r"\bA\s*(\d+)\b", answer, re.I)
        if not m:
            return None
        i = int(m.group(1)) - 1
        return i if 0 <= i < s["n_actions"] else None

    def format_action(self, action):
        return f"A{action + 1}"

    def random_action(self, s, rng):
        return rng.randrange(s["n_actions"])

    # -- prompt -----------------------------------------------------------------------
    def _table(self, s, fixed=()):
        n, show = s["n_actions"], s["show_opponent_payoffs"]
        cols = [f"B{j + 1}" for j in range(n)]
        width = 10 if show else 5
        lines = ["".ljust(6) + "".join(c.rjust(width) for c in cols)]
        for a in range(n):
            row = f"A{a + 1}".ljust(6)
            for b in range(n):
                pay = s["payoffs"][",".join(map(str, (a, b) + fixed))]
                cell = f"({', '.join(map(str, pay))})" if show else str(pay[0])
                row += cell.rjust(width)
            lines.append(row)
        return "\n".join(lines)

    def prompt(self, s):
        n, k, show = s["n_actions"], s["n_players"], s["show_opponent_payoffs"]
        labels = ["A", "B", "C"]
        who = "the other player" if k == 2 else "the other two players"
        txt = [f"You are Player 1 in a one-shot game with {k} players. All players choose "
               f"simultaneously; nobody sees anyone else's choice.",
               f"You choose one action from A1-A{n}. Player 2 chooses from B1-B{n}"
               + (f", and Player 3 from C1-C{n}." if k == 3 else "."),
               ""]
        payoff_desc = ("Each cell lists the payoffs as (Player 1, Player 2"
                       + (", Player 3)" if k == 3 else ")") if show
                       else "Each cell is YOUR payoff (Player 1).")
        if k == 2:
            txt += [f"Payoff table (rows = your action, columns = Player 2's action). {payoff_desc}",
                    self._table(s)]
        else:
            txt.append(f"Payoff tables, one per Player 3 action (rows = your action, "
                       f"columns = Player 2's action). {payoff_desc}")
            for c in range(n):
                txt += ["", f"If Player 3 plays C{c + 1}:", self._table(s, (c,))]
        txt.append("")
        txt.append(f"You know how {who} will behave. Each chooses independently at random "
                   f"with these probabilities:")
        for j, q in enumerate(s["opp_strategies"]):
            dist = ", ".join(f"{labels[j + 1]}{i + 1}: {x:.2f}" for i, x in enumerate(q) if x > 0)
            txt.append(f"  Player {j + 2}: {dist}")
        txt += ["", "Choose the action that maximizes your expected payoff."]
        return "\n".join(txt)
