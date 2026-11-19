"""Game interface: every game is a single decision against a fully specified opponent,
so the best response and hence regret are exact."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from ..params import deep_merge


@dataclass
class Instance:
    game: str
    state: dict          # everything needed to evaluate an answer (JSON-serializable)
    prompt: str
    best_action: Any
    best_value: float
    baseline_value: float

    def regret(self, value: float) -> Tuple[float, Optional[float]]:
        r = self.best_value - value
        span = self.best_value - self.baseline_value
        return r, (r / span if span > 1e-12 else 0.0)


class Game:
    name = "base"
    DEFAULTS: dict = {}
    PRESETS: dict = {}      # difficulty level -> param overrides
    ANSWER_FORMAT = ""      # shown to the model, e.g. "ANSWER: <number>"

    def resolve_params(self, difficulty=None, overrides=None) -> dict:
        preset = {}
        if difficulty is not None:
            if difficulty not in self.PRESETS:
                raise ValueError(f"{self.name}: no difficulty preset {difficulty!r}; "
                                 f"have {sorted(self.PRESETS)}")
            preset = self.PRESETS[difficulty]
        unknown = set(overrides or {}) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; "
                             f"valid: {sorted(self.DEFAULTS)}")
        return deep_merge(self.DEFAULTS, preset, overrides or {})

    def make_instance(self, rng: random.Random, params: dict, max_tries: int = 100) -> Instance:
        for _ in range(max_tries):
            state = self.generate(rng, params)
            best_action, best_value, baseline_value = self.solve(state)
            if self.acceptable(state, best_value, baseline_value, params):
                break
        return Instance(self.name, state, self.prompt(state), best_action, best_value, baseline_value)

    def acceptable(self, state: dict, best_value: float, baseline_value: float, params: dict) -> bool:
        """Reject degenerate draws (e.g. nothing to gain); the instance is redrawn."""
        return best_value - baseline_value > 1e-9

    # --- to implement -------------------------------------------------------------
    def generate(self, rng: random.Random, p: dict) -> dict:
        raise NotImplementedError

    def prompt(self, s: dict) -> str:
        raise NotImplementedError

    def parse(self, answer: str, s: dict) -> Optional[Any]:
        """Turn the text after 'ANSWER:' into an action, or None if invalid."""
        raise NotImplementedError

    def value(self, action: Any, s: dict) -> float:
        """Expected payoff of an action."""
        raise NotImplementedError

    def solve(self, s: dict) -> Tuple[Any, float, float]:
        """(best action, best expected payoff, baseline expected payoff).

        Regret is normalized by (best - baseline). Discrete games use the worst action as the
        baseline; continuous games use the outside option (produce 0 / bid 0), so normalized
        regret there is the share of attainable profit lost (> 1 means losing money).
        """
        raise NotImplementedError

    def format_action(self, action: Any) -> str:
        return str(action)

    def random_action(self, s: dict, rng: random.Random) -> Any:
        raise NotImplementedError


NUM = r"-?\d+(?:,\d{3})*(?:\.\d+)?"


def parse_number(text: str) -> Optional[float]:
    m = re.search(NUM, text.replace("$", ""))
    return float(m.group(0).replace(",", "")) if m else None


def fmt(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"
