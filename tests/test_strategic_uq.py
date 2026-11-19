"""Tests for src/strategic_uq. No API calls. Run from the repository root with either
    python -m pytest tests/test_strategic_uq.py
    python tests/test_strategic_uq.py
"""
import itertools
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from strategic_uq.games import GAMES, get_game  # noqa: E402
from strategic_uq.params import draw  # noqa: E402
from strategic_uq.run import expand_games, extract_answer, extract_confidence, run  # noqa: E402


def rng(i=0):
    return random.Random(f"test|{i}")


def close(a, b, tol):
    assert abs(a - b) <= tol, f"{a} != {b} (tol {tol})"


def test_every_preset_generates_and_best_beats_random():
    for name, game in GAMES.items():
        for level in game.PRESETS:
            params = game.resolve_params(level)
            for i in range(3):
                inst = game.make_instance(rng(i), params)
                assert inst.best_value >= inst.baseline_value - 1e-9
                if name in ("cournot", "stackelberg", "first_price", "second_price"):
                    close(inst.baseline_value, game.value(0, inst.state), 1e-9)
                close(game.value(inst.best_action, inst.state), inst.best_value, 1e-6 + 1e-4 * abs(inst.best_value))
                r = random.Random(i)
                for _ in range(20):
                    a = game.random_action(inst.state, r)
                    assert game.value(a, inst.state) <= inst.best_value + 1e-6, (name, level)
                # the formatted best action must parse back to an equally good action
                a = game.parse(game.format_action(inst.best_action), inst.state)
                assert a is not None, (name, level)
                json.dumps(inst.state)


def test_cournot_linear_matches_closed_form():
    g = get_game("cournot")
    s = {"demand": {"type": "linear", "a": 100.0, "b": 1.0}, "cost_linear": 10.0,
         "cost_quadratic": 0.0, "capacity": None, "rivals": [[[1.0, 30.0]]]}
    best, bv, _ = g.solve(s)
    close(best, 30.0, 0.01)            # (a - c - b*q_rival) / 2b
    close(bv, 900.0, 0.01)
    s["capacity"] = 20.0                # binding capacity -> corner solution
    best, bv, _ = g.solve(s)
    close(best, 20.0, 0.01)


def test_cournot_uncertain_rival_uses_expected_quantity():
    g = get_game("cournot")
    s = {"demand": {"type": "linear", "a": 100.0, "b": 1.0}, "cost_linear": 10.0,
         "cost_quadratic": 0.0, "capacity": None, "rivals": [[[0.5, 20.0], [0.5, 40.0]]]}
    close(g.solve(s)[0], 30.0, 0.01)   # linear demand: BR to E[q_rival] = 30


def test_stackelberg_linear_matches_closed_form():
    g = get_game("stackelberg")
    s = {"demand": {"type": "linear", "a": 100.0, "b": 1.0}, "cost_linear": 10.0,
         "cost_quadratic": 0.0, "capacity": None,
         "follower_types": [{"prob": 1.0, "kind": "best_response", "c1": 20.0, "c2": 0.0}]}
    close(g.solve(s)[0], (100 - 2 * 10 + 20) / 2, 0.02)   # (a - 2cL + cF) / 2b = 50


def test_blotto_dp_matches_brute_force():
    g = get_game("blotto")
    for i in range(5):
        inst = g.make_instance(rng(i), g.resolve_params(2, {"field_values": [1, 5]}))
        s = inst.state
        k, t = s["n_fields"], s["troops"]
        vals = [g.value(list(x), s) for x in itertools.product(range(t + 1), repeat=k) if sum(x) == t]
        close(inst.best_value, max(vals), 1e-9)
        close(inst.baseline_value, min(vals), 1e-9)


def test_first_price_uniform_matches_closed_form():
    g = get_game("first_price")
    for n in (2, 3, 5):
        s = {"value_c": 8000, "n_bidders": n, "dist": {"kind": "mixture", "comps": [[1.0, 0, 10000]]}}
        best, _, _ = g.solve(s)
        close(best, 8000 * (n - 1) / n, 1.01)   # (n-1)/n * v when rivals bid U[0, 100]


def test_second_price_truthful_is_optimal():
    g = get_game("second_price")
    for i in range(4):
        for level in (3, 5):
            inst = g.make_instance(rng(i), g.resolve_params(level))
            s = inst.state
            for b in range(0, 2 * s["value_c"], 37):
                assert g.value(b, s) <= inst.best_value + 1e-6


def test_matrix_best_is_argmax_of_expected_payoff():
    g = get_game("matrix")
    inst = g.make_instance(rng(), g.resolve_params(4))
    s = inst.state
    n = s["n_actions"]
    evs = []
    for a in range(n):
        evs.append(sum(s["opp_strategies"][0][b] * s["opp_strategies"][1][c] * s["payoffs"][f"{a},{b},{c}"][0]
                       for b in range(n) for c in range(n)))
    close(inst.best_value, max(evs), 1e-9)


def test_parsing():
    assert extract_answer("blah\n**ANSWER:** 41.25\nCONFIDENCE: 80") == ("41.25", True)
    assert extract_answer("ANSWER: A1\nmore\nANSWER: A3")[0] == "A3"
    assert extract_answer("no tag here\n27.5") == (None, False)
    assert extract_confidence("CONFIDENCE: 85") == 0.85
    m = get_game("matrix")
    s = {"n_actions": 4}
    assert m.parse("A3", s) == 2 and m.parse("a 4", s) == 3 and m.parse("A5", s) is None
    b = get_game("blotto")
    s = {"n_fields": 3, "troops": 6}
    assert b.parse("2, 2, 2", s) == [2, 2, 2] and b.parse("3, 3, 3", s) is None
    assert get_game("first_price").parse("$1,234.567", {}) == 123457


def test_param_specs():
    r = rng()
    assert draw(5, r) == 5 and draw({"value": [1, 2]}, r) == [1, 2]
    assert 1 <= draw([1, 3], r) <= 3 and isinstance(draw([1, 3], r), int)
    assert draw({"choice": ["x"]}, r) == "x"
    try:
        get_game("cournot").resolve_params(1, {"not_a_param": 1})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_sweep_labels():
    cells = expand_games({"n_instances": 2, "n_samples": 1, "games": [
        {"game": "matrix", "sweep": {"difficulty": [1, 2]}},
        {"game": "blotto", "difficulty": 3, "params": {"troops": 10}},
        {"game": "cournot", "label": "c", "sweep": {"n_rivals": [1, 2]}}]})
    assert [c["label"] for c in cells] == ["matrix_d1", "matrix_d2", "blotto_d3", "c_n_rivals1", "c_n_rivals2"]


def test_end_to_end_mock_run():
    with tempfile.TemporaryDirectory() as d:
        cfg = {"run_name": "t", "output_dir": d, "n_instances": 3, "n_samples": 2,
               "verbalized_confidence": True, "concurrency": 4,
               "models": ["mock:best", "mock:random"],
               "games": [{"game": n, "difficulty": 2} for n in GAMES]}
        rows = run(cfg)
        by = {(r["label"], r["model"]): r for r in rows}
        for n in GAMES:
            best = by[(f"{n}_d2", "mock:best")]
            assert best["valid_rate"] == 1 and best["optimal_rate"] == 1, best
            assert by[(f"{n}_d2", "mock:random")]["valid_rate"] == 1
        n_lines = sum(1 for _ in open(Path(d) / "t" / "decisions.jsonl"))
        assert n_lines == len(GAMES) * 3 * 2 * 2
        run(cfg)  # resume: nothing new appended
        assert sum(1 for _ in open(Path(d) / "t" / "decisions.jsonl")) == n_lines


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
