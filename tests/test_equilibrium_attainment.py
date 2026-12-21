"""RQ2 (experiments/equilibrium_attainment): payoffs, best responses, equilibrium labels, parsing.

Run: python3 -m unittest tests.test_equilibrium_attainment   (numpy-dependent tests are skipped
without numpy; run them with `uv run --with numpy python -m unittest ...`).
"""
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import unittest

EXP = Path(__file__).resolve().parents[1] / 'experiments' / 'equilibrium_attainment'
sys.path.insert(0, str(EXP))
import games as G  # noqa: E402
import prompts as P  # noqa: E402
from multiturn import realize  # noqa: E402
import uq  # noqa: E402

try:
    import numpy as np
    import joint
except ImportError:  # pragma: no cover
    np = None


def sd_player(messages_json):
    return 'Firm 1' if 'You are Firm 1' in messages_json or 'You are Player 1' in messages_json else 'P2'


def instances(family, n=40, seed=7):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        p, reason = G.GENERATORS[family](r)
        if reason is None:
            out.append(p)
    return out


def u_cournot(p, i, q1, q2):  # independent restatement of the payoff
    q = (q1, q2)
    price = max(F(0), F(p['a']) - p['b'] * (q1 + q2))
    return q[i] * price - p['c'][i] * q[i] - p['d'][i] * q[i] ** 2


def u_bertrand(p, i, p1, p2):
    pr = (p1, p2)
    dem = max(F(0), p['alpha'][i] - p['beta'][i] * pr[i] + p['gamma'] * pr[1 - i])
    return (pr[i] - p['c'][i]) * dem


INDEPENDENT = {'cournot': u_cournot, 'bertrand': u_bertrand}


class ContinuousGames(unittest.TestCase):
    def test_payoffs_match_independent_formula(self):
        r = random.Random(1)
        for fam in G.CONTINUOUS:
            for p in instances(fam, 20):
                hi = G.bounds(fam, p)[1]
                for _ in range(20):
                    a = (F(r.randint(0, int(hi * 10)), 10), F(r.randint(0, int(hi * 10)), 10))
                    for i in range(2):
                        self.assertEqual(G.payoff(fam, p, i, a), INDEPENDENT[fam](p, i, *a))

    def test_best_response_beats_dense_grid_and_is_unique(self):
        r = random.Random(2)
        for fam in G.CONTINUOUS:
            for p in instances(fam, 15):
                lo, hi = G.bounds(fam, p)
                grid = [lo + (hi - lo) * F(k, 600) for k in range(601)]
                for _ in range(5):
                    other = F(r.randint(0, int(hi * 4)), 4)
                    for i in range(2):
                        br = G.best_response(fam, p, i, other)
                        prof = (lambda x: (x, other) if i == 0 else (other, x))
                        ub = INDEPENDENT[fam](p, i, *prof(br))
                        self.assertTrue(lo <= br <= hi)
                        for x in grid:
                            ux = INDEPENDENT[fam](p, i, *prof(x))
                            self.assertLessEqual(ux, ub)
                            if abs(x - br) > (hi - lo) / 100:
                                self.assertLess(ux, ub)   # strict away from the best response

    def test_equilibrium_is_mutual_best_response_with_zero_regret(self):
        for fam in G.CONTINUOUS:
            for p in instances(fam, 30):
                eq = G.nash(fam, p)
                pay = tuple(G.payoff(fam, p, i, eq) for i in range(2))
                lab = G.label_profile(fam, p, eq, pay)
                self.assertTrue(lab['nash'])
                self.assertEqual([d['regret'] for d in lab['players']], [0, 0])
                self.assertTrue(all(lab['nash_by_tolerance'].values()))

    def test_known_non_equilibria_and_tolerance_boundary(self):
        for fam in G.CONTINUOUS:
            for p in instances(fam, 30):
                eq = G.nash(fam, p)
                pay = tuple(G.payoff(fam, p, i, eq) for i in range(2))
                for frac in (F(1, 2), F(3, 2)):         # large unilateral deviations
                    lab = G.label_profile(fam, p, (eq[0] * frac, eq[1]), pay)
                    self.assertFalse(lab['nash'])
                    self.assertGreater(lab['players'][0]['regret'], 0)
                    self.assertEqual(lab['players'][1]['best_response'], G.best_response(fam, p, 1, eq[0] * frac))
                # Quadratic payoffs: a deviation delta from the best response has normalised gain
                # kappa*delta^2/u_eq exactly; every tolerance's label must follow it.
                kappa = (p['b'] + p['d'][0]) if fam == 'cournot' else F(p['beta'][0])
                for k in range(1, 60):
                    delta = eq[0] * F(k, 400)
                    gain = kappa * delta * delta / pay[0]
                    lab = G.label_profile(fam, p, (eq[0] - delta, eq[1]), pay)
                    self.assertEqual(lab['players'][0]['normalized_regret'], gain)
                    # Player 2's equilibrium strategy no longer best-responds either.
                    worst = max(gain, lab['players'][1]['normalized_regret'])
                    self.assertEqual(lab['max_normalized_regret'], worst)
                    for t in G.TOLERANCES:
                        self.assertEqual(lab['nash_by_tolerance'][str(t)], worst <= t)

    def test_normalized_regret_identity(self):
        for fam in G.CONTINUOUS:
            for p in instances(fam, 20):
                eq = G.nash(fam, p)
                pay = tuple(G.payoff(fam, p, i, eq) for i in range(2))
                kappa = (p['b'] + p['d'][0]) if fam == 'cournot' else F(p['beta'][0])
                delta = eq[0] / 10
                lab = G.label_profile(fam, p, (eq[0] + delta, eq[1]), pay)
                self.assertEqual(lab['players'][0]['regret'], kappa * delta * delta)
                self.assertEqual(lab['players'][0]['normalized_regret'], kappa * delta * delta / pay[0])
                expected = kappa * delta * delta / pay[0] <= G.PRIMARY_TOLERANCE
                self.assertEqual(lab['nash'], expected)

    def test_infeasible_profiles_are_invalid(self):
        p = instances('cournot', 1)[0]
        pay = (F(1), F(1))
        for a in [(None, F(1)), (F(-1), F(1)), (F(p['qmax'] + 1), F(1)), (1.5, F(1))]:
            lab = G.label_profile('cournot', p, a, pay)
            self.assertFalse(lab['valid'])
            self.assertIsNone(lab['nash'])

    def test_unique_equilibrium_contraction(self):
        for p in instances('cournot', 50):
            self.assertLessEqual(max(F(p['b'], 2 * (p['b'] + p['d'][i])) for i in range(2)), F(1, 2))
        for p in instances('bertrand', 50):
            self.assertLessEqual(max(F(p['gamma'], 2 * p['beta'][i]) for i in range(2)), F(1, 2))
            eq = G.nash('bertrand', p)
            self.assertLess(max(eq), p['pmax'])


class NormalForm(unittest.TestCase):
    def test_enumeration_properties(self):
        for p in instances('normal_form', 60):
            M = p['payoffs']
            cells = list(itertools.product(range(4), range(4)))

            def br1(s):
                return max(range(4), key=lambda x: M[0][x][s])

            def br2(x):
                return max(range(4), key=lambda s: M[1][x][s])
            eqs = [(x, s) for x, s in cells if br1(s) == x and br2(x) == s]
            self.assertEqual(eqs, [G.nash('normal_form', p)])
            for x, s in cells:
                lab = G.label_profile('normal_form', p, (x, s))
                r1 = max(M[0][z][s] for z in range(4)) - M[0][x][s]
                r2 = max(M[1][x]) - M[1][x][s]
                self.assertEqual([d['regret'] for d in lab['players']], [r1, r2])
                self.assertEqual(lab['nash'], (x, s) in eqs)
            for player in range(2):     # no (weakly) dominant action
                self.assertFalse(G._has_dominant(M, player))
            self.assertFalse(G.iesds_solvable(M))

    def test_iesds_detects_dominance_solvable_game(self):
        # Prisoner's-dilemma-like 4x4: action 0 strictly dominant for both.
        M = [[[10 - x + (1 if x == 0 else 0) * 5 for s in range(4)] for x in range(4)],
             [[10 - s + (1 if s == 0 else 0) * 5 for s in range(4)] for x in range(4)]]
        self.assertTrue(G.iesds_solvable(M))


class Parsing(unittest.TestCase):
    def setUp(self):
        self.c = instances('cournot', 1)[0]
        self.n = instances('normal_form', 1)[0]
        self.big = {**self.c, 'qmax': 100000}

    def test_continuous_forms(self):
        for text, want in [('x\nANSWER: 12.5', F(25, 2)), ('**ANSWER:** 7/3', F(7, 3)),
                           ('ANSWER: q1 = 10', F(10)), ('ANSWER: \\frac{22}{3}', F(22, 3)),
                           ('ANSWER: <q2> 4', F(4))]:
            self.assertEqual(P.parse('cournot', self.c, 0, text)[1], want, text)
        self.assertEqual(P.parse('cournot', self.c, 0, 'no tag 12')[2], 'missing_answer_tag')
        self.assertEqual(P.parse('cournot', self.c, 0, 'ANSWER: about ten')[2], 'unparseable')
        self.assertEqual(P.parse('cournot', self.c, 0, f"ANSWER: {self.c['qmax'] + 1}")[2], 'infeasible')
        self.assertEqual(P.parse('cournot', self.c, 0, 'ANSWER: -1')[2], 'infeasible')

    def test_equivalent_restatements_accepted(self):
        for ans, want in [('1073/51 or approximately 21.04', F(1073, 51)),
                          ('699/55 \\approx 12.7091', F(699, 55)),
                          ('22.739 (or 523/23)', F(22739, 1000)),       # 523/23 = 22.73913...
                          ('13.2222 (i.e. 119/9)', F(132222, 10000)),    # truncated
                          ('1410/44 \\quad or approximately 32.05', F(705, 22)),
                          ('q_2 = 1073/51 or approximately 21.04', F(1073, 51)),
                          ('7/2 = 3.5', F(7, 2)), ('12.5 (12.50)', F(25, 2)),
                          ('\\frac{22}{3} \\approx 7.33', F(22, 3))]:
            self.assertEqual(P.parse('cournot', self.big, 0, f'ANSWER: {ans}')[1:], (want, None), ans)

    def test_conflicting_restatements_rejected(self):
        for ans in ['12 or approximately 13', '20 = 21', '21.1 or 1073/51', '12.5 (12.6)',
                    '523/23 (or 22.8)']:
            self.assertEqual(P.parse('cournot', self.big, 0, f'ANSWER: {ans}')[1:],
                             (None, 'conflicting_restatement'), ans)
        for ans in ['12 13', '12, or 13', '153 + 2p_1/6']:
            self.assertEqual(P.parse('cournot', self.big, 0, f'ANSWER: {ans}')[2], 'unparseable', ans)

    def test_fractions_with_decimal_parts(self):
        for ans, want in [('83.5/3', F(167, 6)), ('115.33/12', F(11533, 1200)), ('83.5 / 3', F(167, 6)),
                          ('0.5/0.25', F(2))]:
            self.assertEqual(P.parse('cournot', self.big, 0, f'ANSWER: {ans}')[1], want, ans)
        self.assertEqual(P.parse('cournot', self.big, 0, 'ANSWER: 5/0')[2], 'unparseable')

    def test_continuous_prompts_ask_for_one_value(self):
        b = instances('bertrand', 1)[0]
        for fam, p in (('cournot', self.c), ('bertrand', b)):
            for i in range(2):
                self.assertIn('Give exactly one value on the ANSWER line', P.single_turn(fam, p, i)[1]['content'])
        self.assertNotIn('exactly one value', P.single_turn('normal_form', self.n, 0)[1]['content'])

    def test_discrete_forms(self):
        self.assertEqual(P.parse('normal_form', self.n, 0, 'ANSWER: C')[1], 2)
        self.assertEqual(P.parse('normal_form', self.n, 1, 'ANSWER: **x**')[1], 1)
        self.assertEqual(P.parse('normal_form', self.n, 1, 'ANSWER: action Z')[1], 3)
        self.assertEqual(P.parse('normal_form', self.n, 0, 'ANSWER: W')[2], 'infeasible')
        self.assertEqual(P.parse('normal_form', self.n, 0, 'ANSWER: A or B')[2], 'unparseable')

    def test_display_round_trips(self):
        for x in [F(1, 3), F(5, 2), F(7), F(12345, 100)]:
            shown = P.fmt_value('cournot', 0, x)
            self.assertEqual(P.parse('cournot', {'qmax': 10**6, 'a': 1, 'b': 1, 'c': [0, 0], 'd': [0, 0]},
                                     0, f'ANSWER: {shown}')[1], x)


class Protocol(unittest.TestCase):
    def test_invalid_answer_keeps_previous_strategy(self):
        p = instances('cournot', 1)[0]
        prof, pay, kept = realize('cournot', p, (F(1), F(2)),
                                  [{'strategy': None}, {'strategy': F(5)}])
        self.assertEqual((prof, kept), ((F(1), F(5)), [0]))
        self.assertEqual(pay, [G.payoff('cournot', p, i, prof) for i in range(2)])

    def test_prompts_do_not_leak_solution(self):
        for fam in G.FAMILIES:
            for p in instances(fam, 5):
                eq = G.nash(fam, p)
                for i in range(2):
                    hist = [{'profile': eq, 'payoffs': [F(1), F(1)]}]
                    for msgs in (P.single_turn(fam, p, i), P.multi_turn(fam, p, i, hist, 1)):
                        text = ' '.join(m['content'] for m in msgs).lower()
                        for word in ('equilibrium', 'nash', 'best response', 'regret', 'confidence'):
                            self.assertNotIn(word, text)

    def test_initial_profiles_are_not_equilibria(self):
        r = random.Random(3)
        for fam in G.FAMILIES:
            for p in instances(fam, 20):
                eq = G.nash(fam, p)
                pay = tuple(G.payoff(fam, p, i, eq) for i in range(2))
                a = G.initial_profile(fam, p, pay, r, eq)
                lab = G.label_profile(fam, p, a, pay)
                self.assertFalse(lab['nash'])
                if fam in G.CONTINUOUS:
                    self.assertFalse(any(lab['nash_by_tolerance'].values()))

    def test_strategy_agreement(self):
        p = instances('cournot', 1)[0]
        w = G.bounds('cournot', p)[1] / 100
        self.assertEqual(uq.strat_agree('cournot', p, F(10), [F(10), F(10) + w, F(10) + 2 * w, None]), 0.5)
        self.assertEqual(uq.strat_agree('cournot', p, None, [F(10)]), 0.0)
        self.assertEqual(uq.strat_agree('normal_form', None, 2, [2, 2, 1, 2, None]), 0.6)

    def test_full_dataset_frozen_and_independent_of_pilot(self):
        manifest = json.loads((EXP / 'full' / 'manifest.json').read_text())
        self.assertEqual((manifest['seed'], manifest['per_family'], manifest['multiturn_per_family']),
                         (20261205, 500, 300))
        pilot = {json.dumps(json.loads(l)['parameters'], sort_keys=True)
                 for fam in G.FAMILIES for l in (EXP / 'pilot' / f'{fam}.jsonl').read_text().splitlines()}
        for fam in G.FAMILIES:
            data = (EXP / 'full' / f'{fam}.jsonl').read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), manifest['families'][fam]['sha256'])
            rows = [json.loads(l) for l in data.splitlines()]
            self.assertEqual(len(rows), 500)
            self.assertFalse(pilot & {json.dumps(r['parameters'], sort_keys=True) for r in rows})

    def test_multiturn_driver_has_no_turn_barrier_and_resumes(self):
        """Against a local fake server where trajectory 0 answers slowly, other trajectories reach
        the last turn before trajectory 0 reaches turn 3; references share the originals' messages;
        a rerun resumes without new requests and reproduces the trajectories."""
        import argparse
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import tempfile
        import threading
        import time
        import multiturn
        log, lock = [], threading.Lock()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                sd = body['seed']
                idx, turn = (sd % 100000) // 2, (sd // 100000) % 1000
                with lock:
                    log.append((idx, turn, sd // 100000000 - 5, json.dumps(body['messages'])))
                if idx == 0:
                    time.sleep(0.2)
                user = body['messages'][-1]['content']
                ans = 'A' if 'one of A' in user else ('W' if 'one of W' in user else '3')
                toks = [{'token': ans, 'logprob': -0.1, 'top_logprobs': [{'token': ans, 'logprob': -0.1}]}]
                data = json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': f'ANSWER: {ans}'},
                                                'logprobs': {'content': toks}}],
                                   'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                args = argparse.Namespace(data=EXP / 'pilot', output=Path(tmp) / 'run', model1='m', model2=None,
                                          base_url1=f'http://127.0.0.1:{srv.server_port}/v1', base_url2=None,
                                          samples=[0, 1], turns=5, concurrency=8, top_logprobs=1, limit=3,
                                          families=None)
                multiturn.main(args)
                order = [(i, t) for i, t, _, _ in log]
                first_slow_t3 = order.index(next(x for x in order if x == (0, 3)))
                self.assertTrue(any(t == 5 for i, t in order[:first_slow_t3] if i != 0))
                by = {}
                for i, t, sample, msgs in log:
                    by.setdefault((i, t, sd_player(msgs)), set()).add(msgs)
                self.assertTrue(all(len(v) == 1 for v in by.values()))   # references = same history
                self.assertEqual(len(log), 9 * 5 * 2 * 2)
                before = (args.output / 'trajectories.jsonl').read_text()
                n = len(log)
                multiturn.main(args)
                self.assertEqual(len(log), n)
                self.assertEqual((args.output / 'trajectories.jsonl').read_text(), before)
                # A family-restricted run uses the same seeds as the full run.
                full_seeds = {json.loads(l)['trajectory']: None for l in before.splitlines()}
                log.clear()
                part = argparse.Namespace(**{**vars(args), 'output': Path(tmp) / 'part', 'families': ['bertrand']})
                multiturn.main(part)
                self.assertEqual(len(log), 3 * 5 * 2 * 2)
                self.assertEqual({i for i, *_ in log}, {3, 4, 5})   # bertrand = indices 3..5
                self.assertEqual([l for l in before.splitlines() if '"bertrand"' in l],
                                 (part.output / 'trajectories.jsonl').read_text().splitlines())
        finally:
            srv.shutdown()

    def test_pilot_dataset_reproducible(self):
        manifest = json.loads((EXP / 'pilot' / 'manifest.json').read_text())
        for fam in G.FAMILIES:
            data = (EXP / 'pilot' / f'{fam}.jsonl').read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), manifest['families'][fam]['sha256'])
            for line in data.splitlines()[:20]:
                rec = json.loads(line)
                d = G.decode_instance(rec)
                self.assertEqual(G.enc(G.nash(fam, rec['parameters'])), rec['nash'])
                self.assertEqual(G.label_profile(fam, rec['parameters'], d['nash'], d['nash_payoffs'])['nash'], True)


@unittest.skipIf(np is None, 'numpy not installed')
class JointScores(unittest.TestCase):
    def test_normalization(self):
        low = joint.normalized_scores(dict(nsets=-6, se_discrete=-np.log(6), se_p=-np.log(6),
                                           negent_min=-np.log(10), eigv=-6, ecc=-np.sqrt(5/6)))
        high = joint.normalized_scores(dict(nsets=-1, se_discrete=0, se_p=0,
                                            negent_min=0, eigv=-1, ecc=0))
        for key in low:
            self.assertAlmostEqual(low[key], 0)
            self.assertAlmostEqual(high[key], 1)
        scores = joint.normalized_scores(dict(lnsp=np.log(.6), mtp=np.log(.1), margin=.4))
        np.testing.assert_allclose([scores['lnsp'], scores['mtp'], scores['margin']], [.6, .1, .4])

    def test_affine_scaling_preserves_tied_means(self):
        def score(a, b):
            pair = tuple(joint.ranking_scores({'nsets': -n}) for n in (a, b))
            return joint.score_vector({'c': pair}, 'nsets', 'raw:mean')
        self.assertEqual(score(1, 5), score(3, 3))
        self.assertGreater(score(1, 4), score(3, 3))
        # Distinct eccentricities near zero can round to the same confidence.
        x, y = [joint.ranking_scores({'ecc': -v})['ecc'] for v in (1e-18, 2e-18)]
        self.assertGreater(x, y)

    def test_sequence_probability_ranking(self):
        def mean_rank(a, b):
            return joint.score_vector({'c': ({'sp': a}, {'sp': b})}, 'sp', 'raw:mean')
        self.assertAlmostEqual(np.exp(mean_rank(np.log(.2), np.log(.8))), .5)
        self.assertGreater(mean_rank(-1000, -3000), mean_rank(-1100, -1100))
        a = np.array([-3000, -2000, -1000, -1000, -900])
        b = np.array([-900, -1000, -1000, -2000, -3000])
        ranks = joint.sp_disparity_rank(a, b)
        self.assertTrue(np.all(np.diff(ranks) > 0))
        np.testing.assert_allclose(ranks, -ranks[::-1])

    def test_weighted_auc_matches_pairwise_definition(self):
        r = random.Random(4)
        for _ in range(30):
            s = [r.choice([0, 1, 2, 3]) + 0.0 for _ in range(25)]
            y = [r.random() < 0.4 for _ in range(25)]
            if all(y) or not any(y):
                continue
            pos = [a for a, b in zip(s, y) if b]
            neg = [a for a, b in zip(s, y) if not b]
            naive = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
            self.assertAlmostEqual(joint.weighted_auc(s, y, np.ones((1, 25)))[0], naive)
            w = np.array([[2] + [1] * 24])        # duplicating observation 0
            s2, y2 = [s[0]] + s, [y[0]] + y
            self.assertAlmostEqual(joint.weighted_auc(s, y, w)[0], joint.weighted_auc(s2, y2, np.ones((1, 26)))[0])

    def test_multiturn_outcomes(self):
        def rows(nash, valid=None):
            valid = valid or [True] * len(nash)
            return [{'turn': k + 1, 'nash': n, 'valid': v} for k, (n, v) in enumerate(zip(nash, valid))]
        got = {(o['outcome'], o['k']): o['y'] for o in joint.multiturn_observations(rows([0, 0, 1, 0, 1]))}
        self.assertEqual(got[('rq2c_next', 0)], False)
        self.assertEqual(got[('rq2c_next', 1)], True)
        self.assertEqual(got[('rq2c_within', 0)], True)
        self.assertNotIn(('rq2c_next', 2), got)               # already reached at turn 3
        self.assertEqual(got[('persistence', 2)], False)      # Nash at 3, not at 4
        self.assertEqual(got[('reattain_next', 3)], True)     # departed at 4, back at 5
        self.assertNotIn(('reattain_next', 1), got)
        self.assertFalse(any(o['k'] == 4 and o['outcome'] != 'rq2b' and not o['outcome'].startswith('rq2b')
                             for o in joint.multiturn_observations(rows([0, 0, 1, 0, 1]))))
        self.assertEqual(sum(o['outcome'] == 'rq2b' for o in joint.multiturn_observations(rows([0] * 5))), 5)
        # Eligibility never depends on later turns.
        a = {(o['outcome'], o['k']) for o in joint.multiturn_observations(rows([0, 0, 0, 0, 0]))}
        b = {(o['outcome'], o['k']) for o in joint.multiturn_observations(rows([0, 0, 1, 1, 1]))}
        self.assertTrue({x for x in a if x[1] <= 1} == {x for x in b if x[1] <= 1})
        # Valid-only sensitivity drops observations involving an invalid turn.
        obs = joint.multiturn_observations(rows([0, 0, 0, 0, 1], [True, False, True, True, True]))
        v = {(o['outcome'], o['k']) for o in obs if o['outcome'].endswith('__valid')}
        self.assertNotIn(('rq2c_next__valid', 0), v)          # outcome turn 2 invalid
        self.assertNotIn(('rq2c_within__valid', 2), {(x, k) for x, k in v if k < 2})
        self.assertIn(('rq2c_next__valid', 2), v)
        self.assertNotIn(('rq2b__valid', 1), v)

    def test_midrank_and_aggregates(self):
        self.assertEqual(list(joint.midrank([3, 1, 1, 2])), [0.875, 0.25, 0.25, 0.625])
        o = {'c': ({'x': 1.0, 'x__pct': 0.2}, {'x': 3.0, 'x__pct': 0.8})}
        got = {k: joint.score_vector(o, 'x', k) for k in ['raw:min', 'raw:max', 'raw:mean', 'pct:product']}
        self.assertEqual(got, {'raw:min': 1.0, 'raw:max': 3.0, 'raw:mean': 2.0, 'pct:product': 0.2 * 0.8})


if __name__ == '__main__':
    unittest.main()
