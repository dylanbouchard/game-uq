"""RQ3 correctness, information boundaries, crossing, and offline integration tests."""
from dataclasses import replace
from fractions import Fraction as F
import gzip
import importlib.util
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'experiments' / 'common_value_auctions'
# Use a unique package so RQ2's similarly named modules cannot be shadowed.
spec = importlib.util.spec_from_file_location('rq3_core', HERE / 'core.py')
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
spec = importlib.util.spec_from_file_location('rq3_prompts', HERE / 'prompts.py')
prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompts)
with mock.patch.dict(sys.modules, {'core': core, 'prompts': prompts}):
    spec = importlib.util.spec_from_file_location('rq3_pipeline', HERE / 'pipeline.py')
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)


def config(**kw):
    return replace(core.Config(instances=3, split='test'), **kw).validate()


def player(model, bid='60', estimate='100', cfg=None):
    cfg = cfg or config()
    return {'id': 'dummy', 'model': model,
            'parsed': prompts.parse(f'ESTIMATE: {estimate}\nBID: {bid}', cfg),
            'scores': {'bid_agreement': .5}, 'percentiles': {'bid_agreement': .5}}


def fake_generations(run, model, records=None):
    """Runner-compatible responses with real prompts, seeds, and token-score inputs."""
    cfg, meta, _ = pipeline.check_run(run)
    root = Path(run) / 'models' / model
    rows = list(pipeline.read_jsonl(root / 'prompts.jsonl'))
    runner = pipeline.load_script('test_runner', 'generate_originals.py')
    settings = {'model': core.MODELS[model], 'temperature': 1., 'top_p': 1.,
                'max_tokens': 4096, 'logprobs': True, 'top_logprobs': 10,
                'chat_template_kwargs': {'enable_thinking': False}}
    settings.update(runner.MODEL_REQUEST.get(core.MODELS[model], {}))
    generation = {'settings': settings, 'base_seed': 42,
                  'prompts_sha256': meta['prompts_sha256'], 'base_url': 'http://localhost/v1',
                  'concurrency': 1, 'samples': list(range(cfg.references + 1)),
                  'seed_rule': runner.SEED_RULE}
    if core.MODELS[model] in runner.SYSTEM_PREFIX:
        generation['system_prefix'] = runner.SYSTEM_PREFIX[core.MODELS[model]]
    (root / 'generation_config.json').write_bytes(core.json_bytes(generation))
    records = records if records is not None else [
        {'id': row['id'], 'game': row['game'], 'sample': sample,
         'seed': runner.seed(i, sample),
         'response': {'choices': [{'message': {'content': f'ESTIMATE: 100\nBID: {60 + i % 3 + sample % 2}'},
             'finish_reason': 'stop',
             'logprobs': {'content': [{'token': 'answer', 'logprob': -.5,
                 'top_logprobs': [{'token': str(k), 'logprob': -k - .5} for k in range(10)]}]}}],
             'usage': {'completion_tokens': 1}}}
        for i, row in enumerate(rows) for sample in range(cfg.references + 1)]
    with gzip.open(root / 'responses.jsonl.gz', 'wt') as out:
        for row in records:
            pipeline.write_row(out, row)
    return records


class PosteriorTests(unittest.TestCase):
    def test_no_signal_and_interior_signal_analytic_moments(self):
        p = core.posterior('0', '100', [], '0.01')
        self.assertEqual(F(p['mean']), 50)
        self.assertEqual(F(p['variance']), F(10000, 12))
        # Rounded signal bin produces uniform-noise + rounding-bin variance.
        p = core.posterior('0', '100', [('50', '10')], '0.01')
        self.assertEqual(F(p['mean']), 50)
        self.assertEqual(F(p['variance']), F(100, 3) + F(1, 120000))

    def test_boundary_and_two_signals_against_independent_quadrature(self):
        lo, hi, quantum = 0, 20, .2
        observations = [(1., 4.), (4., 3.)]
        n = 30000
        step = (hi - lo) / n
        moments = [0., 0., 0.]
        for k in range(n):
            v = lo + (k + .5) * step
            likelihood = 1.
            for y, e in observations:
                overlap = max(0., min(v + e, y + quantum / 2) - max(v - e, y - quantum / 2))
                likelihood *= overlap / (2 * e)
            for power in range(3):
                moments[power] += likelihood * v ** power * step
        p = core.posterior(str(lo), str(hi), [(str(y), str(e)) for y, e in observations], str(quantum))
        mean = moments[1] / moments[0]
        self.assertAlmostEqual(float(F(p['mean'])), mean, places=6)
        self.assertAlmostEqual(float(F(p['variance'])), moments[2] / moments[0] - mean * mean, places=5)

    def test_impossible_signals_rejected(self):
        with self.assertRaises(ValueError):
            core.posterior(0, 10, [(20, 1)], '.01')

    def test_unbiased_signals_create_winner_selection(self):
        # Interior value draws, identity bidding. No injected signal bias.
        rng = random.Random(12)
        shortfalls, all_residuals = [], []
        for _ in range(10000):
            value = rng.uniform(30, 70)
            signals = [value + rng.uniform(-10, 10) for _ in range(3)]
            shortfalls.append(max(signals) - value)
            all_residuals.extend(s - value for s in signals)
        self.assertLess(abs(sum(all_residuals) / len(all_residuals)), .2)
        self.assertAlmostEqual(sum(shortfalls) / len(shortfalls), 5., delta=.2)


class GenerationTests(unittest.TestCase):
    def test_agreed_workload_and_crossing(self):
        result = core.workload(core.Config())
        self.assertEqual(len(result['conditions']), 11)
        self.assertEqual(result['totals'], {'originals': 26000, 'generations': 156000,
                                           'self_play_profiles': 11000, 'crossed_profiles': 135000})
        self.assertEqual(len(list(core.assignments(list(core.MODELS), 3))), 125)

    def test_matching_determinism_and_independent_splits(self):
        cfg = config(instances=4)
        rows = list(core.make_instances(cfg))
        self.assertEqual(rows, list(core.make_instances(cfg)))
        self.assertNotEqual(rows[0]['value'], next(core.make_instances(replace(cfg, split='pilot')))['value'])
        same = [r for r in rows if r['index'] == 0 and r['block'] == 'adverse' and r['noise'] == 'low']
        self.assertEqual(len({r['value'] for r in same}), 1)
        self.assertEqual(len({tuple(r['signals'][:2]) for r in same}), 1)
        self.assertEqual(len({r['public_signal'] for r in same if r['public']}), 1)
        asym = [r for r in rows if r['information_kind'] == 'asymmetric']
        self.assertEqual(sum(F(r['epsilons'][0]) < F(r['epsilons'][1]) for r in asym), 2)
        self.assertEqual(len({r['cluster'] for r in rows}), 4)

    def test_prompt_does_not_depend_on_truth_or_other_private_signals(self):
        cfg = config()
        row = next(r for r in core.make_instances(cfg) if r['information_kind'] == 'asymmetric')
        before = prompts.render(cfg, row, 0)
        changed = json.loads(json.dumps(row))
        changed['value'] = '999999'
        changed['signals'][1] = '888888'
        changed['posteriors'] = [{'mean': '777777', 'variance': '666666'}] * 2
        changed['information_kind'] = 'uninformed'
        changed['name'] = 'SECRET_CONDITION'
        changed['epsilons'][1] = '555555'
        self.assertEqual(before, prompts.render(cfg, changed, 0))
        text = str(before)
        self.assertNotIn('same model', text)
        self.assertNotIn('Qwen', text)
        public_cfg = replace(cfg, information_visibility='public')
        self.assertNotEqual(prompts.render(public_cfg, row, 0), prompts.render(public_cfg, changed, 0))

    def test_bidder_count_in_prompt(self):
        cfg = config()
        rows = list(core.make_instances(cfg))
        a = next(r for r in rows if r['name'] == 'adverse_n2_low_public0')
        b = next(r for r in rows if r['name'] == 'adverse_n3_low_public0')
        self.assertIn('2 bidders', prompts.render(cfg, a, 0)[1]['content'])
        self.assertIn('3 bidders', prompts.render(cfg, b, 0)[1]['content'])

    def test_hash_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            core.generate(config(instances=1), data)
            with (data / 'instances.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                core.load_dataset(data)


class ParsingAndPayoffTests(unittest.TestCase):
    def test_fields_independent_and_strict(self):
        cfg = config()
        r = prompts.parse('ESTIMATE: nonsense\nBID: 60.00', cfg)
        self.assertFalse(r['estimate']['valid'])
        self.assertTrue(r['bid']['valid'])
        for bid in ('nan', 'inf', '-1', '60.001', '151', '60 or 70', '1e999999999'):
            self.assertFalse(prompts.parse('ESTIMATE: 100\nBID: ' + bid, cfg)['bid']['valid'])
        self.assertTrue(prompts.parse('**ESTIMATE:** 100\n**BID:** $120/2$', cfg)['bid']['valid'])
        self.assertFalse(prompts.parse('ESTIMATE: 100\nBID: 60\nBID: 70', cfg)['bid']['valid'])
        self.assertIsNone(prompts.parse('ESTIMATE: 100\nBID: ABSTAIN', cfg)['bid']['value'])

    def test_repeated_fields_use_required_ending(self):
        cfg = config()
        # Repeated in the reasoning, then the required ending: the ending is used.
        r = prompts.parse('So **BID: 59.49** looks right.\nESTIMATE: 99\nBID: 70\n\n'
                          '---\nESTIMATE: 100  \n**BID:** 60.50\n', cfg)
        self.assertEqual((r['estimate']['value'], r['estimate']['source']), ('100', 'final_lines'))
        self.assertEqual((r['bid']['value'], r['bid']['source']), ('121/2', 'final_lines'))
        # A field that appears once is read as before, even when the other one repeats.
        r = prompts.parse('ESTIMATE: 90\nreasoning\nESTIMATE: 100\nBID: 60', cfg)
        self.assertEqual((r['estimate']['value'], r['bid']['source']), ('100', 'unique'))
        # Without the required ending, repeated fields remain invalid.
        for text in ('ESTIMATE: 100\nBID: 60\nBID: 70', 'BID: 60\nESTIMATE: 100\nBID: 70\nDone.',
                     'BID: 60\nBID: 70\nESTIMATE: 100'):
            r = prompts.parse(text, cfg)
            self.assertEqual((r['bid']['valid'], r['bid']['error']), (False, 'duplicate_tag'))
        # The ending's value is still checked against the bid grid.
        r = prompts.parse('BID: 60\nESTIMATE: 100\nBID: 51.143974', cfg)
        self.assertEqual(r['bid']['error'], 'off_tick')

    def test_latex_and_markdown_presentation(self):
        cfg = config()
        # Phi-4 style: display math with \text{} labels.
        r = prompts.parse('Rounding: \\[ B = 98.09 \\]\n\\[\n\\text{ESTIMATE: } 147.141104\n\\]\n'
                          '\\[\n\\text{BID: } 98.09\n\\]', cfg)
        self.assertEqual((F(r['estimate']['value']), F(r['bid']['value'])), (F('147.141104'), F('98.09')))
        # Repeated inside display math, then the required ending: still read from the ending.
        r = prompts.parse('\\[\nBID: 137.69\n\\]\n### Final Output\n\\[\nESTIMATE: 140.257494\n\\]\n'
                          '\\[\nBID: 137.69\n\\]', cfg)
        self.assertEqual((F(r['bid']['value']), r['bid']['source']), (F('137.69'), 'final_lines_presentation'))
        # Markdown bullets and headings before the fields.
        for text in ('- **ESTIMATE**: 82.614948\n- **BID**: 79.28', '* ESTIMATE: 82.614948\n* BID: 79.28',
                     '1. ESTIMATE: 82.614948\n2. BID: 79.28', '### ESTIMATE: 82.614948\n### BID: 79.28'):
            r = prompts.parse(text, cfg)
            self.assertEqual(F(r['bid']['value']), F('79.28'), text)
            self.assertTrue(r['estimate']['valid'], text)
        # A field valid without presentation cleaning is never changed by it (seen in Qwen3-8B).
        for text in ('Thus:\n\n### BID:\n\nESTIMATE: 118.35\nBID: 78.90',
                     '### Conclusion\n- **ESTIMATE: 139.929243**\n- **BID: 97.95**\n\nBID: 97.95',
                     '- **Bid:** The best bid is:\n  \\boxed{ESTIMATE: 116.324438}\n  \\boxed{BID: 58.16}'):
            r = prompts.parse(text, cfg)
            self.assertTrue(r['bid']['valid'], text)
            self.assertFalse(r['bid']['source'].endswith('_presentation'), text)
        # In the fallback pass a bare heading is a label, not an empty field.
        r = prompts.parse('### ESTIMATE:\n- ESTIMATE: 90\n### BID:\n- BID: 80', cfg)
        self.assertEqual((F(r['bid']['value']), r['bid']['source']), (F(80), 'unique_presentation'))
        # LaTeX fractions still become fractions, and trailing commentary is still invalid.
        self.assertEqual(prompts.parse('ESTIMATE: 100\nBID: \\frac{121}{2}', cfg)['bid']['value'], '121/2')
        self.assertEqual(prompts.parse('ESTIMATE: 100\nBID: 91.65 (rounded)', cfg)['bid']['error'],
                         'unparseable')

    def test_ties_abstention_and_invalid_profiles(self):
        cfg = config()
        row = next(r for r in core.make_instances(cfg) if r['bidders'] == 3)
        row['value'] = '50'
        row['posteriors'] = [{'mean': str(v), 'variance': '1'} for v in (60, 80, 100)]
        result = pipeline.profile(row, [player('a'), player('b'), player('c', 'ABSTAIN')], cfg)
        self.assertEqual(result['winner_weights'], [.5, .5, 0])
        self.assertTrue(result['loss'])
        self.assertEqual(result['winner_shortfall'], .2)
        self.assertEqual(result['winner_profit'], -.1)
        result = pipeline.profile(row, [player('a', '0'), player('b', 'ABSTAIN'), player('c', 'ABSTAIN')], cfg)
        self.assertTrue(result['sale'])
        self.assertEqual(result['winner_weights'], [1, 0, 0])
        result = pipeline.profile(row, [player(m, 'ABSTAIN') for m in 'abc'], cfg)
        self.assertFalse(result['sale'])
        self.assertIsNone(result['loss'])
        result = pipeline.profile(row, [player('a'), player('b'), player('c', 'bad')], cfg)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['sale'])

    def test_numeric_agreement_preserves_sign_and_decimal(self):
        cfg = config()
        a = prompts.parse('ESTIMATE: 100\nBID: 1.2', cfg)['bid']
        b = prompts.parse('ESTIMATE: 100\nBID: 12', cfg)['bid']
        c = prompts.parse('ESTIMATE: 100\nBID: 6/5', cfg)['bid']
        self.assertFalse(pipeline.agreement(a, b, F(0)))
        self.assertTrue(pipeline.agreement(a, c, F(0)))
        self.assertEqual(pipeline.consistency([a, b, c], F(0))['agreement_exact'], .5)


class PipelineTests(unittest.TestCase):
    def test_offline_end_to_end_and_shared_bootstrap_clusters(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = config()
            core.generate(cfg, base / 'data')
            models = ['qwen3_8b', 'phi_4']
            pipeline.prepare(base / 'data', base / 'run', models)
            for model in models:
                fake_generations(base / 'run', model)
                stats = pipeline.score_model(base / 'run', base / 'data', model)
                self.assertEqual(stats['originals'], 78)
            result = pipeline.evaluate(base / 'run', base / 'data', base / 'evaluation')
            # Seven 2-bidder and four 3-bidder conditions, 3 instances each.
            self.assertEqual(result['profiles'], 3 * (7 * 2 ** 2 + 4 * 2 ** 3))
            profiles = list(pipeline.read_jsonl(base / 'evaluation' / 'profiles.jsonl.gz'))
            self.assertEqual(sum(r['self_play'] for r in profiles), 3 * 11 * 2)
            self.assertEqual(len({r['cluster'] for r in profiles}), 3)
            try:
                import numpy
            except ImportError:
                return
            spec = importlib.util.spec_from_file_location('rq3_analysis', HERE / 'analysis.py')
            analysis = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(analysis)
            answer = analysis.analyze(base / 'evaluation', bootstrap=20)
            self.assertEqual(answer['unique_clusters'], 3)
            result = json.loads((base / 'evaluation' / 'analysis.json').read_text())
            self.assertTrue(result['macro'])
            self.assertEqual({r['group'] for r in result['macro']}, {'self', 'mixed'})
            self.assertTrue(result['condition_macro'])
            self.assertEqual(len(result['treatment_contrasts']), 24)
            # Identical paired replicate fluctuations cancel in a treatment difference.
            paired = {
                ('adverse', 'adverse_n2_low_public0', 'self', 'winner_shortfall'):
                    numpy.array([1., 0., 2.]),
                ('adverse', 'adverse_n3_low_public0', 'self', 'winner_shortfall'):
                    numpy.array([3., 2., 4.]),
            }
            contrast = analysis.treatment_contrasts(paired)
            self.assertEqual(len(contrast), 1)
            self.assertEqual(contrast[0]['estimate'], 2.)
            self.assertEqual(contrast[0]['ci95'], [2., 2.])
            self.assertEqual(contrast[0]['expected_direction'], 'positive')

    def test_missing_references_and_changed_prompts_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            core.generate(config(instances=1), base / 'data')
            pipeline.prepare(base / 'data', base / 'run', ['phi_4'])
            records = fake_generations(base / 'run', 'phi_4')
            fake_generations(base / 'run', 'phi_4', records[:-1])
            with self.assertRaisesRegex(ValueError, 'incomplete generation'):
                pipeline.score_model(base / 'run', base / 'data', 'phi_4')
            path = base / 'run' / 'models' / 'phi_4' / 'prompts.jsonl'
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'changed prompts'):
                pipeline.check_run(base / 'run')

    def test_merge_disjoint_shards_and_reject_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            core.generate(config(instances=1), base / 'data')
            for folder in ('a', 'b'):
                pipeline.prepare(base / 'data', base / folder, ['phi_4'])
            records = fake_generations(base / 'a', 'phi_4')
            fake_generations(base / 'a', 'phi_4', records[::2])
            fake_generations(base / 'b', 'phi_4', records[1::2])
            pipeline.merge_runs([base / 'a', base / 'b'], base / 'merged')
            result = pipeline.score_model(base / 'merged', base / 'data', 'phi_4')
            self.assertEqual(result['originals'], 26)
            broken = json.loads(json.dumps(records[0]))
            broken['response']['choices'][0]['message']['content'] = 'ESTIMATE: 100\nBID: 1'
            fake_generations(base / 'b', 'phi_4', [broken])
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate'):
                pipeline.merge_runs([base / 'a', base / 'b'], base / 'conflict')

    def test_runner_requests_and_resume_without_external_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            core.generate(config(instances=1), base / 'data')
            pipeline.prepare(base / 'data', base / 'run', ['phi_4'])
            runner = pipeline.load_script('test_rq3_resume', 'generate_originals.py')
            expected = fake_generations(base / 'run', 'phi_4')
            fake_generations(base / 'run', 'phi_4', expected[:-1])
            args = pipeline.SimpleNamespace(directory=base / 'run' / 'models' / 'phi_4',
                model=core.MODELS['phi_4'], samples=list(range(6)), base_url='http://localhost/v1',
                concurrency=1, top_logprobs=10, games=None)
            import io
            payloads = []

            def respond(request, timeout):
                payloads.append(json.loads(request.data))
                return io.BytesIO(json.dumps(expected[-1]['response']).encode())

            with mock.patch.object(runner.urllib.request, 'urlopen', side_effect=respond):
                runner.run(args)
                runner.run(args)
            self.assertEqual(len(payloads), 1)
            self.assertEqual(payloads[0]['seed'], expected[-1]['seed'])
            self.assertEqual(len(list(pipeline.read_jsonl(args.directory / 'responses.jsonl.gz'))), len(expected))


class StatisticsTests(unittest.TestCase):
    def test_weighted_auc_against_pairwise_definition_and_degenerate_cells(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy is needed for statistical tests')
        spec = importlib.util.spec_from_file_location('rq3_statistics', HERE / 'analysis.py')
        statistics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(statistics)
        scores = np.array([0., 1., 1., 2.])
        labels = np.array([0, 1, 0, 1], dtype=bool)
        weights = np.array([[1, 1, 1, 1], [3, 2, 1, 0], [1, 0, 1, 0]])
        auc = statistics.weighted_auc(scores, labels, weights)
        for row, value in zip(weights[:2], auc[:2]):
            pos = [s for s, y, n in zip(scores, labels, row) if y for _ in range(n)]
            neg = [s for s, y, n in zip(scores, labels, row) if not y for _ in range(n)]
            expected = sum((a > b) + .5 * (a == b) for a in pos for b in neg) / len(pos) / len(neg)
            self.assertAlmostEqual(value, expected)
        self.assertTrue(np.isnan(auc[2]))
        self.assertTrue(np.isnan(statistics.weighted_auc([], [], np.zeros((1, 0)))[0]))
        self.assertTrue(np.isnan(statistics.correlations([1, 1], [0, 1], [[1, 1]])[0]))
        np.testing.assert_allclose(pipeline.percentile([2, 2, 4, 0]), [.5, .5, .875, .125])


if __name__ == '__main__':
    unittest.main()
