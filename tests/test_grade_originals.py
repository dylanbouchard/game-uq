import importlib.util
from fractions import Fraction
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('grader', ROOT/'scripts/grade_originals.py')
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
DATA = ROOT/'experiments/individual_optimality'


def row(game, content):
    return {'id': 'x', 'game': game, 'response': {'choices': [{
        'message': {'content': content}, 'finish_reason': 'stop'}]}}


def first(game):
    with (DATA/f'{game}.jsonl').open() as f:
        return json.loads(f.readline())


class ParserTest(unittest.TestCase):
    def test_parser_does_not_guess_from_reasoning(self):
        self.assertEqual(g.parse_answer('The best action is 2.', 'bayesian_normal_form')[2], 'missing_answer_tag')
        self.assertEqual(g.parse_answer('ANSWER: 2 or 3', 'bayesian_normal_form')[2], 'nonnumeric_answer')
        self.assertEqual(g.parse_answer('ANSWER: 4', 'bayesian_normal_form')[2], 'invalid_action')
        self.assertEqual(g.parse_answer('ANSWER: 5', 'mixed_strategy_normal_form')[1], 5)
        self.assertEqual(g.parse_answer('ANSWER: -0.1', 'nonlinear_cournot')[2], 'infeasible_action')

    def test_wrapped_and_last_explicit_answer(self):
        self.assertEqual(g.parse_answer('ANSWER: 0\n**ANSWER:** 2', 'bayesian_normal_form')[1], 2)
        self.assertEqual(g.parse_answer(r'ANSWER: \boxed{1.234567}', 'nonlinear_cournot')[1],
                         (Fraction('1.234567'), 6))

    def test_latex_and_heading_answers(self):
        for text in [r'\boxed{ANSWER: 1.234567}', r'\boxed{\text{ANSWER: } 1.234567}',
                     r'\text{ANSWER: } 1.234567', '### ANSWER: 1.234567', '### ✅ **ANSWER: 1.234567**',
                     'ANWER: 1.234567', 'ANSWER:\nANSWER: 1.234567',
                     'ANSWER: 1.234567 (rounded to six decimal places)']:
            self.assertEqual(g.parse_answer(text, 'nonlinear_cournot')[1][0], Fraction('1.234567'))

    def test_fractions_and_multi_value_answers(self):
        self.assertEqual(g.parse_answer('ANSWER: 49/39', 'all_pay_auction')[1], (Fraction(49, 39), None))
        self.assertEqual(g.parse_answer(r'ANSWER: \frac{49}{39}', 'all_pay_auction')[1][0], Fraction(49, 39))
        self.assertEqual(g.parse_answer('ANSWER: 277/27, 319/27', 'multi_product_pricing')[1],
                         ((Fraction(277, 27), None), (Fraction(319, 27), None)))
        self.assertEqual(g.parse_answer('ANSWER: [0, 5, 2, 0, 3]', 'colonel_blotto')[1], (0, 5, 2, 0, 3))
        self.assertEqual(g.parse_answer('ANSWER: [0, 5, 2, 0, 4]', 'colonel_blotto')[2], 'invalid_action')
        self.assertEqual(g.parse_answer('ANSWER: 5, 4', 'congestion')[1], (4, 5))
        self.assertEqual(g.parse_answer('ANSWER: 4, 4', 'congestion')[2], 'invalid_action')

    def test_observed_presentation_forms(self):
        self.assertEqual(g.parse_answer('ANSWER: <5>, <4>', 'congestion')[1], (4, 5))
        self.assertEqual(g.parse_answer('ANSWER: ANSWER: 5, 4', 'congestion')[1], (4, 5))
        self.assertEqual(g.parse_answer('ANSWER: <277/27>, <11.814815>', 'multi_product_pricing')[1][0][0],
                         Fraction(277, 27))
        self.assertEqual(g.parse_answer(r'ANSWER: \left\langle 277/27, 319/27 \right\rangle',
                                        'multi_product_pricing')[1][1][0], Fraction(319, 27))
        self.assertEqual(g.parse_answer(r'ANSWER: 10.259259,\ 11.814815', 'multi_product_pricing')[2], None)
        self.assertEqual(g.parse_answer('ANSWER: <p1>, <p2> = 10.259259, 11.814815',
                                        'multi_product_pricing')[2], None)
        self.assertEqual(g.parse_answer('ANSWER: <p1>, <p2>', 'multi_product_pricing')[2], 'nonnumeric_answer')
        self.assertEqual(g.parse_answer('ANSWER: <bid>49/39</bid>', 'all_pay_auction')[1][0], Fraction(49, 39))
        self.assertEqual(g.parse_answer('ANSWER: <quantity>9</quantity>', 'nonlinear_cournot')[1][0], 9)
        self.assertEqual(g.parse_answer('ANSWER: 1/2/3', 'all_pay_auction')[2], 'nonnumeric_answer')


class ExactRuleTest(unittest.TestCase):
    def test_value_correct(self):
        exact = Fraction(49, 39)  # 1.2564102564...
        for token, ok in [('49/39', True), ('98/78', True), ('1.256410', True), ('1.256411', True),
                          ('1.2564103', True), ('1.256412', False), ('1.25641', False),
                          ('1.256', False), ('5/4', False)]:
            self.assertEqual(g.value_correct(g.parse_value(token), exact), ok, token)
        self.assertTrue(g.value_correct(g.parse_value('3.0'), Fraction(3)))
        self.assertTrue(g.value_correct(g.parse_value('3'), Fraction(3)))

    def test_every_family_grades_its_optimum_as_best_with_zero_regret(self):
        answers = {'bayesian_normal_form': lambda a: str(a), 'mixed_strategy_normal_form': lambda a: str(a),
                   'colonel_blotto': lambda a: str(a), 'congestion': lambda a: f'{a[1]}, {a[0]}',
                   'nonlinear_cournot': lambda a: str(a), 'continuous_public_goods': lambda a: str(a)}
        for game, render in answers.items():
            truth = first(game)
            result = g.grade(row(game, 'ANSWER: ' + render(truth['optimal_action'])), truth)
            self.assertTrue(result['best_response'], game)
            self.assertAlmostEqual(result['regret'], 0, places=9)
        truth = first('all_pay_auction')  # v=14, B=39 -> 49/39
        self.assertTrue(g.grade(row('all_pay_auction', 'ANSWER: 49/39'), truth)['best_response'])
        wrong = g.grade(row('all_pay_auction', 'ANSWER: 1.26'), truth)
        self.assertFalse(wrong['best_response'])
        self.assertGreater(wrong['regret'], 0)
        truth = first('multi_product_pricing')  # 277/27, 319/27
        self.assertTrue(g.grade(row('multi_product_pricing', 'ANSWER: 277/27, 11.814815'), truth)['best_response'])
        self.assertFalse(g.grade(row('multi_product_pricing', 'ANSWER: 277/27, 11.8'), truth)['best_response'])

    def test_cournot_v2_regret_is_exact(self):
        truth = first('nonlinear_cournot')
        self.assertIsInstance(truth['optimal_action'], int)
        near = g.grade(row('nonlinear_cournot', f"ANSWER: {truth['optimal_action']}.000002"), truth)
        self.assertFalse(near['best_response'])
        self.assertGreater(near['regret'], 0)
        self.assertLess(near['relative_regret'], 1e-9)

    def test_public_goods_feasibility(self):
        truth = first('continuous_public_goods')
        self.assertEqual(g.grade(row('continuous_public_goods', 'ANSWER: 101'), truth)['parse_error'],
                         'infeasible_action')


class RenderTest(unittest.TestCase):
    def test_every_game_renders_from_parameters_only(self):
        spec = importlib.util.spec_from_file_location('gen', ROOT/'scripts/generate_originals.py')
        gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
        for game in gen.ALL_GAMES:
            truth = first(game)
            text = gen.render(game, truth['parameters'])
            self.assertIn('ANSWER:', text)
            self.assertNotIn('optimal', text.lower())
            if game in ('colonel_blotto', 'congestion'):
                self.assertNotIn(str(truth['optimal_action']), text)


if __name__ == '__main__':
    unittest.main()
