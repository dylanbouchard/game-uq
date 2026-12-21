"""Tests for experiments/common_value_auctions/reflexive.py (no GPU, no tokenizer download)."""
import importlib.util
import math
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'rq3_reflexive', Path(__file__).resolve().parents[1] / 'experiments/common_value_auctions/reflexive.py')
reflexive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reflexive)

PROMPT = [{'role': 'system', 'content': 'Choose a bid.'}, {'role': 'user', 'content': 'You are bidder 1.'}]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is False
        self.kwargs = kwargs
        return '<p>'

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [1, 2, 3] + ([9] if text.endswith('<|channel|>final<|message|>') else [])


class ReflexiveTests(unittest.TestCase):
    def test_ptrue_messages_follow_uqlm(self):
        m = reflexive.task_messages('ptrue', PROMPT, 'ESTIMATE: 90\nBID: 80', 'microsoft/phi-4')
        self.assertEqual(m[0], {'role': 'system', 'content': reflexive.UQLM_PTRUE_SYSTEM})
        self.assertIn('Question: You are bidder 1.', m[1]['content'])
        self.assertIn('Proposed Answer: ESTIMATE: 90\nBID: 80', m[1]['content'])
        self.assertNotIn('Choose a bid.', m[1]['content'])

    def test_verbalized_is_two_step(self):
        m = reflexive.task_messages('verbalized', PROMPT, ' BID: 80 \n', 'Qwen/Qwen3-8B')
        self.assertEqual([x['role'] for x in m], ['system', 'user', 'assistant', 'user'])
        self.assertEqual(m[2]['content'], 'BID: 80')
        self.assertEqual(m[3]['content'], reflexive.VERB_2S_CONFIDENCE)

    def test_nemotron_no_think_marker(self):
        for task in reflexive.TASKS:
            m = reflexive.task_messages(task, PROMPT, 'BID: 80', 'nvidia/NVIDIA-Nemotron-Nano-9B-v2')
            self.assertTrue(m[0]['content'].startswith('/no_think '))

    def test_render(self):
        tok = FakeTokenizer()
        self.assertEqual(reflexive.render(tok, [], 'Qwen/Qwen3-8B'), [1, 2, 3])
        self.assertEqual(tok.kwargs, {'enable_thinking': False})
        self.assertEqual(reflexive.render(tok, [], reflexive.GPT_OSS), [1, 2, 3, 9])

    def test_ptrue_score(self):
        rec = {'top_logprobs': [{'True': math.log(0.6), ' true': math.log(0.1), 'False': math.log(0.1), 'Maybe': math.log(0.2)}]}
        self.assertAlmostEqual(reflexive.ptrue_score(rec), 0.7 / 0.8)
        self.assertIsNone(reflexive.ptrue_score({'top_logprobs': [{'Yes': 0.0}]}))

    def test_verbalized_score(self):
        self.assertEqual(reflexive.verbalized_score('Probability: 0.85'), 0.85)
        self.assertEqual(reflexive.verbalized_score('85%'), 0.85)
        self.assertEqual(reflexive.verbalized_score('1'), 1.0)
        self.assertIsNone(reflexive.verbalized_score('85'))
        self.assertIsNone(reflexive.verbalized_score('not sure'))


if __name__ == '__main__':
    unittest.main()
