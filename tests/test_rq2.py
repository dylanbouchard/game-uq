"""Independent exact game and bootstrap tests; no model inference."""
from fractions import Fraction
import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_rq2 as rq


class EquilibriumTests(unittest.TestCase):
    def test_independent_full_small_games(self):
        # Independent Cartesian-product enumeration and Fraction payoffs, not production BR code.
        for budget in range(4):
            actions=[a for a in itertools.product(range(budget+1),repeat=2) if sum(a)==budget]
            for values in [(1,1),(10,1),(2,7)]:
                def utility(a,b):
                    return sum(Fraction(v) if x>y else Fraction(v,2) if x==y else Fraction(0)
                               for x,y,v in zip(a,b,values))
                for a,b in itertools.product(actions,repeat=2):
                    expected=[max(utility(x,b) for x in actions)-utility(a,b),
                              max(utility(x,a) for x in actions)-utility(b,a)]
                    result=rq.blotto_profile(values,budget,a,b)
                    self.assertEqual([p['regret'] for p in result['players']],expected)
                    self.assertEqual(result['nash'],all(r==0 for r in expected))
                    self.assertEqual(result['nash'],rq.blotto_profile(values,budget,b,a)['nash'])

    def test_constant_sum_and_nonunique_best_response(self):
        result=rq.blotto_profile([1,1],2,[1,1],[1,1])
        self.assertTrue(result['nash'])
        self.assertEqual(result['players'][0]['n_best_actions'],3)
        self.assertEqual(sum(p['payoff'] for p in result['players']),2)

    def test_invalid_is_not_valid_non_equilibrium(self):
        for bad in [None,[1,0],[-1,3],[1.,1.],[0,1,1]]:
            result=rq.blotto_profile([10,1],2,bad,[2,0])
            self.assertFalse(result['valid_profile'])
            self.assertIsNone(result['nash'])
            self.assertFalse(result['nash_invalid_as_failure'])
            self.assertEqual(result['players'],[None,None])

    def test_rq1_best_responses_can_fail_as_a_pair(self):
        # Both optimize against scripted [0,2], but [1,1] vs [1,1] lets each win big field.
        scripted=rq.blotto_response([10,1],2,[0,2])
        self.assertEqual(scripted['best_action'],[1,1])
        pair=rq.blotto_profile([10,1],2,[1,1],[1,1])
        self.assertFalse(pair['nash'])
        self.assertEqual([p['regret'] for p in pair['players']],[4.5,4.5])


class StatisticsTests(unittest.TestCase):
    def test_percentile_ties_and_affine_scale(self):
        values=np.array([-100.,-10.,-10.,0.])
        np.testing.assert_allclose(rq.percentile(values),[.125,.5,.5,.875])
        np.testing.assert_allclose(rq.percentile(values),rq.percentile(values*10+3))
        np.testing.assert_allclose(rq.percentile([1,1,1]),[.5,.5,.5])

    def test_weighted_auc_matches_literal_pairs(self):
        rng=np.random.default_rng(6)
        for _ in range(30):
            score=rng.integers(0,4,8);y=np.array([0,1]*4,dtype=bool)
            weights=rng.integers(0,4,(5,8))
            values=rq.weighted_auc(score,y,weights)
            for value,w in zip(values,weights):
                pos=[s for s,label,n in zip(score,y,w) if label for _ in range(n)]
                neg=[s for s,label,n in zip(score,y,w) if not label for _ in range(n)]
                if not pos or not neg:self.assertTrue(np.isnan(value));continue
                expected=sum(1 if a>b else .5 if a==b else 0 for a in pos for b in neg)/len(pos)/len(neg)
                self.assertAlmostEqual(value,expected)

    def test_cached_nli_never_requires_inference_for_identical_texts(self):
        records=[{'answer':'1, 2','lp_sum':-1.,'n_tokens':1} for _ in range(5)]
        scores=rq.cached_nli_scores(records,{})
        self.assertEqual(scores['entail'],1.)
        self.assertEqual(scores['noncontra'],1.)
        self.assertEqual(scores['nsets'],-1)

    def test_missing_nli_cache_fails_instead_of_inferencing(self):
        with self.assertRaises(KeyError):
            rq.cached_nli_scores([{'answer':a,'lp_sum':-1.,'n_tokens':1} for a in ['1','2']],{})


if __name__=='__main__':unittest.main()
