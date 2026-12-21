"""Offline checks for exploratory selection and held-out prediction helpers."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'experiments' / 'common_value_auctions'
with mock.patch.dict(sys.modules), mock.patch.object(sys, 'path', [str(HERE), *sys.path]):
    for name in ('analysis', 'core', 'pipeline', 'prompts', 'exploratory_uq'):
        sys.modules.pop(name, None)
    explore = importlib.import_module('exploratory_uq')


class ExploratoryTests(unittest.TestCase):
    def test_selection_splits_ties_without_using_row_order(self):
        np.testing.assert_allclose(explore.keep_fraction([1, 1, 0, 0], .25), [.5, .5, 0, 0])
        np.testing.assert_allclose(explore.keep_fraction([1, 1, 1], .5), [.5, .5, .5])
        scores = np.array([2, 1, 2, 0, 1])
        selected = explore.keep_fraction(scores, .5)
        self.assertAlmostEqual(selected.sum(), 2.5)
        np.testing.assert_allclose(selected, [1, .25, 1, 0, .25])
        order = [4, 2, 1, 0, 3]
        np.testing.assert_allclose(explore.keep_fraction(scores[order], .5), selected[order])

    def test_logistic_prediction_and_training_standardization(self):
        x = np.arange(-5, 6, dtype=float)[:, None]
        y = (x[:, 0] > 0).astype(float)
        prediction = explore.logistic_predict(x, y, x)
        self.assertTrue(np.all(np.diff(prediction) > 0))
        self.assertLess(prediction[0], .5)
        self.assertGreater(prediction[-1], .5)
        np.testing.assert_allclose(explore.logistic_predict(x * 3 + 50, y, x * 3 + 50), prediction)
        # Adding an extreme test example must not change existing test predictions.
        extra = explore.logistic_predict(x, y, np.vstack([x, [[1e6]]]))
        np.testing.assert_allclose(extra[:-1], prediction)

    def test_macro_preserves_defined_replicates(self):
        np.testing.assert_allclose(explore.macro([[1., np.nan, 3.], [3., 2., np.nan]]), [2., 2., 3.])


if __name__ == '__main__':
    unittest.main()
