"""Statistical and leakage checks for the retrospective follow-up."""

import unittest

import numpy as np
import pandas as pd

from src.hs300_review import choose_validation, transform_features, simultaneous_intervals, hac_market


class ReviewTests(unittest.TestCase):
    def test_test_winner_cannot_change_validation_choice(self):
        rows = [{'id': 'a', 'validation_ic': .02, 'test_ic': -.1},
                {'id': 'b', 'validation_ic': .01, 'test_ic': .9}]
        self.assertEqual(choose_validation(rows)['id'], 'a')
        rows[1]['test_ic'] = 1000
        self.assertEqual(choose_validation(rows)['id'], 'a')

    def test_inference_uses_fixed_train_state_including_missing_values(self):
        state = {'median': np.array([2., 10.]), 'mean': np.array([1., 8.]), 'scale': np.array([2., 4.])}
        frame = pd.DataFrame([[np.nan, 12.], [5., np.inf]])
        np.testing.assert_allclose(transform_features(frame, state), [[.5, 1.], [2., .5]])
        changed = pd.concat([frame, pd.DataFrame([[1e8, 1e8]])], ignore_index=True)
        np.testing.assert_array_equal(transform_features(changed, state)[:2], transform_features(frame, state))

    def test_joint_resampling_preserves_duplicate_contrasts_and_null(self):
        x = np.random.default_rng(12).normal(size=100)
        out = simultaneous_intervals(np.column_stack([x, x, np.zeros(100)]), 10, 1000, 42)
        self.assertEqual(out['lower'][0], out['lower'][1])
        self.assertEqual(out['upper'][2], 0)
        self.assertLess(out['lower'][0], out['mean'][0])
        with self.assertRaises(ValueError):
            simultaneous_intervals(np.array([[np.nan], [1.]]), 1, 100, 42)

    def test_market_regression_recovers_known_exposure(self):
        market = pd.Series(np.random.default_rng(42).normal(0, .01, 100))
        out = hac_market(.001 + .6 * market, market, 5)
        self.assertAlmostEqual(out['market_beta'], .6)
        self.assertAlmostEqual(out['annualized_arithmetic_intercept'], .252)
        self.assertAlmostEqual(out['r_squared'], 1.)


if __name__ == '__main__':
    unittest.main()
