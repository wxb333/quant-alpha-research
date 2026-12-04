"""Research invariants: stable direction, signed duplicates, lambda-zero ablation."""

import unittest

import numpy as np
import pandas as pd

from src.feature_selection import ranked_names, redundancy_aware, training_statistics


class SelectionTests(unittest.TestCase):
    def test_alternating_sign_is_not_rewarded_and_negative_duplicate_is_redundant(self):
        dates = pd.to_datetime(['2020-01-02', '2020-01-03'])
        index = pd.MultiIndex.from_product([dates, list('abcdef')], names=['datetime', 'instrument'])
        y = np.tile(np.arange(6, dtype=float), 2)
        stable = np.tile([0., 1., 2., 3., 5., 4.], 2)
        alternating = np.r_[np.arange(6), -np.arange(6)]
        frame = pd.concat({'feature': pd.DataFrame({'alternating': alternating, 'stable': stable,
                                                    'negative_duplicate': -stable}, index=index),
                           'label': pd.DataFrame({'LABEL0': y}, index=index),
                           'target': pd.DataFrame({'LABEL0': y}, index=index)}, axis=1)
        daily, quality, redundancy = training_statistics(frame, minimum_pairs=3)
        self.assertAlmostEqual(quality.loc['alternating', 'relevance'], 0)
        self.assertGreater(daily['alternating'].abs().mean(), .99)
        self.assertGreater(quality.loc['stable', 'relevance'], .9)
        self.assertAlmostEqual(redundancy.loc['stable', 'negative_duplicate'], 1)

    def test_penalty_avoids_duplicate_and_zero_recovers_rankic(self):
        q = pd.Series({'A': .1, 'B': .099, 'C': .08})
        redundancy = pd.DataFrame([[1, 1, .1], [1, 1, .1], [.1, .1, 1]], index=q.index, columns=q.index)
        self.assertEqual(redundancy_aware(q, redundancy, 2, 0), ranked_names(q)[:2])
        self.assertEqual(redundancy_aware(q, redundancy, 2, 1), ['A', 'C'])
        self.assertEqual(ranked_names(pd.Series({'B': 1., 'A': 1.})), ['A', 'B'])


if __name__ == '__main__':
    unittest.main()
