"""Multi-objective selection must not silently reduce to one metric."""

import unittest

import pandas as pd

from src.hs300_objectives import choose, pareto_mask


class ObjectiveTests(unittest.TestCase):
    def test_tradeoff_points_survive_and_dominated_points_do_not(self):
        frame = pd.DataFrame({'validation_ic': [.05, .02, .01, .05],
                              'validation_net_cagr': [.01, .10, .00, .01]})
        self.assertEqual(pareto_mask(frame).tolist(), [True, True, False, True])

    def test_selection_changes_objective_and_applies_predeclared_ties(self):
        frame = pd.DataFrame({'validation_ic': [.05, .02, .02],
                              'validation_net_cagr': [.01, .10, .10],
                              'k': [80, 40, 20], 'penalty': [0., .5, 1.]})
        self.assertEqual(choose(frame, 'validation_ic')['k'], 80)
        self.assertEqual(choose(frame, 'validation_net_cagr')['k'], 20)


if __name__ == '__main__':
    unittest.main()
