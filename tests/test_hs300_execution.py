"""Historical board rules and actual audited exception blocking."""

import unittest
from decimal import Decimal

from src.hs300_execution import execution_bands
from src.audit_trading import rounded_limits


class ExecutionRuleTests(unittest.TestCase):
    def test_star_risk_warning_still_uses_twenty_percent_band(self):
        self.assertEqual(execution_bands('sh.688001', '2022-01-05', 1), Decimal('.20'))
        self.assertEqual(execution_bands('sh.600000', '2022-01-05', 1), Decimal('.05'))
        self.assertEqual(execution_bands('sz.300001', '2022-01-05', 1), Decimal('.20'))

    def test_ex_rights_reference_uses_cent_tick_rounding(self):
        upper, lower = rounded_limits('10.05', Decimal('.10'))
        self.assertEqual(upper, 11.06)
        self.assertEqual(lower, 9.05)


if __name__ == '__main__':
    unittest.main()
