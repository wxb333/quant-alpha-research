"""Boundary and audited corporate-event isolation invariants."""

import unittest

import pandas as pd

from src.hs300_baseline import boundary_audit
from src.hs300_features import EventQuarantine, quarantine_windows


class ProtocolTests(unittest.TestCase):
    def test_label_cannot_cross_segment_boundary(self):
        calendar = pd.bdate_range('2020-01-01', periods=30)
        segments = {'train': ['2020-01-01', '2020-01-08'],
                    'valid': ['2020-01-09', '2020-01-15'],
                    'test': ['2020-01-20', '2020-01-24']}
        with self.assertRaisesRegex(ValueError, 'Overlapping label'):
            boundary_audit(segments, calendar)

    def test_quarantine_covers_label_and_feature_windows_only_for_named_stock(self):
        calendar = pd.bdate_range('2019-01-01', periods=100)
        windows = quarantine_windows(calendar, {'events': {'SZ002466': str(calendar[10].date())},
                                               'before_sessions': 2,
                                               'after_sessions_including_event': 60})
        index = pd.MultiIndex.from_product([calendar, ['SZ002466', 'SH600000']],
                                           names=['datetime', 'instrument'])
        frame = pd.DataFrame({'value': 1.0}, index=index)
        processor = EventQuarantine(windows)
        kept = processor(frame)
        self.assertEqual(processor.removed, 62)
        self.assertEqual(len(kept.xs('SH600000', level='instrument')), 100)
        self.assertIn((calendar[7], 'SZ002466'), kept.index)
        self.assertNotIn((calendar[8], 'SZ002466'), kept.index)
        self.assertNotIn((calendar[69], 'SZ002466'), kept.index)
        self.assertIn((calendar[70], 'SZ002466'), kept.index)
        self.assertEqual(len(frame), 200)  # Original input is not mutated.


if __name__ == '__main__':
    unittest.main()
