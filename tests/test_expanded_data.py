"""Boundary and cache-integrity checks for the expanded acquisition."""
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import pandas as pd

from src.prepare_expanded_data import BACK_FIELDS, cache, membership_intervals, prepare_stock, resolve_alias_raw, resolve_backward_modes, resolve_front_adjustment, resolve_legacy_backward, resolve_minute_amount, save_json, sha256, validate_snapshot


class ExpandedDataTests(unittest.TestCase):
    def test_front_repair_preserves_split_returns_and_rejects_wrong_path(self):
        raw = pd.DataFrame({'date': ['2020-01-02', '2020-01-03', '2020-01-06'],
            'code': ['sh.600372']*3, 'close': ['10', '5', '5.5'], 'preclose': ['10', '5', '5'],
            'volume': ['100']*3, 'tradestatus': ['1']*3})
        back = raw[['date', 'code', 'close']].assign(adjustflag='1')
        front = back.assign(close=['0.5', '0.5', '0.55'], adjustflag='2')
        result = resolve_front_adjustment(raw, back, front)
        self.assertEqual(result.close.tolist(), ['0.5', '0.5', '0.55'])
        self.assertEqual(back.close.tolist(), ['10', '5', '5.5'])
        with self.assertRaisesRegex(ValueError, 'discrepancies'):
            resolve_front_adjustment(raw, back, front.assign(close=['0.5', '0.6', '0.55']))

    def test_daily_amount_repair_requires_complete_intraday_times_and_volume(self):
        times = pd.date_range('2020-07-21 09:35', '2020-07-21 11:30', freq='5min').append(
            pd.date_range('2020-07-21 13:05', '2020-07-21 15:00', freq='5min'))
        minute = pd.DataFrame({'date': ['2020-07-21']*48, 'code': ['sz.300850']*48,
            'time': times.strftime('%Y%m%d%H%M%S')+'000', 'open': ['50.16']*48,
            'high': ['50.16']*48, 'low': ['50.16']*48, 'close': ['50.16']*48,
            'volume': ['1']*48, 'amount': ['50.16']*48})
        raw = minute.iloc[:1].drop(columns='time').assign(volume='48', amount='2000')
        result = resolve_minute_amount(raw, minute)
        self.assertAlmostEqual(float(result.amount.iloc[0]), 48*50.16)
        self.assertEqual(raw.amount.iloc[0], '2000')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            resolve_minute_amount(raw, minute.iloc[:-1])
        with self.assertRaisesRegex(ValueError, 'conflict'):
            resolve_minute_amount(raw.assign(volume='49'), minute)

    def test_predecessor_prices_require_exact_dates_and_raw_close_agreement(self):
        raw = pd.DataFrame({'date': ['2018-12-25', '2018-12-26'],
                            'code': ['sz.001914']*2, 'close': ['10', '11']})
        back = raw.assign(adjustflag=['3', '1'])
        back.loc[1, 'close'] = '33'
        old_raw = raw.iloc[:1].assign(code='sz.000022', adjustflag='3')
        old_back = old_raw.assign(close='30', adjustflag='1')
        result = resolve_legacy_backward(raw, back, old_raw, old_back, 'sz.000022', '2018-12-26')
        self.assertEqual(result.close.tolist(), ['30', '33'])
        self.assertEqual(back.close.tolist(), ['10', '33'])
        with self.assertRaisesRegex(ValueError, 'Predecessor'):
            resolve_legacy_backward(raw, back, old_raw.assign(close='9'), old_back,
                                    'sz.000022', '2018-12-26')
        with self.assertRaisesRegex(ValueError, 'Predecessor'):
            resolve_legacy_backward(raw, back, old_raw.iloc[:0], old_back,
                                    'sz.000022', '2018-12-26')

    def test_inspected_alias_revision_uses_current_raw_return_chain(self):
        raw = pd.DataFrame({'date': ['2017-10-24', '2018-12-25', '2018-12-26'],
            'code': ['sz.001872']*3, 'close': ['26.5000', '10', '11'],
            'preclose': ['26', '26.50', '10']})
        back = raw[['date', 'code', 'close']].assign(adjustflag=['3', '3', '1'])
        back.loc[2, 'close'] = '33'
        old_raw = raw.iloc[:2][['date', 'code', 'close']].assign(code='sz.000022', adjustflag='3')
        old_raw.loc[0, 'close'] = '26.5000'
        old_back = old_raw.assign(close=['79.5', '30'], adjustflag='1')
        result = resolve_legacy_backward(raw, back, old_raw, old_back, 'sz.000022', '2018-12-26')
        self.assertAlmostEqual(float(result.close.iloc[0]), 79.50)
        self.assertAlmostEqual(float(result.close.iloc[1]), 30)
        with self.assertRaisesRegex(ValueError, 'revision differs'):
            resolve_legacy_backward(raw, back, old_raw.assign(close=['26.51', '10']), old_back,
                                    'sz.000022', '2018-12-26')

    def test_audited_alias_bar_uses_complete_predecessor_record_without_mutating_source(self):
        raw = pd.DataFrame({'date': ['2017-10-24'], 'code': ['sz.001872'],
                            'close': ['26.4800'], 'volume': ['5634050'], 'adjustflag': ['3']})
        old = raw.assign(code='sz.000022', close='26.5000', volume='5788950')
        result = resolve_alias_raw(raw, old)
        self.assertEqual(result.close.iloc[0], '26.5000')
        self.assertEqual(result.volume.iloc[0], '5788950')
        self.assertEqual(result.code.iloc[0], 'sz.001872')
        self.assertEqual(raw.close.iloc[0], '26.4800')
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            resolve_alias_raw(raw, old.assign(date='2017-10-25'))

    def test_mixed_modes_require_independent_unit_factor_and_equal_price(self):
        raw = pd.DataFrame({'date': ['2022-01-14', '2022-01-19', '2022-06-01'],
                            'code': ['sh.688220']*3, 'close': ['109', '110', '55']})
        back = raw.copy()
        back['adjustflag'] = ['3', '1', '1']
        back.loc[2, 'close'] = '110'
        factors = pd.DataFrame({'code': ['sh.688220']*2,
            'dividOperateDate': ['2022-01-19', '2022-06-01'],
            'backAdjustFactor': ['1', '2']})
        resolved = resolve_backward_modes(raw, back, factors, '2022-01-14')
        self.assertTrue(resolved.adjustflag.eq('1').all())
        self.assertEqual(back.adjustflag.iloc[0], '3')  # source is immutable
        wrong = back.copy()
        wrong.loc[0, 'close'] = '108'
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            resolve_backward_modes(raw, wrong, factors, '2022-01-14')
        wrong = back.copy()
        wrong.loc[2, 'adjustflag'] = '3'
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            resolve_backward_modes(raw, wrong, factors, '2022-01-14')
        with self.assertRaisesRegex(ValueError, 'unit anchor'):
            resolve_backward_modes(raw, back, factors.iloc[1:])
        with self.assertRaisesRegex(ValueError, 'verified IPO'):
            resolve_backward_modes(raw, back, factors)

    def test_renamed_code_scale_reset_preserves_split_and_boundary_returns(self):
        raw = pd.DataFrame({'date': ['2025-02-13', '2025-02-14', '2025-02-17', '2025-02-18'],
            'code': ['sz.302132']*4, 'close': ['10', '5', '5.5', '6'], 'preclose': ['10', '5', '5', '5.5']})
        back = raw[['date', 'code', 'close']].assign(adjustflag=['3', '3', '1', '1'])
        back.loc[3, 'close'] = '72'
        old_raw = raw.iloc[:2][['date', 'code', 'close']].assign(code='sz.300114', adjustflag='3')
        old_back = old_raw.assign(close=['60', '60'], adjustflag='1')
        result = resolve_legacy_backward(raw, back, old_raw, old_back, 'sz.300114', '2025-02-17')
        self.assertAlmostEqual(float(result.close.iloc[1])/float(result.close.iloc[0]), 1)
        self.assertAlmostEqual(float(result.close.iloc[2])/float(result.close.iloc[1]), 1.1)

    def test_minimal_backward_response_preserves_all_converted_fields_through_split(self):
        code = 'sh.600000'
        days = pd.Index(['2020-01-02', '2020-01-03', '2020-01-06'])
        prices = ['10', '5', '5.5']
        raw = pd.DataFrame({'date': days, 'code': [code]*3,
            'open': prices, 'high': prices, 'low': prices, 'close': prices,
            'volume': ['100', '200', '200'], 'amount': ['1000', '1000', '1100'],
            'adjustflag': ['3']*3, 'tradestatus': ['1']*3, 'isST': ['0']*3})
        back = raw.copy()
        back['adjustflag'] = '1'
        back['close'] = ['10', '10', '11']
        config = {'fields': ','.join(raw.columns), 'start': days[0], 'end': days[-1]}
        outputs = []
        with tempfile.TemporaryDirectory() as folder:
            for name, view in [('full', back), ('minimal', back[BACK_FIELDS.split(',')])]:
                destination = Path(folder)/name
                (destination/'raw').mkdir(parents=True)
                (destination/'csv').mkdir()
                for mode, frame in [('raw', raw), ('back', view)]:
                    path = destination/'raw'/f'{code}_{mode}.csv'
                    frame.to_csv(path, index=False)
                    save_json(path.with_suffix('.sha256.json'), {'sha256': sha256(path)})
                prepare_stock(code, destination, config, days)
                outputs.append(pd.read_csv(destination/'csv/sh600000.csv'))
        pd.testing.assert_frame_equal(outputs[0], outputs[1])
        self.assertAlmostEqual(outputs[1]['close'].iloc[1], outputs[1]['close'].iloc[0])
        self.assertAlmostEqual(outputs[1]['volume'].iloc[1], outputs[1]['volume'].iloc[0])

    def test_lost_login_is_reconnected(self):
        with tempfile.TemporaryDirectory() as folder:
            expected = pd.DataFrame({'code': ['sh.600000']})
            with patch('src.prepare_expanded_data.collect', side_effect=[
                    RuntimeError('BaoStock 10001001: not logged in'), expected]), \
                    patch('src.prepare_expanded_data.bs.logout'), \
                    patch('src.prepare_expanded_data.connect') as reconnect, \
                    patch('src.prepare_expanded_data.time.sleep'):
                cache(Path(folder)/'bars.csv', lambda: None)
                reconnect.assert_called_once()

    def test_count_difference_is_visible_and_does_not_synthesize_a_member(self):
        frame = pd.DataFrame({'code': [f'sh.{600000+i}' for i in range(499)],
                              'code_name': ['example']*499, 'updateDate': ['2019-01-07']*499})
        audit = validate_snapshot(frame, 'zz500', '2019-01-07', 500)
        self.assertFalse(audit['count_matches_target'])
        self.assertEqual(audit['observed_count'], 499)
        self.assertEqual(len(frame), 499)
        with self.assertRaisesRegex(ValueError, 'Severely incomplete'):
            validate_snapshot(frame.iloc[:1], 'zz500', '2019-01-07', 500)
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            validate_snapshot(pd.concat([frame, frame]), 'zz500', '2019-01-07', 500)

    def test_transient_network_failure_reconnects_without_caching_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bars.csv'
            expected = pd.DataFrame({'code': ['sh.600000']})
            with patch('src.prepare_expanded_data.collect', side_effect=[
                    RuntimeError('BaoStock 10002007: receive failure'), expected]), \
                    patch('src.prepare_expanded_data.bs.logout'), \
                    patch('src.prepare_expanded_data.bs.login', return_value=SimpleNamespace(error_code='0')), \
                    patch('src.prepare_expanded_data.time.sleep'):
                pd.testing.assert_frame_equal(cache(path, lambda: None), expected)
            self.assertEqual(pd.read_csv(path).code.iloc[0], 'sh.600000')

    def test_membership_waits_until_following_trade_day(self):
        snapshots = pd.DataFrame([
            {'index': 'hs300', 'code': 'sh.600000', 'query_date': '2024-01-01'},
            {'index': 'hs300', 'code': 'sh.600001', 'query_date': '2024-01-08'},
        ])
        days = pd.Index(['2024-01-02', '2024-01-03', '2024-01-08', '2024-01-09'])
        intervals = membership_intervals(snapshots, days)
        self.assertEqual(intervals[['start', 'end']].values.tolist(),
                         [['2024-01-02', '2024-01-08'], ['2024-01-09', '2024-01-09']])
        self.assertNotIn('sh.600001', intervals.loc[intervals.start <= '2024-01-08', 'code'].tolist())

    def test_last_snapshot_without_next_day_creates_no_early_membership(self):
        snapshots = pd.DataFrame([{'index': 'zz500', 'code': 'sz.000001', 'query_date': '2024-01-03'}])
        self.assertTrue(membership_intervals(snapshots, pd.Index(['2024-01-02', '2024-01-03'])).empty)

    def test_tampered_cache_is_rejected_before_query(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bars.csv'
            path.write_text('code\nsh.600000\n', encoding='utf-8')
            save_json(path.with_suffix('.sha256.json'), {'sha256': sha256(path)})
            self.assertEqual(cache(path, None).code.iloc[0], 'sh.600000')
            path.write_text('code\nsh.600001\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'altered cache'):
                cache(path, None)


if __name__ == '__main__':
    unittest.main()
