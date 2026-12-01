"""Financial evaluation controls: daily cross-sections and signal-time eligibility."""

import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import ActiveSignalFilter
from src.evaluate import evaluate
from src.compare_models import paired_block_interval, static_dataset
from qlib.data.dataset.handler import DataHandlerLP
from src.audit_trading import daily_price_band, rounded_limits, source_frame
from src.backtest import RankedSignal, future_calendar, nav_metrics, position_outputs
from qlib.backtest.position import Position
from src.neutralize import project_day
from src.robustness import market_states, rank_contributions, safe_signal_days, state_block_interval
from src.final_test import check_prefix, quarterly_segments


class ProtocolTests(unittest.TestCase):
    def test_final_audit_reuses_local_tables_without_api_parser(self):
        table = pd.DataFrame({'code': ['sh.600000'], 'preclose': ['10.00']})
        with tempfile.TemporaryDirectory() as directory:
            query = Mock(return_value=table)
            with patch('src.audit_trading.collect', side_effect=AssertionError('Already a table')):
                first = source_frame(Path(directory), 'reference.csv', query)
                cached = source_frame(Path(directory), 'reference.csv', query)
            pd.testing.assert_frame_equal(first, table)
            pd.testing.assert_frame_equal(cached, table)
            query.assert_called_once_with()
            self.assertIsNot(first, table)

    def test_audit_api_cache_is_written_only_after_complete_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.csv'
            result = object()
            with patch('src.audit_trading.collect', side_effect=RuntimeError('Incomplete response')):
                with self.assertRaises(RuntimeError):
                    source_frame(Path(directory), path.name, lambda: result)
            self.assertFalse(path.exists())
            table = pd.DataFrame({'code': ['sh.600000']})
            with patch('src.audit_trading.collect', return_value=table) as parser:
                actual = source_frame(Path(directory), path.name, lambda: result)
            parser.assert_called_once_with(result)
            pd.testing.assert_frame_equal(actual, table)

    def test_final_extension_preserves_history_and_rejects_revisions(self):
        old = pd.DataFrame({'date': ['2023-12-28', '2023-12-29'],
                            'code': ['sh.600000'] * 2, 'close': [10., 11.]})
        new = pd.concat([old, pd.DataFrame({'date': ['2024-01-02'],
                            'code': ['sh.600000'], 'close': [12.]})], ignore_index=True)
        check_prefix(old, new, '2023-12-29')
        for column, value in [('close', 10.1), ('code', 'sh.600001'), ('date', '2023-12-27')]:
            revised = new.copy()
            revised.loc[0, column] = value
            with self.assertRaises(ValueError):
                check_prefix(old, revised, '2023-12-29')
        with self.assertRaises(ValueError):
            check_prefix(old, new.drop(index=0), '2023-12-29')

    def test_final_windows_use_only_history_before_prediction_quarter(self):
        args = (pd.Period('2024Q1'), pd.Timestamp('2024-01-01'),
                pd.Timestamp('2025-12-29'), '2018-01-02')
        rolling = quarterly_segments('rolling', *args)
        expanding = quarterly_segments('expanding', *args)
        self.assertEqual(rolling, {'train': ('2020-07-01', '2023-07-01'),
                                  'valid': ('2023-07-01', '2024-01-01'),
                                  'test': ('2024-01-01', '2024-04-01')})
        self.assertEqual(expanding['train'], ('2018-01-02', '2023-07-01'))
        last = quarterly_segments('rolling', pd.Period('2025Q4'), *args[1:])
        self.assertEqual(last['test'], ('2025-10-01', '2025-12-30'))

    def test_all_cash_backtest_saves_readable_empty_holdings(self):
        day = pd.Timestamp('2023-12-29')
        index = pd.MultiIndex.from_tuples([(day, 'A')], names=['datetime', 'instrument'])
        quotes = pd.DataFrame({'close': [10.], 'float_cap_proxy': [100.]}, index=index)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = position_outputs({day: Position(cash=1000)}, quotes,
                                      pd.Series(dtype=object), root)
            holdings = pd.read_csv(root / 'positions.csv')
            risk = pd.read_csv(root / 'risk_exposures.csv')
        self.assertTrue(holdings.empty)
        self.assertIn('instrument', holdings)
        self.assertEqual(report['mean_cash_weight'], 1)
        self.assertEqual(report['terminal_unresolved_holdings'], [])
        self.assertEqual(risk['cash_weight'].iloc[0], 1)

    def test_daily_correlations_are_not_pooled_correlations(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(['2020-01-02', '2020-01-03']), ['A', 'B', 'C']],
            names=['datetime', 'instrument'],
        )
        # Positive relation each day, negative if dates are incorrectly pooled.
        scores = pd.DataFrame({'score': [1, 2, 3, 101, 102, 103],
                               'label': [101, 102, 103, 1, 2, 3]}, index=index)
        self.assertLess(scores['score'].corr(scores['label']), 0)
        with tempfile.TemporaryDirectory() as directory:
            report = evaluate(scores, Path(directory))
        self.assertAlmostEqual(report['ic']['mean'], 1)
        self.assertAlmostEqual(report['rank_ic']['mean'], 1)
        self.assertEqual(report['evaluated_pairs'], 6)

    def test_unavailable_future_return_is_not_zero_return(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(['2020-01-02']), ['A', 'B', 'C', 'D']],
            names=['datetime', 'instrument'],
        )
        scores = pd.DataFrame({'score': [1, 2, 3, 1000], 'label': [1, 2, 3, np.nan]}, index=index)
        with tempfile.TemporaryDirectory() as directory:
            report = evaluate(scores, Path(directory))
        self.assertEqual(report['evaluated_pairs'], 3)
        self.assertAlmostEqual(report['ic']['mean'], 1)

    def test_signal_filter_does_not_require_future_label(self):
        frame = pd.DataFrame({('feature', 'OPEN0'): [1.0, np.nan, 0.9],
                              ('label', 'LABEL0'): [np.nan, 0.1, 0.2]})
        filtered = ActiveSignalFilter()(frame)
        self.assertEqual(list(filtered.index), [0, 2])
        self.assertTrue(pd.isna(filtered.loc[0, ('label', 'LABEL0')]))

    def test_static_dataset_filters_training_targets_but_keeps_inference_rows(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(['2020-01-02', '2020-01-03']), ['A', 'B']],
            names=['datetime', 'instrument'])
        features = pd.DataFrame({'x': [1., 2., 3., 4.]}, index=index)
        labels = pd.Series([0.1, np.nan, 0.2, np.nan], index=index)
        dataset = static_dataset(features, labels, {'train': ('2020-01-02', '2020-01-02'),
                                                  'test': ('2020-01-03', '2020-01-03')})
        learned = dataset.prepare('train', col_set=['feature', 'label'], data_key=DataHandlerLP.DK_L)
        inferred = dataset.prepare('test', col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
        self.assertEqual(len(learned), 1)
        self.assertFalse(learned['label'].isna().any().any())
        self.assertEqual(len(inferred), 2)
        self.assertEqual(inferred['label'].isna().sum().iloc[0], 1)

    def test_identical_models_have_zero_paired_interval(self):
        report = paired_block_interval(np.zeros(60), 20, 100, 0.95, 42)
        self.assertEqual(report['mean_difference'], 0)
        self.assertEqual(report['lower'], 0)
        self.assertEqual(report['upper'], 0)

    def test_constant_prediction_day_is_reported_not_filled_with_zero(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(['2020-01-02', '2020-01-03']), ['A', 'B', 'C']],
            names=['datetime', 'instrument'])
        scores = pd.DataFrame({'score': [0.1, 0.1, 0.1, 1, 2, 3],
                               'label': [1, 2, 3, 1, 2, 3]}, index=index)
        with tempfile.TemporaryDirectory() as directory:
            report = evaluate(scores, Path(directory))
            rank_contributions(scores, Path(directory))
            contributions = pd.read_csv(Path(directory) / 'stock_rank_contributions.csv')
            self.assertAlmostEqual(contributions['mean_daily_rank_ic_contribution'].sum(), 1)
        self.assertEqual(report['evaluation_dates'], 2)
        self.assertEqual(report['constant_prediction_dates'], 1)
        self.assertEqual(report['undefined_rank_ic_dates'], 1)
        self.assertEqual(report['undefined_ic_dates'], 1)
        self.assertEqual(report['rank_ic']['days'], 1)
        self.assertAlmostEqual(report['rank_ic']['mean'], 1)

    def test_full_length_circular_blocks_preserve_mean(self):
        # Every full circular block contains every observed day exactly once.
        values = np.arange(20, dtype=float)
        report = paired_block_interval(values, 20, 100, 0.95, 42)
        self.assertAlmostEqual(report['lower'], values.mean())
        self.assertAlmostEqual(report['upper'], values.mean())

    def test_block_interval_rejects_unpaired_missing_values(self):
        with self.assertRaises(ValueError):
            paired_block_interval(np.array([0.0] * 39 + [np.nan]), 20, 100, 0.95, 42)

    def test_purge_uses_trading_days_and_strict_label_boundary(self):
        calendar = pd.bdate_range('2020-01-01', periods=15)
        stop = calendar[10]
        safe = safe_signal_days(calendar, str(calendar[0].date()), str(stop.date()), horizon=5)
        self.assertEqual(list(safe), list(calendar[:5]))
        # Signal index 5 is excluded: its fifth forward price is exactly stop.
        self.assertNotIn(calendar[5], safe)

    def test_market_state_does_not_use_signal_day_or_future_prices(self):
        calendar = pd.bdate_range('2020-01-01', periods=40)
        close = pd.Series(np.exp(np.arange(40) * 0.01 + np.sin(np.arange(40)) * 0.003), index=calendar)
        changed = close.copy()
        changed.iloc[30:] *= 1.5
        first, first_threshold = market_states(close, str(calendar[0].date()), str(calendar[25].date()))
        second, second_threshold = market_states(changed, str(calendar[0].date()), str(calendar[25].date()))
        self.assertEqual(first_threshold, second_threshold)
        pd.testing.assert_frame_equal(first[['lagged_volatility', 'state']].iloc[:31],
                                      second[['lagged_volatility', 'state']].iloc[:31])
        self.assertNotEqual(first['lagged_volatility'].iloc[31], second['lagged_volatility'].iloc[31])

    def test_state_resampling_preserves_value_state_pairing(self):
        high = np.tile([False, True], 30)
        values = np.where(high, 0.2, -0.1)
        interval = state_block_interval(values, high, 10, 100, 0.95, 42)
        self.assertAlmostEqual(interval['mean_difference'], 0.3)
        self.assertAlmostEqual(interval['lower'], 0.3)
        self.assertAlmostEqual(interval['upper'], 0.3)

    def test_limit_price_rounding_catches_less_than_ten_percent_limit(self):
        # 11.04 / 10.04 - 1 is below 10%, but 11.04 is the rounded upper limit.
        band = daily_price_band('sh.600000', '2022-01-04', 0)
        self.assertEqual(rounded_limits('10.04', band), (11.04, 9.04))
        self.assertLess(11.04 / 10.04 - 1, 0.10)
        self.assertEqual(rounded_limits('1.05', band)[0], 1.16)

    def test_chinext_risk_warning_rule_is_date_and_board_dependent(self):
        self.assertEqual(str(daily_price_band('sz.300070', '2020-08-21', 1)), '0.05')
        self.assertEqual(str(daily_price_band('sz.300070', '2020-08-24', 1)), '0.20')
        self.assertEqual(str(daily_price_band('sz.000826', '2023-01-04', 1)), '0.05')
        with self.assertRaises(ValueError):
            daily_price_band('sz.000826', '2026-07-06', 1)

    def test_execution_signal_has_deterministic_ties_and_no_constant_day_orders(self):
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(['2022-01-04', '2022-01-05']), ['A', 'B', 'C']],
            names=['datetime', 'instrument'])
        signal = RankedSignal(pd.Series([0.1, 0.1, 0.2, 0.1, 0.1, 0.1], index=index))
        ranked = signal.get_signal(pd.Timestamp('2022-01-04'), pd.Timestamp('2022-01-04 23:59:59'))
        self.assertEqual(ranked.to_dict(), {'A': 2.0, 'B': 1.0, 'C': 3.0})
        self.assertIsNone(signal.get_signal(pd.Timestamp('2022-01-05'), pd.Timestamp('2022-01-05 23:59:59')))
        self.assertIsNone(signal.get_signal(pd.Timestamp('2022-01-06'), pd.Timestamp('2022-01-06 23:59:59')))
        self.assertEqual(signal.trace[0]['source_date'], '2022-01-04')

    def test_drawdown_includes_initial_capital_and_cagr_compounds(self):
        report = nav_metrics(pd.Series([-0.1, 0.1]), annualization=2)
        self.assertAlmostEqual(report['total_return'], -0.01)
        self.assertAlmostEqual(report['cagr'], -0.01)
        self.assertAlmostEqual(report['max_drawdown'], -0.1)

    def test_future_boundary_handles_new_year_holiday_without_extending_quote_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider, audit = root / 'provider', root / 'audit'
            (provider / 'calendars').mkdir(parents=True)
            (audit / 'raw').mkdir(parents=True)
            original = '2023-12-28\n2023-12-29\n'
            (provider / 'calendars/day.txt').write_text(original)
            pd.DataFrame({'calendar_date': ['2023-12-30', '2023-12-31', '2024-01-01', '2024-01-02'],
                          'is_trading_day': [0, 0, 0, 1]}).to_csv(audit / 'raw/future_calendar.csv', index=False)
            metadata = future_calendar(provider, audit)
            self.assertEqual(metadata['next_boundary'], '2024-01-02')
            self.assertFalse(metadata['financial_quotes_added'])
            self.assertEqual((provider / 'calendars/day.txt').read_text(), original)
            self.assertEqual((provider / 'calendars/day_future.txt').read_text(), original + '2024-01-02\n')

    def test_industry_size_projection_recovers_orthogonal_signal_component(self):
        size = np.arange(8, dtype=float)
        industry = ['A'] * 4 + ['B'] * 4
        independent = np.tile([1., -1., -1., 1.], 2)
        score = 2 * size + np.r_[np.zeros(4), np.full(4, 10)] + independent
        frame = pd.DataFrame({'score': score, 'industry': industry, 'log_size': size})
        residual, audit = project_day(frame, 'industry_size')
        np.testing.assert_allclose(residual, independent, atol=1e-12)
        self.assertEqual(audit['residual_dof'], 5)
        self.assertLess(audit['orthogonality_error'], 1e-12)

    def test_projection_does_not_filter_or_fit_using_unknown_future_labels(self):
        frame = pd.DataFrame({'score': [1., 2., 4., 3., 5., 8.],
                              'industry': ['A', 'A', 'A', 'B', 'B', 'B'],
                              'log_size': [1., 2., 3., 1., 2., 3.],
                              'label': [np.nan, 0.1, 0.2, 0.3, np.nan, 0.1]})
        first, audit = project_day(frame, 'industry_size')
        changed = frame.assign(label=[100., np.nan, -100., np.nan, 200., np.inf])
        second, _ = project_day(changed, 'industry_size')
        pd.testing.assert_series_equal(first, second, check_exact=True)
        self.assertEqual(audit['rows'], 6)
        self.assertTrue(first.notna().all())

    def test_exposure_only_signal_has_exact_zero_residual_without_noise_ranks(self):
        size = np.arange(8, dtype=float)
        frame = pd.DataFrame({'score': 2 * size + np.r_[np.zeros(4), np.full(4, 10)],
                              'industry': ['A'] * 4 + ['B'] * 4, 'log_size': size})
        residual, _ = project_day(frame, 'industry_size')
        self.assertTrue(residual.eq(0).all())

    def test_terminal_holding_with_entirely_absent_quote_is_flagged(self):
        day = pd.Timestamp('2023-12-29')
        position = Position(cash=0, position_dict={'A': {'amount': 1., 'price': 10.}})
        position.update_weight_all()
        index = pd.MultiIndex.from_tuples([(day, 'B')], names=['datetime', 'instrument'])
        quotes = pd.DataFrame({'close': [20.], 'float_cap_proxy': [100.]}, index=index)
        with tempfile.TemporaryDirectory() as directory:
            report = position_outputs({day: position}, quotes, pd.Series({'A': 'sector'}), Path(directory))
        self.assertEqual(len(report['terminal_unresolved_holdings']), 1)
        self.assertEqual(report['terminal_unresolved_holdings'][0]['instrument'], 'A')
        self.assertAlmostEqual(report['terminal_unresolved_holdings'][0]['weight'], 1)


if __name__ == '__main__':
    unittest.main()
