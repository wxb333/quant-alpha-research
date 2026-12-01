"""Run the frozen development protocol with Qlib execution, fees and position records."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.backtest import backtest as qlib_backtest
from qlib.backtest.signal import Signal, SignalWCache
from qlib.constant import REG_CN
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy

from src.dataset import ROOT


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def latest(path: str) -> Path:
    return Path(json.loads((ROOT / path / 'latest.json').read_text())['directory'])


class RankedSignal(Signal):
    """Official cached signals with explicit constant-day and deterministic tie rules."""

    def __init__(self, scores: pd.Series):
        self.scores = scores.sort_index()
        self.cache = SignalWCache(self.scores)
        self.trace = []

    def get_signal(self, start_time: pd.Timestamp, end_time: pd.Timestamp):
        score = self.cache.get_signal(start_time, end_time)
        usable = score is not None and len(score) > 0
        if usable:
            score = score.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
            usable = score.nunique() > 1
        dates = self.scores.index.get_level_values('datetime')
        matched = dates[(dates >= start_time) & (dates <= end_time)]
        self.trace.append({'query_start': str(start_time), 'query_end': str(end_time),
                           'source_date': None if len(matched) == 0 else str(matched.max().date()),
                           'stocks': 0 if score is None else len(score),
                           'orders_enabled': bool(usable)})
        if not usable:
            return None
        # Codes sorted first, stable descending score order; lower code wins a tie.
        order = score.sort_values(ascending=False, kind='mergesort').index
        return pd.Series(np.arange(len(order), 0, -1, dtype=float), index=order).reindex(score.index)


class RecordedTopk(TopkDropoutStrategy):
    """Record the public post-execution hook; order generation stays in Qlib."""

    def __init__(self, **kwargs):
        self.executions = []
        super().__init__(**kwargs)

    def post_exe_step(self, execute_result):
        super().post_exe_step(execute_result)
        for order, value, cost, price in execute_result or []:
            self.executions.append({'datetime': pd.Timestamp(order.start_time).normalize(),
                                    'instrument': order.stock_id, 'direction': int(order.direction),
                                    'requested_adjusted_shares': float(order.amount),
                                    'filled_adjusted_shares': float(order.deal_amount),
                                    'factor': None if order.factor is None else float(order.factor),
                                    'value': float(value), 'cost': float(cost), 'price': float(price)})


def nav_metrics(returns: pd.Series, annualization: int = 252) -> dict:
    """Reuse Qlib risk statistics; include initial capital in geometric drawdown."""
    if returns.empty or not np.isfinite(returns).all() or returns.le(-1).any():
        raise ValueError('Need finite portfolio returns strictly above -100%')
    statistics = risk_analysis(returns, N=annualization, freq=None, mode='product')['risk']
    wealth = (1 + returns).cumprod().to_numpy()
    running_peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return {'days': len(returns), 'total_return': float(wealth[-1] - 1),
            'cagr': float(statistics['annualized_return']),
            'annualized_log_volatility': float(np.log1p(returns).std(ddof=1) * np.sqrt(annualization)),
            'max_drawdown': float(np.min(wealth / running_peak - 1))}


def future_calendar(provider: Path, audit: Path) -> dict:
    """Provide Qlib's next interval boundary from a verified vendor calendar only.

    The regular quote calendar and all financial features remain unchanged.
    Older audited snapshots can reuse calendars saved by the source connectivity check.
    """
    calendar = pd.DatetimeIndex(pd.read_csv(provider / 'calendars/day.txt', header=None)[0])
    candidates = [audit / 'raw/future_calendar.csv'] + sorted((ROOT / 'data/source_check').glob('*/calendar.csv'))
    choices = []
    for path in candidates:
        if not path.exists():
            continue
        frame = pd.read_csv(path, parse_dates=['calendar_date'])
        if frame['calendar_date'].duplicated().any():
            raise ValueError('Duplicate future calendar dates')
        subsequent = frame.loc[frame['calendar_date'].gt(calendar[-1]) & frame['is_trading_day'].eq(1), 'calendar_date']
        if subsequent.empty:
            continue
        boundary = subsequent.min()
        gap = pd.date_range(calendar[-1] + pd.Timedelta(days=1), boundary).difference(frame['calendar_date'])
        if any(day.weekday() < 5 for day in gap):
            continue
        choices.append((boundary, path))
    if not choices:
        raise FileNotFoundError('Need a verified future trade calendar; a fresh src.audit_trading run downloads the boundary calendar')
    boundary, source = min(choices, key=lambda item: item[0])
    target = provider / 'calendars/day_future.txt'
    values = calendar.append(pd.DatetimeIndex([boundary])).strftime('%Y-%m-%d')
    if target.exists():
        existing = pd.read_csv(target, header=None)[0].tolist()
        if existing != values.tolist():
            raise ValueError('Existing future calendar differs from verified source')
    else:
        target.write_text('\n'.join(values) + '\n', encoding='utf-8')
    return {'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'next_boundary': str(boundary.date()), 'financial_quotes_added': False}


def trading_provider(audit: Path, exception_review: Path = None) -> Path:
    """Convert audited derived CSV using the unmodified pinned official script."""
    summary = json.loads((audit / 'summary.json').read_text())
    review_hash = None
    if exception_review is not None:
        review_hash = hashlib.sha256(exception_review.read_bytes()).hexdigest()
        review = json.loads(exception_review.read_text())
        if (not review.get('passed') or not review.get('all_exceptions_blocked') or
                review['audit_summary_sha256'] != hashlib.sha256((audit / 'summary.json').read_bytes()).hexdigest()):
            raise ValueError('Execution exception review does not match audited inputs')
    if not summary['execution_bands_ready'] and exception_review is None:
        raise ValueError('Execution-reference exceptions require review before backtesting')
    for folder, key in [('raw', 'raw_sha256'), ('csv', 'derived_sha256')]:
        for name, digest in summary[key].items():
            if hashlib.sha256((audit / folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Audited input changed: {name}')
    provenance = json.loads((ROOT / 'third_party/qlib/provenance.json').read_text())
    script = ROOT / 'third_party/qlib/dump_bin.py'
    if hashlib.sha256(script.read_bytes()).hexdigest() != provenance['dump_bin.py']['sha256']:
        raise ValueError('Official converter differs from pinned provenance')
    provider, marker = audit / 'qlib', audit / 'conversion.json'
    inputs_hash = hashlib.sha256((audit / 'summary.json').read_bytes()).hexdigest()
    if marker.exists():
        conversion = json.loads(marker.read_text())
        if conversion['audit_summary_sha256'] != inputs_hash:
            raise ValueError('Converted provider uses different inputs')
        if conversion.get('exception_review_sha256') != review_hash:
            raise ValueError('Converted provider uses a different execution review')
        for name, digest in conversion['binary_sha256'].items():
            if hashlib.sha256((provider / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Converted provider changed: {name}')
        if 'calendar_padding' not in conversion:
            conversion['calendar_padding'] = future_calendar(provider, audit)
            conversion['binary_sha256']['calendars/day_future.txt'] = hashlib.sha256((provider / 'calendars/day_future.txt').read_bytes()).hexdigest()
            save_json(marker, conversion)
        return provider
    if provider.exists():
        raise FileExistsError('Incomplete conversion exists; inspect it before regenerating')
    header = pd.read_csv(next((audit / 'csv').glob('*.csv')), nrows=0).columns
    fields = [name for name in header if name not in ['date', 'symbol']]
    subprocess.run([sys.executable, str(script), 'dump_all', '--data_path', str(audit / 'csv'),
                    '--qlib_dir', str(provider), '--max_workers', '1',
                    '--include_fields', ','.join(fields)], check=True, cwd=ROOT)
    padding = future_calendar(provider, audit)
    save_json(marker, {'audit_summary_sha256': inputs_hash, 'exception_review_sha256': review_hash,
                       'converter': provenance['dump_bin.py'], 'calendar_padding': padding,
                       'fields': fields, 'binary_sha256': {
                           str(p.relative_to(provider)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(provider.rglob('*')) if p.is_file()}})
    return provider


def execution_audit(orders: pd.DataFrame, report: pd.DataFrame, quotes: pd.DataFrame,
                    signal: RankedSignal, calendar: pd.DatetimeIndex, fees: dict,
                    execution: dict, initial_cash: float) -> dict:
    """Check actual fills, units, fees, T+1, prior-day signals and cash accounting."""
    net = report['return'] - report['cost']
    expected_accounts = initial_cash * (1 + net).cumprod()
    account_error = float((report['account'] - expected_accounts).abs().max())
    if account_error > 1e-5 or report['cash'].min() < -1e-5:
        raise ValueError('Cash/account reconciliation failed')
    trace = pd.DataFrame(signal.trace)
    if len(trace) != len(report):
        raise ValueError('Signal query count differs from trading calendar')
    for day, row in zip(report.index, trace.to_dict('records')):
        previous_day = calendar[calendar.get_loc(day) - 1]
        if pd.Timestamp(row['query_start']).normalize() != previous_day:
            raise ValueError('Qlib did not query exactly the previous trading-day signal')
        if row['source_date'] is not None and pd.Timestamp(row['source_date']) != previous_day:
            raise ValueError('Signal source date differs from its allowed window')
    filled = orders.loc[orders['filled_adjusted_shares'].gt(0)].copy()
    last_buy, volume_used = {}, {}
    for row in filled.to_dict('records'):
        key = (row['datetime'], row['instrument'])
        quote = quotes.loc[key]
        if not np.isfinite(quote['close']) or quote['raw_volume'] <= 0:
            raise ValueError('Fill on a suspended or zero-volume bar')
        flag = 'limit_buy' if row['direction'] == 1 else 'limit_sell'
        if quote[flag] != 0:
            raise ValueError('Fill violated a directional price limit')
        if not np.isclose(row['price'], quote['close'], atol=1e-7, rtol=2e-6):
            raise ValueError('Unexpected execution price')
        if row['direction'] == 1:
            raw_shares = row['filled_adjusted_shares'] * row['factor']
            units = raw_shares / execution['trade_unit_shares']
            if not np.isclose(units, round(units), atol=1e-5, rtol=0):
                raise ValueError('Buy fill violated the raw-share trade unit')
            last_buy[row['instrument']] = row['datetime']
        elif last_buy.get(row['instrument'], row['datetime']) >= row['datetime']:
            raise ValueError('Sale before next trading day after purchase')
        volume_used[key] = volume_used.get(key, 0) + row['filled_adjusted_shares']
        capacity = execution['volume_participation'] * quote['volume']
        if volume_used[key] > capacity * (1 + 2e-6) + 1e-6:
            raise ValueError('Filled amount exceeds the daily volume cap')
        rate = fees['open_cost'] if row['direction'] == 1 else fees['close_cost']
        expected_fee = max(row['value'] * rate, fees['min_cost'])
        if not np.isclose(row['cost'], expected_fee, atol=1e-6, rtol=1e-8):
            raise ValueError('Execution cost differs from the frozen fee scenario')
    if not np.isclose(orders['cost'].sum(), report['total_cost'].iloc[-1], atol=1e-5):
        raise ValueError('Trade costs do not reconcile to account costs')
    inactive_dates = pd.DatetimeIndex(report.index[~trace['orders_enabled'].to_numpy()])
    if filled['datetime'].isin(inactive_dates).any():
        raise ValueError('Orders executed on a no-ranking signal day')
    return {'passed': True, 'account_reconciliation_max_cny_error': account_error,
            'filled_orders': len(filled), 'unfilled_requested_orders': int(orders['filled_adjusted_shares'].eq(0).sum()),
            'no_ranking_days_in_nav': len(inactive_dates),
            'trading_days': len(report), 'executed_cost_cny': float(orders['cost'].sum()),
            'checked': ['prior-day signal', 'directional limits', 'suspension', 'raw buy lots',
                        'daily cumulative volume cap', 'T+1 sales', 'per-order cost', 'account reconciliation']}


def position_outputs(positions: dict, quotes: pd.DataFrame, industry: pd.Series,
                     directory: Path) -> dict:
    """Save official positions and descriptive sector/size exposures, including cash."""
    records, exposures, terminal = [], [], []
    cap = quotes['float_cap_proxy'].where(quotes['float_cap_proxy'].gt(0))
    log_cap = np.log(cap)
    grouped = log_cap.groupby(level='datetime')
    size_z = (log_cap - grouped.transform('mean')) / grouped.transform('std')
    final_day = max(positions)
    for day, position in positions.items():
        value = position.calculate_value()
        cash_weight = position.get_cash() / value
        sector, weighted_size, missing_size = {}, 0.0, 0.0
        for code in sorted(position.get_stock_list()):
            weight = position.get_stock_weight(code)
            label = industry.get(code, 'Unknown')
            sector[label] = sector.get(label, 0.0) + weight
            z = size_z.get((day, code), np.nan)
            if pd.isna(z):
                missing_size += weight
            else:
                weighted_size += weight * z
            records.append({'datetime': day, 'instrument': code, 'weight': weight,
                            'adjusted_shares': position.get_stock_amount(code),
                            'adjusted_mark': position.get_stock_price(code), 'industry': label,
                            'size_z_proxy': z})
            if day == final_day and ((day, code) not in quotes.index or pd.isna(quotes.loc[(day, code), 'close'])):
                terminal.append({'instrument': code, 'weight': weight, 'reason': 'Suspended/absent final-day close; last marked value retained'})
        if not np.isclose(sum(sector.values()) + cash_weight, 1, atol=1e-9):
            raise ValueError('Industry and cash weights do not sum to one')
        exposures.append({'datetime': day, 'cash_weight': cash_weight, 'weighted_size_z_proxy': weighted_size,
                           'missing_size_weight': missing_size, 'industry_hhi': sum(v * v for v in sector.values()),
                           'max_industry_weight': max(sector.values(), default=0), **{'industry:' + k: v for k, v in sector.items()}})
    pd.DataFrame(records, columns=['datetime', 'instrument', 'weight', 'adjusted_shares',
        'adjusted_mark', 'industry', 'size_z_proxy']).to_csv(directory / 'positions.csv', index=False)
    table = pd.DataFrame(exposures).set_index('datetime')
    sector_columns = [c for c in table if c.startswith('industry:')]
    table[sector_columns] = table[sector_columns].fillna(0)
    table.to_csv(directory / 'risk_exposures.csv')
    return {'terminal_unresolved_holdings': terminal, 'mean_cash_weight': float(table['cash_weight'].mean()),
            'max_industry_weight': float(table['max_industry_weight'].max()),
            'mean_weighted_size_z_proxy': float(table['weighted_size_z_proxy'].mean()),
            'max_missing_size_weight': float(table['missing_size_weight'].max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/backtest.yaml')
    parser.add_argument('--smoke', action='store_true', help='First five execution days, static model and primary fees')
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    config = yaml.safe_load((ROOT / settings['data_config']).read_text(encoding='utf-8'))
    if pd.Timestamp(config['data']['end']) >= pd.Timestamp(config['final_holdout'][0]):
        raise ValueError('Development backtest cannot load final holdout data')
    audit, robust, comparison = latest('data/trading_audit'), latest('results/robustness'), latest('results/comparison_research')
    audit_config = json.loads((audit / 'audit_config.json').read_text())
    if audit_config['config'] != config:
        raise ValueError('Trading audit and model source differ')
    if not json.loads((robust / 'summary.json').read_text())['passed'] or (comparison / 'superseded.json').exists():
        raise ValueError('Require successful current prediction runs')
    if json.loads((comparison / 'protocol.json').read_text())['baseline'] != config:
        raise ValueError('Controlled model comparison source differs')
    if json.loads((robust / 'protocol.json').read_text())['data_config'] != config:
        raise ValueError('Robustness source differs')
    source = ROOT / config['data']['directory']
    if hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest() != audit_config['source_manifest_sha256']:
        raise ValueError('Trading reference uses a different source snapshot')
    provider = trading_provider(audit)
    qlib.init(provider_uri=str(provider), region=REG_CN, kernels=1, expression_cache=None, dataset_cache=None)
    calendar = pd.DatetimeIndex(pd.read_csv(provider / 'calendars/day.txt', header=None)[0])
    paths = {name: comparison / f'alpha158/{name}/test/predictions.parquet' if name in ['equal_weight', 'ridge']
             else robust / name / 'predictions.parquet' for name in settings['models']}
    predictions = {name: pd.read_parquet(path) for name, path in paths.items()}
    reference = predictions['static']
    for scores in predictions.values():
        if not scores.index.is_unique or not np.isfinite(scores['score']).all():
            raise ValueError('Nonfinite/duplicate prediction keys')
        pd.testing.assert_series_equal(scores['label'], reference['label'], check_exact=True)
    signal_dates = reference.index.get_level_values('datetime')
    start = calendar[calendar.get_loc(signal_dates.min()) + 1]
    end = calendar[calendar.get_loc(signal_dates.max()) + 2]
    if args.smoke:
        end = calendar[calendar.get_loc(start) + 4]
    quote_parts = []
    for path in sorted((audit / 'csv').glob('*.csv')):
        frame = pd.read_csv(path, parse_dates=['date'])
        frame = frame.set_index(['date', 'symbol'])
        frame.index.names = ['datetime', 'instrument']
        quote_parts.append(frame)
    quotes = pd.concat(quote_parts).sort_index()
    industry_frame = pd.read_csv(audit / f"industry_cohort_{settings['risk_audit']['industry_snapshot']}.csv")
    if (pd.to_datetime(industry_frame['updateDate']) > pd.Timestamp(start)).any() or industry_frame['code'].duplicated().any():
        raise ValueError('Industry metadata is future dated or ambiguous')
    industry = industry_frame.assign(symbol=industry_frame['code'].str.replace('.', '', regex=False).str.upper()).set_index('symbol')['industry']
    benchmark = pd.read_csv(source / 'raw/benchmark.csv', parse_dates=['date']).set_index('date')['close'].pct_change(fill_method=None)
    if benchmark.loc[start:end].isna().any():
        raise ValueError('Missing benchmark returns')
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output_root = ROOT / 'results' / ('backtest_smoke' if args.smoke else 'backtest')
    destination = output_root / identifier
    destination.mkdir(parents=True, exist_ok=False)
    save_json(destination / 'protocol.json', {'settings': settings, 'data_config': config,
              'audit_directory': str(audit), 'robustness_directory': str(robust), 'comparison_directory': str(comparison),
              'execution_start': str(start.date()), 'execution_end': str(end.date()), 'smoke': args.smoke,
              'prediction_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
              'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [Path(__file__), ROOT / args.config, ROOT / settings['data_config']]},
              'audit_summary_sha256': hashlib.sha256((audit / 'summary.json').read_bytes()).hexdigest(),
              'final_holdout_scored': False})
    results, navs, successful = [], {}, []
    models = ['static'] if args.smoke else settings['models']
    scenarios = [settings['cost_scope']['primary']] if args.smoke else list(settings['cost_scenarios'])
    execution = settings['execution']
    for name in models:
        for scenario in scenarios:
            print(f'Backtest {name}: {scenario}', flush=True)
            directory = destination / name / scenario
            directory.mkdir(parents=True)
            signal = RankedSignal(predictions[name]['score'])
            strategy_kwargs = {key: value for key, value in settings['strategy'].items() if key != 'class'}
            strategy = RecordedTopk(signal=signal, **strategy_kwargs)
            fees = settings['cost_scenarios'][scenario]
            portfolio, indicators = qlib_backtest(start_time=start, end_time=end, strategy=strategy,
                executor={'class': 'SimulatorExecutor', 'module_path': 'qlib.backtest.executor',
                          'kwargs': {'time_per_step': 'day', 'generate_portfolio_metrics': True, 'verbose': False}},
                benchmark=benchmark, account=execution['account_cny'], exchange_kwargs={
                    'freq': 'day', 'codes': sorted(quotes.index.get_level_values('instrument').unique()),
                    'deal_price': execution['deal_price'], 'trade_unit': execution['trade_unit_shares'],
                    'limit_threshold': ('$limit_buy', '$limit_sell'),
                    'volume_threshold': (execution['volume_limit_mode'], f"{execution['volume_participation']}*$volume"),
                    'impact_cost': settings['cost_scope']['impact_cost'], **fees})
            report, positions = portfolio['1day']
            expected_dates = calendar[(calendar >= start) & (calendar <= end)]
            if not report.index.equals(expected_dates):
                raise ValueError('Portfolio calendar dropped execution dates')
            orders = pd.DataFrame(strategy.executions, columns=['datetime', 'instrument', 'direction',
                'requested_adjusted_shares', 'filled_adjusted_shares', 'factor', 'value', 'cost', 'price'])
            audit_result = execution_audit(orders, report, quotes, signal, calendar, fees, execution, execution['account_cny'])
            exposures = position_outputs(positions, quotes, industry, directory)
            net = report['return'] - report['cost']
            statistics = nav_metrics(net, settings['evaluation']['annualization'])
            metrics = {**statistics, **audit_result, **exposures,
                       'mean_buy_plus_sell_turnover': float(report['turnover'].mean()),
                       'benchmark_total_return': float((1 + report['bench']).prod() - 1),
                       'mean_daily_active_return': float((net - report['bench']).mean()),
                       'active_information_ratio': float((net - report['bench']).mean() / (net - report['bench']).std(ddof=1) * np.sqrt(252)),
                       'final_holdout_scored': False}
            report['net_return'], report['net_nav'] = net, (1 + net).cumprod()
            report.to_csv(directory / 'portfolio.csv')
            orders.to_csv(directory / 'executions.csv', index=False)
            pd.DataFrame(signal.trace).to_csv(directory / 'signal_queries.csv', index=False)
            indicators['1day'][0].to_csv(directory / 'trade_indicators.csv')
            save_json(directory / 'metrics.json', metrics)
            results.append({'model': name, 'scenario': scenario, **{k: v for k, v in metrics.items() if isinstance(v, (int, float, bool))}})
            navs[(name, scenario)] = report['net_nav']
            successful.append({'model': name, 'scenario': scenario, 'passed': True})
    table = pd.DataFrame(results)
    table.to_csv(destination / 'comparison.csv', index=False)
    primary = settings['cost_scope']['primary']
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for (name, scenario), nav in navs.items():
        if scenario == primary:
            nav.plot(ax=axes[0], label=name)
    ((1 + benchmark.loc[start:end]).cumprod()).plot(ax=axes[0], label='CSI300 price index', color='black', linestyle='--')
    axes[0].set_title('Development net NAV; conservative fees')
    axes[0].legend(fontsize=7)
    table.pivot(index='model', columns='scenario', values='cagr').plot.bar(ax=axes[1])
    axes[1].set_title('Net CAGR by fixed cost scenario')
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].legend(fontsize=7)
    fig.savefig(destination / 'backtest.png', dpi=160)
    plt.close(fig)
    save_json(destination / 'summary.json', {'passed': True, 'runs': successful, 'smoke': args.smoke,
               'final_holdout_scored': False, 'scope': 'Fixed historical cohort, hypothetical daily-close fills; not live or guaranteed executable returns'})
    save_json(output_root / 'latest.json', {'directory': str(destination)})
    print(table[['model', 'scenario', 'total_return', 'cagr', 'max_drawdown', 'mean_buy_plus_sell_turnover', 'filled_orders']].to_string(index=False))
    print(json.dumps({'directory': str(destination), 'runs': len(successful), 'smoke': args.smoke}, indent=2))


if __name__ == '__main__':
    main()
