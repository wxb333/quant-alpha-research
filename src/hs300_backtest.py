"""Qlib daily-close backtests of frozen feature subsets with shared constraints."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.backtest import backtest as qlib_backtest

from src.backtest import RankedSignal, RecordedTopk, execution_audit, nav_metrics, position_outputs
from src.dataset import ROOT
from src.hs300_baseline import sha256
from src.hs300_execution import save_json


def main(context: dict = None) -> Path:
    """Run the shared engine; optional frozen context supplies another time segment."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args([] if context is not None else None)
    config_path = ROOT / 'configs/hs300_backtest.yaml'
    settings = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    audit = Path(context['audit']) if context else Path(json.loads((ROOT / 'data/hs300_execution/latest.json').read_text())['directory'])
    audited = json.loads((audit / 'summary.json').read_text())
    if not audited['passed'] or sha256(config_path) != audited['settings_sha256']:
        raise ValueError('Execution audit and trading settings differ')
    for name, digest in audited['derived_sha256'].items():
        if sha256(audit / name) != digest:
            raise ValueError(f'Execution input changed: {name}')
    for name, digest in audited['source_sha256'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Execution audit code changed: {name}')
    selection = Path(audited['selection_directory'])
    if sha256(selection / 'selection_freeze.json') != audited['selection_freeze_sha256']:
        raise ValueError('Selected models changed since execution audit')
    choices = json.loads((selection / 'selection_freeze.json').read_text())['selection']
    if context:
        choices = context['choices']
    study = json.loads((selection / 'protocol.json').read_text())
    source = ROOT / study['config']['data_directory']
    verification = json.loads((source / 'verification.json').read_text())
    benchmark_path = source / 'metadata/sh.000300.csv'
    if sha256(benchmark_path) != verification['source_sha256']['metadata/sh.000300.csv']:
        raise ValueError('Benchmark source changed')
    benchmark = pd.read_csv(benchmark_path, parse_dates=['date']).set_index('date')['close'].pct_change(fill_method=None)
    qlib.init(provider_uri=str(audit / 'qlib'), region='cn', kernels=1,
              expression_cache=None, dataset_cache=None, mem_cache_size_limit=100)
    calendar = pd.DatetimeIndex(pd.read_csv(audit / 'qlib/calendars/day.txt', header=None)[0])
    start, end = pd.Timestamp(audited['execution_start']), pd.Timestamp(audited['execution_end'])
    if context:
        start, end = pd.Timestamp(context['start']), pd.Timestamp(context['end'])
    if args.smoke:
        end = calendar[calendar.get_loc(start) + 4]
    if benchmark.loc[start:end].isna().any():
        raise ValueError('Missing benchmark return')
    parts = [pd.read_csv(p, parse_dates=['date']).set_index(['date', 'symbol']) for p in sorted((audit / 'csv').glob('*.csv'))]
    quotes = pd.concat(parts).sort_index()
    quotes.index.names = ['datetime', 'instrument']
    # Binary factors are float32. Use the same representation for lot accounting.
    quotes['factor'] = quotes['factor'].astype('float32')
    industry = pd.read_csv(audit / 'industry.csv', dtype=str, keep_default_na=False)
    industry = industry.assign(symbol=industry.code.str.replace('.', '', regex=False).str.upper()).set_index('symbol')['industry']
    industry = industry.replace('', 'Unknown')
    if start < pd.Timestamp(settings['industry_cutoff']):
        industry = pd.Series(dtype=object)  # Future-dated classification is never used in validation.
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output_root = context['output_root'] if context else ('results/hs300_backtest_smoke' if args.smoke else 'results/hs300_backtest')
    destination = ROOT / output_root / identifier
    destination.mkdir(parents=True, exist_ok=False)
    paths = {name: selection / choice['artifact'] / 'test/predictions.parquet' for name, choice in choices.items()}
    if context:
        paths = {name: Path(path) for name, path in context['paths'].items()}
    save_json(destination / 'protocol.json', {'settings': settings, 'settings_sha256': sha256(config_path),
              'selection_directory': str(selection), 'selection_freeze_sha256': audited['selection_freeze_sha256'],
              'execution_audit': str(audit), 'execution_audit_sha256': sha256(audit / 'summary.json'),
              'benchmark_sha256': sha256(benchmark_path), 'execution_start': str(start.date()),
              'execution_end': str(end.date()), 'smoke': args.smoke,
              'frozen_context': context,
              'industry_available_before_execution': start >= pd.Timestamp(settings['industry_cutoff']),
              'predictions_sha256': {name: sha256(path) for name, path in paths.items()},
              'source_sha256': {p: sha256(ROOT / p) for p in ['src/hs300_backtest.py', 'src/backtest.py']}})
    rows, completed = [], {}
    reuse, new_count, reused_count = {}, 0, 0
    if context and context.get('reuse_parent_run'):
        previous = Path(context['reuse_parent_run'])
        prior = json.loads((previous / 'protocol.json').read_text())
        if (prior['settings'] != settings or prior['execution_audit_sha256'] != sha256(audit / 'summary.json')
                or prior['execution_start'] != str(start.date()) or prior['execution_end'] != str(end.date())):
            raise ValueError('Reuse requires identical trading rules, quotes and dates')
        for check in ['summary.json', 'ledger_validation.json', 'strict_capacity_validation.json']:
            if not json.loads((previous / check).read_text())['passed']:
                raise ValueError('Parent backtest was not verified')
        for relative, digest in prior['source_sha256'].items():
            snapshot = Path(prior['selection_directory']) / 'source_snapshot' / relative
            if sha256(ROOT / relative) != digest and (not snapshot.exists() or sha256(snapshot) != digest):
                raise ValueError('Parent engine source is not preserved')
        for name, digest in prior['predictions_sha256'].items():
            for scenario in settings['cost_scenarios']:
                folder = previous / name / scenario
                if (folder / 'metrics.json').exists():
                    reuse[(digest, scenario)] = folder
    scenarios = [settings['primary_cost_scenario']] if args.smoke else list(settings['cost_scenarios'])
    if context:
        scenarios = context.get('scenarios', scenarios)
    names = ['full158'] if args.smoke else list(choices)
    reference = None
    for name in names:
        scores = pd.read_parquet(paths[name])
        if not scores.index.is_unique or not np.isfinite(scores.score).all():
            raise ValueError('Invalid signals')
        if reference is None:
            reference = scores.label
        else:
            pd.testing.assert_series_equal(reference, scores.label, check_exact=True)
        for scenario in scenarios:
            output = destination / name / scenario
            key = (sha256(paths[name]), scenario)
            if key in completed:
                parent, metrics = completed[key]
                output.parent.mkdir(exist_ok=True)
                shutil.copytree(parent, output)
                save_json(output / 'alias.json', {'identical_signal_source': str(parent), 'not_an_independent_run': True})
                rows.append({'method': name, 'scenario': scenario, **metrics})
                continue
            if key in reuse:
                parent = reuse[key]
                shutil.copytree(parent, output)
                metrics = json.loads((output / 'metrics.json').read_text())
                report = pd.read_csv(output / 'portfolio.csv', index_col=0)
                recalculated = nav_metrics(report['net_return'])
                for metric in ['total_return', 'cagr', 'max_drawdown']:
                    if not np.isclose(recalculated[metric], metrics[metric], rtol=1e-10, atol=1e-12):
                        raise ValueError('Reused backtest metrics do not match portfolio returns')
                save_json(output / 'reuse.json', {'source': str(parent), 'same_prediction_sha256': key[0],
                    'identical_settings_and_execution_audit': True,
                    'source_files_sha256': {p.name: sha256(p) for p in parent.iterdir() if p.is_file()}})
                completed[key] = (output, metrics)
                reused_count += 1
                rows.append({'method': name, 'scenario': scenario, **metrics})
                print(f'Reused {name}: {scenario}', flush=True)
                continue
            output.mkdir(parents=True)
            signal = RankedSignal(scores.score)
            strategy = RecordedTopk(signal=signal, **settings['strategy'])
            execution, fees = settings['execution'], settings['cost_scenarios'][scenario]
            buffer = execution['rounding_buffer_raw_shares']
            volume_expression = f"If({execution['volume_participation']}*$volume < {execution['daily_raw_share_cap']}/$factor, {execution['volume_participation']}*$volume - {buffer}/$factor, ({execution['daily_raw_share_cap']}-{buffer})/$factor)"
            print(f'Backtest {name}: {scenario} ({start.date()} to {end.date()})', flush=True)
            portfolio, _ = qlib_backtest(start_time=start, end_time=end, strategy=strategy,
                executor={'class': 'SimulatorExecutor', 'module_path': 'qlib.backtest.executor',
                          'kwargs': {'time_per_step': 'day', 'generate_portfolio_metrics': True, 'verbose': False}},
                benchmark=benchmark, account=execution['account_cny'], exchange_kwargs={
                    'freq': 'day', 'codes': sorted(quotes.index.get_level_values('instrument').unique()),
                    'deal_price': execution['deal_price'], 'trade_unit': execution['trade_unit_shares'],
                    'limit_threshold': ('$limit_buy', '$limit_sell'),
                    'volume_threshold': ('cum', volume_expression), 'impact_cost': 0.0, **fees})
            report, positions = portfolio['1day']
            if not report.index.equals(calendar[(calendar >= start) & (calendar <= end)]):
                raise ValueError('Execution calendar changed')
            orders = pd.DataFrame(strategy.executions, columns=['datetime', 'instrument', 'direction',
                'requested_adjusted_shares', 'filled_adjusted_shares', 'factor', 'value', 'cost', 'price'])
            # Preserve evidence even when a subsequent acceptance check rejects a run.
            orders.to_csv(output / 'executions.csv', index=False)
            report.to_csv(output / 'portfolio_unvalidated.csv')
            audit_result = execution_audit(orders, report, quotes, signal, calendar, fees, execution, execution['account_cny'])
            filled = orders.loc[orders.filled_adjusted_shares.gt(0)].copy()
            filled['raw_shares'] = filled.filled_adjusted_shares * filled.factor
            totals = filled.groupby(['datetime', 'instrument']).raw_shares.sum()
            if totals.gt(execution['daily_raw_share_cap'] * (1 + 2e-6)).any():
                raise ValueError('Share cap violated')
            exposures = position_outputs(positions, quotes, industry, output)
            net = report['return'] - report['cost']
            stats = nav_metrics(net)
            unresolved = sum(item['weight'] for item in exposures['terminal_unresolved_holdings'])
            bench_stats = nav_metrics(report['bench'])
            metrics = {**stats, **audit_result, **exposures,
                       'mean_buy_plus_sell_turnover': float(report.turnover.mean()),
                       'benchmark_total_return': bench_stats['total_return'], 'benchmark_cagr': bench_stats['cagr'],
                       'relative_wealth_cagr': float(((1 + stats['total_return']) / (1 + bench_stats['total_return'])) ** (252 / len(net)) - 1),
                       'terminal_zero_recovery_total_return': (1 + stats['total_return']) * (1 - unresolved) - 1,
                       'raw_share_cap_audit_passed': True}
            report['net_return'], report['net_nav'] = net, (1 + net).cumprod()
            report.to_csv(output / 'portfolio.csv')
            orders.to_csv(output / 'executions.csv', index=False)
            pd.DataFrame(signal.trace).to_csv(output / 'signal_queries.csv', index=False)
            save_json(output / 'metrics.json', metrics)
            completed[key] = (output, metrics)
            new_count += 1
            rows.append({'method': name, 'scenario': scenario, **metrics})
    table = pd.DataFrame([{k: v for k, v in row.items() if not isinstance(v, list)} for row in rows])
    table.to_csv(destination / 'comparison.csv', index=False)
    save_json(destination / 'summary.json', {'passed': True, 'smoke': args.smoke, 'reported_method_scenarios': len(rows),
              'unique_backtests': len(completed), 'all_execution_audits_passed': True,
              'new_backtests': new_count, 'reused_backtests': reused_count,
              'limitations': settings['limitations'], 'not_a_claim_of_live_executability': True})
    save_json(destination.parent / 'latest.json', {'directory': str(destination)})
    print(table[['method', 'scenario', 'total_return', 'cagr', 'max_drawdown', 'mean_cash_weight']].to_string(index=False), flush=True)
    print(destination, flush=True)
    return destination


if __name__ == '__main__':
    main()
