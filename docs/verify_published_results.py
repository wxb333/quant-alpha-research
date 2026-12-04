"""Check published summaries with Python's standard library, without raw data."""

import csv
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from presentation_i18n import FIELDS_ZH, display_value

ROOT = Path(__file__).resolve().parents[1]
USED = set()


def read(path):
    USED.add(path)
    if path.suffix == '.csv':
        with path.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    return json.loads(path.read_text(encoding='utf-8'))


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f'Published numeric mismatch: {a} vs {b}')


def main():
    USED.clear()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'output')
    output = parser.parse_args().output_root.resolve()
    review, evidence = output / 'evidence/data', output / 'evidence'
    summary = read(evidence / 'summary.json')
    if not summary['passed'] or not read(evidence / 'linear_audit.json')['passed']:
        raise ValueError('Require passed local audits')
    models = read(review / 'model_comparison.csv')
    by_id = {r['id']: r for r in models}
    assert len(models) == len(by_id) == 18
    grid = read(review / 'selector_validation_grid.csv')
    assert len(grid) == 63
    best = max(grid, key=lambda r: float(r['validation_ic']))
    winner = summary['tree_validation_winner']
    assert winner['id'] == best['window'] + '/' + best['method']
    linear = read(review / 'linear_validation_grid.csv')
    assert len(linear) == 18
    for window in ['three_years', 'five_years', 'six_years']:
        for method in ['signed_equal', 'ridge']:
            group = [r for r in linear if r['window'] == window and r['method'] == method]
            choice = sorted(group, key=lambda r: (-float(r['validation_ic']), r['id']))[0]
            assert choice['id'] in by_id
    backtests = read(review / 'backtest_comparison.csv')
    assert len(backtests) == 36
    selected = next(r for r in backtests if r['case_id'] == winner['id'].replace('/', '_')
                    and r['scenario'] == 'official_fee_proxy')
    for key in ['total_return', 'max_drawdown', 'days', 'benchmark_total_return']:
        close(selected[key], summary['tree_validation_winner_backtest'][key])
    quarters = read(review / 'quarterly_ic.csv')
    for identifier in by_id:
        group = [r for r in quarters if r['id'] == identifier]
        assert len(group) == 4 and sum(int(r['days']) for r in group) == 241
        for key in ['ic', 'rank_ic']:
            close(sum(float(r[key]) * int(r['days']) for r in group) / 241,
                  by_id[identifier]['test_' + key])
    for metric, data in read(evidence / 'simultaneous_intervals.json').items():
        assert len(data['names']) == 9
        for interval in data['intervals']:
            for i, name in enumerate(data['names']):
                window, rest = name.split('/')
                method = rest.split('-')[0]
                expected = float(by_id[f'{window}/{method}']['test_' + metric]) - float(by_id[f'{window}/full158']['test_' + metric])
                close(expected, interval['mean'][i])
                assert interval['lower'][i] <= interval['mean'][i] <= interval['upper'][i]
    portfolios = read(review / 'daily_portfolio.csv')
    for case in {r['case_id'] for r in portfolios}:
        group = [r for r in portfolios if r['case_id'] == case]
        assert len(group) == 242
        wealth, peak, drawdown = 1., 1., 0.
        for row in group:
            wealth *= 1 + float(row['net_return'])
            close(wealth, row['net_nav'])
            peak = max(peak, wealth)
            drawdown = min(drawdown, wealth / peak - 1)
        original = next(r for r in backtests if r['case_id'] == case and r['scenario'] == 'official_fee_proxy')
        close(wealth - 1, original['total_return'])
        close(drawdown, original['max_drawdown'])
    policy = read(evidence / 'return_metrics_policy.json')
    assert policy['annualization_days'] == 252
    assert policy['risk_free_daily_return'] == 0
    assert policy['sample_standard_deviation_ddof'] == 1
    by_fee = defaultdict(list)
    for row in read(review / 'daily_portfolio_by_fee.csv'):
        by_fee[(row['case_id'], row['scenario'])].append(row)
    risk_rows = read(review / 'risk_adjusted_returns.csv')
    assert len(by_fee) == len(risk_rows) == 36
    assert set(by_fee) == {(r['case_id'], r['scenario']) for r in backtests}
    for row in risk_rows:
        group = by_fee[(row['case_id'], row['scenario'])]
        assert len(group) == int(row['days']) == 242
        assert group[0]['datetime'] == policy['start'] and group[-1]['datetime'] == policy['end']
        assert len({r['datetime'] for r in group}) == 242
        assert [r['datetime'] for r in group] == sorted(r['datetime'] for r in group)
        wealth, peak, drawdown = 1., 1., 0.
        returns = [float(r['net_return']) for r in group]
        for daily, net in zip(group, returns):
            assert math.isfinite(net)
            wealth *= 1 + net
            close(wealth, daily['net_nav'])
            peak = max(peak, wealth)
            drawdown = min(drawdown, wealth / peak - 1)
        close(wealth - 1, row['total_return'])
        close(drawdown, row['max_drawdown'])
        close(math.sqrt(252) * statistics.mean(returns) / statistics.stdev(returns), row['annualized_sharpe'])
        original = next(r for r in backtests if r['case_id'] == row['case_id'] and r['scenario'] == row['scenario'])
        close(wealth - 1, original['total_return'])
    for name in ['model_audit.json', 'ledger_audit.json', 'capacity_audit.json', 'backtest_audit.json']:
        assert read(evidence / name)['passed']
    for source in sorted(review.glob('*.csv')):
        raw = read(source)
        translated = output / 'tables' / source.name
        USED.add(translated)
        with translated.open(encoding='utf-8-sig', newline='') as stream:
            chinese = list(csv.DictReader(stream))
        expected = [{FIELDS_ZH[k]: display_value(k, v) for k, v in row.items()} for row in raw]
        assert chinese == expected, f'Chinese export mismatch: {source.name}'
    if (output / 'evidence/presentation_manifest.json').exists():
        for rel, expected in read(output / 'evidence/presentation_manifest.json')['published_sha256'].items():
            # This verifier writes its own current validation result below.
            if rel == 'evidence/publication_validation.json':
                continue
            assert hashlib.sha256((output / rel).read_bytes()).hexdigest() == expected, rel
    assert len(list(output.rglob('*.pdf'))) <= 1
    result = {'passed': True, 'scope': 'Published aggregate consistency only; no raw-data certification',
              'checks': ['63 tree and 18 linear configuration counts', 'validation-only choices',
                         '36 fee-scenario totals', 'quarterly weighted IC for 18 models',
                         'nine mean contrasts and interval ordering per metric/block',
                         '242 daily NAVs and drawdowns for twelve simulated policies',
                         'daily NAVs, drawdowns and annualized Sharpe for all 36 fee scenarios',
                         'audit statuses and available publication hashes',
                         'Chinese display tables exactly match original numeric strings'],
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'inputs_sha256': {str(p.relative_to(output)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(USED) if p.name != 'presentation_manifest.json'}}
    (evidence / 'publication_validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'inputs_sha256'}, indent=2))


if __name__ == '__main__':
    main()
