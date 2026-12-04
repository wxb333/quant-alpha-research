"""Compare IC-priority and net-return-priority validation selection, without refits."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.compare_models import paired_block_interval
from src.dataset import ROOT
from src.evaluate import evaluate
from src.hs300_backtest import main as run_backtests
from src.hs300_baseline import sha256
from src.hs300_execution import save_json
from src.hs300_selection import predict_segment


def pareto_mask(frame: pd.DataFrame) -> np.ndarray:
    """Mark nondominated validation points; larger IC and net CAGR are preferred."""
    values = frame[['validation_ic', 'validation_net_cagr']].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Pareto objectives must be finite')
    return np.array([not np.any(np.all(values >= point, axis=1) & np.any(values > point, axis=1))
                     for point in values])


def choose(frame: pd.DataFrame, metric: str) -> pd.Series:
    return frame.sort_values([metric, 'k', 'penalty'], ascending=[False, True, True], kind='mergesort').iloc[0]


def execution_dates(audit: Path, predictions: Path) -> tuple:
    calendar = pd.DatetimeIndex(pd.read_csv(audit / 'qlib/calendars/day.txt', header=None)[0])
    dates = pd.read_parquet(predictions).index.get_level_values('datetime')
    return str(calendar[calendar.get_loc(dates.min()) + 1].date()), str(calendar[calendar.get_loc(dates.max()) + 2].date())


def main() -> None:
    settings_path = ROOT / 'configs/hs300_objectives.yaml'
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    selection = Path(json.loads((ROOT / settings['selection_pointer']).read_text())['directory'])
    study = json.loads((selection / 'protocol.json').read_text())
    for name, digest in study['source_sha256'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Selection source changed: {name}')
    candidates = json.loads((selection / 'candidates.json').read_text())['candidates']
    unique = {row['artifact']: row for row in candidates}
    audit = Path(json.loads((ROOT / 'data/hs300_execution_objectives/latest.json').read_text())['directory'])
    if not json.loads((audit / 'summary.json').read_text())['includes_validation']:
        raise ValueError('Need the validation-inclusive execution audit')
    destination = ROOT / 'results/hs300_objectives' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination.mkdir(parents=True, exist_ok=False)
    freeze = {'settings': settings, 'selection_directory': str(selection),
              'candidate_sha256': sha256(selection / 'candidates.json'), 'execution_audit': str(audit),
              'original_backtest': json.loads((ROOT / 'results/hs300_backtest/latest.json').read_text())['directory'],
              'source_sha256': {p: sha256(ROOT / p) for p in ['src/hs300_objectives.py', 'src/hs300_backtest.py',
                                     'src/hs300_execution.py', 'configs/hs300_objectives.yaml']},
              'test_status': 'Initial selected-model test returns already seen; exploratory comparison',
              'validation_industry': 'No future-dated classifications used; industry is Unknown and not a selection input'}
    save_json(destination / 'protocol.json', freeze)
    start, end = execution_dates(audit, selection / unique['full158_k158_l0']['artifact'] / 'valid/predictions.parquet')
    context = {'audit': str(audit), 'choices': unique,
               'paths': {name: str(selection / row['artifact'] / 'valid/predictions.parquet') for name, row in unique.items()},
               'start': start, 'end': end, 'scenarios': [settings['primary_cost_scenario']],
               'output_root': str(destination / 'validation_backtests'), 'phase': 'validation_only',
               'decision_protocol_sha256': sha256(destination / 'protocol.json')}
    print(f'Output: {destination}; validation backtests for {len(unique)} fixed feature subsets', flush=True)
    validation_run = run_backtests(context)
    validation_metrics = pd.read_csv(validation_run / 'comparison.csv').set_index('method')
    grid = pd.DataFrame([{k: v for k, v in row.items() if k != 'features'} for row in candidates])
    grid['validation_net_cagr'] = grid.artifact.map(validation_metrics.cagr)
    grid['validation_max_drawdown'] = grid.artifact.map(validation_metrics.max_drawdown)
    grid['pareto'] = pareto_mask(grid)
    grid.to_csv(destination / 'validation_objective_grid.csv', index=False)
    winners = {}
    for objective, metric in [('ic', 'validation_ic'), ('net_return', 'validation_net_cagr')]:
        for method in ['full158', 'gain', 'rankic', 'redundancy']:
            row = choose(grid.loc[grid.method.eq(method)], metric).to_dict()
            original = next(c for c in candidates if c['method'] == method and c['k'] == row['k'] and c['penalty'] == row['penalty'])
            winners[f'{objective}_{method}'] = {**row, 'features': original['features'], 'objective': objective}
    old_choices = json.loads((selection / 'selection_freeze.json').read_text())['selection']
    for method, old in old_choices.items():
        if winners[f'ic_{method}']['artifact'] != old['artifact']:
            raise ValueError('IC-priority selections unexpectedly changed')
    save_json(destination / 'choices_freeze.json', {'choices': winners, 'validation_run': str(validation_run),
              'validation_grid_sha256': sha256(destination / 'validation_objective_grid.csv'),
              'protocol_sha256': sha256(destination / 'protocol.json')})
    # Only now generate test predictions for newly selected subsets.
    cache = ROOT / study['config']['data_directory'] / 'alpha158_hs300_cache'
    paths, scores_by_artifact = {}, {}
    segments = {k: [str(x) for x in v] for k, v in study['config']['segments'].items()}
    for name, choice in winners.items():
        artifact = choice['artifact']
        existing = selection / artifact / 'test/predictions.parquet'
        if existing.exists():
            path = existing
        else:
            path = destination / 'predictions' / artifact / 'predictions.parquet'
            if not path.exists():
                path.parent.mkdir(parents=True)
                booster = lgb.Booster(model_file=str(selection / artifact / 'model.txt'))
                scores = predict_segment(booster, cache, segments['test'], choice['features'])
                scores.to_parquet(path)
                evaluate(scores, path.parent, scope='exploratory return-priority validation-selected subset')
        paths[name] = str(path)
        scores_by_artifact[artifact] = path
    start, end = execution_dates(audit, Path(next(iter(paths.values()))))
    test_context = {'audit': str(audit), 'choices': winners, 'paths': paths, 'start': start, 'end': end,
                    'output_root': str(destination / 'test_backtests'), 'phase': 'frozen_choices_test',
                    'decision_freeze_sha256': sha256(destination / 'choices_freeze.json')}
    test_run = run_backtests(test_context)
    test_table = pd.read_csv(test_run / 'comparison.csv')
    output_rows = []
    for name, choice in winners.items():
        score_path = scores_by_artifact[choice['artifact']]
        metric_path = score_path.parent / 'metrics.json'
        metrics = json.loads(metric_path.read_text())
        for row in test_table.loc[test_table.method.eq(name)].to_dict('records'):
            output_rows.append({'objective': choice['objective'], 'method': choice['method'], 'k': choice['k'],
                                'penalty': choice['penalty'], 'artifact': choice['artifact'],
                                'validation_ic': choice['validation_ic'], 'validation_net_cagr': choice['validation_net_cagr'],
                                'test_ic': metrics['ic']['mean'], 'test_rank_ic': metrics['rank_ic']['mean'],
                                'scenario': row['scenario'], 'test_net_cagr': row['cagr'],
                                'test_total_return': row['total_return'], 'test_max_drawdown': row['max_drawdown'],
                                'test_mean_cash': row['mean_cash_weight']})
    pd.DataFrame(output_rows).to_csv(destination / 'objective_comparison.csv', index=False)
    intervals = []
    primary = settings['primary_cost_scenario']
    for objective in ['ic', 'net_return']:
        reference = pd.read_csv(test_run / f'{objective}_full158' / primary / 'portfolio.csv', index_col=0)['net_return']
        for method in ['gain', 'rankic', 'redundancy']:
            values = pd.read_csv(test_run / f'{objective}_{method}' / primary / 'portfolio.csv', index_col=0)['net_return']
            pd.testing.assert_index_equal(values.index, reference.index)
            difference = np.log1p(values) - np.log1p(reference)
            for block in settings['bootstrap_blocks']:
                stats = paired_block_interval(difference.to_numpy(), block, settings['bootstrap_repetitions'],
                                               settings['bootstrap_confidence'], study['config']['seed'])
                intervals.append({'objective': objective, 'method': method, **stats,
                                  'relative_wealth_cagr': float(np.expm1(252 * stats['mean_difference'])),
                                  'relative_cagr_lower': float(np.expm1(252 * stats['lower'])),
                                  'relative_cagr_upper': float(np.expm1(252 * stats['upper']))})
    save_json(destination / 'return_intervals.json', {'comparisons': intervals,
              'interpretation': 'Exploratory paired log-return blocks; no multiple-testing correction or risk attribution'})
    for run in [validation_run, test_run]:
        subprocess.run([sys.executable, str(ROOT / 'docs/verify_hs300_backtest.py'), str(run)], cwd=ROOT, check=True)
    save_json(destination / 'summary.json', {'passed': True, 'validation_run': str(validation_run), 'test_run': str(test_run),
              'candidate_configurations': len(candidates), 'unique_feature_subsets': len(unique),
              'model_refits': 0, 'pareto_configurations': int(grid.pareto.sum()),
              'decision_freeze_sha256': sha256(destination / 'choices_freeze.json'),
              'all_ledger_checks_passed': True, 'test_used_for_selection': False,
              'post_initial_test_exposure_exploratory': True})
    save_json(destination.parent / 'latest.json', {'directory': str(destination)})
    print(pd.DataFrame(output_rows).query('scenario == @primary').to_string(index=False), flush=True)
    print(destination, flush=True)


if __name__ == '__main__':
    main()
