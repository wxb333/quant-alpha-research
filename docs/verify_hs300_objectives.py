"""Audit both validation decisions and all final artifacts against actual records."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.compare_models import paired_block_interval


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    directory = parser.parse_args().run_directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    freeze = json.loads((directory / 'choices_freeze.json').read_text())
    if not summary['passed'] or freeze['protocol_sha256'] != digest(directory / 'protocol.json'):
        raise ValueError('Incomplete run or changed decision protocol')
    if freeze['validation_grid_sha256'] != digest(directory / 'validation_objective_grid.csv'):
        raise ValueError('Validation scores changed since selection')
    for name, value in protocol['source_sha256'].items():
        if digest(Path(name)) != value:
            raise ValueError(f'Experiment source changed: {name}')
    selection = Path(protocol['selection_directory'])
    if digest(selection / 'candidates.json') != protocol['candidate_sha256']:
        raise ValueError('Candidate definitions changed')
    study = json.loads((selection / 'protocol.json').read_text())
    cache = Path(study['config']['data_directory']) / 'alpha158_hs300_cache'
    grid = pd.read_csv(directory / 'validation_objective_grid.csv')
    comparison = pd.read_csv(directory / 'objective_comparison.csv')
    expected_methods = {'full158', 'gain', 'rankic', 'redundancy'}
    if len(grid) != 21 or set(grid.method) != expected_methods:
        raise ValueError('Missing candidate configuration or research method')
    points = grid[['validation_ic', 'validation_net_cagr']].to_numpy()
    expected_front = [not np.any(np.all(points >= p, axis=1) & np.any(points > p, axis=1)) for p in points]
    if grid.pareto.tolist() != expected_front:
        raise ValueError('Incorrect Pareto frontier')
    reference = None
    errors, daily_correlations = {}, {}
    test_run = Path(summary['test_run'])
    test_context = json.loads((test_run / 'protocol.json').read_text())['frozen_context']
    if test_context['decision_freeze_sha256'] != digest(directory / 'choices_freeze.json'):
        raise ValueError('Test evaluation does not match frozen choices')
    for name, winner in freeze['choices'].items():
        metric = 'validation_ic' if winner['objective'] == 'ic' else 'validation_net_cagr'
        expected = grid[grid.method.eq(winner['method'])].sort_values(
            [metric, 'k', 'penalty'], ascending=[False, True, True]).iloc[0]
        if expected.artifact != winner['artifact']:
            raise ValueError('Choice does not follow validation-only objective')
        path = Path(test_context['paths'][name])
        scores = pd.read_parquet(path)
        daily_correlations[name] = pd.read_csv(path.parent / 'daily_ic.csv', index_col=0, parse_dates=True)
        if not scores.index.is_unique or not np.isfinite(scores.score).all():
            raise ValueError('Invalid prediction keys or values')
        if reference is None:
            reference = scores.label
        else:
            pd.testing.assert_series_equal(reference, scores.label, check_exact=True)
        booster = lgb.Booster(model_file=str(selection / winner['artifact'] / 'model.txt'))
        error = 0.
        for year in [2022, 2023]:
            subset = scores[scores.index.get_level_values('datetime').year == year]
            frame = pd.read_parquet(cache / f'{year}.parquet')
            prediction = booster.predict(frame['feature'].reindex(subset.index)[winner['features']].values, num_threads=2)
            error = max(error, float(np.max(np.abs(prediction - subset.score.to_numpy()))))
        if error >= 1e-12:
            raise ValueError('Recovered model prediction differs')
        errors[name] = error
        rows = comparison[comparison.objective.eq(winner['objective']) & comparison.method.eq(winner['method'])]
        if len(rows) != 3 or not rows.artifact.eq(winner['artifact']).all():
            raise ValueError('Missing cost scenario or mismatched feature subset')
        for row in rows.itertuples():
            report = pd.read_csv(test_run / name / row.scenario / 'portfolio.csv', index_col=0)
            cagr = float(np.expm1(np.log1p(report.net_return).sum() * 252 / len(report)))
            if abs(cagr - row.test_net_cagr) > 1e-12:
                raise ValueError('Reported CAGR differs from saved daily returns')
    ledger_counts = {}
    for stage in ['validation_run', 'test_run']:
        run = Path(summary[stage])
        ledger = json.loads((run / 'ledger_validation.json').read_text())
        metrics = list(run.glob('*/*/metrics.json'))
        if not ledger['passed'] or ledger['checked_scenarios'] != len(metrics):
            raise ValueError(f'Ledger coverage incomplete: {stage}')
        ledger_counts[stage] = len(metrics)
    if ledger_counts != {'validation_run': 17, 'test_run': 24}:
        raise ValueError('Evaluation coverage does not match the experiment scope')
    training = pd.read_csv(selection / 'train_factor_rankic.csv', index_col=0, parse_dates=True)
    if training.index.max() >= pd.Timestamp('2021-01-01'):
        raise ValueError('Feature ranking uses validation or test dates')
    intervals = []
    for objective in ['ic', 'net_return']:
        for method in ['gain', 'rankic', 'redundancy']:
            for metric in ['ic', 'rank_ic']:
                paired = pd.concat([daily_correlations[f'{objective}_{method}'][metric],
                                    daily_correlations[f'{objective}_full158'][metric]], axis=1).dropna()
                for block in protocol['settings']['bootstrap_blocks']:
                    intervals.append({'objective': objective, 'method': method, 'metric': metric,
                                      **paired_block_interval((paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy(),
                                         block, protocol['settings']['bootstrap_repetitions'],
                                         protocol['settings']['bootstrap_confidence'], study['config']['seed'])})
    (directory / 'ic_intervals.json').write_text(json.dumps({'comparisons': intervals,
        'interpretation': 'Exploratory paired daily differences, no multiplicity correction'}, indent=2), encoding='utf-8')
    result = {'passed': True, 'candidate_configurations': len(grid), 'model_refits': summary['model_refits'],
              'all_four_methods_and_both_objectives': True, 'all_three_test_cost_scenarios': True,
              'validation_only_decisions_recomputed': True, 'pareto_frontier_recomputed': True,
              'same_test_keys_and_labels': True, 'test_prediction_rows_each': len(reference),
              'text_recovery_max_absolute_error': errors, 'cagr_recomputed_from_actual_returns': True,
              'ledger_coverage': ledger_counts, 'source_hashes_match': True,
              'official_reproduction_scope': 'v0.9.7 workflow on local data, different dates/source/execution; no numeric reproduction claim',
              'interpretation': 'Fixed-grid retrospective research; no global optimum, new blind test, novelty or live-profit guarantee'}
    (directory / 'completion_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
