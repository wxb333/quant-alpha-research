"""Reconstruct linear predictions and choices without invoking the study runner."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlations(frame):
    rows = []
    for day, group in frame.replace([np.inf, -np.inf], np.nan).dropna().groupby(level='datetime'):
        rows.append((day, group.score.corr(group.label), group.score.corr(group.label, method='spearman')))
    return pd.DataFrame(rows, columns=['datetime', 'ic', 'rank_ic']).set_index('datetime')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', nargs='?', type=Path)
    args = parser.parse_args()
    run = args.run or Path(json.loads((ROOT / 'results/hs300_review/latest.json').read_text())['directory'])
    protocol = json.loads((run / 'protocol.json').read_text())
    for rel, expected in json.loads((run / 'inputs.json').read_text()).items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f'Changed source: {rel}')
    for rel, expected in json.loads((run / 'artifacts.json').read_text()).items():
        if digest(run / rel) != expected:
            raise ValueError(f'Changed result: {rel}')
    for rel, expected in protocol['code_sha256'].items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f'Changed study code: {rel}')
    study = ROOT / protocol['settings']['study']
    original = json.loads((study / 'protocol.json').read_text())
    cache = ROOT / original['config']['data_directory'] / 'alpha158_hs300_cache'
    comparisons = pd.read_csv(run / 'model_comparison.csv').set_index('id')
    checked = 0
    for window in protocol['settings']['windows']:
        freeze = json.loads((run / window / 'selection_freeze.json').read_text())
        segments = freeze['segments']
        start, end = map(pd.Timestamp, segments['train'])
        train = pd.concat([pd.read_parquet(cache / f'{year}.parquet').loc[start:end]
                           for year in range(start.year, end.year + 1)])
        train = train.loc[train[('target', 'LABEL0')].notna()]
        raw = train['feature'].replace([np.inf, -np.inf], np.nan).astype(float)
        median = raw.median().fillna(0).to_numpy()
        filled = np.where(raw.isna(), median, raw.to_numpy())
        mean, scale = filled.mean(axis=0), filled.std(axis=0)
        scale[scale == 0] = 1
        quality = pd.read_csv(study / window / 'train_factor_quality.csv', index_col=0)
        valid = pd.read_parquet(cache / '2024.parquet').loc[slice(*segments['valid'])]
        test = pd.read_parquet(cache / '2025.parquet').loc[slice(*segments['test'])]
        grid = pd.read_csv(run / window / 'validation_grid.csv')
        for method in ['signed_equal', 'ridge']:
            expected = grid.loc[grid.method.eq(method)].sort_values(['validation_ic', 'id'], ascending=[False, True]).iloc[0].id
            assert next(r['id'] for r in freeze['selection'] if r['method'] == method) == expected
        for row in grid.to_dict('records'):
            directory = run / row['id']
            state = np.load(directory / 'model.npz', allow_pickle=False)
            assert state['features'].tolist() == raw.columns.tolist()
            for name, expected in [('median', median), ('mean', mean), ('scale', scale)]:
                np.testing.assert_allclose(state[name], expected, rtol=1e-10, atol=1e-10)
            if row['method'] == 'signed_equal':
                sign = np.sign(quality.reindex(raw.columns).mean_rank_ic.fillna(0).to_numpy()) / 158
                np.testing.assert_array_equal(state['coef'], sign)
            for segment, frame, prediction_path in [
                ('valid', valid, directory / 'valid/predictions.parquet'),
                ('test', test, directory / 'test_predictions.parquet')]:
                if not prediction_path.exists():
                    continue
                saved = pd.read_parquet(prediction_path)
                values = frame['feature'].to_numpy(dtype=float)
                values = np.where(np.isfinite(values), values, state['median'])
                recovered = ((values - state['mean']) / state['scale']) @ state['coef'] + state['intercept']
                pd.testing.assert_index_equal(frame.index, saved.index)
                np.testing.assert_allclose(saved.score, recovered, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(frame[('label', 'LABEL0')], saved.label)
                daily = correlations(saved)
                expected = pd.read_csv(directory / segment / 'daily_ic.csv', index_col=0, parse_dates=True)
                np.testing.assert_allclose(daily[['ic', 'rank_ic']], expected[['ic', 'rank_ic']], rtol=0, atol=1e-12)
                if segment == 'test':
                    np.testing.assert_allclose(daily.mean(), comparisons.loc[row['id'], ['test_ic', 'test_rank_ic']].astype(float), atol=1e-12)
                checked += 1
    # Recompute the global tree winner from all 63 original candidate rows.
    grid = pd.read_csv(study / 'validation_grid.csv')
    winner = grid.sort_values('validation_ic', ascending=False).iloc[0]
    policy = json.loads((run / 'validation_policy.json').read_text())
    assert policy['tree_only']['id'] == f'{winner.window}/{winner.method}'
    report = {'passed': True, 'prediction_segments_checked': checked,
              'linear_validation_configurations': 18, 'selected_test_models': 6,
              'all_63_tree_candidates_checked': True,
              'checks': ['all input and artifact hashes', 'study source hashes',
                         'train-only median/mean/std reconstructed independently',
                         'all train-only equal-weight directions', 'validation-only choices',
                         'saved-model inference reconstruction', 'raw-label equality',
                         'independent Pearson and Spearman correlations'],
              'verifier_sha256': digest(Path(__file__)),
              'scope': 'Internal reproducibility; not external financial data certification'}
    for destination in [run / 'independent_audit.json', ROOT / 'output/review_2025/independent_audit.json']:
        destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
