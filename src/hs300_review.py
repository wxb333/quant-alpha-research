"""Simple-model controls and selection-aware diagnostics for the current study.

No prices are downloaded and no existing experiment is overwritten. Fit only
on train, choose by validation IC, then evaluate the frozen models on 2025.
2025 has already been inspected; these remain retrospective diagnostics.
"""

import argparse
import gc
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.dataset import ROOT
from src.evaluate import evaluate
from src.hs300_baseline import cached_segment, sha256


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False, default=str) + '\n', encoding='utf-8')


def choose_validation(rows: list) -> dict:
    """Never read test metrics when choosing. Exact ties prefer a stable ID."""
    if not rows or not all(np.isfinite(r['validation_ic']) for r in rows):
        raise ValueError('Need finite validation IC for every candidate')
    return sorted(rows, key=lambda r: (-r['validation_ic'], r['id']))[0]


def transform_features(frame: pd.DataFrame, state: dict) -> np.ndarray:
    values = frame.to_numpy(dtype=np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    values = np.where(np.isnan(values), state['median'], values)
    return (values - state['mean']) / state['scale']


def simultaneous_intervals(values: np.ndarray, block: int, repetitions: int,
                           seed: int) -> dict:
    """Joint centered circular-block max-statistic intervals for mean contrasts.

    All columns share resampled dates. Bootstrap SD supplies the scale; the
    95th percentile of max absolute standardized errors controls this fixed
    family approximately. It does not undo earlier adaptive research choices.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or len(x) < block or not np.isfinite(x).all():
        raise ValueError('Require a complete common-date matrix and enough rows')
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty((repetitions, x.shape[1]))
    for b in range(repetitions):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        indices = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        means[b] = x[indices].mean(axis=0)
    center = x.mean(axis=0)
    errors = means - center
    scale = means.std(axis=0, ddof=1)
    nonzero = scale > 1e-15
    critical = float(np.quantile(np.max(np.abs(errors[:, nonzero] / scale[nonzero]), axis=1), .95)) if nonzero.any() else 0.
    return {'days': n, 'block_length': block, 'repetitions': repetitions,
            'confidence': .95, 'critical': critical, 'mean': center.tolist(),
            'lower': (center - critical * scale).tolist(),
            'upper': (center + critical * scale).tolist()}


def hac_market(returns: pd.Series, market: pd.Series, lag: int) -> dict:
    """OLS market exposure with Bartlett/Newey-West covariance; rf assumed zero.

    Intercept is an arithmetic daily residual mean, not investable alpha.
    Industry, size, nonlinear exposures and changing positions are uncontrolled.
    """
    aligned = pd.concat({'strategy': returns, 'market': market}, axis=1)
    if aligned.isna().any().any() or len(aligned) <= lag + 2:
        raise ValueError('Missing paired market returns or insufficient history')
    x = np.column_stack([np.ones(len(aligned)), aligned.market])
    y = aligned.strategy.to_numpy()
    inv = np.linalg.inv(x.T @ x)
    beta = inv @ x.T @ y
    residual = y - x @ beta
    z = x * residual[:, None]
    meat = z.T @ z
    for k in range(1, lag + 1):
        cross = z[k:].T @ z[:-k]
        meat += (1 - k / (lag + 1)) * (cross + cross.T)
    covariance = inv @ meat @ inv * len(y) / (len(y) - 2)
    se = np.sqrt(np.maximum(0., np.diag(covariance)))
    return {'days': len(y), 'hac_lag': lag, 'market_beta': float(beta[1]),
            'beta_lower': float(beta[1] - 1.96 * se[1]),
            'beta_upper': float(beta[1] + 1.96 * se[1]),
            'annualized_arithmetic_intercept': float(252 * beta[0]),
            'intercept_lower': float(252 * (beta[0] - 1.96 * se[0])),
            'intercept_upper': float(252 * (beta[0] + 1.96 * se[0])),
            'r_squared': float(1 - residual @ residual / ((y - y.mean()) @ (y - y.mean())))}


def fit_controls(study: Path, output: Path, settings: dict, manifest: dict) -> list:
    protocol = json.loads((study / 'protocol.json').read_text())
    cache = ROOT / protocol['config']['data_directory'] / 'alpha158_hs300_cache'
    history = ROOT / protocol['settings']['history_run']
    # Check actual parquet contents against the recorded cache hashes.
    for year in range(2018, 2026):
        path = cache / f'{year}.parquet'
        marker = json.loads((cache / f'{year}.json').read_text())
        if sha256(path) != marker['parquet_sha256']:
            raise ValueError(f'Feature cache changed: {year}')
        manifest[str(path.relative_to(ROOT))] = sha256(path)
        manifest[str((cache / f'{year}.json').relative_to(ROOT))] = sha256(cache / f'{year}.json')
    records = []
    for window in settings['windows']:
        fit_path = history / window / 'fit.json'
        fit = json.loads(fit_path.read_text())
        manifest[str(fit_path.relative_to(ROOT))] = sha256(fit_path)
        segments = fit['segments']
        print(f'Fitting linear controls: {window}', flush=True)
        train = cached_segment(cache, segments['train'])
        train = train.loc[train[('target', 'LABEL0')].notna()]
        valid = cached_segment(cache, segments['valid'])
        if len(train) != fit['learning_rows']['train'] or valid[('target', 'LABEL0')].notna().sum() != fit['learning_rows']['valid']:
            raise ValueError('Linear controls must share tree learning samples')
        names = train['feature'].columns.tolist()
        raw = train['feature'].replace([np.inf, -np.inf], np.nan).astype('float64')
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        x = imputer.fit_transform(raw)
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        state = {'median': imputer.statistics_, 'mean': scaler.mean_, 'scale': scaler.scale_}
        xv = transform_features(valid['feature'], state)
        y = train[('target', 'LABEL0')].to_numpy(dtype=float)
        quality_path = study / window / 'train_factor_quality.csv'
        quality = pd.read_csv(quality_path, index_col=0).reindex(names)
        manifest[str(quality_path.relative_to(ROOT))] = sha256(quality_path)
        direction = np.sign(quality.mean_rank_ic.fillna(0).to_numpy())
        coefficients = {'signed_equal': (direction / len(names), 0.)}
        for strength in settings['ridge_lambdas']:
            # Average squared loss + lambda * ||beta||^2 equals sklearn's
            # sum squared loss + (n * lambda) * ||beta||^2.
            model = Ridge(alpha=len(y) * strength, solver='cholesky')
            model.fit(x, y)
            coefficients[f'ridge_l{strength:g}'] = (model.coef_, float(model.intercept_))
        del raw, x, train, y
        gc.collect()
        rows = []
        for name, (coef, intercept) in coefficients.items():
            directory = output / window / name
            scores = pd.DataFrame({'score': xv @ coef + intercept,
                                   'label': valid[('label', 'LABEL0')]}, index=valid.index)
            metrics = evaluate(scores, directory / 'valid', scope='2024 validation, simple controls')
            scores.to_parquet(directory / 'valid/predictions.parquet')
            np.savez(directory / 'model.npz', **state, coef=coef, intercept=intercept,
                     features=np.asarray(names))
            rows.append({'id': f'{window}/{name}', 'window': window,
                         'method': 'signed_equal' if name == 'signed_equal' else 'ridge',
                         'lambda': None if name == 'signed_equal' else float(name.split('_l')[1]),
                         'train_rows': fit['learning_rows']['train'],
                         'validation_ic': metrics['ic']['mean'],
                         'validation_rank_ic': metrics['rank_ic']['mean']})
        save(output / window / 'selection_freeze.json', {
            'selection': [choose_validation([r for r in rows if r['method'] == method])
                          for method in ['signed_equal', 'ridge']],
            'segments': segments, 'features': names, 'train_only_preprocessing': True})
        # No test frame is loaded until all coefficients and choices are saved.
        test = cached_segment(cache, segments['test'])
        xt = transform_features(test['feature'], state)
        reference = pd.read_parquet(study / window / 'full158_k158_l0/test/predictions.parquet')
        pd.testing.assert_index_equal(test.index, reference.index)
        pd.testing.assert_series_equal(test[('label', 'LABEL0')].rename('label'), reference.label, check_exact=True)
        for row in json.loads((output / window / 'selection_freeze.json').read_text())['selection']:
            directory = output / row['id']
            saved = np.load(directory / 'model.npz', allow_pickle=False)
            prediction = xt @ saved['coef'] + saved['intercept']
            coef, intercept = coefficients[row['id'].split('/')[1]]
            np.testing.assert_allclose(prediction, xt @ coef + intercept, rtol=0, atol=1e-12)
            scores = pd.DataFrame({'score': prediction, 'label': test[('label', 'LABEL0')]}, index=test.index)
            scores.to_parquet(directory / 'test_predictions.parquet')
            metrics = evaluate(scores, directory / 'test', scope='2025 retrospective simple controls')
            records.append(dict(row, test_ic=metrics['ic']['mean'], test_rank_ic=metrics['rank_ic']['mean']))
        pd.DataFrame(rows).to_csv(output / window / 'validation_grid.csv', index=False)
        del xv, valid, test, xt
        gc.collect()
    return records


def diagnostics(study: Path, output: Path, settings: dict, controls: list, manifest: dict) -> None:
    trees = pd.read_csv(study / 'model_comparison.csv')
    trees['id'] = trees.window + '/' + trees.method
    trees['family'] = 'tree'
    linear = pd.DataFrame(controls)
    linear['family'] = 'linear_control'
    table = pd.concat([trees, linear], ignore_index=True)
    table.to_csv(output / 'model_comparison.csv', index=False)
    tree_choice = choose_validation(trees.to_dict('records'))
    simple_choice = choose_validation(linear.to_dict('records'))
    clean_table = table.astype(object).where(pd.notna(table), None)
    all_choice = choose_validation(clean_table.to_dict('records'))
    save(output / 'validation_policy.json', {'tree_only': tree_choice, 'linear_only': simple_choice,
         'combined': all_choice, 'note': 'Rules specified in retrospective follow-up; no new blind test.'})
    daily = {}
    for row in trees.to_dict('records'):
        path = study / row['artifact'] / 'test/daily_ic.csv'
        daily[row['id']] = pd.read_csv(path, index_col=0, parse_dates=True)
        manifest[str(path.relative_to(ROOT))] = sha256(path)
    for row in controls:
        daily[row['id']] = pd.read_csv(output / row['id'] / 'test/daily_ic.csv', index_col=0, parse_dates=True)
    # All diagnostics use exactly the same dates, including simple controls.
    for value in daily.values():
        pd.testing.assert_index_equal(value.index, next(iter(daily.values())).index)
        if value[['ic', 'rank_ic']].isna().any().any():
            raise ValueError('Undefined common-date correlations')
    quarters = []
    for name, frame in daily.items():
        for quarter, group in frame.groupby(frame.index.to_period('Q')):
            quarters.append({'id': name, 'quarter': str(quarter), 'days': len(group),
                             'ic': group.ic.mean(), 'rank_ic': group.rank_ic.mean()})
    pd.DataFrame(quarters).to_csv(output / 'quarterly_ic.csv', index=False)
    contrasts = {}
    for window in settings['windows']:
        for method in ['gain', 'rankic', 'redundancy']:
            contrasts[f'{window}/{method}-full158'] = (
                daily[f'{window}/{method}'] - daily[f'{window}/full158'])[['ic', 'rank_ic']]
    families = {}
    for metric in ['ic', 'rank_ic']:
        values = np.column_stack([v[metric] for v in contrasts.values()])
        families[metric] = {'names': list(contrasts), 'intervals': [
            simultaneous_intervals(values, block, settings['bootstrap_repetitions'], settings['seed'])
            for block in settings['bootstrap_blocks']]}
    save(output / 'simultaneous_intervals.json', families)
    # Paired controls answer whether nonlinear models add predictive information.
    from src.compare_models import paired_block_interval
    pair_rows = []
    pairs = [(f'{w}/full158', next(r['id'] for r in controls if r['window'] == w and r['method'] == 'ridge'))
             for w in settings['windows']]
    pairs += [(tree_choice['id'], simple_choice['id'])]
    for left, right in pairs:
        for metric in ['ic', 'rank_ic']:
            for block in settings['bootstrap_blocks']:
                result = paired_block_interval((daily[left][metric] - daily[right][metric]).to_numpy(),
                    block, settings['bootstrap_repetitions'], .95, settings['seed'])
                pair_rows.append(dict(left=left, right=right, metric=metric, **result))
    pd.DataFrame(pair_rows).to_csv(output / 'paired_controls.csv', index=False)
    completed = json.loads((study / 'completed_backtests.json').read_text())
    run = Path(completed['run'])
    backtests = pd.read_csv(study / 'backtest_comparison.csv')
    primary = backtests.loc[backtests.scenario.eq('official_fee_proxy')].copy()
    market_path = ROOT / 'data/hs300_zz500_2018_2025/metadata/sh.000300.csv'
    market = pd.read_csv(market_path, parse_dates=['date']).set_index('date').close.pct_change(fill_method=None)
    manifest[str(market_path.relative_to(ROOT))] = sha256(market_path)
    market_rows, portfolio_quarters = [], []
    for row in primary.to_dict('records'):
        path = run / row['case_id'] / row['scenario'] / 'portfolio.csv'
        portfolio = pd.read_csv(path, index_col=0, parse_dates=True)
        manifest[str(path.relative_to(ROOT))] = sha256(path)
        for lag in [5, 20]:
            market_rows.append(dict(id=row['case_id'], mean_cash_weight=row['mean_cash_weight'],
                **hac_market(portfolio.net_return, market.reindex(portfolio.index), lag)))
        for quarter, group in portfolio.groupby(portfolio.index.to_period('Q')):
            portfolio_quarters.append({'id': row['case_id'], 'quarter': str(quarter),
                'days': len(group), 'net_return': float((1 + group.net_return).prod() - 1)})
    pd.DataFrame(market_rows).to_csv(output / 'market_exposure.csv', index=False)
    pd.DataFrame(portfolio_quarters).to_csv(output / 'quarterly_returns.csv', index=False)
    selected_backtest = primary.loc[primary.case_id.eq(tree_choice['id'].replace('/', '_'))].iloc[0].to_dict()
    save(output / 'summary.json', {'passed': True, 'scope': settings['scope'],
         'control_configurations': len(settings['windows']) * (len(settings['ridge_lambdas']) + 1),
         'selected_linear_models': len(controls), 'tree_validation_winner': tree_choice,
         'linear_validation_winner': simple_choice, 'combined_validation_winner': all_choice,
         'tree_validation_winner_backtest': selected_backtest,
         'common_signal_days': len(next(iter(daily.values()))),
         'checks': ['cache content hashes', 'identical train/valid learning counts',
                    'train-only imputation/scaling/signs', 'validation-only model choice',
                    'identical test keys and raw labels', 'saved-coefficient prediction recovery'],
         'limitations': ['retrospective, not new holdout', 'one evaluation year',
             'linear controls use train-fitted imputation/scaling; trees retain native missing values',
             'max-statistic covers only nine current within-window contrasts, not research history',
             'market regression controls only a price-index proxy; rf=0; no causal alpha claim',
             'linear controls have prediction evaluation only; no new trading simulations']})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/hs300_review.yaml')
    args = parser.parse_args()
    config = ROOT / args.config
    settings = yaml.safe_load(config.read_text(encoding='utf-8'))
    study = ROOT / settings['study']
    output = ROOT / 'results/hs300_review' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    inputs = [config, study / 'protocol.json', study / 'selection_freeze.json',
              study / 'model_comparison.csv', study / 'backtest_comparison.csv',
              study / 'completed_backtests.json']
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    save(output / 'protocol.json', {'settings': settings, 'created_utc': datetime.now(timezone.utc),
         'code_sha256': {p: sha256(ROOT / p) for p in ['src/hs300_review.py', 'src/evaluate.py',
             'src/hs300_baseline.py', 'src/compare_models.py']},
         'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'pyqlib']},
         'preprocessing': 'train-only median imputation, train-only StandardScaler, no clipping',
         'ridge_objective': 'mean squared normalized-label loss + lambda * squared L2 norm',
         'equal_weight': 'train mean daily factor RankIC sign times standardized feature / 158',
         'selection': 'highest 2024 mean daily IC; exact ties by stable candidate ID',
         'test_status': 'previously viewed 2025; retrospective follow-up only'})
    with threadpool_limits(limits=2):
        controls = fit_controls(study, output, settings, manifest)
        diagnostics(study, output, settings, controls, manifest)
    save(output / 'inputs.json', manifest)
    save(output / 'artifacts.json', {str(p.relative_to(output)): sha256(p)
         for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'artifacts.json'})
    publish = ROOT / 'output/review_2025'
    publish.mkdir(exist_ok=True)
    import shutil
    for name in ['model_comparison.csv', 'validation_policy.json', 'quarterly_ic.csv',
                 'simultaneous_intervals.json', 'paired_controls.csv', 'market_exposure.csv',
                 'quarterly_returns.csv', 'summary.json', 'protocol.json', 'inputs.json', 'artifacts.json']:
        shutil.copyfile(output / name, publish / name)
    pd.concat([pd.read_csv(output / w / 'validation_grid.csv') for w in settings['windows']]).to_csv(
        publish / 'linear_validation_grid.csv', index=False)
    save(output.parent / 'latest.json', {'directory': str(output)})
    print(f'COMPLETED: {output}', flush=True)
    print(pd.DataFrame(controls).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
