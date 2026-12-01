"""Industry/size projections of saved signals; future labels never enter the fit."""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.data import D
from sklearn.linear_model import LinearRegression

from src.backtest import latest, save_json
from src.compare_models import paired_block_interval
from src.dataset import ROOT
from src.evaluate import evaluate


def project_day(frame: pd.DataFrame, mode: str, tolerance: float = 1e-10) -> tuple:
    """Return signal residuals on known current exposures and numerical diagnostics.

    Required columns: score, industry, log_size. Other columns, including any
    future label, are excluded from both eligibility and the regression design.
    """
    if mode not in ['raw', 'size', 'industry', 'industry_size']:
        raise ValueError('Unknown projection variant')
    eligible = frame[['score', 'industry', 'log_size']].replace([np.inf, -np.inf], np.nan).dropna()
    output = pd.Series(np.nan, index=frame.index, name='score', dtype=float)
    if len(eligible) < 3:
        raise ValueError('Insufficient ex-ante exposure coverage')
    y = eligible['score'].to_numpy(dtype=float)
    stats = {'rows': len(eligible), 'excluded_current_exposures': len(frame) - len(eligible),
             'singleton_industries': int(eligible['industry'].value_counts().eq(1).sum())}
    if mode == 'raw':
        output.loc[eligible.index] = y
        return output, {**stats, 'design_rank': 0, 'residual_dof': len(y),
                        'r_squared': 0.0, 'orthogonality_error': 0.0}
    if 'industry' in mode:
        design = pd.get_dummies(eligible['industry'], dtype=float)
    else:
        design = pd.DataFrame({'constant': 1.0}, index=eligible.index)
    if 'size' in mode:
        size = eligible['log_size'].astype(float)
        deviation = float(size.std(ddof=0))
        design['size_z'] = (size - size.mean()) / deviation if deviation > 0 else 0.0
    x = design.to_numpy(dtype=float)
    model = LinearRegression(fit_intercept=False).fit(x, y)
    residual = y - model.predict(x)
    # Exact projection zeros should not become artificial ranks through roundoff.
    scale = max(1.0, float(np.max(np.abs(y))))
    residual[np.abs(residual) <= tolerance * scale] = 0.0
    error = float(np.max(np.abs(x.T @ residual)) / (len(y) * scale))
    if error > 1e-8:
        raise ValueError('Projection residuals are not orthogonal to fitted exposures')
    output.loc[eligible.index] = residual
    rank = int(np.linalg.matrix_rank(x))
    variance = float(np.var(y))
    return output, {**stats, 'design_rank': rank, 'residual_dof': len(y) - rank,
                    'r_squared': float(1 - np.var(residual) / variance) if variance > 0 else np.nan,
                    'orthogonality_error': error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/neutralization.yaml')
    args = parser.parse_args()
    settings_path = ROOT / args.config
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    config = yaml.safe_load((ROOT / settings['data_config']).read_text(encoding='utf-8'))
    factors_path = ROOT / 'configs/factors.yaml'
    factors = yaml.safe_load(factors_path.read_text(encoding='utf-8'))
    audit, robust, comparison = latest('data/trading_audit'), latest('results/robustness'), latest('results/comparison_research')
    source = ROOT / config['data']['directory']
    audit_summary = json.loads((audit / 'summary.json').read_text())
    audit_config = json.loads((audit / 'audit_config.json').read_text())
    if audit_config['config'] != config or hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest() != audit_config['source_manifest_sha256']:
        raise ValueError('Exposure source and signal source differ')
    for name, digest in audit_summary['derived_sha256'].items():
        if hashlib.sha256((audit / 'csv' / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Exposure CSV changed: {name}')
    if (comparison / 'superseded.json').exists():
        raise ValueError('Do not diagnose a superseded comparison')
    signal_paths = {name: comparison / f'alpha158/{name}/test/predictions.parquet' if name in ['equal_weight', 'ridge']
                    else robust / name / 'predictions.parquet'
                    for name in ['equal_weight', 'ridge', 'static', 'top40', 'rolling', 'expanding', 'rolling_fixed_rounds']}
    reference = pd.read_parquet(signal_paths['static'])
    if reference.index.get_level_values('datetime').max() >= pd.Timestamp(config['final_holdout'][0]):
        raise ValueError('Development diagnostic cannot load final-period signals')
    index = reference.index
    labels = reference['label']
    signals = {}
    for name, path in signal_paths.items():
        frame = pd.read_parquet(path)
        pd.testing.assert_series_equal(frame['label'], labels, check_exact=True)
        signals['model_' + name] = frame['score']
    feature_path = ROOT / 'results/feature_check_research/alpha158_raw.parquet'
    features = pd.read_parquet(feature_path)['feature'].reindex(index)
    for name in factors['representatives']:
        signals['factor_' + name] = features[name]
    qlib.init(provider_uri=str(source / 'qlib'), region=REG_CN, kernels=1, expression_cache=None, dataset_cache=None)
    custom_names = list(factors['custom'])
    custom = D.features(D.instruments('all'), [factors['custom'][name]['expression'] for name in custom_names],
                        start_time=config['segments']['test'][0], end_time=config['segments']['test'][1])
    custom.columns = custom_names
    custom = custom.reorder_levels(index.names).sort_index().reindex(index)
    for name in custom_names:
        signals['factor_' + name] = custom[name]
    industries_path = audit / f"industry_cohort_{settings['industry_snapshot']}.csv"
    industry = pd.read_csv(industries_path)
    if (pd.to_datetime(industry['updateDate']) >= index.get_level_values('datetime').min()).any() or industry['code'].duplicated().any():
        raise ValueError('Industry snapshot is not strictly before diagnostic dates')
    industry = industry.assign(symbol=industry['code'].str.replace('.', '', regex=False).str.upper()).set_index('symbol')['industry']
    parts = []
    for path in sorted((audit / 'csv').glob('*.csv')):
        frame = pd.read_csv(path, usecols=['date', 'symbol', 'float_cap_proxy'], parse_dates=['date'])
        frame = frame.set_index(['date', 'symbol'])
        frame.index.names = index.names
        parts.append(frame)
    cap = pd.concat(parts)['float_cap_proxy'].reindex(index)
    exposures = pd.DataFrame({'industry': index.get_level_values('instrument').map(industry),
                              'log_size': np.log(cap.where(cap.gt(0)))}, index=index)
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/neutralization' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    save_json(destination / 'protocol.json', {'settings': settings, 'data_config': config,
        'audit_directory': str(audit), 'robustness_directory': str(robust), 'comparison_directory': str(comparison),
        'prediction_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in signal_paths.items()},
        'feature_cache_sha256': hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        'industry_sha256': hashlib.sha256(industries_path.read_bytes()).hexdigest(),
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [ROOT / 'src/neutralize.py', settings_path, factors_path, ROOT / 'src/evaluate.py']},
        'final_holdout_scored': False})
    summaries, diagnostics, intervals, common_rows = [], [], [], []
    for entity, signal in signals.items():
        print(f'Risk projection: {entity}', flush=True)
        frame = exposures.assign(score=signal, label=labels)
        projected, daily = {}, {}
        common_pairs = None
        for mode in settings['variants']:
            values = []
            for day, group in frame.groupby(level='datetime'):
                residual, stats = project_day(group, mode, settings['roundoff_relative_tolerance'])
                values.append(residual)
                eligible = group[['score', 'industry', 'log_size']].replace([np.inf, -np.inf], np.nan).dropna().index
                diagnostics.append({'entity': entity, 'variant': mode, 'datetime': day,
                                    'future_labels_unknown_among_projection_rows': int(group.loc[eligible, 'label'].isna().sum()), **stats})
            projected[mode] = pd.concat(values).sort_index()
            scores = pd.DataFrame({'score': projected[mode], 'label': labels})
            directory = destination / entity / mode
            metrics = evaluate(scores, directory)
            pairs = scores.dropna().index
            if common_pairs is None:
                common_pairs = pairs
            elif not common_pairs.equals(pairs):
                raise ValueError('Risk variants changed evaluated stock/date pairs')
            daily[mode] = pd.read_csv(directory / 'daily_ic.csv', index_col=0)
            summaries.append({'entity': entity, 'variant': mode, 'ic': metrics['ic']['mean'],
                               'rank_ic': metrics['rank_ic']['mean'], 'pairs': metrics['evaluated_pairs'],
                               'defined_days': metrics['rank_ic']['days'], 'constant_dates': metrics['constant_prediction_dates']})
        pd.DataFrame({**projected, 'label': labels}).to_parquet(destination / entity / 'projected_signals.parquet')
        for metric in ['ic', 'rank_ic']:
            panel = pd.DataFrame({mode: table[metric] for mode, table in daily.items()})
            common = panel.dropna()
            if common.empty:
                raise ValueError('No common defined risk-projection dates')
            common.to_csv(destination / entity / f'common_daily_{metric}.csv')
            for mode in settings['variants']:
                common_rows.append({'entity': entity, 'variant': mode, 'metric': metric,
                                    'mean': float(common[mode].mean()), 'days': len(common)})
            for mode in settings['variants'][1:]:
                paired = panel[['raw', mode]].dropna()
                difference = (paired[mode] - paired['raw']).to_numpy()
                uncertainty = settings['uncertainty']
                for block in uncertainty['block_lengths']:
                    interval = paired_block_interval(difference, block, uncertainty['repetitions'], uncertainty['confidence'], config['seed'])
                    intervals.append({'entity': entity, 'variant': mode, 'metric': metric, **interval})
    for name, rows in [('summary', summaries), ('projection_diagnostics', diagnostics),
                       ('paired_differences', intervals), ('common_date_comparison', common_rows)]:
        pd.DataFrame(rows).to_csv(destination / f'{name}.csv', index=False)
    summary = pd.DataFrame(common_rows).query("metric == 'rank_ic'")
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    selected = summary[summary['entity'].str.startswith('model_')]
    selected.pivot(index='entity', columns='variant', values='mean')[settings['variants']].plot.bar(ax=ax)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_title('Development daily RankIC on common dates within each model; risk diagnostic only')
    ax.tick_params(axis='x', rotation=25)
    ax.set_ylabel('Mean daily RankIC')
    fig.savefig(destination / 'neutralization.png', dpi=160)
    plt.close(fig)
    save_json(destination / 'audit.json', {'passed': True, 'entities': len(signals), 'variants': settings['variants'],
        'future_labels_used_for_projection': False, 'same_pairs_across_variants': True,
        'max_orthogonality_error': float(pd.DataFrame(diagnostics)['orthogonality_error'].max()),
        'minimum_residual_dof': int(pd.DataFrame(diagnostics).query("variant == 'industry_size'")['residual_dof'].min()),
        'final_holdout_scored': False,
        'limitations': ['Fixed vendor industry snapshot, not certified database vintage', 'Turnover-derived float-cap proxy, not total cap',
                       'Small cohort and singleton industries reduce residual degrees of freedom',
                       'OLS orthogonality concerns the full projection cross-section, not portfolio holdings or causal alpha',
                       'Exploratory multiple comparisons; constant dates remain undefined, no test-driven sign flipping']})
    save_json(ROOT / 'results/neutralization/latest.json', {'directory': str(destination)})
    print(selected.to_string(index=False))
    print(json.dumps({'directory': str(destination), 'entities': len(signals)}, indent=2))


if __name__ == '__main__':
    main()
