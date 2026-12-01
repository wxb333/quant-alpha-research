"""Predeclared market-state and walk-forward experiments using public Qlib APIs."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from qlib.contrib.model.gbdt import LGBModel
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.workflow import R
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.compare_models import paired_block_interval, static_dataset
from src.dataset import ROOT, build_dataset
from src.evaluate import describe, evaluate


def safe_signal_days(calendar: pd.DatetimeIndex, start: str, stop: str,
                     horizon: int = 2) -> pd.DatetimeIndex:
    """Keep signals in [start, stop) whose last label price is strictly before stop."""
    if horizon < 1 or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError('Require a positive horizon and sorted unique calendar')
    label_end = pd.Series(calendar, index=calendar).shift(-horizon)
    mask = (calendar >= pd.Timestamp(start)) & (calendar < pd.Timestamp(stop))
    return calendar[mask & label_end.lt(pd.Timestamp(stop)).to_numpy()]


def market_states(close: pd.Series, train_start: str, train_end: str) -> tuple:
    """Twenty trailing returns through t-1; freeze threshold using training dates."""
    returns = close.pct_change(fill_method=None)
    volatility = returns.rolling(20, min_periods=20).std(ddof=1).shift(1) * np.sqrt(252)
    threshold = float(volatility.loc[train_start:train_end].median())
    if not np.isfinite(threshold):
        raise ValueError('No finite training volatility threshold')
    states = pd.Series(np.where(volatility.gt(threshold), 'high', 'low'), index=close.index)
    states = states.where(volatility.notna())
    return pd.DataFrame({'close': close, 'lagged_volatility': volatility, 'state': states}), threshold


def state_block_interval(values: np.ndarray, high: np.ndarray, block_length: int,
                         repetitions: int, confidence: float, seed: int) -> dict:
    """Resample whole date blocks, retaining state/value pairing and group counts."""
    values, high = np.asarray(values, dtype=float), np.asarray(high, dtype=bool)
    if (len(values) < block_length or values.shape != high.shape or values.ndim != 1 or
            not np.isfinite(values).all() or not high.any() or high.all()):
        raise ValueError('Require both states and enough finite chronological observations')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values), (repetitions, math.ceil(len(values) / block_length)))
    indices = ((starts[:, :, None] + np.arange(block_length)) % len(values)).reshape(repetitions, -1)[:, :len(values)]
    sampled, groups = values[indices], high[indices]
    n_high = groups.sum(axis=1)
    usable = (n_high > 0) & (n_high < len(values))
    sampled, groups, n_high = sampled[usable], groups[usable], n_high[usable]
    if len(sampled) < repetitions * 0.9:
        raise ValueError('Too few resamples containing both market states')
    differences = ((sampled * groups).sum(axis=1) / n_high -
                   (sampled * ~groups).sum(axis=1) / (len(values) - n_high))
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(differences, [tail, 1 - tail])
    return {'mean_difference': float(values[high].mean() - values[~high].mean()),
            'lower': float(lower), 'upper': float(upper), 'days': len(values),
            'high_days': int(high.sum()), 'low_days': int((~high).sum()),
            'block_length': block_length, 'repetitions': repetitions,
            'usable_resamples': int(usable.sum()), 'confidence': confidence}


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def fit_window(features: pd.DataFrame, learned: pd.Series, raw: pd.Series,
               calendar: pd.DatetimeIndex, segments: dict, parameters: dict,
               directory: Path, fixed_rounds: int = None, include_error_diagnostics: bool = True) -> tuple:
    """Train-only sklearn processing + official LGBModel; save every fold's audit."""
    directory.mkdir(parents=True, exist_ok=False)
    dates = features.index.get_level_values('datetime')
    indices, audit = {}, {}
    label_end = pd.Series(calendar, index=calendar).shift(-2)
    for name in ['train', 'valid']:
        start, stop = segments[name]
        label_stop = segments.get(name + '_label_stop', stop)
        safe = safe_signal_days(calendar, start, label_stop)
        safe = safe[safe < pd.Timestamp(stop)]
        eligible = dates.isin(safe) & learned.notna().to_numpy()
        index = features.index[eligible]
        if len(index) == 0:
            raise ValueError(f'Empty {name} fold')
        used_days = pd.DatetimeIndex(index.get_level_values('datetime').unique())
        indices[name] = index
        latest_price = label_end.loc[used_days].max()
        if latest_price >= pd.Timestamp(label_stop):
            raise ValueError('Unobservable label reached a fold boundary')
        audit[name] = {'requested_start': start, 'exclusive_stop': stop, 'exclusive_label_stop': label_stop, 'rows': len(index),
                       'first_signal': str(used_days.min().date()), 'last_signal': str(used_days.max().date()),
                       'last_label_price': str(latest_price.date()),
                       'purged_calendar_days': int(((calendar >= pd.Timestamp(start)) & (calendar < pd.Timestamp(stop))).sum() - len(safe))}
    start, stop = segments['test']
    indices['test'] = features.index[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(stop))]
    if len(indices['test']) == 0 or pd.Timestamp(segments['valid'][1]) > pd.Timestamp(start):
        raise ValueError('Empty prediction block or validation extends into prediction')
    selected = features.loc[indices['train'].append(indices['valid']).append(indices['test'])].sort_index()
    transform = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
    transform.fit(features.loc[indices['train']].astype(np.float64))
    transformed = pd.DataFrame(transform.transform(selected.astype(np.float64)),
                               index=selected.index, columns=features.columns)
    if not np.isfinite(transformed.to_numpy()).all():
        raise ValueError('Nonfinite processed fold features')
    imputer, scaler = transform.steps[0][1], transform.steps[1][1]
    pd.DataFrame({'feature': features.columns, 'median': imputer.statistics_,
                  'mean': scaler.mean_, 'scale': scaler.scale_}).to_csv(directory / 'preprocessing.csv', index=False)
    qlib_segments = {name: (str(index.get_level_values('datetime').min().date()),
                            str(index.get_level_values('datetime').max().date()))
                     for name, index in indices.items()}
    dataset = static_dataset(transformed, learned.reindex(transformed.index), qlib_segments)
    for name in ['train', 'valid']:
        actual = dataset.prepare(name, col_set=['feature', 'label'], data_key=DataHandlerLP.DK_L).dropna().index
        if not actual.equals(indices[name]):
            raise ValueError('Qlib fold selection changed training/validation eligibility')
    model = LGBModel(loss='mse', **parameters)
    history = {}
    fit_options = {} if fixed_rounds is None else {'num_boost_round': fixed_rounds, 'early_stopping_rounds': 0}
    model.fit(dataset, evals_result=history, verbose_eval=0, **fit_options)
    prediction = model.predict(dataset, segment='test').reindex(indices['test'])
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite fold predictions')
    scores = pd.DataFrame({'score': prediction, 'label': raw.reindex(prediction.index)})
    if include_error_diagnostics:
        scores['normalized_label'] = learned.reindex(prediction.index)
        scores['squared_error'] = (scores['score'] - scores['normalized_label']) ** 2
    scores.to_parquet(directory / 'predictions.parquet')
    model.model.save_model(str(directory / 'model.txt'))
    importance = pd.DataFrame({'feature': features.columns,
                               'gain': model.model.feature_importance(importance_type='gain')})
    importance = importance.sort_values(['gain', 'feature'], ascending=[False, True])
    importance.to_csv(directory / 'importance.csv', index=False)
    audit.update({'prediction_rows': len(scores), 'prediction_start': str(prediction.index.get_level_values('datetime').min().date()),
                  'prediction_end': str(prediction.index.get_level_values('datetime').max().date()),
                  'best_iteration': int(model.model.best_iteration), 'actual_iterations': int(model.model.current_iteration()),
                  'fixed_rounds': fixed_rounds, 'feature_count': len(features.columns),
                  'positive_gain_features': int(importance['gain'].gt(0).sum()), 'history': history})
    save_json(directory / 'fold.json', audit)
    return scores, importance, audit


def rank_contributions(scores: pd.DataFrame, directory: Path) -> None:
    """Decompose mean daily Spearman correlation into stock contributions, not causes."""
    paired = scores[['score', 'label']].dropna()
    unique = paired.groupby(level='datetime').nunique()
    counts = paired.groupby(level='datetime').size()
    usable = unique.gt(1).all(axis=1) & counts.ge(3)
    paired = paired.loc[paired.index.get_level_values('datetime').isin(usable.index[usable])]
    ranks = paired.groupby(level='datetime').rank()
    grouped = ranks.groupby(level='datetime')
    standardized = (ranks - grouped.transform('mean')) / grouped.transform('std')
    products = standardized['score'] * standardized['label']
    count = products.groupby(level='datetime').transform('size')
    contribution = (products / (count - 1)).dropna()
    days = contribution.index.get_level_values('datetime').nunique()
    table = contribution.groupby(level='instrument').agg(['sum', 'count'])
    table['mean_daily_rank_ic_contribution'] = table['sum'] / days
    table['defined_dates'] = days
    table.sort_values('mean_daily_rank_ic_contribution').to_csv(directory / 'stock_rank_contributions.csv')
    daily_mean = contribution.groupby(level='datetime').sum().mean()
    if not np.isclose(table['mean_daily_rank_ic_contribution'].sum(), daily_mean, atol=1e-12):
        raise ValueError('Stock correlation contribution decomposition failed')
    expected = json.loads((directory / 'metrics.json').read_text())['rank_ic']['mean']
    if not np.isclose(daily_mean, expected, atol=1e-10):
        raise ValueError('Stock contributions differ from official evaluated mean RankIC')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', default='configs/robustness.yaml')
    parser.add_argument('--reference-run', help='Existing controlled comparison; defaults to its latest successful run')
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / args.protocol).read_text(encoding='utf-8'))
    reference = Path(args.reference_run) if args.reference_run else Path(json.loads((ROOT / 'results/comparison_research/latest.json').read_text())['directory'])
    reference_protocol = json.loads((reference / 'protocol.json').read_text())
    reference_summary = json.loads((reference / 'summary.json').read_text())
    if (reference / 'superseded.json').exists() or 'training_label_filter' not in reference_summary:
        raise ValueError('Reference comparison must be rerun with explicit training-label filtering')
    base, config, _ = build_dataset(settings['data_config'])
    if reference_protocol['baseline'] != config or reference_protocol['research_protocol'] != settings:
        raise ValueError('Reference comparison used a different data/research protocol')
    calendar = pd.DatetimeIndex(D.calendar())
    frame = base.handler.fetch(col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
    features, raw = frame['feature'], frame['label']['LABEL0']
    learned = base.handler.fetch(col_set='label', data_key=DataHandlerLP.DK_L).iloc[:, 0].reindex(features.index)
    benchmark = pd.read_csv(ROOT / config['data']['directory'] / 'raw/benchmark.csv', parse_dates=['date']).set_index('date')['close']
    states, threshold = market_states(benchmark, *config['segments']['train'])
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/robustness' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    states.to_csv(destination / 'market_states.csv')
    source = ROOT / config['data']['directory'] / 'manifest.json'
    paths = [Path(__file__), ROOT / 'src/dataset.py', ROOT / 'src/compare_models.py', ROOT / 'src/evaluate.py', ROOT / settings['data_config'], ROOT / args.protocol]
    save_json(destination / 'protocol.json', {'settings': settings, 'data_config': config,
              'reference_run': str(reference), 'volatility_threshold': threshold,
              'source_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'implementation_choices': {'top_gain_ties': 'feature name ascending; include zero-gain ties and report their count',
                 'rolling_schedule': 'calendar quarters; six months validation and preceding three years training',
                 'state_interval': 'date-block resampling retaining state/value pairing; group means recomputed per draw'},
              'final_holdout_scored': False})
    test_start, test_end = map(pd.Timestamp, config['segments']['test'])
    static_segments = {name: (start, str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()))
                       for name, (start, end) in config['segments'].items()}
    static_segments['train_label_stop'] = config['segments']['valid'][0]
    static_segments['valid_label_stop'] = config['segments']['test'][0]
    saved, gains, folds = {}, {}, []
    with R.start(experiment_name='market_state_robustness', recorder_name=identifier, uri=(ROOT / 'mlruns').as_uri()):
        print('Static all-158 reference', flush=True)
        score, gain, audit = fit_window(features, learned, raw, calendar, static_segments, config['model'], destination / 'static/fold')
        original = pd.read_parquet(reference / 'alpha158/lightgbm/test/predictions.parquet')
        pd.testing.assert_series_equal(score['label'], original['label'], check_exact=True)
        max_change = float((score['score'] - original['score']).abs().max())
        if max_change > 1e-12:
            raise ValueError(f'Static reference predictions changed: {max_change}')
        saved['static'], gains['static'] = score, [gain]
        folds.append({'model': 'static', 'fold': 'static', **audit})
        top_features = gain.head(40)['feature'].tolist()
        print('Static training-gain top-40 ablation', flush=True)
        score, selected_gain, audit = fit_window(features[top_features], learned, raw, calendar, static_segments,
                                                config['model'], destination / 'top40/fold')
        saved['top40'], gains['top40'] = score, [selected_gain]
        folds.append({'model': 'top40', 'fold': 'static', **audit})
        static_rounds = folds[0]['actual_iterations']
        quarters = pd.period_range(test_start, test_end, freq='Q')
        for method in ['rolling', 'expanding', 'rolling_fixed_rounds']:
            parts, gains[method] = [], []
            for quarter in quarters:
                predict_start = max(test_start, quarter.start_time)
                predict_stop = min(test_end + pd.Timedelta(days=1), quarter.end_time.normalize() + pd.Timedelta(days=1))
                valid_start = quarter.start_time - pd.DateOffset(months=6)
                train_start = (pd.Timestamp(config['segments']['train'][0]) if method == 'expanding'
                               else valid_start - pd.DateOffset(years=3))
                segments = {'train': (str(train_start.date()), str(valid_start.date())),
                            'valid': (str(valid_start.date()), str(quarter.start_time.date())),
                            'test': (str(predict_start.date()), str(predict_stop.date()))}
                print(f'{method}: {quarter}', flush=True)
                score, gain, audit = fit_window(features, learned, raw, calendar, segments, config['model'],
                                                destination / method / str(quarter),
                                                static_rounds if method == 'rolling_fixed_rounds' else None)
                parts.append(score)
                gains[method].append(gain)
                folds.append({'model': method, 'fold': str(quarter), **audit})
            saved[method] = pd.concat(parts).sort_index()
    # No model is selected from these development results.
    save_json(destination / 'folds.json', {'folds': folds})
    summaries, daily, breakdown, stability, errors = [], {}, [], [], []
    for name, scores in saved.items():
        directory = destination / name
        if not scores.index.equals(saved['static'].index):
            raise ValueError('Walk-forward prediction keys differ from static reference')
        pd.testing.assert_series_equal(scores['label'], saved['static']['label'], check_exact=True)
        scores.to_parquet(directory / 'predictions.parquet')
        metrics = evaluate(scores, directory)
        daily[name] = pd.read_csv(directory / 'daily_ic.csv', index_col=0, parse_dates=True)
        summaries.append({'model': name, 'ic': metrics['ic']['mean'], 'rank_ic': metrics['rank_ic']['mean'],
                          'days': metrics['rank_ic']['days'], 'constant_dates': metrics['constant_prediction_dates']})
        joined = daily[name].join(states[['state']])
        for grouping, keys in [('year', joined.index.year), ('quarter', joined.index.to_period('Q').astype(str)), ('state', joined['state'])]:
            for key, group in joined.groupby(keys):
                for metric in ['ic', 'rank_ic']:
                    breakdown.append({'model': name, 'grouping': grouping, 'group': str(key), 'metric': metric, **describe(group[metric])})
        previous = None
        for number, gain in enumerate(gains[name]):
            current = set(gain.head(20)['feature'])
            stability.append({'model': name, 'refit': number, 'positive_gain_features': int(gain['gain'].gt(0).sum()),
                              'zero_gain_in_top20': int(gain.head(20)['gain'].eq(0).sum()),
                              'top20_jaccard_previous': None if previous is None else len(current & previous) / len(current | previous)})
            previous = current
        worst = scores['squared_error'].groupby(level='datetime').mean().nlargest(10)
        errors.extend({'model': name, 'date': str(day.date()), 'normalized_label_mse': float(value)} for day, value in worst.items())
        rank_contributions(scores, directory)
    common_rows = []
    for metric in ['ic', 'rank_ic']:
        panel = pd.concat({name: table[metric] for name, table in daily.items()}, axis=1)
        common = panel.dropna()
        common.to_csv(destination / f'common_daily_{metric}.csv')
        for name in panel:
            common_rows.append({'model': name, 'metric': metric, 'mean': float(common[name].mean()),
                                'common_days': len(common), 'own_defined_days': int(panel[name].notna().sum())})
    intervals, uncertainty = [], settings['uncertainty']
    blocks = [uncertainty['primary_block_length']] + uncertainty['sensitivity_block_lengths']
    contrasts = [('rolling', 'static'), ('expanding', 'static'), ('rolling_fixed_rounds', 'static'),
                 ('top40', 'static'), ('rolling', 'expanding'), ('rolling', 'rolling_fixed_rounds')]
    for left, right in contrasts:
        paired = daily[left][['ic', 'rank_ic']].join(daily[right][['ic', 'rank_ic']], lsuffix='_left', rsuffix='_right')
        for metric in ['ic', 'rank_ic']:
            delta = (paired[metric + '_left'] - paired[metric + '_right']).dropna().to_numpy()
            for block in blocks:
                interval = paired_block_interval(delta, block, uncertainty['repetitions'], uncertainty['interval'], config['seed'])
                intervals.append({'contrast': f'{left}_minus_{right}', 'metric': metric, **interval})
    static_daily = daily['static'].join(states[['state']]).dropna(subset=['state'])
    for metric in ['ic', 'rank_ic']:
        valid = static_daily.dropna(subset=[metric])
        for block in blocks:
            interval = state_block_interval(valid[metric].to_numpy(), valid['state'].eq('high').to_numpy(),
                                            block, uncertainty['repetitions'], uncertainty['interval'], config['seed'])
            intervals.append({'contrast': 'static_high_minus_low', 'metric': metric, **interval})
    tables = {'model_summary': summaries, 'common_date_comparison': common_rows, 'breakdowns': breakdown,
              'feature_stability': stability, 'largest_error_dates': errors, 'paired_differences': intervals}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(destination / f'{name}.csv', index=False)
    comparison = pd.DataFrame(common_rows).query("metric == 'rank_ic'").set_index('model')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    comparison['mean'].plot.bar(ax=axes[0], color='steelblue')
    axes[0].axhline(0, color='black', linewidth=0.7)
    axes[0].set_title('Common-date development mean RankIC')
    axes[0].tick_params(axis='x', rotation=30)
    state_table = pd.DataFrame(breakdown).query("grouping == 'state' and metric == 'rank_ic'")
    state_table.pivot(index='model', columns='group', values='mean').reindex(saved).plot.bar(ax=axes[1])
    axes[1].axhline(0, color='black', linewidth=0.7)
    axes[1].set_title('State-conditional RankIC; own defined dates')
    axes[1].tick_params(axis='x', rotation=30)
    fig.savefig(destination / 'robustness.png', dpi=160)
    plt.close(fig)
    save_json(destination / 'summary.json', {'passed': True, 'models': list(saved), 'folds': len(folds),
               'static_reference_max_prediction_difference': max_change, 'top40_features': top_features,
               'top40_zero_gain_features': int(gains['static'][0].head(40)['gain'].eq(0).sum()),
               'volatility_threshold': threshold, 'final_holdout_scored': False,
               'limitations': ['Development study, fixed historical cohort, no profitability claim',
                 'Undefined correlations remain missing; common-date and own-date coverage reported',
                 'Bootstrap blocks count common defined dates; calendar gaps and multiple comparisons limit inference',
                 'Predeclared walk-forward updates use past development-test labels only after observable; no independent final-test claim',
                 'Gain ties can make top-feature overlap arbitrary; zero-gain counts are reported']})
    save_json(ROOT / 'results/robustness/latest.json', {'directory': str(destination)})
    print(pd.DataFrame(common_rows).query("metric == 'rank_ic'").to_string(index=False))
    print(pd.DataFrame(intervals).query("metric == 'rank_ic' and block_length == 20").to_string(index=False))
    print(json.dumps({'directory': str(destination), 'folds': len(folds), 'threshold': threshold}, indent=2))


if __name__ == '__main__':
    main()
