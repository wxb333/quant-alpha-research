"""Analyze predeclared factors with official Qlib expressions and IC functions."""

import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from qlib.contrib.eva.alpha import calc_ic
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import CSZScoreNorm

from src.dataset import ROOT, build_dataset
from src.evaluate import describe


def daily_correlations(score: pd.Series, label: pd.Series) -> pd.DataFrame:
    """Use Qlib IC on finite pairs with at least three securities per day."""
    pair = pd.DataFrame({'score': score, 'label': label}).replace([np.inf, -np.inf], np.nan).dropna()
    count = pair.groupby(level='datetime').size()
    pair = pair.loc[pair.index.get_level_values('datetime').isin(count.index[count >= 3])]
    if pair.empty:
        raise ValueError(f'No eligible pairs for factor {score.name}; check missing values and index alignment')
    ic, rank_ic = calc_ic(pair['score'], pair['label'])
    return pd.DataFrame({'ic': ic, 'rank_ic': rank_ic, 'pairs': count.reindex(ic.index)})


def check_custom_calculation(custom: pd.DataFrame, specification: dict, data_root) -> None:
    """Independently reconstruct expressions from the existing normalized CSV.

    pandas is used only as an audit, not as a replacement factor engine.
    """
    manifest = json.loads((data_root / 'manifest.json').read_text(encoding='utf-8'))
    days = pd.Index(pd.read_csv(data_root / 'raw/calendar.csv').query('is_trading_day == 1')['calendar_date'])
    for item in manifest['instruments']:
        symbol = item['code'].replace('.', '').upper()
        source = pd.read_csv(data_root / 'csv' / f'{symbol.lower()}.csv').set_index('date').reindex(days)
        close = source['close']
        expected = pd.DataFrame({
            'ILLIQ20': ((close / close.shift(1) - 1).abs() / (source['amount'] + 1)).rolling(20, min_periods=1).mean() * 1e8,
            'GAP5': (source['open'] / close.shift(1) - 1).rolling(5, min_periods=1).mean(),
        })
        observed = custom.xs(symbol, level='instrument').copy()
        observed.index = observed.index.strftime('%Y-%m-%d')
        for name in specification['custom']:
            # Qlib inputs are float32, so allow floating-point cancellation in small gaps.
            if not np.allclose(observed[name], expected.loc[observed.index, name], atol=2e-6, rtol=2e-4, equal_nan=True):
                raise ValueError(f'Custom expression reconstruction failed: {symbol} {name}')


def main() -> None:
    """Save factor exposure, raw/oriented IC and descriptive plots on frozen data."""
    dataset, config, boundaries = build_dataset()
    specification_path = ROOT / 'configs/factors.yaml'
    specification = yaml.safe_load(specification_path.read_text(encoding='utf-8'))
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/factors' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    # Persist definitions before querying custom features or calculating their IC.
    protocol = {'specification': specification, 'config': config, 'label_boundaries': boundaries,
                'specification_sha256': hashlib.sha256(specification_path.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256((ROOT / 'src/analyze_factors.py').read_bytes()).hexdigest()}
    (destination / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    frames = {name: dataset.prepare(name, col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
              for name in config['segments']}
    names = list(specification['custom'])
    custom = D.features(D.instruments('all'), [specification['custom'][name]['expression'] for name in names],
                        start_time=config['segments']['train'][0], end_time=config['segments']['test'][1])
    custom.columns = names
    check_custom_calculation(custom, specification, ROOT / config['data']['directory'])
    # DK_I carries raw labels here: only signal eligibility is an infer processor.
    combined = pd.concat(frames.values()).sort_index()
    custom = custom.reorder_levels(combined.index.names).sort_index()
    features = combined['feature'][list(specification['representatives'])].join(custom.reindex(combined.index))
    if features[names].notna().sum().eq(0).any():
        raise ValueError('Custom factor alignment produced an entirely missing column')
    labels = combined['label']['LABEL0']
    features = features.replace([np.inf, -np.inf], np.nan)
    features.to_parquet(destination / 'factor_exposures.parquet')
    multi = pd.concat({'feature': features.copy()}, axis=1)
    normalized = CSZScoreNorm(fields_group='feature')(multi.copy())['feature']
    daily_tables = []
    summary = []
    directions = {}
    max_normalization_difference = 0.0
    for factor in features:
        daily = daily_correlations(features[factor], labels)
        normalized_daily = daily_correlations(normalized[factor], labels)
        difference = (daily[['ic', 'rank_ic']] - normalized_daily[['ic', 'rank_ic']]).abs().max().max()
        if not np.isfinite(difference) or difference > 1e-6:
            raise ValueError(f'Cross-sectional normalization changed IC: {factor}')
        max_normalization_difference = max(max_normalization_difference, float(difference))
        train_start, train_end = config['segments']['train']
        train_rank = daily.loc[train_start:train_end, 'rank_ic'].mean()
        if not np.isfinite(train_rank):
            raise ValueError(f'No training RankIC: {factor}')
        direction = 1 if train_rank >= 0 else -1
        directions[factor] = direction
        daily['factor'] = factor
        daily_tables.append(daily.reset_index())
        for segment, (start, end) in config['segments'].items():
            selected = daily.loc[start:end]
            raw_ic, raw_rank = describe(selected['ic']), describe(selected['rank_ic'])
            values = features.loc[frames[segment].index, factor]
            summary.append({'factor': factor, 'segment': segment, 'train_direction': direction,
                            'raw_ic': raw_ic['mean'], 'raw_rank_ic': raw_rank['mean'],
                            'raw_icir': raw_ic['icir'], 'raw_rank_icir': raw_rank['icir'],
                            'oriented_ic': direction * raw_ic['mean'], 'oriented_rank_ic': direction * raw_rank['mean'],
                            'days': raw_rank['days'], 'missing_fraction': float(values.isna().mean())})
    table = pd.DataFrame(summary)
    table.to_csv(destination / 'factor_summary.csv', index=False)
    pd.concat(daily_tables, ignore_index=True).to_parquet(destination / 'daily_factor_ic.parquet', index=False)
    train_index = frames['train'].index
    # Mean of daily Spearman factor-exposure correlations, not a pooled correlation.
    training_features = features.loc[train_index]
    correlations = training_features.groupby(level='datetime').corr(method='spearman').groupby(level=1).mean()
    correlations = correlations.reindex(index=features.columns, columns=features.columns)
    correlations.to_csv(destination / 'training_exposure_correlations.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    pivot = table.pivot(index='factor', columns='segment', values='oriented_rank_ic').reindex(features.columns)
    pivot[['train', 'valid', 'test']].plot.bar(ax=axes[0])
    axes[0].axhline(0, color='black', linewidth=0.7)
    axes[0].set_title('Daily mean RankIC; signs fixed on training')
    axes[0].set_ylabel('Mean daily RankIC')
    axes[0].tick_params(axis='x', rotation=45)
    im = axes[1].imshow(correlations, vmin=-1, vmax=1, cmap='coolwarm')
    axes[1].set_xticks(range(len(features.columns)), features.columns, rotation=45, ha='right')
    axes[1].set_yticks(range(len(features.columns)), features.columns)
    axes[1].set_title('Training mean daily exposure correlations')
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    fig.savefig(destination / 'factor_diagnostics.png', dpi=160)
    plt.close(fig)
    report = {'passed': True, 'custom_formula_reconstruction': 'all instruments passed',
              'normalization_ic_max_difference': max_normalization_difference,
              'directions_learned_on_train_only': directions, 'directory': str(destination),
              'incremental_value': 'not established; requires model ablations',
              'industry_size_neutrality': 'not tested; required risk data not yet available',
              'final_holdout_scored': False}
    (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'results/factors/latest.json').write_text(json.dumps({'directory': str(destination)}, indent=2) + '\n', encoding='utf-8')
    print(table.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
