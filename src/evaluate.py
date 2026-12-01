"""Evaluate daily cross-sectional correlations using the official Qlib function."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qlib.contrib.eva.alpha import calc_ic


def describe(series: pd.Series) -> dict:
    """Report descriptive mean/std and nonannualized ICIR; not a significance test."""
    valid = series.dropna()
    deviation = float(valid.std(ddof=1)) if len(valid) > 1 else None
    mean = float(valid.mean()) if len(valid) else None
    return {'days': len(valid), 'mean': mean, 'std': deviation,
            'icir': mean / deviation if deviation is not None and deviation > 0 else None}


def evaluate(scores: pd.DataFrame, directory: Path, scope: str = 'a small development cohort') -> dict:
    """Score matched finite prediction/realized-return pairs with >=3 stocks/date.

    scores: datetime/instrument MultiIndex; columns score and label (raw returns).
    Saves daily correlations/counts and yearly descriptive statistics.
    """
    if not scores.index.is_unique:
        raise ValueError('Duplicate prediction keys')
    paired = scores[['score', 'label']].replace([np.inf, -np.inf], np.nan).dropna()
    counts = paired.groupby(level='datetime').size()
    paired = paired.loc[paired.index.get_level_values('datetime').isin(counts.index[counts >= 3])]
    if paired.empty:
        raise ValueError('No dates with at least three prediction/return pairs')
    ic, rank_ic = calc_ic(paired['score'], paired['label'])
    # Floating-point centering can give a constant column a tiny nonzero variance.
    # Its mathematical correlation is undefined regardless of the library result.
    unique = paired[['score', 'label']].groupby(level='datetime').nunique()
    defined = unique.gt(1).all(axis=1)
    ic, rank_ic = ic.where(defined), rank_ic.where(defined)
    daily = pd.DataFrame({'ic': ic, 'rank_ic': rank_ic, 'pairs': counts.reindex(ic.index)})
    directory.mkdir(parents=True, exist_ok=True)
    daily.to_csv(directory / 'daily_ic.csv')
    report = {
        'prediction_rows': len(scores), 'finite_label_rows': int(scores['label'].notna().sum()),
        'evaluated_pairs': len(paired), 'min_pairs_per_day': int(daily['pairs'].min()),
        'max_pairs_per_day': int(daily['pairs'].max()),
        'evaluation_dates': len(daily),
        'constant_prediction_dates': int(paired['score'].groupby(level='datetime').nunique().le(1).sum()),
        'constant_label_dates': int(paired['label'].groupby(level='datetime').nunique().le(1).sum()),
        'undefined_ic_dates': int(ic.isna().sum()),
        'undefined_rank_ic_dates': int(rank_ic.isna().sum()),
        'ic': describe(ic), 'rank_ic': describe(rank_ic),
        'yearly': {str(year): {'ic': describe(group['ic']), 'rank_ic': describe(group['rank_ic'])}
                   for year, group in daily.groupby(daily.index.year)},
        'interpretation': f'Descriptive correlations on {scope}; no profitability or significance claim.',
    }
    (directory / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_parquet(args.run_directory / 'predictions.parquet'), args.run_directory), indent=2))
