"""Train-only relevance and redundancy statistics; simple deterministic selectors."""

import numpy as np
import pandas as pd


def training_statistics(frame: pd.DataFrame, minimum_pairs: int = 20,
                        minimum_coverage: float = 0.8) -> tuple:
    """Return daily ICs, feature quality and pairwise redundancy on supplied train rows.

    frame: Qlib feature/label/target columns; datetime/instrument index. Label is
    raw future return; target is the official normalized learning label.
    Pairwise Spearman ranks are calculated on each joint nonmissing sample.
    """
    frame = frame.loc[frame[('target', 'LABEL0')].notna()]
    names = frame['feature'].columns.tolist()
    total = np.zeros((len(names), len(names)), dtype=float)
    count = np.zeros_like(total)
    records = []
    for day, group in frame.groupby(level='datetime', sort=True):
        features = group['feature'].replace([np.inf, -np.inf], np.nan)
        combined = features.copy()
        combined['__future_return__'] = group[('label', 'LABEL0')].to_numpy()
        correlation = combined.corr(method='spearman', min_periods=minimum_pairs)
        daily = correlation.loc[names, '__future_return__'].rename(day)
        records.append(daily)
        values = correlation.loc[names, names].to_numpy()
        finite = np.isfinite(values)
        total += np.where(finite, np.abs(values), 0)
        count += finite
    daily_ic = pd.DataFrame(records)
    daily_ic.index.name = 'datetime'
    quality = pd.DataFrame({'mean_rank_ic': daily_ic.mean(),
                            'defined_days': daily_ic.count()})
    quality['coverage'] = quality['defined_days'] / len(daily_ic)
    quality['relevance'] = quality['mean_rank_ic'].abs()
    quality['eligible'] = quality['coverage'].ge(minimum_coverage) & quality['relevance'].notna()
    redundancy = np.divide(total, count, out=np.ones_like(total), where=count > 0)
    return daily_ic, quality, pd.DataFrame(redundancy, index=names, columns=names)


def ranked_names(values: pd.Series) -> list:
    """Descending finite score, ascending feature name for exact ties."""
    finite = values.dropna()
    return sorted(finite.index, key=lambda name: (-float(finite[name]), name))


def redundancy_aware(quality: pd.Series, redundancy: pd.DataFrame,
                     k: int, penalty: float) -> list:
    """Greedy mRMR-inspired subset; lambda=0 exactly recovers relevance ranking.

    Selection score q_j * (1 - lambda * mean_{s in S} |rho_js|).
    q and rho are train-only statistics, not estimates of conditional alpha.
    """
    if not 0 <= penalty <= 1 or not 0 < k <= len(quality):
        raise ValueError('Invalid K or redundancy penalty')
    selected = []
    for _ in range(k):
        remaining = quality.drop(index=selected)
        if selected:
            remaining = remaining * (1 - penalty * redundancy.loc[remaining.index, selected].mean(axis=1))
        selected.append(ranked_names(remaining)[0])
    return selected
