"""Verify train-only rankings, validation choices, saved models and predictions."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import ROOT
from src.feature_selection import ranked_names, redundancy_aware
from src.hs300_baseline import sha256
from src.hs300_selection import predict_segment, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=Path)
    study = parser.parse_args().study
    protocol = json.loads((study / 'protocol.json').read_text())
    for path, expected in protocol['source_sha256'].items():
        assert sha256(ROOT / path) == expected, path
    settings = protocol['settings']
    history = ROOT / settings['history_run']
    cache = ROOT / protocol['config']['data_directory'] / 'alpha158_hs300_cache'
    names = json.loads((cache / '2020.json').read_text())['feature_names']
    for name, expected in protocol['feature_cache_markers'].items():
        marker = cache / name
        assert sha256(marker) == expected
        assert sha256(marker.with_suffix('.parquet')) == json.loads(marker.read_text())['parquet_sha256']
    choices = json.loads((study / 'selection_freeze.json').read_text())['selection']
    checks, common = [], {}
    unique_total = 0
    for window in ['three_years', 'five_years', 'six_years']:
        directory = study / window
        fit_reference = json.loads((history / window / 'fit.json').read_text())
        quality = pd.read_csv(directory / 'train_factor_quality.csv', index_col=0)
        daily = pd.read_csv(directory / 'train_factor_rankic.csv', index_col=0, parse_dates=True)
        assert daily.index.min() >= pd.Timestamp(fit_reference['segments']['train'][0])
        assert daily.index.max() <= pd.Timestamp(fit_reference['segments']['train'][1])
        np.testing.assert_allclose(quality.mean_rank_ic, daily.mean().reindex(quality.index), atol=1e-12)
        np.testing.assert_allclose(quality.relevance, quality.mean_rank_ic.abs(), atol=1e-12)
        redundancy = pd.read_csv(directory / 'train_redundancy.csv', index_col=0)
        np.testing.assert_allclose(redundancy, redundancy.T, atol=1e-12)
        gain = pd.read_csv(directory / 'train_pilot_gain.csv', index_col=0)['gain']
        pilot = lgb.Booster(model_file=str(directory / 'train_gain_pilot.txt'))
        assert pilot.feature_name() == names
        np.testing.assert_allclose(gain.reindex(names), pilot.feature_importance('gain'))
        eligible = quality.loc[quality.eligible, 'relevance']
        candidate_file = json.loads((directory / 'candidates.json').read_text())
        rows = candidate_file['candidates']
        assert len(rows) == 21
        unique_total += candidate_file['unique_fits']
        for row in rows:
            if row['method'] == 'gain':
                selected = ranked_names(gain)[:row['k']]
            elif row['method'] == 'rankic':
                selected = ranked_names(eligible)[:row['k']]
            elif row['method'] == 'redundancy':
                selected = redundancy_aware(eligible, redundancy, row['k'], row['penalty'])
            else:
                selected = names
            assert row['features'] == [n for n in names if n in set(selected)]
            assert len(set(row['features'])) == row['k']
            fit = json.loads((study / row['artifact'] / 'fit.json').read_text())
            assert fit['learning_rows'] == fit_reference['learning_rows']
            assert fit['segments'] == fit_reference['segments']
            assert fit['best_iteration'] == int(np.argmin(fit['history']['valid']['l2'])) + 1
            assert sha256(study / row['artifact'] / 'model.txt') == fit['model_sha256']
        for method in ['full158', 'gain', 'rankic', 'redundancy']:
            winner = choices[f'{window}_{method}']
            assert winner == sorted([r for r in rows if r['method'] == method],
                                    key=lambda r: (-r['validation_ic'], r['k'], r['penalty']))[0]
            model = lgb.Booster(model_file=str(study / winner['artifact'] / 'model.txt'))
            for segment in ['valid', 'test']:
                folder = study / winner['artifact'] / segment
                saved = pd.read_parquet(folder / 'predictions.parquet')
                restored = predict_segment(model, cache, fit_reference['segments'][segment], winner['features'])
                pd.testing.assert_frame_equal(saved, restored, check_exact=False, rtol=1e-12, atol=1e-12)
                if segment in common:
                    pd.testing.assert_series_equal(saved.label, common[segment])
                common[segment] = saved.label
                metrics = json.loads((folder / 'metrics.json').read_text())
                for metric, correlation in [('ic', 'pearson'), ('rank_ic', 'spearman')]:
                    actual = saved.dropna().groupby(level='datetime').apply(
                        lambda g: g.score.corr(g.label, method=correlation))
                    np.testing.assert_allclose(actual.mean(), metrics[metric]['mean'], atol=1e-10)
            checks.append({'window': window, 'method': method, 'k': winner['k'], 'penalty': winner['penalty']})
    save_json(study / 'independent_selection_audit.json', {'passed': True, 'selected_checks': checks,
              'candidate_configurations': 63, 'unique_subsets_including_reused_full': unique_total,
              'checks': ['train-only dates', 'rankings reconstructed', 'pilot gain recovered',
                         'validation-only choices', 'common learning samples', 'early stopping',
                         'model recovery', 'common evaluation keys and labels', 'independent IC/RankIC']})
    print(json.dumps({'passed': True, 'models': len(checks), 'unique_subsets': unique_total}))


if __name__ == '__main__':
    main()
