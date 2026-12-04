"""Independently check saved training-length runs against caches and models."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hs300_baseline import boundary_audit, sha256
from src.hs300_selection import predict_segment, save_json
from src.dataset import ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    config, settings = protocol['config'], protocol['settings']
    original = json.loads((Path(protocol['baseline']) / 'run.json').read_text())
    cache = Path(original['feature_cache'])
    calendar = pd.DatetimeIndex(pd.read_csv(
        ROOT / config['data_directory'] / 'qlib/calendars/day.txt', header=None)[0])
    for name, digest in protocol['feature_cache_markers'].items():
        marker = cache / name
        assert sha256(marker) == digest
        metadata = json.loads(marker.read_text())
        assert sha256(marker.with_suffix('.parquet')) == metadata['parquet_sha256']
    table = pd.read_csv(directory / 'comparison.csv')
    common, reports = {}, []
    for name in settings['training_starts']:
        folder = directory / name
        fit = json.loads((folder / 'fit.json').read_text())
        assert sha256(folder / 'model.txt') == fit['model_sha256']
        assert fit['segments']['train'][0] == settings['training_starts'][name]
        expected = settings.get('segments', original['effective_segments'])
        for segment in ['valid', 'test']:
            assert fit['segments'][segment] == expected[segment]
        assert fit['segments']['train'][1] == expected['train'][1]
        assert boundary_audit(fit['segments'], calendar) == fit['boundaries']
        assert np.argmin(fit['history']['valid']['l2']) + 1 == fit['best_iteration']
        model = lgb.Booster(model_file=str(folder / 'model.txt'))
        assert model.num_feature() == 158
        names = json.loads((cache / '2020.json').read_text())['feature_names']
        for segment in ['valid', 'test']:
            saved = pd.read_parquet(folder / segment / 'predictions.parquet')
            recovered = predict_segment(model, cache, fit['segments'][segment], names)
            pd.testing.assert_frame_equal(saved, recovered, check_exact=False, rtol=1e-12, atol=1e-12)
            if segment in common:
                pd.testing.assert_series_equal(saved['label'], common[segment])
            else:
                common[segment] = saved['label']
            # Recompute Pearson and rank correlation via pandas, separately from Qlib calc_ic.
            grouped = saved.dropna().groupby(level='datetime')
            for metric, method in [('ic', 'pearson'), ('rank_ic', 'spearman')]:
                actual = grouped.apply(lambda g: g['score'].corr(g['label'], method=method))
                daily = pd.read_csv(folder / segment / 'daily_ic.csv', index_col=0, parse_dates=True)
                np.testing.assert_allclose(actual, daily[metric].reindex(actual.index), equal_nan=True, atol=1e-10)
                row = table.loc[(table['window'] == name) & (table['segment'] == segment)].iloc[0]
                np.testing.assert_allclose(actual.mean(), row[metric], atol=1e-12)
            reports.append({'window': name, 'segment': segment, 'rows': len(saved),
                            'best_iteration': fit['best_iteration']})
    save_json(directory / 'independent_audit.json', {'passed': True, 'checks': reports,
              'checked': ['model text recovery', 'cache hashes', 'same prediction keys and labels',
                          'purged label boundaries', 'validation MSE best iteration',
                          'independent daily Pearson/Spearman recomputation']})
    print(json.dumps({'passed': True, 'checks': reports}, indent=2))


if __name__ == '__main__':
    main()
