"""Bounded Full-158 workflow check using the audited historical HS300 universe.

Uses public Alpha158 / DatasetH / LGBModel interfaces without changing the provider.
The --full mode extracts reusable annual chunks in separate bounded processes.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.model.gbdt import LGBModel
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import StaticDataLoader
from qlib.workflow import R

from src.dataset import ActiveSignalFilter, ROOT
from src.evaluate import evaluate


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boundary_audit(segments: dict, calendar: pd.DatetimeIndex) -> dict:
    """Require both future close dates to precede the next segment."""
    report = {}
    names = ['train', 'valid', 'test']
    for i, name in enumerate(names):
        start, end = map(pd.Timestamp, segments[name])
        dates = calendar[(calendar >= start) & (calendar <= end)]
        if dates.empty or calendar.get_loc(dates[-1]) + 2 >= len(calendar):
            raise ValueError(f'Empty segment or unavailable future prices: {name}')
        last_label = calendar[calendar.get_loc(dates[-1]) + 2]
        if i < 2 and last_label >= pd.Timestamp(segments[names[i + 1]][0]):
            raise ValueError(f'Overlapping label at {name} boundary')
        report[name] = {'signal_dates': len(dates),
                        'last_signal': str(dates[-1].date()),
                        'last_label_price': str(last_label.date())}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Run the full configured date range')
    args = parser.parse_args()
    config_path = ROOT / 'configs/hs300_full158.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    directory = ROOT / config['data_directory']
    verification_path = directory / 'verification.json'
    verification = json.loads(verification_path.read_text(encoding='utf-8'))
    if not verification['passed'] or sha256(directory / 'prices_manifest.json') != verification['acquisition_manifest_sha256']:
        raise ValueError('Data acquisition manifest is not the audited version')
    # Recheck every source file in the existing audit, rather than trusting a flag.
    for relative, expected in verification['source_sha256'].items():
        if sha256(directory / relative) != expected:
            raise ValueError(f'Audited input changed: {relative}')
    if importlib.metadata.version('pyqlib') != '0.9.7':
        raise ValueError('This workflow was checked against pyqlib 0.9.7')
    if args.full:
        full_baseline(config, verification_path)
        return
    segments = {key: [str(x) for x in values] for key, values in config['smoke_segments'].items()}
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    qlib.init(provider_uri=str(directory / 'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None, mem_cache_size_limit=100)
    boundaries = boundary_audit(segments, pd.DatetimeIndex(D.calendar()))
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/hs300_full158_smoke' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    print(f'Extracting all historical index members for {segments}; output={destination}', flush=True)
    handler = Alpha158(
        instruments=config['market'], start_time=segments['train'][0],
        end_time=segments['test'][1], fit_start_time=segments['train'][0],
        fit_end_time=segments['train'][1], infer_processors=[ActiveSignalFilter()],
        label=([config['label']], ['LABEL0']),
    )
    dataset = DatasetH(handler=handler, segments=segments)
    names = dataset.prepare('train', col_set='feature').columns
    if len(names) != 158:
        raise ValueError(f'Expected 158 features, got {len(names)}')
    counts = {name: len(dataset.prepare(name, data_key=DataHandlerLP.DK_L)) for name in segments}
    model = LGBModel(**config['model'], seed=config['seed'])
    with R.start(experiment_name='hs300_full158_smoke', recorder_name=identifier,
                 uri=(ROOT / 'mlruns').as_uri()):
        history = {}
        model.fit(dataset, evals_result=history, verbose_eval=50)
        predictions = model.predict(dataset).rename('score')
        if not np.isfinite(predictions).all() or not predictions.index.is_unique:
            raise ValueError('Invalid predictions')
        labels = dataset.prepare('test', col_set='label', data_key=DataHandlerLP.DK_R).iloc[:, 0]
        scores = pd.concat([predictions, labels.reindex(predictions.index).rename('label')], axis=1)
        scores.to_parquet(destination / 'predictions.parquet')
        metrics = evaluate(scores, destination, scope='short-date, historical HS300 workflow smoke test')
        model.model.save_model(str(destination / 'model.txt'))
        pd.DataFrame({'feature': names, 'gain': model.model.feature_importance('gain')}).to_csv(
            destination / 'feature_importance.csv', index=False)
        metadata = {
            'scope': 'SMOKE ONLY; no economic effectiveness or benchmark reproduction claim',
            'config': config, 'effective_segments': segments, 'boundaries': boundaries,
            'learning_rows': counts, 'features': len(names),
            'unique_predicted_stocks': scores.index.get_level_values('instrument').nunique(),
            'best_iteration': model.model.best_iteration, 'history': history,
            'verification_sha256': sha256(verification_path),
            'code_sha256': {p: sha256(ROOT / p) for p in [
                'src/hs300_baseline.py', 'src/evaluate.py', 'src/dataset.py', 'configs/hs300_full158.yaml']},
            'versions': {p: importlib.metadata.version(p) for p in ['pyqlib', 'lightgbm', 'numpy', 'pandas']},
            'backtest_run': False,
            'deviations': ['BaoStock data with weekly conservative membership',
                           'short dates; active-signal filter and purged split boundaries',
                           '2 CPU threads, fixed seed and deterministic column-wise training',
                           'single run rather than official 20-seed benchmark'],
        }
        (destination / 'run.json').write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False), encoding='utf-8')
    print(json.dumps({'output': str(destination), 'learning_rows': counts,
                      'best_iteration': model.model.best_iteration, 'metrics': metrics}, indent=2), flush=True)


def cached_segment(cache: Path, dates: list) -> pd.DataFrame:
    """Read only the years and rows required by one time segment."""
    start, end = map(pd.Timestamp, dates)
    frames = []
    for year in range(start.year, end.year + 1):
        frame = pd.read_parquet(cache / f'{year}.parquet')
        frames.append(frame.loc[start:end])
    return pd.concat(frames).sort_index()


def learning_dataset(cache: Path, segments: dict, features: list = None) -> tuple:
    """Already-normalized official learning labels; no repeated preprocessing."""
    frames, counts = [], {}
    for name in ['train', 'valid']:
        raw = cached_segment(cache, segments[name])
        raw = raw.loc[raw[('target', 'LABEL0')].notna()]
        selected = raw['feature'] if features is None else raw['feature'][features]
        frames.append(pd.concat({'feature': selected, 'label': raw['target']}, axis=1))
        counts[name] = len(raw)
    frame = pd.concat(frames).sort_index()
    del raw, frames, selected
    handler = DataHandlerLP(data_loader=StaticDataLoader(frame), drop_raw=True)
    return DatasetH(handler=handler, segments={k: segments[k] for k in ['train', 'valid']}), counts


def full_baseline(config: dict, verification_path: Path) -> None:
    from src.hs300_features import ensure_cache
    directory = ROOT / config['data_directory']
    calendar = pd.DatetimeIndex(pd.read_csv(directory / 'qlib/calendars/day.txt', header=None)[0])
    segments = {k: [str(x) for x in v] for k, v in config['segments'].items()}
    boundaries = boundary_audit(segments, calendar)
    cache = ensure_cache(config)
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/hs300_full158' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    qlib.init(provider_uri=str(directory / 'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None, mem_cache_size_limit=100)
    dataset, counts = learning_dataset(cache, segments)
    names = dataset.prepare('train', col_set='feature').columns.tolist()
    model = LGBModel(**config['model'], seed=config['seed'])
    with R.start(experiment_name='hs300_full158', recorder_name=identifier,
                 uri=(ROOT / 'mlruns').as_uri()):
        history = {}
        model.fit(dataset, evals_result=history, verbose_eval=50)
        model.model.save_model(str(destination / 'model.txt'))
        pd.DataFrame({'feature': names, 'gain': model.model.feature_importance('gain')}).to_csv(
            destination / 'feature_importance.csv', index=False)
        # Free training matrices before loading test years; the booster is sufficient.
        del dataset
        gc.collect()
        reports = {}
        for segment in ['valid', 'test']:
            pieces = []
            start, end = map(pd.Timestamp, segments[segment])
            for year in range(start.year, end.year + 1):
                frame = pd.read_parquet(cache / f'{year}.parquet').loc[start:end]
                score = pd.Series(model.model.predict(frame['feature'].values), index=frame.index, name='score')
                pieces.append(pd.concat([score, frame[('label', 'LABEL0')].rename('label')], axis=1))
                del frame
            scores = pd.concat(pieces).sort_index()
            output = destination / segment
            output.mkdir()
            scores.to_parquet(output / 'predictions.parquet')
            reports[segment] = evaluate(scores, output, scope='historical HS300 full-date retrospective workflow reproduction')
        metadata = {'config': config, 'effective_segments': segments, 'boundaries': boundaries,
                    'learning_rows': counts, 'features': len(names), 'best_iteration': model.model.best_iteration,
                    'history': history, 'feature_cache': str(cache), 'backtest_run': False,
                    'verification_sha256': sha256(verification_path),
                    'code_sha256': {p: sha256(ROOT / p) for p in ['src/hs300_baseline.py', 'src/hs300_features.py',
                                                               'src/dataset.py', 'src/evaluate.py', 'configs/hs300_full158.yaml']},
                    'feature_cache_markers': {p.name: sha256(p) for p in sorted(cache.glob('*.json'))},
                    'versions': {p: importlib.metadata.version(p) for p in ['pyqlib', 'lightgbm', 'numpy', 'pandas']},
                    'scope': 'Local-data workflow reproduction; not matching official dates or 20-seed table',
                    'test_status': 'Retrospective out-of-time comparison; previous small-cohort results already seen'}
        (destination / 'run.json').write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False), encoding='utf-8')
    (destination.parent / 'latest.json').write_text(json.dumps({'directory': str(destination)}), encoding='utf-8')
    print(json.dumps({'output': str(destination), 'learning_rows': counts,
                      'best_iteration': model.model.best_iteration, 'metrics': reports}, indent=2), flush=True)


if __name__ == '__main__':
    main()
