"""Yearly official Alpha158 extraction, to bound memory and share identical data."""

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import Processor

from src.dataset import ROOT, ActiveSignalFilter
from src.hs300_baseline import sha256


class EventQuarantine(Processor):
    """Remove predeclared data-quality windows, not return-dependent outliers."""

    def __init__(self, windows: dict):
        self.windows = windows
        self.removed = 0

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        dates = frame.index.get_level_values('datetime')
        stocks = frame.index.get_level_values('instrument')
        keep = pd.Series(True, index=frame.index)
        for stock, (start, end) in self.windows.items():
            keep &= ~((stocks == stock) & (dates >= start) & (dates <= end))
        self.removed = int((~keep).sum())
        return frame.loc[keep]

    def readonly(self) -> bool:
        return True


def quarantine_windows(calendar: pd.DatetimeIndex, settings: dict) -> dict:
    windows = {}
    for stock, date in settings['events'].items():
        position = calendar.get_loc(pd.Timestamp(date))
        first = max(0, position - settings['before_sessions'])
        last = min(len(calendar) - 1, position + settings['after_sessions_including_event'] - 1)
        windows[stock] = (calendar[first], calendar[last])
    return windows


def cache_directory(config: dict) -> Path:
    return ROOT / config['data_directory'] / 'alpha158_hs300_cache'


def signature(config_path: Path, directory: Path) -> dict:
    return {'config_sha256': sha256(config_path),
            'verification_sha256': sha256(directory / 'verification.json'),
            'extractor_sha256': sha256(Path(__file__)),
            'signal_filter_sha256': sha256(ROOT / 'src/dataset.py')}


def extract_year(year: int) -> None:
    config_path = ROOT / 'configs/hs300_full158.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    directory = ROOT / config['data_directory']
    cache = cache_directory(config)
    cache.mkdir(exist_ok=True)
    parquet, marker = cache / f'{year}.parquet', cache / f'{year}.json'
    inputs = signature(config_path, directory)
    if marker.exists():
        metadata = json.loads(marker.read_text())
        if metadata['inputs'] != inputs or sha256(parquet) != metadata['parquet_sha256']:
            raise ValueError(f'Existing feature cache changed: {year}')
        print(f'{year}: verified existing feature cache', flush=True)
        return
    if parquet.exists():
        raise FileExistsError(f'Unfinished cache needs inspection: {parquet}')
    qlib.init(provider_uri=str(directory / 'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None, mem_cache_size_limit=100)
    windows = quarantine_windows(pd.DatetimeIndex(D.calendar()), config['event_quarantine'])
    quarantine = EventQuarantine(windows)
    handler = Alpha158(instruments=config['market'], start_time=f'{year}-01-01',
                       end_time=f'{year}-12-31', infer_processors=[ActiveSignalFilter(), quarantine],
                       label=([config['label']], ['LABEL0']))
    # DK_L uses Qlib's default DropnaLabel + daily cross-sectional label z-score.
    # Keep missing-label inference rows separately; never remove signals by future labels.
    frame = handler.fetch(col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I).copy()
    learned = handler.fetch(col_set='label', data_key=DataHandlerLP.DK_L)
    frame[('target', 'LABEL0')] = learned.iloc[:, 0].reindex(frame.index)
    if frame['feature'].shape[1] != 158 or not frame.index.is_unique:
        raise ValueError('Unexpected feature width or duplicate keys')
    frame = frame.astype('float32')
    frame.to_parquet(parquet)
    metadata = {'inputs': inputs, 'parquet_sha256': sha256(parquet), 'rows': len(frame),
                'stocks': frame.index.get_level_values('instrument').nunique(),
                'quarantined_rows': quarantine.removed,
                'quarantine_windows': {s: [str(a.date()), str(b.date())] for s, (a, b) in windows.items()},
                'feature_names': frame['feature'].columns.tolist(),
                'memory_mib': float(frame.memory_usage(deep=True).sum() / 2**20)}
    marker.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps({'year': year, **{k: metadata[k] for k in ['rows', 'stocks', 'quarantined_rows', 'memory_mib']}}), flush=True)
    del handler, frame, learned
    gc.collect()


def ensure_cache(config: dict) -> Path:
    """Each year gets a fresh process, releasing Qlib caches after that year."""
    first = pd.Timestamp(config['segments']['train'][0]).year
    last = pd.Timestamp(config['segments']['test'][1]).year
    for year in range(first, last + 1):
        subprocess.run([sys.executable, '-m', 'src.hs300_features', '--year', str(year)],
                       cwd=ROOT, check=True)
    return cache_directory(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, required=True)
    extract_year(parser.parse_args().year)
