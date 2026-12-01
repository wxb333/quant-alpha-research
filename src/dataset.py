"""Shared official Qlib dataset construction and signal-date eligibility."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.processor import Processor


ROOT = Path(__file__).resolve().parents[1]


class ActiveSignalFilter(Processor):
    """Exclude missing current-bar prices using official Alpha158 OPEN0.

    prepare_data masks current OHLC on suspended/zero-volume days. OPEN0 is
    open/close, so this eligibility rule uses only the signal day's data.
    """

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame[('feature', 'OPEN0')].notna()]

    def readonly(self) -> bool:
        return True


def build_dataset(config_path: str = 'configs/baseline.yaml') -> tuple:
    """Validate frozen inputs and label boundaries, then build DatasetH."""
    config = yaml.safe_load((ROOT / config_path).read_text(encoding='utf-8'))
    directory = ROOT / config['data']['directory']
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    # Data and time protocol are fixed; model parameters may vary in later studies.
    for key in ['data', 'seed', 'segments', 'label', 'final_holdout']:
        if config[key] != manifest['config'][key]:
            raise ValueError(f'Frozen protocol changed: {key}')
    for name, digest in manifest['raw_sha256'].items():
        if hashlib.sha256((directory / 'raw' / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Raw snapshot hash differs: {name}')
    qlib.init(provider_uri=str(directory / 'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None)
    calendar = pd.DatetimeIndex(D.calendar())
    order = ['train', 'valid', 'test']
    boundaries = {}
    for index, name in enumerate(order):
        start, end = map(pd.Timestamp, config['segments'][name])
        days = calendar[(calendar >= start) & (calendar <= end)]
        if len(days) == 0:
            raise ValueError(f'{name} has no signal dates')
        last_index = calendar.get_loc(days[-1]) + 2
        if last_index >= len(calendar):
            raise ValueError(f'{name} label prices unavailable')
        next_start = pd.Timestamp(config['segments'][order[index + 1]][0]) if index < 2 else pd.Timestamp(config['final_holdout'][0])
        if calendar[last_index] >= next_start:
            raise ValueError(f'{name} label overlaps the next split')
        boundaries[name] = {'last_signal': str(days[-1].date()), 'last_label_price': str(calendar[last_index].date())}
    handler = Alpha158(
        instruments='all', start_time=config['segments']['train'][0],
        end_time=config['segments']['test'][1],
        fit_start_time=config['segments']['train'][0],
        fit_end_time=config['segments']['train'][1],
        infer_processors=[ActiveSignalFilter()],
        label=([config['label']], ['LABEL0']),
    )
    return DatasetH(handler=handler, segments=config['segments']), config, boundaries
