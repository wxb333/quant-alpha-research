"""Verify the official Qlib provider and Alpha158 on the frozen small snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Read official binary data, reconstruct raw values, then generate Alpha158."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.yaml')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    data_root = ROOT / config['data']['directory']
    manifest = json.loads((data_root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['config'] != config:
        raise ValueError('Config differs from the frozen source snapshot')
    for name, expected_hash in manifest['raw_sha256'].items():
        if hashlib.sha256((data_root / 'raw' / name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Raw source hash changed: {name}')
    qlib.init(provider_uri=str(data_root / 'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None)
    instruments = D.list_instruments(D.instruments('all'), as_list=True)
    expected = sorted(item['code'].replace('.', '').upper() for item in manifest['instruments'])
    if sorted(instruments) != expected:
        raise ValueError('Qlib instruments differ from the source manifest')
    # Compare all stocks, not just one convenient example, after float32 storage.
    auxiliary = {'turnover_observations': 0, 'float_cap_proxy_observations': 0,
                 'inactive_bars': 0, 'negative_volume_bars': 0}
    for item in manifest['instruments']:
        symbol = item['code'].replace('.', '').upper()
        csv = pd.read_csv(data_root / 'csv' / f'{symbol.lower()}.csv').set_index('date')
        restored = D.features([symbol], ['$close/$factor', '$volume*$factor'],
                              start_time=item['first'], end_time=item['last'])
        restored = restored.droplevel('instrument')
        restored.index = restored.index.strftime('%Y-%m-%d')
        active = csv['tradestatus'].eq(1) & csv['raw_volume'].gt(0)
        auxiliary['inactive_bars'] += int((~active).sum())
        auxiliary['negative_volume_bars'] += int(csv['raw_volume'].lt(0).sum())
        if csv['raw_volume'].lt(0).any():
            raise ValueError(f'Negative source volume: {symbol}')
        if csv.loc[~active, ['open', 'high', 'low', 'close', 'volume']].notna().any().any():
            raise ValueError(f'Inactive bars leaked into model inputs: {symbol}')
        if 'turn' in config['data'].get('extra_fields', []):
            positive_turn = active & csv['turn'].gt(0)
            proxy = csv.loc[positive_turn, 'float_cap_proxy']
            expected_proxy = (csv.loc[positive_turn, 'raw_close'] *
                              csv.loc[positive_turn, 'raw_volume'] / (csv.loc[positive_turn, 'turn'] / 100))
            if csv['turn'].lt(0).any() or not np.isfinite(proxy).all() or not proxy.gt(0).all():
                raise ValueError(f'Invalid turnover or float-cap proxy: {symbol}')
            if not np.allclose(proxy, expected_proxy):
                raise ValueError(f'Float-cap proxy arithmetic differs: {symbol}')
            auxiliary['turnover_observations'] += int(csv.loc[active, 'turn'].notna().sum())
            auxiliary['float_cap_proxy_observations'] += len(proxy)
        for field, column in [('$close/$factor', 'raw_close'), ('$volume*$factor', 'raw_volume')]:
            if not np.allclose(restored.loc[csv.index[active], field], csv.loc[active, column], rtol=2e-6, atol=2e-6):
                raise ValueError(f'Binary round-trip failed: {symbol} {column}')
    handler = Alpha158(
        instruments='all', start_time=config['segments']['train'][0],
        end_time=config['segments']['test'][1],
        fit_start_time=config['segments']['train'][0],
        fit_end_time=config['segments']['train'][1],
        label=([config['label']], ['LABEL0']),
    )
    frame = handler.fetch(col_set=['feature', 'label'], data_key=DataHandlerLP.DK_R)
    features, labels = frame['feature'], frame['label']['LABEL0']
    if features.shape[1] != 158 or np.isinf(features.to_numpy()).any():
        raise ValueError('Unexpected feature count or infinite features')
    if features.isna().all().any():
        raise ValueError('One or more features are entirely missing')
    calendar = pd.DatetimeIndex(D.calendar())
    benchmark_report = None
    if config['data'].get('benchmark'):
        benchmark = pd.read_csv(data_root / 'raw' / 'benchmark.csv')
        benchmark_days = pd.DatetimeIndex(pd.to_datetime(benchmark['date']))
        if benchmark_days.has_duplicates or not benchmark_days.equals(calendar):
            raise ValueError('Frozen benchmark and Qlib trading calendars differ')
        if not benchmark['code'].eq(config['data']['benchmark']).all():
            raise ValueError('Frozen benchmark code differs from config')
        if not np.isfinite(benchmark['close']).all() or not benchmark['close'].gt(0).all():
            raise ValueError('Frozen benchmark has invalid prices')
        benchmark_report = {'code': config['data']['benchmark'], 'rows': len(benchmark),
                            'calendar_matches': True, 'used_as_model_feature': False}
    segments = {}
    order = ['train', 'valid', 'test']
    for index, name in enumerate(order):
        start, end = map(pd.Timestamp, config['segments'][name])
        signal_days = calendar[(calendar >= start) & (calendar <= end)]
        last_position = calendar.get_loc(signal_days[-1])
        if last_position + 2 >= len(calendar):
            raise ValueError(f'{name}: unavailable forward label prices')
        label_end = calendar[last_position + 2]
        next_start = pd.Timestamp(config['segments'][order[index + 1]][0]) if index < 2 else pd.Timestamp(config['final_holdout'][0])
        if label_end >= next_start:
            raise ValueError(f'{name}: labels cross the next split')
        date_index = frame.index.get_level_values('datetime')
        selected = (date_index >= start) & (date_index <= end)
        selected_labels = labels.loc[selected]
        segments[name] = {'rows': int(selected.sum()), 'valid_labels': int(selected_labels.notna().sum()),
                          'last_signal_date': str(signal_days[-1].date()), 'last_label_end': str(label_end.date())}
        if selected_labels.notna().sum() == 0:
            raise ValueError(f'{name}: no usable labels')
    destination = ROOT / 'results' / ('feature_check' if args.config == 'configs/baseline.yaml' else 'feature_check_' + Path(args.config).stem)
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination / 'alpha158_raw.parquet')
    report = {'passed': True, 'instruments': len(instruments), 'rows': len(frame),
              'feature_count': features.shape[1], 'feature_missing_fraction': float(features.isna().mean().mean()),
              'raw_round_trip': 'all instruments passed', 'label_expression': config['label'],
              'auxiliary_checks': auxiliary, 'benchmark': benchmark_report,
              'segments': segments, 'final_holdout_accessed': False,
              'scope': 'Small-cohort pipeline verification, no prediction performance claim.'}
    (destination / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
