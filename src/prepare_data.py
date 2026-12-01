"""Adapt BaoStock responses to CSV; delegate binary conversion to official Qlib."""

import argparse
import hashlib
import importlib.metadata
import json
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd
import yaml

from check_data_source import collect


ROOT = Path(__file__).resolve().parents[1]
FIELDS = 'date,code,open,high,low,close,volume,amount,adjustflag,tradestatus,isST'


def normalize(raw: pd.DataFrame, back: pd.DataFrame, days: pd.Index) -> pd.DataFrame:
    """Create Qlib-adjusted columns while preserving raw prices and share volumes.

    Close is anchored to the first valid observation of this frozen snapshot.
    Missing/suspended bars remain NaN for model inputs; no forward-fill is used.
    """
    if raw.empty or raw['date'].duplicated().any() or back['date'].duplicated().any():
        raise ValueError('Empty or duplicate source bars')
    if not raw['date'].equals(back['date']):
        raise ValueError('Raw and backward dates differ')
    if not raw['adjustflag'].eq('3').all() or not back['adjustflag'].eq('1').all():
        raise ValueError('Wrong adjustment mode')
    raw = raw.set_index('date')
    back = back.set_index('date')
    if not raw.index.is_monotonic_increasing:
        raise ValueError('Unsorted source dates')
    expected = days[(days >= raw.index.min()) & (days <= raw.index.max())]
    if set(expected) != set(raw.index):
        raise ValueError('Source dates do not match the trading calendar')
    values = raw[['open', 'high', 'low', 'close', 'volume', 'amount']].apply(pd.to_numeric, errors='coerce')
    back_close = pd.to_numeric(back['close'], errors='coerce')
    active = raw['tradestatus'].eq('1') & values['volume'].gt(0)
    if not active.any() or not np.isfinite(values.loc[active].to_numpy()).all():
        raise ValueError('Invalid active bars')
    if not values.loc[active, ['open', 'high', 'low', 'close']].gt(0).all().all():
        raise ValueError('Nonpositive active prices')
    factor = back_close / values['close'] / back_close.loc[active].iloc[0]
    if not np.isfinite(factor.loc[active]).all() or not factor.loc[active].gt(0).all():
        raise ValueError('Invalid adjustment factor')
    result = pd.DataFrame(index=raw.index)
    result['symbol'] = raw['code'].str.replace('.', '', regex=False).str.upper()
    model_fields = ['open', 'high', 'low', 'close', 'volume', 'vwap', 'factor']
    for field in ['open', 'high', 'low', 'close']:
        result[field] = values[field] * factor
    result['volume'] = values['volume'] / factor
    result['vwap'] = values['amount'] / values['volume'] * factor
    result['factor'] = factor
    result.loc[~active, model_fields] = np.nan
    result['change'] = result['close'].pct_change(fill_method=None)
    result['amount'] = values['amount']
    result['raw_close'] = values['close']
    result['raw_volume'] = values['volume']
    result['tradestatus'] = pd.to_numeric(raw['tradestatus'], errors='raise')
    result['is_st'] = pd.to_numeric(raw['isST'], errors='raise')
    if 'turn' in raw:
        turnover = pd.to_numeric(raw['turn'], errors='coerce')
        result['turn'] = turnover
        result['float_cap_proxy'] = (values['close'] * values['volume'] / (turnover / 100)).where(active & turnover.gt(0))
    if 'pctChg' in raw:
        result['pct_chg'] = pd.to_numeric(raw['pctChg'], errors='coerce')
    if not np.allclose(result.loc[active, 'close'] / result.loc[active, 'factor'], values.loc[active, 'close']):
        raise ValueError('Price round-trip failed')
    if not np.allclose(result.loc[active, 'volume'] * result.loc[active, 'factor'], values.loc[active, 'volume']):
        raise ValueError('Volume round-trip failed')
    return result.reset_index()


def main() -> None:
    """Download a frozen small cohort once, convert with the pinned official script."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--resume', action='store_true', help='Reuse verified files from an interrupted download')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    settings = config['data']
    destination = ROOT / settings['directory']
    if destination.exists() and (not args.resume or (destination / 'manifest.json').exists()):
        raise FileExistsError(f'{destination} exists; preserve the frozen snapshot. Run the feature check instead.')
    destination.mkdir(parents=True, exist_ok=args.resume)
    raw_dir, csv_dir = destination / 'raw', destination / 'csv'
    raw_dir.mkdir(exist_ok=args.resume)
    csv_dir.mkdir(exist_ok=args.resume)
    config_record = destination / 'download_config.json'
    if config_record.exists():
        if json.loads(config_record.read_text(encoding='utf-8')) != config:
            raise ValueError('Resume config differs from the original download')
    else:
        config_record.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    def source_file(name, query):
        """Preserve completed responses; an API error never creates a CSV."""
        path = raw_dir / name
        if args.resume and path.exists():
            return pd.read_csv(path, dtype=str, keep_default_na=False)
        frame = collect(query())
        frame.to_csv(path, index=False, encoding='utf-8')
        return frame
    provenance_path = ROOT / 'third_party/qlib/provenance.json'
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    tool = ROOT / 'third_party/qlib/dump_bin.py'
    if hashlib.sha256(tool.read_bytes()).hexdigest() != provenance['dump_bin.py']['sha256']:
        raise ValueError('Official conversion script hash differs from recorded provenance')
    socket.setdefaulttimeout(20)
    login = bs.login()
    if login.error_code != '0':
        raise RuntimeError(f'Login failed: {login.error_code} {login.error_msg}')
    records = []
    try:
        pool = source_file('pool.csv', lambda: bs.query_hs300_stocks(date=settings['pool_date']))
        if len(pool) != 300 or (pd.to_datetime(pool['updateDate']) > pd.Timestamp(settings['pool_date'])).any():
            raise ValueError('Historical pool is empty, incomplete, or dated after selection')
        codes = sorted(pool['code'].unique())
        selected = sorted(np.random.default_rng(config['seed']).choice(codes, size=settings['sample_size'], replace=False).tolist())
        calendar = source_file('calendar.csv', lambda: bs.query_trade_dates(start_date=settings['start'], end_date=settings['end']))
        days = pd.Index(calendar.loc[calendar['is_trading_day'] == '1', 'calendar_date'])
        if settings.get('benchmark'):
            benchmark_fields = 'date,code,open,high,low,close,preclose,volume,amount,pctChg'
            benchmark = source_file('benchmark.csv', lambda: bs.query_history_k_data_plus(
                settings['benchmark'], benchmark_fields, start_date=settings['start'],
                end_date=settings['end'], frequency='d', adjustflag='3'))
            if benchmark.empty or benchmark['date'].duplicated().any() or set(benchmark['date']) != set(days):
                raise ValueError('Benchmark dates do not match the trading calendar')
            close = pd.to_numeric(benchmark['close'], errors='raise')
            if not np.isfinite(close).all() or not close.gt(0).all():
                raise ValueError('Invalid benchmark close')
        fields = FIELDS + ''.join(',' + field for field in settings.get('extra_fields', []))
        for index, code in enumerate(selected, 1):
            print(f'{index}/{len(selected)}: {code}', flush=True)
            frames = {}
            for name, flag in [('raw', '3'), ('back', '1')]:
                frame = source_file(f'{code}_{name}.csv', lambda: bs.query_history_k_data_plus(code, fields, start_date=settings['start'], end_date=settings['end'], frequency='d', adjustflag=flag))
                if (list(frame.columns) != fields.split(',') or frame.empty or
                        not frame['code'].eq(code).all() or not frame['adjustflag'].eq(flag).all() or
                        frame['date'].min() < settings['start'] or frame['date'].max() > settings['end']):
                    raise ValueError(f'Wrong schema, date range, code or adjustment mode: {code}')
                frames[name] = frame
            converted = normalize(frames['raw'], frames['back'], days)
            converted_path = csv_dir / f'{code.replace(".", "")}.csv'
            if args.resume and converted_path.exists():
                pd.testing.assert_frame_equal(pd.read_csv(converted_path), converted,
                                              check_dtype=False, rtol=1e-10, atol=1e-10)
            else:
                converted.to_csv(converted_path, index=False, encoding='utf-8')
            records.append({'code': code, 'rows': len(converted), 'first': converted['date'].min(), 'last': converted['date'].max()})
    finally:
        bs.logout()
    manifest = {
        'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
        'provider': 'BaoStock', 'sdk_version': importlib.metadata.version('baostock'),
        'config': config, 'instruments': records,
        'scope': 'Fixed historical cohort; not the full dynamic CSI300 universe. See config for sample size.',
        'limitations': ['Same-provider price and adjustment data', 'Snapshot is not certified point-in-time', 'This training snapshot excludes final holdout; separate single-stock source audits include 2024'],
        'raw_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(raw_dir.glob('*.csv'))},
        'qlib_converter': provenance['dump_bin.py'],
    }
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    include_fields = 'open,high,low,close,volume,vwap,factor,change,amount,raw_close,raw_volume,tradestatus,is_st'
    if 'turn' in settings.get('extra_fields', []):
        include_fields += ',turn,float_cap_proxy'
    if 'pctChg' in settings.get('extra_fields', []):
        include_fields += ',pct_chg'
    subprocess.run([
        sys.executable, str(tool), 'dump_all', '--data_path', str(csv_dir),
        '--qlib_dir', str(destination / 'qlib'), '--max_workers', '1',
        '--include_fields', include_fields,
    ], check=True, cwd=ROOT)
    print(json.dumps({'instruments': len(records), 'rows': sum(item['rows'] for item in records), 'directory': str(destination)}, indent=2))


if __name__ == '__main__':
    main()
