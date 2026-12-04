"""Independently verify the complete expanded snapshot before research use.

Streams one stock at a time. Checks every saved source and binary field, while
Alpha158 generation is a bounded compatibility smoke test, not a full training run.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prepare_expanded_data import AMOUNT_REPAIRS, CODE_CHANGES, CORPORATE_ACTION_EXCEPTIONS, FRONT_ADJUSTMENT_REPAIRS, membership_intervals, normalize, resolve_alias_raw, resolve_backward_modes, resolve_front_adjustment, resolve_legacy_backward, resolve_minute_amount, save_json, sha256, validate_snapshot


def verify(config: dict) -> dict:
    """Return an all-instrument integrity report, raising on unmet requirements."""
    directory = ROOT / config['directory']
    status = json.loads((directory/'status.json').read_text(encoding='utf-8'))
    if status['phase'] != 'complete':
        raise ValueError(f'Acquisition is incomplete: {status["phase"]}')
    if json.loads((directory/'download_config.json').read_text(encoding='utf-8')) != config:
        raise ValueError('Acquisition configuration changed')
    checks = []
    source_hashes = {}
    for folder in ['raw', 'pools', 'metadata']:
        for path in sorted((directory/folder).glob('*.sha256.json')):
            data_path = path.with_name(path.name.replace('.sha256.json', '.csv'))
            digest = sha256(data_path)
            if digest != json.loads(path.read_text())['sha256']:
                raise ValueError(f'Source integrity failure: {data_path}')
            source_hashes[data_path.relative_to(directory).as_posix()] = digest
    calendar = pd.read_csv(directory/'metadata/calendar.csv', dtype=str)
    days = pd.Index(calendar.loc[calendar.is_trading_day == '1', 'calendar_date'])
    snapshots = []
    for date in pd.date_range(config['universe_start'], config['end'], freq=config['snapshot_frequency']).strftime('%Y-%m-%d'):
        for index, expected in config['indices'].items():
            frame = pd.read_csv(directory/'pools'/f'{index}_{date}.csv', dtype=str, keep_default_na=False)
            checks.append(validate_snapshot(frame, index, date, expected))
            snapshots.append(frame.assign(index=index, query_date=date))
    snapshots = pd.concat(snapshots, ignore_index=True)
    saved = pd.read_csv(directory/'membership_snapshots.csv', dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(snapshots, saved)
    intervals = membership_intervals(snapshots, days[days >= config['universe_start']])
    pd.testing.assert_frame_equal(intervals, pd.read_csv(directory/'membership_intervals.csv', dtype=str))
    codes = sorted(snapshots.code.unique())
    required_sources = {f'raw/{code}_{mode}.csv' for code in codes for mode in ['raw', 'back']}
    required_sources.update(f'pools/{row["index"]}_{row["query_date"]}.csv' for row in checks)
    required_sources.update({'metadata/calendar.csv', 'metadata/stock_basic.csv'})
    required_sources.update(f'metadata/{code}.csv' for code in config['benchmarks'])
    if required_sources - set(source_hashes):
        raise ValueError(f'Source integrity records missing: {sorted(required_sources-set(source_hashes))}')
    basic = pd.read_csv(directory/'metadata/stock_basic.csv', dtype=str, keep_default_na=False)
    if not {'code', 'ipoDate', 'outDate', 'type', 'status'}.issubset(basic.columns) or basic.code.duplicated().any():
        raise ValueError('Malformed security metadata')
    if set(codes) - set(basic.code):
        raise ValueError(f'Missing security metadata: {sorted(set(codes)-set(basic.code))}')
    historical_basic = basic.loc[basic.code.isin(codes)].copy()
    if not historical_basic.type.eq('1').all():
        raise ValueError('Non-stock security in historical index universe')
    dated = snapshots.merge(historical_basic[['code', 'ipoDate']], on='code', validate='many_to_one')
    if (dated.ipoDate.ne('') & (dated.ipoDate > dated.query_date)).any():
        raise ValueError('Historical membership includes a security before its recorded IPO')
    historical_basic.to_csv(directory/'historical_security_metadata.csv', index=False)
    if pd.read_csv(directory/'download_universe.csv').code.tolist() != codes:
        raise ValueError('Download universe differs from historical membership union')
    manifest = json.loads((directory/'prices_manifest.json').read_text(encoding='utf-8'))
    if sorted(r['code'] for r in manifest['instruments']) != codes:
        raise ValueError('Price manifest does not cover all historical members')
    if status['stocks'] != len(codes) or status['rows'] != sum(r['rows'] for r in manifest['instruments']):
        raise ValueError('Completion status differs from the instrument manifest')
    if sorted(p.stem for p in (directory/'csv').glob('*.csv')) != sorted(c.replace('.', '') for c in codes):
        raise ValueError('Unexpected or missing converted stock files')
    for benchmark in config['benchmarks']:
        frame = pd.read_csv(directory/'metadata'/f'{benchmark}.csv')
        if frame.date.tolist() != days.tolist() or not frame.code.eq(benchmark).all():
            raise ValueError(f'Benchmark calendar mismatch: {benchmark}')
        prices = frame[['open', 'high', 'low', 'close']].to_numpy()
        if not np.isfinite(prices).all() or not (prices > 0).all():
            raise ValueError(f'Invalid benchmark prices: {benchmark}')
    qlib.init(provider_uri=str(directory/'qlib'), region=REG_CN, kernels=1,
              expression_cache=None, dataset_cache=None)
    if pd.DatetimeIndex(D.calendar()).strftime('%Y-%m-%d').tolist() != days.tolist():
        raise ValueError('Qlib calendar mismatch')
    symbols = [code.replace('.', '').upper() for code in codes]
    if sorted(D.list_instruments(D.instruments('all'), as_list=True)) != symbols:
        raise ValueError('Qlib instrument list mismatch')
    records = []
    adjustment_mode_exceptions = []
    amount_corrections = []
    front_adjustment_repairs = []
    corporate_action_reviews = []
    for i, item in enumerate(manifest['instruments'], 1):
        code = item['code']
        path = directory/'csv'/f'{code.replace(".", "")}.csv'
        if sha256(path) != item['sha256']:
            raise ValueError(f'Converted file hash mismatch: {code}')
        raw = pd.read_csv(directory/'raw'/f'{code}_raw.csv', dtype=str, keep_default_na=False)
        if code == 'sz.001872':
            replacement_path = directory/'metadata'/'sz.000022_2017-10-24_raw.csv'
            if replacement_path.relative_to(directory).as_posix() not in source_hashes:
                raise ValueError('Missing audited alias bar evidence')
            raw = resolve_alias_raw(raw, pd.read_csv(replacement_path, dtype=str, keep_default_na=False))
        for date in AMOUNT_REPAIRS.get(code, []):
            minute_path = directory/'metadata'/f'{code}_{date}_5min.csv'
            if minute_path.relative_to(directory).as_posix() not in source_hashes:
                raise ValueError('Missing intraday amount evidence')
            old_amount = raw.loc[raw.date.eq(date), 'amount'].iloc[0]
            raw = resolve_minute_amount(raw, pd.read_csv(minute_path, dtype=str, keep_default_na=False))
            amount_corrections.append({'code': code, 'date': date, 'original_amount': old_amount,
                'corrected_amount': raw.loc[raw.date.eq(date), 'amount'].iloc[0],
                'evidence': minute_path.relative_to(directory).as_posix(),
                'policy': 'Sum all 48 five-minute bars; exact daily volume and aggregate OHLC agreement; source unchanged'})
        back = pd.read_csv(directory/'raw'/f'{code}_back.csv', dtype=str, keep_default_na=False)
        if code in FRONT_ADJUSTMENT_REPAIRS:
            front_path = directory/'metadata'/f'{code}_front_review.csv'
            if front_path.relative_to(directory).as_posix() not in source_hashes:
                raise ValueError(f'Missing front adjustment evidence: {code}')
            back = resolve_front_adjustment(raw, back, pd.read_csv(front_path, dtype=str, keep_default_na=False))
            front_adjustment_repairs.append({'code': code, 'evidence': front_path.relative_to(directory).as_posix(),
                'policy': 'Normalized front prices; all consecutive active returns checked against raw close/preclose'})
        if code in CODE_CHANGES and not back.adjustflag.eq('1').all():
            old_code, change_date, disclosure = CODE_CHANGES[code]
            paths = [directory/'metadata'/f'{old_code}_legacy_{mode}.csv' for mode in ['raw', 'back']]
            if any(p.relative_to(directory).as_posix() not in source_hashes for p in paths):
                raise ValueError(f'Unverified predecessor history: {code}')
            adjustment_mode_exceptions.append({'code': code, 'predecessor': old_code,
                'change_date': change_date, 'disclosure': disclosure,
                'evidence': [str(p.relative_to(directory)) for p in paths],
                'policy': 'Match predecessor raw dates/prices; stitch backward closes strictly before code change'})
            if code == 'sz.001872':
                adjustment_mode_exceptions[-1].update({
                    'raw_alias_discrepancy': {'date': '2017-10-24', 'old_close': 26.50, 'current_close': 26.48},
                    'raw_bar_replacement': 'metadata/sz.000022_2017-10-24_raw.csv',
                    'policy': 'Use complete predecessor bar for internally inconsistent alias bar; reconstruct close/preclose return chain; validate every valid backward close (rtol=1e-6, atol=1e-5)'})
            if code == 'sz.302132':
                adjustment_mode_exceptions[-1]['policy'] = (
                    'Use predecessor backward history; repair code-change day scale reset using '
                    'close/preclose boundary return and verify next-day return; preserve source bytes')
            back = resolve_legacy_backward(raw, back,
                *[pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths], old_code, change_date)
        if not back.adjustflag.eq('1').all():
            factor_path = directory/'metadata'/f'{code}_adjust_factors.csv'
            if factor_path.relative_to(directory).as_posix() not in source_hashes:
                raise ValueError(f'Unverified independent factors: {code}')
            factors = pd.read_csv(factor_path, dtype=str, keep_default_na=False)
            adjustment_mode_exceptions.append({'code': code,
                'dates': back.loc[back.adjustflag.ne('1'), 'date'].tolist(),
                'evidence': str(factor_path.relative_to(directory)),
                'policy': 'Unit independent backward factor and identical raw close; source bytes unchanged'})
            back = resolve_backward_modes(raw, back, factors,
                historical_basic.loc[historical_basic.code.eq(code), 'ipoDate'].iloc[0])
        converted = pd.read_csv(path)
        pd.testing.assert_frame_equal(converted, normalize(raw, back, days), check_dtype=False,
                                      rtol=1e-10, atol=1e-10)
        numbers = raw[['open', 'high', 'low', 'close', 'volume', 'amount']].apply(pd.to_numeric, errors='coerce')
        active = raw.tradestatus.eq('1') & numbers.volume.gt(0)
        implied_vwap = numbers.amount / numbers.volume
        invalid_vwap = active & ((implied_vwap < numbers.low*.999) | (implied_vwap > numbers.high*1.001))
        if (numbers[['volume', 'amount']].lt(0).any().any()
                or numbers.loc[active, 'amount'].le(0).any()
                or not numbers.loc[active, 'high'].ge(numbers.loc[active, ['open', 'close', 'low']].max(axis=1)).all()
                or not numbers.loc[active, 'low'].le(numbers.loc[active, ['open', 'close', 'high']].min(axis=1)).all()):
            raise ValueError(f'Inconsistent source OHLC or negative quantity: {code}')
        if invalid_vwap.any():
            raise ValueError(f'Source amount/volume VWAP outside OHLC (0.1% tolerance): {code}: '
                             f'{raw.loc[invalid_vwap, "date"].head(3).tolist()}')
        consecutive = active & active.shift(1, fill_value=False)
        adjusted_gross = converted.close / converted.close.shift(1)
        expected_gross = numbers.close / pd.to_numeric(raw.preclose, errors='coerce')
        if code in CORPORATE_ACTION_EXCEPTIONS:
            event = CORPORATE_ACTION_EXCEPTIONS[code]
            front_path = directory/'metadata'/f'{code}_front_review.csv'
            if front_path.relative_to(directory).as_posix() not in source_hashes:
                raise ValueError(f'Missing corporate action cross-mode evidence: {code}')
            front = pd.read_csv(front_path, dtype=str, keep_default_na=False)
            if not front.date.equals(raw.date) or not front.code.eq(code).all() or not front.adjustflag.eq('2').all():
                raise ValueError(f'Invalid corporate action front source: {code}')
            front_close = pd.to_numeric(front.close, errors='coerce')
            selected = raw.date.eq(event['date'])
            if (selected.sum() != 1 or not np.allclose((front_close/front_close.shift(1)).loc[selected],
                                                       adjusted_gross.loc[selected], rtol=1e-4, atol=1e-5)):
                raise ValueError(f'Front/back corporate action returns disagree: {code}')
            corporate_action_reviews.append({'code': code, **event,
                'front_back_agreement': True, 'provider_adjusted_gross': float(adjusted_gross.loc[selected].iloc[0]),
                'raw_close_preclose_gross': float(expected_gross.loc[selected].iloc[0]),
                'policy': 'Retain cross-mode vendor adjustment; event context verified, economic cash flows not verified'})
            consecutive &= ~selected
        if not np.allclose(adjusted_gross.loc[consecutive], expected_gross.loc[consecutive],
                           rtol=1e-4, atol=1e-5):
            mismatch = consecutive & ~np.isclose(adjusted_gross, expected_gross, rtol=1e-4, atol=1e-5)
            raise ValueError(f'Adjusted return discontinuity: {code}: {raw.loc[mismatch, "date"].head(3).tolist()}')
        fields = [c for c in converted.columns if c not in ['date', 'symbol']]
        binary = D.features([code.replace('.', '').upper()], ['$'+c for c in fields],
                            start_time=converted.date.iloc[0], end_time=converted.date.iloc[-1])
        binary = binary.droplevel('instrument')
        if binary.index.strftime('%Y-%m-%d').tolist() != converted.date.tolist():
            raise ValueError(f'Binary date coverage differs: {code}')
        if not np.allclose(binary.to_numpy(), converted[fields].to_numpy(),
                           equal_nan=True, rtol=2e-6, atol=2e-6):
            raise ValueError(f'Binary field mismatch: {code}')
        records.append({'code': code, 'rows': len(raw), 'active_rows': int(active.sum()),
                        'first': converted.date.iloc[0], 'last': converted.date.iloc[-1],
                        'inactive_rows': int((~active).sum())})
        if i % 100 == 0 or i == len(codes):
            print(f'Verified prices and Qlib: {i}/{len(codes)}', flush=True)
            save_json(directory/'verification_progress.json', {'verified_stocks': i, 'total_stocks': len(codes)})
    # Verify Qlib's temporal instrument reader, including first/last dates.
    for index in config['indices']:
        for date in [days[days >= config['universe_start']][0], '2020-06-30', '2023-12-29', days[-1]]:
            expected = sorted(intervals.loc[(intervals['index'] == index) & (intervals.start <= date)
                                           & (intervals.end >= date), 'code'].str.replace('.', '', regex=False).str.upper().unique())
            actual = sorted(D.list_instruments(D.instruments(index+'_weekly_conservative'),
                                               start_time=date, end_time=date, as_list=True))
            if actual != expected:
                raise ValueError(f'Temporal Qlib universe mismatch: {index} {date}')
    expressions, names = Alpha158DL.get_feature_config()
    latest = snapshots.loc[snapshots.query_date == snapshots.query_date.max(), 'code'].unique()
    sample = [c.replace('.', '').upper() for c in sorted(latest)[::max(1, len(latest)//5)][:5]]
    features = D.features(sample, expressions, start_time='2025-07-01', end_time=config['end'])
    if len(names) != 158 or features.shape[1] != 158 or features.empty or np.isinf(features.to_numpy()).any():
        raise ValueError('Alpha158 compatibility check failed')
    pd.DataFrame(records).to_csv(directory/'coverage_by_stock.csv', index=False)
    report = {'passed': True, 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'acquisition_manifest_sha256': sha256(directory/'prices_manifest.json'),
              'config_sha256': sha256(directory/'download_config.json'),
              'verifier_sha256': sha256(Path(__file__)),
              'versions': {name: importlib.metadata.version(name) for name in ['pyqlib', 'baostock', 'numpy', 'pandas']},
              'all_stock_price_and_binary_checks': len(codes),
              'rows': sum(r['rows'] for r in records), 'weekly_snapshots': len(checks),
              'active_rows': sum(r['active_rows'] for r in records),
              'inactive_rows': sum(r['inactive_rows'] for r in records),
              'adjustment_mode_exceptions': adjustment_mode_exceptions,
              'amount_corrections': amount_corrections,
              'front_adjustment_repairs': front_adjustment_repairs,
              'corporate_action_reviews': corporate_action_reviews,
              'price_quality_checks': ['finite positive active prices', 'consistent OHLC',
                  'nonnegative quantities', 'positive active amount',
                  'amount/volume VWAP within OHLC with 0.1% tolerance',
                  'consecutive active adjusted returns match close/preclose (rtol=1e-4, atol=1e-5)'],
              'security_metadata_stocks': len(historical_basic),
              'currently_delisted_members_retained': int(historical_basic.status.eq('0').sum()),
              'count_exceptions': [r for r in checks if not r['count_matches_target']],
              'alpha158_smoke': {'stocks': sample, 'rows': len(features), 'features': len(names)},
              'source_sha256': source_hashes, 'limitations': config['limitations'],
              'scope': 'Vendor weekly constituent research snapshot; not official daily index replication or execution certification'}
    save_json(directory/'verification.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'source_sha256'}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_expanded.yaml')
    args = parser.parse_args()
    verify(yaml.safe_load((ROOT/args.config).read_text(encoding='utf-8')))
