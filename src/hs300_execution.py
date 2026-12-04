"""Derive isolated, audited execution quotes from the existing expanded data."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import baostock as bs

from src.audit_trading import daily_price_band, rounded_limits, source_frame
from src.dataset import ROOT
from src.hs300_baseline import sha256
from src.prepare_expanded_data import connect


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def execution_bands(code: str, day: str, is_st: int) -> Decimal:
    """Regular 2022-2023 rules; exceptional bars are blocked separately."""
    if code.startswith('sh.688'):
        return Decimal('0.20')
    return daily_price_band(code, day, is_st)


def industry_snapshot(path: Path, cutoff: str) -> pd.DataFrame:
    """Reuse verified historical SDK responses, or acquire the same dated query."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        candidates = sorted((ROOT / 'data/trading_audit').glob(f'*/raw/industry_{cutoff}.csv'))
        verified = []
        for candidate in candidates:
            marker = candidate.parent.parent / 'summary.json'
            if marker.exists():
                expected = json.loads(marker.read_text()).get('raw_sha256', {}).get(candidate.name)
                if expected == sha256(candidate):
                    verified.append(candidate)
        if verified:
            shutil.copyfile(verified[0], path)
            origin = {'kind': 'verified_cached_baostock_historical_query', 'path': str(verified[0])}
        else:
            connect()
            try:
                source_frame(path.parent, path.name, lambda: bs.query_stock_industry(date=cutoff))
            finally:
                bs.logout()
            origin = {'kind': 'baostock_historical_query', 'cutoff': cutoff}
        save_json(path.with_suffix('.source.json'), {**origin, 'sha256': sha256(path)})
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def prepare(include_validation: bool = False, context: dict = None) -> Path:
    """Build shared quotes, optionally for an explicitly frozen prediction study."""
    settings_path = ROOT / 'configs/hs300_backtest.yaml'
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    selection = Path(json.loads((ROOT / settings['selection_pointer']).read_text())['directory'])
    if context:
        selection = Path(context['selection_directory'])
    validation = json.loads((selection / 'validation.json').read_text())
    if not validation['passed']:
        raise ValueError('Require verified selected predictions')
    protocol = json.loads((selection / 'protocol.json').read_text())
    source = ROOT / protocol['config']['data_directory']
    verified = json.loads((source / 'verification.json').read_text())
    if not verified['passed'] or sha256(source / 'prices_manifest.json') != verified['acquisition_manifest_sha256']:
        raise ValueError('Data manifest is not the audited version')
    winners = json.loads((selection / 'selection_freeze.json').read_text())['selection']
    scores_path = (Path(context['predictions']) if context else
                   selection / winners['full158']['artifact'] / 'test/predictions.parquet')
    scores = pd.read_parquet(scores_path)
    if include_validation:
        valid = pd.read_parquet(selection / winners['full158']['artifact'] / 'valid/predictions.parquet')
        scores = pd.concat([valid, scores]).sort_index()
    symbols = sorted(scores.index.get_level_values('instrument').unique())
    signal_dates = scores.index.get_level_values('datetime')
    full_calendar = pd.DatetimeIndex(pd.read_csv(source / 'qlib/calendars/day.txt', header=None)[0])
    start = full_calendar[full_calendar.get_loc(signal_dates.min()) + 1]
    end = full_calendar[full_calendar.get_loc(signal_dates.max()) + 2]
    first_quote = full_calendar[full_calendar.get_loc(start) - 1]
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / ('data/hs300_execution_objectives' if include_validation else 'data/hs300_execution') / identifier
    if context:
        destination = ROOT / context['output_root'] / identifier
    csv_dir = destination / 'csv'
    csv_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / 'prices_manifest.json').read_text())
    normalized = {i['code']: i['sha256'] for i in manifest['instruments']}
    basic_path = source / 'metadata/stock_basic.csv'
    basic = pd.read_csv(basic_path, dtype=str, keep_default_na=False).set_index('code')
    rows, exceptions, input_hashes = [], [], {}
    for symbol in symbols:
        code = symbol[:2].lower() + '.' + symbol[2:]
        raw_path, converted_path = source / 'raw' / f'{code}_raw.csv', source / 'csv' / f'{symbol}.csv'
        if sha256(raw_path) != verified['source_sha256'][f'raw/{code}_raw.csv'] or sha256(converted_path) != normalized[code]:
            raise ValueError(f'Price source changed: {code}')
        input_hashes[str(raw_path.relative_to(ROOT))] = sha256(raw_path)
        input_hashes[str(converted_path.relative_to(ROOT))] = normalized[code]
        raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False).set_index('date')
        frame = pd.read_csv(converted_path).set_index('date')
        frame = frame.loc[str(first_quote.date()):str(end.date())].copy()
        raw = raw.reindex(frame.index)
        if raw['preclose'].isna().any():
            raise ValueError(f'Missing execution reference: {code}')
        close, preclose = pd.to_numeric(raw['close']), pd.to_numeric(raw['preclose'])
        high, low = pd.to_numeric(raw['high']), pd.to_numeric(raw['low'])
        active = raw.tradestatus.eq('1') & frame.raw_volume.gt(0)
        bands = [rounded_limits(price, execution_bands(code, day, int(st))) if usable else (np.nan, np.nan)
                 for day, price, st, usable in zip(frame.index, raw.preclose, raw.isST, active)]
        upper, lower = np.asarray(bands).T
        mismatch = active & (((close / preclose - 1) * 100 - pd.to_numeric(raw.pctChg)).abs() > .02)
        outside = active & ((high > upper + 1e-6) | (low < lower - 1e-6))
        ipo = pd.Timestamp(basic.loc[code, 'ipoDate'])
        ipo_days = full_calendar[full_calendar >= ipo][:5] if ipo >= full_calendar[0] else pd.DatetimeIndex([])
        ipo_block = pd.DatetimeIndex(frame.index).isin(ipo_days)
        unknown = mismatch | outside | ipo_block
        frame['reference_close'], frame['upper_limit'], frame['lower_limit'] = preclose, upper, lower
        frame['limit_buy'] = ((~active) | unknown | close.ge(upper - 1e-6)).astype(int)
        frame['limit_sell'] = ((~active) | unknown | close.le(lower + 1e-6)).astype(int)
        for day in frame.index[unknown]:
            exceptions.append({'instrument': symbol, 'date': day, 'reference_mismatch': bool(mismatch[day]),
                               'outside_regular_band': bool(outside[day]), 'ipo_first_five': bool(day in ipo_days)})
        frame.reset_index().to_csv(csv_dir / f'{symbol}.csv', index=False)
        rows.append({'instrument': symbol, 'rows': len(frame), 'active': int(active.sum()),
                     'blocked_buy': int(frame.limit_buy.sum()), 'blocked_sell': int(frame.limit_sell.sum()),
                     'unknown': int(unknown.sum())})
    pd.DataFrame(rows).to_csv(destination / 'stock_audit.csv', index=False)
    pd.DataFrame(exceptions, columns=['instrument', 'date', 'reference_mismatch', 'outside_regular_band', 'ipo_first_five']).to_csv(
        destination / 'blocked_exceptions.csv', index=False)
    industry_path = ROOT / settings['industry_source']
    industry = industry_snapshot(industry_path, settings['industry_cutoff'])
    if (pd.to_datetime(industry.updateDate) > pd.Timestamp(settings['industry_cutoff'])).any() or industry.code.duplicated().any():
        raise ValueError('Industry snapshot has future dates or duplicate codes')
    industry.to_csv(destination / 'industry.csv', index=False)
    script = ROOT / 'third_party/qlib/dump_bin.py'
    provenance = json.loads((ROOT / 'third_party/qlib/provenance.json').read_text())
    if sha256(script) != provenance['dump_bin.py']['sha256']:
        raise ValueError('Official converter changed')
    fields = [c for c in pd.read_csv(next(csv_dir.glob('*.csv')), nrows=0).columns if c not in ['date', 'symbol']]
    subprocess.run([sys.executable, str(script), 'dump_all', '--data_path', str(csv_dir),
                    '--qlib_dir', str(destination / 'qlib'), '--max_workers', '1',
                    '--include_fields', ','.join(fields)], cwd=ROOT, check=True)
    calendar = pd.DatetimeIndex(pd.read_csv(destination / 'qlib/calendars/day.txt', header=None)[0])
    boundary_position = full_calendar.get_loc(calendar[-1]) + 1
    calendar_sources = {}
    if boundary_position < len(full_calendar):
        boundary = full_calendar[boundary_position]
    else:
        # No prices beyond 2025 are fabricated: only a verified SDK trading
        # calendar supplies the simulator's later interval endpoint.
        if not context or not context.get('future_calendar'):
            raise ValueError('Need a verified later trading-calendar endpoint')
        future_path = ROOT / context['future_calendar']
        evidence = future_path.parent.parent / 'summary.json'
        expected = json.loads(evidence.read_text())['raw_sha256'][future_path.name]
        if sha256(future_path) != expected:
            raise ValueError('Future calendar source changed')
        future = pd.read_csv(future_path, dtype=str)
        dates = pd.DatetimeIndex(future.calendar_date)
        if not dates.equals(pd.date_range(calendar[-1] + pd.Timedelta(days=1), dates[-1])):
            raise ValueError('Future calendar does not continuously follow price history')
        boundary = dates[future.is_trading_day.eq('1')][0]
        calendar_sources = {str(future_path.relative_to(ROOT)): expected,
                            str(evidence.relative_to(ROOT)): sha256(evidence)}
    (destination / 'qlib/calendars/day_future.txt').write_text(
        '\n'.join(calendar.append(pd.DatetimeIndex([boundary])).strftime('%Y-%m-%d')) + '\n', encoding='utf-8')
    save_json(destination / 'summary.json', {'passed': True, 'selection_directory': str(selection),
              'selection_freeze_sha256': sha256(selection / 'selection_freeze.json'),
              'selection_validation_sha256': sha256(selection / 'validation.json'),
              'settings_sha256': sha256(settings_path), 'execution_start': str(start.date()),
              'includes_validation': include_validation,
              'execution_end': str(end.date()), 'stocks': len(symbols), 'blocked_exception_rows': len(exceptions),
              'all_exceptions_blocked_both_directions': True, 'raw_and_normalized_sha256': input_hashes,
              'industry_source_sha256': sha256(industry_path), 'basic_source_sha256': sha256(basic_path),
              'source_calendar_sha256': sha256(source / 'qlib/calendars/day.txt'),
              'verification_sha256': sha256(source / 'verification.json'),
              'derived_sha256': {str(p.relative_to(destination)): sha256(p) for p in sorted(destination.rglob('*')) if p.is_file()},
              'frozen_context': context, 'calendar_endpoint': str(boundary.date()),
              'source_sha256': {**{p: sha256(ROOT / p) for p in ['src/hs300_execution.py', 'src/audit_trading.py']},
                                **calendar_sources},
              'limitations': settings['limitations']})
    save_json(destination.parent / 'latest.json', {'directory': str(destination)})
    print(json.dumps({'directory': str(destination), 'stocks': len(symbols), 'blocked_exception_rows': len(exceptions)}), flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-validation', action='store_true')
    prepare(parser.parse_args().include_validation)
