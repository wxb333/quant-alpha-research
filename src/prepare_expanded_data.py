"""Acquire weekly historical index snapshots and resumable daily price files.

Reuses the existing normalization and pinned Qlib converter. No model fitting.
Raw caches are immutable after creation and checked against SHA256 sidecars.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import baostock as bs
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_data_source import collect
from src.prepare_data import normalize

BACK_FIELDS = 'date,code,close,adjustflag'
# Exchange/company disclosures establish continuity, not a ticker-name guess.
CODE_CHANGES = {
    'sz.001872': ('sz.000022', '2018-12-26',
        'https://static.cninfo.com.cn/finalpage/2018-12-26/1205690369.PDF'),
    'sz.001914': ('sz.000043', '2019-12-16',
        'https://www.szse.cn/disclosure/notice/general/t20191211_572534.html'),
    'sz.302132': ('sz.300114', '2025-02-17',
        'https://disc.static.szse.cn/download/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF'),
}
AMOUNT_REPAIRS = {
    'sz.300850': ['2020-07-21'], 'sz.300888': ['2020-12-09'],
    'sz.300896': ['2020-12-09'], 'sz.300999': ['2020-11-09', '2020-12-09'],
    'sz.301236': ['2022-07-20'],
}
FRONT_ADJUSTMENT_REPAIRS = ('sh.600372', 'sh.600633', 'sh.600655', 'sh.600837',
                            'sh.601607', 'sz.000001', 'sz.000002')
CORPORATE_ACTION_EXCEPTIONS = {
    'sz.000981': {'date': '2022-02-28', 'context': 'Restructuring capital reserve conversion; settlement not certified',
        'source': 'https://epaper.cs.com.cn/zgzqb/html/2022-02/25/nw.D110000zgzqb_20220225_2-B054.htm'},
    'sz.002466': {'date': '2020-01-02', 'context': 'Rights issue; new shares listed 2020-01-03; settlement not certified',
        'source': 'https://static.cninfo.com.cn/finalpage/2021-06-24/1210321078.PDF'},
}


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def connect() -> None:
    """Open one provider session, retrying transient connection/login loss."""
    for attempt in range(4):
        login = bs.login()
        if login.error_code == '0':
            return
        if login.error_code not in {'10002007', '10001001', '10002002'} or attempt == 3:
            raise RuntimeError(f'Login {login.error_code}: {login.error_msg}')
        print(f'Login retry {attempt+1}/3: {login.error_code}', flush=True)
        time.sleep(2 ** attempt)


def reuse_frozen_prices(destination: Path, config: dict) -> int:
    """Copy compatible, hash-verified old responses; never modify either snapshot."""
    source = ROOT / 'data/final_2018_cohort'
    manifest_path = source / 'manifest.json'
    if not manifest_path.exists():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    previous = manifest['config']['data']
    if any(previous[key] != config[key] for key in ['start', 'end']):
        return 0
    copied = 0
    for name, digest in manifest['raw_sha256'].items():
        if not name.endswith(('_raw.csv', '_back.csv')):
            continue
        target = destination / 'raw' / name
        if target.exists():
            continue
        old = source / 'raw' / name
        content = old.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Frozen source hash mismatch: {old}')
        if content.decode('utf-8').splitlines()[0] != config['fields']:
            raise ValueError(f'Frozen source schema differs: {old}')
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(content)
        save_json(target.with_suffix('.sha256.json'), {'sha256': digest,
            'retrieved_at_utc': manifest['retrieved_at_utc'],
            'reused_from': str(old.relative_to(ROOT)), 'reuse_manifest_sha256': sha256(manifest_path)})
        temporary.replace(target)
        copied += 1
    if copied:
        print(f'Reused {copied} verified frozen price files', flush=True)
    return copied


def validate_snapshot(frame: pd.DataFrame, index: str, date: str, expected: int) -> dict:
    """Reject malformed responses; record count differences without inventing members.

    Index targets are not a schema invariant: mergers and vendor coverage can yield
    fewer/more members. All such responses remain visible in the coverage audit.
    """
    if (set(frame.columns) != {'updateDate', 'code', 'code_name'} or frame.empty
            or frame.code.duplicated().any()
            or not frame.updateDate.between('2000-01-01', date).all()
            or not frame.code.str.match(r'^(sh|sz)\.\d{6}$').all()):
        raise ValueError(f'Malformed historical snapshot: {index} {date}')
    if not .95 * expected <= len(frame) <= 1.05 * expected:
        raise ValueError(f'Severely incomplete or oversized snapshot: {index} {date}: {len(frame)}')
    return {'index': index, 'query_date': date, 'expected_count': expected,
            'observed_count': len(frame), 'count_matches_target': len(frame) == expected,
            'vendor_update_dates': sorted(frame.updateDate.unique().tolist())}


def cache(path: Path, query) -> pd.DataFrame:
    """Persist only complete nonempty responses, verify cached bytes on resume."""
    meta = path.with_suffix('.sha256.json')
    if path.exists():
        if not meta.exists() or json.loads(meta.read_text())['sha256'] != sha256(path):
            raise ValueError(f'Unverified or altered cache: {path}')
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    for attempt in range(4):
        try:
            frame = collect(query())
            break
        except (RuntimeError, OSError) as error:
            transient = isinstance(error, OSError) or any(
                code in str(error) for code in ['10002007', '10001001', '10002002'])
            if not transient or attempt == 3:
                raise
            print(f'Network retry {attempt+1}/3: {path.name}', flush=True)
            # Anonymous sessions may share provider login state; reconnect this
            # socket without globally logging out another live worker.
            time.sleep(2 ** attempt)
            connect()
    if frame.empty:
        raise ValueError(f'Empty source response: {path}')
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8')
    # Save integrity record first; interrupted writes are never treated as valid data.
    save_json(meta, {'sha256': sha256(temporary), 'retrieved_at_utc': datetime.now(timezone.utc).isoformat()})
    temporary.replace(path)
    return frame


def membership_intervals(snapshots: pd.DataFrame, days: pd.Index) -> pd.DataFrame:
    """Conservatively activate a weekly snapshot on the following trading day.

    The query date, rather than vendor updateDate, determines availability.
    These are sampled membership intervals, not certified official change dates.
    """
    rows = []
    for index, group in snapshots.groupby('index'):
        dates = sorted(group['query_date'].unique())
        for i, date in enumerate(dates):
            eligible = days[days > date]
            if len(eligible) == 0:
                continue
            start = eligible[0]
            end = days[-1]
            if i + 1 < len(dates):
                end = min(end, dates[i + 1])
                end = days[days <= end][-1]
            if start > end:
                continue
            for code in sorted(group.loc[group.query_date == date, 'code'].unique()):
                rows.append({'index': index, 'code': code, 'start': start, 'end': end,
                             'snapshot_query_date': date})
    return pd.DataFrame(rows)


def worker_init(timeout: int) -> None:
    """Each process owns its socket; workers never share SDK module state."""
    socket.setdefaulttimeout(timeout)
    connect()


def resolve_backward_modes(raw: pd.DataFrame, back: pd.DataFrame,
                           factors: pd.DataFrame, ipo_date: str = '') -> pd.DataFrame:
    """Accept mode 3 only where the independent backward factor is exactly one.

    Preserve the vendor files. Before the first corporate action the cumulative
    backward factor is one; the first factor record must also confirm this anchor.
    Unknown modes, adjusted dates and differing prices remain fatal.
    """
    if not raw.date.equals(back.date) or not back.adjustflag.isin(['1', '3']).all():
        raise ValueError('Invalid mixed backward modes or dates')
    required = {'code', 'dividOperateDate', 'backAdjustFactor'}
    if (not required.issubset(factors.columns) or factors.empty
            or not factors.code.eq(raw.code.iloc[0]).all()
            or factors.dividOperateDate.duplicated().any()
            or not factors.dividOperateDate.is_monotonic_increasing):
        raise ValueError('Invalid independent adjustment factors')
    values = pd.to_numeric(factors.backAdjustFactor, errors='raise')
    if not np.isfinite(values).all() or not values.gt(0).all() or values.iloc[0] != 1:
        raise ValueError('Independent factors lack an initial unit anchor')
    daily = pd.Series(values.to_numpy(), index=factors.dividOperateDate)
    daily = daily.reindex(daily.index.union(pd.Index(back.date))).sort_index().ffill().fillna(1)
    exceptions = back.adjustflag.eq('3')
    if ((back.loc[exceptions, 'date'] < factors.dividOperateDate.iloc[0]).any()
            and raw.date.iloc[0] != ipo_date):
        raise ValueError('Pre-factor unit assumption requires verified IPO start, not a renamed code')
    if (not daily.loc[back.loc[exceptions, 'date']].eq(1).all()
            or not np.allclose(pd.to_numeric(raw.loc[exceptions, 'close']),
                               pd.to_numeric(back.loc[exceptions, 'close']), rtol=0, atol=1e-8)):
        raise ValueError('Unadjusted response conflicts with independent backward factors')
    resolved = back.copy()
    resolved.loc[exceptions, 'adjustflag'] = '1'
    return resolved


def resolve_legacy_backward(raw: pd.DataFrame, back: pd.DataFrame,
                            old_raw: pd.DataFrame, old_back: pd.DataFrame,
                            old_code: str, change_date: str) -> pd.DataFrame:
    """Stitch verified predecessor closes strictly before the disclosed code change."""
    before = raw.date.lt(change_date)
    old_raw = old_raw.loc[old_raw.date.lt(change_date)].reset_index(drop=True)
    old_back = old_back.loc[old_back.date.lt(change_date)].reset_index(drop=True)
    expected = raw.loc[before].reset_index(drop=True)
    comparison = pd.to_numeric(old_raw.close, errors='coerce').copy()
    revised_alias = raw.code.iloc[0] == 'sz.001872'
    if revised_alias:
        revision = old_raw.date.eq('2017-10-24')
        if (revision.sum() != 1 or not old_raw.loc[revision, 'close'].eq('26.5000').all()
                or not expected.loc[expected.date.eq('2017-10-24'), 'close'].eq('26.5000').all()):
            raise ValueError('Historical alias revision differs from inspected source evidence')
    if (not raw.date.equals(back.date) or not expected.date.equals(old_raw.date)
            or not expected.date.equals(old_back.date) or old_raw.date.duplicated().any()
            or not old_raw.code.eq(old_code).all() or not old_back.code.eq(old_code).all()
            or not old_raw.adjustflag.eq('3').all() or not old_back.adjustflag.eq('1').all()
            or not np.allclose(pd.to_numeric(expected.close, errors='coerce'),
                               comparison, equal_nan=True,
                               rtol=0, atol=1e-8)):
        raise ValueError('Predecessor history does not match current-code raw dates and prices')
    resolved = back.copy()
    resolved.loc[before, 'close'] = old_back.close.to_numpy()
    resolved.loc[before, 'adjustflag'] = '1'
    if raw.code.iloc[0] == 'sz.302132':
        # Vendor resets the cumulative scale for the change date only, then
        # restores the predecessor scale next day. Preserve economic returns.
        boundary = raw.index[~before][0]
        if (back.loc[boundary, 'adjustflag'] != '1' or not before.iloc[boundary-1]
                or float(raw.loc[boundary, 'preclose']) <= 0):
            raise ValueError('Missing valid code-change return anchor')
        boundary_close = float(old_back.close.iloc[-1]) * (
            float(raw.loc[boundary, 'close']) / float(raw.loc[boundary, 'preclose']))
        next_day = boundary + 1
        if (next_day >= len(raw) or back.loc[next_day, 'adjustflag'] != '1'
                or not np.isclose(float(back.loc[next_day, 'close']) / boundary_close,
                    float(raw.loc[next_day, 'close']) / float(raw.loc[next_day, 'preclose']),
                    rtol=1e-6, atol=1e-6)):
            raise ValueError('Predecessor scale conflicts with next-day adjusted return')
        resolved.loc[boundary, 'close'] = str(boundary_close)
    if revised_alias:
        # BaoStock's documented price-change adjustment: close_t/preclose_t.
        gross = pd.to_numeric(raw.close) / pd.to_numeric(raw.preclose)
        if not np.isfinite(gross).all() or not gross.gt(0).all():
            raise ValueError('Invalid raw return chain across code change')
        chain = gross.cumprod()
        known = back.adjustflag.eq('1') & pd.to_numeric(back.close, errors='coerce').notna()
        if not known.any():
            raise ValueError('No independent backward anchor after code change')
        anchor = known[known].index[0]
        reconstructed = chain / chain.loc[anchor] * float(back.loc[anchor, 'close'])
        if not np.allclose(reconstructed.loc[known], pd.to_numeric(back.loc[known, 'close']),
                           rtol=1e-6, atol=1e-5):
            raise ValueError('Raw return chain conflicts with valid backward history')
        resolved.loc[before, 'close'] = reconstructed.loc[before].astype(str)
    return resolved


def resolve_alias_raw(raw: pd.DataFrame, replacement: pd.DataFrame) -> pd.DataFrame:
    """Use the predecessor's complete bar for the one audited inconsistent alias bar."""
    selected = raw.date.eq('2017-10-24')
    if (not raw.code.eq('sz.001872').all() or selected.sum() != 1
            or len(replacement) != 1 or list(raw.columns) != list(replacement.columns)
            or replacement.code.iloc[0] != 'sz.000022'
            or replacement.date.iloc[0] != '2017-10-24'
            or replacement.adjustflag.iloc[0] != '3'
            or not raw.loc[selected, 'close'].eq('26.4800').all()
            or replacement.close.iloc[0] != '26.5000'):
        raise ValueError('Unexpected audited alias bar replacement')
    resolved = raw.copy()
    row = replacement.copy()
    row['code'] = 'sz.001872'
    resolved.loc[selected, :] = row.to_numpy()
    return resolved


def resolve_minute_amount(raw: pd.DataFrame, minute: pd.DataFrame) -> pd.DataFrame:
    """Repair an audited daily amount after complete intraday OHLC/volume agreement."""
    if minute.empty:
        raise ValueError('Incomplete intraday evidence for daily amount repair')
    code, date = minute.code.iloc[0], minute.date.iloc[0]
    selected = raw.date.eq(date)
    expected_times = pd.date_range(date+' 09:35', date+' 11:30', freq='5min').append(
        pd.date_range(date+' 13:05', date+' 15:00', freq='5min')).strftime('%Y%m%d%H%M%S') + '000'
    if (date not in AMOUNT_REPAIRS.get(code, []) or not raw.code.eq(code).all()
            or selected.sum() != 1 or len(minute) != 48
            or not minute.code.eq(code).all() or not minute.date.eq(date).all()
            or minute.time.tolist() != expected_times.tolist()):
        raise ValueError('Incomplete intraday evidence for daily amount repair')
    prices = minute[['open', 'high', 'low', 'close']].apply(pd.to_numeric, errors='raise')
    volume = pd.to_numeric(minute.volume, errors='raise')
    amount = pd.to_numeric(minute.amount, errors='raise')
    row = raw.loc[selected].iloc[0]
    daily_prices = pd.to_numeric(row[['open', 'high', 'low', 'close']])
    aggregated_prices = [prices.open.iloc[0], prices.high.max(), prices.low.min(), prices.close.iloc[-1]]
    tolerance = np.maximum(1.0, prices.high.to_numpy()*volume.to_numpy()*.001)
    if (not np.isfinite(prices.to_numpy()).all() or not np.isfinite(volume).all()
            or not np.isfinite(amount).all() or not volume.ge(0).all() or not amount.ge(0).all()
            or not prices.gt(0).all().all()
            or not np.allclose(daily_prices.to_numpy(dtype=float), aggregated_prices, rtol=0, atol=1e-4)
            or volume.sum() != float(row.volume)
            or (amount.to_numpy() < prices.low.to_numpy()*volume.to_numpy()-tolerance).any()
            or (amount.to_numpy() > prices.high.to_numpy()*volume.to_numpy()+tolerance).any()):
        raise ValueError('Intraday prices or volume conflict with daily bar')
    resolved = raw.copy()
    resolved.loc[selected, 'amount'] = str(amount.sum())
    return resolved


def resolve_front_adjustment(raw: pd.DataFrame, back: pd.DataFrame,
                             front: pd.DataFrame) -> pd.DataFrame:
    """Use verified front prices where vendor backward factors contain jumps.

    Qlib's first-observation normalization removes the arbitrary constant scale.
    Sources retain their original adjustment labels and bytes.
    """
    if (not raw.date.equals(front.date) or not raw.code.equals(front.code)
            or not front.adjustflag.eq('2').all() or front.date.duplicated().any()):
        raise ValueError('Front adjustment evidence schema, dates or codes differ')
    close = pd.to_numeric(front.close, errors='coerce')
    active = raw.tradestatus.eq('1') & pd.to_numeric(raw.volume).gt(0)
    consecutive = active & active.shift(1, fill_value=False)
    expected = pd.to_numeric(raw.close) / pd.to_numeric(raw.preclose)
    if (not np.isfinite(close.loc[active]).all() or not close.loc[active].gt(0).all()
            or not np.allclose((close/close.shift(1)).loc[consecutive], expected.loc[consecutive],
                               rtol=1e-4, atol=1e-5)):
        raise ValueError('Front prices do not resolve raw-return discrepancies')
    resolved = back.copy()
    resolved['close'] = front.close.to_numpy()
    resolved['adjustflag'] = '1'  # internal normalization contract only
    return resolved


def prepare_stock(code: str, destination: Path, config: dict, days: pd.Index) -> dict:
    """Download, validate and convert one stock, with exclusive file ownership."""
    price = {}
    for name, flag in [('raw', '3'), ('back', '1')]:
        requested_fields = config['fields'] if name == 'raw' else BACK_FIELDS
        price[name] = cache(destination / 'raw' / f'{code}_{name}.csv',
            lambda: bs.query_history_k_data_plus(code, requested_fields,
                start_date=config['start'], end_date=config['end'], frequency='d', adjustflag=flag))
        frame = price[name]
        allowed_schemas = [config['fields'].split(',')]
        if name == 'back':
            allowed_schemas.append(BACK_FIELDS.split(','))
        if (list(frame.columns) not in allowed_schemas or not frame.code.eq(code).all()
                or not frame.date.between(config['start'], config['end']).all()):
            raise ValueError(f'Wrong price schema or date range: {code}')
    if code == 'sz.001872':
        replacement = cache(destination/'metadata'/'sz.000022_2017-10-24_raw.csv',
            lambda: bs.query_history_k_data_plus('sz.000022', config['fields'],
                start_date='2017-10-24', end_date='2017-10-24', frequency='d', adjustflag='3'))
        price['raw'] = resolve_alias_raw(price['raw'], replacement)
    for date in AMOUNT_REPAIRS.get(code, []):
        minute = cache(destination/'metadata'/f'{code}_{date}_5min.csv',
            lambda date=date: bs.query_history_k_data_plus(code, 'date,time,code,open,high,low,close,volume,amount',
                start_date=date, end_date=date, frequency='5', adjustflag='3'))
        price['raw'] = resolve_minute_amount(price['raw'], minute)
    if code in FRONT_ADJUSTMENT_REPAIRS:
        front = cache(destination/'metadata'/f'{code}_front_review.csv',
            lambda: bs.query_history_k_data_plus(code, BACK_FIELDS,
                start_date=config['start'], end_date=config['end'], frequency='d', adjustflag='2'))
        price['back'] = resolve_front_adjustment(price['raw'], price['back'], front)
    if code in CODE_CHANGES and not price['back'].adjustflag.eq('1').all():
        old_code, change_date, _ = CODE_CHANGES[code]
        legacy = {}
        for mode, flag in [('raw', '3'), ('back', '1')]:
            legacy[mode] = cache(destination/'metadata'/f'{old_code}_legacy_{mode}.csv',
                lambda flag=flag: bs.query_history_k_data_plus(old_code, BACK_FIELDS,
                    start_date=config['start'], end_date=config['end'], frequency='d', adjustflag=flag))
        price['back'] = resolve_legacy_backward(price['raw'], price['back'],
            legacy['raw'], legacy['back'], old_code, change_date)
    if not price['back'].adjustflag.eq('1').all():
        factors = cache(destination/'metadata'/f'{code}_adjust_factors.csv',
            lambda: bs.query_adjust_factor(code, start_date='1990-01-01', end_date=config['end']))
        basic = pd.read_csv(destination/'metadata'/'stock_basic.csv', dtype=str, keep_default_na=False)
        ipo_date = basic.loc[basic.code.eq(code), 'ipoDate'].iloc[0]
        price['back'] = resolve_backward_modes(price['raw'], price['back'], factors, ipo_date)
    converted = normalize(price['raw'], price['back'], days)
    target = destination / 'csv' / f'{code.replace(".", "")}.csv'
    if target.exists():
        pd.testing.assert_frame_equal(pd.read_csv(target), converted, check_dtype=False,
                                      rtol=1e-10, atol=1e-10)
    else:
        temporary = target.with_suffix('.tmp')
        converted.to_csv(temporary, index=False)
        temporary.replace(target)
    return {'code': code, 'rows': len(converted), 'first': converted.date.min(),
            'last': converted.date.max(), 'sha256': sha256(target)}


def acquire(config: dict, stage: str, limit: int, smoke: bool, workers: int = 1) -> None:
    destination = ROOT / config['directory']
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / 'download.lock'
    with lock.open('x', encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    logged_in = False
    try:
        record = destination / 'download_config.json'
        if record.exists() and json.loads(record.read_text(encoding='utf-8')) != config:
            raise ValueError('Acquisition config changed; use a new snapshot directory')
        if not record.exists():
            save_json(record, config)
        for folder in ['pools', 'raw', 'csv', 'metadata']:
            (destination / folder).mkdir(exist_ok=True)
        reuse_frozen_prices(destination, config)
        socket.setdefaulttimeout(config['timeout_seconds'])
        connect()
        logged_in = True
        calendar = cache(destination / 'metadata/calendar.csv', lambda: bs.query_trade_dates(
            start_date=config['start'], end_date=config['end']))
        days = pd.Index(calendar.loc[calendar.is_trading_day == '1', 'calendar_date'])
        if len(days) == 0 or days.duplicated().any() or not days.is_monotonic_increasing:
            raise ValueError('Invalid calendar')
        cache(destination / 'metadata/stock_basic.csv', lambda: bs.query_stock_basic())
        dates = pd.date_range(config['universe_start'], config['end'], freq=config['snapshot_frequency']).strftime('%Y-%m-%d').tolist()
        if smoke:
            dates = sorted({dates[0], dates[-1]})
        frames = []
        snapshot_checks = []
        queries = {'hs300': bs.query_hs300_stocks, 'zz500': bs.query_zz500_stocks}
        for i, date in enumerate(dates):
            for index, count in config['indices'].items():
                frame = cache(destination / 'pools' / f'{index}_{date}.csv',
                              lambda: queries[index](date=date))
                check = validate_snapshot(frame, index, date, count)
                snapshot_checks.append(check)
                if not check['count_matches_target']:
                    print(f'Coverage warning: {index} {date}: {len(frame)}/{count}', flush=True)
                frames.append(frame.assign(index=index, query_date=date))
            if i % 10 == 0 or i == len(dates)-1:
                save_json(destination / ('smoke_status.json' if smoke else 'status.json'),
                          {'phase': 'pools_in_progress', 'completed_weeks': i+1,
                           'requested_weeks': len(dates), 'last_query_date': date})
                save_json(destination / ('smoke_pool_audit.json' if smoke else 'pool_audit.json'),
                          {'snapshots_checked': len(snapshot_checks),
                           'count_exceptions': [r for r in snapshot_checks if not r['count_matches_target']],
                           'policy': 'Preserve vendor response; no synthetic replacement or survivor filtering'})
                print(f'Pools {i+1}/{len(dates)} weeks: {date}', flush=True)
        snapshots = pd.concat(frames, ignore_index=True)
        codes = sorted(snapshots.code.unique())
        prefix = 'smoke_' if smoke else ''
        snapshots.to_csv(destination / f'{prefix}membership_snapshots.csv', index=False)
        intervals = membership_intervals(snapshots, days[days >= config['universe_start']])
        intervals.to_csv(destination / f'{prefix}membership_intervals.csv', index=False)
        pd.DataFrame({'code': codes}).to_csv(destination / f'{prefix}download_universe.csv', index=False)
        print(f'Historical union: {len(codes)} stocks; daily membership remains time-varying', flush=True)
        if stage == 'pools':
            save_json(destination / f'{prefix}status.json', {'phase': 'pools_complete', 'weeks': len(dates),
                      'stocks': len(codes), 'limitations': config['limitations']})
            return
        for benchmark in config['benchmarks']:
            frame = cache(destination / 'metadata' / f'{benchmark}.csv', lambda: bs.query_history_k_data_plus(
                benchmark, 'date,code,open,high,low,close,preclose,volume,amount,pctChg',
                start_date=config['start'], end_date=config['end'], frequency='d', adjustflag='3'))
            if frame.date.duplicated().any() or set(frame.date) != set(days):
                raise ValueError(f'Incomplete benchmark: {benchmark}')
        chosen = codes[:limit] if limit else codes
        records = []
        failures = []
        executor = ProcessPoolExecutor(max_workers=workers, initializer=worker_init,
                                       initargs=(config['timeout_seconds'],))
        try:
            futures = {executor.submit(prepare_stock, code, destination, config, days): code for code in chosen}
            for future in as_completed(futures):
                try:
                    item = future.result()
                except (ValueError, RuntimeError, OSError) as error:
                    failures.append({'code': futures[future], 'type': type(error).__name__, 'message': str(error)})
                    save_json(destination / f'{prefix}price_failures.json', {'failed_stocks': failures})
                    print(f'Price failure (continuing other stocks): {failures[-1]}', flush=True)
                    continue
                records.append(item)
                i = len(records)
                if i % 10 == 0 or i == len(chosen):
                    save_json(destination / f'{prefix}status.json', {'phase': 'prices_in_progress',
                        'completed': i, 'requested': len(chosen), 'universe_stocks': len(codes),
                        'last_code': item['code'], 'workers': workers})
                    print(f'Prices {i}/{len(chosen)}: {item["code"]}', flush=True)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        save_json(destination / f'{prefix}price_failures.json', {'failed_stocks': failures})
        if failures:
            raise RuntimeError(f'{len(failures)} stocks failed validation; see {prefix}price_failures.json; snapshot is incomplete')
        records.sort(key=lambda item: item['code'])
        if smoke or limit:
            save_json(destination / f'{prefix}price_check.json', {'scope': 'partial only', 'instruments': records})
            return
        save_json(destination / 'prices_manifest.json', {'instruments': records, 'config': config,
                    'normalization_code_sha256': sha256(Path(__file__)),
                    'sdk_version': importlib.metadata.version('baostock'), 'limitations': config['limitations'],
                    'raw_fields': config['fields'].split(','),
                    'backward_required_fields': BACK_FIELDS.split(','), 'price_workers': workers})
        if stage == 'all':
            provenance = json.loads((ROOT / 'third_party/qlib/provenance.json').read_text())
            tool = ROOT / 'third_party/qlib/dump_bin.py'
            if sha256(tool) != provenance['dump_bin.py']['sha256']:
                raise ValueError('Pinned Qlib converter hash mismatch')
            qlib_dir = destination / 'qlib'
            # An interrupted conversion has a separate pending directory and is safely repeatable.
            pending = destination / 'qlib_pending'
            if qlib_dir.exists():
                raise FileExistsError('Completed Qlib data already exists; not overwriting')
            subprocess.run([sys.executable, str(tool), 'dump_all', '--data_path', str(destination/'csv'),
                '--qlib_dir', str(pending), '--max_workers', '1', '--include_fields',
                'open,high,low,close,volume,vwap,factor,change,amount,raw_close,raw_volume,tradestatus,is_st,turn,float_cap_proxy,pct_chg'], check=True, cwd=ROOT)
            # Explicit index universes prevent accidental use of the historical union.
            for index in config['indices']:
                part = intervals.loc[intervals['index'] == index].copy()
                part['symbol'] = part.code.str.replace('.', '', regex=False).str.upper()
                part[['symbol', 'start', 'end']].to_csv(pending/'instruments'/f'{index}_weekly_conservative.txt',
                                                      sep='\t', header=False, index=False)
            pending.rename(qlib_dir)
        save_json(destination / 'status.json', {'phase': 'complete' if stage == 'all' else 'prices_complete',
            'stocks': len(codes), 'rows': sum(r['rows'] for r in records),
            'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'limitations': config['limitations']})
    except Exception as error:
        save_json(destination / 'last_error.json', {'type': type(error).__name__, 'message': str(error),
                  'at_utc': datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        if logged_in:
            bs.logout()
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_expanded.yaml')
    parser.add_argument('--stage', choices=['pools', 'prices', 'all'], default='all')
    parser.add_argument('--limit', type=int, default=0, help='Partial price check; never marked complete')
    parser.add_argument('--smoke', action='store_true', help='Check first/last snapshots and at most two stocks')
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2,
                        help='Independent price-query processes; no shared SDK sockets')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    configuration = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    acquire(configuration, args.stage, 2 if args.smoke else args.limit, args.smoke, args.workers)
