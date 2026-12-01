"""Audit execution references and historical industry metadata before Qlib backtests."""

import argparse
import hashlib
import json
import socket
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Callable

import baostock as bs
import numpy as np
import pandas as pd
import yaml

from check_data_source import collect
from src.dataset import ROOT


RULE_SOURCES = {
    'main_board_2023': 'https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml',
    'risk_warning_2021': 'https://investor.szse.cn/knowledge/t20210127_584469.html',
    'chinext_2020': 'https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html',
    'stamp_tax_change': 'https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20230827_5725662.shtml',
}


def daily_price_band(code: str, day: str, is_st: int) -> Decimal:
    """Historical ordinary-board/ST/ChiNext bands for this pre-2018 cohort only.

    IPO, relisting, delisting-interval and other exceptional rules are not inferred
    from this field. Out-of-band bars must be reviewed separately.
    """
    if pd.Timestamp(day) > pd.Timestamp('2025-12-31') or is_st not in (0, 1):
        raise ValueError('Rule date or ST status outside audited scope')
    if code.startswith('sz.30') and day >= '2020-08-24':
        return Decimal('0.20')
    if not (code.startswith('sz.00') or code.startswith('sz.30') or code.startswith('sh.60')):
        raise ValueError(f'Unsupported board: {code}')
    return Decimal('0.05') if is_st else Decimal('0.10')


def rounded_limits(preclose: str, band: Decimal) -> tuple:
    """Round theoretical RMB price limits to a cent, including half-cent ties."""
    reference = Decimal(str(preclose))
    if not reference.is_finite() or reference <= 0:
        raise ValueError('Need a positive official ex-rights reference price')
    tick = Decimal('0.01')
    upper = (reference * (1 + band)).quantize(tick, rounding=ROUND_HALF_UP)
    lower = (reference * (1 - band)).quantize(tick, rounding=ROUND_HALF_UP)
    return float(upper), float(lower)


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def source_frame(directory: Path, name: str, query: Callable[[], object]) -> pd.DataFrame:
    """Cache a complete API response or a local table without reparsing a table."""
    path = directory / name
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    result = query()
    frame = result.copy() if isinstance(result, pd.DataFrame) else collect(result)
    frame.to_csv(path, index=False, encoding='utf-8')
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/research.yaml')
    parser.add_argument('--resume', type=Path, help='Continue an incomplete audit directory without overwriting source responses')
    parser.add_argument('--final-freeze', type=Path, help='Required matching hash freeze for final financial data')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    final = pd.Timestamp(config['data']['end']) >= pd.Timestamp(config['final_holdout'][0])
    final_record = None
    if final:
        if args.final_freeze is None:
            raise ValueError('Final financial-data audit requires a prior hash freeze')
        final_record = json.loads(args.final_freeze.read_text())
        expected = final_record['source_sha256']['src/audit_trading.py']
        if (hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != expected or
                final_record['data_config'] != config or
                final_record['data_config_sha256'] != hashlib.sha256((ROOT / args.config).read_bytes()).hexdigest()):
            raise ValueError('Final audit code/config differs from its freeze')
    source = ROOT / config['data']['directory']
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['config'] != config:
        raise ValueError('Frozen source and config differ')
    if final and manifest['freeze_sha256'] != hashlib.sha256(args.final_freeze.read_bytes()).hexdigest():
        raise ValueError('Final financial source belongs to another freeze')
    for name, digest in manifest['raw_sha256'].items():
        if hashlib.sha256((source / 'raw' / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen raw source changed: {name}')
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root_name = 'trading_audit_final' if final else 'trading_audit'
    destination = args.resume.resolve() if args.resume else ROOT / 'data' / root_name / identifier
    allowed_root = (ROOT / 'data' / root_name).resolve()
    if allowed_root not in destination.parents:
        raise ValueError('Resume path must stay inside this project trading-audit directory')
    if (destination / 'summary.json').exists():
        raise FileExistsError('Completed audit is frozen; use its recorded directory')
    destination.mkdir(parents=True, exist_ok=args.resume is not None)
    raw_dir, csv_dir = destination / 'raw', destination / 'csv'
    raw_dir.mkdir(exist_ok=args.resume is not None)
    csv_dir.mkdir(exist_ok=args.resume is not None)
    audit_config = {'source_manifest_sha256': hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(),
                    'config': config, 'industry_dates': ['2018-01-02', '2021-12-31']}
    record = destination / 'audit_config.json'
    if record.exists() and json.loads(record.read_text(encoding='utf-8')) != audit_config:
        raise ValueError('Resume source/config changed')
    if not record.exists():
        save_json(record, audit_config)
    print(f'Audit directory: {destination}', flush=True)

    def source_file(name, query):
        return source_frame(raw_dir, name, query)

    socket.setdefaulttimeout(final_record['spec']['data']['network_timeout_seconds'] if final else 20)
    login = bs.login()
    if login.error_code != '0':
        raise RuntimeError(f'BaoStock login failed: {login.error_code} {login.error_msg}')
    rows, metadata, exceptions, pct_exceptions = [], [], [], []
    selected = {item['code'] for item in manifest['instruments']}
    fields = 'date,code,close,preclose,pctChg,tradestatus,isST'
    try:
        # Calendar only: Qlib needs one later interval endpoint even when no later
        # prices or labels are loaded. Preserve complete holiday/weekend evidence.
        boundary_start = str((pd.Timestamp(config['data']['end']) + pd.Timedelta(days=1)).date())
        boundary_end = str((pd.Timestamp(config['data']['end']) + pd.Timedelta(days=21)).date())
        source_file('future_calendar.csv', lambda: bs.query_trade_dates(start_date=boundary_start, end_date=boundary_end))
        for day in audit_config['industry_dates']:
            if final:
                parent_file = Path(final_record['parents']['trading_audit']) / 'raw' / f'industry_{day}.csv'
                expected = final_record['input_sha256'][str(parent_file.resolve())]
                if hashlib.sha256(parent_file.read_bytes()).hexdigest() != expected:
                    raise ValueError('Frozen historical industry source changed')
                industry = source_file(f'industry_{day}.csv', lambda: pd.read_csv(parent_file, dtype=str, keep_default_na=False))
            else:
                industry = source_file(f'industry_{day}.csv', lambda: bs.query_stock_industry(date=day))
            required = {'updateDate', 'code', 'industry', 'industryClassification'}
            if not required.issubset(industry.columns):
                raise ValueError('Industry response has an unexpected schema')
            cohort = industry.loc[industry['code'].isin(selected)].copy()
            future = pd.to_datetime(cohort['updateDate'], errors='coerce') > pd.Timestamp(day)
            valid_date = pd.to_datetime(cohort['updateDate'], errors='coerce').notna()
            usable = bool(len(cohort) > 0 and valid_date.all() and not future.any() and not cohort['code'].duplicated().any())
            cohort.to_csv(destination / f'industry_cohort_{day}.csv', index=False, encoding='utf-8')
            metadata.append({'requested_date': day, 'provider_rows': len(industry), 'cohort_rows': len(cohort),
                             'future_dated_rows': int(future.sum()), 'usable_for_descriptive_exposure': usable,
                             'missing_codes': sorted(selected - set(cohort['code'])),
                             'limitation': 'Vendor historical query, not certified historical database vintage; no automatic forward fill or latest-date fallback'})
        for number, item in enumerate(manifest['instruments'], 1):
            code = item['code']
            print(f'Execution references {number}/{len(selected)}: {code}', flush=True)
            raw = pd.read_csv(source / 'raw' / f'{code}_raw.csv', dtype=str, keep_default_na=False)
            if 'preclose' in raw:
                reference = source_file(f'{code}_reference.csv', lambda: raw[fields.split(',')].copy())
            else:
                reference = source_file(f'{code}_reference.csv', lambda: bs.query_history_k_data_plus(
                    code, fields, start_date=config['data']['start'], end_date=config['data']['end'], frequency='d', adjustflag='3'))
            if (list(reference.columns) != fields.split(',') or not reference['date'].equals(raw['date']) or
                    not reference['code'].eq(code).all() or reference['date'].duplicated().any()):
                raise ValueError(f'Quote reference schema/dates differ: {code}')
            for field in ['close', 'tradestatus', 'isST', 'pctChg']:
                a = pd.to_numeric(reference[field], errors='coerce')
                b = pd.to_numeric(raw[field], errors='coerce')
                if not np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-8):
                    raise ValueError(f'New response disagrees with frozen {code} {field}')
            converted = pd.read_csv(source / 'csv' / f'{code.replace(".", "")}.csv')
            if not converted['date'].equals(reference['date']):
                raise ValueError('Converted and reference dates differ')
            active = reference['tradestatus'].eq('1') & pd.to_numeric(raw['volume'], errors='coerce').gt(0)
            preclose = pd.to_numeric(reference['preclose'], errors='coerce')
            if not np.isfinite(preclose.loc[active]).all() or not preclose.loc[active].gt(0).all():
                raise ValueError(f'Invalid active reference price: {code}')
            limits = [rounded_limits(price, daily_price_band(code, day, int(st))) if tradable else (np.nan, np.nan)
                      for price, day, st, tradable in zip(reference['preclose'], reference['date'], reference['isST'], active)]
            upper, lower = np.asarray(limits).T
            close = pd.to_numeric(reference['close'], errors='coerce')
            high = pd.to_numeric(raw['high'], errors='coerce')
            low = pd.to_numeric(raw['low'], errors='coerce')
            out_of_band = active & ((high > upper + 1e-6) | (low < lower - 1e-6))
            pct_difference = ((close / preclose - 1) * 100 - pd.to_numeric(reference['pctChg'], errors='coerce')).abs()
            dev = reference['date'].ge(config['segments']['test'][0]) & reference['date'].le(config['data']['end'])
            for index in reference.index[out_of_band & dev]:
                exceptions.append({'code': code, 'date': reference.loc[index, 'date'],
                                   'high': float(high[index]), 'low': float(low[index]),
                                   'upper': float(upper[index]), 'lower': float(lower[index]),
                                   'preclose': float(preclose[index]), 'is_st': int(reference.loc[index, 'isST'])})
            for index in reference.index[active & dev & pct_difference.gt(0.02)]:
                pct_exceptions.append({'code': code, 'date': reference.loc[index, 'date'],
                                       'absolute_percentage_point_error': float(pct_difference[index])})
            converted['reference_close'] = preclose
            converted['upper_limit'] = upper
            converted['lower_limit'] = lower
            # Do not invent fills on anomalous/unclassified bars; retain their prices for valuation.
            reference_unknown = active & pct_difference.gt(0.02)
            converted['limit_buy'] = ((~active) | out_of_band | reference_unknown | close.ge(upper - 1e-6)).astype(int)
            converted['limit_sell'] = ((~active) | out_of_band | reference_unknown | close.le(lower + 1e-6)).astype(int)
            converted.to_csv(csv_dir / f'{code.replace(".", "")}.csv', index=False, encoding='utf-8')
            rows.append({'code': code, 'source_rows': len(raw), 'development_rows': int(dev.sum()),
                         'development_active': int((dev & active).sum()), 'development_inactive': int((dev & ~active).sum()),
                         'development_st_rows': int((dev & reference['isST'].eq('1')).sum()),
                         'development_limit_buy': int(converted.loc[dev, 'limit_buy'].sum()),
                         'development_limit_sell': int(converted.loc[dev, 'limit_sell'].sum()),
                         'development_out_of_band': int((dev & out_of_band).sum()),
                         'last_source_date': raw['date'].max()})
    finally:
        bs.logout()
    if final:
        rows = [{('final_' + key[len('development_'):] if key.startswith('development_') else key): value
                 for key, value in row.items()} for row in rows]
    prefix = 'final_' if final else 'development_'
    totals_key = prefix + 'totals'
    pd.DataFrame(rows).to_csv(destination / 'stock_audit.csv', index=False)
    pd.DataFrame(exceptions, columns=['code', 'date', 'high', 'low', 'upper', 'lower', 'preclose', 'is_st']).to_csv(destination / 'out_of_band.csv', index=False)
    pd.DataFrame(pct_exceptions, columns=['code', 'date', 'absolute_percentage_point_error']).to_csv(destination / 'pct_exceptions.csv', index=False)
    report = {'passed_source_alignment': True, 'instruments': len(rows), 'industry': metadata,
              totals_key: {field: sum(row[field] for row in rows) for field in rows[0] if field.startswith(prefix)},
              prefix + 'pct_reference_exceptions': len(pct_exceptions),
              'execution_bands_ready': len(exceptions) == 0 and len(pct_exceptions) == 0,
              'rule_sources': RULE_SOURCES,
              'raw_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw_dir.glob('*.csv'))},
              'derived_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(csv_dir.glob('*.csv'))},
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'final_holdout_financial_data_accessed': final,
              'calendar_boundary_only': not final,
              'limitations': ['Daily closing-limit flags do not certify auction queue fills',
                  'Exceptional bars need manual review; their buy and sell orders are blocked in the derived data',
                  'Source prices are not a certified point-in-time database',
                  'Float-cap proxy is turnover-derived; no authoritative total-cap or neutrality claim',
                  'No returns or costs have been backtested in this data audit']}
    save_json(destination / 'summary.json', report)
    save_json(ROOT / 'data' / root_name / 'latest.json', {'directory': str(destination)})
    print(json.dumps({'directory': str(destination), 'industry': metadata, 'totals': report[totals_key],
                      'execution_bands_ready': report['execution_bands_ready']}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
