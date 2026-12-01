"""Validate, freeze and execute the predeclared final holdout without model retuning."""

import argparse
import hashlib
import importlib.metadata
import json
import socket
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import baostock as bs
import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.constant import REG_CN
from qlib.contrib.data.handler import Alpha158
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.workflow import R

from check_data_source import collect
from src.backtest import (RecordedTopk, RankedSignal, execution_audit, latest,
                          nav_metrics, position_outputs, save_json, trading_provider)
from src.compare_models import paired_block_interval
from src.dataset import ActiveSignalFilter, ROOT
from src.evaluate import describe, evaluate
from src.prepare_data import FIELDS, normalize
from src.robustness import fit_window, market_states, state_block_interval


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict:
    """Freeze executable code, configuration, package lock and upstream converter."""
    paths = list(ROOT.glob('*.py')) + list((ROOT / 'src').glob('*.py'))
    paths += list((ROOT / 'configs').glob('*.yaml')) + list((ROOT / 'tests').glob('*.py'))
    paths += [ROOT / name for name in ['requirements.txt', 'requirements-lock.txt', '.gitattributes']]
    paths += list((ROOT / 'third_party/qlib').glob('*'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths) if p.is_file()}


def environment_versions() -> dict:
    return {'python': sys.version, **{name: importlib.metadata.version(name) for name in
            ['pyqlib', 'lightgbm', 'numpy', 'pandas', 'scikit-learn', 'baostock']}}


def parent_runs() -> dict:
    return {'comparison': str(latest('results/comparison_research')),
            'robustness': str(latest('results/robustness')),
            'trading_audit': str(latest('data/trading_audit'))}


def load_frame(config: dict) -> tuple:
    """Official Alpha158/label processors with no final-metric selection logic."""
    source = ROOT / config['data']['directory']
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['config'] != config:
        raise ValueError('Data manifest differs from requested configuration')
    for name, expected in manifest['raw_sha256'].items():
        if digest(source / 'raw' / name) != expected:
            raise ValueError(f'Raw model input changed: {name}')
    qlib.init(provider_uri=str(source / 'qlib'), region=REG_CN,
              kernels=1, expression_cache=None, dataset_cache=None)
    handler = Alpha158(instruments='all', start_time=config['segments']['train'][0],
        end_time=config['segments']['test'][1], fit_start_time=config['segments']['train'][0],
        fit_end_time=config['segments']['train'][1], infer_processors=[ActiveSignalFilter()],
        label=([config['label']], ['LABEL0']))
    frame = handler.fetch(col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
    learned = handler.fetch(col_set='label', data_key=DataHandlerLP.DK_L).iloc[:, 0].reindex(frame.index)
    return frame['feature'], frame['label']['LABEL0'], learned, pd.DatetimeIndex(D.calendar())


def frozen_predict(features: pd.DataFrame, name: str, parents: dict, fold: Path = None) -> pd.Series:
    """Restore CSV preprocessing and public LightGBM text models, never refit them."""
    comparison, robust = Path(parents['comparison']), Path(parents['robustness'])
    if fold is not None:
        preprocessing, model_file = fold / 'preprocessing.csv', fold / 'model.txt'
    elif name in ['equal_weight', 'ridge']:
        preprocessing, model_file = comparison / 'alpha158/preprocessing.csv', None
    else:
        folder = robust / name / 'fold'
        preprocessing, model_file = folder / 'preprocessing.csv', folder / 'model.txt'
    stats = pd.read_csv(preprocessing).set_index('feature')
    x = features.loc[:, stats.index].astype(np.float64).fillna(stats['median'])
    x = (x - stats['mean']) / stats['scale']
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Frozen preprocessing produced nonfinite input')
    if name == 'equal_weight' and fold is None:
        signs = pd.read_csv(comparison / 'alpha158/equal_weight_signs.csv').set_index('feature')['sign']
        score = x.to_numpy() @ signs.reindex(stats.index).to_numpy() / len(stats)
    elif name == 'ridge' and fold is None:
        coefficient = pd.read_csv(comparison / 'alpha158/ridge_coefficients.csv').set_index('feature')['coefficient']
        score = x.to_numpy() @ coefficient.reindex(stats.index).to_numpy()
    else:
        model = lgb.Booster(model_file=str(model_file))
        score = model.predict(x.to_numpy(), num_threads=2)
    result = pd.Series(score, index=features.index, name='score')
    if not np.isfinite(result).all():
        raise ValueError('Frozen model returned nonfinite predictions')
    return result


def quarterly_segments(method: str, quarter: pd.Period, start: pd.Timestamp,
                       end: pd.Timestamp, train_origin: str) -> dict:
    valid_start = quarter.start_time - pd.DateOffset(months=6)
    train_start = pd.Timestamp(train_origin) if method == 'expanding' else valid_start - pd.DateOffset(years=3)
    return {'train': (str(train_start.date()), str(valid_start.date())),
            'valid': (str(valid_start.date()), str(quarter.start_time.date())),
            'test': (str(max(start, quarter.start_time).date()),
                     str(min(end + pd.Timedelta(days=1), quarter.end_time.normalize() + pd.Timedelta(days=1)).date()))}


def validate() -> None:
    """Exercise final-run code on development inputs and compare saved predictions."""
    parents = parent_runs()
    config = yaml.safe_load((ROOT / 'configs/research.yaml').read_text(encoding='utf-8'))
    features, raw, learned, calendar = load_frame(config)
    cached = pd.read_parquet(ROOT / 'results/feature_check_research/alpha158_raw.parquet')
    expected = cached.loc[cached[('feature', 'OPEN0')].notna()]
    pd.testing.assert_frame_equal(features, expected['feature'], check_exact=True)
    pd.testing.assert_series_equal(raw, expected['label']['LABEL0'], check_names=False, check_exact=True)
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/final_validation' / identifier
    destination.mkdir(parents=True)
    checks = []
    for name in ['equal_weight', 'ridge', 'static', 'top40']:
        path = (Path(parents['comparison']) / f'alpha158/{name}/test/predictions.parquet'
                if name in ['equal_weight', 'ridge'] else Path(parents['robustness']) / name / 'predictions.parquet')
        reference = pd.read_parquet(path)
        restored = frozen_predict(features.loc[reference.index], name, parents)
        error = float((restored - reference['score']).abs().max())
        if error > 1e-10:
            raise ValueError(f'Frozen {name} replay changed: {error}')
        checks.append({'model': name, 'kind': 'frozen_static', 'rows': len(reference), 'max_error': error})
    start, end = map(pd.Timestamp, config['segments']['test'])
    with R.start(experiment_name='final_runner_development_validation', recorder_name=identifier, uri=(ROOT / 'mlruns').as_uri()):
        for method in ['rolling', 'expanding', 'rolling_fixed_rounds']:
            for quarter in pd.period_range(start, end, freq='Q'):
                folder = Path(parents['robustness']) / method / str(quarter)
                reference = pd.read_parquet(folder / 'predictions.parquet')
                restored = frozen_predict(features.loc[reference.index], method, parents, fold=folder)
                error = float((restored - reference['score']).abs().max())
                if error > 1e-10:
                    raise ValueError(f'{method} text-model replay changed')
                segments = quarterly_segments(method, quarter, start, end, config['segments']['train'][0])
                previous = json.loads((folder / 'fold.json').read_text())
                for split in ['train', 'valid']:
                    if segments[split] != (previous[split]['requested_start'], previous[split]['exclusive_stop']):
                        raise ValueError('Final window generator differs from development protocol')
                checks.append({'model': method, 'fold': str(quarter), 'kind': 'frozen_quarter', 'rows': len(reference), 'max_error': error})
                if quarter == pd.period_range(start, end, freq='Q')[0]:
                    print(f'Refit development validation: {method} {quarter}', flush=True)
                    scores, _, _ = fit_window(features, learned, raw, calendar, segments, config['model'],
                        destination / method, 2 if method == 'rolling_fixed_rounds' else None)
                    error = float((scores['score'] - reference['score']).abs().max())
                    if not scores.index.equals(reference.index) or error > 1e-10:
                        raise ValueError(f'{method} refit changed development predictions')
                    checks.append({'model': method, 'fold': str(quarter), 'kind': 'refit', 'rows': len(scores), 'max_error': error})
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True, cwd=ROOT)
    report = {'passed': True, 'parents': parents, 'source_sha256': source_hashes(), 'versions': environment_versions(),
              'checks': checks, 'final_financial_data_accessed': False}
    save_json(destination / 'validation.json', report)
    save_json(ROOT / 'results/final_validation/latest.json', {'directory': str(destination)})
    print(json.dumps({'directory': str(destination), 'passed': True, 'checks': len(checks),
                      'max_prediction_difference': max(row['max_error'] for row in checks)}, indent=2))


def freeze() -> None:
    for path in (ROOT / 'results/final_test').glob('*/state.json'):
        previous = json.loads(path.read_text())
        if previous['phase'] in ['opened', 'evaluated', 'complete']:
            raise RuntimeError('A final evaluation was already opened; do not create a second independent holdout round')
        if previous['phase'] != 'invalidated_before_opening':
            raise RuntimeError('An unopened freeze already exists; resume it or explicitly record its invalidation')
    validation_path = latest('results/final_validation') / 'validation.json'
    validation = json.loads(validation_path.read_text())
    if not validation['passed'] or validation['source_sha256'] != source_hashes() or validation['versions'] != environment_versions():
        raise ValueError('Validate the exact current code/environment before freezing')
    status = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if status.strip():
        raise ValueError('Commit the validated source before freezing; working tree is not clean')
    spec = yaml.safe_load((ROOT / 'configs/final_test.yaml').read_text(encoding='utf-8'))
    parent_config = yaml.safe_load((ROOT / 'configs/research.yaml').read_text(encoding='utf-8'))
    config = deepcopy(parent_config)
    config['data'].update({key: spec['data'][key] for key in ['directory', 'start', 'end', 'benchmark', 'extra_fields']})
    config['segments']['test'] = [spec['interval'][0], spec['last_signal_date']]
    config['evaluation_phase'] = 'final'
    parent_source = ROOT / parent_config['data']['directory']
    manifest = json.loads((parent_source / 'manifest.json').read_text())
    paths = [validation_path, parent_source / 'manifest.json']
    paths += list((parent_source / 'raw').glob('*.csv')) + list((parent_source / 'csv').glob('*.csv'))
    for name in ['comparison', 'robustness']:
        folder = Path(validation['parents'][name])
        paths += [p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json', '.csv', '.txt', '.parquet']]
    paths += list((Path(validation['parents']['trading_audit']) / 'raw').glob('industry_*.csv'))
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/final_test' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'data_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    record = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'spec': spec, 'data_config': config,
              'parent_config': parent_config, 'parents': validation['parents'], 'source_sha256': source_hashes(),
              'versions': environment_versions(), 'input_sha256': {str(p.resolve()): digest(p) for p in sorted(set(paths))},
              'cohort': [item['code'] for item in manifest['instruments']],
              'data_config_sha256': digest(destination / 'data_config.yaml'),
              'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
              'validation': str(validation_path), 'final_metrics_opened_at_freeze': False}
    save_json(destination / 'freeze.json', record)
    save_json(destination / 'state.json', {'phase': 'frozen', 'freeze_sha256': digest(destination / 'freeze.json')})
    for name in record['source_sha256']:
        target = destination / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    save_json(ROOT / 'results/final_test/latest.json', {'directory': str(destination)})
    print(json.dumps({'directory': str(destination), 'phase': 'frozen', 'cohort': len(record['cohort']), 'git_commit': record['git_commit']}, indent=2))


def read_run(path: Path = None) -> tuple:
    run = path.resolve() if path else latest('results/final_test')
    if (ROOT / 'results/final_test').resolve() not in run.parents:
        raise ValueError('Final run must remain inside the project results directory')
    record = json.loads((run / 'freeze.json').read_text())
    state = json.loads((run / 'state.json').read_text())
    current = {name: digest(ROOT / name) for name in record['source_sha256']}
    if state['freeze_sha256'] != digest(run / 'freeze.json') or record['source_sha256'] != current:
        raise ValueError('Frozen protocol/source changed; do not continue final evaluation')
    if record['versions'] != environment_versions() or record['data_config_sha256'] != digest(run / 'data_config.yaml'):
        raise ValueError('Frozen environment or runtime config changed')
    for name, expected in record['input_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen parent input changed: {name}')
    if state.get('data_manifest_sha256'):
        data = ROOT / record['data_config']['data']['directory']
        if digest(data / 'manifest.json') != state['data_manifest_sha256']:
            raise ValueError('Final data manifest changed')
        manifest = json.loads((data / 'manifest.json').read_text())
        for name, expected in manifest['raw_sha256'].items():
            if digest(data / 'raw' / name) != expected:
                raise ValueError(f'Final raw data changed: {name}')
    if state.get('review_sha256') and digest(run / 'event_review.json') != state['review_sha256']:
        raise ValueError('Event review changed after forecasts began')
    return run, record, state


def set_phase(run: Path, state: dict, phase: str, **details) -> None:
    state.update({'phase': phase, **details})
    save_json(run / 'state.json', state)


def check_prefix(old: pd.DataFrame, new: pd.DataFrame, cutoff: str,
                 date_column: str = 'date') -> None:
    """Reject historical revisions rather than silently changing development inputs."""
    prefix = new.loc[new[date_column].le(cutoff)].reset_index(drop=True)
    old = old.reset_index(drop=True)
    if not prefix[date_column].equals(old[date_column]):
        raise ValueError('Historical prefix dates changed')
    for column in old:
        if column not in prefix:
            raise ValueError(f'Historical field missing: {column}')
        if column in [date_column, 'code', 'symbol']:
            if not prefix[column].astype(str).equals(old[column].astype(str)):
                raise ValueError(f'Historical identifier changed: {column}')
        elif not np.allclose(pd.to_numeric(prefix[column], errors='coerce'),
                             pd.to_numeric(old[column], errors='coerce'),
                             rtol=1e-10, atol=1e-8, equal_nan=True):
            raise ValueError(f'Historical numeric prefix changed: {column}')


def prepare(run: Path, record: dict, state: dict) -> None:
    if state['phase'] in ['predicting', 'predictions_ready', 'opened', 'evaluated', 'complete']:
        raise RuntimeError('Do not reacquire data after prediction generation begins')
    config = record['data_config']
    destination = (ROOT / config['data']['directory']).resolve()
    if (ROOT / 'data').resolve() not in destination.parents:
        raise ValueError('Final data directory must remain in project data/')
    destination.mkdir(parents=True, exist_ok=True)
    raw_dir, csv_dir = destination / 'raw', destination / 'csv'
    raw_dir.mkdir(exist_ok=True)
    csv_dir.mkdir(exist_ok=True)
    marker = destination / 'acquisition.json'
    if marker.exists() and json.loads(marker.read_text())['freeze_sha256'] != state['freeze_sha256']:
        raise ValueError('Existing final data belong to another freeze; preserve them')
    if not marker.exists():
        save_json(marker, {'freeze_sha256': state['freeze_sha256'], 'config': config})
    parent = ROOT / record['parent_config']['data']['directory']
    cutoff = record['parent_config']['data']['end']

    def source_file(name, query):
        path = raw_dir / name
        if path.exists():
            return pd.read_csv(path, dtype=str, keep_default_na=False)
        frame = collect(query())
        frame.to_csv(path, index=False, encoding='utf-8')
        return frame

    if not (destination / 'manifest.json').exists():
        set_phase(run, state, 'acquiring')
        socket.setdefaulttimeout(record['spec']['data']['network_timeout_seconds'])
        login = bs.login()
        if login.error_code != '0':
            raise RuntimeError(f'BaoStock login failed: {login.error_code} {login.error_msg}')
        instruments, events = [], []
        try:
            calendar = source_file('calendar.csv', lambda: bs.query_trade_dates(
                start_date=config['data']['start'], end_date=config['data']['end']))
            check_prefix(pd.read_csv(parent / 'raw/calendar.csv', dtype=str), calendar, cutoff, 'calendar_date')
            days = pd.Index(calendar.loc[calendar['is_trading_day'].eq('1'), 'calendar_date'])
            fields = 'date,code,open,high,low,close,preclose,volume,amount,pctChg'
            benchmark = source_file('benchmark.csv', lambda: bs.query_history_k_data_plus(
                config['data']['benchmark'], fields, start_date=config['data']['start'],
                end_date=config['data']['end'], frequency='d', adjustflag='3'))
            if benchmark['date'].duplicated().any() or set(benchmark['date']) != set(days):
                raise ValueError('Final benchmark does not match the trading calendar')
            check_prefix(pd.read_csv(parent / 'raw/benchmark.csv', dtype=str), benchmark, cutoff)
            fields = FIELDS + ''.join(',' + name for name in config['data']['extra_fields'])
            for number, code in enumerate(record['cohort'], 1):
                print(f'Final source {number}/{len(record["cohort"])}: {code}', flush=True)
                frames = {}
                for name, flag in [('raw', '3'), ('back', '1')]:
                    frame = source_file(f'{code}_{name}.csv', lambda: bs.query_history_k_data_plus(
                        code, fields, start_date=config['data']['start'], end_date=config['data']['end'],
                        frequency='d', adjustflag=flag))
                    if (frame.empty or list(frame.columns) != fields.split(',') or not frame['code'].eq(code).all() or
                            not frame['adjustflag'].eq(flag).all()):
                        raise ValueError(f'Invalid final response: {code} {name}')
                    check_prefix(pd.read_csv(parent / 'raw' / f'{code}_{name}.csv', dtype=str, keep_default_na=False), frame, cutoff)
                    frames[name] = frame
                converted = normalize(frames['raw'], frames['back'], days)
                converted['reference_close'] = pd.to_numeric(frames['raw']['preclose'], errors='coerce')
                symbol_file = f'{code.replace(".", "")}.csv'
                check_prefix(pd.read_csv(parent / 'csv' / symbol_file), converted, cutoff)
                target = csv_dir / symbol_file
                if target.exists():
                    pd.testing.assert_frame_equal(pd.read_csv(target), converted, check_dtype=False, rtol=1e-10, atol=1e-10)
                else:
                    converted.to_csv(target, index=False, encoding='utf-8')
                instruments.append({'code': code, 'rows': len(converted), 'first': converted['date'].min(), 'last': converted['date'].max()})
                final_rows = frames['raw'].loc[frames['raw']['date'].ge(record['spec']['interval'][0])]
                if not final_rows.empty:
                    inactive = ~final_rows['tradestatus'].eq('1') | pd.to_numeric(final_rows['volume'], errors='coerce').le(0)
                    longest = int(inactive.groupby((~inactive).cumsum()).sum().max())
                    if longest >= 20 or frames['raw']['date'].max() < config['data']['end']:
                        events.append({'code': code, 'last_quote': frames['raw']['date'].max(),
                                       'longest_inactive_trading_rows': longest, 'review_required': True})
                else:
                    events.append({'code': code, 'last_quote': frames['raw']['date'].max(),
                                   'review_required': False, 'reason': 'Ceased before holdout; no initial holdings and no final entry signal'})
        finally:
            bs.logout()
        # Preserve the original historical pool, without querying or resampling it.
        (raw_dir / 'pool.csv').write_bytes((parent / 'raw/pool.csv').read_bytes())
        save_json(destination / 'manifest.json', {'provider': 'BaoStock', 'config': config,
            'freeze_sha256': state['freeze_sha256'], 'instruments': instruments,
            'retrieved_at_utc': datetime.now(timezone.utc).isoformat(), 'historical_prefix_verified': True,
            'raw_sha256': {p.name: digest(p) for p in sorted(raw_dir.glob('*.csv'))},
            'scope': 'Final fixed historical cohort; not a survivor-filtered or dynamic-index universe'})
        save_json(destination / 'corporate_event_candidates.json', {'events': events})
    manifest = json.loads((destination / 'manifest.json').read_text())
    if manifest['freeze_sha256'] != state['freeze_sha256']:
        raise ValueError('Final source manifest freeze differs')
    for name, expected in manifest['raw_sha256'].items():
        if digest(raw_dir / name) != expected:
            raise ValueError(f'Final raw response changed: {name}')
    if not (destination / 'model_conversion.json').exists():
        header = pd.read_csv(next(csv_dir.glob('*.csv')), nrows=0).columns
        fields = [name for name in header if name not in ['date', 'symbol']]
        subprocess.run([sys.executable, str(ROOT / 'third_party/qlib/dump_bin.py'), 'dump_all',
            '--data_path', str(csv_dir), '--qlib_dir', str(destination / 'qlib'), '--max_workers', '1',
            '--include_fields', ','.join(fields)], cwd=ROOT, check=True)
        save_json(destination / 'model_conversion.json', {'manifest_sha256': digest(destination / 'manifest.json'),
            'binary_sha256': {str(p.relative_to(destination / 'qlib')): digest(p) for p in sorted((destination / 'qlib').rglob('*')) if p.is_file()}})
    audit = ROOT / 'data/trading_audit_final' / run.name
    set_phase(run, state, 'prepared_pending_audit', audit_directory=str(audit), data_manifest_sha256=digest(destination / 'manifest.json'))
    if not (audit / 'summary.json').exists():
        subprocess.run([sys.executable, '-u', '-m', 'src.audit_trading', '--config', str(run / 'data_config.yaml'),
                        '--resume', str(audit), '--final-freeze', str(run / 'freeze.json')], cwd=ROOT, check=True)
    events = json.loads((destination / 'corporate_event_candidates.json').read_text())
    template = {'passed': False, 'data_manifest_sha256': state['data_manifest_sha256'],
                'audit_summary_sha256': digest(audit / 'summary.json'),
                'events': events['events'], 'reviewed_codes': [], 'official_sources': [],
                'price_exception_keys': [], 'reference_exception_keys': [], 'all_exceptions_blocked': True,
                'treatment': 'Native frozen marks plus zero-recovery terminal stress; no survivor exclusions or invented cash settlement'}
    if not (run / 'event_review_template.json').exists():
        save_json(run / 'event_review_template.json', template)
    set_phase(run, state, 'prepared', audit_directory=str(audit))
    print(json.dumps({'phase': 'prepared', 'run': str(run), 'events': events,
                      'next': 'Review corporate-event candidates and price exceptions before prediction'}, indent=2))


def event_review(run: Path, record: dict, state: dict) -> dict:
    path = run / 'event_review.json'
    if not path.exists():
        raise FileNotFoundError('Complete event_review.json from the saved template before prediction')
    review = json.loads(path.read_text())
    if not review.get('passed') or review['data_manifest_sha256'] != state['data_manifest_sha256']:
        raise ValueError('Corporate-event review is missing, incomplete or uses different data')
    destination = ROOT / record['data_config']['data']['directory']
    events = json.loads((destination / 'corporate_event_candidates.json').read_text())['events']
    required = {row['code'] for row in events if row['review_required']}
    if not required.issubset(set(review['reviewed_codes'])):
        raise ValueError('Some event candidates have not been reviewed')
    audit = Path(state['audit_directory'])
    if review['audit_summary_sha256'] != digest(audit / 'summary.json'):
        raise ValueError('Event review uses another execution audit')
    exceptions = pd.read_csv(audit / 'out_of_band.csv')
    expected = {row.code + '|' + row.date for row in exceptions.itertuples()}
    if expected != set(review['price_exception_keys']) or not review['all_exceptions_blocked']:
        raise ValueError('All exceptional price bars must be recorded and blocked')
    reference_exceptions = pd.read_csv(audit / 'pct_exceptions.csv')
    expected_references = {row.code + '|' + row.date for row in reference_exceptions.itertuples()}
    if expected_references != set(review.get('reference_exception_keys', [])):
        raise ValueError('Reference-price exceptions need explicit review')
    for row in pd.concat([exceptions[['code', 'date']], reference_exceptions[['code', 'date']]]).drop_duplicates().itertuples():
        data = pd.read_csv(audit / 'csv' / f'{row.code.replace(".", "")}.csv').set_index('date')
        if not data.loc[row.date, ['limit_buy', 'limit_sell']].eq(1).all():
            raise ValueError('An exceptional execution bar was not blocked')
    sourced_codes = {item.get('code') for item in review.get('official_sources', []) if item.get('url', '').startswith('https://')}
    if not required.issubset(sourced_codes):
        raise ValueError('Event candidates require recorded issuer/exchange evidence')
    return review


def predict(run: Path, record: dict, state: dict) -> None:
    if state['phase'] in ['opened', 'evaluated', 'complete']:
        raise RuntimeError('Final metrics are already opened; do not regenerate predictions')
    if state['phase'] not in ['prepared', 'predicting', 'predictions_ready']:
        raise RuntimeError('Prepare and audit data first')
    event_review(run, record, state)
    config = record['data_config']
    data = ROOT / config['data']['directory']
    if digest(data / 'manifest.json') != state['data_manifest_sha256']:
        raise ValueError('Final source manifest changed')
    conversion = json.loads((data / 'model_conversion.json').read_text())
    for name, expected in conversion['binary_sha256'].items():
        if digest(data / 'qlib' / name) != expected:
            raise ValueError(f'Final model provider changed: {name}')
    if state.get('review_sha256') and state['review_sha256'] != digest(run / 'event_review.json'):
        raise ValueError('Event review changed after prediction began')
    set_phase(run, state, 'predicting', review_sha256=digest(run / 'event_review.json'))
    features, raw, learned, calendar = load_frame(config)
    old = pd.read_parquet(ROOT / 'results/feature_check_research/alpha158_raw.parquet')
    prefix = old.index.intersection(features.index)
    pd.testing.assert_frame_equal(features.loc[prefix], old['feature'].loc[prefix], check_exact=True)
    pd.testing.assert_series_equal(raw.loc[prefix], old['label']['LABEL0'].loc[prefix], check_names=False, check_exact=True)
    start, end = map(pd.Timestamp, config['segments']['test'])
    dates = features.index.get_level_values('datetime')
    index = features.index[(dates >= start) & (dates <= end)]
    if len(index) == 0:
        raise ValueError('No final signal rows')
    last_signal = index.get_level_values('datetime').max()
    if calendar[calendar.get_loc(last_signal) + 2] > pd.Timestamp(record['spec']['interval'][1]):
        raise ValueError('Final labels exceed reserved interval')
    for name in ['equal_weight', 'ridge', 'static', 'top40']:
        folder = run / 'predictions' / name
        if not (folder / 'predictions.parquet').exists():
            folder.mkdir(parents=True, exist_ok=True)
            score = frozen_predict(features.loc[index], name, record['parents'])
            pd.DataFrame({'score': score, 'label': raw.reindex(index)}).to_parquet(folder / 'predictions.parquet')
    with R.start(experiment_name='frozen_final_walk_forward', recorder_name=run.name, uri=(ROOT / 'mlruns').as_uri()):
        for name in ['rolling', 'expanding', 'rolling_fixed_rounds']:
            parts = []
            for quarter in pd.period_range(start, end, freq='Q'):
                folder = run / 'predictions' / name / str(quarter)
                if (folder / 'fold.json').exists() and (folder / 'predictions.parquet').exists():
                    score = pd.read_parquet(folder / 'predictions.parquet')
                else:
                    print(f'Final prediction fold: {name} {quarter}', flush=True)
                    segments = quarterly_segments(name, quarter, start, end, config['segments']['train'][0])
                    score, _, _ = fit_window(features, learned, raw, calendar, segments, config['model'], folder,
                                              2 if name == 'rolling_fixed_rounds' else None, include_error_diagnostics=False)
                parts.append(score)
            pd.concat(parts).sort_index().to_parquet(run / 'predictions' / name / 'predictions.parquet')
    files = {}
    reference = pd.read_parquet(run / 'predictions/static/predictions.parquet')
    for name in record['spec']['models']:
        path = run / 'predictions' / name / 'predictions.parquet'
        scores = pd.read_parquet(path)
        pd.testing.assert_series_equal(scores['label'], reference['label'], check_exact=True)
        if not scores.index.is_unique or not np.isfinite(scores['score']).all():
            raise ValueError('Invalid final prediction keys/scores')
        files[name] = digest(path)
    set_phase(run, state, 'predictions_ready', prediction_sha256=files)
    print(json.dumps({'phase': 'predictions_ready', 'models': len(files), 'rows': len(reference),
                      'metrics_opened': False, 'run': str(run)}, indent=2))


def open_metrics(run: Path, record: dict, state: dict) -> None:
    """Open every fixed model together; never regenerate predictors from these results."""
    if state['phase'] in ['evaluated', 'complete']:
        print((run / 'evaluation/summary.json').read_text())
        return
    if state['phase'] not in ['predictions_ready', 'opened']:
        raise RuntimeError('All fixed predictions must be ready before opening metrics')
    for name, expected in state['prediction_sha256'].items():
        if digest(run / 'predictions' / name / 'predictions.parquet') != expected:
            raise ValueError('Final predictions changed before evaluation')
    if state['phase'] != 'opened':
        set_phase(run, state, 'opened', opened_at_utc=datetime.now(timezone.utc).isoformat())
    destination = run / 'evaluation'
    destination.mkdir(exist_ok=True)
    config = record['data_config']
    benchmark = pd.read_csv(ROOT / config['data']['directory'] / 'raw/benchmark.csv', parse_dates=['date']).set_index('date')['close']
    states, threshold = market_states(benchmark, *record['parent_config']['segments']['train'])
    frozen_threshold = json.loads((Path(record['parents']['robustness']) / 'summary.json').read_text())['volatility_threshold']
    if not np.isclose(threshold, frozen_threshold, rtol=0, atol=1e-12):
        raise ValueError('Original training market-state threshold changed')
    states['state'] = pd.Series(np.where(states['lagged_volatility'].gt(frozen_threshold), 'high', 'low'), index=states.index).where(states['lagged_volatility'].notna())
    states.to_csv(destination / 'market_states.csv')
    rows, daily, breakdowns = [], {}, []
    for name in record['spec']['models']:
        scores = pd.read_parquet(run / 'predictions' / name / 'predictions.parquet')
        metrics = evaluate(scores, destination / name, scope='the frozen final historical cohort')
        metrics['final_holdout_scored'] = True
        save_json(destination / name / 'metrics.json', metrics)
        rows.append({'model': name, 'ic': metrics['ic']['mean'], 'rank_ic': metrics['rank_ic']['mean'],
                     'icir': metrics['ic']['icir'], 'pairs': metrics['evaluated_pairs'],
                     'defined_days': metrics['rank_ic']['days'], 'constant_dates': metrics['constant_prediction_dates'],
                     'unknown_label_rows': metrics['prediction_rows'] - metrics['finite_label_rows']})
        daily[name] = pd.read_csv(destination / name / 'daily_ic.csv', index_col=0, parse_dates=True)
        joined = daily[name].join(states[['state']])
        for grouping, keys in [('year', joined.index.year), ('quarter', joined.index.to_period('Q').astype(str)), ('state', joined['state'])]:
            for group, frame in joined.groupby(keys):
                for metric in ['ic', 'rank_ic']:
                    breakdowns.append({'model': name, 'grouping': grouping, 'group': str(group), 'metric': metric, **describe(frame[metric])})
    intervals, common_rows = [], []
    uncertainty = yaml.safe_load((ROOT / 'configs/robustness.yaml').read_text())['uncertainty']
    blocks = [uncertainty['primary_block_length']] + uncertainty['sensitivity_block_lengths']
    contrasts = [('rolling', 'static'), ('top40', 'static'), ('expanding', 'static'),
                 ('rolling_fixed_rounds', 'static'), ('rolling', 'expanding'), ('rolling', 'rolling_fixed_rounds')]
    for metric in ['ic', 'rank_ic']:
        panel = pd.concat({name: frame[metric] for name, frame in daily.items()}, axis=1)
        common = panel.dropna()
        common.to_csv(destination / f'common_daily_{metric}.csv')
        for name in panel:
            common_rows.append({'model': name, 'metric': metric, 'days': len(common),
                                'mean': None if common.empty else float(common[name].mean())})
        for left, right in contrasts:
            delta = (panel[left] - panel[right]).dropna().to_numpy()
            for block in blocks:
                estimate = (paired_block_interval(delta, block, uncertainty['repetitions'], uncertainty['interval'], config['seed'])
                            if len(delta) >= block else {'days': len(delta), 'mean_difference': None, 'lower': None, 'upper': None,
                                                         'block_length': block, 'available': False})
                intervals.append({'contrast': f'{left}_minus_{right}', 'metric': metric, **estimate})
        static = daily['static'][[metric]].join(states[['state']]).dropna()
        high = static['state'].eq('high').to_numpy()
        for block in blocks:
            estimate = (state_block_interval(static[metric].to_numpy(), high, block, uncertainty['repetitions'], uncertainty['interval'], config['seed'])
                        if len(static) >= block and high.any() and not high.all() else
                        {'days': len(static), 'mean_difference': None, 'lower': None, 'upper': None, 'block_length': block, 'available': False})
            intervals.append({'contrast': 'static_high_minus_low', 'metric': metric, **estimate})
    pd.DataFrame(rows).to_csv(destination / 'model_comparison.csv', index=False)
    pd.DataFrame(common_rows).to_csv(destination / 'common_date_comparison.csv', index=False)
    pd.DataFrame(breakdowns).to_csv(destination / 'breakdowns.csv', index=False)
    pd.DataFrame(intervals).to_csv(destination / 'paired_differences.csv', index=False)
    save_json(destination / 'summary.json', {'passed_compute': True, 'final_holdout_scored': True,
        'primary_comparison': record['spec']['primary_comparison'], 'models': record['spec']['models'],
        'opened_at_utc': state['opened_at_utc'], 'frozen_threshold': frozen_threshold,
        'limitations': ['Retrospective fixed historical cohort; not prospective trading',
                        'Missing terminal/suspension labels are not imputed to zero; matched-pair metrics can have availability bias',
                        'Report all fixed comparisons and coverage; no final-result tuning']})
    set_phase(run, state, 'evaluated')
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(intervals).query("metric == 'rank_ic' and block_length == 20").to_string(index=False))


def final_backtest(run: Path, record: dict, state: dict) -> None:
    if state['phase'] == 'complete':
        print((run / 'backtest/summary.json').read_text())
        return
    if state['phase'] != 'evaluated':
        raise RuntimeError('Evaluate all fixed forecasts before final portfolio analysis')
    review = event_review(run, record, state)
    if state['review_sha256'] != digest(run / 'event_review.json'):
        raise ValueError('Corporate-event treatment changed after predictions')
    audit = Path(state['audit_directory'])
    provider = trading_provider(audit, exception_review=run / 'event_review.json')
    qlib.init(provider_uri=str(provider), region=REG_CN, kernels=1, expression_cache=None, dataset_cache=None)
    calendar = pd.DatetimeIndex(pd.read_csv(provider / 'calendars/day.txt', header=None)[0])
    settings = yaml.safe_load((ROOT / record['spec']['backtest']['protocol']).read_text())
    execution = settings['execution']
    quotes = []
    for path in sorted((audit / 'csv').glob('*.csv')):
        frame = pd.read_csv(path, parse_dates=['date']).set_index(['date', 'symbol'])
        frame.index.names = ['datetime', 'instrument']
        quotes.append(frame)
    quotes = pd.concat(quotes).sort_index()
    industry = pd.read_csv(audit / f"industry_cohort_{settings['risk_audit']['industry_snapshot']}.csv")
    industry = industry.assign(symbol=industry['code'].str.replace('.', '', regex=False).str.upper()).set_index('symbol')['industry']
    data = ROOT / record['data_config']['data']['directory']
    benchmark = pd.read_csv(data / 'raw/benchmark.csv', parse_dates=['date']).set_index('date')['close'].pct_change(fill_method=None)
    predictions = {name: pd.read_parquet(run / 'predictions' / name / 'predictions.parquet') for name in record['spec']['models']}
    reference = predictions['static']
    dates = reference.index.get_level_values('datetime')
    start, end = calendar[calendar.get_loc(dates.min()) + 1], calendar[calendar.get_loc(dates.max()) + 2]
    if end > pd.Timestamp(record['spec']['interval'][1]) or benchmark.loc[start:end].isna().any():
        raise ValueError('Final portfolio dates/benchmark exceed the frozen scope')
    destination = run / 'backtest'
    destination.mkdir(exist_ok=True)
    rows, curves = [], {}
    from qlib.backtest import backtest as qlib_backtest
    for name in record['spec']['models']:
        for scenario, fees in settings['cost_scenarios'].items():
            folder = destination / name / scenario
            if (folder / 'metrics.json').exists():
                metrics = json.loads((folder / 'metrics.json').read_text())
                report = pd.read_csv(folder / 'portfolio.csv', index_col=0, parse_dates=True)
            else:
                print(f'Final backtest: {name} {scenario}', flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                signal = RankedSignal(predictions[name]['score'])
                strategy = RecordedTopk(signal=signal, **{k: v for k, v in settings['strategy'].items() if k != 'class'})
                portfolio, indicators = qlib_backtest(start_time=start, end_time=end, strategy=strategy,
                    executor={'class': 'SimulatorExecutor', 'module_path': 'qlib.backtest.executor',
                              'kwargs': {'time_per_step': 'day', 'generate_portfolio_metrics': True, 'verbose': False}},
                    benchmark=benchmark, account=execution['account_cny'], exchange_kwargs={
                        'freq': 'day', 'codes': sorted(quotes.index.get_level_values('instrument').unique()),
                        'deal_price': execution['deal_price'], 'trade_unit': execution['trade_unit_shares'],
                        'limit_threshold': ('$limit_buy', '$limit_sell'),
                        'volume_threshold': (execution['volume_limit_mode'], f"{execution['volume_participation']}*$volume"),
                        'impact_cost': settings['cost_scope']['impact_cost'], **fees})
                report, positions = portfolio['1day']
                expected = calendar[(calendar >= start) & (calendar <= end)]
                if not report.index.equals(expected):
                    raise ValueError('Final portfolio dropped trading dates')
                orders = pd.DataFrame(strategy.executions, columns=['datetime', 'instrument', 'direction',
                    'requested_adjusted_shares', 'filled_adjusted_shares', 'factor', 'value', 'cost', 'price'])
                checks = execution_audit(orders, report, quotes, signal, calendar, fees, execution, execution['account_cny'])
                risk = position_outputs(positions, quotes, industry, folder)
                net = report['return'] - report['cost']
                statistics = nav_metrics(net, settings['evaluation']['annualization'])
                terminal_weight = sum(item['weight'] for item in risk['terminal_unresolved_holdings'])
                if not 0 <= terminal_weight <= 1 + 1e-9:
                    raise ValueError('Invalid unresolved terminal exposure')
                stress_value = report['account'].iloc[-1] * max(0.0, 1 - terminal_weight)
                metrics = {**statistics, **checks, **risk, 'terminal_unresolved_weight': terminal_weight,
                    'zero_recovery_stress_total_return': float(stress_value / execution['account_cny'] - 1),
                    'mean_buy_plus_sell_turnover': float(report['turnover'].mean()),
                    'benchmark_total_return': float((1 + report['bench']).prod() - 1),
                    'mean_daily_active_return': float((net - report['bench']).mean()),
                    'final_holdout_scored': True,
                    'valuation_scope': 'Native frozen-mark value and terminal zero-recovery stress; not certified realized proceeds'}
                report['net_return'], report['net_nav'] = net, (1 + net).cumprod()
                report.to_csv(folder / 'portfolio.csv')
                orders.to_csv(folder / 'executions.csv', index=False)
                pd.DataFrame(signal.trace).to_csv(folder / 'signal_queries.csv', index=False)
                indicators['1day'][0].to_csv(folder / 'trade_indicators.csv')
                save_json(folder / 'metrics.json', metrics)
            rows.append({'model': name, 'scenario': scenario, **{k: v for k, v in metrics.items() if isinstance(v, (int, float, bool))}})
            curves[(name, scenario)] = report['net_nav']
    table = pd.DataFrame(rows)
    table.to_csv(destination / 'comparison.csv', index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for (name, scenario), series in curves.items():
        if scenario == settings['cost_scope']['primary']:
            series.plot(ax=ax, label=name)
    (1 + benchmark.loc[start:end]).cumprod().plot(ax=ax, label='CSI300 price index', color='black', linestyle='--')
    ax.set_title('Frozen final holdout: native marked NAV, conservative fees')
    ax.set_xlim(start, end)
    ax.legend(fontsize=7)
    fig.savefig(destination / 'final_backtest.png', dpi=160)
    plt.close(fig)
    save_json(destination / 'summary.json', {'passed_compute': True, 'runs': len(rows), 'final_holdout_scored': True,
        'execution_start': str(start.date()), 'execution_end': str(end.date()),
        'unresolved_valuation_cases': int(table['terminal_unresolved_weight'].gt(0).sum()),
        'event_review_sha256': state['review_sha256'],
        'claim_limit': 'Unresolved corporate/terminal values prevent a certified executable-return claim'})
    set_phase(run, state, 'complete')
    print(table[['model', 'scenario', 'total_return', 'terminal_unresolved_weight', 'zero_recovery_stress_total_return']].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['validate', 'freeze', 'prepare', 'predict', 'evaluate', 'backtest', 'status'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.command == 'validate':
        validate()
    elif args.command == 'freeze':
        freeze()
    else:
        run, record, state = read_run(args.run)
        if args.command == 'prepare':
            prepare(run, record, state)
        elif args.command == 'predict':
            predict(run, record, state)
        elif args.command == 'evaluate':
            open_metrics(run, record, state)
        elif args.command == 'backtest':
            final_backtest(run, record, state)
        else:
            print(json.dumps({'run': str(run), **state}, indent=2))


if __name__ == '__main__':
    main()
