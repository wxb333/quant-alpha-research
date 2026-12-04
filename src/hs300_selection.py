"""Controlled Full-158 / Gain / RankIC / redundancy-aware comparison."""

import gc
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.contrib.model.gbdt import LGBModel
from qlib.workflow import R

from src.compare_models import paired_block_interval
from src.dataset import ROOT
from src.evaluate import evaluate
from src.feature_selection import ranked_names, redundancy_aware, training_statistics
from src.hs300_baseline import cached_segment, learning_dataset, sha256


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def predict_segment(model: lgb.Booster, cache: Path, dates: list, features: list) -> pd.DataFrame:
    start, end = map(pd.Timestamp, dates)
    pieces = []
    for year in range(start.year, end.year + 1):
        raw = pd.read_parquet(cache / f'{year}.parquet').loc[start:end]
        predictions = model.predict(raw['feature'][features].values, num_threads=2)
        if not np.isfinite(predictions).all():
            raise ValueError('Nonfinite model predictions')
        pieces.append(pd.DataFrame({'score': predictions, 'label': raw[('label', 'LABEL0')]}, index=raw.index))
    return pd.concat(pieces).sort_index()


def main() -> None:
    settings_path = ROOT / 'configs/hs300_selection.yaml'
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    config = yaml.safe_load((ROOT / settings['baseline_config']).read_text(encoding='utf-8'))
    baseline = Path(json.loads((ROOT / 'results/hs300_full158/latest.json').read_text())['directory'])
    baseline_run = json.loads((baseline / 'run.json').read_text())
    if baseline_run['config'] != json.loads(json.dumps(config, default=str)):
        raise ValueError('Baseline configuration differs from current protocol')
    for name, digest in baseline_run['code_sha256'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Baseline source changed: {name}')
    cache = Path(baseline_run['feature_cache'])
    for name, digest in baseline_run['feature_cache_markers'].items():
        marker = cache / name
        if sha256(marker) != digest:
            raise ValueError(f'Feature cache marker changed: {name}')
        record = json.loads(marker.read_text())
        if sha256(cache / name.replace('.json', '.parquet')) != record['parquet_sha256']:
            raise ValueError(f'Feature values changed: {name}')
    segments = baseline_run['effective_segments']
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results/hs300_selection' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    provenance = {'baseline_directory': str(baseline), 'baseline_run_sha256': sha256(baseline / 'run.json'),
                  'settings': settings, 'config': config,
                  'source_sha256': {p: sha256(ROOT / p) for p in ['configs/hs300_selection.yaml',
                                      'src/hs300_selection.py', 'src/feature_selection.py']},
                  'test_status': 'Retrospective comparison; baseline test results already exposed',
                  'test_used_for_selection': False, 'backtest_run': False}
    save_json(destination / 'protocol.json', provenance)
    print(f'Output: {destination}; computing TRAIN-ONLY statistics', flush=True)
    train = cached_segment(cache, segments['train'])
    names = train['feature'].columns.tolist()
    daily, quality, redundancy = training_statistics(train, settings['minimum_cross_section_pairs'],
                                                     settings['minimum_factor_day_coverage'])
    daily.to_csv(destination / 'train_factor_rankic.csv')
    quality.to_csv(destination / 'train_factor_quality.csv')
    redundancy.to_csv(destination / 'train_redundancy.csv')
    eligible = quality.loc[quality['eligible'], 'relevance']
    print(f'Train statistics complete: {len(train)} rows, {len(daily)} days, {len(eligible)} eligible features', flush=True)
    train = train.loc[train[('target', 'LABEL0')].notna()]
    params = dict(config['model'])
    for key in ['early_stopping_rounds', 'num_boost_round', 'loss']:
        params.pop(key)
    pilot = lgb.train({'objective': 'mse', 'verbosity': -1, 'seed': config['seed'], **params},
                      lgb.Dataset(train['feature'].values, label=train[('target', 'LABEL0')].values,
                                  feature_name=names), num_boost_round=settings['gain_pilot_rounds'])
    gain = pd.Series(pilot.feature_importance('gain'), index=names)
    gain.to_csv(destination / 'train_pilot_gain.csv', header=['gain'])
    pilot.save_model(str(destination / 'train_gain_pilot.txt'))
    del pilot, train, daily
    gc.collect()
    candidates = [{'method': 'full158', 'k': 158, 'penalty': 0.0, 'features': names}]
    protocol = config['selection_protocol']
    for k in protocol['k_grid']:
        candidates.append({'method': 'gain', 'k': k, 'penalty': 0.0, 'features': ranked_names(gain)[:k]})
        candidates.append({'method': 'rankic', 'k': k, 'penalty': 0.0, 'features': ranked_names(eligible)[:k]})
        for penalty in protocol['redundancy_lambda_grid']:
            candidates.append({'method': 'redundancy', 'k': k, 'penalty': penalty,
                               'features': redundancy_aware(eligible, redundancy, k, penalty)})
    qlib.init(provider_uri=str(ROOT / config['data_directory'] / 'qlib'), region='cn', kernels=1,
              expression_cache=None, dataset_cache=None)
    fitted, rows = {}, []
    for candidate in candidates:
        selected = set(candidate['features'])
        features = [name for name in names if name in selected]
        key = tuple(features)
        if key not in fitted:
            candidate_id = f"{candidate['method']}_k{candidate['k']}_l{candidate['penalty']:g}"
            artifact = destination / candidate_id
            artifact.mkdir()
            if candidate['method'] == 'full158':
                shutil.copyfile(baseline / 'model.txt', artifact / 'model.txt')
                shutil.copytree(baseline / 'valid', artifact / 'valid')
                best_iteration = baseline_run['best_iteration']
            else:
                dataset, counts = learning_dataset(cache, segments, features)
                model = LGBModel(**config['model'], seed=config['seed'])
                with R.start(experiment_name='hs300_selection', recorder_name=candidate_id,
                             uri=(ROOT / 'mlruns').as_uri()):
                    history = {}
                    model.fit(dataset, evals_result=history, verbose_eval=0)
                    model.model.save_model(str(artifact / 'model.txt'))
                    best_iteration = model.model.best_iteration
                    del dataset
                    gc.collect()
                    scores = predict_segment(model.model, cache, segments['valid'], features)
                    (artifact / 'valid').mkdir()
                    scores.to_parquet(artifact / 'valid/predictions.parquet')
                    evaluate(scores, artifact / 'valid', scope='validation only for feature selection')
                    save_json(artifact / 'fit.json', {'learning_rows': counts, 'history': history,
                                                     'best_iteration': best_iteration})
                    del model, scores
                    gc.collect()
            fitted[key] = (candidate_id, best_iteration)
        candidate_id, best_iteration = fitted[key]
        metrics = json.loads((destination / candidate_id / 'valid/metrics.json').read_text())
        row = {**candidate, 'artifact': candidate_id, 'features': features,
               'best_iteration': best_iteration, 'validation_ic': metrics['ic']['mean'],
               'validation_rank_ic': metrics['rank_ic']['mean']}
        if row['validation_ic'] is None:
            raise ValueError('Candidate has undefined validation IC')
        rows.append(row)
        print(f"{row['method']} K={row['k']} lambda={row['penalty']}: valid IC={row['validation_ic']:.6f}", flush=True)
    save_json(destination / 'candidates.json', {'candidates': rows, 'unique_fits_including_full': len(fitted)})
    pd.DataFrame([{k: v for k, v in row.items() if k != 'features'} for row in rows]).to_csv(
        destination / 'validation_grid.csv', index=False)
    winners = {method: sorted([row for row in rows if row['method'] == method],
                             key=lambda row: (-row['validation_ic'], row['k'], row['penalty']))[0]
               for method in ['full158', 'gain', 'rankic', 'redundancy']}
    # Freeze choices on disk before opening test data for any selected subset.
    save_json(destination / 'selection_freeze.json', {'selection': winners, 'protocol_sha256': sha256(destination / 'protocol.json')})
    summary, correlations = [], {}
    for method, winner in winners.items():
        artifact = destination / winner['artifact']
        output = artifact / 'test'
        if not output.exists():
            if method == 'full158':
                shutil.copytree(baseline / 'test', output)
            else:
                output.mkdir()
                booster = lgb.Booster(model_file=str(artifact / 'model.txt'))
                scores = predict_segment(booster, cache, segments['test'], winner['features'])
                scores.to_parquet(output / 'predictions.parquet')
                evaluate(scores, output, scope='retrospective out-of-time selected-subset comparison')
        metrics = json.loads((output / 'metrics.json').read_text())
        correlations[method] = pd.read_csv(output / 'daily_ic.csv', index_col=0, parse_dates=True)
        summary.append({'method': method, 'k': winner['k'], 'penalty': winner['penalty'],
                        'artifact': winner['artifact'], 'best_iteration': winner['best_iteration'],
                        'validation_ic': winner['validation_ic'], 'test_ic': metrics['ic']['mean'],
                        'test_rank_ic': metrics['rank_ic']['mean'], 'test_days': metrics['evaluation_dates']})
    pd.DataFrame(summary).to_csv(destination / 'model_comparison.csv', index=False)
    intervals = []
    for metric in ['ic', 'rank_ic']:
        paired = pd.concat({m: frame[metric] for m, frame in correlations.items()}, axis=1).dropna()
        for method in ['gain', 'rankic', 'redundancy']:
            for length in settings['bootstrap']['block_lengths']:
                intervals.append({'method': method, 'metric': metric,
                                  **paired_block_interval((paired[method] - paired['full158']).to_numpy(), length,
                                       settings['bootstrap']['repetitions'], settings['bootstrap']['confidence'], config['seed'])})
    save_json(destination / 'paired_intervals.json', {'comparisons': intervals, 'interpretation': 'Exploratory unadjusted intervals after validation selection; no multiplicity or profitability claim'})
    save_json(destination.parent / 'latest.json', {'directory': str(destination)})
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
