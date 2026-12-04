"""Cross training windows with train-only feature selectors; reuse Full-158 fits.

Each window runs in a separate process. Selection uses 2024 IC only; 2025
returns never choose K, penalty, training window or execution settings.
"""

import argparse
import gc
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.contrib.model.gbdt import LGBModel
from qlib.workflow import R

from src.dataset import ROOT
from src.evaluate import evaluate
from src.feature_selection import training_statistics, ranked_names, redundancy_aware
from src.hs300_baseline import cached_segment, learning_dataset, sha256
from src.hs300_selection import predict_segment, save_json
from src.compare_models import paired_block_interval


def fit_window(study: Path, window: str) -> None:
    protocol = json.loads((study / 'protocol.json').read_text())
    settings, config = protocol['settings'], protocol['config']
    history = ROOT / settings['history_run']
    original = json.loads((history / window / 'fit.json').read_text())
    segments = original['segments']
    cache = ROOT / config['data_directory'] / 'alpha158_hs300_cache'
    directory = study / window
    directory.mkdir(exist_ok=True)
    selector = yaml.safe_load((ROOT / settings['selector_config']).read_text(encoding='utf-8'))
    print(f'{window}: TRAIN-ONLY selection statistics {segments["train"]}', flush=True)
    reusable = {}
    parent = ROOT / settings['reuse_study'] if settings.get('reuse_study') else None
    if parent:
        for filename in ['train_factor_rankic.csv', 'train_factor_quality.csv', 'train_redundancy.csv',
                         'train_gain_pilot.txt', 'train_pilot_gain.csv']:
            target = directory / filename
            source = parent / window / filename
            expected = protocol['reuse_manifest'][str(source.relative_to(parent))]
            if sha256(source) != expected:
                raise ValueError(f'Reuse source changed: {source}')
            if not target.exists():
                shutil.copyfile(source, target)
            if sha256(target) != expected:
                raise ValueError('Copied training statistics differ')
        previous = json.loads((parent / window / 'candidates.json').read_text())['candidates']
        reusable = {tuple(row['features']): parent / row['artifact'] for row in previous}
    if not (directory / 'train_pilot_gain.csv').exists():
        train = cached_segment(cache, segments['train'])
        daily, quality, redundancy = training_statistics(train, selector['minimum_cross_section_pairs'],
                                                       selector['minimum_factor_day_coverage'])
        daily.to_csv(directory / 'train_factor_rankic.csv')
        quality.to_csv(directory / 'train_factor_quality.csv')
        redundancy.to_csv(directory / 'train_redundancy.csv')
        train = train.loc[train[('target', 'LABEL0')].notna()]
        names = train['feature'].columns.tolist()
        params = dict(config['model'])
        for key in ['loss', 'early_stopping_rounds', 'num_boost_round']:
            params.pop(key)
        pilot = lgb.train({'objective': 'mse', 'verbosity': -1, 'seed': config['seed'], **params},
            lgb.Dataset(train['feature'].values, label=train[('target', 'LABEL0')].values,
                        feature_name=names), num_boost_round=selector['gain_pilot_rounds'])
        pilot.save_model(str(directory / 'train_gain_pilot.txt'))
        pd.Series(pilot.feature_importance('gain'), index=names).to_csv(
            directory / 'train_pilot_gain.csv', header=['gain'])
        del train, daily, pilot
        gc.collect()
    quality = pd.read_csv(directory / 'train_factor_quality.csv', index_col=0)
    redundancy = pd.read_csv(directory / 'train_redundancy.csv', index_col=0)
    gain = pd.read_csv(directory / 'train_pilot_gain.csv', index_col=0)['gain']
    names = json.loads((cache / '2020.json').read_text())['feature_names']
    eligible = quality.loc[quality['eligible'], 'relevance']
    candidates = [{'method': 'full158', 'k': 158, 'penalty': 0.0, 'features': names}]
    for k in settings['k_grid']:
        candidates.extend([{'method': 'gain', 'k': k, 'penalty': 0.0, 'features': ranked_names(gain)[:k]},
                           {'method': 'rankic', 'k': k, 'penalty': 0.0, 'features': ranked_names(eligible)[:k]}])
        for penalty in settings['penalties']:
            candidates.append({'method': 'redundancy', 'k': k, 'penalty': penalty,
                               'features': redundancy_aware(eligible, redundancy, k, penalty)})
    qlib.init(provider_uri=str(ROOT / config['data_directory'] / 'qlib'), region='cn', kernels=1,
              expression_cache=None, dataset_cache=None)
    fitted, rows = {}, []
    for candidate in candidates:
        features = [name for name in names if name in set(candidate['features'])]
        key = tuple(features)
        if key not in fitted:
            identifier = f'{candidate["method"]}_k{candidate["k"]}_l{candidate["penalty"]:g}'
            artifact = directory / identifier
            artifact.mkdir(exist_ok=True)
            if not (artifact / 'fit.json').exists() and key in reusable:
                source = reusable[key]
                for filename in ['model.txt', 'fit.json', 'valid/predictions.parquet',
                                 'valid/metrics.json', 'valid/daily_ic.csv']:
                    old = source / filename
                    if sha256(old) != protocol['reuse_manifest'][str(old.relative_to(parent))]:
                        raise ValueError('Reusable model artifact changed')
                    target = artifact / filename
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(old, target)
                save_json(artifact / 'reuse.json', {'source': str(source), 'exact_feature_subset_match': True})
            if not (artifact / 'fit.json').exists():
                if candidate['method'] == 'full158':
                    shutil.copyfile(history / window / 'model.txt', artifact / 'model.txt')
                    shutil.copytree(history / window / 'valid', artifact / 'valid', dirs_exist_ok=True)
                    fit = dict(original, features=features)
                else:
                    dataset, counts = learning_dataset(cache, segments, features)
                    if counts != original['learning_rows']:
                        raise ValueError('Different training/validation learning samples')
                    model = LGBModel(**config['model'], seed=config['seed'])
                    losses = {}
                    with R.start(experiment_name='hs300_window_selection', recorder_name=f'{window}_{identifier}',
                                 uri=(ROOT / 'mlruns').as_uri()):
                        model.fit(dataset, evals_result=losses, verbose_eval=0)
                    model.model.save_model(str(artifact / 'model.txt'))
                    best = model.model.best_iteration
                    del dataset
                    gc.collect()
                    scores = predict_segment(model.model, cache, segments['valid'], features)
                    (artifact / 'valid').mkdir(exist_ok=True)
                    scores.to_parquet(artifact / 'valid/predictions.parquet')
                    evaluate(scores, artifact / 'valid', scope='2024 validation for subset selection')
                    fit = {'segments': segments, 'learning_rows': counts, 'best_iteration': best,
                           'history': losses, 'features': features}
                    del model, scores
                    gc.collect()
                save_json(artifact / 'fit.json', dict(fit, model_sha256=sha256(artifact / 'model.txt')))
            fit = json.loads((artifact / 'fit.json').read_text())
            if fit['features'] != features or fit['model_sha256'] != sha256(artifact / 'model.txt'):
                raise ValueError('Changed candidate checkpoint')
            fitted[key] = (identifier, fit['best_iteration'])
        identifier, best = fitted[key]
        metrics = json.loads((directory / identifier / 'valid/metrics.json').read_text())
        if metrics['ic']['mean'] is None:
            raise ValueError('Undefined validation selection objective')
        row = dict(candidate, features=features, artifact=f'{window}/{identifier}', best_iteration=best,
                   window=window, validation_ic=metrics['ic']['mean'], validation_rank_ic=metrics['rank_ic']['mean'])
        rows.append(row)
        print(f'{window}: {identifier} validIC={row["validation_ic"]:.6f}', flush=True)
    winners = {method: sorted([row for row in rows if row['method'] == method],
                key=lambda row: (-row['validation_ic'], row['k'], row['penalty']))[0]
               for method in ['full158', 'gain', 'rankic', 'redundancy']}
    save_json(directory / 'candidates.json', {'candidates': rows, 'unique_fits': len(fitted)})
    save_json(directory / 'selection_freeze.json', {'selection': winners,
              'protocol_sha256': sha256(study / 'protocol.json')})
    pd.DataFrame([{k: v for k, v in row.items() if k != 'features'} for row in rows]).to_csv(
        directory / 'validation_grid.csv', index=False)
    records, reference = [], None
    for method, winner in winners.items():
        artifact = study / winner['artifact']
        output = artifact / 'test'
        if not output.exists():
            source = reusable.get(tuple(winner['features']))
            if source and (source / 'test/predictions.parquet').exists():
                for old in sorted((source / 'test').glob('*')):
                    if old.is_file() and sha256(old) != protocol['reuse_manifest'][str(old.relative_to(parent))]:
                        raise ValueError('Reusable test artifact changed')
                shutil.copytree(source / 'test', output)
            elif method == 'full158':
                shutil.copytree(history / window / 'test', output)
            else:
                output.mkdir()
                model = lgb.Booster(model_file=str(artifact / 'model.txt'))
                scores = predict_segment(model, cache, segments['test'], winner['features'])
                scores.to_parquet(output / 'predictions.parquet')
                evaluate(scores, output, scope='2025 retrospective validation-selected subset')
                del model, scores
        scores = pd.read_parquet(output / 'predictions.parquet')
        if reference is None:
            reference = scores.label
        else:
            pd.testing.assert_series_equal(reference, scores.label)
        metrics = json.loads((output / 'metrics.json').read_text())
        records.append({**{k: v for k, v in winner.items() if k != 'features'},
                        'test_ic': metrics['ic']['mean'], 'test_rank_ic': metrics['rank_ic']['mean']})
    pd.DataFrame(records).to_csv(directory / 'model_comparison.csv', index=False)
    save_json(directory / 'completed.json', {'passed': True, 'unique_fits': len(fitted)})
    print(f'{window}: COMPLETED, {len(fitted)} distinct feature subsets', flush=True)


def fit_all(study: Path) -> None:
    protocol = json.loads((study / 'protocol.json').read_text())
    history = ROOT / protocol['settings']['history_run']
    history_protocol = json.loads((history / 'protocol.json').read_text())
    windows = list(history_protocol['settings']['training_starts'])
    for window in windows:
        if not (study / window / 'completed.json').exists():
            subprocess.run([sys.executable, '-m', 'src.hs300_window_selection', '--study', str(study),
                            '--window', window], cwd=ROOT, check=True)
    choices, frames, grids = {}, [], []
    for window in windows:
        winners = json.loads((study / window / 'selection_freeze.json').read_text())['selection']
        choices.update({f'{window}_{method}': row for method, row in winners.items()})
        frames.append(pd.read_csv(study / window / 'model_comparison.csv'))
        grids.append(pd.read_csv(study / window / 'validation_grid.csv'))
    pd.concat(frames).to_csv(study / 'model_comparison.csv', index=False)
    pd.concat(grids).to_csv(study / 'validation_grid.csv', index=False)
    save_json(study / 'selection_freeze.json', {'selection': choices,
              'protocol_sha256': sha256(study / 'protocol.json'), 'test_used_for_selection': False})
    reference = None
    for choice in choices.values():
        scores = pd.read_parquet(study / choice['artifact'] / 'test/predictions.parquet')
        if reference is not None:
            pd.testing.assert_series_equal(reference, scores.label)
        reference = scores.label
    save_json(study / 'validation.json', {'passed': True, 'selected_models': len(choices),
              'same_test_keys_and_labels': True,
              'predictions_sha256': {name: sha256(study / row['artifact'] / 'test/predictions.parquet')
                                     for name, row in choices.items()}})
    print(f'ALL MODELS COMPLETE: {study}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--window')
    args = parser.parse_args()
    if args.study:
        study = args.study
        protocol = json.loads((study / 'protocol.json').read_text())
        for path, digest in protocol['source_sha256'].items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f'Frozen research source changed: {path}')
    else:
        path = ROOT / 'configs/hs300_window_selection.yaml'
        settings = yaml.safe_load(path.read_text(encoding='utf-8'))
        history = ROOT / settings['history_run']
        if not json.loads((history / 'independent_audit.json').read_text())['passed']:
            raise ValueError('Require independently verified Full-158 reference models')
        original = json.loads((history / 'protocol.json').read_text())
        parent = ROOT / settings['reuse_study'] if settings.get('reuse_study') else None
        reuse_manifest = {}
        if parent:
            old_protocol = json.loads((parent / 'protocol.json').read_text())
            if old_protocol['config'] != original['config'] or old_protocol['settings']['history_run'] != settings['history_run']:
                raise ValueError('Reuse requires identical data, dates and model parameters')
            if not json.loads((parent / 'independent_selection_audit.json').read_text())['passed']:
                raise ValueError('Parent selection audit did not pass')
            reuse_manifest = {str(p.relative_to(parent)): sha256(p) for window in ['three_years', 'five_years', 'six_years']
                              for p in sorted((parent / window).rglob('*')) if p.is_file()}
        cache = ROOT / original['config']['data_directory'] / 'alpha158_hs300_cache'
        for name, expected in original['feature_cache_markers'].items():
            marker = cache / name
            if sha256(marker) != expected or sha256(marker.with_suffix('.parquet')) != json.loads(marker.read_text())['parquet_sha256']:
                raise ValueError(f'Changed cache: {name}')
        study = ROOT / 'results/hs300_window_selection' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        study.mkdir(parents=True, exist_ok=False)
        sources = ['src/hs300_window_selection.py', 'src/feature_selection.py', 'src/hs300_baseline.py',
                   'src/hs300_selection.py', 'src/evaluate.py', 'configs/hs300_window_selection.yaml',
                   settings['selector_config'], settings['backtest_config']]
        save_json(study / 'protocol.json', {'settings': settings, 'config': original['config'],
                  'history_protocol_sha256': sha256(history / 'protocol.json'),
                  'history_audit_sha256': sha256(history / 'independent_audit.json'),
                  'feature_cache_markers': original['feature_cache_markers'],
                  'reuse_manifest': reuse_manifest,
                  'parent_protocol_sha256': sha256(parent / 'protocol.json') if parent else None,
                  'source_sha256': {p: sha256(ROOT / p) for p in sources},
                  'scope': settings['scope'], 'test_used_for_selection': False})
        save_json(study.parent / 'latest.json', {'directory': str(study)})
        print(f'STUDY: {study}', flush=True)
    if args.window:
        fit_window(study, args.window)
    else:
        fit_all(study)


if __name__ == '__main__':
    main()
