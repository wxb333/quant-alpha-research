"""Controlled fixed-end Full-158 training-length diagnostic.

Only the training start changes. Validation, test, features, labels, parameters
and seed remain fixed. Optional reuse requires exactly matching baseline dates.
"""

import argparse
import gc
import importlib.metadata
import json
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
from src.hs300_baseline import boundary_audit, learning_dataset, sha256
from src.hs300_selection import predict_segment, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/hs300_history_length.yaml')
    args = parser.parse_args()
    settings_path = ROOT / args.config
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    baseline = Path(json.loads((ROOT / settings['baseline_pointer']).read_text())['directory'])
    original = json.loads((baseline / 'run.json').read_text())
    config = original['config']
    cache = Path(original['feature_cache'])
    for relative, expected in original['code_sha256'].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f'Baseline source changed: {relative}')
    for package, version in original['versions'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Baseline package changed: {package}')
    base_segments = settings.get('segments', original['effective_segments'])
    reuse_baseline = settings.get('reuse_baseline', True)
    reference = settings['reference']
    # Existing years are verified, absent years extracted in separate processes.
    # The extractor and baseline config remain unchanged for compatible caches.
    if 'segments' in settings:
        from src.hs300_features import ensure_cache
        expanded_config = dict(config, segments=base_segments)
        ensure_cache(expanded_config)
    for name, expected in original['feature_cache_markers'].items():
        marker = cache / name
        if sha256(marker) != expected:
            raise ValueError(f'Cache marker changed: {name}')
        if sha256(marker.with_suffix('.parquet')) != json.loads(marker.read_text())['parquet_sha256']:
            raise ValueError(f'Cached data changed: {name}')
    cache_markers = {}
    expected_inputs = json.loads((cache / '2020.json').read_text())['inputs']
    for year in range(min(pd.Timestamp(s).year for s in settings['training_starts'].values()),
                      pd.Timestamp(base_segments['test'][1]).year + 1):
        marker = cache / f'{year}.json'
        metadata = json.loads(marker.read_text())
        if metadata['inputs'] != expected_inputs or sha256(marker.with_suffix('.parquet')) != metadata['parquet_sha256']:
            raise ValueError(f'Incompatible annual cache: {year}')
        cache_markers[marker.name] = sha256(marker)
    calendar = pd.DatetimeIndex(pd.read_csv(
        ROOT / config['data_directory'] / 'qlib/calendars/day.txt', header=None)[0])
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'results/hs300_history_length' / identifier
    output.mkdir(parents=True, exist_ok=False)
    protocol = {'settings': settings, 'baseline': str(baseline), 'config': config,
                'baseline_sha256': sha256(baseline / 'run.json'),
                'baseline_model_sha256': sha256(baseline / 'model.txt'),
                'source_sha256': sha256(Path(__file__)), 'settings_sha256': sha256(settings_path),
                'test_used_to_choose_window': False, 'previous_test_exposure': True,
                'effective_segments': base_segments, 'reuse_baseline': reuse_baseline,
                'feature_cache_markers': cache_markers}
    save_json(output / 'protocol.json', protocol)
    qlib.init(provider_uri=str(ROOT / config['data_directory'] / 'qlib'), region='cn',
              kernels=1, expression_cache=None, dataset_cache=None)
    records, daily = [], {}
    common_scores = {}
    for name, start in settings['training_starts'].items():
        segments = {key: list(value) for key, value in base_segments.items()}
        segments['train'][0] = start
        boundaries = boundary_audit(segments, calendar)
        directory = output / name
        directory.mkdir()
        print(f'{name}: train={segments["train"]}; output={directory}', flush=True)
        if reuse_baseline and name == reference:
            if segments != original['effective_segments']:
                raise ValueError('Reference dates do not match saved baseline')
            booster = lgb.Booster(model_file=str(baseline / 'model.txt'))
            history, counts = original['history'], original['learning_rows']
            best = original['best_iteration']
        else:
            dataset, counts = learning_dataset(cache, segments)
            model = LGBModel(**config['model'], seed=config['seed'])
            history = {}
            with R.start(experiment_name='hs300_history_length', recorder_name=name,
                         uri=(ROOT / 'mlruns').as_uri()):
                model.fit(dataset, evals_result=history, verbose_eval=0)
            booster = model.model
            best = booster.best_iteration
            del dataset, model
            gc.collect()
        booster.save_model(str(directory / 'model.txt'))
        # Qlib trains on numpy arrays: booster names are Column_0, ... .
        # Recover the actual, audited Alpha158 column order from the cache.
        names = json.loads((cache / '2020.json').read_text())['feature_names']
        if len(names) != 158 or booster.num_feature() != 158:
            raise ValueError('Expected exactly 158 features')
        save_json(directory / 'fit.json', {'segments': segments, 'boundaries': boundaries,
                  'learning_rows': counts, 'best_iteration': best, 'history': history,
                  'reused_baseline': reuse_baseline and name == reference,
                  'model_sha256': sha256(directory / 'model.txt')})
        for segment in ['valid', 'test']:
            scores = predict_segment(booster, cache, segments[segment], names)
            # Independently reload the saved model before evaluating predictions.
            recovered = lgb.Booster(model_file=str(directory / 'model.txt'))
            restored = predict_segment(recovered, cache, segments[segment], names)
            np.testing.assert_allclose(scores['score'], restored['score'], rtol=1e-12, atol=1e-12)
            del recovered, restored
            if reuse_baseline and name == reference:
                saved = pd.read_parquet(baseline / segment / 'predictions.parquet')
                pd.testing.assert_index_equal(scores.index, saved.index)
                np.testing.assert_allclose(scores['score'], saved['score'], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(scores['label'], saved['label'], equal_nan=True)
            if segment in common_scores:
                pd.testing.assert_index_equal(scores.index, common_scores[segment].index)
                np.testing.assert_allclose(scores['label'], common_scores[segment], equal_nan=True)
            else:
                common_scores[segment] = scores['label'].copy()
            folder = directory / segment
            folder.mkdir()
            scores.to_parquet(folder / 'predictions.parquet')
            metrics = evaluate(scores, folder, scope='retrospective fixed-end training-length diagnostic')
            correlations = pd.read_csv(folder / 'daily_ic.csv', index_col=0, parse_dates=True)
            daily[(name, segment)] = correlations
            row = {'window': name, 'segment': segment, 'train_start': start,
                   'train_end': segments['train'][1], 'train_rows': counts['train'],
                   'train_days': boundaries['train']['signal_dates'], 'best_iteration': best,
                   'train_mse_at_best': history['train']['l2'][best - 1],
                   'valid_mse_at_best': history['valid']['l2'][best - 1],
                   'ic': metrics['ic']['mean'], 'rank_ic': metrics['rank_ic']['mean'],
                   'undefined_ic_days': metrics['undefined_ic_dates']}
            records.append(row)
            print(json.dumps(row), flush=True)
            del scores
        del booster
        gc.collect()
    comparisons = []
    for segment in ['valid', 'test']:
        for metric in ['ic', 'rank_ic']:
            paired = pd.concat({name: daily[(name, segment)][metric]
                                for name in settings['training_starts']}, axis=1).dropna()
            for name in settings['training_starts']:
                row = next(r for r in records if r['window'] == name and r['segment'] == segment)
                row[f'common_{metric}'] = float(paired[name].mean())
                row[f'common_{metric}_days'] = len(paired)
                if name == reference:
                    continue
                delta = (paired[name] - paired[reference]).to_numpy()
                for block in settings['bootstrap_blocks']:
                    comparisons.append({'window_minus_three_years': name, 'reference': reference, 'segment': segment,
                        'metric': metric, **paired_block_interval(delta, block,
                        settings['bootstrap_repetitions'], 0.95, config['seed'])})
    table = pd.DataFrame(records)
    table.to_csv(output / 'comparison.csv', index=False)
    save_json(output / 'paired_intervals.json', {'comparisons': comparisons,
              'interpretation': 'Exploratory, no multiplicity correction; no new blind test'})
    save_json(output / 'verification.json', {'passed': True, 'features': 158,
              'same_validation_and_test_keys_labels': True,
              'saved_model_prediction_recovery_matched': True,
              'baseline_text_recovery_matched': True if reuse_baseline else None,
              'hash_verified_cached_inputs': True, 'protocol_sha256': sha256(output / 'protocol.json'),
              'backtests_run': False,
              'tested_training_years': [pd.Timestamp(base_segments['train'][1]).year - pd.Timestamp(s).year + 1
                                       for s in settings['training_starts'].values()],
              'scope': settings['interpretation']})
    plot(table, output, base_segments)
    save_json(output.parent / 'latest.json', {'directory': str(output)})
    print(f'PASSED: {output}', flush=True)


def plot(table: pd.DataFrame, output: Path, segments: dict) -> None:
    """Save scientific figures of actual predictive diagnostics, not returns."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    part = table.loc[table['segment'] == 'valid']
    years = [pd.Timestamp(end).year - pd.Timestamp(start).year + 1
             for start, end in zip(part['train_start'], part['train_end'])]
    train_end = pd.Timestamp(segments['train'][1]).year
    for ax, metric in zip(axes[:2], ['common_ic', 'common_rank_ic']):
        for segment, color in [('valid', '#16828c'), ('test', '#b66a35')]:
            part = table.loc[table['segment'] == segment]
            ax.plot(years, part[metric], 'o-', color=color, label=segment)
        ax.axhline(0, color='gray', linewidth=.8)
        ax.set(xlabel=f'Training years (end: {train_end})', ylabel=metric.replace('common_', 'Mean '), xticks=years)
        ax.legend()
        ax.grid(alpha=.2)
    part = table.loc[table['segment'] == 'valid']
    axes[2].bar(years, part['best_iteration'], color='#16828c', width=.5)
    axes[2].set(xlabel='Training years', ylabel='Best boosting round (validation MSE)', xticks=years)
    fig.suptitle(f'Full-158 | Fixed parameters and seed | Validation {segments["valid"][0][:4]} / '
                 f'Test {segments["test"][0][:4]}-{segments["test"][1][:4]}\n'
                 'Retrospective fixed-end diagnostic; correlations are not portfolio returns', fontsize=11)
    fig.savefig(output / 'history_length.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
