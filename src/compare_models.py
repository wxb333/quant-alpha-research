"""Controlled Qlib model comparison and predeclared custom-factor ablations."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from qlib.contrib.model.gbdt import LGBModel
from qlib.contrib.model.linear import LinearModel
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import StaticDataLoader
from qlib.data.dataset.processor import DropnaLabel
from qlib.workflow import R
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import ROOT, build_dataset
from src.evaluate import evaluate


def paired_block_interval(delta: np.ndarray, block_length: int, repetitions: int,
                          confidence: float, seed: int) -> dict:
    """Resample paired daily differences in contiguous circular time blocks.

    This is a dependence-sensitive exploratory interval, not a profitability test.
    No resampling across stocks or random train/test split is performed.
    """
    values = np.asarray(delta, dtype=float)
    if values.ndim != 1 or len(values) < block_length or not np.isfinite(values).all():
        raise ValueError('Block bootstrap requires enough finite paired daily values')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values), size=(repetitions, math.ceil(len(values) / block_length)))
    indices = (starts[:, :, None] + np.arange(block_length)) % len(values)
    means = values[indices.reshape(repetitions, -1)[:, :len(values)]].mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return {'days': len(values), 'mean_difference': float(values.mean()),
            'lower': float(lower), 'upper': float(upper), 'confidence': confidence,
            'block_length': block_length, 'repetitions': repetitions}


def static_dataset(features: pd.DataFrame, labels: pd.Series, segments: dict) -> DatasetH:
    """Wrap already processed features with Qlib's public DataHandlerLP API."""
    frame = pd.concat({'feature': features, 'label': labels.to_frame('LABEL0')}, axis=1)
    handler = DataHandlerLP(data_loader=StaticDataLoader(frame), learn_processors=[DropnaLabel()])
    return DatasetH(handler=handler, segments=segments)


def main() -> None:
    """Fit all variants on common rows and save paired test-period comparisons."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--research-protocol', help='Predeclared expanded-study overrides')
    args = parser.parse_args()
    base, config, boundaries = build_dataset(args.config)
    settings_path = ROOT / 'configs/comparison.yaml'
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    research_protocol = None
    extra_paths = []
    if args.research_protocol:
        research_path = ROOT / args.research_protocol
        research_protocol = yaml.safe_load(research_path.read_text(encoding='utf-8'))
        if Path(research_protocol['data_config']) != Path(args.config):
            raise ValueError('Research protocol and data config differ')
        settings['ridge_alphas'] = research_protocol['selection_rules']['ridge_grid']
        settings['uncertainty']['sensitivity_block_lengths'] = research_protocol['uncertainty']['sensitivity_block_lengths']
        extra_paths.append(research_path)
    factors = yaml.safe_load((ROOT / 'configs/factors.yaml').read_text(encoding='utf-8'))
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output_name = 'comparison' if Path(args.config) == Path('configs/baseline.yaml') else 'comparison_' + Path(args.config).stem
    output_root = ROOT / 'results' / output_name
    destination = output_root / identifier
    destination.mkdir(parents=True, exist_ok=False)
    protocol = {'settings': settings, 'baseline': config, 'factors': factors, 'label_boundaries': boundaries,
                'research_protocol': research_protocol, 'data_config': args.config,
                'code_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [ROOT / 'src/compare_models.py', ROOT / 'src/dataset.py', ROOT / 'src/evaluate.py', settings_path, ROOT / args.config, ROOT / 'configs/factors.yaml'] + extra_paths}}
    (destination / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    inference = {name: base.prepare(name, col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
                 for name in config['segments']}
    combined = pd.concat(inference.values()).sort_index()
    raw_labels = combined['label']['LABEL0']
    learned_labels = base.handler.fetch(col_set='label', data_key=DataHandlerLP.DK_L).iloc[:, 0].reindex(combined.index)
    features = combined['feature']
    custom_names = list(factors['custom'])
    custom = D.features(D.instruments('all'), [factors['custom'][name]['expression'] for name in custom_names],
                        start_time=config['segments']['train'][0], end_time=config['segments']['test'][1])
    custom.columns = custom_names
    custom = custom.reorder_levels(features.index.names).sort_index().reindex(features.index)
    if custom.notna().sum().eq(0).any():
        raise ValueError('Custom factor alignment failed')
    all_features = features.join(custom).replace([np.inf, -np.inf], np.nan)
    split_indices = {name: frame.index for name, frame in inference.items()}
    fit_index = split_indices['train'][learned_labels.reindex(split_indices['train']).notna()]
    valid_index = split_indices['valid'][learned_labels.reindex(split_indices['valid']).notna()]
    y_train = learned_labels.loc[fit_index].to_numpy()
    y_valid = learned_labels.loc[valid_index].to_numpy()
    output_rows, selected_parameters, saved_scores = [], {}, {}
    common_pair_indices = None
    with R.start(experiment_name='controlled_model_comparison', recorder_name=identifier, uri=(ROOT / 'mlruns').as_uri()):
        for variant, additions in settings['feature_sets'].items():
            print(f'Comparing feature set: {variant}', flush=True)
            names = list(features.columns) + additions
            # Float64 avoids unstable float32 Ridge solves for correlated factors.
            chosen = all_features[names].astype(np.float64)
            transform = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
            transform.fit(chosen.loc[fit_index])
            transformed = pd.DataFrame(transform.transform(chosen), index=chosen.index, columns=names)
            if not np.isfinite(transformed.to_numpy()).all():
                raise ValueError('Nonfinite processed features')
            variant_directory = destination / variant
            variant_directory.mkdir()
            imputer, scaler = transform.steps[0][1], transform.steps[1][1]
            pd.DataFrame({'feature': names, 'median': imputer.statistics_, 'mean': scaler.mean_, 'scale': scaler.scale_}).to_csv(variant_directory / 'preprocessing.csv', index=False)
            shared = static_dataset(transformed, learned_labels, config['segments'])
            actual_training = shared.prepare('train', col_set=['feature', 'label'], data_key=DataHandlerLP.DK_L)
            if not actual_training.index.equals(fit_index) or actual_training.isna().any().any():
                raise ValueError('Preprocessing changed training eligibility')
            train_x = transformed.loc[fit_index].to_numpy()
            covariance = train_x.T @ (y_train - y_train.mean())
            signs = np.where(covariance >= 0, 1.0, -1.0)
            equal = pd.Series(transformed.to_numpy() @ signs / len(names), index=transformed.index)
            pd.DataFrame({'feature': names, 'sign': signs}).to_csv(variant_directory / 'equal_weight_signs.csv', index=False)
            candidates = []
            for alpha in settings['ridge_alphas']:
                candidate = LinearModel(estimator='ridge', alpha=alpha, fit_intercept=False, include_valid=False)
                candidate.fit(shared)
                prediction = candidate.predict(shared, segment='valid').reindex(valid_index)
                candidates.append((float(np.mean((prediction.to_numpy() - y_valid) ** 2)), alpha, candidate))
            validation_mse, alpha, ridge = min(candidates, key=lambda item: item[0])
            pd.DataFrame({'alpha': [item[1] for item in candidates], 'validation_mse': [item[0] for item in candidates]}).to_csv(variant_directory / 'ridge_selection.csv', index=False)
            pd.DataFrame({'feature': names, 'coefficient': ridge.coef_}).to_csv(variant_directory / 'ridge_coefficients.csv', index=False)
            tree = LGBModel(loss='mse', **config['model'])
            tree.fit(shared, verbose_eval=0)
            tree.model.save_model(str(variant_directory / 'lightgbm.txt'))
            pd.DataFrame({'feature': names, 'gain': tree.model.feature_importance(importance_type='gain')}).to_csv(variant_directory / 'lightgbm_importance.csv', index=False)
            selected_parameters[variant] = {'ridge_alpha': alpha, 'ridge_validation_mse': validation_mse,
                                            'lightgbm_best_iteration': tree.model.best_iteration,
                                            'train_rows': len(fit_index), 'valid_rows': len(valid_index), 'features': len(names)}
            for model_name, model in [('equal_weight', None), ('ridge', ridge), ('lightgbm', tree)]:
                model_directory = variant_directory / model_name
                for segment, index in split_indices.items():
                    score = equal.loc[index] if model is None else model.predict(shared, segment=segment).reindex(index)
                    if not score.index.equals(index) or not np.isfinite(score).all():
                        raise ValueError('Predictions changed eligibility or contain nonfinite values')
                    scores = pd.DataFrame({'score': score, 'label': raw_labels.reindex(index)})
                    result_directory = model_directory / segment
                    metrics = evaluate(scores, result_directory)
                    scores.to_parquet(result_directory / 'predictions.parquet')
                    output_rows.append({'feature_set': variant, 'model': model_name, 'segment': segment,
                                        'ic': metrics['ic']['mean'], 'rank_ic': metrics['rank_ic']['mean'],
                                        'icir': metrics['ic']['icir'], 'pairs': metrics['evaluated_pairs'],
                                        'days': metrics['ic']['days']})
                    if segment == 'test':
                        matched = scores.replace([np.inf, -np.inf], np.nan).dropna().index
                        if common_pair_indices is None:
                            common_pair_indices = matched
                        elif not matched.equals(common_pair_indices):
                            raise ValueError('Model evaluations do not use identical stock/date pairs')
                        saved_scores[(variant, model_name)] = pd.read_csv(result_directory / 'daily_ic.csv', index_col=0)
    result = pd.DataFrame(output_rows)
    result.to_csv(destination / 'model_comparison.csv', index=False)
    common_rows, common_coverage = [], {}
    for metric in ['ic', 'rank_ic']:
        panel = pd.concat({f'{variant}/{model}': table[metric]
                           for (variant, model), table in saved_scores.items()}, axis=1)
        common = panel.dropna()
        if common.empty:
            raise ValueError('No common dates with defined correlations across models')
        common_coverage[metric] = {'total_dates': len(panel), 'common_dates': len(common),
                                   'excluded_dates': panel.index[~panel.index.isin(common.index)].tolist()}
        common.to_csv(destination / f'common_daily_{metric}.csv')
        for key in panel.columns:
            variant, model = key.split('/')
            common_rows.append({'feature_set': variant, 'model': model, 'metric': metric,
                                'mean': float(common[key].mean()), 'common_days': len(common),
                                'own_defined_days': int(panel[key].notna().sum())})
    common_result = pd.DataFrame(common_rows)
    common_result.to_csv(destination / 'common_date_comparison.csv', index=False)
    contrasts = [('alpha158', 'lightgbm', 'alpha158', 'ridge', 'nonlinear_vs_linear')]
    for model in ['equal_weight', 'ridge', 'lightgbm']:
        for variant in ['plus_illiq', 'plus_gap', 'plus_both']:
            contrasts.append((variant, model, 'alpha158', model, f'{variant}_vs_base'))
        for variant in ['plus_illiq', 'plus_gap']:
            contrasts.append(('plus_both', model, variant, model, f'both_vs_{variant}'))
    intervals = []
    uncertainty = settings['uncertainty']
    for left_variant, left_model, right_variant, right_model, name in contrasts:
        left, right = saved_scores[(left_variant, left_model)], saved_scores[(right_variant, right_model)]
        if not left.index.equals(right.index):
            raise ValueError('Paired contrast dates differ')
        for metric in ['ic', 'rank_ic']:
            difference = (left[metric] - right[metric]).dropna().to_numpy()
            for block_length in [uncertainty['block_length']] + uncertainty.get('sensitivity_block_lengths', []):
                interval = paired_block_interval(difference, block_length, uncertainty['repetitions'], uncertainty['confidence'], config['seed'])
                intervals.append({'contrast': name, 'left': f'{left_variant}/{left_model}', 'right': f'{right_variant}/{right_model}', 'metric': metric, **interval})
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(destination / 'paired_differences.csv', index=False)
    test = result.query("segment == 'test'")
    pivot = common_result.query("metric == 'rank_ic'").pivot(index='feature_set', columns='model', values='mean').reindex(settings['feature_sets'])
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    pivot[['equal_weight', 'ridge', 'lightgbm']].plot.bar(ax=ax)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_title('Development test mean daily RankIC; common defined dates across all models')
    ax.set_ylabel('Mean daily RankIC')
    ax.tick_params(axis='x', rotation=15)
    fig.savefig(destination / 'comparison.png', dpi=160)
    plt.close(fig)
    audit = {'passed': True, 'selected_parameters': selected_parameters,
             'identical_evaluation_pairs': len(common_pair_indices), 'train_only_preprocessing': True,
             'training_label_filter': 'Official DropnaLabel applied in DK_L for every model; DK_I retains unknown future labels',
             'preprocessing_dtype': 'float64', 'common_date_coverage': common_coverage,
             'undefined_correlations': 'Kept missing, never set to zero. Paired blocks count common defined dates; gaps remain a limitation.',
             'model_scope': 'Controlled preprocessing comparison; not identical to the earlier native-missing-value LightGBM run.',
             'uncertainty': settings['uncertainty'], 'final_holdout_scored': False,
             'source_manifest_sha256': hashlib.sha256((ROOT / config['data']['directory'] / 'manifest.json').read_bytes()).hexdigest()}
    (destination / 'summary.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    (output_root / 'latest.json').write_text(json.dumps({'directory': str(destination)}, indent=2) + '\n', encoding='utf-8')
    print(test.to_string(index=False))
    print(intervals.query("contrast == 'nonlinear_vs_linear'").to_string(index=False))
    print(json.dumps({'directory': str(destination), 'audit': audit}, indent=2))


if __name__ == '__main__':
    main()
