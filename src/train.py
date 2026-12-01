"""Train the official Alpha158 + LGBModel baseline and preserve actual artifacts."""

import hashlib
import importlib.metadata
import json
import random
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from qlib.contrib.model.gbdt import LGBModel
from qlib.data.dataset.handler import DataHandlerLP
from qlib.workflow import R

from src.dataset import ROOT, build_dataset
from src.evaluate import evaluate


def main() -> None:
    """Fit train/valid only; save raw-return test evaluation and model text."""
    dataset, config, boundaries = build_dataset()
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT / 'results' / 'baseline' / identifier
    destination.mkdir(parents=True, exist_ok=False)
    training_counts = {name: len(dataset.prepare(name, col_set=['feature', 'label'], data_key=DataHandlerLP.DK_L)) for name in ['train', 'valid']}
    model = LGBModel(loss='mse', **config['model'])
    with R.start(experiment_name='alpha158_smoke_baseline', recorder_name=identifier,
                 uri=(ROOT / 'mlruns').as_uri()):
        R.log_params(**{'seed': config['seed'], 'scope': '12-stock workflow validation', **config['model']})
        history = {}
        model.fit(dataset, evals_result=history, verbose_eval=25)
        predictions = model.predict(dataset).rename('score')
        if not predictions.index.is_unique or not np.isfinite(predictions).all():
            raise ValueError('Duplicate or nonfinite predictions')
        raw_labels = dataset.prepare('test', col_set='label', data_key=DataHandlerLP.DK_R).iloc[:, 0].rename('label')
        scores = pd.concat([predictions, raw_labels.reindex(predictions.index)], axis=1)
        scores.to_parquet(destination / 'predictions.parquet')
        metrics = evaluate(scores, destination)
        model.model.save_model(str(destination / 'model.txt'))
        names = dataset.prepare('train', col_set='feature').columns
        importance = pd.DataFrame({'feature': names, 'gain': model.model.feature_importance(importance_type='gain'),
                                   'splits': model.model.feature_importance(importance_type='split')})
        importance.sort_values('gain', ascending=False).to_csv(destination / 'feature_importance.csv', index=False)
        R.log_metrics(IC=metrics['ic']['mean'], RankIC=metrics['rank_ic']['mean'])
        metadata = {
            'config': config, 'label_boundary_audit': boundaries,
            'training_rows': training_counts, 'best_iteration': model.model.best_iteration,
            'training_history': history, 'recorder_id': R.get_recorder().id,
            'versions': {name: importlib.metadata.version(name) for name in ['pyqlib', 'lightgbm', 'numpy', 'pandas', 'mlflow']},
            'code_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in [ROOT / 'src/train.py', ROOT / 'src/dataset.py', ROOT / 'src/evaluate.py', ROOT / 'configs/baseline.yaml']},
            'source_manifest_sha256': hashlib.sha256((ROOT / config['data']['directory'] / 'manifest.json').read_bytes()).hexdigest(),
            'final_holdout_scored': False,
        }
        (destination / 'run.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (ROOT / 'results/baseline/latest.json').write_text(json.dumps({'directory': str(destination)}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'directory': str(destination), 'best_iteration': metadata['best_iteration'],
                      'training_rows': training_counts, 'metrics': metrics}, indent=2))


if __name__ == '__main__':
    main()
