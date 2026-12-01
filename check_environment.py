"""Verify package imports and native CPU training; no market data is used."""

import importlib.metadata
import json
import sys

import lightgbm as lgb
import numpy as np
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.model.gbdt import LGBModel


def main() -> None:
    """Print versions and check that the native LightGBM library can train."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run this script with the project virtual environment.")
    packages = [
        "pyqlib", "lightgbm", "numpy", "pandas", "scikit-learn",
        "scipy", "matplotlib", "mlflow",
    ]
    rng = np.random.default_rng(42)
    features = rng.normal(size=(128, 4))
    labels = features[:, 0] + rng.normal(scale=0.1, size=128)
    model = lgb.LGBMRegressor(
        n_estimators=5, num_leaves=7, n_jobs=1, random_state=42, verbosity=-1
    )
    model.fit(features[:96], labels[:96])
    predictions = model.predict(features[96:])
    if predictions.shape != (32,) or not np.isfinite(predictions).all():
        raise RuntimeError("LightGBM returned invalid predictions.")
    print(json.dumps({
        "python": sys.version,
        "executable": sys.executable,
        "versions": {name: importlib.metadata.version(name) for name in packages},
        "qlib_imports": [Alpha158.__name__, LGBModel.__name__],
        "synthetic_cpu_training": "passed",
        "financial_experiment": "not run",
    }, indent=2))


if __name__ == "__main__":
    main()
