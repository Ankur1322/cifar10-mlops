"""Smoke tests for the training loop on tiny synthetic data (no MLflow, no download)."""

from pathlib import Path

import numpy as np
import pytest

from cifar10.data import build_dataset
from cifar10.train import fit_model
from cifar10.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _datasets(n: int = 64) -> dict:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    y = (np.arange(n) % 10).astype(np.int64)
    return {
        "train": build_dataset(x, y, 16, training=True, cache=False),
        "val": build_dataset(x, y, 16, training=False),
        "test": build_dataset(x, y, 16, training=False),
    }


@pytest.mark.parametrize("model_name", ["baseline", "improved"])
def test_fit_model_runs_and_saves_outputs(model_name: str, tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml", ROOT / "configs" / "cnn.yaml")
    results = fit_model(model_name, cfg, _datasets(), tmp_path, epochs=1, track=False)
    assert 0.0 <= results["test_accuracy"] <= 1.0
    assert results["epochs_run"] == 1
    assert Path(results["checkpoint"]).exists()
    assert (tmp_path / "results" / f"{model_name}.json").exists()
