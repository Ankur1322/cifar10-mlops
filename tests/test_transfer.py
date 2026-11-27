"""Tests for the transfer-learning model and two-stage training (no ImageNet download)."""

from pathlib import Path

import numpy as np
import pytest
from keras import layers

from cifar10.data import build_dataset
from cifar10.transfer import build_transfer_model, fit_transfer, unfreeze_top
from cifar10.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    cfg = load_config(ROOT / "configs" / "base.yaml", ROOT / "configs" / "transfer.yaml")
    t = cfg["transfer"]
    t["image_size"] = 64
    t["mixed_precision"] = False
    t["stage1"]["epochs"] = 1
    t["stage2"]["epochs"] = 1
    t["stage2"]["unfreeze_layers"] = 10
    return cfg


def _datasets(n: int = 32) -> dict:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    y = (np.arange(n) % 10).astype(np.int64)
    return {
        "train": build_dataset(x, y, 16, training=True, cache=False),
        "val": build_dataset(x, y, 16, training=False),
        "test": build_dataset(x, y, 16, training=False),
    }


def test_output_is_probability_distribution() -> None:
    model, _ = build_transfer_model(image_size=64, weights=None)
    x = np.random.default_rng(0).random((2, 32, 32, 3)).astype("float32")
    out = model.predict(x, verbose=0)
    assert out.shape == (2, 10)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-4)


def test_stage1_only_head_is_trainable() -> None:
    model, _ = build_transfer_model(image_size=64, weights=None)
    assert len(model.trainable_weights) == 2  # Dense kernel + bias


def test_unfreeze_top_keeps_batchnorm_frozen() -> None:
    model, base = build_transfer_model(image_size=64, weights=None)
    unfreeze_top(base, 20)
    assert len(model.trainable_weights) > 2
    bn_layers = [lyr for lyr in base.layers if isinstance(lyr, layers.BatchNormalization)]
    assert bn_layers and all(not lyr.trainable for lyr in bn_layers)


def test_unknown_backbone_raises() -> None:
    with pytest.raises(ValueError):
        build_transfer_model("resnet9000", weights=None)


def test_two_stage_fit_runs_and_saves(tmp_path: Path) -> None:
    results = fit_transfer(_cfg(), _datasets(), tmp_path, weights=None, track=False)
    assert 0.0 <= results["test_accuracy"] <= 1.0
    assert results["epochs_run"] == 2
    assert Path(results["checkpoint"]).exists()
    assert (tmp_path / "results" / "transfer_efficientnetv2_b0.json").exists()
