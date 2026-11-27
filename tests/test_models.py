"""Tests for the CNN architectures."""

import keras
import numpy as np
import pytest

from cifar10.models import build_baseline_cnn, build_improved_cnn, build_model


def _batch() -> np.ndarray:
    return np.random.default_rng(0).random((2, 32, 32, 3)).astype("float32")


def test_baseline_output_shape() -> None:
    assert build_baseline_cnn().predict(_batch(), verbose=0).shape == (2, 10)


def test_improved_output_is_probability_distribution() -> None:
    out = build_improved_cnn().predict(_batch(), verbose=0)
    assert out.shape == (2, 10)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_improved_has_batchnorm_and_global_pooling() -> None:
    kinds = {type(layer) for layer in build_improved_cnn().layers}
    assert keras.layers.BatchNormalization in kinds
    assert keras.layers.GlobalAveragePooling2D in kinds
    assert keras.layers.Dropout in kinds


def test_improved_is_larger_than_baseline() -> None:
    assert build_improved_cnn().count_params() > build_baseline_cnn().count_params()


def test_unknown_model_name_raises() -> None:
    with pytest.raises(ValueError):
        build_model("resnet")
