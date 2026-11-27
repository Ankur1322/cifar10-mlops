"""CNN architectures for CIFAR-10 (Keras 3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import keras
from keras import layers

INPUT_SHAPE = (32, 32, 3)
NUM_CLASSES = 10


def build_baseline_cnn(
    num_classes: int = NUM_CLASSES, input_shape: tuple[int, int, int] = INPUT_SHAPE
) -> keras.Model:
    """Simple Conv -> Pool -> Dense baseline with no regularization."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")


def build_improved_cnn(
    filters: Sequence[int] = (64, 128, 256),
    dropout: Sequence[float] = (0.2, 0.3, 0.4),
    num_classes: int = NUM_CLASSES,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
) -> keras.Model:
    """VGG-style blocks with BatchNorm and Dropout, ending in global average pooling."""
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for block_filters, block_dropout in zip(filters, dropout, strict=True):
        for _ in range(2):
            x = layers.Conv2D(block_filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(block_dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout[-1])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="improved_cnn")


def build_model(name: str, model_cfg: dict[str, Any] | None = None) -> keras.Model:
    """Build a model by name ("baseline" or "improved") using its config section."""
    model_cfg = model_cfg or {}
    if name == "baseline":
        return build_baseline_cnn()
    if name == "improved":
        return build_improved_cnn(
            filters=model_cfg.get("filters", (64, 128, 256)),
            dropout=model_cfg.get("dropout", (0.2, 0.3, 0.4)),
        )
    raise ValueError(f"Unknown model name: {name!r} (expected 'baseline' or 'improved')")
