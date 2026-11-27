"""Transfer learning on CIFAR-10: pretrained backbone, two-stage fine-tuning.

Examples:
    python -m cifar10.transfer --fraction 0.1 --epochs1 1 --epochs2 1 --out /content/smoke_t
    python -m cifar10.transfer --out /content/drive/MyDrive/cifar10-mlops-outputs/runs
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import keras
import tensorflow as tf
from keras import layers

from cifar10.train import make_datasets
from cifar10.utils import load_config, set_seed, setup_logging

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

BACKBONES = {
    "efficientnetv2_b0": keras.applications.EfficientNetV2B0,
    "efficientnetv2_b1": keras.applications.EfficientNetV2B1,
    "mobilenetv3_large": keras.applications.MobileNetV3Large,
}


class OffsetMlflowLogger(keras.callbacks.Callback):
    """Log epoch metrics to MLflow with a step offset so stage 2 continues stage 1."""

    def __init__(self, offset: int = 0) -> None:
        super().__init__()
        self.offset = offset

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        import mlflow

        metrics = {k: float(v) for k, v in (logs or {}).items()}
        mlflow.log_metrics(metrics, step=epoch + self.offset)


def build_transfer_model(
    backbone: str = "efficientnetv2_b0",
    image_size: int = 128,
    dropout: float = 0.2,
    weights: str | None = "imagenet",
    num_classes: int = 10,
) -> tuple[keras.Model, keras.Model]:
    """Build 32x32 input -> rescale to 0-255 -> resize -> backbone -> new head.

    Returns:
        (model, backbone). The backbone starts frozen (stage 1).
    """
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Rescaling(255.0)(inputs)
    x = layers.Resizing(image_size, image_size, interpolation="bilinear")(x)
    base = BACKBONES[backbone](
        include_top=False, weights=weights, input_shape=(image_size, image_size, 3)
    )
    base.trainable = False
    x = base(x, training=False)  # keep BatchNorm in inference mode, also when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=f"transfer_{backbone}"), base


def unfreeze_top(base: keras.Model, num_layers: int) -> None:
    """Make the last `num_layers` backbone layers trainable; BatchNorm stays frozen."""
    base.trainable = True
    total = len(base.layers)
    cutoff = max(total - num_layers, 0)
    for index, layer in enumerate(base.layers):
        is_bn = isinstance(layer, layers.BatchNormalization)
        layer.trainable = index >= cutoff and not is_bn


def _compile(model: keras.Model, learning_rate: Any, label_smoothing: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )


def fit_transfer(
    cfg: dict[str, Any],
    datasets: dict[str, tf.data.Dataset],
    out_dir: Path,
    weights: str | None = "imagenet",
    epochs1: int | None = None,
    epochs2: int | None = None,
    track: bool = True,
) -> dict[str, Any]:
    """Run stage 1 (head) and stage 2 (partial unfreeze); evaluate val once and test once."""
    tcfg = cfg["transfer"]
    stage1, stage2 = tcfg["stage1"], tcfg["stage2"]
    epochs1 = epochs1 or stage1["epochs"]
    epochs2 = epochs2 or stage2["epochs"]
    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    name = f"transfer_{tcfg['backbone']}"

    set_seed(cfg["project"]["seed"])
    policy = "mixed_float16" if tcfg.get("mixed_precision", False) else "float32"
    keras.mixed_precision.set_global_policy(policy)
    run = None
    try:
        model, base = build_transfer_model(
            tcfg["backbone"], tcfg["image_size"], tcfg["dropout"], weights
        )
        if track:
            import mlflow

            db = (out_dir / "mlflow.db").resolve().as_posix()
            mlflow.set_tracking_uri(f"sqlite:///{db}")
            mlflow.set_experiment("cifar10")
            run = mlflow.start_run(run_name=name)
            mlflow.log_params({k: str(v) for k, v in tcfg.items()})
            mlflow.log_params({"params_total": model.count_params(), "policy": policy})

        start = time.perf_counter()

        # Stage 1: train only the new head.
        _compile(model, stage1["learning_rate"], tcfg["label_smoothing"])
        cb1: list[keras.callbacks.Callback] = [OffsetMlflowLogger(0)] if track else []
        h1 = model.fit(
            datasets["train"],
            validation_data=datasets["val"],
            epochs=epochs1,
            callbacks=cb1,
            verbose=2,
        )
        stage1_epochs = len(h1.history["loss"])

        # Stage 2: unfreeze the top of the backbone, low learning rate.
        unfreeze_top(base, stage2["unfreeze_layers"])
        steps = int(datasets["train"].cardinality())
        learning_rate: Any = stage2["learning_rate"]
        if stage2.get("cosine", True):
            learning_rate = keras.optimizers.schedules.CosineDecay(
                stage2["learning_rate"], decay_steps=steps * epochs2, alpha=0.01
            )
        _compile(model, learning_rate, tcfg["label_smoothing"])
        checkpoint = out_dir / "checkpoints" / f"{name}_best.keras"
        cb2: list[keras.callbacks.Callback] = [
            keras.callbacks.ModelCheckpoint(
                str(checkpoint), monitor="val_accuracy", mode="max", save_best_only=True
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=stage2.get("early_stopping_patience", 5),
                restore_best_weights=True,
            ),
        ]
        if track:
            cb2.append(OffsetMlflowLogger(stage1_epochs))
        h2 = model.fit(
            datasets["train"],
            validation_data=datasets["val"],
            epochs=epochs2,
            callbacks=cb2,
            verbose=2,
        )
        train_seconds = time.perf_counter() - start

        val_loss, val_acc = model.evaluate(datasets["val"], verbose=0)
        test_loss, test_acc = model.evaluate(datasets["test"], verbose=0)
        history = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
        results = {
            "model": name,
            "backbone": tcfg["backbone"],
            "image_size": tcfg["image_size"],
            "params": int(model.count_params()),
            "epochs_run": stage1_epochs + len(h2.history["loss"]),
            "best_val_accuracy": float(max(history["val_accuracy"])),
            "val_accuracy": float(val_acc),
            "val_loss": float(val_loss),
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "train_seconds": round(train_seconds, 1),
            "mixed_precision": policy,
            "tensorflow": tf.__version__,
            "checkpoint": str(checkpoint),
        }
        if run is not None:
            import mlflow

            mlflow.log_metrics(
                {
                    "final_val_accuracy": results["val_accuracy"],
                    "test_accuracy": results["test_accuracy"],
                    "test_loss": results["test_loss"],
                    "train_seconds": results["train_seconds"],
                }
            )
    finally:
        keras.mixed_precision.set_global_policy("float32")
        if run is not None:
            import mlflow

            mlflow.end_run()

    (out_dir / "results" / f"{name}.json").write_text(
        json.dumps({"summary": results, "history": history}, indent=2), encoding="utf-8"
    )
    logger.info(
        "%s: val %.4f | test %.4f | %d epochs | %.0fs",
        name,
        val_acc,
        test_acc,
        results["epochs_run"],
        train_seconds,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained backbone on CIFAR-10.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "transfer.yaml"))
    parser.add_argument("--epochs1", type=int, default=None)
    parser.add_argument("--epochs2", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=1.0, help="use part of the data")
    parser.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument("--no-track", action="store_true", help="disable MLflow")
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "base.yaml", args.config)
    setup_logging(cfg["logging"]["level"])
    set_seed(cfg["project"]["seed"])
    datasets = make_datasets(cfg, "transfer", args.fraction)
    weights = None if args.weights == "none" else args.weights
    fit_transfer(
        cfg, datasets, Path(args.out), weights, args.epochs1, args.epochs2, track=not args.no_track
    )


if __name__ == "__main__":
    main()
