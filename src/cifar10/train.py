"""Config-driven training with MLflow tracking.

Examples:
    python -m cifar10.train --model baseline --fraction 0.1 --epochs 2 --out outputs/smoke
    python -m cifar10.train --model improved --out outputs/full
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

from cifar10.augment import get_augment_fns
from cifar10.data import build_dataset, load_cifar10, make_splits
from cifar10.models import build_model
from cifar10.utils import load_config, set_seed, setup_logging

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


class MlflowEpochLogger(keras.callbacks.Callback):
    """Send each epoch's metrics to the active MLflow run."""

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        import mlflow

        mlflow.log_metrics({k: float(v) for k, v in (logs or {}).items()}, step=epoch)


def make_datasets(
    cfg: dict[str, Any], model_name: str, fraction: float = 1.0
) -> dict[str, tf.data.Dataset]:
    """Build train/val/test datasets; augmentation is applied only if the model asks for it."""
    seed = cfg["project"]["seed"]
    train, test = load_cifar10()
    splits = make_splits(train, test, cfg["data"]["val_size"], seed)
    per_image, per_batch = get_augment_fns(cfg)
    use_augment = bool(cfg[model_name].get("augment", False))
    datasets = {}
    for name, (x, y) in splits.items():
        if fraction < 1.0:
            keep = max(int(len(x) * fraction), cfg["data"]["batch_size"])
            x, y = x[:keep], y[:keep]
        is_train = name == "train"
        datasets[name] = build_dataset(
            x,
            y,
            cfg["data"]["batch_size"],
            training=is_train,
            seed=seed,
            shuffle_buffer=cfg["data"]["shuffle_buffer"],
            augment_fn=per_image if (is_train and use_augment) else None,
            batch_augment_fn=per_batch if (is_train and use_augment) else None,
        )
    return datasets


def fit_model(
    model_name: str,
    cfg: dict[str, Any],
    datasets: dict[str, tf.data.Dataset],
    out_dir: Path,
    epochs: int | None = None,
    track: bool = True,
) -> dict[str, Any]:
    """Train one model, pick the best epoch on validation, and evaluate on test once.

    Returns:
        A results dictionary (also saved as JSON under out_dir/results).
    """
    mcfg = cfg[model_name]
    epochs = epochs or mcfg["epochs"]
    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    set_seed(cfg["project"]["seed"])
    model = build_model(model_name, mcfg)

    steps = int(datasets["train"].cardinality())
    if mcfg.get("cosine", False):
        learning_rate: Any = keras.optimizers.schedules.CosineDecay(
            mcfg["learning_rate"], decay_steps=steps * epochs, alpha=0.01
        )
    else:
        learning_rate = mcfg["learning_rate"]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=mcfg["label_smoothing"]),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    checkpoint = out_dir / "checkpoints" / f"{model_name}_best.keras"
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_accuracy", mode="max", save_best_only=True
        )
    ]
    if mcfg.get("early_stopping_patience", 0) > 0:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=mcfg["early_stopping_patience"],
                restore_best_weights=True,
            )
        )

    run = None
    if track:
        import mlflow

        db = (out_dir / "mlflow.db").resolve().as_posix()
        mlflow.set_tracking_uri(f"sqlite:///{db}")
        mlflow.set_experiment("cifar10")
        run = mlflow.start_run(run_name=model_name)
        mlflow.log_params({k: str(v) for k, v in mcfg.items()})
        mlflow.log_params(
            {
                "epochs_requested": epochs,
                "seed": cfg["project"]["seed"],
                "params": model.count_params(),
            }
        )
        callbacks.append(MlflowEpochLogger())

    start = time.perf_counter()
    history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - start

    val_loss, val_acc = model.evaluate(datasets["val"], verbose=0)
    test_loss, test_acc = model.evaluate(datasets["test"], verbose=0)
    results = {
        "model": model_name,
        "params": int(model.count_params()),
        "epochs_run": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "train_seconds": round(train_seconds, 1),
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
        mlflow.end_run()

    (out_dir / "results" / f"{model_name}.json").write_text(
        json.dumps({"summary": results, "history": history.history}, indent=2), encoding="utf-8"
    )
    logger.info(
        "%s: val %.4f | test %.4f | %d epochs | %.0fs",
        model_name,
        val_acc,
        test_acc,
        results["epochs_run"],
        train_seconds,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 CNN.")
    parser.add_argument("--model", choices=["baseline", "improved"], required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "cnn.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--fraction", type=float, default=1.0, help="use part of the data (smoke test)"
    )
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument("--no-track", action="store_true", help="disable MLflow")
    args = parser.parse_args()

    cfg = load_config(ROOT / "configs" / "base.yaml", args.config)
    setup_logging(cfg["logging"]["level"])
    set_seed(cfg["project"]["seed"])
    datasets = make_datasets(cfg, args.model, args.fraction)
    fit_model(args.model, cfg, datasets, Path(args.out), args.epochs, track=not args.no_track)


if __name__ == "__main__":
    main()
