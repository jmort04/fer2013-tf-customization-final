"""Training and evaluation script for FER-2013 facial expression models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import tensorflow as tf

from src.custom.components import (
    CategoricalFocalLoss,
    LabelSmoothingCrossEntropy,
    MacroF1Score,
    TopKAccuracy,
)
from src.data.dataset import build_datasets, load_fer2013_splits, print_class_counts
from src.models.architectures import build_custom_cnn, build_transfer_cnn
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate FER-2013 CNN models and controlled ablations."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="custom_cnn",
        choices=["custom_cnn", "transfer_cnn"],
        help="Model architecture family.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Subdirectory name under --output-dir (defaults to --model).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilenet_v2",
        choices=["mobilenet_v2", "efficientnet_b0"],
        help="Pretrained backbone when --model transfer_cnn is used.",
    )
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Allow fine-tuning of transfer learning backbone weights.",
    )
    parser.add_argument(
        "--activation",
        type=str,
        default="swish",
        choices=["relu", "swish", "hard_swish"],
        help="Activation function for custom_cnn stages.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="focal",
        choices=["ce", "label_smoothing", "focal"],
        help="Training loss function.",
    )
    parser.add_argument(
        "--use-residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable ResidualConv blocks in custom_cnn.",
    )
    parser.add_argument(
        "--use-se",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable SqueezeExciteBlock attention.",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable training data augmentation.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to FER-2013 data directory containing train/ and test/.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory to store checkpoints, training logs, and test metrics.",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Maximum epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Head dropout rate.")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal loss gamma.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.25,
        help="Focal loss alpha scaling factor.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label smoothing epsilon in [0.0, 0.2].",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def create_model(args: argparse.Namespace, num_classes: int = 7) -> tf.keras.Model:
    if args.model == "custom_cnn":
        return build_custom_cnn(
            input_shape=(48, 48, 1),
            num_classes=num_classes,
            dropout_rate=args.dropout,
            activation=args.activation,
            use_residual=args.use_residual,
            use_se=args.use_se,
        )
    return build_transfer_cnn(
        input_shape=(224, 224, 3),
        num_classes=num_classes,
        backbone_name=args.backbone,
        freeze_backbone=not args.unfreeze_backbone,
        dropout_rate=args.dropout,
        use_se=args.use_se,
    )


def create_loss(args: argparse.Namespace, num_classes: int = 7) -> tf.keras.losses.Loss:
    if args.loss == "ce":
        return tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    if args.loss == "label_smoothing":
        return LabelSmoothingCrossEntropy(
            num_classes=num_classes,
            epsilon=args.label_smoothing,
            from_logits=True,
        )
    return CategoricalFocalLoss(
        num_classes=num_classes,
        gamma=args.gamma,
        alpha=args.alpha,
        label_smoothing=0.0,
        from_logits=True,
    )


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)

    run_label = args.run_name or args.model
    run_dir = Path(args.output_dir) / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    is_transfer = args.model == "transfer_cnn"
    splits = load_fer2013_splits(args.data_dir, seed=args.seed)
    print_class_counts(splits)
    num_classes = 7

    train_ds, val_ds, test_ds = build_datasets(
        splits,
        batch_size=args.batch_size,
        augment=args.augment,
        to_rgb_224=is_transfer,
        seed=args.seed,
    )

    model = create_model(args, num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=create_loss(args, num_classes=num_classes),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            MacroF1Score(num_classes=num_classes, name="macro_f1"),
            TopKAccuracy(k=1, name="top_1_acc"),
            TopKAccuracy(k=5, name="top_5_acc"),
        ],
    )

    checkpoint_path = run_dir / "best_model.keras"
    csv_path = run_dir / "history.csv"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(csv_path)),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    best_model = (
        tf.keras.models.load_model(checkpoint_path)
        if checkpoint_path.exists()
        else model
    )
    eval_values = best_model.evaluate(test_ds, return_dict=True, verbose=1)

    summary: Dict[str, Any] = {
        "run_name": run_label,
        "config": vars(args),
        "test_metrics": {k: float(v) for k, v in eval_values.items()},
        "checkpoint_path": str(checkpoint_path),
    }

    summary_path = run_dir / "test_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    summary = run_training(args)
    print("Test metrics:", json.dumps(summary["test_metrics"], indent=2))


if __name__ == "__main__":
    main()