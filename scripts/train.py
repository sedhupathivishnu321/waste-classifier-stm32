"""
Train a waste classification model on the processed dataset.

Supports three architectures (see models/model_factory.py):
    --model-type custom    Tiny CNN - the STM32H7 deployment target (default)
    --model-type transfer  MobileNetV2 transfer learning - accuracy ceiling
    --model-type hybrid    CNN + handcrafted multimodal features + cross network

Also applies, by default:
    - class-weighted loss (fixes minority-class recall, e.g. 'trash')
    - label smoothing (reduces overconfidence / improves generalization)
    - optional focal loss instead of plain cross-entropy (--loss focal),
      which focuses gradient on hard/rare examples automatically

Usage:
    python scripts/train.py
    python scripts/train.py --model-type hybrid --loss focal --epochs 80
    python scripts/train.py --model-type transfer --epochs 20 --fine-tune-epochs 15
    python scripts/train.py --no-class-weights --label-smoothing 0
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402
from models.model_factory import get_model  # noqa: E402
from utils.data_utils import load_datasets, compute_class_weights  # noqa: E402
from utils.losses import get_loss  # noqa: E402


def plot_history(history, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _merge_history(h1, h2=None):
    combined = {k: list(v) for k, v in h1.history.items()}
    if h2 is not None:
        for k, v in h2.history.items():
            combined.setdefault(k, []).extend(v)
    return combined


def build_callbacks(model_path, log_name, use_reduce_lr=True):
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(config.CHECKPOINT_DIR, log_name)),
    ]
    if use_reduce_lr:
        callbacks.insert(2, tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.LR_REDUCE_FACTOR,
            patience=config.LR_REDUCE_PATIENCE, verbose=1,
        ))
    return callbacks


def build_optimizer(lr, epochs, steps_per_epoch, use_cosine):
    if use_cosine and steps_per_epoch:
        schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr, decay_steps=max(epochs * steps_per_epoch, 1),
            alpha=0.01,  # decay down to 1% of initial LR rather than exactly 0
        )
        return tf.keras.optimizers.Adam(learning_rate=schedule)
    return tf.keras.optimizers.Adam(learning_rate=lr)


def main():
    parser = argparse.ArgumentParser(description="Train the waste classification model.")
    parser.add_argument("--model-type", choices=["custom", "transfer", "hybrid"], default="custom")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS,
                         help="For --model-type transfer, this is the frozen-base warmup phase.")
    parser.add_argument("--fine-tune-epochs", type=int, default=20,
                         help="Only used with --model-type transfer: epochs with the base unfrozen.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--loss", choices=["ce", "focal"], default="ce",
                         help="'focal' focuses gradient on hard/rare examples; combine with "
                              "class weights automatically (do not also pass --no-class-weights "
                              "if you still want the imbalance correction).")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--cosine-lr", action="store_true",
                         help="Use cosine-decay LR instead of ReduceLROnPlateau (often more "
                              "stable than plateau-based decay once training has plateaued).")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    print("Loading datasets...")
    train_ds, val_ds, test_ds, class_names = load_datasets(
        batch_size=args.batch_size, augment=not args.no_augment
    )
    print(f"Classes: {class_names}")

    class_weight = None
    loss_class_weights = None
    if not args.no_class_weights:
        weights_dict = compute_class_weights()
        if args.loss == "focal":
            # Focal loss applies class weighting internally; passing the
            # same weighting again via model.fit(class_weight=...) would
            # double-count the imbalance correction.
            loss_class_weights = weights_dict
        else:
            class_weight = weights_dict

    print(f"\nBuilding model (type={args.model_type})...")
    model = get_model(
        args.model_type, input_shape=config.INPUT_SHAPE,
        num_classes=config.NUM_CLASSES, dropout_rate=config.DROPOUT_RATE,
    )
    model.summary()

    loss = get_loss(
        args.loss, class_weights=loss_class_weights,
        label_smoothing=args.label_smoothing, focal_gamma=args.focal_gamma,
    )

    steps_per_epoch = int(tf.data.experimental.cardinality(train_ds).numpy())
    if steps_per_epoch <= 0:
        steps_per_epoch = None

    optimizer = build_optimizer(args.lr, args.epochs, steps_per_epoch, args.cosine_lr)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    print("\nStarting training (phase 1)...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=build_callbacks(config.BEST_MODEL_PATH, "training_log.csv",
                                   use_reduce_lr=not args.cosine_lr),
    )
    combined_history = _merge_history(history1)

    # --- Phase 2: unfreeze the MobileNetV2 backbone for fine-tuning ---
    if args.model_type == "transfer" and args.fine_tune_epochs > 0:
        print("\nUnfreezing MobileNetV2 base for fine-tuning (phase 2)...")
        base_model = model.get_layer("mobilenetv2_base")
        base_model.trainable = True

        ft_optimizer = build_optimizer(
            args.fine_tune_lr, args.fine_tune_epochs, steps_per_epoch, args.cosine_lr
        )
        model.compile(optimizer=ft_optimizer, loss=loss, metrics=["accuracy"])

        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=build_callbacks(config.BEST_MODEL_PATH, "fine_tune_log.csv",
                                       use_reduce_lr=not args.cosine_lr),
        )
        combined_history = _merge_history(history1, history2)

    model.save(config.FINAL_MODEL_PATH)
    print(f"Final model saved to: {config.FINAL_MODEL_PATH}")
    print(f"Best model saved to:  {config.BEST_MODEL_PATH}")

    plot_path = os.path.join(config.CHECKPOINT_DIR, "training_curves.png")
    plot_history(combined_history, plot_path)
    print(f"Training curves saved to: {plot_path}")

    with open(os.path.join(config.CHECKPOINT_DIR, "history.json"), "w") as f:
        json.dump(combined_history, f, indent=2)

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

    print("\nDone. Next steps:")
    print("    python scripts/evaluate.py")
    print("    python scripts/export_tflite.py   (only meaningful for --model-type custom/hybrid)")


if __name__ == "__main__":
    main()
