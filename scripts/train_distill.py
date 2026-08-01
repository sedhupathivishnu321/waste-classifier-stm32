"""
Knowledge distillation: train a strong teacher (MobileNetV2 transfer
learning) first, then distill its accuracy into an efficient, embeddable
student model (custom or hybrid) using a combined loss:

    L = alpha * T^2 * KL(teacher_soft || student_soft) + (1 - alpha) * L_hard

This is usually the single biggest lever for closing the gap between a
small from-scratch CNN's accuracy ceiling (~85-90% on a dataset this size)
and a much larger pretrained model's accuracy (~95%+), while keeping the
final deployed model small enough for STM32H7.

Workflow:
    1. Train (or reuse) a teacher:
         python scripts/train.py --model-type transfer --epochs 15 --fine-tune-epochs 20
    2. Distill into an efficient student:
         python scripts/train_distill.py --teacher checkpoints/best_model.keras \
             --student-type hybrid --epochs 80
    3. Evaluate / export the student as usual:
         python scripts/evaluate.py --model checkpoints/distilled_student.keras
         python scripts/export_tflite.py --model checkpoints/distilled_student.keras

Usage:
    python scripts/train_distill.py --teacher checkpoints/best_model.keras --student-type hybrid
    python scripts/train_distill.py --teacher checkpoints/best_model.keras --student-type custom \
        --temperature 4 --alpha 0.6 --hard-loss focal
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402
from models.model_factory import get_model  # noqa: E402
from utils.data_utils import load_datasets, compute_class_weights  # noqa: E402
from utils.losses import distillation_loss  # noqa: E402

STUDENT_MODEL_PATH = os.path.join(config.CHECKPOINT_DIR, "distilled_student.keras")


def attach_teacher_targets(dataset, teacher):
    """
    Precomputes teacher soft-probabilities for every batch and packages
    them alongside the true one-hot labels as [labels ; teacher_probs],
    since a Keras loss function only receives (y_true, y_pred) - see
    utils.losses.distillation_loss for how this is unpacked.
    """
    def _map_fn(images, labels):
        teacher_probs = teacher(images, training=False)
        combined_targets = tf.concat([tf.cast(labels, tf.float32), teacher_probs], axis=-1)
        return images, combined_targets

    return dataset.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)


def plot_history(history, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if "accuracy" in history:
        axes[0].plot(history["accuracy"], label="train")
        axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title("Distillation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Distill a teacher model into an efficient student.")
    parser.add_argument("--teacher", required=True, help="Path to a trained teacher .keras model "
                                                           "(typically --model-type transfer).")
    parser.add_argument("--student-type", choices=["custom", "hybrid"], default="hybrid")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--temperature", type=float, default=4.0,
                         help="Softmax temperature for distillation (higher = softer targets).")
    parser.add_argument("--alpha", type=float, default=0.5,
                         help="Weight on the soft (teacher) loss vs. the hard-label loss.")
    parser.add_argument("--hard-loss", choices=["ce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    print(f"Loading teacher model from {args.teacher} ...")
    teacher = tf.keras.models.load_model(args.teacher)
    teacher.trainable = False

    print("Loading datasets...")
    train_ds, val_ds, test_ds, class_names = load_datasets(batch_size=args.batch_size)
    print(f"Classes: {class_names}")

    print("Precomputing teacher soft-targets for the training/validation sets...")
    train_ds_kd = attach_teacher_targets(train_ds, teacher)
    val_ds_kd = attach_teacher_targets(val_ds, teacher)

    class_weights = None if args.no_class_weights else compute_class_weights()

    print(f"\nBuilding student model (type={args.student_type})...")
    student = get_model(
        args.student_type, input_shape=config.INPUT_SHAPE,
        num_classes=config.NUM_CLASSES, dropout_rate=config.DROPOUT_RATE,
    )
    student.summary()

    loss_fn = distillation_loss(
        temperature=args.temperature, alpha=args.alpha,
        label_smoothing=args.label_smoothing, class_weights=class_weights,
        hard_loss_name=args.hard_loss, focal_gamma=args.focal_gamma,
    )

    # Accuracy metric needs to compare against the hard-label half of the
    # packaged target, not the full [labels ; teacher_probs] tensor.
    def kd_accuracy(y_true_and_teacher, y_pred):
        num_classes = tf.shape(y_pred)[-1]
        y_true = y_true_and_teacher[:, :num_classes]
        return tf.keras.metrics.categorical_accuracy(y_true, y_pred)

    student.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=loss_fn,
        metrics=[kd_accuracy],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            STUDENT_MODEL_PATH, monitor="val_kd_accuracy", mode="max",
            save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_kd_accuracy", mode="max",
            patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.LR_REDUCE_FACTOR,
            patience=config.LR_REDUCE_PATIENCE, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(config.CHECKPOINT_DIR, "distill_log.csv")),
    ]

    print("\nStarting distillation training...")
    history = student.fit(
        train_ds_kd,
        validation_data=val_ds_kd,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    plot_path = os.path.join(config.CHECKPOINT_DIR, "distill_curves.png")
    hist_dict = {k: list(v) for k, v in history.history.items()}
    hist_dict["accuracy"] = hist_dict.pop("kd_accuracy", hist_dict.get("accuracy", []))
    hist_dict["val_accuracy"] = hist_dict.pop("val_kd_accuracy", hist_dict.get("val_accuracy", []))
    plot_history(hist_dict, plot_path)
    with open(os.path.join(config.CHECKPOINT_DIR, "distill_history.json"), "w") as f:
        json.dump(hist_dict, f, indent=2)

    print(f"\nDistilled student saved to: {STUDENT_MODEL_PATH}")
    print(f"Training curves saved to:  {plot_path}")

    # --- Plain-label evaluation on the real test set (no teacher targets) ---
    print("\nEvaluating distilled student on the test set (hard labels only)...")
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = student.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    test_acc = float(np.mean(y_true == y_pred))
    print(f"Test accuracy (distilled student): {test_acc:.4f}")

    print("\nNext steps:")
    print(f"    python scripts/evaluate.py --model {STUDENT_MODEL_PATH}")
    print(f"    python scripts/export_tflite.py --model {STUDENT_MODEL_PATH}")


if __name__ == "__main__":
    main()
