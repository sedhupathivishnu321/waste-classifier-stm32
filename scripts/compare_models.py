"""
Train and evaluate all three architectures (custom / transfer / hybrid)
under an identical recipe (same data, class weights, label smoothing,
epochs) and produce a side-by-side comparison report.

This directly implements the "Model Comparison" / architecture ablation
requested for the project: a lightweight CNN vs a MobileNetV2 transfer-
learning accuracy ceiling vs a hybrid multimodal feature-cross network.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --epochs 20 --skip transfer
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402
from models.model_factory import get_model, MODEL_TYPES  # noqa: E402
from utils.data_utils import load_datasets, compute_class_weights  # noqa: E402

COMPARISON_DIR = os.path.join(config.CHECKPOINT_DIR, "comparison")


def estimate_size_kb(model, bytes_per_param=4):
    """Rough float32 model-size estimate (params * 4 bytes)."""
    return model.count_params() * bytes_per_param / 1024


def train_and_evaluate(model_type, train_ds, val_ds, test_ds, class_weight,
                        epochs, fine_tune_epochs, label_smoothing, lr, fine_tune_lr):
    print("\n" + "=" * 70)
    print(f"MODEL: {model_type}")
    print("=" * 70)

    model = get_model(
        model_type, input_shape=config.INPUT_SHAPE,
        num_classes=config.NUM_CLASSES, dropout_rate=config.DROPOUT_RATE,
    )
    total_params = model.count_params()
    trainable_params = sum(w.shape.num_elements() for w in model.trainable_weights)

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.LR_REDUCE_FACTOR,
            patience=config.LR_REDUCE_PATIENCE, verbose=0,
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              class_weight=class_weight, callbacks=callbacks, verbose=2)

    if model_type == "transfer" and fine_tune_epochs > 0:
        base_model = model.get_layer("mobilenetv2_base")
        base_model.trainable = True
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
                      loss=loss, metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                  class_weight=class_weight, callbacks=callbacks, verbose=2)

    # --- Evaluation ---
    y_true, y_pred = [], []
    inference_times = []
    for images, labels in test_ds:
        start = time.perf_counter()
        preds = model.predict(images, verbose=0)
        inference_times.append((time.perf_counter() - start) / images.shape[0])
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    accuracy = float(np.mean(y_true == y_pred))
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    avg_inference_ms = float(np.mean(inference_times) * 1000)

    os.makedirs(COMPARISON_DIR, exist_ok=True)
    model_path = os.path.join(COMPARISON_DIR, f"{model_type}_model.keras")
    model.save(model_path)

    return {
        "model_type": model_type,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "est_float32_size_kb": round(estimate_size_kb(model), 1),
        "test_accuracy": round(accuracy, 4),
        "macro_precision": round(precision, 4),
        "macro_recall": round(recall, 4),
        "macro_f1": round(f1, 4),
        "avg_inference_ms_pc": round(avg_inference_ms, 3),
        "saved_to": model_path,
    }


def write_report(results, out_dir):
    csv_path = os.path.join(out_dir, "comparison_results.csv")
    md_path = os.path.join(out_dir, "comparison_report.md")

    fieldnames = list(results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    lines = ["# Model Architecture Comparison", ""]
    lines.append("| Model | Total Params | Trainable Params | Est. Size (KB, fp32) "
                  "| Test Acc | Macro P | Macro R | Macro F1 | Inference (ms, PC) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        lines.append(
            f"| {r['model_type']} | {r['total_params']:,} | {r['trainable_params']:,} "
            f"| {r['est_float32_size_kb']:,} | {r['test_accuracy']:.4f} "
            f"| {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} "
            f"| {r['avg_inference_ms_pc']:.3f} |"
        )
    lines.append("")
    lines.append("**Notes**")
    lines.append("- `custom`: tiny depthwise-separable CNN — the STM32H7 deployment target.")
    lines.append("- `transfer`: MobileNetV2 (alpha=0.35) transfer learning — accuracy ceiling; "
                  "too large for the strict STM32H7 flash/RAM budget in this project, useful as "
                  "a benchmark or a future knowledge-distillation teacher.")
    lines.append("- `hybrid`: lightweight CNN + handcrafted color/texture features fused via a "
                  "feature-cross network — a middle ground that stays embeddable while adding "
                  "an inductive bias helpful on small/imbalanced data.")

    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\nComparison CSV saved to: {csv_path}")
    print(f"Comparison report saved to: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare custom/transfer/hybrid architectures.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--skip", nargs="*", default=[], choices=MODEL_TYPES,
                         help="Model types to skip (e.g. --skip transfer to save time).")
    args = parser.parse_args()

    print("Loading datasets (shared across all models for a fair comparison)...")
    train_ds, val_ds, test_ds, class_names = load_datasets(batch_size=args.batch_size)
    print(f"Classes: {class_names}")

    class_weight = None if args.no_class_weights else compute_class_weights()

    results = []
    for model_type in MODEL_TYPES:
        if model_type in args.skip:
            print(f"\nSkipping {model_type} (--skip)")
            continue
        result = train_and_evaluate(
            model_type, train_ds, val_ds, test_ds, class_weight,
            epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs,
            label_smoothing=args.label_smoothing, lr=args.lr, fine_tune_lr=args.fine_tune_lr,
        )
        results.append(result)
        print(json.dumps(result, indent=2))

    if results:
        os.makedirs(COMPARISON_DIR, exist_ok=True)
        write_report(results, COMPARISON_DIR)
    else:
        print("No models were run (all skipped).")


if __name__ == "__main__":
    main()
