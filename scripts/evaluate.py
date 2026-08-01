"""
Evaluate a trained model on the held-out test set: accuracy, precision,
recall, F1, per-class metrics, and a confusion matrix plot.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model checkpoints/best_model.keras
"""

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402
from utils.data_utils import load_datasets  # noqa: E402


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained model.")
    parser.add_argument("--model", default=config.BEST_MODEL_PATH)
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    model = tf.keras.models.load_model(args.model)

    _, _, test_ds, class_names = load_datasets(augment=False)

    y_true, y_pred = [], []
    inference_times = []

    for images, labels in test_ds:
        start = time.perf_counter()
        preds = model.predict(images, verbose=0)
        elapsed = time.perf_counter() - start
        inference_times.append(elapsed / images.shape[0])

        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = float(np.mean(y_true == y_pred))
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    avg_inference_ms = float(np.mean(inference_times) * 1000)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy:            {acc:.4f}")
    print(f"Macro Precision:     {precision:.4f}")
    print(f"Macro Recall:        {recall:.4f}")
    print(f"Macro F1:            {f1:.4f}")
    print(f"Avg inference time:  {avg_inference_ms:.2f} ms/image (PC, float32, batched predict)")
    print("\nPer-class report:")
    print(report)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    cm_path = os.path.join(config.CHECKPOINT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)
    print(f"\nConfusion matrix saved to: {cm_path}")

    metrics = {
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "avg_inference_ms": avg_inference_ms,
        "classification_report": report,
    }
    metrics_path = os.path.join(config.CHECKPOINT_DIR, "eval_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON saved to: {metrics_path}")


if __name__ == "__main__":
    main()
