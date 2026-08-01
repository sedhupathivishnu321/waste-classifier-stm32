"""
Central configuration for the waste-classifier-stm32 project.
Edit values here rather than hard-coding them in scripts.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(ROOT_DIR, "datasets", "raw")
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "datasets", "processed")
TRAIN_DIR = os.path.join(PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(PROCESSED_DATA_DIR, "val")
TEST_DIR = os.path.join(PROCESSED_DATA_DIR, "test")

CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "final_model.keras")

EXPORT_DIR = os.path.join(ROOT_DIR, "checkpoints", "export")
TFLITE_FLOAT32_PATH = os.path.join(EXPORT_DIR, "model_float32.tflite")
TFLITE_INT8_PATH = os.path.join(EXPORT_DIR, "model_int8.tflite")
C_HEADER_PATH = os.path.join(EXPORT_DIR, "model_data.h")

DOCS_DIR = os.path.join(ROOT_DIR, "docs")

# ---------------------------------------------------------------------------
# Dataset / classes
# ---------------------------------------------------------------------------
# Default classes match the TrashNet dataset layout, which is what
# scripts/download_dataset.py fetches automatically.
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASSES)

# Split ratios (must sum to 1.0)
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Model / image
# ---------------------------------------------------------------------------
IMAGE_SIZE = (96, 96)   # (height, width) — matches STM32H7 target model
CHANNELS = 3
INPUT_SHAPE = (IMAGE_SIZE[0], IMAGE_SIZE[1], CHANNELS)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 60
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.2
EARLY_STOPPING_PATIENCE = 10
LR_REDUCE_PATIENCE = 5
LR_REDUCE_FACTOR = 0.5

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
AUGMENT_ROTATION = 0.06          # fraction of 2*pi (~20 degrees)
AUGMENT_ZOOM = 0.2
AUGMENT_TRANSLATION = 0.1
AUGMENT_CONTRAST = 0.2
AUGMENT_BRIGHTNESS = 0.15
AUGMENT_FLIP = "horizontal"

# ---------------------------------------------------------------------------
# Quantization / export
# ---------------------------------------------------------------------------
REPRESENTATIVE_DATASET_SAMPLES = 200
