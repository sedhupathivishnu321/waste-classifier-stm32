"""
Dataset loading and augmentation helpers built on tf.data /
tf.keras.utils.image_dataset_from_directory.
"""

import os
import sys

import tensorflow as tf
from tensorflow.keras import layers

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402


def build_augmentation_pipeline():
    """Keras preprocessing layers applied only during training."""
    return tf.keras.Sequential([
        layers.RandomFlip(config.AUGMENT_FLIP),
        layers.RandomRotation(config.AUGMENT_ROTATION),
        layers.RandomZoom(config.AUGMENT_ZOOM),
        layers.RandomTranslation(config.AUGMENT_TRANSLATION, config.AUGMENT_TRANSLATION),
        layers.RandomContrast(config.AUGMENT_CONTRAST),
        layers.RandomBrightness(config.AUGMENT_BRIGHTNESS, value_range=(0, 255)),
    ], name="augmentation")


def load_datasets(train_dir=None, val_dir=None, test_dir=None,
                   image_size=None, batch_size=None, augment=True):
    """
    Returns (train_ds, val_ds, test_ds, class_names) as batched, prefetched
    tf.data.Dataset objects. Images are returned as uint8 [0, 255]; the
    model itself contains a Rescaling layer, so no normalization is needed
    here (this keeps the exported TFLite model able to accept raw pixels).
    """
    train_dir = train_dir or config.TRAIN_DIR
    val_dir = val_dir or config.VAL_DIR
    test_dir = test_dir or config.TEST_DIR
    image_size = image_size or config.IMAGE_SIZE
    batch_size = batch_size or config.BATCH_SIZE

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, labels="inferred", label_mode="categorical",
        class_names=config.CLASSES, image_size=image_size,
        batch_size=batch_size, shuffle=True, seed=config.RANDOM_SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, labels="inferred", label_mode="categorical",
        class_names=config.CLASSES, image_size=image_size,
        batch_size=batch_size, shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, labels="inferred", label_mode="categorical",
        class_names=config.CLASSES, image_size=image_size,
        batch_size=batch_size, shuffle=False,
    )

    class_names = list(config.CLASSES)

    if augment:
        aug = build_augmentation_pipeline()
        train_ds = train_ds.map(
            lambda x, y: (aug(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def compute_class_weights(train_dir=None):
    """
    Computes inverse-frequency class weights from the folder counts in the
    training split, for use with `model.fit(..., class_weight=...)`.

    This directly addresses class imbalance (e.g. a 'trash' class with far
    fewer images than 'paper' or 'cardboard') which otherwise causes the
    model to under-predict the minority class, as seen in a skewed
    confusion matrix.
    """
    train_dir = train_dir or config.TRAIN_DIR
    counts = []
    for cls in config.CLASSES:
        cls_dir = os.path.join(train_dir, cls)
        n = len(os.listdir(cls_dir)) if os.path.isdir(cls_dir) else 0
        counts.append(n)

    total = sum(counts)
    n_classes = len(config.CLASSES)
    weights = {}
    for idx, (cls, n) in enumerate(zip(config.CLASSES, counts)):
        if n == 0:
            weights[idx] = 1.0
            continue
        # Balanced inverse-frequency weighting (same formula as sklearn's
        # 'balanced' class_weight): total / (n_classes * count_for_class)
        weights[idx] = total / (n_classes * n)

    print("Class weights (higher = rarer class, weighted more heavily):")
    for idx, cls in enumerate(config.CLASSES):
        print(f"  {cls:<10s}: count={counts[idx]:<5d} weight={weights[idx]:.3f}")

    return weights


def representative_dataset_generator(dataset, num_samples=200):
    """Generator used by the TFLite converter for INT8 calibration."""
    count = 0
    for images, _labels in dataset.unbatch().batch(1):
        if count >= num_samples:
            break
        yield [tf.cast(images, tf.float32)]
        count += 1
