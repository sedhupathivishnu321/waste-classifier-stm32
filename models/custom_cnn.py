"""
Custom lightweight CNN for embedded waste classification.

Designed for STM32H7 deployment via TensorFlow Lite for Microcontrollers +
STM32Cube.AI. Uses depthwise-separable convolutions, a single inverted
residual (bottleneck) block, and Global Average Pooling to keep the
parameter count and RAM footprint small enough for microcontroller
inference while remaining friendly to INT8 post-training quantization.

Target footprint (INT8, 96x96x3 input, 6 classes):
    Params:      ~40k - 90k
    Model size:  ~180 - 300 KB (float) / much smaller after INT8 quantization
    Flash:       < 350 KB
    SRAM:        < 150 KB
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def _relu6(x, name=None):
    return layers.ReLU(max_value=6.0, name=name)(x)


def _depthwise_separable_block(x, filters, strides=1, name=None):
    """3x3 depthwise conv + 1x1 pointwise conv, each followed by BN + ReLU6."""
    prefix = f"{name}_" if name else ""

    x = layers.DepthwiseConv2D(
        kernel_size=3, strides=strides, padding="same",
        use_bias=False, name=f"{prefix}dw_conv"
    )(x)
    x = layers.BatchNormalization(name=f"{prefix}dw_bn")(x)
    x = _relu6(x, name=f"{prefix}dw_relu6")

    x = layers.Conv2D(
        filters, kernel_size=1, strides=1, padding="same",
        use_bias=False, name=f"{prefix}pw_conv"
    )(x)
    x = layers.BatchNormalization(name=f"{prefix}pw_bn")(x)
    x = _relu6(x, name=f"{prefix}pw_relu6")
    return x


def _bottleneck_residual_block(x, filters, expansion=4, name="bottleneck"):
    """
    MobileNetV2-style inverted residual block:
    1x1 expand -> 3x3 depthwise -> 1x1 project, with a residual
    (skip) connection when the input/output channel counts match.
    """
    in_channels = x.shape[-1]
    expanded_channels = in_channels * expansion

    shortcut = x

    # Expansion
    y = layers.Conv2D(
        expanded_channels, kernel_size=1, padding="same",
        use_bias=False, name=f"{name}_expand_conv"
    )(x)
    y = layers.BatchNormalization(name=f"{name}_expand_bn")(y)
    y = _relu6(y, name=f"{name}_expand_relu6")

    # Depthwise
    y = layers.DepthwiseConv2D(
        kernel_size=3, strides=1, padding="same",
        use_bias=False, name=f"{name}_dw_conv"
    )(y)
    y = layers.BatchNormalization(name=f"{name}_dw_bn")(y)
    y = _relu6(y, name=f"{name}_dw_relu6")

    # Projection (linear bottleneck - no activation)
    y = layers.Conv2D(
        filters, kernel_size=1, padding="same",
        use_bias=False, name=f"{name}_project_conv"
    )(y)
    y = layers.BatchNormalization(name=f"{name}_project_bn")(y)

    if in_channels == filters:
        y = layers.Add(name=f"{name}_residual_add")([shortcut, y])

    return y


def build_model(input_shape=(96, 96, 3), num_classes=6, dropout_rate=0.2):
    """
    Builds the lightweight CNN described in the project architecture spec.

    Input (96x96x3)
      -> Conv2D 3x3, 16 filters + BN + ReLU6
      -> Depthwise Separable Conv -> 32 channels + ReLU6
      -> MaxPool 2x2
      -> Depthwise Separable Conv -> 64 channels + ReLU6
      -> MaxPool 2x2
      -> Bottleneck (inverted residual) block, expansion=4
      -> Depthwise Separable Conv -> 96 channels + ReLU6
      -> Global Average Pooling
      -> Dropout
      -> Dense 64 + ReLU
      -> Dense num_classes + Softmax
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Normalize uint8 [0, 255] -> float32 [0, 1]. Kept inside the graph so
    # the exported TFLite model can accept raw pixel values directly.
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    # Initial standard conv
    x = layers.Conv2D(16, kernel_size=3, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = _relu6(x, name="stem_relu6")

    # Depthwise separable stage 1
    x = _depthwise_separable_block(x, filters=32, name="dsconv1")
    x = layers.MaxPooling2D(pool_size=2, name="pool1")(x)

    # Depthwise separable stage 2
    x = _depthwise_separable_block(x, filters=64, name="dsconv2")
    x = layers.MaxPooling2D(pool_size=2, name="pool2")(x)

    # Bottleneck residual block
    x = _bottleneck_residual_block(x, filters=64, expansion=4, name="bottleneck1")

    # Depthwise separable stage 3
    x = _depthwise_separable_block(x, filters=96, name="dsconv3")

    # Classifier head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    x = layers.Dense(64, activation="relu", name="fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="waste_classifier_lite_cnn")
    return model


def build_transfer_model(input_shape=(96, 96, 3), num_classes=6, dropout_rate=0.3,
                          alpha=0.35, freeze_base=True):
    """
    MobileNetV2-based transfer learning model, used as an ACCURACY CEILING /
    comparison baseline rather than the primary STM32H7 deployment target.

    Rationale: a ~50k-parameter CNN trained from scratch on a few thousand
    images has a hard accuracy ceiling. Initializing from ImageNet weights
    lets the model reuse general-purpose edge/texture/color features it
    would otherwise need thousands more images to learn on its own -
    this is usually the single biggest lever for getting from ~80% to
    95%+ on a small dataset like TrashNet.

    alpha=0.35 (the smallest official MobileNetV2 width multiplier) keeps
    this in the "small" range (~1.7M params) - too big for the strict
    STM32H7 budget in this project's spec, but small enough to:
      - still run on larger STM32H7/STM32N6 boards with external QSPI flash
      - or serve purely as a PC-side accuracy benchmark / teacher model
        for future knowledge distillation into the tiny custom CNN.

    Use build_model() (the custom lightweight CNN) for the actual
    STM32H7 flash/RAM-constrained deployment target.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # MobileNetV2's preprocess_input scales to [-1, 1]; done inline so the
    # exported model still accepts raw uint8 [0, 255] pixels.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale_mobilenet")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, alpha=alpha, include_top=False,
        weights="imagenet", name="mobilenetv2_base",
    )
    base_model.trainable = not freeze_base

    x = base_model(x, training=False if freeze_base else None)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="waste_classifier_transfer_mobilenetv2")
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
    total_params = m.count_params()
    print(f"\nTotal parameters: {total_params:,}")
