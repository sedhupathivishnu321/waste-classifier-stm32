"""
Hybrid lightweight model: fuses two feature "modalities" through an
explicit feature-cross network, inspired by Deep & Cross Network
(Wang et al., 2017), adapted for small embedded feature vectors instead
of large sparse recommendation features.

Modality A - Visual deep features:
    A small depthwise-separable CNN stem (shared design language with
    models/custom_cnn.py) produces a compact learned embedding of the
    image content.

Modality B - Handcrafted statistical features:
    Per-channel color statistics (mean, variance) and per-channel edge
    energy (via fixed, non-trainable Sobel kernels) - classic hand-
    engineered texture/color descriptors used in traditional waste-sorting
    computer vision before deep learning. These add no trainable
    parameters and inject an inductive bias that's useful on a small
    dataset (glass/metal/plastic are often visually similar in shape but
    differ in surface texture and color statistics).

Feature Cross Network:
    Rather than simply concatenating the two modalities and feeding a
    dense head (which only learns additive combinations), a small stack
    of cross layers explicitly models multiplicative feature interactions:

        x_{l+1} = x_0 * (W_l . x_l + b_l) + x_l

    where x_0 is the concatenated [visual ; handcrafted] vector. This lets
    the network learn, e.g., "high edge-energy AND a particular visual
    embedding region" jointly, instead of only in a fully-connected sense.

All ops used (Conv2D, DepthwiseConv2D, Dense, Multiply, Add, Concatenate,
GlobalAveragePooling2D, Reshape, ReduceSum/Square) are standard TFLite
builtin ops, so this model remains exportable via export_tflite.py.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


def _relu6(x, name=None):
    return layers.ReLU(max_value=6.0, name=name)(x)


def _depthwise_separable_block(x, filters, name):
    x = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = _relu6(x, name=f"{name}_dw_relu6")
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = _relu6(x, name=f"{name}_pw_relu6")
    return x


def _squeeze_excite_block(x, name, reduction=4):
    """
    Squeeze-and-Excitation (Hu et al., 2018): a channel-attention block
    that lets the network re-weight feature-map channels by their
    global importance for very little extra compute/params (2 small
    Dense layers on a pooled vector). This is a cheap way to get more
    accuracy out of the same convolutional budget - an "efficient
    network" lever rather than just adding more raw channels/layers.
    """
    channels = x.shape[-1]
    squeeze = layers.GlobalAveragePooling2D(name=f"{name}_se_squeeze")(x)
    excite = layers.Dense(max(channels // reduction, 4), activation="relu",
                           name=f"{name}_se_reduce")(squeeze)
    excite = layers.Dense(channels, activation="sigmoid", name=f"{name}_se_expand")(excite)
    excite = layers.Reshape((1, 1, channels), name=f"{name}_se_reshape")(excite)
    return layers.Multiply(name=f"{name}_se_scale")([x, excite])


def _visual_branch(x, name="visual"):
    """Compact depthwise-separable CNN + SE attention, producing a learned embedding."""
    x = layers.Conv2D(16, 3, padding="same", use_bias=False, name=f"{name}_stem_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_stem_bn")(x)
    x = _relu6(x, name=f"{name}_stem_relu6")

    x = _depthwise_separable_block(x, 32, name=f"{name}_ds1")
    x = _squeeze_excite_block(x, name=f"{name}_ds1")
    x = layers.MaxPooling2D(2, name=f"{name}_pool1")(x)

    x = _depthwise_separable_block(x, 64, name=f"{name}_ds2")
    x = _squeeze_excite_block(x, name=f"{name}_ds2")
    x = layers.MaxPooling2D(2, name=f"{name}_pool2")(x)

    x = _depthwise_separable_block(x, 96, name=f"{name}_ds3")
    x = _squeeze_excite_block(x, name=f"{name}_ds3")

    embedding = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)  # (batch, 96)
    return embedding


def _handcrafted_branch(x_01, name="handcrafted"):
    """
    Fixed (non-trainable) color + texture statistics computed directly
    from the normalized [0, 1] image. Returns a small feature vector.

    - color_mean, color_var: per-RGB-channel brightness statistics (6-d)
    - texture_energy: per-RGB-channel Sobel gradient energy (3-d)
    Total: 9-d handcrafted feature vector.
    """
    # --- Color statistics (per-channel mean and variance) ---
    color_mean = layers.GlobalAveragePooling2D(name=f"{name}_color_mean")(x_01)  # (b, 3)

    x_sq = layers.Lambda(lambda t: tf.square(t), name=f"{name}_square")(x_01)
    mean_of_sq = layers.GlobalAveragePooling2D(name=f"{name}_mean_of_sq")(x_sq)  # (b, 3)
    color_var = layers.Lambda(
        lambda t: tf.nn.relu(t[0] - tf.square(t[1])), name=f"{name}_color_var"
    )([mean_of_sq, color_mean])  # (b, 3), relu guards tiny negative fp error

    # --- Texture energy via fixed Sobel kernels (depthwise, non-trainable) ---
    sobel = layers.DepthwiseConv2D(
        3, padding="same", use_bias=False, depth_multiplier=2,
        trainable=False, name=f"{name}_sobel_dw",
    )(x_01)  # (b, H, W, 6) -> channels interleaved as [c0_dx, c0_dy, c1_dx, c1_dy, c2_dx, c2_dy]

    sobel_sq = layers.Lambda(lambda t: tf.square(t), name=f"{name}_sobel_sq")(sobel)

    def _sum_dx_dy_pairs(t):
        # H and W are static/known at graph-build time (fixed input size),
        # so only the batch dim needs to stay dynamic (-1). This keeps the
        # reshape TFLite/TFLite-Micro friendly (no runtime tf.shape() op).
        h, w = t.shape[1], t.shape[2]
        t = tf.reshape(t, [-1, h, w, 3, 2])
        return tf.reduce_sum(t, axis=-1)  # (b, H, W, 3): dx^2 + dy^2 per RGB channel

    texture_map = layers.Lambda(_sum_dx_dy_pairs, name=f"{name}_texture_energy_map")(sobel_sq)
    texture_energy = layers.GlobalAveragePooling2D(name=f"{name}_texture_gap")(texture_map)  # (b, 3)

    handcrafted = layers.Concatenate(name=f"{name}_concat")(
        [color_mean, color_var, texture_energy]
    )  # (b, 9)
    return handcrafted


def _cross_layer(x0, x_l, name):
    """One Deep & Cross Network style feature-cross layer:
        x_{l+1} = x0 * (W . x_l + b) + x_l
    """
    dim = x0.shape[-1]
    projected = layers.Dense(dim, name=f"{name}_proj")(x_l)
    crossed = layers.Multiply(name=f"{name}_mul")([x0, projected])
    return layers.Add(name=f"{name}_add")([crossed, x_l])


def _make_sobel_kernel():
    """3x3 Sobel Gx/Gy kernels, tiled across 3 input channels.
    Shape required by DepthwiseConv2D: (kh, kw, in_channels, depth_multiplier).
    """
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    kernel = np.zeros((3, 3, 3, 2), dtype=np.float32)
    for c in range(3):
        kernel[:, :, c, 0] = sobel_x
        kernel[:, :, c, 1] = sobel_y
    return kernel


def build_hybrid_model(input_shape=(96, 96, 3), num_classes=6, dropout_rate=0.2,
                        num_cross_layers=2):
    """
    Builds the hybrid multimodal feature-cross model:

        Image -> [Visual CNN branch + SE attention] -> visual_vec (96-d) -\
              -> [Handcrafted stats branch]          -> hand_vec   (9-d)  -+-> concat (x0, 105-d)
                                                                            /
        x0 -> Cross Layer x num_cross_layers -> Dropout -> Dense(num_classes, softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    x_01 = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    visual_vec = _visual_branch(x_01, name="visual")
    hand_vec = _handcrafted_branch(x_01, name="handcrafted")

    x0 = layers.Concatenate(name="modality_concat")([visual_vec, hand_vec])

    x_l = x0
    for i in range(num_cross_layers):
        x_l = _cross_layer(x0, x_l, name=f"cross{i + 1}")

    x = layers.Dropout(dropout_rate, name="dropout")(x_l)
    x = layers.Dense(32, activation="relu", name="fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="waste_classifier_hybrid_cross_net")

    # Bake in the fixed Sobel weights now that the layer has been built.
    model.get_layer("handcrafted_sobel_dw").set_weights([_make_sobel_kernel()])

    return model


if __name__ == "__main__":
    m = build_hybrid_model()
    m.summary()
    print(f"\nTotal parameters: {m.count_params():,}")
    trainable = sum(w.shape.num_elements() for w in m.trainable_weights)
    print(f"Trainable parameters: {trainable:,}")
