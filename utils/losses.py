"""
Unified loss functions for the waste classifier, designed to be combined
safely rather than fighting each other:

  - categorical_focal_loss:  down-weights easy/majority-class examples so
    the model spends its gradient budget on hard/rare examples (e.g. the
    'trash' class), without needing separate sample re-weighting.
  - class weights + label smoothing are supported as first-class
    arguments on the same function, rather than as separate incompatible
    mechanisms, so you don't have to choose one lever at a time.
  - distillation_loss: combines a soft Kullback-Leibler term against a
    teacher's softened predictions with a hard-label term against the
    true class, for knowledge distillation (see scripts/train_distill.py).

All losses clip probabilities away from 0/1 before taking logs, so they
stay numerically stable (no NaN/Inf) even with label smoothing pushing
targets close to the class boundary or with long training runs where a
prediction saturates towards 0 or 1.
"""

import tensorflow as tf

EPSILON = 1e-7


def _smooth_labels(y_true, label_smoothing, num_classes):
    if label_smoothing <= 0:
        return y_true
    return y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)


def categorical_focal_loss(gamma=2.0, class_weights=None, label_smoothing=0.0):
    """
    Categorical focal loss (Lin et al., 2017), generalized to also accept
    per-class weights and label smoothing in one place.

        FL(p_t) = -alpha_c * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter. 0 reduces to plain (weighted, smoothed)
            categorical cross-entropy; higher values focus harder on
            misclassified/hard examples.
        class_weights: optional dict {class_index: weight} (e.g. from
            utils.data_utils.compute_class_weights) used as alpha_c above.
        label_smoothing: optional float in [0, 1).
    """
    if class_weights is not None:
        num_classes = len(class_weights)
        weight_vector = tf.constant(
            [class_weights[i] for i in range(num_classes)], dtype=tf.float32
        )
    else:
        weight_vector = None

    def loss_fn(y_true, y_pred):
        num_classes = tf.shape(y_pred)[-1]
        y_true = tf.cast(y_true, tf.float32)
        y_true = _smooth_labels(y_true, label_smoothing, tf.cast(num_classes, tf.float32))

        y_pred = tf.clip_by_value(y_pred, EPSILON, 1.0 - EPSILON)

        cross_entropy = -y_true * tf.math.log(y_pred)
        modulating_factor = tf.pow(1.0 - y_pred, gamma)
        loss = modulating_factor * cross_entropy

        if weight_vector is not None:
            loss = loss * weight_vector

        return tf.reduce_sum(loss, axis=-1)

    return loss_fn


def get_loss(loss_name, class_weights=None, label_smoothing=0.1, focal_gamma=2.0):
    """
    Factory returning a compiled-loss-compatible callable.

    loss_name:
        'ce'    - plain categorical cross-entropy (+ label smoothing)
        'focal' - categorical focal loss (+ class weights + label smoothing)

    NOTE: when using 'focal' with class_weights, do NOT also pass
    class_weight= to model.fit() - the weighting is already applied inside
    the loss, and doing both double-counts the imbalance correction.
    """
    if loss_name == "ce":
        return tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    elif loss_name == "focal":
        return categorical_focal_loss(
            gamma=focal_gamma, class_weights=class_weights, label_smoothing=label_smoothing
        )
    else:
        raise ValueError(f"Unknown loss_name '{loss_name}'. Choose 'ce' or 'focal'.")


def distillation_loss(temperature=4.0, alpha=0.5, label_smoothing=0.1, class_weights=None,
                       hard_loss_name="focal", focal_gamma=2.0):
    """
    Knowledge-distillation loss combining:
      - a soft term: KL divergence between the student's and teacher's
        temperature-softened output distributions (transfers the teacher's
        "dark knowledge" - relative confidences between wrong classes).
      - a hard term: standard classification loss (focal or CE) against
        the true one-hot labels.

        L = alpha * T^2 * KL(soft_teacher || soft_student) + (1 - alpha) * L_hard

    Expects y_true to be a concatenation of [one_hot_labels, teacher_probs]
    along the last axis (each of width num_classes), which is how
    scripts/train_distill.py packages the training targets, since
    Keras losses only receive (y_true, y_pred).
    """
    hard_loss_fn = get_loss(hard_loss_name, class_weights=class_weights,
                             label_smoothing=label_smoothing, focal_gamma=focal_gamma)

    def loss_fn(y_true_and_teacher, y_pred):
        num_classes = tf.shape(y_pred)[-1]
        y_true = y_true_and_teacher[:, :num_classes]
        teacher_probs = y_true_and_teacher[:, num_classes:]

        # Hard-label loss (student vs ground truth)
        hard_loss = hard_loss_fn(y_true, y_pred)

        # Soft-label loss (student vs teacher, both re-softened at temperature T)
        y_pred_c = tf.clip_by_value(y_pred, EPSILON, 1.0 - EPSILON)
        teacher_c = tf.clip_by_value(teacher_probs, EPSILON, 1.0 - EPSILON)

        student_logits = tf.math.log(y_pred_c)
        teacher_logits = tf.math.log(teacher_c)

        student_soft = tf.nn.softmax(student_logits / temperature, axis=-1)
        teacher_soft = tf.nn.softmax(teacher_logits / temperature, axis=-1)
        teacher_soft = tf.clip_by_value(teacher_soft, EPSILON, 1.0 - EPSILON)
        student_soft = tf.clip_by_value(student_soft, EPSILON, 1.0 - EPSILON)

        kl = tf.reduce_sum(
            teacher_soft * (tf.math.log(teacher_soft) - tf.math.log(student_soft)), axis=-1
        )
        soft_loss = kl * (temperature ** 2)

        return alpha * soft_loss + (1.0 - alpha) * hard_loss

    return loss_fn
