"""
Single entry point for building any of the project's three model
architectures, so scripts/train.py and scripts/compare_models.py don't
duplicate branching logic.

    custom  - models.custom_cnn.build_model
              Tiny depthwise-separable CNN. Primary STM32H7 deployment target.

    transfer - models.custom_cnn.build_transfer_model
              MobileNetV2 (alpha=0.35) transfer learning. Accuracy-ceiling
              benchmark / PC-side or larger-board target.

    hybrid  - models.hybrid_model.build_hybrid_model
              Lightweight CNN + handcrafted multimodal features fused via
              a feature cross network. A middle ground: still small enough
              for STM32H7, with an added inductive bias from color/texture
              statistics to help on a small/imbalanced dataset.
"""

from models.custom_cnn import build_model, build_transfer_model
from models.hybrid_model import build_hybrid_model

MODEL_TYPES = ("custom", "transfer", "hybrid")


def get_model(model_type, input_shape, num_classes, dropout_rate=0.2, **kwargs):
    model_type = model_type.lower()

    if model_type == "custom":
        return build_model(
            input_shape=input_shape, num_classes=num_classes, dropout_rate=dropout_rate
        )
    elif model_type == "transfer":
        return build_transfer_model(
            input_shape=input_shape, num_classes=num_classes, dropout_rate=dropout_rate,
            alpha=kwargs.get("alpha", 0.35),
            freeze_base=kwargs.get("freeze_base", True),
        )
    elif model_type == "hybrid":
        return build_hybrid_model(
            input_shape=input_shape, num_classes=num_classes, dropout_rate=dropout_rate,
            num_cross_layers=kwargs.get("num_cross_layers", 2),
        )
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from {MODEL_TYPES}.")
