"""
Run inference on a single image using the trained Keras model (or the
exported .tflite model) on your PC.

Usage:
    python scripts/inference.py --image path/to/image.jpg
    python scripts/inference.py --image path/to/image.jpg --tflite checkpoints/export/model_int8.tflite
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size[1], size[0]))
    return np.array(img, dtype=np.uint8)


def run_keras(model_path, image):
    import tensorflow as tf
    model = tf.keras.models.load_model(model_path)
    batch = np.expand_dims(image, axis=0)
    preds = model.predict(batch, verbose=0)[0]
    return preds


def run_tflite(tflite_path, image):
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    batch = np.expand_dims(image, axis=0).astype(input_details["dtype"])
    interpreter.set_tensor(input_details["index"], batch)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])[0]

    # De-quantize INT8 output to comparable probabilities if needed
    if output_details["dtype"] == np.uint8:
        scale, zero_point = output_details["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale

    return output


def main():
    parser = argparse.ArgumentParser(description="Run inference on a single image.")
    parser.add_argument("--image", required=True, help="Path to an input image.")
    parser.add_argument("--model", default=config.BEST_MODEL_PATH, help="Path to a .keras model.")
    parser.add_argument("--tflite", default=None, help="Optional: path to a .tflite model instead.")
    args = parser.parse_args()

    image = load_image(args.image, config.IMAGE_SIZE)

    if args.tflite:
        print(f"Running TFLite inference with {args.tflite} ...")
        preds = run_tflite(args.tflite, image)
    else:
        print(f"Running Keras inference with {args.model} ...")
        preds = run_keras(args.model, image)

    top_idx = int(np.argmax(preds))
    print("\nPrediction:")
    for i, cls in enumerate(config.CLASSES):
        marker = " <-- predicted" if i == top_idx else ""
        print(f"  {cls:<10s}: {preds[i]:.4f}{marker}")


if __name__ == "__main__":
    main()
