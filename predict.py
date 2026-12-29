"""
Predict a single handwritten digit with the trained CNN.

Usage:
    python predict.py path/to/digit.png

The image is converted to grayscale, resized to 28x28 and normalised the
same way as the MNIST training data. If the image has a light background
(like a photo/scan of pen on paper), it is inverted automatically, because
MNIST digits are white strokes on a black background.

Train the model first with `python main.py` if model/handwritten_cnn.keras
does not exist yet.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "handwritten_cnn.keras"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python main.py` first."
        )
    return keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    """Load an image file and return a (1, 28, 28, 1) float array in [0, 1]."""
    image = Image.open(image_path).convert("L").resize((28, 28))
    pixels = np.asarray(image, dtype="float32") / 255.0
    if pixels.mean() > 0.5:  # light background -> invert to MNIST style
        pixels = 1.0 - pixels
    return pixels.reshape(1, 28, 28, 1)


def predict_image(image_path, model=None):
    """Return (predicted_digit, confidence, all_probabilities)."""
    if model is None:
        model = load_model()
    probabilities = model.predict(preprocess_image(image_path), verbose=0)[0]
    digit = int(np.argmax(probabilities))
    return digit, float(probabilities[digit]), probabilities


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/digit.png")
        sys.exit(1)

    predicted, confidence, _ = predict_image(sys.argv[1])
    print(f"Predicted digit: {predicted} (confidence: {confidence:.2%})")
