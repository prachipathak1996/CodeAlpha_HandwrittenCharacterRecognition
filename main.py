"""
Handwritten Character Recognition (CodeAlpha Machine Learning Internship - Task 3)

Trains a Convolutional Neural Network (CNN) on the MNIST dataset of
handwritten digits (0-9), evaluates it on the held-out test set, and saves:
  - results/metrics.json            (test metrics + per-class scores)
  - results/training_curves.png/.svg (accuracy / loss per epoch)
  - results/confusion_matrix.png
  - results/sample_predictions.png  (true vs predicted labels)
  - model/handwritten_cnn.keras     (trained model, used by predict.py)

Run:
    python main.py
"""

import os

# Keras 3 needs a backend. JAX is used here because it runs well on CPU
# without a full TensorFlow install. This must be set before importing keras.
os.environ.setdefault("KERAS_BACKEND", "jax")

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import keras
from keras import layers, models
from keras.datasets import mnist

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
EPOCHS = 5
BATCH_SIZE = 128
NUM_CLASSES = 10
IMAGE_SIZE = 28

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "handwritten_cnn.keras"


def load_and_preprocess():
    """Load MNIST and prepare images/labels for the CNN.

    - Pixel values are normalised from 0-255 to 0.0-1.0.
    - Images are reshaped to (28, 28, 1): height, width, 1 grayscale channel.
    - Labels stay as integers (0-9); sparse categorical cross-entropy
      handles them directly, so no one-hot encoding is needed.
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
    x_test = x_test.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)

    return (x_train, y_train), (x_test, y_test)


def build_model():
    """Build the CNN.

    Two convolution blocks learn stroke/edge features; max-pooling shrinks
    the feature maps; dropout reduces overfitting; a dense layer classifies.
    """
    model = models.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
            layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="handwritten_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_figure(fig, path):
    """Save a plot as PNG (for viewing) and SVG (text format, GitHub-friendly)."""
    fig.savefig(path, dpi=150)
    fig.savefig(Path(path).with_suffix(".svg"))


def save_training_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], marker="o", label="Training")
    axes[0].plot(history.history["val_accuracy"], marker="o", label="Validation")
    axes[0].set_title("Accuracy per epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"], marker="o", label="Training")
    axes[1].plot(history.history["val_loss"], marker="o", label="Validation")
    axes[1].set_title("Loss per epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (MNIST test set)")

    threshold = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)
    return cm


def save_sample_predictions(x_test, y_test, y_pred, path, n=15):
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(x_test), size=n, replace=False)

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(x_test[idx].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray")
        correct = y_pred[idx] == y_test[idx]
        ax.set_title(
            f"True: {y_test[idx]}  Pred: {y_pred[idx]}",
            color="green" if correct else "red",
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle("Sample predictions on the MNIST test set", fontsize=13)
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def main():
    start = time.time()
    keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_and_preprocess()
    print(f"Training images: {x_train.shape}, test images: {x_test.shape}")

    model = build_model()
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=[str(d) for d in range(NUM_CLASSES)],
        output_dict=True,
        zero_division=0,
    )
    print(classification_report(y_test, y_pred, digits=4))
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.4%}")

    save_training_curves(history, RESULTS_DIR / "training_curves.png")
    cm = save_confusion_matrix(y_test, y_pred, RESULTS_DIR / "confusion_matrix.png")
    save_sample_predictions(
        x_test, y_test, y_pred, RESULTS_DIR / "sample_predictions.png"
    )

    model.save(MODEL_PATH)

    metrics = {
        "dataset": "MNIST handwritten digits",
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "model_parameters": int(model.count_params()),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1_score": float(report["macro avg"]["f1-score"]),
        "weighted_f1_score": float(report["weighted avg"]["f1-score"]),
        "per_class": {
            digit: {
                "precision": float(report[digit]["precision"]),
                "recall": float(report[digit]["recall"]),
                "f1_score": float(report[digit]["f1-score"]),
                "support": int(report[digit]["support"]),
            }
            for digit in (str(d) for d in range(NUM_CLASSES))
        },
        "confusion_matrix": cm.tolist(),
        "training_history": {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        },
        "runtime_seconds": round(time.time() - start, 2),
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved metrics and plots to {RESULTS_DIR}")
    print(f"Saved trained model to {MODEL_PATH}")
    print(f"Total runtime: {metrics['runtime_seconds']} seconds")


if __name__ == "__main__":
    main()
