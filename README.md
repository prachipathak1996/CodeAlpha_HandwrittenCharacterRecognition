# Handwritten Character Recognition

**CodeAlpha Machine Learning Internship — Task 3**

A Convolutional Neural Network (CNN) that recognises handwritten digits
(0–9) from images, built with Keras.

## Objective

Identify handwritten characters/alphabets using image processing and deep
learning. This project recognises handwritten **digits** using the MNIST
dataset and a CNN, which can later be extended to letters (EMNIST) or full
words with sequence models such as CRNN.

## Dataset

- **MNIST** handwritten digits, downloaded automatically by Keras
  (`keras.datasets.mnist`).
- 60,000 training images and 10,000 test images.
- Each image is 28×28 grayscale pixels with a label from 0 to 9.

## Approach

1. **Preprocessing** — pixel values normalised from 0–255 to 0.0–1.0 and
   images reshaped to `(28, 28, 1)`. Labels are kept as integers and used
   with sparse categorical cross-entropy.
2. **Model (CNN)** — 225,034 trainable parameters:
   - `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Flatten` → `Dense(128, ReLU)` → `Dropout(0.5)`
   - `Dense(10, Softmax)` output (probability for each digit)
3. **Training** — Adam optimiser, sparse categorical cross-entropy loss,
   5 epochs, batch size 128, 10% of the training data held out for
   validation, random seed fixed at 42.
4. **Evaluation** — accuracy/loss on the 10,000-image test set, plus
   per-class precision, recall and F1-score and a confusion matrix.

Keras 3 runs here on the **JAX** backend (set in code via
`KERAS_BACKEND=jax`), which works well on CPU without a full TensorFlow
installation.

## Results (verified run)

| Metric | Value |
|---|---|
| Test accuracy | **99.11%** |
| Test loss | 0.0251 |
| Macro precision | 0.9910 |
| Macro recall | 0.9910 |
| Macro F1-score | 0.9910 |
| Weighted F1-score | 0.9911 |
| Training time | ~4 min 46 s on CPU (5 epochs) |

Per-class results on the test set:

| Digit | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 | 0.9869 | 0.9959 | 0.9914 | 980 |
| 1 | 0.9947 | 0.9956 | 0.9952 | 1135 |
| 2 | 0.9855 | 0.9903 | 0.9879 | 1032 |
| 3 | 0.9921 | 0.9901 | 0.9911 | 1010 |
| 4 | 0.9959 | 0.9949 | 0.9954 | 982 |
| 5 | 0.9833 | 0.9899 | 0.9866 | 892 |
| 6 | 0.9958 | 0.9875 | 0.9916 | 958 |
| 7 | 0.9951 | 0.9874 | 0.9912 | 1028 |
| 8 | 0.9908 | 0.9918 | 0.9913 | 974 |
| 9 | 0.9901 | 0.9871 | 0.9886 | 1009 |

Only 89 of the 10,000 test digits were misclassified. Full numbers are in
[`results/metrics.json`](results/metrics.json).

![Sample predictions](results/sample_predictions.svg)

![Confusion matrix](results/confusion_matrix.svg)

![Training curves](results/training_curves.svg)

## How to run

```bash
pip install -r requirements.txt
python main.py
```

`main.py` downloads MNIST on first run, trains the CNN, evaluates it, and
saves all outputs listed below. Training takes about 5 minutes on a CPU.

To predict a single digit image with the trained model:

```bash
python predict.py path/to/digit.png
# Predicted digit: 7 (confidence: 100.00%)
```

`predict.py` converts the image to grayscale, resizes it to 28×28,
normalises it, and inverts it automatically if it has a light background
(like pen on paper).

## Requirements

See [`requirements.txt`](requirements.txt): `keras>=3.0`, `jax`, `numpy`,
`matplotlib`, `scikit-learn`, `Pillow`.

## Output files

| File | Description |
|---|---|
| `main.py` | Training + evaluation script (run this) |
| `predict.py` | Predict one digit image with the trained model |
| `results/metrics.json` | Test metrics, per-class scores, confusion matrix, training history |
| `results/training_curves.png` / `.svg` | Accuracy and loss per epoch |
| `results/confusion_matrix.png` / `.svg` | Confusion matrix on the test set |
| `results/sample_predictions.png` / `.svg` | Sample test digits with true vs predicted labels |
| `model/handwritten_cnn.keras` | Trained model (~2.7 MB; regenerate any time with `python main.py`) |
| `VIDEO_SCRIPT.md` | Script for the LinkedIn video explanation |
| `LINKEDIN_POST.md` | Draft LinkedIn post |

## Future improvements

- Train on EMNIST to recognise handwritten letters as well as digits.
- Add data augmentation (small rotations/shifts) to improve robustness.
- Extend to full word recognition with a CRNN sequence model.
