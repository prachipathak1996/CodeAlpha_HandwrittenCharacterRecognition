# Video Explanation Script (60–90 seconds)

Record your screen (and your face in a corner if you like). Speak slowly and
naturally — you do not need to read this word for word.

## What to show on screen, in order
1. The GitHub repository page (repo name visible).
2. `main.py` — scroll slowly through the model-building part.
3. `results/sample_predictions.png` and `results/confusion_matrix.png`.
4. The terminal output / `results/metrics.json` showing the test accuracy.

## Script

"Hi everyone, I'm Prachi, and this is my Handwritten Character Recognition
project for my Machine Learning internship at CodeAlpha.

The goal of this project is simple: teach a computer to read a handwritten
digit and tell us which number it is, from 0 to 9.

For this, I used the MNIST dataset, which has 60,000 handwritten digit
images for training and 10,000 separate images for testing. Each image is
28 by 28 pixels. First, I normalised the pixel values and reshaped the
images so the model could process them.

Then I built a Convolutional Neural Network, or CNN, using Keras. The
convolution layers learn patterns like edges and curves in the strokes,
max-pooling reduces the image size, dropout helps prevent overfitting,
and finally a dense layer with softmax gives the probability for each digit.

I trained the model for 5 epochs and then tested it on images it had never
seen before. It achieved a test accuracy of 99.11 percent, which
means it recognised almost every digit correctly. You can see the sample
predictions and the confusion matrix here.

The complete code, results, and graphs are available in my GitHub
repository, linked in the post below. Thank you to CodeAlpha for this
learning opportunity."
