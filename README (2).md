# CodeAlpha_HandwrittenRecognition

Task 3 of the CodeAlpha Machine Learning Internship: recognising handwritten digits.

## What it does
Trains a Convolutional Neural Network (2 conv layers + dense layers) on the MNIST dataset
(60,000 training and 10,000 test images) to classify digits 0-9.

## Run
```
pip install tensorflow scikit-learn matplotlib numpy
python handwritten_recognition.py
```

## Output
Test accuracy (around 99%), classification report, training curves, sample predictions and the saved model `mnist_cnn.keras`.

## Tech
Python, TensorFlow/Keras, scikit-learn, matplotlib
