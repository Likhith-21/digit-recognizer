# MNIST Handwritten Digit Recognizer

An interactive handwritten digit recognition project built with TensorFlow and Keras. The project combines a fully connected neural network with a Python Turtle drawing interface, allowing users to draw a digit and classify it using a trained MNIST model.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![MNIST](https://img.shields.io/badge/Dataset-MNIST-555555)
![Test accuracy](https://img.shields.io/badge/MNIST%20test%20accuracy-97.32%25-238636)
![Status](https://img.shields.io/badge/Status-Under%20Development-blue)

## Overview

This project explores the full machine learning workflow, from data preprocessing and model training to interactive inference in a desktop application. The initial model is a multilayer perceptron (MLP), which will serve as a baseline for future improvements.

The repository is developed incrementally to document feature additions, experiments and improvements through meaningful Git commits.

## Features

- MNIST data loading, normalisation and neural network training.
- Model evaluation using a held-out test dataset.
- Interactive handwritten input using Python Turtle.
- Image preprocessing using Pillow and NumPy: cropping, resizing, centring and normalisation.
- Digit prediction with a softmax confidence score.
- Planned Tkinter integration for displaying results directly in the application window.

## Dataset

The MNIST dataset contains 70,000 labelled grayscale images of handwritten digits (0–9), each measuring 28 × 28 pixels. It is loaded through `tensorflow.keras.datasets.mnist`.

| Split | Images |
| --- | ---: |
| Training subset | 48,000 |
| Validation subset | 12,000 |
| Test set | 10,000 |

Pixel intensities are scaled from 0–255 to 0–1. The original integer class labels are retained for sparse categorical cross-entropy.

## Model Architecture

| Layer | Output size | Activation |
| --- | ---: | --- |
| Input | 28 × 28 | — |
| Flatten | 784 | — |
| Dense | 256 | ReLU |
| Dense | 128 | ReLU |
| Dense | 64 | ReLU |
| Dense (output) | 10 | Softmax |

**Training configuration:** Adam optimiser, sparse categorical cross-entropy loss, 10 epochs, batch size 32 and a 20% validation split.

## Model Performance

The following results are from the initial trained model, as recorded in the training notebook.

| Metric | Result |
| --- | ---: |
| Test accuracy | **97.32%** |
| Test loss | 0.1123 |
| Final training accuracy | 99.41% |
| Final validation accuracy | 97.26% |
| Best validation accuracy (epoch 7) | 97.78% |

The training–validation gap suggests some overfitting. Future experiments will investigate regularisation and early stopping. Test accuracy is measured on MNIST images; it does not establish equivalent accuracy on handwritten input from the drawing interface. Softmax confidence is a model score, not a guarantee that a prediction is correct.

## How It Works

```mermaid
flowchart TD
    A[User draws a digit in Turtle] --> B[Pillow records drawing]
    B --> C[Crop to bounding box]
    C --> D[Fit within 20 x 20 pixels]
    D --> E[Centre on 28 x 28 image]
    E --> F[Normalise and convert to NumPy array]
    F --> G[Trained Keras model]
    G --> H[Predicted digit and confidence score]
```

The drawing is captured on a black grayscale canvas with white strokes. Cropping removes excess background, and resizing preserves the digit's proportions. The resulting image is centred on a 28 × 28 canvas and converted to a floating-point array of shape `(1, 28, 28)` before inference.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.12 | Application development |
| TensorFlow / Keras | Model training and inference |
| NumPy | Numerical and image array operations |
| Pillow | Image processing |
| Turtle / Tkinter | Desktop drawing interface and planned GUI expansion |
| Matplotlib | Training performance visualisation |
| Jupyter | Model development and experimentation |

## Getting Started

### Prerequisites

- Python 3.12 (the development environment used for the training notebook).
- A Python installation with working Tkinter/Tk support.
- Git (if cloning the repository).

### Installation

Clone this repository using its GitHub HTTPS URL, then enter the cloned project directory. Create and activate a dedicated environment:

```bash
conda create -n mnist-env python=3.12 pip tk
conda activate mnist-env
python -m pip install -r requirements.txt
```

The requirements file records the package versions used during development. Availability of these exact versions may vary by operating system and processor architecture.

Verify graphical support:

```bash
python -m tkinter
```

### Train or Load the Model

If `mnist_model.keras` is not already available in the project directory, open the training notebook in Jupyter, run the training cells, and save the model from the notebook:

```python
model.save("mnist_model.keras")
```

Use the pinned dependencies in `requirements.txt` rather than upgrading packages automatically inside the notebook.

### Run the Application

From the project directory, with the environment activated and the trained model available, run:

```bash
python digit_recognizer.py
```

| Control | Action |
| --- | --- |
| Click and drag | Draw a digit |
| `P` | Predict the digit |
| `C` | Clear the drawing canvas |
| `Esc` | Close the application |

The initial Turtle interface is designed to print the predicted digit and confidence in the terminal. Displaying these results in the graphical window is the next development milestone.

## Project Structure

```text
mnist-digit-recognizer/
├── Mnist_neural_network.ipynb  # Model training and evaluation
├── digit_recognizer.py         # Drawing interface and inference
├── mnist_model.keras           # Saved trained model (or generated locally)
├── requirements.txt            # Versioned Python dependencies
├── .gitignore                  # Files excluded from version control
└── README.md                   # Project documentation
```

## Development Roadmap

- [x] Build and evaluate a baseline MLP on MNIST.
- [ ] Complete and verify the standalone drawing-to-prediction workflow.
- [ ] Embed the Turtle drawing canvas in a Tkinter window.
- [ ] Display predicted digits and confidence scores in the GUI.
- [ ] Add a probability distribution chart for all ten classes.
- [ ] Improve preprocessing and evaluate custom handwritten inputs.
- [ ] Add regularisation and early stopping.
- [ ] Train a convolutional neural network (CNN) and compare it against the MLP baseline.
- [ ] Add tests and explore web deployment.

## Acknowledgements

This project uses the MNIST dataset introduced by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, and the open-source TensorFlow, Keras, Pillow and Python ecosystems.
