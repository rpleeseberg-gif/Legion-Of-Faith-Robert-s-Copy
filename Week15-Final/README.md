# Movie Rating Prediction Using Backpropagation

## Project Overview

This project implements a neural network from scratch using only NumPy and pandas. The goal is to predict movie ratings using the following inputs:

- Genre information (19 one-hot encoded inputs)
- Budget
- Revenue
- Runtime
- Release Year

The network uses a single hidden layer and learns through backpropagation and gradient descent. No machine learning libraries such as TensorFlow, PyTorch, or scikit-learn were used for model training.

---

## Network Architecture

Input Layer (23 Inputs)

↓

Hidden Layer (12 Neurons)

↓

Output Layer (1 Prediction)

The output represents a normalized movie rating that is converted back to the original 0–10 rating scale for reporting.

---

## Required Libraries

Install the required library before running the program:

```bash
pip install numpy pandas
```

---

## Dataset Location

The program expects the dataset to be located at:

```text
Week15-Final/Knight's Quest Data.csv
```

Ensure the CSV file is present before running the script.

---

## How To Run

From the project directory, run:

```bash
python Week15-Final/final.py
```

The program will automatically:

1. Load and clean the dataset.
2. Encode movie genres.
3. Normalize numerical data.
4. Split data into training and testing sets.
5. Build the neural network.
6. Execute forward propagation.
7. Execute backpropagation.
8. Train the network for 20 epochs.
9. Evaluate performance on the testing set.
10. Display prediction examples and performance statistics.

---

## Output

The program prints:

- Dataset cleaning statistics
- Network structure verification
- Initial prediction results
- Backpropagation verification data
- Weight update verification data
- Training results by epoch
- Examples of predictions from training batches
- Testing results
- Testing MAE (Mean Absolute Error)
- Testing Accuracy

---

## Notes

- Random seeds are fixed for reproducibility.
- Ratings are normalized to the 0–1 range during training and converted back to the 0–10 range when displayed.
- The model is intended as an educational implementation of the backpropagation algorithm and focuses on demonstrating how neural networks learn rather than maximizing prediction accuracy.
- Prediction quality is limited by the available dataset features. Movie ratings are estimated using genres, budget, revenue, runtime, and release year only.
- batch size is bloated on purpose in order to not lose the actual growth in training. 

---

## Author

Robert Leeseberg

COMP-3200 Deep Learning

Harding University