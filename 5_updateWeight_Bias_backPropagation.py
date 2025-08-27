# Write a python program to update weight and bias in Back propagation.

import numpy as np

# Sample input and target output
X = np.array([[1], [2], [3]])       # Inputs
y = np.array([[2], [4], [6]])       # Targets (y = 2x)

# Initialize weight and bias
W = np.random.randn(1, 1)
b = np.random.randn(1)

# Learning rate
lr = 0.01

# Training loop
for epoch in range(100):
    # Forward pass: prediction
    y_pred = X.dot(W) + b

    # Compute loss (Mean Squared Error)
    loss = np.mean((y_pred - y) ** 2)

    # Backward pass: compute gradients
    dW = 2 * np.mean((y_pred - y) * X)
    db = 2 * np.mean(y_pred - y)

    # Update weight and bias
    W -= lr * dW
    b -= lr * db

    # Print progress every 10 epochs
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}, W = {W.flatten()[0]:.4f}, b = {b[0]:.4f}")