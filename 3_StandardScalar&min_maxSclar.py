# Write a Python program to implement Standard Scalar and Min-max Scalar.

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Sample data: 2D array with 5 samples and 2 features
data = np.array([
    [10, 200],
    [15, 300],
    [20, 400],
    [25, 500],
    [30, 600]
])

# Standard Scaler: scales data to have mean=0 and std=1
standard_scaler = StandardScaler()
standard_scaled = standard_scaler.fit_transform(data)

# Min-Max Scaler: scales data to range [0, 1]
minmax_scaler = MinMaxScaler()
minmax_scaled = minmax_scaler.fit_transform(data)

# Display results
print("Original Data:\n", data)
print("\nStandard Scaled Data:\n", standard_scaled)
print("\nMin-Max Scaled Data:\n", minmax_scaled)