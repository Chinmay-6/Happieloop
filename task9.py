# ==========================================================
# Task 9: Time Series Forecasting using ARIMA
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------
# Step 2: Create Sample Time Series Dataset
# ----------------------------------------------------------

# Monthly sales data
sales_data = [
    120, 135, 148, 160, 170,
    180, 190, 200, 210, 220,
    230, 240, 250, 260, 275,
    290, 300, 315, 330, 340
]

# Create DataFrame
data = pd.DataFrame({
    'Sales': sales_data
})

print("Dataset Loaded Successfully\n")

print(data.head())

# ----------------------------------------------------------
# Step 3: Visualize Time Series Data
# ----------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(data['Sales'])

plt.title("Monthly Sales Data")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 4: Split Dataset
# ----------------------------------------------------------

train_size = int(len(data) * 0.8)

train = data['Sales'][:train_size]

test = data['Sales'][train_size:]

print("\nTraining Data Size:", len(train))
print("Testing Data Size :", len(test))

# ----------------------------------------------------------
# Step 5: Build ARIMA Model
# ----------------------------------------------------------

# ARIMA(p, d, q)
model = ARIMA(
    train,
    order=(1, 1, 1)
)

model_fit = model.fit()

print("\nARIMA Model Trained Successfully")

# ----------------------------------------------------------
# Step 6: Forecast Future Values
# ----------------------------------------------------------

forecast = model_fit.forecast(
    steps=len(test)
)

print("\nForecasted Values:\n")

print(forecast)

# ----------------------------------------------------------
# Step 7: Evaluate Model
# ----------------------------------------------------------

mse = mean_squared_error(
    test,
    forecast
)

print("\nModel Evaluation:\n")

print(f"Mean Squared Error : {mse:.2f}")

# ----------------------------------------------------------
# Step 8: Visualize Forecast
# ----------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    train.index,
    train,
    label='Training Data'
)

plt.plot(
    test.index,
    test,
    label='Actual Data'
)

plt.plot(
    test.index,
    forecast,
    label='Forecast Data'
)

plt.title("ARIMA Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 9: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements Time Series Forecasting")
print("using the ARIMA model.")

print("\nSteps Performed:")
print("1. Created time series dataset")
print("2. Visualized sales data")
print("3. Split dataset into training and testing")
print("4. Built ARIMA model")
print("5. Forecasted future values")
print("6. Evaluated model using MSE")
print("7. Visualized forecast results")

print("\nObservation:")
print("The ARIMA model successfully predicted")
print("future sales values.")