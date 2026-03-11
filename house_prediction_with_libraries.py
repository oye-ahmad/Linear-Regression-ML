import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("housing.csv")
print("First 5 rows of the dataset:")
print(data.head())

# Select independent (X) and dependent (y) variables
X = data[['size']]          # Independent variable: house size (sq ft or marlas)
y = data['price']            # Dependent variable: price

# Check for missing values
print("\nMissing values in the dataset:")
print(data.isnull().sum())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Model parameters
print("Slope (β1):", model.coef_)
print("Intercept (β0):", model.intercept_)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nModel Evaluation Metrics:")
print("Mean Squared Error (MSE):", mse)
print("R-squared (R²):", r2)

# Scatter plot with regression line
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', label='Regression Line')
plt.xlabel("House Size")
plt.ylabel("Price")
plt.title("Linear Regression: Size vs Price")
plt.legend()
plt.show()