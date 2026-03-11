import random

# Dataset for 5 houses
sizes = [5, 6, 7, 8, 9]  # house sizes in marlas
prices = []

base_price = 50000       # price for 5 marla
price_per_marla = 10000  # increase per marla

# Generate prices
for size in sizes:
    price = base_price + (size - 5) * price_per_marla
    prices.append(price)

# Print dataset
print("House Sizes (Marla) and Prices:")
for s, p in zip(sizes, prices):
    print(f"Size: {s} marla → Price: {p}")


# Initialize parameters
b0 = 0
b1 = 0

learning_rate = 0.000001
epochs = 1000
n = len(sizes)

# Training using Gradient Descent
for epoch in range(epochs):
    
    sum_error_b0 = 0
    sum_error_b1 = 0
    
    for i in range(n):
        y_pred = b0 + b1 * sizes[i]
        error = prices[i] - y_pred
        
        sum_error_b0 += error
        sum_error_b1 += sizes[i] * error
    
    db0 = (-2/n) * sum_error_b0
    db1 = (-2/n) * sum_error_b1
    
    # Update parameters
    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

print("\nFinal Model:")
print("Intercept (b0):", round(b0, 2))
print("Slope (b1):", round(b1, 2))

# Predict for a new value
new_x = 7
predicted_value = b0 + b1 * new_x

print("\nPrediction for x =", new_x, "is:", round(predicted_value, 2))
