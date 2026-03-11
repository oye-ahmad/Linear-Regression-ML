import math

# Training data
x = [1, 2, 3, 4, 5]
y = [50, 55, 65, 70, 80]

# Initialize parameters
b0 = 0
b1 = 0

learning_rate = 0.01
epochs = 1000
n = len(x)

# Training using Gradient Descent
for epoch in range(epochs):
    
    sum_error_b0 = 0
    sum_error_b1 = 0
    
    for i in range(n):
        y_pred = b0 + b1 * x[i]
        error = y[i] - y_pred
        
        sum_error_b0 += error
        sum_error_b1 += x[i] * error
    
    db0 = (-2/n) * sum_error_b0
    db1 = (-2/n) * sum_error_b1
    
    # Update parameters
    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

print("\nFinal Model:")
print("Intercept (b0):", round(b0, 2))
print("Slope (b1):", round(b1, 2))



# Predict for a new value
new_x = 4
predicted_value = b0 + b1 * new_x

print("\nPrediction for x =", new_x, "is:", round(predicted_value, 2))
