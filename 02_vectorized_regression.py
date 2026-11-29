import numpy as np

X = np.array([
    [1., 2.],
    [2., 1.],
    [3., 4.],
    [4., 3.],
    [5., 6.]
])

y = np.array([9., 8., 19., 18., 29.])

w = np.zeros(2)
b = 0.0

learning_rate = 0.01
epochs = 5000


def forward(X, w, b):
    return np.dot(X, w) + b


def mse(X, y, w, b):
    return np.mean((forward(X, w, b) - y) ** 2)


def gradients(X, y, w, b):
    N = len(y)
    error = forward(X, w, b) - y
    dw = (2/N) * np.dot(X.T, error)
    db = (2/N) * np.sum(error)
    return dw, db


def train(X, y, w, b, lr, epochs):
    for _ in range(epochs):
        dw, db = gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db
    return w, b
def predict(X, w, b):
    return forward(X, w, b)
def main():
    w_trained, b_trained = train(X, y, w, b, learning_rate, epochs)

    print(f"Trained weights: w = {w_trained}, b = {b_trained}")

    predictions = predict(X, w_trained, b_trained)
    print(f"Predictions: {predictions}")

    print(f"Final MSE: {mse(X, y, w_trained, b_trained)}")
if __name__ == "__main__":
    main()
