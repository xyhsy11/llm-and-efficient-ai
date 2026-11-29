import numpy as np

x = np.array([1., 2., 3., 4., 5.])
y = np.array([5., 8., 11., 14., 17.])

w = 0.0
b = 0.0
learning_rate = 0.055
epochs = 1000


def calculate(x, w, b, y):
    return w * x + b - y


def MSE(x, w, b, y):
    return np.mean(calculate(x, w, b, y) ** 2)


def gradients(x, w, b, y):
    N = len(x)
    error = calculate(x, w, b, y)
    dw = (2/N) * np.dot(error, x)
    db = (2/N) * np.sum(error)
    return dw, db


def train(x, w, b, y, learning_rate, epochs):
    for epoch in range(epochs):
        dw, db = gradients(x, w, b, y)
        w -= learning_rate * dw
        b -= learning_rate * db
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: MSE = {MSE(x, w, b, y)}")
    return w, b


def predict(x, w, b):
    return w * x + b


def main():
    w_trained, b_trained = train(x, w, b, y, learning_rate, epochs)

    print(f"Trained weights: w = {w_trained}, b = {b_trained}")

    predictions = predict(x, w_trained, b_trained)
    print(f"Predictions: {predictions}")

    print(f"Final MSE: {MSE(x, w_trained, b_trained, y)}")


if __name__ == "__main__":
    main()
