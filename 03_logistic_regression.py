import numpy as np

X = np.array([
    [-3.,  1.],
    [-2., -1.],
    [-1.,  1.],
    [ 1., -1.],
    [ 2.,  1.],
    [ 3., -1.]
])

y = np.array([0., 0., 0., 1., 1., 1.])


learning_rate = 0.1
epochs = 100000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(X, w, b):
    z = np.dot(X, w) + b
    return sigmoid(z)

def loss(X, y, w, b):
    z = X @ w + b
    return np.mean(np.logaddexp(0, z) - y * z)

def gradients(X, y, w, b):
    p = forward(X, w, b)
    dw = np.dot(X.T, (p - y)) / len(y)
    db = np.mean(p - y)
    return dw, db


def train(X, y, w, b, lr, epochs):
    for _ in range(epochs):
        dw, db = gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db
    return w, b


def predict(X, w, b):
    return (forward(X, w, b) >= 0.5).astype(int)

def numerical_gradients(X, y, w, b, eps=1e-5):
    dw = np.zeros_like(w)
    db = 0.0

    for i in range(len(w)):
        w_plus = np.copy(w)
        w_minus = np.copy(w)
        w_plus[i] += eps
        w_minus[i] -= eps
        loss_plus = loss(X, y, w_plus, b)
        loss_minus = loss(X, y, w_minus, b)
        dw[i] = (loss_plus - loss_minus) / (2 * eps)

    b_plus = b + eps
    b_minus = b - eps
    loss_plus_b = loss(X, y, w, b_plus)
    loss_minus_b = loss(X, y, w, b_minus)
    db = (loss_plus_b - loss_minus_b) / (2 * eps)

    return dw, db
def main():
    w = np.zeros(X.shape[1])
    b = 0.0

    w, b = train(X, y, w, b, learning_rate, epochs)

    print("Trained weights:", w)
    print("Trained bias:", b)

    predictions = predict(X, w, b)
    print("Predictions:", predictions)
    print("True labels:", y)
    print("Accuracy:", np.mean(predictions == y))
    print("Final loss:", loss(X, y, w, b))

    dw, db = gradients(X, y, w, b)
    dw_num, db_num = numerical_gradients(X, y, w, b)

    print("Analytical gradients:", dw, db)
    print("Numerical gradients:", dw_num, db_num)

    print("Weight error:", np.linalg.norm(dw - dw_num))
    print("Bias error:", abs(db - db_num))

    assert np.allclose(dw, dw_num, atol=1e-7)
    assert np.isclose(db, db_num, atol=1e-7)

    print("Gradient checking: PASSED")


if __name__ == "__main__":
    main()