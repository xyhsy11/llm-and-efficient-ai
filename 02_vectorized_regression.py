import numpy as np

X = np.array([
    [1., 2.],
    [2., 1.],
    [3., 4.],
    [4., 3.],
    [5., 6.]
])

y = np.array([9., 8., 19., 18., 29.])

w = np.array([0.7, -0.3])
b = 0.4

learning_rate = 0.05
epochs = 5000


def forward(X, w, b):
    return np.dot(X, w) + b


def mse(X, y, w, b):
    return np.mean((forward(X, w, b) - y) ** 2)


def analytical_gradients(X, y, w, b):
    N = len(y)
    error = forward(X, w, b) - y
    dw = (2/N) * np.dot(X.T, error)
    db = (2/N) * np.sum(error)
    return dw, db


def train(X, y, w, b, lr, epochs):
    w = w.copy()

    for _ in range(epochs):
        dw, db = analytical_gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db

    return w, b


def predict(X, w, b):
    return forward(X, w, b)


def numerical_gradients(X, y, w, b, eps=1e-5):
    dw = np.zeros_like(w)
    db = 0.0

    for i in range(len(w)):
        w_plus = np.copy(w)
        w_minus = np.copy(w)
        w_plus[i] += eps
        w_minus[i] -= eps
        loss_plus = mse(X, y, w_plus, b)
        loss_minus = mse(X, y, w_minus, b)
        dw[i] = (loss_plus - loss_minus) / (2 * eps)

    b_plus = b + eps
    b_minus = b - eps
    loss_plus_b = mse(X, y, w, b_plus)
    loss_minus_b = mse(X, y, w, b_minus)
    db = (loss_plus_b - loss_minus_b) / (2 * eps)

    return dw, db


def main():
    # Part 1: Gradient checking before training
    print("===== Gradient Checking =====")

    w_test = np.array([0.7, -0.3])
    b_test = 0.4

    dw_num, db_num = numerical_gradients(
        X, y, w_test, b_test
    )

    dw_ana, db_ana = analytical_gradients(
        X, y, w_test, b_test
    )

    print(f"Numerical gradients:  dw = {dw_num}, db = {db_num}")
    print(f"Analytical gradients: dw = {dw_ana}, db = {db_ana}")

    weight_error = np.max(np.abs(dw_num - dw_ana))
    bias_error = abs(db_num - db_ana)

    print(f"Weight gradient error: {weight_error}")
    print(f"Bias gradient error:   {bias_error}")

    tolerance = 1e-6

    if weight_error < tolerance and bias_error < tolerance:
        print("Gradient checking: PASSED")
    else:
        print("Gradient checking: FAILED")

    # Part 2: Complete Hessian
    print("\n===== Hessian Analysis =====")

    N = len(y)
    A = np.column_stack((X, np.ones(N)))

    H = (2 / N) * (A.T @ A)

    eigenvalues = np.linalg.eigvalsh(H)
    max_lr = 2 / np.max(eigenvalues)

    print(f"Hessian:\n{H}")
    print(f"Eigenvalues: {eigenvalues}")
    print(f"Maximum stable learning-rate boundary: {max_lr}")

    # Part 3: Learning-rate experiments
    print("\n===== Convergence Experiments =====")

    learning_rates = [0.001, 0.01, 0.03, 0.05]

    for lr in learning_rates:

        # Reset parameters for a fair comparison
        w_init = np.zeros(X.shape[1])
        b_init = 0.0

        w_trained, b_trained = train(
            X, y, w_init, b_init, lr, epochs
        )

        final_loss = mse(X, y, w_trained, b_trained)

        print(f"\nLearning rate: {lr}")
        print(f"Trained weights: {w_trained}")
        print(f"Trained bias: {b_trained}")
        print(f"Predictions: {predict(X, w_trained, b_trained)}")
        print(f"Final MSE: {final_loss}")

        if not np.isfinite(final_loss):
            print("Status: Diverged")
        else:
            print("Status: Finite loss")

        if lr < max_lr:
            print("Theoretical prediction: Stable")
        else:
            print("Theoretical prediction: Unstable")


if __name__ == "__main__":
    main()
