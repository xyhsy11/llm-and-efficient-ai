import numpy as np

X = np.array([
    [-3.,  1.],
    [-2., -1.],
    [-1.,  1.],
    [1., -1.],
    [2.,  1.],
    [3., -1.]
])

y = np.array([0., 0., 0., 1., 1., 1.])
z = np.array([-1000., 0., 1000.])
X_test = np.array([
    [-1.5, 0.],
    [1.5, 0.]
])

y_test = np.array([0., 1.])
y_wrong = np.array([1., 0., 0.])
y_correct = np.array([0., 1., 1.])


learning_rate = 0.1
epochs = 1000


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def forward(X, w, b):
    z = np.dot(X, w) + b
    return sigmoid(z)


def loss_from_logits(z, y):
    return np.mean(np.logaddexp(0, z) - y * z)


def loss(X, y, w, b):
    z = X @ w + b
    return loss_from_logits(z, y)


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


def test_extreme_values():
    z = np.array([-1000., 0., 1000.])

    y_wrong = np.array([1., 0., 0.])
    y_correct = np.array([0., 1., 1.])

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore"
    ):
        # Test 1: Stable sigmoid
        p = sigmoid(z)

        print("Sigmoid output:", p)

        assert np.all(np.isfinite(p))
        assert np.allclose(p, [0., 0.5, 1.])

        print("Sigmoid stability: PASSED")

        # Test 2: Stable BCE loss
        wrong_loss = loss_from_logits(z, y_wrong)
        correct_loss = loss_from_logits(z, y_correct)

        print("Wrong prediction loss:", wrong_loss)
        print("Correct prediction loss:", correct_loss)

        assert np.isfinite(wrong_loss)
        assert np.isfinite(correct_loss)

        assert np.isclose(wrong_loss, (2000 + np.log(2)) / 3)
        assert np.isclose(correct_loss, np.log(2) / 3)

        assert wrong_loss > correct_loss

        print("BCE stability: PASSED")

def test_precision():
    print("\n===== Numerical Precision Experiment =====")

    for dtype in [np.float32, np.float64]:

        logits = np.array(
            [0, 10, 20, 40, 100, 1000],
            dtype=dtype
        )

        y = np.zeros_like(logits)
        one = np.ones_like(logits)

        with np.errstate(
            over="ignore",
            divide="ignore",
            invalid="ignore",
            under="ignore"
        ):
            # Naive sigmoid
            p = one / (one + np.exp(-logits))

            # Naive BCE (without clipping)
            naive = -(
                y * np.log(p)
                + (one - y) * np.log(one - p)
            )

            # Stable BCE
            stable = np.logaddexp(
                np.zeros_like(logits), logits
            ) - y * logits

        print("\nPrecision:", dtype.__name__)

        print("Logit\tProbability\tNaive BCE\tStable BCE")

        for z, prob, n, s in zip(logits, p, naive, stable):
            print(f"{z:.0f}\t{prob:.10f}\t{n:.8f}\t{s:.8f}")

        # Find first nonfinite result
        failed = logits[~np.isfinite(naive)]

        if len(failed) > 0:
            print("First failed logit:", failed[0])

        assert np.all(np.isfinite(stable))
        print("Stable BCE: PASSED")
def main():
    # Test C: Training
    print("\n===== Training Test =====")

    w_test = np.zeros(X.shape[1])
    b_test = 0.0

    # Initial loss
    initial_loss = loss(X, y, w_test, b_test)
    print("Initial loss:", initial_loss)

    # Train model
    w, b = train(X, y, w_test, b_test,
                 learning_rate, epochs)

    print("Trained weights:", w)
    print("Trained bias:", b)

    # Training performance
    predictions = predict(X, w, b)
    accuracy = np.mean(predictions == y)
    final_loss = loss(X, y, w, b)

    print("Predictions:", predictions)
    print("True labels:", y)
    print("Training accuracy:", accuracy)
    print("Final loss:", final_loss)

    # Held-out samples
    test_probabilities = forward(X_test, w, b)
    test_predictions = predict(X_test, w, b)

    print("\n===== Held-out Test =====")
    print("Test probabilities:", test_probabilities)
    print("Test predictions:", test_predictions)
    print("True test labels:", y_test)

    # Gradient checking
    dw, db = gradients(X, y, w, b)
    dw_num, db_num = numerical_gradients(X, y, w, b)

    weight_error = np.linalg.norm(dw - dw_num)
    bias_error = abs(db - db_num)

    print("\n===== Gradient Checking =====")
    print("Analytical gradients:", dw, db)
    print("Numerical gradients:", dw_num, db_num)
    print("Weight error:", weight_error)
    print("Bias error:", bias_error)

    # Mandatory checks
    assert np.isclose(initial_loss, np.log(2), atol=1e-6)
    assert final_loss < 0.12
    assert accuracy == 1.0
    assert weight_error < 1e-6
    assert bias_error < 1e-6

    print("Gradient checking: PASSED")
    print("Training test: PASSED")


if __name__ == "__main__":
    test_extreme_values()
    main()
    test_precision()