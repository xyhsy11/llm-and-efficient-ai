
import numpy as np

# ==========================================
# Dataset
# ==========================================

X = np.array([
    [-3.,  1.],
    [-2., -1.],
    [-1.,  1.],
    [ 1., -1.],
    [ 2.,  1.],
    [ 3., -1.]
])

y = np.array([0., 0., 0., 1., 1., 1.])

X_test = np.array([
    [-1.5, 0.],
    [ 1.5, 0.]
])

y_test = np.array([0., 1.])

learning_rate = 0.1
epochs = 1000


# ==========================================
# Model
# ==========================================

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def forward(X, w, b):
    z = X @ w + b
    return sigmoid(z)


# ==========================================
# Numerically stable signed-margin BCE
# ==========================================

def loss_from_logits(z, y):
    # Signed classification margin
    m = (2 * y - 1) * z

    # Return individual losses
    return np.logaddexp(np.zeros_like(z), -m)


def loss(X, y, w, b):
    z = X @ w + b

    # Batch-average loss
    return np.mean(loss_from_logits(z, y))


# ==========================================
# Analytical gradients
# ==========================================

def gradients(X, y, w, b):
    p = forward(X, w, b)

    dw = X.T @ (p - y) / len(y)
    db = np.mean(p - y)

    return dw, db


# ==========================================
# Training and prediction
# ==========================================

def train(X, y, w, b, lr, epochs):
    w = w.copy()

    for _ in range(epochs):
        dw, db = gradients(X, y, w, b)

        w -= lr * dw
        b -= lr * db

    return w, b


def predict(X, w, b):
    return (forward(X, w, b) >= 0.5).astype(int)


# ==========================================
# Numerical gradients
# ==========================================

def numerical_gradients(X, y, w, b, eps=1e-5):
    dw = np.zeros_like(w)

    for i in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()

        w_plus[i] += eps
        w_minus[i] -= eps

        loss_plus = loss(X, y, w_plus, b)
        loss_minus = loss(X, y, w_minus, b)

        dw[i] = (loss_plus - loss_minus) / (2 * eps)

    loss_plus_b = loss(X, y, w, b + eps)
    loss_minus_b = loss(X, y, w, b - eps)

    db = (loss_plus_b - loss_minus_b) / (2 * eps)

    return dw, db


# ==========================================
# Test 1: Extreme numerical values
# ==========================================

def test_extreme_values():
    print("\n===== Extreme-Value Test =====")

    z = np.array([-1000., 0., 1000.])

    y_wrong = np.array([1., 0., 0.])
    y_correct = np.array([0., 1., 1.])

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore"
    ):
        p = sigmoid(z)

        wrong_loss = loss_from_logits(z, y_wrong)
        correct_loss = loss_from_logits(z, y_correct)

        print("Sigmoid:", p)
        print("Wrong prediction losses:", wrong_loss)
        print("Correct prediction losses:", correct_loss)

        assert np.all(np.isfinite(p))
        assert np.all(np.isfinite(wrong_loss))
        assert np.all(np.isfinite(correct_loss))

        np.testing.assert_allclose(
            p,
            [0., 0.5, 1.],
            rtol=0,
            atol=1e-12
        )

        np.testing.assert_allclose(
            wrong_loss,
            [1000., np.log(2), 1000.],
            rtol=0,
            atol=1e-12
        )

        np.testing.assert_allclose(
            correct_loss,
            [0., np.log(2), 0.],
            rtol=0,
            atol=1e-12
        )

    print("Extreme-value test: PASSED")


# ==========================================
# Test 2: Gradient checking
# ==========================================

def test_gradient_check():
    print("\n===== Gradient Checking =====")

    # Check gradients BEFORE training
    w_check = np.array([0.7, -0.3])
    b_check = 0.4

    dw, db = gradients(X, y, w_check, b_check)

    dw_num, db_num = numerical_gradients(
        X, y, w_check, b_check
    )

    weight_error = np.max(np.abs(dw - dw_num))
    bias_error = abs(db - db_num)

    print("Analytical gradients:", dw, db)
    print("Numerical gradients:", dw_num, db_num)

    print("Weight error:", weight_error)
    print("Bias error:", bias_error)

    assert weight_error < 1e-6
    assert bias_error < 1e-6

    print("Gradient checking: PASSED")


# ==========================================
# Test 3: Training and held-out evaluation
# ==========================================

def test_training():
    print("\n===== Training Test =====")

    w_init = np.zeros(X.shape[1])
    b_init = 0.0

    initial_loss = loss(X, y, w_init, b_init)

    w, b = train(
        X, y, w_init, b_init,
        learning_rate, epochs
    )

    predictions = predict(X, w, b)
    accuracy = np.mean(predictions == y)

    final_loss = loss(X, y, w, b)

    print("Initial loss:", initial_loss)
    print("Trained weights:", w)
    print("Trained bias:", b)
    print("Predictions:", predictions)
    print("True labels:", y)
    print("Training accuracy:", accuracy)
    print("Final loss:", final_loss)

    assert np.isclose(
        initial_loss,
        np.log(2),
        rtol=0,
        atol=1e-6
    )

    assert final_loss < 0.12
    assert accuracy == 1.0

    print("Training test: PASSED")

    # Held-out evaluation
    print("\n===== Held-out Test =====")

    test_probabilities = forward(X_test, w, b)
    test_predictions = predict(X_test, w, b)

    test_accuracy = np.mean(test_predictions == y_test)

    print("Test probabilities:", test_probabilities)
    print("Test predictions:", test_predictions)
    print("True test labels:", y_test)
    print("Test accuracy:", test_accuracy)


# ==========================================
# Test 4: Numerical precision experiment
# ==========================================

def test_precision():
    print("\n===== Numerical Precision Experiment =====")

    for dtype in [np.float32, np.float64]:

        logits = np.array(
            [0, 10, 20, 40, 100, 1000],
            dtype=dtype
        )

        labels = np.zeros_like(logits)
        one = np.ones_like(logits)

        with np.errstate(
            over="ignore",
            divide="ignore",
            invalid="ignore",
            under="ignore"
        ):
            # Naive sigmoid
            p = one / (one + np.exp(-logits))

            # Naive BCE
            naive = -(
                labels * np.log(p)
                + (one - labels) * np.log(one - p)
            )

        # Signed-margin stable BCE
        stable = loss_from_logits(logits, labels)

        print("\nPrecision:", dtype.__name__)

        print("Logit\tProbability\tNaive BCE\tStable BCE")

        for z, prob, n, s in zip(
            logits, p, naive, stable
        ):
            print(
                f"{z:.0f}\t"
                f"{prob:.10f}\t"
                f"{n:.8f}\t"
                f"{s:.8f}"
            )

        failed = logits[~np.isfinite(naive)]

        if failed.size > 0:
            print("First failed logit:", failed[0])
        else:
            print("First failed logit: None")

        assert np.all(np.isfinite(stable))
        assert stable.dtype == np.dtype(dtype)

        print("Stable BCE: PASSED")


# ==========================================
# Test 5: Catastrophic cancellation
# NEW ASSIGNMENT FOR DAY 5
# ==========================================

def test_cancellation():
    print("\n===== Cancellation Experiment =====")

    for dtype in [np.float32, np.float64]:

        logits = np.array(
            [20, -20, 40, -40],
            dtype=dtype
        )

        labels = np.array(
            [1, 0, 1, 0],
            dtype=dtype
        )

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore"
        ):
            # Yesterday's subtraction formulation
            old = np.logaddexp(
                np.zeros_like(logits), logits
            ) - labels * logits

            # Today's signed-margin formulation
            new = loss_from_logits(logits, labels)

            # Independent float64 reference
            z64 = logits.astype(np.float64)

            reference = np.log1p(
                np.exp(-np.abs(z64))
            )

            # Relative numerical error
            relative_error = (
                np.abs(new.astype(np.float64) - reference)
                / reference
            )

        print("\nPrecision:", dtype.__name__)
        print("Old dtype:", old.dtype)
        print("New dtype:", new.dtype)

        print("z\ty\tOld loss\tNew loss\tRelative error")

        for z, label, o, n, err in zip(
            logits, labels, old, new, relative_error
        ):
            print(
                f"{z:4.0f}\t"
                f"{label:.0f}\t"
                f"{o:.8e}\t"
                f"{n:.8e}\t"
                f"{err:.3e}"
            )

        # Verify that no silent dtype promotion occurred
        assert old.dtype == np.dtype(dtype)
        assert new.dtype == np.dtype(dtype)

        # All new losses must be finite and positive
        assert np.all(np.isfinite(new))
        assert np.all(new > 0)

        # Numerical accuracy requirement
        assert np.max(relative_error) < 1e-5

        print("Cancellation test: PASSED")


# ==========================================
# Main program
# ==========================================

def main():
    test_extreme_values()
    test_gradient_check()
    test_training()
    test_precision()
    test_cancellation()

    print("\nALL MANDATORY TESTS PASSED")


if __name__ == "__main__":
    main()
