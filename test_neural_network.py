"""
Unit tests for the NumPy neural network implementation.

Tests cover:
  - Activation functions (relu, softmax)
  - Loss computation (cross_entropy_loss)
  - Parameter initialisation
  - Forward propagation shapes and output validity
  - Backward propagation (gradient shapes, numerical gradient check)
  - Parameter update
  - Train / evaluate helpers on a toy dataset
"""

import numpy as np
import pytest

from neural_network import (
    NeuralNetwork,
    cross_entropy_loss,
    relu,
    relu_derivative,
    softmax,
)

# ---------------------------------------------------------------------------
# Activation function tests
# ---------------------------------------------------------------------------

class TestRelu:
    def test_positive_values_unchanged(self):
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(relu(x), x)

    def test_negative_values_zeroed(self):
        x = np.array([-1.0, -0.5, 0.0])
        np.testing.assert_array_equal(relu(x), np.array([0.0, 0.0, 0.0]))

    def test_mixed_values(self):
        x = np.array([-2.0, 0.0, 3.0])
        expected = np.array([0.0, 0.0, 3.0])
        np.testing.assert_array_equal(relu(x), expected)

    def test_derivative_positive(self):
        x = np.array([1.0, 2.0, 0.1])
        np.testing.assert_array_equal(relu_derivative(x), np.ones(3))

    def test_derivative_negative(self):
        x = np.array([-1.0, -0.5])
        np.testing.assert_array_equal(relu_derivative(x), np.zeros(2))

    def test_derivative_zero(self):
        # Subgradient at 0 should be 0 (our implementation)
        assert relu_derivative(np.array([0.0]))[0] == 0.0


class TestSoftmax:
    def test_output_sums_to_one(self):
        z = np.random.randn(5, 10)
        out = softmax(z)
        np.testing.assert_allclose(out.sum(axis=0), np.ones(10), atol=1e-6)

    def test_all_outputs_positive(self):
        z = np.random.randn(5, 10)
        assert np.all(softmax(z) > 0)

    def test_numerical_stability_large_values(self):
        z = np.array([[1000.0], [1001.0], [999.0]])
        out = softmax(z)
        np.testing.assert_allclose(out.sum(), 1.0, atol=1e-6)

    def test_uniform_input(self):
        z = np.zeros((4, 3))
        expected = np.full((4, 3), 0.25)
        np.testing.assert_allclose(softmax(z), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Loss function tests
# ---------------------------------------------------------------------------

class TestCrossEntropyLoss:
    def test_perfect_prediction_low_loss(self):
        y_pred = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        loss = cross_entropy_loss(y_pred, y_true)
        assert loss < 1e-10

    def test_loss_positive(self):
        y_pred = softmax(np.random.randn(10, 32))
        y_true = np.eye(10)[:, np.random.randint(0, 10, 32)]
        assert cross_entropy_loss(y_pred, y_true) > 0

    def test_worse_prediction_higher_loss(self):
        y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_good = np.array([[0.9, 0.1], [0.1, 0.9]])
        y_bad = np.array([[0.1, 0.9], [0.9, 0.1]])
        assert cross_entropy_loss(y_good, y_true) < cross_entropy_loss(y_bad, y_true)


# ---------------------------------------------------------------------------
# NeuralNetwork: initialisation
# ---------------------------------------------------------------------------

class TestNeuralNetworkInit:
    def test_param_shapes(self):
        nn = NeuralNetwork([4, 8, 3])
        assert nn.params["W1"].shape == (8, 4)
        assert nn.params["b1"].shape == (8, 1)
        assert nn.params["W2"].shape == (3, 8)
        assert nn.params["b2"].shape == (3, 1)

    def test_biases_initialised_to_zero(self):
        nn = NeuralNetwork([4, 8, 3])
        np.testing.assert_array_equal(nn.params["b1"], np.zeros((8, 1)))
        np.testing.assert_array_equal(nn.params["b2"], np.zeros((3, 1)))

    def test_three_hidden_layers(self):
        nn = NeuralNetwork([10, 16, 8, 4, 2])
        for l in range(1, 5):
            assert f"W{l}" in nn.params
            assert f"b{l}" in nn.params


# ---------------------------------------------------------------------------
# NeuralNetwork: forward propagation
# ---------------------------------------------------------------------------

class TestForwardProp:
    def setup_method(self):
        self.nn = NeuralNetwork([4, 8, 3], seed=0)

    def test_output_shape(self):
        X = np.random.randn(4, 16)
        probs, _ = self.nn.forward(X)
        assert probs.shape == (3, 16)

    def test_output_sums_to_one(self):
        X = np.random.randn(4, 16)
        probs, _ = self.nn.forward(X)
        np.testing.assert_allclose(probs.sum(axis=0), np.ones(16), atol=1e-6)

    def test_output_all_positive(self):
        X = np.random.randn(4, 16)
        probs, _ = self.nn.forward(X)
        assert np.all(probs > 0)

    def test_cache_keys_present(self):
        X = np.random.randn(4, 5)
        _, cache = self.nn.forward(X)
        expected_keys = {"A0", "Z1", "A1", "Z2", "A2"}
        assert expected_keys == set(cache.keys())


# ---------------------------------------------------------------------------
# NeuralNetwork: backward propagation
# ---------------------------------------------------------------------------

class TestBackwardProp:
    def setup_method(self):
        self.nn = NeuralNetwork([4, 8, 3], seed=1)

    def test_gradient_shapes(self):
        X = np.random.randn(4, 10)
        Y = np.eye(3)[:, np.random.randint(0, 3, 10)]
        _, cache = self.nn.forward(X)
        grads = self.nn.backward(Y, cache)
        assert grads["W1"].shape == (8, 4)
        assert grads["b1"].shape == (8, 1)
        assert grads["W2"].shape == (3, 8)
        assert grads["b2"].shape == (3, 1)

    def test_numerical_gradient_check(self):
        """Verify analytical gradients match finite-difference approximations."""
        np.random.seed(99)
        nn = NeuralNetwork([3, 4, 2], seed=99)
        X = np.random.randn(3, 5)
        Y = np.eye(2)[:, np.random.randint(0, 2, 5)]
        eps = 1e-5

        probs, cache = nn.forward(X)
        grads = nn.backward(Y, cache)

        for key in ["W1", "b1", "W2", "b2"]:
            param = nn.params[key]
            numerical_grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = param[idx]
                param[idx] = orig + eps
                p1, _ = nn.forward(X)
                loss_plus = cross_entropy_loss(p1, Y)
                param[idx] = orig - eps
                p2, _ = nn.forward(X)
                loss_minus = cross_entropy_loss(p2, Y)
                numerical_grad[idx] = (loss_plus - loss_minus) / (2 * eps)
                param[idx] = orig
                it.iternext()

            np.testing.assert_allclose(
                grads[key], numerical_grad, rtol=1e-4, atol=1e-6,
                err_msg=f"Gradient check failed for {key}"
            )


# ---------------------------------------------------------------------------
# NeuralNetwork: parameter update
# ---------------------------------------------------------------------------

class TestParamUpdate:
    def test_params_change_after_update(self):
        nn = NeuralNetwork([4, 8, 3], seed=2)
        W1_before = nn.params["W1"].copy()
        grads = {
            "W1": np.ones((8, 4)),
            "b1": np.ones((8, 1)),
            "W2": np.ones((3, 8)),
            "b2": np.ones((3, 1)),
        }
        nn.update_params(grads)
        assert not np.allclose(nn.params["W1"], W1_before)

    def test_update_magnitude(self):
        lr = 0.5
        nn = NeuralNetwork([2, 2], learning_rate=lr, seed=3)
        W1_before = nn.params["W1"].copy()
        grad = np.ones((2, 2))
        grads = {"W1": grad, "b1": np.zeros((2, 1))}
        nn.update_params(grads)
        np.testing.assert_allclose(nn.params["W1"], W1_before - lr * grad)


# ---------------------------------------------------------------------------
# NeuralNetwork: end-to-end training on toy data
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def _make_xor_data(self, n=200, seed=0):
        """Simple 2-class linearly-inseparable toy dataset."""
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((2, n))
        labels = ((X[0] * X[1]) > 0).astype(int)
        Y = np.eye(2)[:, labels]
        return X, Y

    def test_loss_decreases(self):
        X, Y = self._make_xor_data()
        nn = NeuralNetwork([2, 16, 2], learning_rate=0.1, seed=7)
        history = nn.train(X, Y, epochs=50, batch_size=32, verbose=False)
        # Loss should be lower at the end than at the start
        assert history["loss"][-1] < history["loss"][0]

    def test_accuracy_above_random(self):
        X, Y = self._make_xor_data()
        nn = NeuralNetwork([2, 32, 2], learning_rate=0.1, seed=7)
        nn.train(X, Y, epochs=100, batch_size=32, verbose=False)
        acc = nn.evaluate(X, Y)
        # A trained network should do better than random (0.5 for 2 classes)
        assert acc > 0.5

    def test_predict_shape(self):
        X, Y = self._make_xor_data(n=30)
        nn = NeuralNetwork([2, 8, 2], seed=5)
        preds = nn.predict(X)
        assert preds.shape == (30,)
        assert set(preds).issubset({0, 1})

    def test_evaluate_returns_scalar_in_range(self):
        X, Y = self._make_xor_data(n=50)
        nn = NeuralNetwork([2, 8, 2], seed=5)
        acc = nn.evaluate(X, Y)
        assert 0.0 <= acc <= 1.0
