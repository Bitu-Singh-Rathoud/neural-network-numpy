"""
Train a NumPy neural network on the MNIST dataset and report accuracy.

Usage:
    python train.py

The script:
  1. Downloads / loads the MNIST dataset.
  2. Pre-processes the images (normalise, flatten).
  3. Trains the network for a configurable number of epochs.
  4. Evaluates and prints the final test accuracy.
"""

import numpy as np

from neural_network import NeuralNetwork

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
LAYER_SIZES = [784, 128, 64, 10]
LEARNING_RATE = 0.1
EPOCHS = 20
BATCH_SIZE = 64
SEED = 42


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_mnist():
    """
    Load MNIST returning train/test splits as NumPy arrays.

    The function tries several backends in order:
      1. tensorflow.keras  (if TensorFlow is installed)
      2. sklearn fetch_openml  (downloads the dataset on first run)

    Returns:
        (X_train, y_train, X_test, y_test) where
            X_*: float32 arrays of shape (60000/10000, 784) in [0, 1]
            y_*: int arrays of shape (60000/10000,) with class labels 0-9
    """
    # ---- Option 1: TensorFlow / Keras ----
    try:
        from tensorflow.keras.datasets import mnist  # type: ignore
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0
        X_test = X_test.reshape(-1, 784).astype(np.float32) / 255.0
        print("Loaded MNIST via TensorFlow/Keras.")
        return X_train, y_train, X_test, y_test
    except Exception:
        pass

    # ---- Option 2: scikit-learn openml ----
    try:
        from sklearn.datasets import fetch_openml  # type: ignore
        print("Downloading MNIST via scikit-learn (this may take a moment)…")
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = mnist.data.astype(np.float32) / 255.0
        y = mnist.target.astype(np.int32)
        X_train, y_train = X[:60000], y[:60000]
        X_test, y_test = X[60000:], y[60000:]
        print("Loaded MNIST via scikit-learn.")
        return X_train, y_train, X_test, y_test
    except Exception as exc:
        raise RuntimeError(
            "Could not load MNIST. Please install tensorflow or scikit-learn.\n"
            f"  pip install tensorflow   OR   pip install scikit-learn\n"
            f"Original error: {exc}"
        ) from exc


def one_hot_encode(y, num_classes=10):
    """Convert integer label vector to one-hot matrix (num_classes x num_samples)."""
    m = len(y)
    oh = np.zeros((num_classes, m), dtype=np.float32)
    oh[y, np.arange(m)] = 1.0
    return oh


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(SEED)

    # -- Load data -----------------------------------------------------------
    X_train, y_train, X_test, y_test = load_mnist()

    # Transpose to (features, samples) convention expected by the network
    X_train = X_train.T  # (784, 60000)
    X_test = X_test.T    # (784, 10000)

    Y_train = one_hot_encode(y_train)  # (10, 60000)
    Y_test = one_hot_encode(y_test)    # (10, 10000)

    print(
        f"\nDataset: {X_train.shape[1]} training samples, "
        f"{X_test.shape[1]} test samples."
    )

    # -- Build & train network -----------------------------------------------
    print(f"\nNetwork architecture: {LAYER_SIZES}")
    print(f"Learning rate: {LEARNING_RATE}, Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}\n")

    model = NeuralNetwork(
        layer_sizes=LAYER_SIZES,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )

    history = model.train(
        X_train,
        Y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=True,
    )

    # -- Final evaluation ----------------------------------------------------
    test_acc = model.evaluate(X_test, Y_test)
    print(f"\nFinal test accuracy: {test_acc * 100:.2f}%")

    return history, test_acc


if __name__ == "__main__":
    main()
