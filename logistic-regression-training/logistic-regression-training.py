import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))


def train_logistic_regression(X: np.ndarray, y: np.ndarray,
                              lr: float = 0.1,
                              steps: int = 1000) -> tuple[np.ndarray, float]:

    # Get dimensions
    N, D = X.shape

    # Initialize parameters
    w = np.zeros(D)
    b = 0.0

    # Gradient descent
    for _ in range(steps):

        # 1. Calculate predictions
        z = np.dot(X, w) + b
        p = _sigmoid(z)

        # 2. Calculate gradients
        dw = (1/N) * np.dot(X.T, (p - y))
        db = (1/N) * np.sum(p - y)

        # 3. Update parameters
        w = w - lr * dw
        b = b - lr * db

    return w, float(b)