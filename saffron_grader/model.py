"""NumPy MLP grader (from scratch) + hand-written colour-rule baseline.

The MLP is a plain 2-hidden-layer ReLU network trained with Adam,
mini-batches, weight decay and label smoothing — no autograd framework,
gradients are derived and coded by hand.
"""

from __future__ import annotations

import numpy as np

from .features import FEATURE_NAMES

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class StandardScaler:
    """Column standardisation fitted on the training split only."""

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLPGrader:
    """Two-hidden-layer MLP classifier trained with Adam."""

    def __init__(self, n_features: int, n_classes: int = 4,
                 hidden=(64, 32), lr: float = 3e-3, weight_decay: float = 1e-4,
                 label_smoothing: float = 0.03, seed: int = 7):
        rng = np.random.default_rng(seed)
        sizes = [n_features, *hidden, n_classes]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation for ReLU layers.
            self.weights.append(
                rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.n_classes = n_classes
        self.rng = rng
        self.history_: list[float] = []

    # -- forward / backward -------------------------------------------------
    def _forward(self, x: np.ndarray):
        activations = [x]
        preacts = []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w + b
            preacts.append(z)
            h = np.maximum(z, 0.0)
            activations.append(h)
        logits = h @ self.weights[-1] + self.biases[-1]
        return logits, activations, preacts

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits, _, _ = self._forward(x)
        return _softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray):
        """Smoothed cross-entropy loss and exact gradients."""
        n = x.shape[0]
        logits, activations, preacts = self._forward(x)
        probs = _softmax(logits)
        targets = np.full_like(probs, self.label_smoothing / self.n_classes)
        targets[np.arange(n), y] += 1.0 - self.label_smoothing
        loss = -float(np.sum(targets * np.log(np.maximum(probs, 1e-12))) / n)
        loss += 0.5 * self.weight_decay * sum(
            float(np.sum(w * w)) for w in self.weights)

        dlogits = (probs - targets) / n
        grad_w: list[np.ndarray] = [None] * len(self.weights)  # type: ignore
        grad_b: list[np.ndarray] = [None] * len(self.biases)  # type: ignore
        dh = dlogits
        for layer in reversed(range(len(self.weights))):
            grad_w[layer] = activations[layer].T @ dh \
                + self.weight_decay * self.weights[layer]
            grad_b[layer] = dh.sum(axis=0)
            if layer > 0:
                dh = (dh @ self.weights[layer].T) * (preacts[layer - 1] > 0)
        return loss, grad_w, grad_b

    # -- training -----------------------------------------------------------
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 140,
            batch_size: int = 64) -> "MLPGrader":
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        n = x.shape[0]
        for epoch in range(epochs):
            order = self.rng.permutation(n)
            epoch_loss, batches = 0.0, 0
            # Cosine decay to 10% of the initial learning rate.
            lr = self.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * epoch / epochs)))
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                loss, grad_w, grad_b = self.loss_and_grads(x[idx], y[idx])
                epoch_loss += loss
                batches += 1
                step += 1
                for params, grads, m, v in (
                    (self.weights, grad_w, m_w, v_w),
                    (self.biases, grad_b, m_b, v_b),
                ):
                    for i in range(len(params)):
                        m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                        v[i] = beta2 * v[i] + (1 - beta2) * grads[i] ** 2
                        m_hat = m[i] / (1 - beta1**step)
                        v_hat = v[i] / (1 - beta2**step)
                        params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            self.history_.append(epoch_loss / max(batches, 1))
        return self


class ColourRuleBaseline:
    """Hand-written grading rules on absolute colour/length thresholds.

    This mimics a classic machine-vision grader an engineer might ship
    without learning: score the thread by yellow contamination, redness
    and length with fixed cut-offs.  The cut-offs are absolute, so the
    lighting shift is expected to hurt it more than the MLP.
    """

    def predict(self, x: np.ndarray) -> np.ndarray:
        yellow = x[:, _IDX["yellow_fraction"]]
        redness = x[:, _IDX["mean_redness"]]
        pale = x[:, _IDX["pale_fraction"]]
        length = x[:, _IDX["length_est"]]
        # Penalty score: higher = worse.  Weights chosen by inspection of
        # the feature definitions, not fitted to the test split.
        penalty = (
            2.6 * yellow
            + 1.5 * pale
            + 1.8 * np.maximum(0.0, 0.42 - redness)
            + 0.018 * np.maximum(0.0, 52.0 - length)
        )
        grades = np.full(x.shape[0], 3, dtype=int)
        grades[penalty < 1.05] = 2
        grades[penalty < 0.62] = 1
        grades[penalty < 0.30] = 0
        return grades
