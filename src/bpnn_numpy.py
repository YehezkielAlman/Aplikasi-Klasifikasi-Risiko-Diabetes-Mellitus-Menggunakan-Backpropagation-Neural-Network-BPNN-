"""
Implementasi Backpropagation Neural Network (BPNN) dari nol menggunakan NumPy.

Arsitektur  : input -> hidden (ReLU) ... -> output 1 neuron (Sigmoid)
Loss        : Binary Cross-Entropy
Optimasi    : Mini-batch Gradient Descent
Inisialisasi: He initialization (cocok untuk ReLU)

Notasi:
    Z[l] = A[l-1] . W[l] + b[l]
    A[l] = g(Z[l])
Backward (output sigmoid + BCE):
    dZ[L] = A[L] - y
    dW[l] = A[l-1]^T . dZ[l] / m
    db[l] = sum(dZ[l]) / m
    dA[l-1] = dZ[l] . W[l]^T
    dZ[l-1] = dA[l-1] * g'(Z[l-1])
Update:
    W[l] = W[l] - lr * dW[l]
    b[l] = b[l] - lr * db[l]
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def bce_loss(y_true, y_prob, eps=1e-12):
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))


class BPNNNumpy:
    def __init__(self, layer_sizes=(8, 16, 8, 1), learning_rate=0.01, epochs=200,
                 batch_size=16, random_state=42):
        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        self._init_weights()

    def _init_weights(self):
        rng = np.random.default_rng(self.random_state)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            self.W.append(rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_out)))
            self.b.append(np.zeros((1, n_out)))
        self._rng = rng

    # ---------------- forward ----------------
    def _forward(self, X):
        A = X
        cache = [(None, A)]  # (Z, A) per layer
        L = len(self.W)
        for l in range(L):
            Z = A @ self.W[l] + self.b[l]
            A = sigmoid(Z) if l == L - 1 else relu(Z)
            cache.append((Z, A))
        return A, cache

    # ---------------- backward ----------------
    def _backward(self, cache, y):
        m = y.shape[0]
        L = len(self.W)
        grads_W, grads_b = [None] * L, [None] * L
        A_out = cache[-1][1]
        dZ = A_out - y  # turunan BCE terhadap Z output (sigmoid)
        for l in reversed(range(L)):
            A_prev = cache[l][1]
            grads_W[l] = A_prev.T @ dZ / m
            grads_b[l] = np.sum(dZ, axis=0, keepdims=True) / m
            if l > 0:
                dA_prev = dZ @ self.W[l].T
                Z_prev = cache[l][0]
                dZ = dA_prev * relu_derivative(Z_prev)
        return grads_W, grads_b

    def _update(self, grads_W, grads_b):
        for l in range(len(self.W)):
            self.W[l] -= self.learning_rate * grads_W[l]
            self.b[l] -= self.learning_rate * grads_b[l]

    # ---------------- training ----------------
    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = X.shape[0]
        for epoch in range(1, self.epochs + 1):
            idx = self._rng.permutation(n)
            for start in range(0, n, self.batch_size):
                bi = idx[start:start + self.batch_size]
                _, cache = self._forward(X[bi])
                gW, gb = self._backward(cache, y[bi])
                self._update(gW, gb)
            # catat metrik per epoch
            p_tr = self.predict_proba(X)[:, 1]
            self.history["train_loss"].append(bce_loss(y.ravel(), p_tr))
            self.history["train_acc"].append(float(np.mean((p_tr >= 0.5) == y.ravel())))
            if X_val is not None:
                p_va = self.predict_proba(X_val)[:, 1]
                yv = np.asarray(y_val).ravel()
                self.history["val_loss"].append(bce_loss(yv, p_va))
                self.history["val_acc"].append(float(np.mean((p_va >= 0.5) == yv)))
            if verbose and (epoch % 50 == 0 or epoch == 1):
                print(f"  epoch {epoch:4d} | train_loss={self.history['train_loss'][-1]:.4f}")
        return self

    def predict_proba(self, X):
        p, _ = self._forward(np.asarray(X, dtype=float))
        p = p.ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def n_parameters(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))
