"""Vectorized, scikit-learn-compatible Epsilon-Weighted Classifiers (Artiemjew series 8 & 9).

Per-attribute distance reward/penalty weighting with class-mean normalization,
chunked along test samples so memory stays bounded on web servers.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

DEFAULT_EPS = {
    "811": 0.15,
    "813": 0.17,
    "815": 0.30,
    "904": 0.15,
    "9v-dist": 0.40,
    "8v-fisher": 0.10,
}

EPS_LABELS = {
    "eps-811": ("811", 0.15, "EPS-811"),
    "eps-813": ("813", 0.17, "EPS-813"),
    "eps-815": ("815", 0.30, "EPS-815"),
    "eps-904": ("904", 0.15, "EPS-904"),
    "eps-9v-dist": ("9v-dist", 0.40, "EPS-9v-dist"),
    "eps-8v-fisher": ("8v-fisher", 0.10, "EPS-8v-fisher"),
}


class EpsilonWeightedClassifier(BaseEstimator, ClassifierMixin):
    """Distance-based weighted voting classifier using weak rough inclusion reward/penalty rules."""

    def __init__(self, variant: str = "813", eps: float | None = None, chunk_size: int = 128):
        self.variant = variant
        self.eps = eps
        self.chunk_size = chunk_size

    def _effective_eps(self) -> float:
        if getattr(self, "auto_eps_", None) is not None:
            return max(float(self.auto_eps_), 1e-6)
        e = DEFAULT_EPS.get(self.variant, 0.15) if self.eps is None else float(self.eps)
        return max(e, 1e-6)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.y_idx_ = y_idx
        self.n_features_in_ = X.shape[1]

        self.mn_ = X.min(axis=0)
        mx = X.max(axis=0)
        self.valid_mask_ = (mx - self.mn_) > 0
        self.span_ = np.where(self.valid_mask_, mx - self.mn_, 1.0)
        self.X_tr_ = np.where(self.valid_mask_, (X - self.mn_) / self.span_, 0.0)

        # Precompute class masks and Fisher weights if needed
        self.class_masks_ = [self.y_idx_ == ci for ci in range(len(self.classes_))]
        if self.variant == "8v-fisher":
            gm = self.X_tr_.mean(axis=0)
            sb = np.zeros(self.n_features_in_, dtype=np.float64)
            sw = np.full(self.n_features_in_, 1e-6, dtype=np.float64)
            centroids = []
            for m in self.class_masks_:
                Xc = self.X_tr_[m]
                if len(Xc) > 0:
                    cm = Xc.mean(axis=0)
                    centroids.append(cm)
                    sb += len(Xc) * (cm - gm) ** 2
                    sw += len(Xc) * Xc.var(axis=0)
                else:
                    centroids.append(gm)
            fw = sb / sw
            self.fisher_w_ = fw / (fw.mean() + 1e-9)
            # Fisher midpoint auto-epsilon: O(n*d), strictly from training fold
            if self.eps is None:
                c_arr = np.asarray(centroids, dtype=np.float64)
                w_norm = self.fisher_w_ / (self.fisher_w_.sum() + 1e-9)
                d_in, d_out = [], []
                for i in range(len(self.X_tr_)):
                    ci = int(self.y_idx_[i])
                    d_in.append(float(np.sum(np.abs(self.X_tr_[i] - c_arr[ci]) * w_norm)))
                    others = [float(np.sum(np.abs(self.X_tr_[i] - c_arr[k]) * w_norm)) for k in range(len(c_arr)) if k != ci]
                    if others:
                        d_out.append(min(others))
                if d_in and d_out:
                    self.auto_eps_ = float(np.clip(0.5 * (np.median(d_in) + np.median(d_out)), 0.02, 0.60))
                else:
                    self.auto_eps_ = DEFAULT_EPS.get(self.variant, 0.15)
            else:
                self.auto_eps_ = None
        else:
            self.fisher_w_ = None
            self.auto_eps_ = None

        if self.variant == "904":
            eps = self._effective_eps()
            idx = np.arange(len(self.X_tr_), dtype=np.float64)
            m = 1.0 + eps + np.abs(np.sin(np.radians(idx) * 2.0))
            self.row_mod_ = np.where(np.abs(m) < 1e-6, 1e-6, m)[None, :, None]
        else:
            self.row_mod_ = None

        return self

    def _compute_class_params(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X_te = np.where(self.valid_mask_, (X - self.mn_) / self.span_, 0.0)
        X_te = np.clip(X_te, 0.0, 1.0)

        n_te = len(X_te)
        n_cls = len(self.classes_)
        params = np.empty((n_te, n_cls), dtype=np.float64)
        eps = self._effective_eps()
        v = self.variant
        cs = max(1, int(self.chunk_size))

        for start in range(0, n_te, cs):
            end = min(n_te, start + cs)
            delta = np.abs(X_te[start:end, None, :] - self.X_tr_[None, :, :])
            if v == "811":
                w = delta.sum(axis=2)
            elif v == "813":
                phi = np.where(delta >= eps, delta * (1.0 + eps), delta / (1.0 + eps))
                w = phi.sum(axis=2)
            elif v == "815":
                phi = np.where(delta >= eps, delta, delta / eps)
                w = phi.sum(axis=2)
            elif v == "904":
                phi = np.where(delta >= eps, delta * self.row_mod_, delta / self.row_mod_)
                w = phi.sum(axis=2)
            elif v == "9v-dist":
                m = 1.0 + eps * np.sin(np.pi * np.clip(delta, 0.0, 1.0))
                phi = np.where(delta >= eps, delta * m, delta / m)
                w = phi.sum(axis=2)
            elif v == "8v-fisher":
                phi = np.where(delta >= eps, delta * (1.0 + eps), delta / (1.0 + eps))
                w = (phi * self.fisher_w_[None, None, :]).sum(axis=2)
            else:
                w = delta.sum(axis=2)

            for ci, cmask in enumerate(self.class_masks_):
                params[start:end, ci] = w[:, cmask].mean(axis=1)
        return params

    def predict(self, X):
        params = self._compute_class_params(X)
        return self.classes_[np.argmin(params, axis=1)]

    def predict_proba(self, X):
        params = self._compute_class_params(X)
        # Convert distance-like class scores (smaller = better) to smooth probabilities
        scale = np.maximum(params.std(axis=1, keepdims=True), 1e-6)
        logits = -(params - params.min(axis=1, keepdims=True)) / scale
        exp_l = np.exp(np.clip(logits, -30.0, 0.0))
        return exp_l / exp_l.sum(axis=1, keepdims=True)
