"""
attention_ensemble.py
Standalone module for AttentionEnsemble — must be separate so joblib pickle works.
"""
import numpy as np

class AttentionEnsemble:
    def __init__(self, n_models: int = 2):
        self.n_models = n_models
        self.weights = np.ones(n_models) / n_models
        self.threshold = 0.5

    def fit(self, proba_matrix, y, lr=0.05, epochs=200):
        w = np.log(self.weights + 1e-9)
        for _ in range(epochs):
            alpha = self._softmax(w)
            p = np.clip(proba_matrix @ alpha, 1e-7, 1-1e-7)
            d_alpha = -np.mean((y/p - (1-y)/(1-p))[:,None] * proba_matrix, axis=0)
            ac = alpha.reshape(-1,1)
            jac = np.diag(alpha) - ac @ ac.T
            w -= lr * (jac @ d_alpha)
        self.weights = self._softmax(w)
        p_train = np.clip(proba_matrix @ self.weights, 1e-7, 1-1e-7)
        best_f1, best_t = 0, 0.5
        for t in np.linspace(0.2, 0.8, 61):
            preds = (p_train >= t).astype(int)
            tp = ((preds==1)&(y==1)).sum(); fp = ((preds==1)&(y==0)).sum(); fn = ((preds==0)&(y==1)).sum()
            if tp+fp+fn > 0:
                f1 = 2*tp/(2*tp+fp+fn)
                if f1 > best_f1: best_f1, best_t = f1, t
        self.threshold = best_t
        return self

    def predict_proba(self, proba_matrix):
        return np.clip(proba_matrix @ self.weights, 0, 1)

    def predict(self, proba_matrix):
        return (self.predict_proba(proba_matrix) >= self.threshold).astype(int)

    @staticmethod
    def _softmax(x):
        e = np.exp(x - x.max()); return e / e.sum()
