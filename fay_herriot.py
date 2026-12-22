"""Fay-Herriot por REML en numpy. Reproduce eblupFH/mseFH del paquete `sae` de R (mismo inicio, tolerancia y MSE)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats

@dataclass
class FH:
    cols: list; beta: np.ndarray; se_beta: np.ndarray; s2: float; Q: np.ndarray
    eblup: np.ndarray; mse: np.ndarray; loglik: float; AIC: float; BIC: float; converge: bool
    def sintetico(self, df):
        """Predicción xβ y su varianza (σ²u + x·Cov(β)·x') para distritos sin muestra."""
        X = diseno(df, self.cols)
        return X @ self.beta, self.s2 + ((X @ self.Q) * X).sum(1)
    def coeficientes(self):
        z = self.beta / self.se_beta
        return pd.DataFrame({"variable": ["(Intercept)"] + self.cols, "beta": self.beta, "std.error": self.se_beta,
                             "tvalue": z, "pvalue": 2 * stats.norm.sf(np.abs(z))})

def diseno(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])

def ajustar(df, cols, y="p_dir", var="var_dir", maxiter=500, tol=1e-4):
    cols = list(cols); X = diseno(df, cols); y = df[y].to_numpy(float); D = df[var].to_numpy(float)
    m, p = X.shape; A = float(np.median(D)); converge = False
    for _ in range(maxiter):
        v = 1 / (A + D); Q = np.linalg.inv(X.T @ (X * v[:, None]))
        M2 = Q @ (X.T @ (X * (v ** 2)[:, None])); M3 = Q @ (X.T @ (X * (v ** 3)[:, None]))
        Py = v * (y - X @ (Q @ (X.T @ (v * y))))
        s = -0.5 * (v.sum() - np.trace(M2)) + 0.5 * Py @ Py
        F = 0.5 * ((v ** 2).sum() - 2 * np.trace(M3) + np.trace(M2 @ M2))
        nuevo = A + s / F; dif = abs((nuevo - A) / A); A = nuevo
        if dif <= tol: converge = True; break
    A = max(A, 0.0); v = 1 / (A + D); Q = np.linalg.inv(X.T @ (X * v[:, None]))
    beta = Q @ (X.T @ (v * y)); r = y - X @ beta; B = D * v
    g1, g2, g3 = D * (1 - B), B ** 2 * ((X @ Q) * X).sum(1), B ** 2 * (2 / (v ** 2).sum()) * v
    ll = -0.5 * np.sum(np.log(2 * np.pi * (A + D)) + r ** 2 * v)
    return FH(cols, beta, np.sqrt(np.diag(Q)), A, Q, X @ beta + A * v * r, g1 + g2 + 2 * g3, ll,
              -2 * ll + 2 * (p + 1), -2 * ll + (p + 1) * np.log(m), converge)
