"""NetworkSINDy estimator used by the final uncapped validation.

Input arrays: samples x nodes; known constant injections; unit inertia.
Supply frequency derivatives separately. Final weights are nonnegative,
symmetrized, and have no upper coefficient bound. Topology decisions are separate.
"""
import numpy as np
from sklearn.linear_model import ElasticNet
from scipy.optimize import lsq_linear

def fit_node(Phi, y, alpha=1e-06, l1_ratio=0.95, stridge_threshold=0.05, stridge_iter=10):
    T, m = Phi.shape
    norms = np.maximum(np.linalg.norm(Phi, axis=0), 1e-08)
    Phi_n = Phi / norms
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=False, positive=True, precompute=True, max_iter=max(5000, 200 * m), tol=0.0001)
    model.fit(Phi_n, y)
    coef = model.coef_ / norms
    support = coef > 1e-10
    for _ in range(stridge_iter):
        if support.sum() == 0:
            break
        Xs = Phi[:, support]
        lam = 1e-08 * np.linalg.norm(Xs, 'fro') ** 2 / T
        c = np.maximum(np.linalg.solve(Xs.T @ Xs + lam * np.eye(support.sum()), Xs.T @ y), 0)
        keep = c > stridge_threshold
        ns = np.zeros(m, dtype=bool)
        ns[np.where(support)[0][keep]] = True
        if np.array_equal(ns, support):
            break
        support = ns
    coef_db = np.zeros(m)
    if support.sum() > 0:
        ub = np.inf
        coef_db[support] = lsq_linear(Phi[:, support], y, bounds=(0, ub)).x
    return coef_db

def reconstruct_B(theta, omega, domega, P_const, damping=0.2, **kw):
    T, n = theta.shape
    B_hat = np.zeros((n, n))
    for i in range(n):
        Phi = np.column_stack([np.sin(theta[:, j] - theta[:, i]) for j in range(n) if j != i])
        nbrs = [j for j in range(n) if j != i]
        y = domega[:, i] + damping * omega[:, i] - P_const[i]
        coef = fit_node(Phi, y, **kw)
        for c, j in zip(coef, nbrs):
            B_hat[i, j] = c
    B_hat = 0.5 * (B_hat + B_hat.T)
    np.fill_diagonal(B_hat, 0)
    return B_hat
