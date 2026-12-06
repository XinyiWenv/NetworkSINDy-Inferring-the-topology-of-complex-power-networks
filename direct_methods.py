"""Least-squares direct baselines for the NetworkSINDy benchmark.

The hidden-phase estimator implements Schmidt et al., IEEE Access 10,
76682-76692 (2022), equations (14) and (20). The full-state estimator is
the ordinary direct method discussed in that paper and its public code.
Reference: https://doi.org/10.1109/ACCESS.2022.3191665
Upstream commit: dfb9a981bfb0bfe0a0e388b8d572d798c70ab83e

Both estimators return unthresholded symmetric matrices. They do not use
true edge labels, sparsity penalties, coefficient clipping, or true weights.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid


@dataclass
class DirectFit:
    matrix: np.ndarray
    ranks: np.ndarray
    columns: int


def active_indices(omega, fraction=0.01, minimum=300):
    """Match the existing sample selector, retaining original time indices."""
    rms = np.sqrt(np.mean(np.asarray(omega) ** 2, axis=1))
    active = np.flatnonzero(rms > max(float(rms.max()) * fraction, 1e-9))
    if len(active) < minimum:
        active = np.sort(np.argsort(rms)[-minimum:])
    return active


def direct_full_state(theta, target):
    """Fit the same sine library and target as NetworkSINDy by dense LS.

    Averaging the independent directed estimates applies the same final
    undirected constraint as NetworkSINDy. The published DirectMethod does
    not perform this averaging; it is explicit shared benchmark processing.
    """
    theta, target = np.asarray(theta), np.asarray(target)
    if theta.shape != target.shape or theta.ndim != 2:
        raise ValueError('Theta and target must have equal (samples, nodes) shapes')
    n = theta.shape[1]
    raw = np.zeros((n, n))
    ranks = np.zeros(n, dtype=int)
    for i in range(n):
        others = np.arange(n) != i
        library = np.sin(theta[:, others] - theta[:, i, None])
        coef, _, ranks[i], _ = np.linalg.lstsq(library, target[:, i], rcond=None)
        raw[i, others] = coef
    matrix = (raw + raw.T) / 2
    np.fill_diagonal(matrix, 0)
    return DirectFit(matrix, ranks, n - 1)


def hidden_from_integrals(integrated_frequencies, target):
    """Solve the sine/cosine expansion using integrated frequency data.

    All 2*n columns, including the zero self-sine and constant self-cosine,
    match the authors' reference implementation. The undirected amplitudes
    are formed after symmetrizing the sine/cosine coefficients, as in (20).
    Averaging amplitudes instead would implement a different estimator.
    """
    phases, target = np.asarray(integrated_frequencies), np.asarray(target)
    if phases.shape != target.shape or phases.ndim != 2:
        raise ValueError('Integrated frequencies and target shapes differ')
    n = phases.shape[1]
    cos_initial = np.zeros((n, n))
    sin_initial = np.zeros((n, n))
    ranks = np.zeros(n, dtype=int)
    for i in range(n):
        differences = phases - phases[:, i, None]
        library = np.concatenate([np.sin(differences), np.cos(differences)], axis=1)
        coefficients, _, ranks[i], _ = np.linalg.lstsq(library, target[:, i], rcond=None)
        cos_initial[i] = coefficients[:n]
        sin_initial[i] = coefficients[n:]
    matrix = 0.5 * np.hypot(cos_initial + cos_initial.T,
                            sin_initial - sin_initial.T)
    np.fill_diagonal(matrix, 0)
    return DirectFit(matrix, ranks, 2 * n)


def schmidt_frequency_only(omega, target, dt, indices=None):
    """Infer couplings without reading measured angles or initial phases.

    Integrate the complete observed frequency record before selecting rows.
    Integrating a trimmed record would close discarded time gaps incorrectly.
    The supplied target is M*domega + D*omega - P, shared across methods.
    """
    if dt <= 0:
        raise ValueError('The sampling interval must be positive')
    integrated = cumulative_trapezoid(omega, dx=dt, axis=0, initial=0.0)
    if indices is not None:
        integrated, target = integrated[indices], np.asarray(target)[indices]
    return hidden_from_integrals(integrated, target)


def shared_otsu_threshold(matrix, bins=128):
    """Apply Otsu to absolute unordered-pair weights for every estimator.

    This is a shared secondary decision rule, not the reference program's
    threshold on all directed entries including the diagonal. The primary
    comparison retains the existing fixed decision thresholds.
    """
    values = np.abs(np.asarray(matrix)[np.triu_indices(len(matrix), 1)])
    if not np.isfinite(values).all() or not len(values):
        raise ValueError('Otsu requires finite off-diagonal weights')
    if np.ptp(values) == 0:
        return float(values[0])
    histogram, edges = np.histogram(values, bins=bins)
    probability = histogram / histogram.sum()
    weight = np.cumsum(probability)
    moment = np.cumsum(np.arange(bins) * probability)
    valid = (weight > 0) & (weight < 1)
    variance = np.full(bins, -np.inf)
    variance[valid] = (moment[-1] * weight[valid] - moment[valid]) ** 2 / (
        weight[valid] * (1 - weight[valid]))
    left = int(np.argmax(variance))
    right = bins - 1 - int(np.argmax(variance[::-1]))
    index = (left + right) // 2
    return float((edges[index] + edges[index + 1]) / 2)
