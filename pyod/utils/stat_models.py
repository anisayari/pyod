# -*- coding: utf-8 -*-
""" A collection of statistical models
"""
# Author: Yue Zhao <yuezhao@cs.toronto.edu>
# License: BSD 2 clause

from __future__ import division
from __future__ import print_function

import numpy as np
from numba import njit
from scipy.stats import pearsonr
from sklearn.utils.validation import check_array
# noinspection PyProtectedMember
from sklearn.utils.validation import check_consistent_length


def pairwise_distances_no_broadcast(X, Y):
    """Utility function to calculate row-wise euclidean distance of two matrix.
    Different from pair-wise calculation, this function would not broadcast.

    For instance, X and Y are both (4,3) matrices, the function would return
    a distance vector with shape (4,), instead of (4,4).

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
        First input samples

    Y : array of shape (n_samples, n_features)
        Second input samples

    Returns
    -------
    distance : array of shape (n_samples,)
        Row-wise euclidean distance of X and Y
    """
    # Promote integer inputs before subtraction. For example,
    # uint8(0) - uint8(255) wraps to 1 without promotion.
    X = check_array(X, dtype=np.float64)
    Y = check_array(Y, dtype=np.float64)

    if X.shape[0] != Y.shape[0] or X.shape[1] != Y.shape[1]:
        raise ValueError("pairwise_distances_no_broadcast function receive"
                         "matrix with different shapes {0} and {1}".format(
            X.shape, Y.shape))
    return _pairwise_distances_no_broadcast_helper(X, Y)


@njit
def _pairwise_distances_no_broadcast_helper(X, Y):  # pragma: no cover
    """Internal function for calculating the distance with numba. Do not use.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
        First input samples

    Y : array of shape (n_samples, n_features)
        Second input samples

    Returns
    -------
    distance : array of shape (n_samples,)
        Intermediate results. Do not use.

    """
    distances = np.empty(X.shape[0])
    for row in range(X.shape[0]):
        length = 0.
        for col in range(X.shape[1]):
            length = np.hypot(length, X[row, col] - Y[row, col])
        distances[row] = length
    return distances


def _normalized_rows(mat, weights):
    """Center and normalize once, then correlate pairs with dot products."""
    rows = check_array(mat, dtype=np.float64, ensure_min_features=2)
    if weights is None:
        weights = np.ones(rows.shape[1])
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim == 2 and weights.shape[1] == 1:
            weights = weights.ravel()
        if weights.ndim != 1:
            raise ValueError("Provide one weight per feature")
        check_consistent_length(rows.T, weights)
        if (not np.isfinite(weights).all() or np.any(weights < 0)
                or not np.any(weights > 0)):
            raise ValueError("Weights must be finite, nonnegative and have positive sum")
        if np.any(weights == 0):
            active = weights > 0
            rows = rows[:, active]
            weights = weights[active]

    # Scaling by a positive constant leaves Pearson correlation unchanged.
    # Do this before summation to avoid overflow with large inputs.
    weights = weights / weights.max()
    weights /= weights.sum()
    scales = np.max(np.abs(rows), axis=1, keepdims=True)
    scaled = rows / np.where(scales > 0, scales, 1.)
    centered = (scaled - scaled.dot(weights)[:, None]) * np.sqrt(weights)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    # Exact constants can acquire tiny residuals through weighted rounding.
    undefined = (np.ptp(scaled, axis=1) == 0) | (norms.ravel() == 0)
    norms[undefined] = np.nan
    return centered / norms


def wpearsonr(x, y, w=None):
    """Utility function to calculate the weighted Pearson correlation of two
    samples.

    See https://stats.stackexchange.com/questions/221246/such-thing-as-a-weighted-correlation
    for more information

    Parameters
    ----------
    x : array, shape (n,)
        Input x.

    y : array, shape (n,)
        Input y.

    w : array, shape (n,)
        Weights w.

    Returns
    -------
    scores : float or tuple
        With weights, return a coefficient in [-1, 1], or NaN for a
        constant input. Without weights preserve scipy's (r, p) result.
    """
    if w is None:
        return pearsonr(x, y)
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected one-dimensional samples")
    check_consistent_length(x, y)
    rows = _normalized_rows([x, y], w)
    return float(np.clip(rows[0].dot(rows[1]), -1., 1.))


def pearsonr_mat(mat, w=None):
    """Utility function to calculate pearson matrix (row-wise).

    Parameters
    ----------
    mat : numpy array of shape (n_samples, n_features)
        Input matrix.

    w : numpy array of shape (n_features,)
        One finite nonnegative weight per feature, with positive sum.

    Returns
    -------
    pear_mat : numpy array of shape (n_samples, n_samples)
        Row-wise Pearson correlations. The diagonal is one. Off-diagonal
        entries involving a constant row are undefined (NaN).
    """
    rows = _normalized_rows(mat, w)
    correlations = rows.dot(rows.T)
    np.clip(correlations, -1., 1., out=correlations)
    np.fill_diagonal(correlations, 1.)
    return correlations
