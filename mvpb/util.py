# -*- coding: utf-8 -*-

import torch
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score


# Bounds that rely on the binary-classification identity Gibbs = e + d/2 (Cor. 2.8, 2.10, Th. 3.1):
# 4 Gibbs - 2 d and the C-bound are not valid upper bounds in multiclass classification.
BINARY_ONLY_BOUNDS = frozenset({'DIS', 'DIS_inv', 'Cbound'})


def check_binary_only_bound(bound, classes):
    """Raise a ValueError when a binary-only bound is requested for a multiclass problem."""
    if bound in BINARY_ONLY_BOUNDS and classes is not None and len(classes) > 2:
        raise ValueError(f"The {bound} bound is only valid for binary classification "
                         f"({len(classes)} classes given).")


def uniform_distribution(size):
    """
    Generate a uniform distribution of a given size.
    Args:
        size (int): The size of the distribution.
    Returns:
        torch.Tensor: The uniform distribution.
    """
    return torch.full((size,), 1/size)

def risk(preds, targs):
    """
    Calculate the risk of a prediction.

    Args:
        preds (array-like): The predicted values.
        targs (array-like): The target values.

    Returns:
        float: The risk value, calculated as 1.0 minus the accuracy score.
    """
    assert(preds.shape == targs.shape)
    return 1.0 - accuracy_score(targs, preds)

def mv_preds(posterior, preds):
    """
    Compute the multiview predictions based on the hyper-posterior probabilities and the predictions in each view.

    Args:
        posterior (numpy.ndarray): The posterior probabilities of shape (m,).
        preds (numpy.ndarray): The predictions of shape (n, m), where n is the number of samples and m is the number of views.

    Returns:
        numpy.ndarray: The multiview majority vote predictions of shape (n,).

    Raises:
        AssertionError: If the number of columns in `preds` is not equal to the number of elements in `posterior`.
    """

    m = posterior.shape[0]
    preds = np.transpose(preds)
    assert(preds.shape[1] == m)
    n = preds.shape[0]

    tr = np.min(preds)
    preds -= tr

    results = np.zeros(n)
    for i,pl in enumerate(preds):
        results[i] = np.argmax(np.bincount(pl, weights=posterior))
    return results+tr

def MV_preds(rho, qs, preds):
    """
    Compute the Multi-view predictions using the given weights and predictions.

    Args:
        rho (numpy.ndarray):  The hyper-posterior probabilities of shape (nb_views,).
        qs (numpy.ndarray): The posterior probabilities of shape (nb_views, nb_estimators).
        preds (list): The list of prediction arrays for each view.

    Returns:
        numpy.ndarray: The Multi-view predictions.

    Raises:
        AssertionError: If the shape of the predictions array is not valid.

    """
    rho_qs = qs * rho[:, np.newaxis]
    rho_qs = rho_qs.flatten()
    m = rho_qs.shape[0]
    preds = np.concatenate(preds, axis=0)
    
    preds = np.transpose(preds)
    
    assert(preds.shape[1] == m)
    # if rho_qs.sum() != 1:
    #     print(f"\t\t\t {rho_qs.sum()=}")
    # assert(rho_qs.sum() == 1)
    n = preds.shape[0]

    
    tr = np.min(preds)
    preds -= tr

    results = np.zeros(n)
    for i,pl in enumerate(preds):
        results[i] = np.argmax(np.bincount(pl, weights=rho_qs))
    return results+tr

def _gram(A):
    """
    Exact pairwise counts A @ A.T for a 0/1 matrix A of shape (T, n).
    float32 accumulation is exact for integer counts below 2**24 (n < 16.7M).
    """
    A = np.ascontiguousarray(A, dtype=np.float32)
    assert A.shape[1] < 2 ** 24, "too many samples for exact float32 counting"
    return (A @ A.T).astype(np.float64)


def pairwise_counts(preds, targs=None, mask=None):
    """
    Exact per-voter and per-pair counts for T voters on n points.

    Args:
        preds (numpy.ndarray): (T, n) predictions.
        targs (numpy.ndarray or None): (n,) labels. If None, only disagreements are computed.
        mask (numpy.ndarray or None): (T, n) boolean, True where the point may be used for the
            voter (e.g. out-of-bag). None means all points are usable.

    Returns:
        dict with keys
          'n1'    (T,)   number of usable points per voter,
          'n2'    (T, T) number of points usable by both voters of a pair,
          'dis'   (T, T) number of those points where the two voters disagree,
        and, when targs is given,
          'err'   (T,)   number of usable points misclassified by the voter,
          'joint' (T, T) number of points usable by both and misclassified by both.
    """
    preds = np.asarray(preds)
    T, n = preds.shape
    if mask is None:
        M = True  # every voter and every pair uses all n examples
        out = {'n1': np.full(T, n, dtype=np.float64), 'n2': np.full((T, T), n, dtype=np.float64)}
    else:
        M = np.asarray(mask, dtype=bool)
        out = {'n1': M.sum(axis=1).astype(np.float64), 'n2': _gram(M)}
    agree = np.zeros((T, T))
    for c in np.unique(preds):
        agree += _gram((preds == c) & M)
    out['dis'] = out['n2'] - agree
    if targs is not None:
        E = (preds != np.asarray(targs)[None, :]) & M
        out['err'] = E.sum(axis=1).astype(np.float64)
        out['joint'] = _gram(E)
    return out


class CountsCache:
    """
    Small LRU cache of `pairwise_counts` results, keyed by the identity of the input arrays.
    The cache keeps a reference to the arrays it was computed on, so that an id cannot be reused
    by another object while the entry is alive. Counts do not depend on the posterior, so they can
    be shared by every bound optimized/evaluated on the same data.
    """

    def __init__(self, maxsize=4):
        self.maxsize = maxsize
        self._entries = []  # list of (key, refs, value)

    @staticmethod
    def key(arrays, labels):
        return tuple((id(a), np.shape(a)) for a in arrays) + ((id(labels), np.shape(labels)) if labels is not None else (None,))

    def get(self, arrays, labels):
        k = self.key(arrays, labels)
        for i, (kk, _, v) in enumerate(self._entries):
            if kk == k:
                self._entries.append(self._entries.pop(i))
                return v
        return None

    def put(self, arrays, labels, value):
        k = self.key(arrays, labels)
        self._entries.append((k, (list(arrays), labels), value))
        if len(self._entries) > self.maxsize:
            self._entries.pop(0)


def safe_divide(num, den):
    """num / den elementwise, 0 where den == 0 (no uninitialised memory)."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den != 0)


# Statistics (and therefore sample sizes) needed by each bound: g = Gibbs risk, e = joint error, d = disagreement.
BOUND_NEEDS = {
    'Uniform': 'g', 'PBkl': 'g', 'PBkl_inv': 'g',
    'TND': 'e', 'TND_inv': 'e',
    'TND_DIS': 'ed', 'TND_DIS_inv': 'ed',
    'DIS': 'gd', 'DIS_inv': 'gd', 'Cbound': 'gd',
    'C_TND': 'ge',
}


def to_view_blocks(mat, num_views, num_estimators):
    """
    Reshape a (V*M, V*M) pairwise matrix indexed by (view*M + voter) into (V, V, M, M) blocks,
    block [i, j][k, l] being the pair (voter k of view i, voter l of view j).
    """
    return mat.reshape(num_views, num_estimators, num_views, num_estimators).transpose(0, 2, 1, 3)


def disagreements(preds):
    """
    Calculates the pairwise disagreements between predictions.

    Args:
        preds (numpy.ndarray): A 2D array of shape (m, n) containing the predictions.

    Returns:
        numpy.ndarray: A 2D array of shape (m, m) containing the pairwise disagreements.
    """
    return pairwise_counts(preds)['dis']

def multiview_disagreements(preds):
    """
    Calculates the multiview pairwise disagreements between predictions.

    Args:
        preds (numpy.ndarray): A 3D array of shape (num_views, num_estimators_per_view, num_samples)
                                containing the predictions for each view.

    Returns:
        numpy.ndarray: A 3D array of shape (num_views, num_views, num_estimators_per_view) containing
                        the multiview pairwise disagreements.
    """
    num_views, num_estimators, n = preds.shape
    # Full (V*M, V*M) matrix: for i != j the block (i, j) is NOT symmetric in (k, l),
    # and the block (j, i) is the transpose of the block (i, j).
    counts = pairwise_counts(preds.reshape(num_views * num_estimators, n))
    return to_view_blocks(counts['dis'], num_views, num_estimators)

def joint_errors(preds, targs):
    """
    Calculate the joint errors between multiple prediction vectors.

    Args:
        preds (numpy.ndarray): The prediction vectors, where each row represents a prediction vector.
        targs (numpy.ndarray): The target vectors, where each row represents a target vector.

    Returns:
        numpy.ndarray: The joint errors matrix, where each element represents the joint error between two prediction vectors.
    """
    return pairwise_counts(preds, targs)['joint']

def multiview_joint_errors(preds, targs):
    """
    Calculate the multiview joint errors between multiple prediction vectors.

    Args:
        preds (numpy.ndarray): The prediction vectors, where each row represents a prediction vector.
        targs (numpy.ndarray): The target vectors, where each row represents a target vector.

    Returns:
        numpy.ndarray: The joint errors matrix, where each element represents the joint error between two prediction vectors.
    """
    num_views, num_estimators, n = preds.shape
    # Full (V*M, V*M) matrix: for i != j the block (i, j) is NOT symmetric in (k, l),
    # and the block (j, i) is the transpose of the block (i, j).
    counts = pairwise_counts(preds.reshape(num_views * num_estimators, n), targs)
    return to_view_blocks(counts['joint'], num_views, num_estimators)


