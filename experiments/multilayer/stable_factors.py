"""Fix the coordinate freedom in the near-null singular directions of low-rank initializers."""
import numpy as np


def stable_factors(u, singular, vh, basis, residual, rank, relative_cutoff=1e-4):
    """Return A[in,r] and B[r,out] in the input gradient's floating-point precision."""
    singular = np.asarray(singular)
    left = np.asarray(u)[:, :rank]
    right = np.asarray(vh)[:rank]
    available = int(np.sum(singular[:rank] > singular[0] * relative_cutoff)) if singular[0] > 0 else 0
    a = np.empty((left.shape[0], rank), dtype=np.float64)
    b = np.empty((rank, right.shape[1]), dtype=np.float64)
    a[:, :available] = left[:, :available]
    b[:available] = right[:available] * singular[:available, None]
    if available < rank:
        # Use the same set of coordinate axes on each backend. Inputs and decompositions stay independent.
        protect = np.asarray(basis, dtype=np.float64)
        used = available
        for index in range(left.shape[0]):
            candidate = np.zeros(left.shape[0], dtype=np.float64)
            candidate[index] = 1.
            for _ in range(2):
                candidate -= protect @ (protect.T @ candidate)
                candidate -= a[:, :used] @ (a[:, :used].T @ candidate)
            norm = np.linalg.norm(candidate)
            if norm <= 1e-4:
                continue
            a[:, used] = candidate / norm
            used += 1
            if used == rank:
                break
        if used < rank:
            raise ValueError("The available unprotected space is smaller than the requested adapter rank")
        b[available:] = a[:, available:].T @ np.asarray(residual, dtype=np.float64)
    anchors = np.argmax(np.abs(a), axis=0)
    signs = np.where(a[anchors, np.arange(rank)] < 0, -1., 1.)
    dtype = np.asarray(residual).dtype
    return np.asarray(a * signs, dtype=dtype), np.asarray(b * signs[:, None], dtype=dtype)

