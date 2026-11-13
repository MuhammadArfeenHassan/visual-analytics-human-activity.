"""
icp.py - 2D Iterative Closest Point (rigid) and helpers, written from scratch
=============================================================================
Lecture S7, "Notes: Iterative Closest Point":
  source cloud P (moving), target cloud Q (fixed), unknown R, t:
      minimise over R, t   sum_i || R p_i + t - q_{c(i)} ||^2
  the correspondences c(i) are unknown -> ICP estimates them from the current alignment:
      A initialise (identity / coarse alignment)  B nearest-neighbour matches
      C best rigid transform for those matches (SVD / Kabsch)   D update & test, repeat
"""
import numpy as np


def rigid_fit(P, Q, w=None):
    """Least-squares rotation + translation mapping P onto Q (Kabsch/Umeyama, no scale)."""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mp = (w[:, None] * P).sum(0); mq = (w[:, None] * Q).sum(0)
    H = ((P - mp) * w[:, None]).T @ (Q - mq)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])     # no reflections
    R = Vt.T @ D @ U.T
    t = mq - R @ mp
    return R, t


def to_h(R, t):
    T = np.eye(3); T[:2, :2] = R; T[:2, 2] = t
    return T


def apply(T, P):
    return P @ T[:2, :2].T + T[:2, 2]


def icp(P, Q, max_iter=100, tol=1e-6, init="centroid", reject_factor=None):
    """Rigid ICP aligning source P (n,2) to target Q (m,2).

    init          : 'identity' or 'centroid' (pre-align the centroids = coarse alignment)
    reject_factor : optional distance cut-off (outlier rejection) = factor * median match distance
    Returns T (3x3, maps P into Q's frame), per-iteration history and the final matches.
    """
    T = np.eye(3)
    if init == "centroid":
        T[:2, 2] = Q.mean(0) - P.mean(0)
    D0 = np.linalg.norm(apply(T, P)[:, None] - Q[None], axis=2)
    # the quantity ICP minimises: RMS distance of every source point to its nearest target point
    hist = [dict(iter=0, rms_match_dist=float(np.sqrt(np.mean(D0.min(1) ** 2))), n_used=len(P))]   # after initialisation
    prev = np.inf
    for it in range(max_iter):
        Pc = apply(T, P)
        D = np.linalg.norm(Pc[:, None] - Q[None], axis=2)
        match = D.argmin(1)                                        # B: nearest neighbours
        d = D[np.arange(len(P)), match]
        keep = np.ones(len(P), bool)
        if reject_factor is not None:
            keep = d <= reject_factor * np.median(d) + 1e-9
        R, t = rigid_fit(Pc[keep], Q[match[keep]])                 # C: best rigid update
        T = to_h(R, t) @ T                                         # D: compose and test
        Dn = np.linalg.norm(apply(T, P)[:, None] - Q[None], axis=2).min(1)
        err = float(np.sqrt(np.mean(Dn[keep] ** 2)))
        hist.append(dict(iter=it + 1, rms_match_dist=err, n_used=int(keep.sum())))
        if abs(prev - err) < tol:
            break
        prev = err
    D = np.linalg.norm(apply(T, P)[:, None] - Q[None], axis=2)
    return T, hist, D.argmin(1)


def rotation_deg(T):
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def mpjpe(P, G):
    """Mean per joint position error (same units as the input, here pixels)."""
    return float(np.mean(np.linalg.norm(np.asarray(P) - np.asarray(G), axis=1)))
