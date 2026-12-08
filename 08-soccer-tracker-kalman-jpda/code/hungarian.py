"""
hungarian.py - the Hungarian (Kuhn-Munkres) algorithm, written from scratch
===========================================================================
Follows the steps of Lecture S9:
  1 build the cost matrix            2 make it square with dummy rows / columns
  3 row reduction                    4 column reduction
  5 cover all zeros with the minimum number of lines
  6 if fewer than n lines: subtract the smallest uncovered value from the uncovered
    entries and add it at the intersections, go to 5
  7 select n independent zeros -> minimum-cost one-to-one assignment

Steps 5-7 are implemented with the classic Munkres "star / prime" bookkeeping, which finds
the minimum line cover and the independent zeros at the same time. O(n^3).

assign(C, max_cost) adds the "dummy nodes" of the lecture: a track (row) may stay
unmatched and a detection (column) may stay unmatched at cost max_cost, so a pair whose
cost is above max_cost (or gated out = inf) is never forced together.
"""
import numpy as np


def munkres(cost):
    """Minimum-cost assignment for a square matrix. Returns col index for each row."""
    C = np.array(cost, dtype=float)
    n = C.shape[0]
    # steps 3-4: row and column reduction
    C -= C.min(axis=1, keepdims=True)
    C -= C.min(axis=0, keepdims=True)
    starred = np.zeros((n, n), bool)
    primed = np.zeros((n, n), bool)
    row_cov = np.zeros(n, bool)
    col_cov = np.zeros(n, bool)
    eps = 1e-12
    # star one zero per row/column where possible (initial independent zeros)
    for i in range(n):
        for j in range(n):
            if abs(C[i, j]) < eps and not row_cov[i] and not col_cov[j]:
                starred[i, j] = True
                row_cov[i] = col_cov[j] = True
    row_cov[:] = False
    col_cov[:] = False

    while True:
        # step 5: cover every column that contains a starred zero
        col_cov = starred.any(axis=0)
        if col_cov.sum() >= n:                      # n independent zeros -> done (step 7)
            break
        while True:
            # find an uncovered zero
            Z = (np.abs(C) < eps) & ~row_cov[:, None] & ~col_cov[None, :]
            if not Z.any():
                # step 6: no uncovered zero -> adjust the matrix
                m = C[~row_cov][:, ~col_cov].min()
                C[~row_cov] -= m                     # subtract from uncovered rows
                C[:, col_cov] += m                   # add back on covered columns (intersections get +m)
                continue
            i, j = np.argwhere(Z)[0]
            primed[i, j] = True
            sc = np.where(starred[i])[0]
            if len(sc):                              # a starred zero in this row: cover row, uncover its column
                row_cov[i] = True
                col_cov[sc[0]] = False
                continue
            # augmenting path of alternating primed / starred zeros starting at (i, j)
            path = [(i, j)]
            while True:
                r = np.where(starred[:, path[-1][1]])[0]
                if not len(r):
                    break
                path.append((r[0], path[-1][1]))
                c = np.where(primed[path[-1][0]])[0][0]
                path.append((path[-1][0], c))
            for (a, b) in path:
                starred[a, b] = not starred[a, b]
            primed[:] = False
            row_cov[:] = False
            break
    return np.argmax(starred, axis=1)


def assign(C, max_cost):
    """Rectangular assignment with dummy nodes.
    C: (n_tracks, n_dets) cost, inf = impossible (gated out).
    Returns (matches [(i, j)], unmatched_rows, unmatched_cols)."""
    C = np.asarray(C, float)
    n, m = C.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    big = max_cost * 10 + 1.0
    N = n + m
    M = np.full((N, N), big)
    M[:n, :m] = np.where(np.isfinite(C), np.minimum(C, big), big)
    M[:n, m:] = np.where(np.eye(n, n, dtype=bool), max_cost, big)     # track i -> its dummy column
    M[n:, :m] = np.where(np.eye(m, m, dtype=bool), max_cost, big)     # detection j -> its dummy row
    M[n:, m:] = 0.0                                                   # dummy-dummy
    col = munkres(M)
    matches = [(i, col[i]) for i in range(n) if col[i] < m and C[i, col[i]] <= max_cost]
    mr = {i for i, _ in matches}
    mc = {j for _, j in matches}
    return matches, [i for i in range(n) if i not in mr], [j for j in range(m) if j not in mc]


if __name__ == "__main__":
    # self-test against brute force and the lecture example
    import itertools
    ex = np.array([[2, 0, 2], [1, 0, 5], [0, 0, 0]])
    print("lecture example ->", munkres(ex), "cost", ex[range(3), munkres(ex)].sum())
    rng = np.random.default_rng(0)
    for t in range(300):
        n = rng.integers(1, 7)
        A = rng.integers(0, 20, (n, n)).astype(float)
        best = min(sum(A[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        got = A[range(n), munkres(A)].sum()
        assert abs(best - got) < 1e-9, (A, best, got)
    print("300 random matrices: identical to brute force")
