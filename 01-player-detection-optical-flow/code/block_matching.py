"""
block_matching.py
-----------------
Block-based motion estimation (the "motion" in the assignment), implemented
from scratch.

For every non-overlapping B x B block of frame t we search, inside a
(2p+1) x (2p+1) window of frame t+1, the displacement (dx, dy) that minimises
the Sum of Absolute Differences (SAD):

    SAD(dx, dy) = sum_{(x,y) in block} | I_t(x, y) - I_{t+1}(x+dx, y+dy) |

Design choices (justified in the report):
  * EXHAUSTIVE (full) search instead of three-step / diamond search: it is
    guaranteed to find the global SAD minimum inside the window.  Fast
    searches assume a unimodal SAD surface, which is false on the repetitive
    brick wall and the striped grass (many local minima).
  * SAD instead of MSE: same minimiser for Gaussian noise but less sensitive
    to the few outlier pixels (specular highlights, compression artefacts).
  * Vectorised over displacements: for each (dx, dy) the whole frame is
    shifted once and the SAD of every block is obtained with a box
    down-sampling (cv2.resize INTER_AREA = block mean), so the
    (2p+1)^2 loop is over shifts, not over blocks x shifts.
  * Zero-motion bias: a tiny penalty lambda*|v| breaks ties in favour of the
    shortest vector (flat blocks otherwise get random vectors).
  * Post-processing (optional, "regularised" BM): blocks with too little
    texture cannot be matched reliably (aperture problem); their vectors are
    replaced by the vector median of textured neighbours, and a 3x3 vector
    median filter removes isolated outliers.
"""
import time

import cv2
import numpy as np


def block_matching(prev, nxt, block=16, search=16, lam=0.05, regularize=True,
                   tex_thr=4.0):
    """Full-search SAD block matching.

    Parameters
    ----------
    prev, nxt : float32 H x W grayscale frames t and t+1 (already smoothed)
    block     : block size B (pixels)
    search    : search range p (pixels) -> window (2p+1)^2
    lam       : zero-motion bias (SAD units per pixel of displacement)
    regularize: apply texture-confidence fill + vector median filter
    tex_thr   : std. dev. of intensity below which a block is "flat"

    Returns
    -------
    vec  : (H/B) x (W/B) x 2 float32 motion vectors (dx, dy), same convention
           as Farneback flow: prev(block) ~ next(block + v)
    info : dict with the best SAD per block, texture map and runtime
    """
    t0 = time.perf_counter()
    H, W = prev.shape
    nby, nbx = H // block, W // block
    Hc, Wc = nby * block, nbx * block
    prev = prev[:Hc, :Wc].astype(np.float32)
    nxt = nxt.astype(np.float32)

    # Pad frame t+1 so that every shifted window exists.  Border pixels are
    # replicated; blocks at the image border can still find a match.
    pad = cv2.copyMakeBorder(nxt[:Hc, :Wc], search, search, search, search,
                             cv2.BORDER_REPLICATE)

    best = np.full((nby, nbx), np.inf, np.float32)
    vec = np.zeros((nby, nbx, 2), np.float32)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            shifted = pad[search + dy: search + dy + Hc, search + dx: search + dx + Wc]
            diff = cv2.absdiff(prev, shifted)
            # mean over each B x B block (INTER_AREA with an integer factor
            # is an exact box average) -> mean absolute difference = SAD/B^2
            cost = cv2.resize(diff, (nbx, nby), interpolation=cv2.INTER_AREA)
            cost = cost + lam * np.hypot(dx, dy)
            better = cost < best
            best[better] = cost[better]
            vec[better] = (dx, dy)

    # texture (local contrast) of every block: std of intensities
    mean = cv2.resize(prev, (nbx, nby), interpolation=cv2.INTER_AREA)
    mean_sq = cv2.resize(prev * prev, (nbx, nby), interpolation=cv2.INTER_AREA)
    texture = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

    raw = vec.copy()
    if regularize:
        vec = _regularize(vec, texture, tex_thr)

    return vec, dict(sad=best, texture=texture, raw=raw,
                     seconds=time.perf_counter() - t0, block=block, search=search)


def _vector_median(vs):
    """Vector median: the member minimising the sum of distances to others."""
    d = np.linalg.norm(vs[:, None] - vs[None], axis=2).sum(1)
    return vs[np.argmin(d)]


def _regularize(vec, texture, tex_thr):
    """Texture-confidence fill + 3x3 vector median filter.

    1. Flat blocks (std < tex_thr): SAD is ~constant over the window, so the
       winning vector is meaningless -> take the vector median of textured
       blocks in the 5x5 neighbourhood (or keep it if none exist).
    2. 3x3 vector median over all blocks: motion fields are piecewise smooth,
       so a single vector disagreeing with all 8 neighbours is an outlier
       (typical on the periodic brick wall).
    """
    nby, nbx, _ = vec.shape
    out = vec.copy()
    flat = texture < tex_thr
    for y in range(nby):
        for x in range(nbx):
            if flat[y, x]:
                y0, y1, x0, x1 = max(0, y - 2), min(nby, y + 3), max(0, x - 2), min(nbx, x + 3)
                ok = ~flat[y0:y1, x0:x1]
                if ok.any():
                    out[y, x] = _vector_median(vec[y0:y1, x0:x1][ok])
    res = out.copy()
    for y in range(nby):
        for x in range(nbx):
            y0, y1, x0, x1 = max(0, y - 1), min(nby, y + 2), max(0, x - 1), min(nbx, x + 2)
            res[y, x] = _vector_median(out[y0:y1, x0:x1].reshape(-1, 2))
    return res


def block_vectors_to_dense(vec, block, shape):
    """Nearest-neighbour upsampling of the block field to a per-pixel field."""
    H, W = shape
    dense = np.repeat(np.repeat(vec, block, 0), block, 1)
    out = np.zeros((H, W, 2), np.float32)
    h, w = min(H, dense.shape[0]), min(W, dense.shape[1])
    out[:h, :w] = dense[:h, :w]
    return out


def draw_block_vectors(frame, vec, block, scale=2.0, color=(0, 0, 255), min_mag=0.5,
                       stride=1):
    """Arrow at the centre of every `stride`-th block (classic BM plot)."""
    out = frame.copy()
    nby, nbx, _ = vec.shape
    for by in range(0, nby, stride):
        for bx in range(0, nbx, stride):
            dx, dy = vec[by, bx]
            if np.hypot(dx, dy) < min_mag:
                continue
            cx, cy = bx * block + block // 2, by * block + block // 2
            cv2.arrowedLine(out, (cx, cy), (int(cx + scale * dx), int(cy + scale * dy)),
                            color, 1, cv2.LINE_AA, tipLength=0.3)
    return out
