"""
block_matching.py
-----------------
Part (ii): displacement (motion) field by block matching, implemented from
scratch with NumPy/OpenCV array operations.

Frame t-1 is cut into non-overlapping B x B blocks.  For every block we look
in frame t for the displacement (dx, dy) that minimises the Sum of Absolute
Differences

    SAD(dx, dy) = sum_{(x,y) in block} | I_{t-1}(x, y) - I_t(x + dx, y + dy) |

Two search strategies are provided:

1. block_matching_exhaustive  (baseline, used only to measure the cost)
   Tests every displacement in a (2p+1)^2 window.  Guaranteed to find the
   best match, but for p = 32 that is 4,225 candidates x 256 pixels
   = 1.08 million absolute differences PER BLOCK.

2. block_matching_hierarchical  (the method actually used)
   Coarse-to-fine search on a Gaussian image pyramid (down-sampling):
     * level 2 (1/4 size): blocks are 4x4 px and the motion is 4x smaller,
       so an exhaustive search of only +-p/4 px is needed
       (17^2 = 289 candidates x 16 px for p = 32);
     * level 1 (1/2 size): the coarse vector is doubled (up-sampling of the
       motion field) and refined by +-2 px (25 candidates x 64 px);
     * level 0 (full size): doubled again and refined by +-2 px
       (25 candidates x 256 px).
     * predictive step (full size): the zero vector and the 8 neighbours'
       vectors are also tested (+-1 px each), as video codecs do, to
       recover small fast objects that vanish at 1/4 size.
   Cost per block: 289*16 + 25*64 + 25*256 + 81*256 = 33,360 differences,
   i.e. ~32x fewer than exhaustive search, with the same +-32 px range
   (measured: ~0.33 s vs ~1.8 s per frame pair, within ~0.5 dB of the
   exhaustive prediction quality).
   Unlike three-step search it still searches the coarse level exhaustively,
   so it does not get trapped by the many local minima that repetitive
   textures (brick wall, floor plate, grass stripes) create.

Both use SAD (robust to a few outlier pixels, cheaper than squared error)
and a small penalty lambda*|v| that breaks ties towards the shortest vector.

Post-processing (noisy vectors): see `clean_vectors`.
"""
import math
import time

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Exhaustive search (baseline)
# --------------------------------------------------------------------------
def _exhaustive(prev, nxt, block, search, lam):
    """Full search, vectorised over displacements.

    For each candidate (dx, dy) the WHOLE frame t is shifted once and the
    absolute difference image is box-averaged per block (INTER_AREA resize
    by an integer factor = exact block mean).  So the Python loop runs over
    (2p+1)^2 shifts, not over blocks x shifts.
    Returns vectors (nby, nbx, 2) and the best mean-abs-difference per block.
    """
    H, W = prev.shape
    nby, nbx = H // block, W // block
    Hc, Wc = nby * block, nbx * block
    prev = prev[:Hc, :Wc]
    pad = cv2.copyMakeBorder(nxt[:Hc, :Wc], search, search, search, search,
                             cv2.BORDER_REPLICATE)
    best = np.full((nby, nbx), np.inf, np.float32)
    vec = np.zeros((nby, nbx, 2), np.float32)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            shifted = pad[search + dy: search + dy + Hc, search + dx: search + dx + Wc]
            cost = cv2.resize(cv2.absdiff(prev, shifted), (nbx, nby),
                              interpolation=cv2.INTER_AREA) + lam * math.hypot(dx, dy)
            better = cost < best
            best[better] = cost[better]
            vec[better] = (dx, dy)
    return vec, best


def block_matching_exhaustive(prev, nxt, block=16, search=32, lam=0.05):
    """Baseline full search at full resolution. Returns (vec, seconds)."""
    t0 = time.perf_counter()
    vec, _ = _exhaustive(prev.astype(np.float32), nxt.astype(np.float32),
                         block, search, lam)
    return vec, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Hierarchical (coarse-to-fine) search
# --------------------------------------------------------------------------
def _refine(prev, nxt, block, init, radius, max_disp, lam):
    """Refine per-block vectors `init` by an exhaustive +-radius search.

    Every block has its own centre (init), so the whole-frame shift trick
    cannot be used.  Instead, for each of the (2r+1)^2 offsets we GATHER the
    candidate block of frame t for all blocks at once with fancy indexing.
    """
    nby, nbx = init.shape[:2]
    pad = max_disp + radius + 1
    nxt_p = cv2.copyMakeBorder(nxt, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    # blocks of frame t-1 as an array (nby, nbx, B, B)
    ref = prev[:nby * block, :nbx * block].reshape(nby, block, nbx, block).transpose(0, 2, 1, 3)

    by = (np.arange(nby) * block)[:, None, None, None]        # block top rows
    bx = (np.arange(nbx) * block)[None, :, None, None]        # block left cols
    k = np.arange(block)
    ky, kx = k[None, None, :, None], k[None, None, None, :]

    best = np.full((nby, nbx), np.inf, np.float32)
    out = init.copy()
    for oy in range(-radius, radius + 1):
        for ox in range(-radius, radius + 1):
            cand = np.clip(init + (ox, oy), -max_disp, max_disp)      # (nby,nbx,2)
            yy = by + cand[..., 1][..., None, None].astype(int) + ky + pad
            xx = bx + cand[..., 0][..., None, None].astype(int) + kx + pad
            sad = np.abs(ref - nxt_p[yy, xx]).mean(axis=(2, 3))
            cost = sad + lam * np.hypot(cand[..., 0], cand[..., 1])
            better = cost < best
            best[better] = cost[better]
            out[better] = cand[better]
    return out, best


def block_matching_hierarchical(prev, nxt, block=16, search=32, levels=3,
                                radius=2, lam=0.05, predictive=True):
    """Coarse-to-fine block matching on a Gaussian pyramid.

    Parameters
    ----------
    prev, nxt : float32 grayscale frames t-1 and t (already smoothed)
    block     : block size at full resolution (must be divisible by 2^(levels-1))
    search    : maximum displacement at full resolution (+- px)
    levels    : pyramid levels (3 -> full, 1/2, 1/4)
    radius    : refinement radius at every finer level (+- px)
    lam       : zero-motion bias
    predictive: also test zero + neighbour vectors at full resolution

    Returns
    -------
    vec  : (H/B, W/B, 2) float32 block vectors (dx, dy) in full-res pixels
    info : dict(seconds, sad = best mean-abs-difference per block)
    """
    t0 = time.perf_counter()
    H, W = prev.shape
    nby, nbx = H // block, W // block
    prev = prev[:nby * block, :nbx * block].astype(np.float32)
    nxt = nxt[:nby * block, :nbx * block].astype(np.float32)

    # Gaussian pyramid: pyrDown = 5x5 Gaussian blur + drop every 2nd pixel.
    # The blur is essential: it is the anti-aliasing filter that keeps the
    # coarse levels from containing false (aliased) patterns.
    pyr_p, pyr_n = [prev], [nxt]
    for _ in range(levels - 1):
        pyr_p.append(cv2.pyrDown(pyr_p[-1]))
        pyr_n.append(cv2.pyrDown(pyr_n[-1]))

    # 1) coarsest level: small exhaustive search
    L = levels - 1
    s = 2 ** L
    vec, sad = _exhaustive(pyr_p[L], pyr_n[L], block // s, math.ceil(search / s), lam)

    # 2) finer levels: up-sample the vectors (x2) and refine locally
    for l in range(L - 1, -1, -1):
        s = 2 ** l
        vec = vec * 2
        vec, sad = _refine(pyr_p[l], pyr_n[l], block // s, vec, radius,
                           math.ceil(search / s), lam)

    # 3) predictive candidates at full resolution: a small, fast object (the
    #    thin barbell, a player's leg) may vanish in the 1/4-size image, so
    #    the coarse level can send its block to the wrong basin.  Like video
    #    codecs, we also test the zero vector and the 8 neighbours' vectors
    #    (each refined by +-1 px) and keep whichever has the lowest cost.
    if predictive:
        vec, sad = _predictive(prev, nxt, block, vec, sad, search, lam)

    return vec, dict(seconds=time.perf_counter() - t0, sad=sad)


def _predictive(prev, nxt, block, vec, sad, search, lam):
    nby, nbx = vec.shape[:2]
    cost = sad + lam * np.hypot(vec[..., 0], vec[..., 1])
    padv = np.pad(vec, ((1, 1), (1, 1), (0, 0)), mode="edge")
    cands = [np.zeros_like(vec)] + [padv[1 + dy:1 + dy + nby, 1 + dx:1 + dx + nbx]
                                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                                     if (dy, dx) != (0, 0)]
    for c in cands:
        c2, s2 = _refine(prev, nxt, block, c, 1, search, lam)
        cost2 = s2 + lam * np.hypot(c2[..., 0], c2[..., 1])
        better = cost2 < cost
        vec[better], sad[better], cost[better] = c2[better], s2[better], cost2[better]
    return vec, sad


def candidates_per_block(block, search, levels=3, radius=2, predictive=True):
    """Number of pixel differences per block (complexity, for the report)."""
    L = levels - 1
    s = 2 ** L
    coarse = (2 * math.ceil(search / s) + 1) ** 2 * (block // s) ** 2
    fine = sum((2 * radius + 1) ** 2 * (block // 2 ** l) ** 2 for l in range(L))
    pred = 9 * 9 * block ** 2 if predictive else 0      # 9 candidates x (3x3)
    return dict(exhaustive=(2 * search + 1) ** 2 * block ** 2,
                hierarchical=coarse + fine + pred)


# --------------------------------------------------------------------------
# Noisy vectors: detection and cleaning
# --------------------------------------------------------------------------
def _vector_median(vs):
    """Member of vs that minimises the summed distance to all others."""
    d = np.linalg.norm(vs[:, None] - vs[None], axis=2).sum(1)
    return vs[np.argmin(d)]


def block_sad(prev, nxt, block, vec):
    """Mean absolute difference of every block for a GIVEN vector field."""
    nby, nbx = vec.shape[:2]
    pad = int(np.abs(vec).max()) + 1
    nxt_p = cv2.copyMakeBorder(nxt.astype(np.float32), pad, pad, pad, pad,
                               cv2.BORDER_REPLICATE)
    ref = prev[:nby * block, :nbx * block].astype(np.float32) \
        .reshape(nby, block, nbx, block).transpose(0, 2, 1, 3)
    k = np.arange(block)
    yy = (np.arange(nby) * block)[:, None, None, None] + vec[..., 1][..., None, None].astype(int) \
        + k[None, None, :, None] + pad
    xx = (np.arange(nbx) * block)[None, :, None, None] + vec[..., 0][..., None, None].astype(int) \
        + k[None, None, None, :] + pad
    return np.abs(ref - nxt_p[yy, xx]).mean(axis=(2, 3))


def clean_vectors(vec, prev, nxt, block, rel_tol=0.10, abs_tol=1.0, iters=2):
    """SAD-aware vector-median filtering of noisy block vectors.

    Noisy vectors appear where the SAD surface has several (almost) equally
    good minima: flat regions (wall, grass: aperture problem) and repetitive
    textures (bricks, floor plate).  There the SAD-optimal vector is just a
    random pick among near-ties.  A plain median filter would also destroy
    correct vectors at motion boundaries (the bar, the kettlebell).

    Rule: for each block, take the vector median of its 3x3 neighbourhood.
    Replace the block's vector by it ONLY IF it matches almost as well:
        SAD(median) <= (1 + rel_tol) * SAD(own) + abs_tol
    i.e. among near-equally good matches, prefer the one consistent with the
    neighbours (a smoothness prior); a clearly better own match is kept.
    The vector median never invents a vector no neighbour has.

    Returns (cleaned vectors, fraction of blocks changed).
    """
    nby, nbx, _ = vec.shape
    out = vec.copy()
    for _ in range(iters):
        med = np.empty_like(out)
        for y in range(nby):
            for x in range(nbx):
                y0, y1, x0, x1 = max(0, y - 1), min(nby, y + 2), max(0, x - 1), min(nbx, x + 2)
                med[y, x] = _vector_median(out[y0:y1, x0:x1].reshape(-1, 2))
        sad_own = block_sad(prev, nxt, block, out)
        sad_med = block_sad(prev, nxt, block, med)
        ok = (sad_med <= (1 + rel_tol) * sad_own + abs_tol) & \
             (np.linalg.norm(med - out, axis=-1) > 0.5)
        if not ok.any():
            break
        out[ok] = med[ok]
    changed = float(np.mean(np.linalg.norm(out - vec, axis=-1) > 0.5))
    return out, changed


def upsample_vectors(vec, block, shape):
    """Block field -> per-pixel field (up-sampling) for the heatmap.

    Bilinear interpolation between block centres gives a smooth per-pixel
    displacement map (nearest-neighbour would show the block grid).
    """
    H, W = shape
    nby, nbx = vec.shape[:2]
    dense = cv2.resize(vec, (nbx * block, nby * block), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((H, W, 2), np.float32)
    out[:dense.shape[0], :dense.shape[1]] = dense
    return out
