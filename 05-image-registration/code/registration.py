"""
registration.py - image registration routines shared by Part A and Part B
=========================================================================
Part A uses `register_region_affine`: Lucas-Kanade image alignment with an
affine warp, in the *inverse compositional* form (Baker & Matthews, "Lucas-
Kanade 20 years on", IJCV 2004), written from scratch with NumPy/OpenCV.

Problem: given a template T (a fixed-size square region of frame t centred
at a body joint c) and the next frame I (frame t+1), find the affine warp

        W(u; p) = c + [ 1+b11   b12  ] u + [ dx ]
                      [  b21   1+b22 ]     [ dy ]

(u = pixel offset inside the region) that minimises the sum of squared
differences  sum_u [ I(W(u; p)) - T(u) ]^2 .

Inverse compositional Gauss-Newton:
  * gradients, Jacobian and Hessian are computed ONCE on the template
    (steepest-descent images SD = grad T * dW/dp at p = 0),
  * each iteration: warp I with the current W, error e = I(W) - T,
    dp = H^-1 SD^T e, then update W <- W o W(dp)^-1.
  * coarse-to-fine over a Gaussian pyramid, started from a translation guess
    (here: the joint's own displacement from YOLO), so large motions such as
    a swinging wrist (20-40 px/frame) are still inside the basin of
    convergence of the linearisation.

Error metrics (see `ncc`, `rmse`):
  * NCC  - normalised cross-correlation, 1 = identical up to brightness gain
           and offset. Main metric: motion blur and shading change the
           contrast of a limb between frames, which SSD would count as error.
  * RMSE - square root of the mean SSD (grey levels), reported alongside
           because it is the quantity the Lucas-Kanade iterations minimise.
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------
# error metrics
# --------------------------------------------------------------------------
def ncc(a, b, mask=None):
    """Normalised cross-correlation of two equally-sized patches (optionally masked)."""
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    if mask is not None:
        m = mask.ravel() > 0
        a, b = a[m], b[m]
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def rmse(a, b, mask=None):
    d = a.astype(np.float64) - b.astype(np.float64)
    if mask is not None:
        d = d[mask > 0]
    return float(np.sqrt(np.mean(d * d)))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def pyramid(img, levels):
    """Gaussian pyramid (level 0 = full resolution), float32."""
    pyr = [img.astype(np.float32)]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _grid(half):
    r = np.arange(-half, half + 1, dtype=np.float32)
    ux, uy = np.meshgrid(r, r)
    return ux, uy


def sample(img, centre, M, half):
    """Values of `img` at W(u) = centre + M[:, :2] u + M[:, 2] for the region grid."""
    ux, uy = _grid(half)
    X = centre[0] + M[0, 0] * ux + M[0, 1] * uy + M[0, 2]
    Y = centre[1] + M[1, 0] * ux + M[1, 1] * uy + M[1, 2]
    return cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def warp_corners(centre, M, half):
    """Corners of the warped square (for drawing)."""
    c = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], np.float64)
    return centre + c @ M[:, :2].T + M[:, 2]


# --------------------------------------------------------------------------
# Part A: affine Lucas-Kanade on one region
# --------------------------------------------------------------------------
def register_region_affine(pyr_t, pyr_t1, centre, half, init_shift=(0.0, 0.0),
                           iters=60, eps=1e-3):
    """Register the (2*half+1)^2 region of frame t centred at `centre` to frame t+1.

    pyr_t, pyr_t1 : Gaussian pyramids of the two (grey, float32) frames
    centre        : (x, y) region centre in frame t (full-resolution pixels)
    init_shift    : translation guess (e.g. keypoint displacement)
    Returns M (2x3: [A | t], full resolution) and info dict.
    """
    L = len(pyr_t)
    M0 = np.array([[1.0, 0.0, init_shift[0]], [0.0, 1.0, init_shift[1]]])
    M = M0.copy()
    total_it = 0
    diverged = False
    for lev in range(L - 1, -1, -1):
        s = 2.0 ** lev
        h = max(6, int(round(half / s)))
        c = np.asarray(centre, np.float64) / s
        Ml = M.copy(); Ml[:, 2] /= s
        T = sample(pyr_t[lev], c, np.array([[1.0, 0, 0], [0, 1.0, 0]]), h)
        # template gradients (central differences on the template patch + 1 px border)
        Tb = sample(pyr_t[lev], c, np.array([[1.0, 0, 0], [0, 1.0, 0]]), h + 1)
        gx = 0.5 * (Tb[1:-1, 2:] - Tb[1:-1, :-2])
        gy = 0.5 * (Tb[2:, 1:-1] - Tb[:-2, 1:-1])
        ux, uy = _grid(h)
        # steepest-descent images for p = (b11, b12, b21, b22, dx, dy)
        SD = np.stack([gx * ux, gx * uy, gy * ux, gy * uy, gx, gy], -1).reshape(-1, 6).astype(np.float64)
        Hs = SD.T @ SD + 1e-6 * np.eye(6)
        Hinv = np.linalg.inv(Hs)
        for it in range(iters):
            Iw = sample(pyr_t1[lev], c, Ml, h)
            e = (Iw - T).ravel().astype(np.float64)
            dp = Hinv @ (SD.T @ e)
            if not np.all(np.isfinite(dp)):
                break
            Mdp = np.array([[1 + dp[0], dp[1], dp[4]], [dp[2], 1 + dp[3], dp[5]], [0, 0, 1]])
            M3 = np.vstack([Ml, [0, 0, 1]]) @ np.linalg.inv(Mdp)       # W <- W o W(dp)^-1
            Ml = M3[:2]
            total_it += 1
            if np.linalg.norm(dp[4:]) < eps and np.linalg.norm(dp[:4]) * h < eps:
                break
        Mn = Ml.copy(); Mn[:, 2] *= s
        # sanity check: a region that collapses, flips or runs away has left the
        # basin of convergence (textureless patch, occlusion, too much blur)
        det = np.linalg.det(Mn[:, :2]) if np.all(np.isfinite(Mn)) else np.nan
        if (not np.isfinite(det) or not 0.5 < det < 2.0
                or np.abs(Mn[:, :2] - np.eye(2)).max() > 0.6
                or np.linalg.norm(Mn[:, 2] - M0[:, 2]) > 1.5 * half):
            diverged = True
            break
        M = Mn
    if diverged:
        M = M0.copy()           # fall back to the translation guess
    else:
        # keep the converged warp only if it really lowers the SSD
        I0 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        T = sample(pyr_t[0], centre, I0, half)
        if rmse(T, sample(pyr_t1[0], centre, M, half)) > rmse(T, sample(pyr_t1[0], centre, M0, half)):
            diverged = True
            M = M0.copy()
    return M, dict(iterations=total_it, diverged=diverged)


def affine_decompose(A):
    """2x2 matrix -> rotation (deg), scales sx, sy and shear (QR-style)."""
    a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    sx = np.hypot(a, c)
    rot = np.degrees(np.arctan2(c, a))
    shear = (a * b + c * d) / max(sx * sx, 1e-12)
    sy = (a * d - b * c) / max(sx, 1e-12)
    return float(rot), float(sx), float(sy), float(shear)


# --------------------------------------------------------------------------
# Part B: affine Lucas-Kanade on a whole frame with a mask (camera ego-motion)
# --------------------------------------------------------------------------
def register_frame_affine_masked(pyr_t, pyr_t1, mask_t, mask_t1, init_shift=(0.0, 0.0),
                                 iters=40, eps=1e-3, robust=True):
    """Global affine warp between two frames, ignoring masked-out pixels.

    Same inverse-compositional Lucas-Kanade as `register_region_affine`, but the
    "region" is the whole frame (centred at the image centre) and every pixel
    has a weight
        w(x) = mask_t(x) * mask_t1(W(x)) * robust(e(x))
    mask = 0 on the moving foreground (YOLO boxes) and on static overlays
    (score bug, logo); a pixel only counts if it is background in BOTH frames.
    The optional Huber weights down-weight the few pixels the masks missed
    (a player YOLO did not detect, a moving shadow).
    Because the weights change every iteration, the weighted Hessian is
    rebuilt each iteration (still cheap: 6 x 6).

    pyr_t, pyr_t1   : Gaussian pyramids (grey float32)
    mask_t, mask_t1 : uint8 background masks (255 = use), full resolution
    Returns 2x3 M in "centred" form: W(x) = c + A (x - c) + t, and info dict
    (use `centred_to_standard` to get the usual x' = A x + b form).
    """
    L = len(pyr_t)
    H0, W0 = pyr_t[0].shape
    c0 = np.array([(W0 - 1) / 2.0, (H0 - 1) / 2.0])
    M = np.array([[1.0, 0.0, init_shift[0]], [0.0, 1.0, init_shift[1]]])
    total_it = 0
    for lev in range(L - 1, -1, -1):
        s = 2.0 ** lev
        T = pyr_t[lev]
        I = pyr_t1[lev]
        h, w = T.shape
        mt = cv2.resize(mask_t, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
        mt1 = cv2.resize(mask_t1, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
        c = c0 / s
        ux, uy = np.meshgrid(np.arange(w, dtype=np.float32) - c[0], np.arange(h, dtype=np.float32) - c[1])
        gx = cv2.Sobel(T, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(T, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        SD = np.stack([gx * ux, gx * uy, gy * ux, gy * uy, gx, gy], -1).reshape(-1, 6).astype(np.float64)
        Ml = M.copy(); Ml[:, 2] /= s
        for it in range(iters):
            X = (c[0] + Ml[0, 0] * ux + Ml[0, 1] * uy + Ml[0, 2]).astype(np.float32)
            Y = (c[1] + Ml[1, 0] * ux + Ml[1, 1] * uy + Ml[1, 2]).astype(np.float32)
            Iw = cv2.remap(I, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mw = cv2.remap(mt1, X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wgt = (mt * mw).ravel().astype(np.float64)
            e = (Iw - T).ravel().astype(np.float64)
            if robust:
                sel = wgt > 0
                sig = 1.4826 * np.median(np.abs(e[sel])) + 1e-6
                k = 1.345 * sig
                ae = np.abs(e)
                wgt = wgt * np.where(ae <= k, 1.0, k / np.maximum(ae, 1e-9))
            Hs = SD.T @ (SD * wgt[:, None]) + 1e-6 * np.eye(6)
            dp = np.linalg.solve(Hs, SD.T @ (wgt * e))
            Mdp = np.array([[1 + dp[0], dp[1], dp[4]], [dp[2], 1 + dp[3], dp[5]], [0, 0, 1]])
            Ml = (np.vstack([Ml, [0, 0, 1]]) @ np.linalg.inv(Mdp))[:2]
            total_it += 1
            if np.linalg.norm(dp[4:]) < eps and np.linalg.norm(dp[:4]) * max(h, w) / 2 < eps:
                break
        M = Ml.copy(); M[:, 2] *= s
    return M, dict(iterations=total_it, centre=c0)


def centred_to_standard(M, c):
    """W(x) = c + A (x - c) + t  ->  3x3 matrix of x' = A x + b."""
    A = M[:, :2]
    b = c + M[:, 2] - A @ c
    return np.array([[A[0, 0], A[0, 1], b[0]], [A[1, 0], A[1, 1], b[1]], [0, 0, 1.0]])
