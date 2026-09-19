"""
motion_compare.py
-----------------
Quantitative comparison of dense optical flow (Farneback) and block matching.

There is no ground-truth motion for these videos, so two complementary kinds
of measures are used:

1. AGREEMENT between the two estimators (at block resolution): the optical
   flow is averaged inside every block so both fields describe the same
   support, then
      * End-Point Error  EPE = || v_BM - v_OF ||            (pixels)
      * Angular Error    AE  = angle between (u,v,1) vectors (degrees,
        Barron et al. 1994 - well defined also for zero vectors)
   reported over all blocks and over "moving" blocks only (either method
   says |v| > 1 px), because static background dominates the average.

2. FIDELITY of each estimator on its own, by motion-compensated prediction:
   frame t is predicted by warping frame t+1 with the motion field,
      I_hat_t(x) = I_{t+1}(x + v(x)),
   and compared with the real frame t (PSNR, dB).  A better motion field
   gives a better prediction.  The zero-motion prediction (I_{t+1} itself)
   is the baseline.  This is exactly the criterion video codecs use for BM.
"""
import cv2
import numpy as np

from block_matching import block_vectors_to_dense


def flow_to_blocks(flow, block, nby, nbx):
    """Average a dense flow field inside each B x B block."""
    f = flow[:nby * block, :nbx * block]
    return cv2.resize(f, (nbx, nby), interpolation=cv2.INTER_AREA)


def angular_error_deg(a, b):
    """Barron angular error between 2D fields a, b (... x 2), in degrees."""
    num = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + 1.0
    den = np.sqrt((a ** 2).sum(-1) + 1.0) * np.sqrt((b ** 2).sum(-1) + 1.0)
    return np.degrees(np.arccos(np.clip(num / den, -1.0, 1.0)))


def warp_predict(nxt, flow):
    """Backward warp: prediction of frame t from frame t+1 and flow t->t+1."""
    H, W = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(nxt, gx + flow[..., 0], gy + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def compare_pair(prev, nxt, flow, bm_vec, block, margin, moving_thr=1.0, flow2=None):
    """All comparison numbers for one frame pair (dict)."""
    nby, nbx, _ = bm_vec.shape
    of_b = flow_to_blocks(flow, block, nby, nbx)

    epe = np.linalg.norm(bm_vec - of_b, axis=-1)
    ae = angular_error_deg(bm_vec, of_b)
    moving = (np.linalg.norm(bm_vec, axis=-1) > moving_thr) | \
             (np.linalg.norm(of_b, axis=-1) > moving_thr)

    # motion-compensated prediction (interior only, to ignore padding effects)
    H, W = prev.shape
    mask = np.zeros((H, W), bool)
    mask[margin:H - margin, margin:W - margin] = True
    bm_dense = block_vectors_to_dense(bm_vec, block, (H, W))
    p_of = warp_predict(nxt, flow)
    p_bm = warp_predict(nxt, bm_dense)

    extra = {}
    if flow2 is not None:           # optional second optical-flow method (DIS)
        f2_b = flow_to_blocks(flow2, block, nby, nbx)
        extra = dict(psnr_dis=psnr(prev, warp_predict(nxt, flow2), mask),
                     epe_dis_bm=float(np.linalg.norm(bm_vec - f2_b, axis=-1)[moving].mean())
                     if moving.any() else 0.0,
                     epe_dis_of=float(np.linalg.norm(of_b - f2_b, axis=-1)[moving].mean())
                     if moving.any() else 0.0)
    return dict(
        **extra,
        epe_all=float(epe.mean()),
        epe_moving=float(epe[moving].mean()) if moving.any() else 0.0,
        ae_all=float(ae.mean()),
        ae_moving=float(ae[moving].mean()) if moving.any() else 0.0,
        frac_moving=float(moving.mean()),
        mag_of=float(np.linalg.norm(of_b, axis=-1).mean()),
        mag_bm=float(np.linalg.norm(bm_vec, axis=-1).mean()),
        psnr_zero=psnr(prev, nxt, mask),
        psnr_of=psnr(prev, p_of, mask),
        psnr_bm=psnr(prev, p_bm, mask),
        epe_map=epe, of_blocks=of_b,
    )
