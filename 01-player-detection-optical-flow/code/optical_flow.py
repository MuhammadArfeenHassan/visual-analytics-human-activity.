"""
optical_flow.py
---------------
Dense optical flow with the Farneback (2003) polynomial-expansion method.

Why Farneback (and not Lucas-Kanade / Horn-Schunck / TV-L1)?
  * DENSE: it returns a vector for every pixel, so it can be compared
    one-to-one with the (also dense, block-wise) block-matching field.
    Pyramidal Lucas-Kanade is sparse (only at corners), which leaves the
    homogeneous grass and the plain red wall without any estimate.
  * PYRAMIDAL: it estimates large displacements coarse-to-fine.  The
    kettlebell / barbell and the players' legs move 10-25 px per frame at the
    working resolution, beyond the ~1-2 px validity range of the first-order
    Taylor expansion used by single-scale differential methods.
  * LOCAL-GLOBAL balance: the Gaussian-weighted neighbourhood (poly_n /
    poly_sigma / winsize) regularises the aperture problem without the global
    over-smoothing of Horn-Schunck, and it runs in real time on CPU
    (TV-L1 is more accurate at edges but ~20x slower).
"""
import time

import cv2
import numpy as np


# Parameters chosen per case (see report, section "Parameter choices")
FARNEBACK_PARAMS = {
    # large motions, big uniform regions -> big window, 5 pyramid levels
    "individual": dict(pyr_scale=0.5, levels=5, winsize=25, iterations=3,
                       poly_n=7, poly_sigma=1.5, flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN),
    # small players: a smaller window keeps a player's motion from being
    # averaged with the (pan-only) grass around him
    "group": dict(pyr_scale=0.5, levels=4, winsize=15, iterations=3,
                  poly_n=5, poly_sigma=1.1, flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN),
}


def farneback_flow(prev_gray, next_gray, case="individual"):
    """Dense flow field F (H x W x 2) such that prev(y, x) ~ next(y+Fy, x+Fx).

    Returns (flow, seconds).
    """
    p = FARNEBACK_PARAMS[case]
    t0 = time.perf_counter()
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray.astype(np.uint8) if prev_gray.dtype != np.uint8 else prev_gray,
        next_gray.astype(np.uint8) if next_gray.dtype != np.uint8 else next_gray,
        None, p["pyr_scale"], p["levels"], p["winsize"], p["iterations"],
        p["poly_n"], p["poly_sigma"], p["flags"])
    return flow, time.perf_counter() - t0


def flow_to_color(flow, max_mag=None):
    """Standard HSV colour coding: hue = direction, value = magnitude."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    if max_mag is None:
        max_mag = max(np.percentile(mag, 99), 1e-3)
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)        # 0..180
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_flow_arrows(frame, flow, step=24, scale=2.0, color=(0, 255, 0),
                     min_mag=0.5):
    """Sub-sampled arrow plot of a dense flow field (for visual comparison)."""
    out = frame.copy()
    H, W = flow.shape[:2]
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            fx, fy = flow[y, x]
            if np.hypot(fx, fy) < min_mag:
                continue
            cv2.arrowedLine(out, (x, y), (int(x + scale * fx), int(y + scale * fy)),
                            color, 1, cv2.LINE_AA, tipLength=0.3)
    return out


_DIS = None


def dis_flow(prev_gray, next_gray):
    """DIS optical flow (Kroeger et al. 2016) - used only as a CROSS-CHECK.

    Dense Inverse Search = coarse-to-fine patch matching + variational
    refinement.  Its patch-matching stage behaves like block matching, so it
    still finds the camera pan on the weakly textured grass, where
    Farneback's polynomial fit becomes degenerate and returns ~0 (see report,
    "Problems").  It is reported as the proposed fix, not as the main method.
    """
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    t0 = time.perf_counter()
    flow = _DIS.calc(prev_gray, next_gray, None)
    return flow, time.perf_counter() - t0
