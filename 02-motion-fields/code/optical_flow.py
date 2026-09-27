"""
optical_flow.py
---------------
Part (i): dense optical flow between consecutive frames, using the Farneback
(2003) polynomial-expansion method as implemented in OpenCV.

How it works (short):
    Every neighbourhood of the image is approximated by a quadratic
    polynomial  f(x) ~ x^T A x + b^T x + c.  If the neighbourhood moves by d
    between two frames, the polynomial coefficients change in a known way,
    and d can be solved from them in closed form.  This is done on an image
    pyramid (coarse-to-fine), so large motions are first estimated at low
    resolution where they are small, then refined.

Why Farneback:
  * DENSE - one vector per pixel, which is what the per-pixel heatmap in
    part (b) needs.  Pyramidal Lucas-Kanade is sparse (corners only).
  * PYRAMIDAL - handles the large displacements of the kettlebell / barbell
    (up to ~36 px/frame at 960 px width), far beyond the ~1-2 px a
    single-scale differential method can handle.
  * FAST - ~0.2 s per frame pair on one CPU core, and available in OpenCV.
"""
import time

import cv2
import numpy as np

# Parameters per case.
#   levels     : pyramid levels (each halves the size) -> max motion handled
#   winsize    : averaging window; larger = smoother, more robust to noise,
#                but blurs motion boundaries
#   poly_n/sig : neighbourhood used for the polynomial fit
FARNEBACK_PARAMS = {
    # big subject, big uniform wall -> big window, 5 levels for large motion
    "individual": dict(pyr_scale=0.5, levels=5, winsize=25, iterations=3,
                       poly_n=7, poly_sigma=1.5, flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN),
    # small players (15-40 px tall) -> smaller window, so a player's motion
    # is not averaged away with the surrounding grass
    "group": dict(pyr_scale=0.5, levels=4, winsize=15, iterations=3,
                  poly_n=5, poly_sigma=1.1, flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN),
}


def farneback_flow(prev_gray, next_gray, case="individual"):
    """Dense flow F (H x W x 2, float32) with prev(y, x) ~ next(y+Fy, x+Fx).

    prev_gray / next_gray: uint8 grayscale frames t-1 and t.
    Returns (flow, seconds).
    """
    p = FARNEBACK_PARAMS[case]
    t0 = time.perf_counter()
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None,
                                        p["pyr_scale"], p["levels"], p["winsize"],
                                        p["iterations"], p["poly_n"], p["poly_sigma"],
                                        p["flags"])
    return flow, time.perf_counter() - t0


def flow_on_grid(flow, step):
    """Average the dense flow inside step x step cells.

    Used only for the arrow plot of part (a): one arrow per cell is readable,
    one arrow per pixel is not.  Averaging (instead of picking one pixel)
    also suppresses single-pixel noise in the displayed vector.
    Returns X, Y (cell centres) and U, V (mean flow per cell).
    """
    H, W = flow.shape[:2]
    ny, nx = H // step, W // step
    cells = cv2.resize(flow[:ny * step, :nx * step], (nx, ny), interpolation=cv2.INTER_AREA)
    X, Y = np.meshgrid(np.arange(nx) * step + step / 2, np.arange(ny) * step + step / 2)
    return X, Y, cells[..., 0], cells[..., 1]
