"""
visualize.py
------------
(a) arrow ("quiver") plots of a motion field superimposed on frame t-1
(b) magnitude heatmaps, composed side by side into one video frame
"""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# (a) vector fields on frame t-1
# --------------------------------------------------------------------------
def arrow_scale(mags, step):
    """Choose the arrow magnification k.

    Raw vectors are often only 1-5 px long, which is invisible at a 16 px
    grid spacing, while the kettlebell's 30 px vectors would overlap two
    neighbours.  k is set so that the 95th percentile of the displayed
    vectors is drawn ~1.5 grid cells long, and it is rounded to an integer
    and printed in the title so the plot stays quantitatively readable.
    """
    m = mags[mags >= 0.5]
    if m.size == 0:
        return 1
    return int(np.clip(round(1.5 * step / np.percentile(m, 95)), 1, 10))


def quiver_on_frame(frame_bgr, X, Y, U, V, k, title, path, min_mag=0.5, vmax=None):
    """Save an arrow plot of (U, V) at (X, Y), magnified k times, on the frame.

    * The frame is shown in grayscale so that the colour of the arrows
      (= vector magnitude, colour bar in px/frame) stands out on the red
      wall and the green grass alike.
    * Vectors shorter than `min_mag` px are not drawn: they are static
      background, and hundreds of dots would hide the moving parts.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    mag = np.hypot(U, V)
    keep = mag >= min_mag
    vmax = vmax or max(float(np.percentile(mag[keep], 99)) if keep.any() else 1.0, 1.0)

    fig = plt.figure(figsize=(10, 10 * H / W + 0.6))
    ax = fig.add_axes([0.01, 0.01, 0.86, 0.9])
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    q = ax.quiver(X[keep], Y[keep], k * U[keep], k * V[keep], mag[keep],
                  cmap="turbo", clim=(0, vmax), angles="xy", scale_units="xy",
                  scale=1, width=0.0022, headwidth=3.5, headlength=4)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.set_title(title + f"   (arrows x{k})", fontsize=11)
    cax = fig.add_axes([0.885, 0.1, 0.02, 0.72])
    cb = fig.colorbar(q, cax=cax)
    cb.set_label("|v| (px / frame)")
    fig.savefig(path, dpi=110, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# --------------------------------------------------------------------------
# (b) magnitude heatmaps
# --------------------------------------------------------------------------
def heat_panel(frame_bgr, mag, vmax, width=640, alpha=0.65):
    """Magnitude map (turbo colours) blended over the dimmed grayscale frame.

    The SAME vmax is used for every frame of a sequence and for both methods,
    so colours are comparable across time and between the two fields.
    """
    h = int(round(frame_bgr.shape[0] * width / frame_bgr.shape[1]))
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (width, h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    m = cv2.resize(mag.astype(np.float32), (width, h), interpolation=cv2.INTER_LINEAR)
    idx = np.clip(m / vmax * 255, 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(idx, cv2.COLORMAP_TURBO)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(base, 1 - alpha, col, alpha, 0)


def colorbar_strip(height, vmax, width=80):
    """Vertical colour bar with tick labels (px/frame) drawn with OpenCV."""
    if not np.isfinite(vmax) or vmax <= 0:      # safety: never divide by NaN / 0
        vmax = 1.0
    bar = np.full((height, width, 3), 255, np.uint8)
    top, bot = 20, height - 20
    grad = np.linspace(255, 0, bot - top).astype(np.uint8)[:, None]
    bar[top:bot, 8:26] = cv2.applyColorMap(np.repeat(grad, 18, 1), cv2.COLORMAP_TURBO)
    for v in np.linspace(0, vmax, 5):
        y = int(bot - (v / vmax) * (bot - top))
        cv2.line(bar, (26, y), (31, y), (0, 0, 0), 1)
        cv2.putText(bar, f"{v:.0f}" if vmax >= 8 else f"{v:.1f}", (34, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, "px/fr", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def heatmap_frame(frame_bgr, mag_of, mag_bm, vmax, name, t, n_pairs,
                  t_of=None, t_bm=None):
    """One video frame: [optical-flow magnitude | block-matching magnitude | bar]."""
    a = heat_panel(frame_bgr, mag_of, vmax)
    b = heat_panel(frame_bgr, mag_bm, vmax)
    h = a.shape[0]
    gap = np.full((h, 6, 3), 255, np.uint8)
    row = np.hstack([a, gap, b, colorbar_strip(h, vmax)])
    header = np.full((56, row.shape[1], 3), 255, np.uint8)
    cv2.putText(header, f"{name}   frames {t - 1}->{t}   (pair {t}/{n_pairs})",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    lab_a = "Optical flow |v| (Farneback)" + (f"  {1000 * t_of:.0f} ms" if t_of else "")
    lab_b = "Block matching |v| (hierarchical)" + (f"  {1000 * t_bm:.0f} ms" if t_bm else "")
    cv2.putText(header, lab_a, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(header, lab_b, (a.shape[1] + 16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (40, 40, 40), 1, cv2.LINE_AA)
    out = np.vstack([header, row])
    # keep even dimensions (required by most H.264 encoders / players)
    return out[: out.shape[0] // 2 * 2, : out.shape[1] // 2 * 2]
