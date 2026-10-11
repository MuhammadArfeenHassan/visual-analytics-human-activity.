"""
PART D - Activity magnitude from successive poses
=================================================
  1. Run YOLO pose on every frame of snatch_F_blur.mp4 (N frames).
  2. (i)  Look at the successive poses: stick-figure sequence, keypoint
          trajectories and total activity per frame (figures for the report).
  3. (ii) For each of the P = 17 COCO points, the planar displacement between
          consecutive frames
              d_p(t) = || k_p(t) - k_p(t-1) ||_2 ,   t = 1 .. N-1
          is stored -> P arrays of size 1 x (N-1)  (saved as a 17 x (N-1)
          matrix: displacement_px.npy / .csv).
  4. Video: every frame t gets a transparent heatmap: a Gaussian blob at each
     keypoint whose strength is d_p(t), coloured with one fixed colour scale
     for the whole video. A side panel shows the 17 values at that instant.

Notes
-----
* All 17 COCO points are used here (the task says "each COCO point"),
  including the 5 face points. The face is blurred in this video, which
  makes those points a little less reliable - see the report.
* d_p(t) is in pixels of the ORIGINAL 4K video, so it does not depend on the
  display size. Keypoints with confidence < 0.3 are treated as missing
  (NaN) and their displacement is not drawn.
* d_p(t) is drawn on frame t, i.e. it is the motion that brought the point
  to where it is in that frame.
"""
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (VIDEO, POSE_MODEL, IMGSZ, COCO_NAMES, COCO_SKELETON, yolo,
                    largest_person, show, show_file)

CONF_THR = 0.3
OUT_W = 1280                        # width of the output video frame (heatmap part)


# --------------------------------------------------------------------------
# 1. Pose on every frame
# --------------------------------------------------------------------------
def video_poses(path, models_dir):
    """YOLO pose of the largest person in every frame.

    Returns frames (list of BGR, resized to OUT_W wide to save memory - 77
    full 4K frames would need ~2 GB), K (N x 17 x 2 in ORIGINAL pixels,
    NaN = missing), C (N x 17 confidences), fps, original (width, height).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    model = yolo(POSE_MODEL, models_dir)
    frames, K, C = [], [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = model(f, imgsz=IMGSZ, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            K.append(np.full((17, 2), np.nan)); C.append(np.zeros(17))
        else:
            k = largest_person(r.boxes)
            xy = r.keypoints.xy[k].cpu().numpy().astype(np.float64)
            cf = r.keypoints.conf[k].cpu().numpy()
            xy[cf < CONF_THR] = np.nan              # unreliable -> missing
            K.append(xy); C.append(cf)
        size = (f.shape[1], f.shape[0])
        frames.append(cv2.resize(f, (OUT_W, int(round(f.shape[0] * OUT_W / f.shape[1]))),
                                 interpolation=cv2.INTER_AREA))
        if len(frames) % 10 == 0:
            print(f"  pose on frame {len(frames)}")
    cap.release()
    return frames, np.array(K), np.array(C), fps, size


# --------------------------------------------------------------------------
# 2. Figures for D(i)
# --------------------------------------------------------------------------
def pose_sequence_figure(frames, K, path, size, step=6):
    """Successive skeletons side by side (every `step` frames), plus a
    stroboscopic overlay of all skeletons coloured by time."""
    N = len(K)
    idx = list(range(0, N, step))
    ok = ~np.isnan(K[:, 5:, 0])
    xs, ys = K[:, 5:, 0][ok], K[:, 5:, 1][ok]
    x0, x1, y0, y1 = np.nanmin(xs), np.nanmax(xs), np.nanmin(ys), np.nanmax(ys)
    pad = 0.08 * (y1 - y0)
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(16, 8.0))
    ncol = len(idx)
    for j, t in enumerate(idx):
        ax = fig.add_axes([j / ncol, 0.53, 1 / ncol, 0.42])
        _draw_stick(ax, K[t], cmap(t / (N - 1)))
        ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y1 + pad, y0 - pad)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"t={t}", fontsize=8)
    ax = fig.add_axes([0.04, 0.02, 0.36, 0.47])
    bg = cv2.cvtColor(frames[N // 2], cv2.COLOR_BGR2GRAY)
    ax.imshow(bg, cmap="gray", alpha=0.35, extent=[0, size[0], size[1], 0])
    for t in range(N):
        _draw_stick(ax, K[t], cmap(t / (N - 1)), lw=0.8, ms=0)
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y1 + pad, y0 - pad); ax.axis("off")
    ax.set_title("all frames overlaid (colour = time)", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, N - 1))
    fig.colorbar(sm, ax=ax, fraction=0.03, label="frame")

    ax = fig.add_axes([0.50, 0.07, 0.48, 0.40])
    for p, lab in [(0, "nose"), (9, "left wrist"), (10, "right wrist"), (11, "left hip"),
                   (13, "left knee"), (15, "left ankle")]:
        ax.plot(K[:, p, 1], label=lab)
    ax.invert_yaxis(); ax.set_xlabel("frame"); ax.set_ylabel("y (px, up = higher)")
    ax.set_title("vertical position of selected keypoints", fontsize=9)
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


def _draw_stick(ax, k, col, lw=2.0, ms=3):
    for a, b in COCO_SKELETON:
        if not (np.isnan(k[a, 0]) or np.isnan(k[b, 0])):
            ax.plot([k[a, 0], k[b, 0]], [k[a, 1], k[b, 1]], color=col, lw=lw)
    if ms:
        ax.plot(k[5:, 0], k[5:, 1], "o", color=col, ms=ms)
        if not np.isnan(k[0, 0]):
            ax.plot(k[0, 0], k[0, 1], "o", color=col, ms=ms + 2)


def displacement_figure(D, path):
    """The P x (N-1) displacement matrix as an image + the total per frame."""
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw=dict(height_ratios=[3, 1]),
                           sharex=True)
    n = D.shape[1]
    # column c of D is the pair c -> c+1, i.e. t = c+1; NaN (missing) shown as 0
    im = ax[0].imshow(np.nan_to_num(D), aspect="auto", cmap="turbo", interpolation="nearest",
                      vmin=0, vmax=np.nanpercentile(D, 99), extent=[0.5, n + 0.5, 16.5, -0.5])
    ax[0].set_yticks(range(17)); ax[0].set_yticklabels(COCO_NAMES, fontsize=7)
    ax[0].set_title("Displacement magnitude |k_p(t) - k_p(t-1)| per COCO point (px, 4K frame)",
                    fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, label="px / frame")
    ax[1].plot(np.arange(1, n + 1), np.nansum(D[5:], 0), color="k")
    ax[1].set_ylabel("sum, body\npoints (px)"); ax[1].set_xlabel("t (pair t-1 -> t)")
    ax[1].grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------
# 3. Heatmap video
# --------------------------------------------------------------------------
def heat_layer(shape, pts, vals, sigma):
    """Max of Gaussian blobs centred at pts with heights vals (float32 map)."""
    H, W = shape
    out = np.zeros((H, W), np.float32)
    r = int(3 * sigma)
    g = np.exp(-((np.arange(-r, r + 1)[None, :] ** 2 + np.arange(-r, r + 1)[:, None] ** 2)
                 / (2 * sigma ** 2))).astype(np.float32)
    for (x, y), v in zip(pts, vals):
        if np.isnan(x) or np.isnan(v):
            continue
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        patch = g[y0 - (y - r): y1 - (y - r), x0 - (x - r): x1 - (x - r)] * v
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], patch)
    return out


def side_panel(vals, vmax, height, t, n_pairs, width=380):
    """Bar chart of the 17 values at time t, drawn with OpenCV."""
    panel = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(panel, f"displacement, pair {t - 1}->{t}  ({t}/{n_pairs})", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    top, row = 46, (height - 80) / 17
    bar_w = width - 150
    for p in range(17):
        y = int(top + p * row)
        cv2.putText(panel, COCO_NAMES[p], (8, y + int(row * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (40, 40, 40), 1, cv2.LINE_AA)
        v = vals[p]
        if np.isnan(v):
            cv2.putText(panel, "n/a", (122, y + int(row * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (150, 150, 150), 1, cv2.LINE_AA)
            continue
        L = int(bar_w * min(v / vmax, 1.0))
        col = cv2.applyColorMap(np.uint8([[min(255, int(255 * v / vmax))]]), cv2.COLORMAP_TURBO)[0, 0]
        cv2.rectangle(panel, (120, y + 3), (120 + max(L, 1), y + int(row) - 3),
                      tuple(int(c) for c in col), -1)
        cv2.putText(panel, f"{v:.0f}", (124 + L, y + int(row * 0.7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, f"px / frame (4K); scale max = {vmax:.0f}", (10, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
    return panel


def colourbar(height, vmax, width=60):
    bar = np.full((height, width, 3), 255, np.uint8)
    t, b = 40, height - 40
    grad = np.linspace(255, 0, b - t).astype(np.uint8)[:, None]
    bar[t:b, 8:24] = cv2.applyColorMap(np.repeat(grad, 16, 1), cv2.COLORMAP_TURBO)
    for v in np.linspace(0, vmax, 5):
        y = int(b - v / vmax * (b - t))
        cv2.putText(bar, f"{v:.0f}", (27, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1,
                    cv2.LINE_AA)
    return bar


def make_video(frames, K, D, path, fps_out, args, size):
    N = len(frames)
    W0 = size[0]
    s = OUT_W / W0                          # original pixels -> video pixels
    Hs = frames[0].shape[0]
    vmax = float(np.nanpercentile(D, 99))
    # blob size from the body size: 12% of the median torso length
    torso = np.nanmedian(np.linalg.norm((K[:, 5] + K[:, 6]) / 2 - (K[:, 11] + K[:, 12]) / 2, axis=1))
    sigma = max(4.0, 0.12 * torso * s)

    vw = None
    for t in range(1, N):
        f = frames[t]
        heat = heat_layer((Hs, OUT_W), K[t] * s, D[:, t - 1], sigma)
        a = np.clip(heat / vmax, 0, 1)
        col = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (0.75 * np.sqrt(a))[..., None]           # transparent where no motion
        img = (f * (1 - alpha) + col * alpha).astype(np.uint8)
        for a_, b_ in COCO_SKELETON:                     # thin skeleton for reference
            if not (np.isnan(K[t, a_, 0]) or np.isnan(K[t, b_, 0])):
                cv2.line(img, tuple((K[t, a_] * s).astype(int)), tuple((K[t, b_] * s).astype(int)),
                         (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"snatch_F_blur  frame {t}/{N - 1}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
        frame_out = np.hstack([img, colourbar(Hs, vmax), side_panel(D[:, t - 1], vmax, Hs, t, N - 1)])
        frame_out = frame_out[: frame_out.shape[0] // 2 * 2, : frame_out.shape[1] // 2 * 2]
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                 (frame_out.shape[1], frame_out.shape[0]))
        vw.write(frame_out)
        if t in (21, 25, 34):
            cv2.imwrite(path.replace(".mp4", f"_frame{t:02d}.png"), frame_out)
        if not show("Part D - activity heatmap", frame_out, args, wait_ms=int(1000 / fps_out)):
            pass
    vw.release()
    return vmax


# --------------------------------------------------------------------------
# Part D driver
# --------------------------------------------------------------------------
def run(args):
    out = os.path.join(args.out, "part_d")
    os.makedirs(out, exist_ok=True)
    print("\n================ PART D: activity magnitude ================")
    frames, K, C, fps, size = video_poses(os.path.join(args.data, VIDEO), args.models)
    N = len(frames)
    print(f"  {N} frames, {fps:.0f} fps, person found in "
          f"{int(np.sum(~np.isnan(K[:, 5, 0])))} frames")

    # (ii) P arrays of 1 x (N-1): planar displacement magnitude
    D = np.linalg.norm(K[1:] - K[:-1], axis=2).T          # 17 x (N-1), NaN if missing
    np.save(os.path.join(out, "displacement_px.npy"), D)
    np.save(os.path.join(out, "keypoints_xy.npy"), K)
    with open(os.path.join(out, "displacement_px.csv"), "w") as fh:
        fh.write("point," + ",".join(f"t{t}" for t in range(1, N)) + "\n")
        for p in range(17):
            fh.write(COCO_NAMES[p] + "," + ",".join("" if np.isnan(v) else f"{v:.2f}" for v in D[p]) + "\n")

    # (i) figures of the successive poses
    p1 = os.path.join(out, "pose_sequence.png")
    pose_sequence_figure(frames, K, p1, size)
    p2 = os.path.join(out, "displacement_matrix.png")
    displacement_figure(D, p2)
    show_file("Part D - successive poses", p1, args)
    show_file("Part D - displacement arrays", p2, args)

    # (ii) heatmap video
    pv = os.path.join(out, "activity_heatmap.mp4")
    vmax = make_video(frames, K, D, pv, args.fps, args, size)
    tot = np.nansum(D[5:], 0)
    print(f"  heatmap video -> {pv} (colour scale 0..{vmax:.0f} px/frame)")
    print(f"  most active pair: {int(np.argmax(tot))}->{int(np.argmax(tot)) + 1}; "
          f"mean body-point displacement {np.nanmean(D[5:]):.1f} px/frame")
    return D
