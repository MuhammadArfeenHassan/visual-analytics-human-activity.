"""
PART A - Registering regions around body joints (single person, jump rope)
==========================================================================
    python part_a_regions.py --show

  1. Read N successive frames of jumprope_F_blur.mp4 (default frames 40-55,
     steady jumping) and work at 1920 x 1080 (the 4K frames are downscaled
     with area averaging, which also removes sensor noise).
  2. YOLO11m-pose gives the 17 COCO keypoints per frame; the 5 face points
     are dropped -> 12 body joints (shoulders, elbows, wrists, hips, knees,
     ankles).
  3. For every pair of frames (t, t+1) and every joint, the square region of
     frame t centred at the joint (same size for every joint and frame,
     default 65 x 65 px) is registered to frame t+1 with an affine warp,
     using inverse-compositional Lucas-Kanade (registration.py). The joint's
     own YOLO displacement only initialises the translation; the result is
     the warp of the REGION (its pixels), not of the point.
  4. Output per region: the 6 affine parameters (a11 a12 tx / a21 a22 ty),
     their rotation/scale/shear decomposition, and the registration error
     (NCC and RMSE) before and after registration.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# friendly message if a package is missing (run: python -m pip install -r requirements.txt)
_missing = []
for _mod, _pip in [("cv2", "opencv-python"), ("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib")]:
    try:
        __import__(_mod)
    except ImportError:
        _missing.append(_pip)
if _missing:
    sys.exit("Missing packages: " + ", ".join(_missing) +
             "\nInstall them with:  python -m pip install -r requirements.txt")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import registration as R

JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
COCO_IDX = list(range(5, 17))                     # COCO body points (no face)
WORK_W = 1920


def read_frames(path, start, n):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    full = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        full.append(f)
    cap.release()
    if len(full) < 2:
        raise ValueError("need at least 2 frames")
    return full


def yolo_keypoints(frames, model_path, imgsz=1280):
    """12 body keypoints (x, y, conf) per frame, largest person, full-res pixels."""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("The 'ultralytics' package is needed for YOLO. Install with:  python -m pip install -r requirements.txt")
    model = YOLO(model_path if os.path.exists(model_path) else "yolo11m-pose.pt")
    out = []
    for f in frames:
        r = model(f, imgsz=imgsz, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            out.append(np.full((12, 3), np.nan)); continue
        b = r.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
        xy = r.keypoints.xy[i].cpu().numpy()[COCO_IDX]
        cf = r.keypoints.conf[i].cpu().numpy()[COCO_IDX]
        out.append(np.concatenate([xy, cf[:, None]], 1))
    return np.array(out)


def to_gray(f, scale):
    g = cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(g, (5, 5), 1.0)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def ncc_colour(v):
    """green (good) -> yellow -> red (bad) for NCC in [0.5, 1]."""
    x = np.clip((v - 0.5) / 0.5, 0, 1)
    return (0, int(255 * x), int(255 * (1 - x))) if x < 0.5 else (0, 255, int(255 * 2 * (1 - x)))


def pair_figure(img_t, img_t1, rows, half, t_label):
    """Frame t with the template squares | frame t+1 with the warped regions."""
    a = img_t.copy(); b = img_t1.copy()
    th = max(2, a.shape[1] // 700)
    for r in rows:
        c = np.array([r["cx"], r["cy"]])
        sq = R.warp_corners(c, np.array([[1.0, 0, 0], [0, 1.0, 0]]), half).astype(np.int32)
        cv2.polylines(a, [sq], True, (255, 255, 255), th, cv2.LINE_AA)
        cv2.putText(a, r["joint"], (sq[0][0], sq[0][1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        M = np.array([[r["a11"], r["a12"], r["tx"]], [r["a21"], r["a22"], r["ty"]]])
        q = R.warp_corners(c, M, half).astype(np.int32)
        cv2.polylines(b, [q], True, ncc_colour(r["ncc_affine"]), th + 1, cv2.LINE_AA)
        cv2.arrowedLine(b, tuple(c.astype(int)), tuple((c + M[:, 2]).astype(int)), (255, 255, 255), 1,
                        cv2.LINE_AA, tipLength=0.25)
    lab = lambda im, s: cv2.putText(im, s, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    lab(a, f"frame {t_label}: template regions"); lab(b, f"frame {t_label + 1}: registered regions (colour = NCC)")
    return np.hstack([a, np.full((a.shape[0], 12, 3), 255, np.uint8), b])


def patch_montage(items, half, path):
    """Per region: template | t+1 same place | t+1 at keypoint shift | t+1 after affine | |diff|.
    items = list of (grey frame t, grey frame t+1, result row)."""
    fig, ax = plt.subplots(len(items), 5, figsize=(8.6, 1.55 * len(items)), squeeze=False)
    for k, (g_t, g_t1, r) in enumerate(items):
        c = np.array([r["cx"], r["cy"]])
        I0 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        T = R.sample(g_t, c, I0, half)
        S0 = R.sample(g_t1, c, I0, half)
        Mk = np.array([[1.0, 0, r["kx"]], [0, 1.0, r["ky"]]])
        S1 = R.sample(g_t1, c, Mk, half)
        M = np.array([[r["a11"], r["a12"], r["tx"]], [r["a21"], r["a22"], r["ty"]]])
        S2 = R.sample(g_t1, c, M, half)
        for j, (im, t) in enumerate([(T, "template (t)"), (S0, f"same place\nNCC {r['ncc_identity']:.2f}"),
                                     (S1, f"keypoint shift\nNCC {r['ncc_keypoint']:.2f}"),
                                     (S2, f"affine LK\nNCC {r['ncc_affine']:.2f}"),
                                     (np.abs(S2 - T), "|affine - template|")]):
            ax[k, j].imshow(im, cmap="gray", vmin=0 if j < 4 else 0, vmax=255 if j < 4 else 60)
            ax[k, j].set_xticks([]); ax[k, j].set_yticks([])
            if k == 0 or j in (1, 2, 3):
                ax[k, j].set_title(t, fontsize=7)
        ax[k, 0].set_ylabel(f"{r['joint']}\n{r['pair']}->{r['pair'] + 1}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def summary_figures(rows, out, pairs):
    J = len(JOINTS)
    P = len(pairs)
    N = np.full((J, P), np.nan)
    for r in rows:
        N[JOINTS.index(r["joint"]), pairs.index(r["pair"])] = r["ncc_affine"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(N, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_yticks(range(J)); ax.set_yticklabels(JOINTS, fontsize=8)
    ax.set_xticks(range(P)); ax.set_xticklabels([f"{a}-{a + 1}" for a in pairs], rotation=60, fontsize=7)
    for i in range(J):
        for j in range(P):
            if np.isfinite(N[i, j]):
                ax.text(j, i, f"{N[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_xlabel("frame pair (t, t+1)")
    ax.set_title("Registration quality per region after affine Lucas-Kanade (NCC)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ncc_heatmap.png"), dpi=130); plt.close(fig)

    # mean NCC per joint for the three alignments
    means = {m: [np.nanmean([r[m] for r in rows if r["joint"] == j]) for j in JOINTS]
             for m in ("ncc_identity", "ncc_keypoint", "ncc_affine")}
    x = np.arange(J)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for k, (m, lab, col) in enumerate([("ncc_identity", "no motion (same place)", "#bbbbbb"),
                                       ("ncc_keypoint", "translation from keypoints", "#f0a030"),
                                       ("ncc_affine", "affine LK (region registration)", "#2f7ed8")]):
        ax.bar(x + (k - 1) * 0.27, means[m], 0.27, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(JOINTS, fontsize=8, rotation=20)
    ax.set_ylim(0, 1.02); ax.set_ylabel("mean NCC"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Mean NCC per joint: before vs after registration", fontsize=10); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ncc_by_joint.png"), dpi=130); plt.close(fig)

    # motion of the regions over time: vertical translation and rotation
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for j in ("l_wrist", "r_wrist", "l_hip", "l_ankle", "l_shoulder"):
        rr = sorted([r for r in rows if r["joint"] == j], key=lambda r: r["pair"])
        ax[0].plot([r["pair"] for r in rr], [r["ty"] for r in rr], "o-", ms=3, label=j)
        ax[1].plot([r["pair"] for r in rr], [r["rot_deg"] for r in rr], "o-", ms=3, label=j)
    ax[0].axhline(0, color="k", lw=0.5); ax[1].axhline(0, color="k", lw=0.5)
    ax[0].set_title("vertical translation ty of the region (px, + = down)", fontsize=9)
    ax[1].set_title("rotation of the region from the affine matrix (deg)", fontsize=9)
    for a in ax:
        a.set_xlabel("frame t (pair t -> t+1)"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "region_motion.png"), dpi=130); plt.close(fig)
    return means


def show(win, img, args, ms=None):
    if not args.show:
        return
    s = min(1.0, 1600 / img.shape[1], 900 / img.shape[0])
    cv2.imshow(win, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    if (cv2.waitKey(args.still_ms if ms is None else ms) & 0xFF) == 27:
        args.show = False
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------
def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=os.path.join(root, "data", "jumprope_F_blur.mp4"))
    ap.add_argument("--start", type=int, default=40, help="first frame")
    ap.add_argument("--n", type=int, default=16, help="number of successive frames (10-20)")
    ap.add_argument("--region", type=int, default=65, help="region size in px at 1920 width (odd)")
    ap.add_argument("--levels", type=int, default=3, help="pyramid levels")
    ap.add_argument("--model", default=os.path.join(root, "models", "yolo11m-pose.pt"))
    ap.add_argument("--out", default=os.path.join(root, "outputs", "part_a"))
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--still_ms", type=int, default=1500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    half = args.region // 2

    print(f"== Part A: frames {args.start}-{args.start + args.n - 1} of {os.path.basename(args.video)}")
    full = read_frames(args.video, args.start, args.n)
    scale = WORK_W / full[0].shape[1]
    small = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in full]
    grays = [to_gray(f, scale) for f in full]
    pyrs = [R.pyramid(g, args.levels) for g in grays]

    cache = os.path.join(args.out, f"keypoints_{args.start}_{args.n}.npy")
    if os.path.exists(cache):
        kps = np.load(cache)
    else:
        print("  YOLO11m-pose on every frame ...")
        kps = yolo_keypoints(full, args.model)
        np.save(cache, kps)
    kps = kps.copy(); kps[..., :2] *= scale                 # to working resolution
    print(f"  {len(full)} frames, {len(full) - 1} pairs, 12 joints, region {2 * half + 1} x {2 * half + 1} px")

    rows = []
    I0 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    for t in range(len(full) - 1):
        for j, name in enumerate(JOINTS):
            p0, p1 = kps[t, j], kps[t + 1, j]
            if not (p0[2] > 0.3 and p1[2] > 0.3):
                continue
            c = p0[:2].astype(np.float64)
            k = (p1[:2] - p0[:2]).astype(np.float64)        # keypoint displacement = initial guess
            M, info = R.register_region_affine(pyrs[t], pyrs[t + 1], c, half, init_shift=k)
            T = R.sample(grays[t], c, I0, half)
            init = "keypoint"
            # YOLO keypoints jitter by several px between frames; if the keypoint
            # guess did not lead to a good fit, restart from "no motion" and keep
            # whichever warp matches the template better
            if info["diverged"] or R.ncc(T, R.sample(grays[t + 1], c, M, half)) < 0.9:
                M2, info2 = R.register_region_affine(pyrs[t], pyrs[t + 1], c, half, init_shift=(0.0, 0.0))
                if (not info2["diverged"] and R.rmse(T, R.sample(grays[t + 1], c, M2, half))
                        < R.rmse(T, R.sample(grays[t + 1], c, M, half))):
                    M, info, init = M2, info2, "zero"
            S_id = R.sample(grays[t + 1], c, I0, half)
            S_kp = R.sample(grays[t + 1], c, np.array([[1.0, 0, k[0]], [0, 1.0, k[1]]]), half)
            S_af = R.sample(grays[t + 1], c, M, half)
            rot, sx, sy, sh = R.affine_decompose(M[:, :2])
            rows.append(dict(pair=args.start + t, joint=name, cx=c[0], cy=c[1], kx=k[0], ky=k[1],
                             a11=M[0, 0], a12=M[0, 1], tx=M[0, 2], a21=M[1, 0], a22=M[1, 1], ty=M[1, 2],
                             rot_deg=rot, scale_x=sx, scale_y=sy, shear=sh,
                             ncc_identity=R.ncc(T, S_id), ncc_keypoint=R.ncc(T, S_kp), ncc_affine=R.ncc(T, S_af),
                             rmse_identity=R.rmse(T, S_id), rmse_keypoint=R.rmse(T, S_kp),
                             rmse_affine=R.rmse(T, S_af), iterations=info["iterations"],
                             init=init, fallback=int(info["diverged"])))

    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "region_registration.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    pairs = sorted({r["pair"] for r in rows})
    means = summary_figures(rows, args.out, pairs)
    worse = [r for r in rows if r["ncc_affine"] < r["ncc_keypoint"] - 0.02]
    summ = dict(frames=[args.start, args.start + len(full) - 1], pairs=len(pairs), regions=len(rows),
                region_px=2 * half + 1, work_width=WORK_W,
                mean_ncc={k: float(np.nanmean([r[k] for r in rows])) for k in ("ncc_identity", "ncc_keypoint", "ncc_affine")},
                mean_rmse={k: float(np.nanmean([r[k] for r in rows])) for k in ("rmse_identity", "rmse_keypoint", "rmse_affine")},
                ncc_by_joint={j: {k: round(float(means[k][i]), 3) for k in means} for i, j in enumerate(JOINTS)},
                regions_worse_than_keypoint_shift=len(worse),
                regions_ncc_below_0_8=int(sum(r["ncc_affine"] < 0.8 for r in rows)),
                regions_fallback_to_translation=int(sum(r["fallback"] for r in rows)),
                regions_restarted_from_zero=int(sum(r["init"] == "zero" for r in rows)))
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(f"  {len(rows)} regions registered. Mean NCC: same place {summ['mean_ncc']['ncc_identity']:.3f}, "
          f"keypoint shift {summ['mean_ncc']['ncc_keypoint']:.3f}, affine LK {summ['mean_ncc']['ncc_affine']:.3f}")
    print(f"  {summ['regions_fallback_to_translation']} regions did not converge (kept the keypoint translation), "
          f"{summ['regions_restarted_from_zero']} converged only when restarted from zero motion")
    print(f"  mean RMSE (grey levels): {summ['mean_rmse']['rmse_identity']:.1f} / "
          f"{summ['mean_rmse']['rmse_keypoint']:.1f} / {summ['mean_rmse']['rmse_affine']:.1f}")

    # per-pair figures + video
    vw = None
    for t in range(len(full) - 1):
        rr = [r for r in rows if r["pair"] == args.start + t]
        fig = pair_figure(small[t], small[t + 1], rr, half, args.start + t)
        crop = fig[:, :]
        if vw is None:
            vw = cv2.VideoWriter(os.path.join(args.out, "part_a_registration.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 3, (crop.shape[1] // 2 * 2 // 2, crop.shape[0] // 2 * 2 // 2))
        vw.write(cv2.resize(crop, (crop.shape[1] // 2 * 2 // 2, crop.shape[0] // 2 * 2 // 2)))
        if t == len(full) // 2:
            cv2.imwrite(os.path.join(args.out, f"pair_{args.start + t}_{args.start + t + 1}.jpg"), fig,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            patch_montage([(grays[t], grays[t + 1], r) for r in rr], half,
                          os.path.join(args.out, f"patches_{args.start + t}_{args.start + t + 1}.png"))
        show("Part A - region registration", fig, args, 700)
    vw.release()
    # the hardest regions (lowest NCC after registration) - for the discussion of failures
    worst = sorted(rows, key=lambda r: r["ncc_affine"])[:5]
    patch_montage([(grays[r["pair"] - args.start], grays[r["pair"] - args.start + 1], r) for r in worst],
                  half, os.path.join(args.out, "worst_regions.png"))
    for f in ("ncc_heatmap.png", "ncc_by_joint.png", "region_motion.png"):
        show("Part A - results", cv2.imread(os.path.join(args.out, f)), args, 3500)
    mid = len(full) // 2
    show("Part A - patches", cv2.imread(os.path.join(args.out, f"patches_{args.start + mid}_{args.start + mid + 1}.png")),
         args, 5000)
    if args.show:
        cv2.destroyAllWindows()
    print(f"Done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
