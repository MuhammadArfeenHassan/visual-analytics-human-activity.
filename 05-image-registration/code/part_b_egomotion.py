"""
PART B - Camera ego-motion by image registration, and player displacement
=========================================================================
    python part_b_egomotion.py --show

  1. Read N successive frames of a broadcast soccer clip in which the camera
     clearly pans (default: 111.mp4, frames 273-292, the camera follows an
     attack towards the right-hand goal).
  2. YOLO11m detects the moving foreground: persons (players, goalkeeper,
     referee) and the sports ball. Their boxes are enlarged and removed from
     the registration. Static TV overlays (score bug, club logo) are removed
     too: they do not move with the camera, so they would pull the estimate
     towards "no motion". They are found automatically as pixels that are
     textured but do not change while everything else moves.
  3. Camera ego-motion between frames t and t+1 = one global affine warp,
     estimated with masked, robust (Huber), coarse-to-fine inverse-
     compositional Lucas-Kanade on the background pixels only
     (registration.register_frame_affine_masked). It is initialised with
     phase correlation and cross-checked against two independent estimates:
     OpenCV's ECC (also masked) and a feature-based fit (corners outside the
     mask, pyramidal LK tracking, RANSAC affine).
  4. Chaining the pair-wise warps gives, for every frame, the transform into
     the coordinates of the first frame (the reference view).
  5. Players are detected in every frame, their foot points (bottom-centre of
     the box) are mapped into the reference view, and linked across frames
     with the Hungarian algorithm. Displacement of each player = movement in
     the reference view (camera motion removed) vs raw image movement.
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
import matplotlib.ticker
from scipy.optimize import linear_sum_assignment

import registration as R

PERSON, BALL = 0, 32


def read_frames(path, start, n):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def detect(frames, model_path, imgsz=1280):
    """YOLO boxes per frame: array rows (x1, y1, x2, y2, conf, cls)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("The 'ultralytics' package is needed for YOLO. Install with:  python -m pip install -r requirements.txt")
    model = YOLO(model_path if os.path.exists(model_path) else "yolo11m.pt")
    out = []
    for f in frames:
        r = model(f, imgsz=imgsz, conf=0.15, classes=[PERSON, BALL], verbose=False)[0]
        b = r.boxes
        out.append(np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                   b.cls.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 6)))
    return out


def gray(f):
    return cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0.8)


def overlay_mask(grays, frames):
    """Static TV graphics: textured pixels whose value hardly changes over the clip
    although the camera is moving (everything else shifts by 100+ px)."""
    G = np.stack(grays)
    std = G.std(0)
    mean = G.mean(0)
    grad = np.hypot(cv2.Sobel(mean, cv2.CV_32F, 1, 0), cv2.Sobel(mean, cv2.CV_32F, 0, 1))
    m = ((std < 6) & (grad > 40)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 300:
            x, y, w, h = stats[i, :4]
            keep[y:y + h, x:x + w] = 255             # fill the bounding box of the graphic
    return cv2.dilate(keep, np.ones((9, 9), np.uint8))


def pitch_mask(frame):
    """Grass = green hue; used only to decide which detected persons are on the pitch."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    return m


def foreground_mask(shape, boxes, grow=0.15, pad=6):
    """255 = background (usable), 0 = detected moving object (enlarged box)."""
    m = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2, _, _ in boxes:
        w, h = x2 - x1, y2 - y1
        gx, gy = grow * w + pad, grow * h + pad
        cv2.rectangle(m, (int(x1 - gx), int(y1 - gy)), (int(x2 + gx), int(y2 + gy)), 0, -1)
    return m


# --------------------------------------------------------------------------
# independent cross-checks
# --------------------------------------------------------------------------
def ecc_affine(g0, g1, mask1, init_std):
    """OpenCV ECC (Evangelidis & Psarakis 2008). Its warp maps frame-t pixels to frame t+1."""
    W = init_std[:2].astype(np.float32).copy()
    try:
        _, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
                                    mask1, 5)
        return np.vstack([W, [0, 0, 1]]).astype(np.float64)
    except cv2.error:
        return None


def feature_affine(g0, g1, m0, m1):
    """Shi-Tomasi corners on the background, pyramidal LK, RANSAC affine."""
    a = np.clip(g0, 0, 255).astype(np.uint8); b = np.clip(g1, 0, 255).astype(np.uint8)
    p0 = cv2.goodFeaturesToTrack(a, 1500, 0.01, 7, mask=m0)
    if p0 is None or len(p0) < 10:
        return None, 0, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    p0, p1 = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
    inside = m1[np.clip(p1[:, 1].astype(int), 0, m1.shape[0] - 1),
                np.clip(p1[:, 0].astype(int), 0, m1.shape[1] - 1)] > 0
    p0, p1 = p0[inside], p1[inside]
    A, inl = cv2.estimateAffine2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if A is None:
        return None, len(p0), 0
    return np.vstack([A, [0, 0, 1]]), len(p0), int(inl.sum())


def corner_diff(Ha, Hb, w, h):
    """Mean distance (px) between where two transforms send the four image corners."""
    c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T
    pa = Ha @ c; pb = Hb @ c
    return float(np.mean(np.linalg.norm(pa[:2] / pa[2] - pb[:2] / pb[2], axis=0)))


def bg_errors(g0, g1, m0, m1, Hstd):
    """NCC/RMSE between frame t and frame t+1 warped back onto it, background only."""
    h, w = g0.shape
    warped = cv2.warpPerspective(g1, Hstd, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mw = cv2.warpPerspective(m1, Hstd, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    valid = ((m0 > 0) & (mw > 0)).astype(np.uint8)
    return R.ncc(g0, warped, valid), R.rmse(g0, warped, valid), warped, valid


# --------------------------------------------------------------------------
# tracking in the reference view
# --------------------------------------------------------------------------
def to_ref(C, pts):
    p = np.c_[pts, np.ones(len(pts))] @ C.T
    return p[:, :2] / p[:, 2:]


def track(players_ref, players_img, gate=35.0, max_gap=3):
    """Greedy-free frame-to-frame association (Hungarian) on compensated foot points."""
    tracks = []                                            # dict(id, frames, ref, img)
    for t, (pr, pi) in enumerate(zip(players_ref, players_img)):
        alive = [k for k, tr in enumerate(tracks) if t - tr["frames"][-1] <= max_gap]
        used = set()
        if alive and len(pr):
            last = np.array([tracks[k]["ref"][-1] for k in alive])
            # constant-velocity prediction in the reference view
            pred = np.array([tracks[k]["ref"][-1] + (tracks[k]["ref"][-1] - tracks[k]["ref"][-2]) *
                             (t - tracks[k]["frames"][-1]) / max(1, tracks[k]["frames"][-1] - tracks[k]["frames"][-2])
                             if len(tracks[k]["ref"]) > 1 else tracks[k]["ref"][-1] for k in alive])
            D = np.linalg.norm(pred[:, None] - pr[None], axis=2)
            ri, ci = linear_sum_assignment(D)
            for a, b in zip(ri, ci):
                if D[a, b] < gate:
                    tr = tracks[alive[a]]
                    tr["frames"].append(t); tr["ref"].append(pr[b]); tr["img"].append(pi[b]); used.add(b)
        for b in range(len(pr)):
            if b not in used:
                tracks.append(dict(id=len(tracks), frames=[t], ref=[pr[b]], img=[pi[b]]))
    return tracks


# --------------------------------------------------------------------------
def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=os.path.join(root, "data", "111.mp4"))
    ap.add_argument("--start", type=int, default=273)
    ap.add_argument("--n", type=int, default=20, help="number of successive frames (10-20)")
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--model", default=os.path.join(root, "models", "yolo11m.pt"))
    ap.add_argument("--out", default=os.path.join(root, "outputs", "part_b"))
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"== Part B: frames {args.start}-{args.start + args.n - 1} of {os.path.basename(args.video)}")
    frames = read_frames(args.video, args.start, args.n)
    N = len(frames)
    h, w = frames[0].shape[:2]
    grays = [gray(f) for f in frames]
    pyrs = [R.pyramid(g, args.levels) for g in grays]

    # ---- 1. moving foreground (YOLO) and static overlays ----------------------
    cache = os.path.join(args.out, f"detections_{args.start}_{N}.npz")
    if os.path.exists(cache):
        z = np.load(cache); dets = [z[f"d{i}"] for i in range(N)]
    else:
        print("  YOLO11m detection on every frame ...")
        dets = detect(frames, args.model)
        np.savez(cache, **{f"d{i}": d for i, d in enumerate(dets)})
    ovl = overlay_mask(grays, frames)
    fg = [foreground_mask((h, w), d) for d in dets]
    masks = [cv2.bitwise_and(f, cv2.bitwise_not(ovl)) for f in fg]
    no_ovl = cv2.bitwise_not(ovl)
    n_person = [int((d[:, 5] == PERSON).sum()) for d in dets]
    n_ball = [int((d[:, 5] == BALL).sum()) for d in dets]
    excl = [100 * (1 - (m > 0).mean()) for m in masks]
    print(f"  detections per frame: {min(n_person)}-{max(n_person)} persons, ball in {sum(b > 0 for b in n_ball)}/{N} frames;"
          f" excluded area {min(excl):.0f}-{max(excl):.0f}% of the frame (overlays {100 * (ovl > 0).mean():.1f}%)")

    # ---- 2. pair-wise ego-motion -------------------------------------------
    rows, Hs, Hs_nofg = [], [], []
    for t in range(N - 1):
        g0, g1 = grays[t], grays[t + 1]
        (sx, sy), resp = cv2.phaseCorrelate(g0 * (masks[t] > 0), g1 * (masks[t + 1] > 0))
        M, info = R.register_frame_affine_masked(pyrs[t], pyrs[t + 1], masks[t], masks[t + 1], init_shift=(sx, sy))
        H = R.centred_to_standard(M, info["centre"])              # frame t -> frame t+1
        # ablation: same method without any mask (foreground and overlays included)
        full = np.full((h, w), 255, np.uint8)
        Mn, infn = R.register_frame_affine_masked(pyrs[t], pyrs[t + 1], full, full, init_shift=(sx, sy), robust=False)
        Hn = R.centred_to_standard(Mn, infn["centre"])
        # ablation 2: static overlays masked, but the YOLO foreground NOT excluded
        Mo, info_o = R.register_frame_affine_masked(pyrs[t], pyrs[t + 1], no_ovl, no_ovl, init_shift=(sx, sy))
        Ho = R.centred_to_standard(Mo, info_o["centre"])
        He = ecc_affine(g0, g1, masks[t + 1], H)
        Hf, nfeat, ninl = feature_affine(g0, g1, masks[t], masks[t + 1])
        I3 = np.eye(3)
        ncc0, rmse0, _, _ = bg_errors(g0, g1, masks[t], masks[t + 1], I3)
        ncc1, rmse1, _, _ = bg_errors(g0, g1, masks[t], masks[t + 1], H)
        nccn, rmsen, _, _ = bg_errors(g0, g1, masks[t], masks[t + 1], Hn)
        ncco, rmseo, _, _ = bg_errors(g0, g1, masks[t], masks[t + 1], Ho)
        ncct, rmset, _, _ = bg_errors(g0, g1, masks[t], masks[t + 1], np.array([[1, 0, sx], [0, 1, sy], [0, 0, 1.0]]))
        rot, scx, scy, sh = R.affine_decompose(H[:2, :2])
        ctr = H @ np.array([w / 2, h / 2, 1])
        rows.append(dict(pair=args.start + t, a11=H[0, 0], a12=H[0, 1], b1=H[0, 2], a21=H[1, 0], a22=H[1, 1], b2=H[1, 2],
                         centre_dx=ctr[0] - w / 2, centre_dy=ctr[1] - h / 2, rot_deg=rot, scale_x=scx, scale_y=scy,
                         shear=sh, phasecorr_dx=sx, phasecorr_dy=sy, iterations=info["iterations"],
                         ncc_identity=ncc0, ncc_translation=ncct, ncc_affine=ncc1, ncc_affine_nomask=nccn, ncc_affine_no_fg_mask=ncco,
                         rmse_identity=rmse0, rmse_translation=rmset, rmse_affine=rmse1, rmse_affine_nomask=rmsen, rmse_affine_no_fg_mask=rmseo,
                         diff_vs_ecc_px=corner_diff(H, He, w, h) if He is not None else np.nan,
                         diff_vs_features_px=corner_diff(H, Hf, w, h) if Hf is not None else np.nan,
                         diff_nomask_px=corner_diff(H, Hn, w, h), diff_no_fg_mask_px=corner_diff(H, Ho, w, h), features=nfeat, ransac_inliers=ninl))
        Hs.append(H); Hs_nofg.append(Ho)
        r = rows[-1]
        print(f"   {r['pair']}->{r['pair'] + 1}: background shift ({r['centre_dx']:+.1f},{r['centre_dy']:+.1f}) px, "
              f"scale {scx:.4f}, rot {rot:+.3f} deg | bg NCC {ncc0:.3f} -> {ncc1:.3f} | "
              f"vs ECC {r['diff_vs_ecc_px']:.2f}px, vs features {r['diff_vs_features_px']:.2f}px")

    with open(os.path.join(args.out, "ego_motion.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- 3. cumulative transforms to the reference view (frame 0) ------------
    C = [np.eye(3)]
    for H in Hs:
        C.append(C[-1] @ np.linalg.inv(H))                       # frame k -> frame 0
    np.save(os.path.join(args.out, "to_reference.npy"), np.array(C))
    Cn = np.eye(3)
    for H in Hs_nofg:
        Cn = Cn @ np.linalg.inv(H)
    cum_drift = corner_diff(C[-1], Cn, w, h)        # how far the two chains disagree after N-1 frames

    # ---- 4. players in the reference view -----------------------------------
    pm = [pitch_mask(f) for f in frames]
    P_img, P_ref, ball_img, ball_ref = [], [], [], []
    for t, d in enumerate(dets):
        ps = d[d[:, 5] == PERSON]
        feet = np.c_[(ps[:, 0] + ps[:, 2]) / 2, ps[:, 3]] if len(ps) else np.zeros((0, 2))
        heights = ps[:, 3] - ps[:, 1] if len(ps) else np.zeros(0)
        on = [i for i, (x, y) in enumerate(feet)
              if pm[t][min(h - 1, int(y) + 2), int(np.clip(x, 0, w - 1))] > 0 and heights[i] > 25]
        feet = feet[on]
        P_img.append(feet); P_ref.append(to_ref(C[t], feet) if len(feet) else feet)
    # ball: YOLO also fires on the penalty spot and on the referee's yellow boots,
    # so link ball detections into tracklets (same Hungarian tracker, reference
    # view) and keep the tracklet with the largest total confidence
    balls = [d[d[:, 5] == BALL] for d in dets]
    b_img = [np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 4]] for b in balls]
    b_ref = [to_ref(C[t], b[:, :2]) if len(b) else np.zeros((0, 2)) for t, b in enumerate(b_img)]
    btr = track(b_ref, b_img, gate=40.0, max_gap=6)
    if btr:
        best = max(btr, key=lambda tr: sum(p[2] for p in tr["img"]))
        ball_img = [(t, p[:2]) for t, p in zip(best["frames"], best["img"])]
        ball_ref = list(zip(best["frames"], best["ref"]))
    tracks = [tr for tr in track(P_ref, P_img) if len(tr["frames"]) >= max(5, N // 2)]
    for k, tr in enumerate(tracks):
        tr["id"] = k + 1
    prow = []
    for tr in tracks:
        ref = np.array(tr["ref"]); img = np.array(tr["img"])
        steps = np.linalg.norm(np.diff(ref, axis=0), axis=1)
        prow.append(dict(player=tr["id"], first=args.start + tr["frames"][0], last=args.start + tr["frames"][-1],
                         n_frames=len(tr["frames"]),
                         raw_dx=img[-1, 0] - img[0, 0], raw_dy=img[-1, 1] - img[0, 1],
                         raw_disp=float(np.linalg.norm(img[-1] - img[0])),
                         comp_dx=ref[-1, 0] - ref[0, 0], comp_dy=ref[-1, 1] - ref[0, 1],
                         comp_disp=float(np.linalg.norm(ref[-1] - ref[0])),
                         comp_path=float(steps.sum()),
                         comp_speed_px_per_frame=float(np.linalg.norm(ref[-1] - ref[0]) / max(1, tr["frames"][-1] - tr["frames"][0]))))
    if len(ball_ref) > 1:                                  # the ball, same columns
        bi = np.array([p for _, p in ball_img]); br = np.array([p for _, p in ball_ref])
        fr = [t for t, _ in ball_ref]
        prow.append(dict(player="ball", first=args.start + fr[0], last=args.start + fr[-1], n_frames=len(fr),
                         raw_dx=bi[-1, 0] - bi[0, 0], raw_dy=bi[-1, 1] - bi[0, 1], raw_disp=float(np.linalg.norm(bi[-1] - bi[0])),
                         comp_dx=br[-1, 0] - br[0, 0], comp_dy=br[-1, 1] - br[0, 1], comp_disp=float(np.linalg.norm(br[-1] - br[0])),
                         comp_path=float(np.linalg.norm(np.diff(br, axis=0), axis=1).sum()),
                         comp_speed_px_per_frame=float(np.linalg.norm(br[-1] - br[0]) / max(1, fr[-1] - fr[0]))))
    with open(os.path.join(args.out, "player_displacement.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(prow[0].keys())); wr.writeheader()
        for r in prow:
            wr.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    # per-frame positions too
    with open(os.path.join(args.out, "player_positions.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["player", "frame", "x_img", "y_img", "x_ref", "y_ref"])
        for tr in tracks:
            for f, pi, pr in zip(tr["frames"], tr["img"], tr["ref"]):
                wr.writerow([tr["id"], args.start + f, round(pi[0], 1), round(pi[1], 1), round(pr[0], 1), round(pr[1], 1)])
    print(f"  {len(tracks)} players tracked over >= {max(5, N // 2)} frames")

    # ---- 5. figures / video ---------------------------------------------------
    cols = plt.cm.tab20(np.linspace(0, 1, 20))
    colour = {tr["id"]: tuple(int(255 * v) for v in cols[(tr["id"] - 1) % 20][2::-1]) for tr in tracks}

    # (a) mask example
    m = frames[N // 2].copy()
    dark = (masks[N // 2] == 0)
    m[dark] = (0.35 * m[dark] + 0.65 * np.array([40, 40, 200])).astype(np.uint8)
    cv2.putText(m, "red = excluded from registration (YOLO foreground + static overlays)", (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(args.out, "mask_example.jpg"), m, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # (b) stabilised mosaic in the reference view + trajectories
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    allc = np.vstack([to_ref(Ck, corners) for Ck in C])
    x0, y0 = np.floor(allc.min(0)).astype(int); x1, y1 = np.ceil(allc.max(0)).astype(int)
    Tsh = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    Wm, Hm = x1 - x0, y1 - y0
    mosaic = np.zeros((Hm, Wm, 3), np.uint8)
    for t in range(N):                                    # later frames on top, background only
        wf = cv2.warpPerspective(frames[t], Tsh @ C[t], (Wm, Hm))
        wm = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Tsh @ C[t], (Wm, Hm), flags=cv2.INTER_NEAREST)
        wm = cv2.erode(wm, np.ones((5, 5), np.uint8))
        mosaic[wm > 0] = wf[wm > 0]
    mos = mosaic.copy()
    for t in (0, N - 1):
        q = (to_ref(C[t], corners) - [x0, y0]).astype(np.int32)
        cv2.polylines(mos, [q], True, (255, 255, 255) if t == 0 else (0, 255, 255), 2, cv2.LINE_AA)
    for tr in tracks:
        p = (np.array(tr["ref"]) - [x0, y0]).astype(np.int32)
        cv2.polylines(mos, [p], False, colour[tr["id"]], 3, cv2.LINE_AA)
        cv2.circle(mos, tuple(p[0]), 5, colour[tr["id"]], 1, cv2.LINE_AA)       # start: open circle
        cv2.circle(mos, tuple(p[-1]), 6, colour[tr["id"]], -1, cv2.LINE_AA)     # end: filled dot
        cv2.putText(mos, str(tr["id"]), tuple(p[-1] + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if ball_ref:
        bp = (np.array([b for _, b in ball_ref]) - [x0, y0]).astype(np.int32)
        cv2.polylines(mos, [bp], False, (255, 255, 255), 1, cv2.LINE_AA)
        for p in bp:
            cv2.circle(mos, tuple(p), 3, (255, 255, 255), -1)
    cv2.putText(mos, "reference view (frame %d): white box = frame %d, yellow = frame %d; lines = compensated player paths"
                % (args.start, args.start, args.start + N - 1), (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(args.out, "mosaic_trajectories.jpg"), mos, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # (c) raw vs compensated paths side by side (last frame for raw)
    raw = frames[-1].copy()
    for tr in tracks:
        p = np.array(tr["img"]).astype(np.int32)
        cv2.polylines(raw, [p], False, colour[tr["id"]], 3, cv2.LINE_AA)
        cv2.putText(raw, str(tr["id"]), tuple(p[-1] + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(raw, "raw image paths (camera motion included)", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(args.out, "raw_paths.jpg"), raw, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # (d) plots: camera motion and errors
    pairs = [r["pair"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(pairs, [r["centre_dx"] for r in rows], "o-", label="dx (affine LK)")
    ax[0].plot(pairs, [r["centre_dy"] for r in rows], "o-", label="dy (affine LK)")
    ax[0].plot(pairs, [r["phasecorr_dx"] for r in rows], "x--", c="gray", label="dx phase corr. (init)")
    ax[0].set_title("background motion per frame (px); dx < 0 = camera pans right", fontsize=9); ax[0].legend(fontsize=7)
    ax[1].plot(pairs, [(r["scale_x"] + r["scale_y"] - 2) * 50 for r in rows], "o-", label="zoom (% per frame)")
    ax[1].plot(pairs, [r["rot_deg"] for r in rows], "o-", label="rotation (deg)")
    ax[1].plot(pairs, [r["shear"] * 100 for r in rows], "o-", label="shear (x100)")
    ax[1].axhline(0, c="k", lw=0.5); ax[1].legend(fontsize=7); ax[1].set_title("non-translational part", fontsize=9)
    for k, lab in [("ncc_identity", "no compensation"), ("ncc_translation", "translation only"),
                   ("ncc_affine_nomask", "affine, no mask at all"), ("ncc_affine_no_fg_mask", "affine, players not masked"),
                   ("ncc_affine", "affine, masked (ours)")]:
        ax[2].plot(pairs, [r[k] for r in rows], "o-", ms=3, label=lab)
    ax[2].set_title("background NCC between t and warped t+1", fontsize=9); ax[2].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("frame t"); a.grid(alpha=0.3)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "ego_motion.png"), dpi=130); plt.close(fig)

    # (e) player displacement bars
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ids = [r["player"] for r in prow]
    labels = [f"P{i}" if i != "ball" else "ball" for i in ids]
    x = np.arange(len(ids))
    ax.bar(x - 0.2, [r["raw_disp"] for r in prow], 0.4, label="raw (image coordinates)", color="#bbbbbb")
    ax.bar(x + 0.2, [r["comp_disp"] for r in prow], 0.4, label="camera-compensated", color="#2f7ed8")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("displacement first -> last frame (px)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Player displacement with and without ego-motion compensation", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "player_displacement.png"), dpi=130); plt.close(fig)

    # (f) video: original with masks/tracks | stabilised frame
    PW, PH = 960, 540
    vw = cv2.VideoWriter(os.path.join(args.out, "part_b_egomotion.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5,
                         (2 * PW, PH))
    for t in range(N):
        a = frames[t].copy()
        dk = masks[t] == 0
        a[dk] = (0.5 * a[dk] + 0.5 * np.array([40, 40, 200])).astype(np.uint8)
        for tr in tracks:
            if t in tr["frames"]:
                k = tr["frames"].index(t)
                p = np.array(tr["img"][:k + 1]).astype(np.int32)
                cv2.polylines(a, [p], False, colour[tr["id"]], 2, cv2.LINE_AA)
                cv2.putText(a, str(tr["id"]), tuple(p[-1] + [5, 12]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(a, f"frame {args.start + t}  (red = excluded)", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        b = cv2.warpPerspective(frames[t], Tsh @ C[t], (Wm, Hm))
        for tr in tracks:
            if t in tr["frames"]:
                k = tr["frames"].index(t)
                p = (np.array(tr["ref"][:k + 1]) - [x0, y0]).astype(np.int32)
                cv2.polylines(b, [p], False, colour[tr["id"]], 3, cv2.LINE_AA)
        cv2.putText(b, "camera motion removed (reference view of frame %d)" % args.start, (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        # layout: [original + exclusion mask + raw paths | stabilised canvas (reference view)]
        bb = cv2.resize(b, (PW, int(round(Hm * PW / Wm))))
        pad = PH - bb.shape[0]
        bb = cv2.copyMakeBorder(bb, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT) if pad >= 0 else \
            cv2.resize(b, (PW, PH))
        canvas = np.hstack([cv2.resize(a, (PW, PH)), bb])
        vw.write(canvas)
        if args.show:
            s = min(1.0, 1500 / canvas.shape[1], 950 / canvas.shape[0])
            cv2.imshow("Part B - ego-motion", cv2.resize(canvas, None, fx=s, fy=s))
            if (cv2.waitKey(400) & 0xFF) == 27:
                args.show = False; cv2.destroyAllWindows()
    vw.release()
    if args.show:
        for f in ("mask_example.jpg", "ego_motion.png", "mosaic_trajectories.jpg", "raw_paths.jpg", "player_displacement.png"):
            im = cv2.imread(os.path.join(args.out, f))
            s = min(1.0, 1500 / im.shape[1], 900 / im.shape[0])
            cv2.imshow("Part B - results", cv2.resize(im, None, fx=s, fy=s))
            if (cv2.waitKey(3500) & 0xFF) == 27:
                break
        cv2.destroyAllWindows()

    summ = dict(frames=[args.start, args.start + N - 1], pairs=N - 1,
                persons_per_frame=[min(n_person), max(n_person)], ball_frames=int(sum(b > 0 for b in n_ball)),
                excluded_area_pct=[round(min(excl), 1), round(max(excl), 1)],
                overlay_area_pct=round(100 * float((ovl > 0).mean()), 2),
                total_camera_shift_px=[float(-(to_ref(C[-1], [[w / 2, h / 2]])[0][0] - w / 2)),
                                       float(-(to_ref(C[-1], [[w / 2, h / 2]])[0][1] - h / 2))],
                total_scale=float(np.sqrt(abs(np.linalg.det(C[-1][:2, :2])))),
                mean_bg_ncc={k: float(np.mean([r[k] for r in rows])) for k in
                             ("ncc_identity", "ncc_translation", "ncc_affine_nomask", "ncc_affine_no_fg_mask", "ncc_affine")},
                mean_bg_rmse={k: float(np.mean([r[k] for r in rows])) for k in
                              ("rmse_identity", "rmse_translation", "rmse_affine_nomask", "rmse_affine_no_fg_mask", "rmse_affine")},
                mean_diff_vs_ecc_px=float(np.nanmean([r["diff_vs_ecc_px"] for r in rows])),
                mean_diff_vs_features_px=float(np.nanmean([r["diff_vs_features_px"] for r in rows])),
                mean_diff_nomask_px=float(np.mean([r["diff_nomask_px"] for r in rows])),
                mean_diff_no_fg_mask_px=float(np.mean([r["diff_no_fg_mask_px"] for r in rows])),
                cumulative_drift_no_fg_mask_px=float(cum_drift),
                players_tracked=len(tracks))
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(f"  background NCC: none {summ['mean_bg_ncc']['ncc_identity']:.3f}, translation "
          f"{summ['mean_bg_ncc']['ncc_translation']:.3f}, affine no-mask {summ['mean_bg_ncc']['ncc_affine_nomask']:.3f},"
          f" affine masked {summ['mean_bg_ncc']['ncc_affine']:.3f}")
    print(f"  agreement: vs ECC {summ['mean_diff_vs_ecc_px']:.2f} px, vs feature RANSAC "
          f"{summ['mean_diff_vs_features_px']:.2f} px")
    print(f"  without the YOLO mask the per-frame estimate moves by {summ['mean_diff_no_fg_mask_px']:.2f} px "
          f"({cum_drift:.1f} px accumulated over the clip); without any mask by {summ['mean_diff_nomask_px']:.2f} px")
    print(f"Done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
