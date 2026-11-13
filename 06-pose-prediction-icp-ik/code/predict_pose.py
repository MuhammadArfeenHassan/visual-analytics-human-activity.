"""
predict_pose.py - predict the 2D pose at t+2 from the ground-truth poses at t and t+1
=====================================================================================
    python predict_pose.py --show

Data: AthletePose3D clips (video + *_coco.npy ground truth in pixels). For every clip
(two movements x two views) a triplet of nearly successive frames t, t+1, t+2 is chosen
(step s frames, same instant for the two views of one take), and the pose at t+2 is
predicted from the ground truth at t and t+1 only:

  (a) ICP     : rigid 2D ICP with t as reference (target) and t+1 as source/query gives
                T (t+1 -> t); the motion t -> t+1 is T^-1, and the same rigid motion is
                applied once more to the t+1 pose:   p(t+2) = T^-1 p(t+1)          (icp.py)
  (b) IK      : the poses at t and t+1 are fitted by a kinematic chain (inverse
                kinematics), the joint parameters are assumed to follow the same trend
                t+1 -> t+2 as t -> t+1, and the pose at t+2 is found by minimising
                    E(q) = sum_i w_i ||y_i - f_i(q)||^2 + lambda R(q)
                R(q) = temporal smoothness + limb lengths + joint limits   (kinematics.py)
                (b1) no observation at t+2 (data term off)
                (b2) YOLO11-pose keypoints at t+2 as observations y_i (weights = YOLO
                     confidence) - allowed by the assignment "only as observations"
  baselines   : "static" (copy t+1) and "constant velocity" per joint (2 p(t+1) - p(t))

Evaluation: MPJPE in pixels over the 12 COCO body joints (face excluded), in the image
frame (absolute) and after aligning the pelvis (mid-hip) of prediction and ground truth.
Besides the chosen triplets, every triplet of each clip is evaluated as a robustness check.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_missing = []
for _m, _p in [("cv2", "opencv-python"), ("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib")]:
    try:
        __import__(_m)
    except ImportError:
        _missing.append(_p)
if _missing:
    sys.exit("Missing packages: " + ", ".join(_missing) + "\nInstall with:  python -m pip install -r requirements.txt")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import icp as I
import kinematics as K

# (movement label, take, views) - the two views of a take are synchronised
CLIPS = [("Discus spin", "Spin_discus_error_6", ["cam_5", "cam_6"]),
         ("Running", "Running_79", ["cam_3", "cam_4"])]
LIMBS = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]
METHODS = ["static", "const_velocity", "icp", "ik_trend", "ik_trend_yolo"]
LABEL = {"static": "Static (copy t+1)", "const_velocity": "Constant velocity per joint",
         "icp": "(a) ICP rigid motion", "ik_trend": "(b) IK, trend only",
         "ik_trend_yolo": "(b) IK, trend + YOLO obs.", "yolo": "YOLO at t+2 alone (offset-corrected)",
         "yolo_raw": "YOLO at t+2 alone (raw)"}
COL = {"gt": (60, 200, 60), "icp": (40, 40, 230), "ik_trend": (230, 120, 30), "ik_trend_yolo": (200, 40, 200),
       "const_velocity": (0, 200, 230), "static": (160, 160, 160)}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def clip_files(data, name):
    return dict(video=os.path.join(data, name + ".mp4"), gt=os.path.join(data, name + "_coco.npy"),
                meta=os.path.join(data, name + ".json"), yolo=os.path.join(data, name + "_yolo.npy"))


def load_clip(data, name):
    f = clip_files(data, name)
    gt = np.load(f["gt"])[:, K.BODY_IDX].astype(float)          # 12 body joints, pixels
    meta = json.load(open(f["meta"])) if os.path.exists(f["meta"]) else {}
    cap = cv2.VideoCapture(f["video"])
    fps = meta.get("fps", cap.get(cv2.CAP_PROP_FPS)); cap.release()
    yolo = np.load(f["yolo"])[:, K.BODY_IDX] if os.path.exists(f["yolo"]) else None
    return dict(name=name, gt=gt, fps=fps, cam=meta.get("cam", "camera " + name.split("cam_")[-1]), yolo=yolo, video=f["video"])


def read_frame(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read(); cap.release()
    return f


def choose_triplet(gts, step, margin=10):
    """Same t for all views of a take. Keep frames where the joints really move
    (mean displacement t -> t+s between the 50th and 90th percentile) and pick the one
    with the most continuous motion (smallest acceleration relative to the velocity)."""
    T = min(len(g) for g in gts)
    ts = np.arange(margin, T - 2 * step - margin)
    v = np.mean([np.linalg.norm(g[ts + step] - g[ts], axis=2).mean(1) for g in gts], 0)
    a = np.mean([np.linalg.norm(g[ts + 2 * step] - 2 * g[ts + step] + g[ts], axis=2).mean(1) for g in gts], 0)
    lo, hi = np.percentile(v, [50, 90])
    ok = (v >= lo) & (v <= hi)
    k = np.argmin(np.where(ok, a / np.maximum(v, 1e-6), np.inf))
    return int(ts[k]), float(v[k]), float(a[k])


# --------------------------------------------------------------------------
# the predictors
# --------------------------------------------------------------------------
def predict_all(P0, P1, obs=None, obs_conf=None, lam_obs=1.0, lam_len=0.1, with_info=False, obs_prev=None):
    """P0 = GT pose at t, P1 = GT pose at t+1 (12x2). Returns predictions for t+2.
    obs/obs_conf : YOLO keypoints (12x2) and confidences at t+2 (observation only)
    obs_prev     : YOLO keypoints at t and t+1 (2x12x2). YOLO and the motion-capture ground
                   truth define some joints differently (e.g. the hip joint centre lies inside
                   the pelvis, YOLO marks the side of the hip), so the per-joint offset YOLO - GT
                   seen at t and t+1 is removed from the observation at t+2."""
    raw_obs = None if obs is None else obs.copy()
    if obs is not None and obs_prev is not None and np.all(np.isfinite(obs_prev)):
        bias = ((obs_prev[0] - P0) + (obs_prev[1] - P1)) / 2
        obs = obs - bias
    out, info = {}, {}
    out["static"] = P1.copy()
    out["const_velocity"] = 2 * P1 - P0
    # (a) ICP: reference = t (target), source/query = t+1 -> T maps t+1 onto t
    T, hist, match = I.icp(P1, P0, init="centroid")
    M = np.linalg.inv(T)                                  # rigid motion t -> t+1
    out["icp"] = I.apply(M, P1)                           # same motion once more: t+1 -> t+2
    info["icp"] = dict(iterations=len(hist) - 1, final_match_dist=hist[-1]["rms_match_dist"],
                       rotation_deg=I.rotation_deg(M), translation=M[:2, 2].tolist(),
                       centroid_shift=(I.apply(M, P0.mean(0, keepdims=True))[0] - P0.mean(0)).tolist(),
                       correct_matches=int((match == np.arange(len(P1))).sum()), history=hist, match=match)
    # ICP with the known joint labels (Procrustes) - same model, correspondences given
    R, t = I.rigid_fit(P1, P0)
    out["icp_known"] = I.apply(np.linalg.inv(I.to_h(R, t)), P1)
    # (b) IK: fit the chain to t and t+1, same trend in joint space, optimise at t+2
    q0, f0 = K.ik_fit(P0)
    q1, f1 = K.ik_fit(P1, q_init=q0)
    q_hat = K.extrapolate_q(q0, q1)
    L_ref = (np.exp(q0[2 + K.NB:]) + np.exp(q1[2 + K.NB:])) / 2
    signs = K.bend_signs(q0, q1)
    qa, ia = K.ik_optimise(q_hat, L_ref, bend_sign=signs, lam_len=lam_len)
    out["ik_trend"] = K.body_from_nodes(K.fk(qa))
    info["ik"] = dict(fit_rmse_t=f0["rmse"], fit_rmse_t1=f1["rmse"], bend_signs=signs, opt=ia,
                      q_t=q0, q_t1=q1, q_hat=q_hat)
    if obs is not None and np.all(np.isfinite(obs)):
        w = np.where(obs_conf > 0.3, obs_conf, 0.0)       # only confident detections count
        qb, ib = K.ik_optimise(q_hat, L_ref, obs=obs, w_obs=w, bend_sign=signs, lam_obs=lam_obs, lam_len=lam_len)
        out["ik_trend_yolo"] = K.body_from_nodes(K.fk(qb))
        out["yolo"] = obs.copy()                          # YOLO alone (offset-corrected)
        out["yolo_raw"] = raw_obs
        info["ik_yolo"] = ib
    return (out, info) if with_info else out


def mpjpe_abs(P, G):
    return I.mpjpe(P, G)


def mpjpe_root(P, G):
    """Pelvis-aligned MPJPE: removes the global offset, keeps posture errors."""
    rp = (P[K.BODY.index("l_hip")] + P[K.BODY.index("r_hip")]) / 2
    rg = (G[K.BODY.index("l_hip")] + G[K.BODY.index("r_hip")]) / 2
    return I.mpjpe(P - rp, G - rg)


# --------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------
def draw_pose(img, P, col, th=2, r=4, dashed=False):
    for a, b in LIMBS:
        pa = tuple(np.round(P[K.BODY.index(a)]).astype(int)); pb = tuple(np.round(P[K.BODY.index(b)]).astype(int))
        cv2.line(img, pa, pb, col, th, cv2.LINE_AA)
    for p in P:
        cv2.circle(img, tuple(np.round(p).astype(int)), r, col, -1, cv2.LINE_AA)


def crop_box(Ps, shape, pad=0.18):
    A = np.vstack(Ps)
    x0, y0 = A.min(0); x1, y1 = A.max(0)
    w, h = x1 - x0, y1 - y0
    s = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(max(0, cx - s / 2)); Y0 = int(max(0, cy - s / 2))
    X1 = int(min(shape[1], cx + s / 2)); Y1 = int(min(shape[0], cy + s / 2))
    return X0, Y0, X1, Y1


def panel(frame, G, preds, keys, title, box, size=420):
    im = frame.copy()
    draw_pose(im, G, COL["gt"], 4, 6)                  # ground truth underneath (thick green)
    for k in keys:
        draw_pose(im, preds[k], COL[k], 2, 4)          # prediction on top
    X0, Y0, X1, Y1 = box
    c = cv2.resize(im[Y0:Y1, X0:X1], (size, size))
    cv2.rectangle(c, (0, 0), (size, 30), (0, 0, 0), -1)
    cv2.putText(c, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return c


def icp_figure(P0, P1, info, path, title):
    """Target (t), source (t+1), source mapped onto t by ICP with its nearest-neighbour
    matches, and the mean matched distance per iteration (iteration 0 = after the
    centroid pre-alignment)."""
    th = np.radians(info["rotation_deg"])
    M = np.eye(3); M[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]; M[:2, 2] = info["translation"]
    aligned = I.apply(np.linalg.inv(M), P1)          # t+1 mapped back onto t
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for a, b in LIMBS:
        i, j = K.BODY.index(a), K.BODY.index(b)
        ax[0].plot(P0[[i, j], 0], P0[[i, j], 1], c="#2ca02c", lw=1, alpha=0.6)
        ax[0].plot(P1[[i, j], 0], P1[[i, j], 1], c="#999999", lw=1, alpha=0.6)
    ax[0].scatter(P0[:, 0], P0[:, 1], c="#2ca02c", s=30, label="target: GT at t", zorder=3)
    ax[0].scatter(P1[:, 0], P1[:, 1], c="#999999", s=30, label="source: GT at t+1", zorder=3)
    ax[0].scatter(aligned[:, 0], aligned[:, 1], c="#d62728", s=26, marker="x", label="source after ICP", zorder=4)
    for i, j in enumerate(info["match"]):
        ok = i == j
        ax[0].plot([aligned[i, 0], P0[j, 0]], [aligned[i, 1], P0[j, 1]], "-" if ok else "--",
                   c="#555555" if ok else "#d62728", lw=0.8)
    ax[0].invert_yaxis(); ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="best")
    ax[0].set_title(f"{title}: {info['correct_matches']}/12 matches correct", fontsize=9)
    h = info["history"]
    ax[1].plot([x["iter"] for x in h], [x["rms_match_dist"] for x in h], "o-")
    ax[1].ticklabel_format(useOffset=False); ax[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[1].set_xlabel("ICP iteration (0 = centroid pre-alignment)"); ax[1].set_ylabel("RMS nearest-point distance (px)")
    ax[1].set_title(f"{len(h) - 1} iterations; motion t->t+1: rot {info['rotation_deg']:+.2f} deg, "
                    f"centroid shift ({info['centroid_shift'][0]:+.1f}, {info['centroid_shift'][1]:+.1f}) px", fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
def main():
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(root, "data"))
    ap.add_argument("--out", default=os.path.join(root, "outputs"))
    ap.add_argument("--dt", type=float, default=1 / 30, help="time between t and t+1 in seconds")
    ap.add_argument("--lam_obs", type=float, default=0.1,
                    help="weight of the YOLO data term (0.1 = best on the running clips, see evaluate_all.py)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--still_ms", type=int, default=2500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, perjoint, triplets, allrows = [], [], [], []
    panels = []
    for movement, take, views in CLIPS:
        names = [f"{take}_{v}" for v in views] if take else views
        clips = [load_clip(args.data, n) for n in names]
        step = max(1, int(round(args.dt * clips[0]["fps"])))
        same_take = take is not None
        if same_take:
            t, v, a = choose_triplet([c["gt"] for c in clips], step)
            ts = [t] * len(clips)
        else:
            ts = [choose_triplet([c["gt"]], step)[0] for c in clips]
        for c, t in zip(clips, ts):
            G = c["gt"]
            P0, P1, P2 = G[t], G[t + step], G[t + 2 * step]
            obs = c["yolo"][t + 2 * step] if c["yolo"] is not None else None
            prev = None if obs is None else c["yolo"][[t, t + step], :, :2]
            preds, info = predict_all(P0, P1, None if obs is None else obs[:, :2],
                                      None if obs is None else obs[:, 2], args.lam_obs, with_info=True, obs_prev=prev)
            motion = float(np.linalg.norm(P2 - P1, axis=1).mean())
            accel = float(np.linalg.norm(P2 - 2 * P1 + P0, axis=1).mean())
            triplets.append(dict(movement=movement, clip=c["name"], cam=c["cam"], fps=c["fps"], step=step,
                                 t=t, t1=t + step, t2=t + 2 * step, motion_px=motion, accel_px=accel,
                                 icp_iterations=info["icp"]["iterations"], icp_rotation_deg=info["icp"]["rotation_deg"],
                                 icp_correct_matches=info["icp"]["correct_matches"],
                                 ik_fit_rmse=max(info["ik"]["fit_rmse_t"], info["ik"]["fit_rmse_t1"])))
            for m in METHODS + ["icp_known", "yolo", "yolo_raw"]:
                if m in preds:
                    rows.append(dict(movement=movement, clip=c["name"], method=m,
                                     mpjpe_px=mpjpe_abs(preds[m], P2), mpjpe_root_px=mpjpe_root(preds[m], P2)))
                    if m in ("icp", "ik_trend", "ik_trend_yolo", "const_velocity"):
                        e = np.linalg.norm(preds[m] - P2, axis=1)
                        perjoint.append(dict(clip=c["name"], method=m, **{j: round(float(x), 2) for j, x in zip(K.BODY, e)}))
            print(f"{c['name']:<28} t={t},{t + step},{t + 2 * step} (step {step}, {c['fps']:.0f} fps) motion {motion:.1f}px  "
                  + "  ".join(f"{m}={mpjpe_abs(preds[m], P2):.2f}" for m in METHODS if m in preds))

            # figures for this clip
            fr = read_frame(c["video"], t + 2 * step)
            box = crop_box([P0, P1, P2] + [preds[m] for m in ("icp", "ik_trend")], fr.shape)
            ctx = fr.copy()
            draw_pose(ctx, P0, (120, 120, 120), 1, 3); draw_pose(ctx, P1, (200, 200, 200), 1, 3)
            draw_pose(ctx, P2, COL["gt"], 2, 4)
            X0, Y0, X1, Y1 = box
            c0 = cv2.resize(ctx[Y0:Y1, X0:X1], (420, 420))
            cv2.rectangle(c0, (0, 0), (420, 30), (0, 0, 0), -1)
            cv2.putText(c0, f"{c['name']}: GT t, t+1 (grey), t+2 (green)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            p1 = panel(fr, P2, preds, ["icp"], f"(a) ICP  MPJPE {mpjpe_abs(preds['icp'], P2):.2f} px", box)
            p2 = panel(fr, P2, preds, ["ik_trend"], f"(b) IK  MPJPE {mpjpe_abs(preds['ik_trend'], P2):.2f} px", box)
            row = [c0, p1, p2]
            if "ik_trend_yolo" in preds:
                row.append(panel(fr, P2, preds, ["ik_trend_yolo"],
                                 f"(b) IK+YOLO  MPJPE {mpjpe_abs(preds['ik_trend_yolo'], P2):.2f} px", box))
            strip = np.hstack([np.pad(x, ((0, 0), (0, 6), (0, 0)), constant_values=255) for x in row])
            cv2.imwrite(os.path.join(args.out, f"pred_{c['name']}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
            panels.append((c, t, step, preds, strip, box))
            icp_figure(P0, P1, info["icp"], os.path.join(args.out, f"icp_{c['name']}.png"), c["name"])

            # robustness: every triplet of the clip with the same step
            Y = c["yolo"]
            for tt in range(0, len(G) - 2 * step):
                o = Y[tt + 2 * step] if Y is not None else None
                pr = predict_all(G[tt], G[tt + step], None if o is None else o[:, :2], None if o is None else o[:, 2],
                                 args.lam_obs, obs_prev=None if Y is None else Y[[tt, tt + step], :, :2])
                g2 = G[tt + 2 * step]
                allrows.append(dict(clip=c["name"], t=tt, motion=float(np.linalg.norm(g2 - G[tt + step], axis=1).mean()),
                                    **{m: mpjpe_abs(pr[m], g2) for m in METHODS + ["yolo", "yolo_raw"] if m in pr}))

    # ---- tables ----------------------------------------------------------
    def wcsv(path, rr):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); w.writeheader()
            for r in rr:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    wcsv(os.path.join(args.out, "triplets.csv"), triplets)
    wcsv(os.path.join(args.out, "mpjpe_selected.csv"), rows)
    wcsv(os.path.join(args.out, "mpjpe_per_joint.csv"), perjoint)
    wcsv(os.path.join(args.out, "mpjpe_all_triplets.csv"), allrows)
    summ = {}
    for name in dict.fromkeys(r["clip"] for r in allrows):
        rr = [r for r in allrows if r["clip"] == name]
        summ[name] = {m: dict(mean=float(np.mean([r[m] for r in rr])), median=float(np.median([r[m] for r in rr])),
                              p90=float(np.percentile([r[m] for r in rr], 90)))
                      for m in METHODS + ["yolo", "yolo_raw"] if m in rr[0]}
        summ[name]["n_triplets"] = len(rr)
    json.dump(summ, open(os.path.join(args.out, "summary_all_triplets.json"), "w"), indent=1)

    # ---- plots -----------------------------------------------------------
    names = list(summ.keys())
    ms = [m for m in METHODS + ["yolo"] if all(m in summ[n] for n in names)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(names)); wd = 0.8 / len(ms)
    cols = {"static": "#bbbbbb", "const_velocity": "#f0b030", "icp": "#d62728", "ik_trend": "#1f77b4",
            "ik_trend_yolo": "#9467bd", "yolo": "#7f7f7f"}
    for k, m in enumerate(ms):
        ax.bar(x + (k - (len(ms) - 1) / 2) * wd, [summ[n][m]["median"] for n in names], wd, label=LABEL[m], color=cols[m])
    ax.set_xticks(x); ax.set_xticklabels([n.replace("Spin_discus_error_6_", "Discus ") for n in names], fontsize=8)
    ax.set_ylabel("median MPJPE over all triplets (px)"); ax.legend(fontsize=7, ncol=3); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Robustness: every triplet of every clip", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "mpjpe_all_triplets.png"), dpi=130); plt.close(fig)

    # error vs motion (all triplets)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for m, cc in [("icp", "#d62728"), ("ik_trend", "#1f77b4"), ("const_velocity", "#f0b030")]:
        ax.scatter([r["motion"] for r in allrows], [r[m] for r in allrows], s=5, alpha=0.4, c=cc, label=LABEL[m])
    ax.set_xlabel("true motion of the joints t+1 -> t+2 (mean px)"); ax.set_ylabel("MPJPE (px)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("Prediction error grows with motion", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "error_vs_motion.png"), dpi=130); plt.close(fig)

    grid = np.vstack([np.pad(st, ((0, 6), (0, 0), (0, 0)), constant_values=255) for _, _, _, _, st, _ in panels])
    cv2.imwrite(os.path.join(args.out, "preds_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # ---- show / video ------------------------------------------------------
    vw = None
    for c, t, step, preds, strip, box in panels:
        frames = []
        for k, (fi, lab, P) in enumerate([(t, "t", c["gt"][t]), (t + step, "t+1", c["gt"][t + step]),
                                         (t + 2 * step, "t+2 (to predict)", c["gt"][t + 2 * step])]):
            f = read_frame(c["video"], fi)
            draw_pose(f, P, COL["gt"] if k < 2 else (255, 255, 255), 3, 5)
            X0, Y0, X1, Y1 = box
            cr = cv2.resize(f[Y0:Y1, X0:X1], (strip.shape[0], strip.shape[0]))
            cv2.putText(cr, f"{c['name']}  frame {fi} = {lab}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            frames.append(cr)
        seq = [np.hstack([fr_, np.zeros((fr_.shape[0], strip.shape[1] - fr_.shape[1], 3), np.uint8)]) for fr_ in frames]
        seq.append(strip)
        for s_ in seq:
            if vw is None:
                vw = cv2.VideoWriter(os.path.join(args.out, "predictions.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1,
                                     (s_.shape[1], s_.shape[0]))
            for _ in range(2):
                vw.write(s_)
            if args.show:
                cv2.imshow("Pose prediction at t+2: ICP vs IK", s_)
                if (cv2.waitKey(args.still_ms if s_ is strip else 900) & 0xFF) == 27:
                    args.show = False; cv2.destroyAllWindows()
    if vw is not None:
        vw.release()
    if args.show:
        for f in ("mpjpe_all_triplets.png", "error_vs_motion.png"):
            cv2.imshow("Pose prediction: results", cv2.imread(os.path.join(args.out, f)))
            cv2.waitKey(4000)
        cv2.destroyAllWindows()

    print("\nMPJPE (px) on the chosen triplets:")
    print(f"{'clip':<28}" + "".join(f"{m:>16}" for m in METHODS + ["yolo"]))
    for name in dict.fromkeys(r["clip"] for r in rows):
        d = {r["method"]: r["mpjpe_px"] for r in rows if r["clip"] == name}
        print(f"{name:<28}" + "".join(f"{d[m]:>16.2f}" if m in d else f"{'-':>16}" for m in METHODS + ["yolo"]))
    print(f"Done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
