"""
PART C - Skeleton / graph pose: YOLO vs MediaPipe
=================================================
For each of the five images, recover the 2D body pose with
    * Ultralytics YOLO pose  (yolo11m-pose, 17 COCO keypoints, 2D), and
    * Google MediaPipe Pose  (33 landmarks with x, y, z; only the 2D image
      projection x, y is used here),
draw each one on the image SEPARATELY, and compare them.

Face keypoints are excluded as required:
    YOLO      : drop COCO 0-4 (nose, eyes, ears)      -> 12 body points
    MediaPipe : drop landmarks 0-10 (nose, eyes, ears, mouth)
                -> 22 body points (shoulders ... ankles, plus 3 hand points
                   per hand and heel / foot-index per foot)

For a numeric comparison the 12 points that exist in both models are paired
(shoulders, elbows, wrists, hips, knees, ankles; both models use the
person's own left/right) and their distance is expressed as a percentage of
the torso length (mid-shoulder to mid-hip), so it does not depend on image
resolution or on how far the athlete stands from the camera.

MediaPipe versions
------------------
Older MediaPipe (< 0.10.30) ships the "solutions" API with the pose models
inside the package. Newer versions only have the "tasks" API, which needs a
.task model file; it is downloaded automatically to models/ the first time.
Both use the same "full" pose model, so results are equivalent.
"""
import os
import urllib.request

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FRAMES, PHASE, POSE_MODEL, IMGSZ, COCO_NAMES, COCO_BODY, COCO_SKELETON,
                    yolo, largest_person, read_image, show, show_file)

# MediaPipe body landmarks (face = 0..10 excluded) and their connections
MP_BODY = list(range(11, 33))
MP_SKELETON = [(11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
               (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
               (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
               (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]
MP_NAMES = {11: "l_shoulder", 12: "r_shoulder", 13: "l_elbow", 14: "r_elbow", 15: "l_wrist",
            16: "r_wrist", 17: "l_pinky", 18: "r_pinky", 19: "l_index", 20: "r_index",
            21: "l_thumb", 22: "r_thumb", 23: "l_hip", 24: "r_hip", 25: "l_knee",
            26: "r_knee", 27: "l_ankle", 28: "r_ankle", 29: "l_heel", 30: "r_heel",
            31: "l_foot_index", 32: "r_foot_index"}
# the 12 joints both models share:  COCO index -> MediaPipe index
COCO_TO_MP = {5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24,
              13: 25, 14: 26, 15: 27, 16: 28}

MP_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

LEFT_COL, RIGHT_COL, MID_COL = (255, 140, 0), (0, 140, 255), (0, 220, 0)   # BGR


# --------------------------------------------------------------------------
# Pose estimators
# --------------------------------------------------------------------------
def yolo_pose(img, models_dir):
    """17 COCO keypoints of the largest person: (xy [17x2] pixels, conf [17])."""
    res = yolo(POSE_MODEL, models_dir)(img, imgsz=IMGSZ, verbose=False)[0]
    if res.keypoints is None or len(res.boxes) == 0:
        return None, None
    k = largest_person(res.boxes)
    xy = res.keypoints.xy[k].cpu().numpy().astype(np.float64)
    conf = res.keypoints.conf[k].cpu().numpy() if res.keypoints.conf is not None \
        else np.ones(17)
    return xy, conf


def mediapipe_pose(img, models_dir):
    """33 MediaPipe landmarks projected on the image: (xy [33x2] px, visibility [33]).

    MediaPipe returns x, y normalised to [0, 1] (the 2D projection) plus a
    relative depth z; only x, y are used, converted to pixels.
    """
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    H, W = img.shape[:2]

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        # legacy "solutions" API (MediaPipe < 0.10.30); model_complexity=1 = full model
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                    min_detection_confidence=0.5) as pose:
            r = pose.process(rgb)
        if r.pose_landmarks is None:
            return None, None
        lms = r.pose_landmarks.landmark
    else:
        # "tasks" API (MediaPipe >= 0.10.30): needs the .task model file
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        path = os.path.join(models_dir, "pose_landmarker_full.task")
        if not os.path.exists(path):
            os.makedirs(models_dir, exist_ok=True)
            print(f"  downloading MediaPipe model -> {path}")
            urllib.request.urlretrieve(MP_TASK_URL, path)
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.5)
        with vision.PoseLandmarker.create_from_options(opts) as landmarker:
            r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.pose_landmarks:
            return None, None
        lms = r.pose_landmarks[0]

    xy = np.array([[l.x * W, l.y * H] for l in lms], dtype=np.float64)
    vis = np.array([l.visibility if getattr(l, "visibility", None) is not None else 1.0
                    for l in lms])
    return xy, vis


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def _side_colour(name):
    if name.startswith("l"):
        return LEFT_COL
    if name.startswith("r"):
        return RIGHT_COL
    return MID_COL


def draw_skeleton(img, xy, conf, points, edges, names, thr=0.3, scale=1.0):
    """Draw the given points/edges. Left side blue, right side orange.

    Points with confidence < thr are drawn hollow (and their bones dashed-
    looking thin) so unreliable detections are visible instead of hidden.
    """
    out = img.copy()
    t = max(2, int(round(img.shape[1] / 450 * scale)))
    for a, b in edges:
        if a in points and b in points:
            pa, pb = tuple(np.round(xy[a]).astype(int)), tuple(np.round(xy[b]).astype(int))
            ok = conf[a] >= thr and conf[b] >= thr
            col = _side_colour(names[a]) if names[a][0] == names[b][0] else MID_COL
            cv2.line(out, pa, pb, col if ok else (160, 160, 160), t if ok else max(1, t // 2),
                     cv2.LINE_AA)
    for i in points:
        p = tuple(np.round(xy[i]).astype(int))
        col = _side_colour(names[i])
        if conf[i] >= thr:
            cv2.circle(out, p, int(2.2 * t), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, p, int(1.6 * t), col, -1, cv2.LINE_AA)
        else:
            cv2.circle(out, p, int(1.8 * t), col, max(1, t // 2), cv2.LINE_AA)
    return out


def person_crop(img, pts, margin=0.25):
    """Crop around the keypoints (with margin) so the skeleton is readable."""
    H, W = img.shape[:2]
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = int(max(0, x0 - margin * w)), int(min(W, x1 + margin * w))
    y0, y1 = int(max(0, y0 - margin * h)), int(min(H, y1 + margin * h))
    return slice(y0, y1), slice(x0, x1)


def label_box(img, text):
    out = img.copy()
    s = max(0.6, img.shape[1] / 900)
    cv2.rectangle(out, (0, 0), (out.shape[1], int(36 * s)), (30, 30, 30), -1)
    cv2.putText(out, text, (8, int(25 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
# Part C driver
# --------------------------------------------------------------------------
def run(args):
    out = os.path.join(args.out, "part_c")
    os.makedirs(out, exist_ok=True)
    print("\n================ PART C: 2D pose, YOLO vs MediaPipe ================")

    coco_names = {i: ("l" if "left" in n else "r" if "right" in n else "m") + "_" +
                  n.split("_")[-1] for i, n in enumerate(COCO_NAMES)}
    pairs_c = list(COCO_TO_MP.keys())
    err_rows, crops_y, crops_m = [], [], []

    for name in FRAMES:
        img = read_image(args.data, name)
        y_xy, y_cf = yolo_pose(img, args.models)
        m_xy, m_vis = mediapipe_pose(img, args.models)
        if y_xy is None or m_xy is None:
            print(f"  {name}: pose not found (YOLO={y_xy is not None}, MP={m_xy is not None})")
            continue

        # same crop for both models so the two pictures are directly comparable
        both = np.vstack([y_xy[COCO_BODY], m_xy[MP_BODY]])
        sy, sx = person_crop(img, both)
        im_y = draw_skeleton(img, y_xy, y_cf, COCO_BODY, COCO_SKELETON, coco_names)[sy, sx]
        im_m = draw_skeleton(img, m_xy, m_vis, MP_BODY, MP_SKELETON, MP_NAMES)[sy, sx]
        im_y = label_box(im_y, f"YOLO pose - {PHASE[name]}")
        im_m = label_box(im_m, f"MediaPipe (2D projection) - {PHASE[name]}")
        py = os.path.join(out, f"yolo_{name[:-4]}.png")
        pm = os.path.join(out, f"mediapipe_{name[:-4]}.png")
        cv2.imwrite(py, im_y); cv2.imwrite(pm, im_m)

        # extra figure for the comparison only: both skeletons on one image,
        # 12 shared joints, YOLO = green, MediaPipe = magenta
        cmp_img = img.copy()
        t = max(2, img.shape[1] // 500)
        for model_xy, col, idx in ((y_xy, (60, 220, 60), lambda c: c),
                                   (m_xy, (255, 0, 255), lambda c: COCO_TO_MP[c])):
            for a, b in COCO_SKELETON:
                cv2.line(cmp_img, tuple(np.round(model_xy[idx(a)]).astype(int)),
                         tuple(np.round(model_xy[idx(b)]).astype(int)), col, t, cv2.LINE_AA)
            for c in COCO_TO_MP:
                cv2.circle(cmp_img, tuple(np.round(model_xy[idx(c)]).astype(int)), 2 * t, col, -1,
                           cv2.LINE_AA)
        cmp_img = label_box(cmp_img[sy, sx], f"{PHASE[name]}: YOLO (green) vs MediaPipe (magenta)")
        cv2.imwrite(os.path.join(out, f"compare_{name[:-4]}.png"), cmp_img)
        crops_y.append(im_y); crops_m.append(im_m)
        show("Part C - YOLO pose", im_y, args)
        show("Part C - MediaPipe pose", im_m, args)

        # numeric comparison on the 12 shared joints
        torso = np.linalg.norm((y_xy[5] + y_xy[6]) / 2 - (y_xy[11] + y_xy[12]) / 2)
        d = np.array([np.linalg.norm(y_xy[c] - m_xy[COCO_TO_MP[c]]) for c in pairs_c])
        err_rows.append((name, 100 * d / torso, y_cf[pairs_c], m_vis[[COCO_TO_MP[c] for c in pairs_c]]))
        np.savez(os.path.join(out, f"keypoints_{name[:-4]}.npz"), yolo_xy=y_xy, yolo_conf=y_cf,
                 mediapipe_xy=m_xy, mediapipe_vis=m_vis)
        worst = int(np.argmax(d))
        print(f"  {name}: mean YOLO-MP gap {np.mean(100 * d / torso):.1f}% of torso, "
              f"largest at {COCO_NAMES[pairs_c[worst]]} ({100 * d[worst] / torso:.0f}%)")

    # table: joint gap (% torso) per image
    joints = [COCO_NAMES[c] for c in pairs_c]
    with open(os.path.join(out, "yolo_vs_mediapipe_gap_pct_torso.csv"), "w") as fh:
        fh.write("frame," + ",".join(joints) + ",mean\n")
        for name, e, _, _ in err_rows:
            fh.write(name[6:11].lstrip("0") + "," + ",".join(f"{v:.1f}" for v in e) +
                     f",{e.mean():.1f}\n")
    with open(os.path.join(out, "confidences.csv"), "w") as fh:
        fh.write("frame,model," + ",".join(joints) + "\n")
        for name, _, yc, mv in err_rows:
            lab = name[6:11].lstrip("0")
            fh.write(f"{lab},yolo_conf," + ",".join(f"{v:.2f}" for v in yc) + "\n")
            fh.write(f"{lab},mediapipe_visibility," + ",".join(f"{v:.2f}" for v in mv) + "\n")

    E = np.array([e for _, e, _, _ in err_rows])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(E, cmap="YlOrRd", vmin=0, vmax=max(25, E.max()))
    ax.set_xticks(range(len(joints))); ax.set_xticklabels([j.replace("_", "\n") for j in joints], fontsize=7)
    ax.set_yticks(range(len(err_rows))); ax.set_yticklabels([PHASE[n] for n, *_ in err_rows], fontsize=8)
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            ax.text(j, i, f"{E[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_title("Distance between YOLO and MediaPipe joints (% of torso length)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    p = os.path.join(out, "yolo_vs_mediapipe_gap.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    show_file("Part C - YOLO vs MediaPipe", p, args)
    return err_rows
