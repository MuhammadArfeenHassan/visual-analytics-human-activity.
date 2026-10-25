"""
skeleton.py - the COCO skeleton shared by both Part A methods
=============================================================
YOLO pose returns the 17 COCO keypoints. Both classifiers see the body as a
graph built from these points:

* GCN  : nodes = the 17 joints, edges = the standard COCO skeleton (19 bones).
* MRF  : nodes = 12 body segments (bones), edges = bones that share a joint,
         arranged as a tree (the kinematic chain of the body).

This file holds the skeleton definitions plus the small geometric helpers
(normalisation, mirroring, bone orientations) used by both.
"""
import numpy as np

COCO_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
              "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
              "l_knee", "r_knee", "l_ankle", "r_ankle"]

# standard COCO skeleton (0-indexed), used as the GCN adjacency
COCO_EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
              (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
              (3, 5), (4, 6)]

# left <-> right index swap used for mirroring
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# ---- MRF variables: 12 body segments --------------------------------------
# each bone is (start joint, end joint); "neck" uses the mid-shoulder point
MID_SH, MID_HIP = -1, -2          # virtual points
BONES = {
    "head":        (MID_SH, 0),     # mid-shoulder -> nose (head tilt / facing)
    "shoulders":   (6, 5),          # right shoulder -> left shoulder
    "l_upper_arm": (5, 7),
    "l_forearm":   (7, 9),
    "r_upper_arm": (6, 8),
    "r_forearm":   (8, 10),
    "trunk":       (MID_HIP, MID_SH),
    "hips":        (12, 11),
    "l_thigh":     (11, 13),
    "l_shin":      (13, 15),
    "r_thigh":     (12, 14),
    "r_shin":      (14, 16),
}
BONE_NAMES = list(BONES)
# tree over the bones (kinematic chain rooted at the trunk): 12 nodes, 11 edges
BONE_TREE = [("trunk", "shoulders"), ("trunk", "hips"), ("trunk", "head"),
             ("shoulders", "l_upper_arm"), ("l_upper_arm", "l_forearm"),
             ("shoulders", "r_upper_arm"), ("r_upper_arm", "r_forearm"),
             ("hips", "l_thigh"), ("l_thigh", "l_shin"),
             ("hips", "r_thigh"), ("r_thigh", "r_shin")]
# mirror map for bones (left/right swap)
BONE_FLIP = {b: (b.replace("l_", "#").replace("r_", "l_").replace("#", "r_")
                 if b[:2] in ("l_", "r_") else b) for b in BONE_NAMES}

N_ORIENT = 8                       # orientation bins of 45 degrees
UNKNOWN = N_ORIENT                 # extra state: bone not visible


def _point(kp, idx):
    if idx == MID_SH:
        return (kp[5, :2] + kp[6, :2]) / 2, min(kp[5, 2], kp[6, 2])
    if idx == MID_HIP:
        return (kp[11, :2] + kp[12, :2]) / 2, min(kp[11, 2], kp[12, 2])
    return kp[idx, :2], kp[idx, 2]


def normalise(kp):
    """Translate to the body centre and scale to unit size.

    Centre = mean of shoulders and hips; scale = largest side of the
    keypoint bounding box. Removes where the person is in the photo and how
    big they are, but keeps orientation (up is still up).
    """
    out = kp.copy()
    xy = kp[:, :2]
    ok = kp[:, 2] > 0.3
    centre = xy[[5, 6, 11, 12]].mean(0)
    span = xy[ok].max(0) - xy[ok].min(0) if ok.sum() >= 2 else np.array([1.0, 1.0])
    out[:, :2] = (xy - centre) / max(span.max(), 1e-6)
    return out


def mirror(kp):
    """Horizontal flip (x -> -x) with left/right joints swapped.

    A tree pose done on the left leg is the same class as on the right leg,
    so both methods are trained on the original + mirrored skeletons.
    """
    out = kp[FLIP_IDX].copy()
    out[:, 0] = -out[:, 0]
    return out


def bone_states(kp, conf_thr=0.3):
    """Discrete orientation (0..7) of every bone, or UNKNOWN if not visible.

    Bin 0 = pointing right, bins go counter-clockwise in 45 deg steps
    (image y points down, so it is flipped to make 'up' = 90 deg).
    """
    states = {}
    for b, (i, j) in BONES.items():
        p, ci = _point(kp, i)
        q, cj = _point(kp, j)
        if min(ci, cj) < conf_thr:
            states[b] = UNKNOWN
            continue
        ang = np.degrees(np.arctan2(-(q[1] - p[1]), q[0] - p[0])) % 360
        states[b] = int(((ang + 22.5) % 360) // 45)
    return states


def bone_segment(kp, bone):
    """Pixel end points of a bone (for drawing)."""
    i, j = BONES[bone]
    return _point(kp, i)[0], _point(kp, j)[0]
