"""
soccer_data.py - Part B input: public game-state data + the matching video
=========================================================================
Source (public, GitHub; dataset paper: Scott et al., "SoccerTrack: A Dataset
and Tracking Algorithm for Soccer With Fish-Eye and Drone Videos", CVPR
Workshops 2022; toolkit: https://github.com/AtomScott/SportsLabKit):

  sample_codf.csv        bird's-eye positions (metres) of all 22 players and
                         the ball, 750 frames at 25 fps (= 30 s of play).
                         Pitch: x in [0, 105], y in [0, 68].
  soccer_keypoints.json  65 pitch landmarks (metres) with their pixel
                         position in the panoramic camera -> homography.
  cool_vis.mp4           the panoramic broadcast video of the same clip
                         (6500 x 1000, 25 fps, first 74 frames), as shipped
                         in the toolkit's user guide (it already carries small
                         ID tags drawn by the toolkit).

Any longer video of the same clip (e.g. the full 30 s file from the
SoccerTrack Kaggle release) can be passed with --video; the code overlays as
many frames as both sources share.

Main dataset (default): SoccerTrack v2 (Scott et al., arXiv:2508.01802, 2025,
CC BY 4.0, https://huggingface.co/datasets/atomscott/soccertrack-v2).
  clip.mp4        40 s cut of the panoramic video of match 132877, 1st half,
                  from 10:00 (frames 15001-16000), scaled 4096 -> 1920 px wide
  clip_gsr.json   the matching game-state annotations (SoccerNet-GSR format):
                  per frame and player the pitch position (metres, centre
                  origin), the image box, role, team and jersey; plus the
                  annotated pitch lines.
"""
import json

import cv2
import numpy as np
import pandas as pd

PITCH_W, PITCH_H = 105.0, 68.0
FPS = 25.0


def load_positions(path):
    """Returns P (T x 22 x 2 metres), team (22,), jersey (22,), ball (T x 2, NaN if off)."""
    co = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    teams = co.columns.get_level_values(0)[::2].astype(int).to_numpy()
    ids = co.columns.get_level_values(1)[::2].astype(int).to_numpy()
    xy = co.to_numpy(dtype=np.float64).reshape(len(co), -1, 2)
    players = teams != 3                                  # team 3 = the ball
    P, ball = xy[:, players], xy[:, ~players][:, 0]
    # the ball track leaves the pitch when it is out of play / in the air:
    off = (ball[:, 0] < -5) | (ball[:, 0] > PITCH_W + 5) | (ball[:, 1] < -5) | (ball[:, 1] > PITCH_H + 5)
    ball[off] = np.nan
    # sort players: team 0 by jersey, then team 1 by jersey
    order = np.lexsort((ids[players], teams[players]))
    return P[:, order], teams[players][order], ids[players][order], ball


def load_homography(path):
    """Pitch (metres) -> image (pixels) homography from the landmark pairs (RANSAC)."""
    kp = json.load(open(path))
    src = np.array([json.loads(k.replace("(", "[").replace(")", "]")) for k in kp], np.float32)
    dst = np.array(list(kp.values()), np.float32)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    err = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)
    return H, float(np.median(err[inl.ravel() > 0]))


def load_video(path, max_frames=None):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        frames.append(f)
    cap.release()
    return frames


# --------------------------------------------------------------------------
# SoccerTrack v2 game-state file (SoccerNet-GSR JSON)
# --------------------------------------------------------------------------
# pitch-line end points with known pitch coordinates (centre origin, metres;
# y < 0 is the far touchline). (line name, which end, x, y)
_LANDMARKS = [("Side line top", 0, -52.5, -34), ("Side line right", 0, 52.5, -34),
              ("Middle line", 0, 0, -34), ("Middle line", -1, 0, 34),
              ("Side line left", -1, -52.5, 34), ("Side line right", -1, 52.5, 34),
              ("Big rect. left top", 0, -52.5, -20.16), ("Big rect. left top", 1, -36, -20.16),
              ("Big rect. left bottom", 0, -52.5, 20.16), ("Big rect. left bottom", 1, -36, 20.16),
              ("Big rect. right top", 0, 36, -20.16), ("Big rect. right top", 1, 52.5, -20.16),
              ("Big rect. right bottom", 0, 36, 20.16), ("Big rect. right bottom", 1, 52.5, 20.16),
              ("Small rect. left top", 0, -52.5, -9.16), ("Small rect. left top", 1, -47, -9.16),
              ("Small rect. left bottom", 0, -52.5, 9.16), ("Small rect. left bottom", 1, -47, 9.16),
              ("Small rect. right top", 0, 47, -9.16), ("Small rect. right top", 1, 52.5, -9.16),
              ("Small rect. right bottom", 0, 47, 9.16), ("Small rect. right bottom", 1, 52.5, 9.16)]


def load_gsr(path, max_corr=3000, seed=0):
    """Load a SoccerNet-GSR style file.

    Returns dict with
      P        T x N x 2  positions in metres, converted to x in [0,105], y in [0,68]
      team     N  (0 = 'left' team, 1 = 'right' team), jersey N, role N
      ball     T x 2 (NaN: the ball is not in this file)
      corr_pitch, corr_image   correspondences for the camera mapping
      image_size (w, h) of the annotation pixel space, frame ids
    """
    d = json.load(open(path))
    frames = sorted({int(str(im["image_id"])[-6:]) for im in d["images"]})
    fidx = {f: i for i, f in enumerate(frames)}
    objs = [a for a in d["annotations"] if a.get("supercategory") == "object"
            and a["attributes"].get("role") in ("player", "goalkeeper")]
    tracks = sorted({a["track_id"] for a in objs})
    info = {}
    for a in objs:
        at = a["attributes"]
        info.setdefault(a["track_id"], (0 if at.get("team") == "left" else 1,
                                        int(at.get("jersey") or 0), at.get("role")))
    tracks.sort(key=lambda t: (info[t][0], info[t][1]))
    tix = {t: i for i, t in enumerate(tracks)}
    T, N = len(frames), len(tracks)
    P = np.full((T, N, 2), np.nan)
    pitch_pts, img_pts = [], []
    for a in objs:
        bp, bi = a["bbox_pitch"], a["bbox_image"]
        x, y = bp["x_bottom_middle"], bp["y_bottom_middle"]
        t = fidx[int(str(a["image_id"])[-6:])]
        P[t, tix[a["track_id"]]] = (x + PITCH_W / 2, y + PITCH_H / 2)
        pitch_pts.append((x + PITCH_W / 2, y + PITCH_H / 2))
        img_pts.append((bi["x_center"], bi["y"] + bi["h"]))       # feet = bottom centre
    # fill short gaps (none in the provided clip) by carrying the last value
    for i in range(N):
        for t in range(1, T):
            if np.isnan(P[t, i, 0]):
                P[t, i] = P[t - 1, i]
    pitch_pts, img_pts = np.array(pitch_pts), np.array(img_pts)
    _, u = np.unique(pitch_pts.round(1), axis=0, return_index=True)
    u = np.random.default_rng(seed).permutation(u)[:max_corr]
    cp, ci = list(pitch_pts[u]), list(img_pts[u])
    im0 = d["images"][0]
    W, Hh = int(im0["width"]), int(im0["height"])
    lines = next((a["lines"] for a in d["annotations"] if a.get("supercategory") == "pitch"), {})
    n_land = 0
    for name, end, x, y in _LANDMARKS:
        pts = lines.get(name, [])
        if len(pts) >= 2:
            q = pts[end]
            cp.append((x + PITCH_W / 2, y + PITCH_H / 2)); ci.append((q["x"] * W, q["y"] * Hh))
            n_land += 1
    team = np.array([info[t][0] for t in tracks]); jersey = np.array([info[t][1] for t in tracks])
    role = np.array([info[t][2] for t in tracks])
    return dict(P=P, team=team, jersey=jersey, role=role, ball=np.full((T, 2), np.nan),
                corr_pitch=np.array(cp), corr_image=np.array(ci), n_landmarks=n_land,
                image_size=(W, Hh), frames=frames, name=d.get("info", {}).get("name", ""))
