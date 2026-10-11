"""
common.py
---------
Shared helpers for Parts A-D: file locations, model loading, the COCO
keypoint layout, small display utilities.

Everything that is specific to one part lives in that part's own file:
    part_a_shape_histogram.py   Part A  (YOLO person mask + shape histogram)
    part_b_hu_moments.py        Part B  (Hu moments of the same masks)
    part_c_pose.py              Part C  (2D pose: YOLO vs MediaPipe)
    part_d_activity.py          Part D  (pose over the video + heatmap video)
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The five course images, in the order of the movement (frame number = time)
FRAMES = ["frame_00019.jpg", "frame_00022.jpg", "frame_00025.jpg",
          "frame_00034.jpg", "frame_00075.jpg"]
VIDEO = "snatch_F_blur.mp4"

# Short names used in tables / plots (phase of the snatch in each frame)
PHASE = {
    "frame_00019.jpg": "19: bar at mid-thigh",
    "frame_00022.jpg": "22: bar at hips",
    "frame_00025.jpg": "25: full extension",
    "frame_00034.jpg": "34: receiving in a squat",
    "frame_00075.jpg": "75: standing, bar overhead",
}

# Models (downloaded automatically by Ultralytics the first time)
SEG_MODEL = "yolo11m-seg.pt"     # instance segmentation  -> Part A / B masks
POSE_MODEL = "yolo11m-pose.pt"   # 17 COCO keypoints      -> Part C / D
IMGSZ = 1280                     # inference size: the person is ~1/3 of a 4K
                                 # frame, 1280 keeps hands/feet several px wide

# COCO-17 keypoints (YOLO pose order)
COCO_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip",
              "left_knee", "right_knee", "left_ankle", "right_ankle"]
COCO_FACE = [0, 1, 2, 3, 4]                       # excluded in Part C
COCO_BODY = [i for i in range(17) if i not in COCO_FACE]
COCO_SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
                 (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

_models = {}


def yolo(name, models_dir):
    """Load a YOLO model once and cache it.

    If the .pt file is not in `models_dir`, Ultralytics downloads it there.
    """
    if name not in _models:
        from ultralytics import YOLO
        os.makedirs(models_dir, exist_ok=True)
        path = os.path.join(models_dir, name)
        _models[name] = YOLO(path if os.path.exists(path) else name)
    return _models[name]


def largest_person(boxes):
    """Index of the person with the largest bounding box (the athlete).

    All images contain a single athlete, but YOLO can return small spurious
    detections (e.g. a reflection); the athlete is by far the biggest one.
    """
    xyxy = boxes.xyxy.cpu().numpy()
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    return int(np.argmax(area))


def read_image(data_dir, name):
    img = cv2.imread(os.path.join(data_dir, name))
    if img is None:
        raise FileNotFoundError(f"Cannot read {os.path.join(data_dir, name)}")
    return img


def fit_width(img, width=1280):
    """Resize for display / saving (keeps the aspect ratio)."""
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def show(win, img, args, wait_ms=None):
    """Show an image if --show was given (used for the screen recording).

    Returns False when the user pressed Esc (then display is switched off).
    """
    if not args.show:
        return True
    cv2.imshow(win, fit_width(img, 1280))
    k = cv2.waitKey(args.still_ms if wait_ms is None else wait_ms) & 0xFF
    if k == 27:
        args.show = False
        cv2.destroyAllWindows()
        return False
    return True


def show_file(win, path, args):
    """Display a saved figure (PNG) with OpenCV."""
    if args.show:
        img = cv2.imread(path)
        if img is not None:
            show(win, img, args)


def save_matrix_csv(path, M, labels, fmt="{:.4f}"):
    """Write a labelled square matrix (e.g. a distance matrix) to CSV."""
    with open(path, "w") as fh:
        fh.write("," + ",".join(labels) + "\n")
        for lab, row in zip(labels, M):
            fh.write(lab + "," + ",".join(fmt.format(v) for v in row) + "\n")
