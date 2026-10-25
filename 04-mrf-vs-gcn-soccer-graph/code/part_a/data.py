"""
data.py - Part A data: yoga images -> COCO keypoints -> train/test split
=======================================================================
Dataset (public, MIT licence):
    Manoj Kumar H S, "Yoga-Poses-Dataset", GitHub, 2024.
    https://github.com/Manoj-2702/Yoga_Poses-Dataset
    8 yoga poses, ~60 photos each (folder TRAIN/<pose>/Images).

Steps
  1. list the images (one folder per class)
  2. drop near-duplicate photos (web-scraped sets often contain the same
     picture twice; a duplicate in train AND test would inflate accuracy)
  3. run the pre-trained YOLO11m-pose model (Ultralytics, trained on COCO)
     to get 17 COCO keypoints of the main person; results are cached
  4. stratified train/test split with a fixed seed (same split for both
     methods, so the comparison is fair)
"""
import glob
import os

import cv2
import numpy as np

CLASSES = ["ArdhaChandrasana", "BaddhaKonasana", "Downward_dog", "Natarajasana",
           "Triangle", "UtkataKonasana", "Veerabhadrasana", "Vrukshasana"]
# English names, used in figures
NICE = {"ArdhaChandrasana": "Half moon", "BaddhaKonasana": "Bound angle",
        "Downward_dog": "Downward dog", "Natarajasana": "Dancer",
        "Triangle": "Triangle", "UtkataKonasana": "Goddess",
        "Veerabhadrasana": "Warrior", "Vrukshasana": "Tree"}
EXTS = (".jpg", ".jpeg", ".png")


def list_images(root):
    items = []
    for ci, c in enumerate(CLASSES):
        for f in sorted(glob.glob(os.path.join(root, c, "*"))):
            if f.lower().endswith(EXTS):
                items.append((f, ci))
    if not items:
        raise FileNotFoundError(
            f"No images under {root}. Expected {root}/<pose>/<image>.jpg - see README.")
    return items


def dhash(img, size=8):
    """64-bit difference hash: compares neighbouring pixels of a tiny gray copy."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size),
                   interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


def deduplicate(items, max_bits=4):
    """Keep the first of any group of images whose hashes differ in <= max_bits."""
    keep, hashes = [], []
    for f, c in items:
        img = cv2.imread(f)
        if img is None:
            continue
        h = dhash(img)
        if any(np.count_nonzero(h != g) <= max_bits for g in hashes):
            continue
        hashes.append(h)
        keep.append((f, c))
    return keep


def extract_keypoints(items, model_path, cache, root, imgsz=640):
    """YOLO11m-pose keypoints (17 x [x, y, conf]) of the largest person.

    Images without a detected person are dropped (and counted in the report).
    The cache stores paths relative to the dataset folder, so it still works
    after the project is moved.
    """
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        files = [os.path.join(root, f) for f in z["files"]]
        return files, z["labels"], z["kps"], list(z["dropped"])
    from ultralytics import YOLO
    model = YOLO(model_path if os.path.exists(model_path) else "yolo11m-pose.pt")
    files, labels, kps, dropped = [], [], [], []
    for k, (f, c) in enumerate(items):
        r = model(f, imgsz=imgsz, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            dropped.append(f)
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])))
        xy = r.keypoints.xy[i].cpu().numpy()
        cf = r.keypoints.conf[i].cpu().numpy()
        kps.append(np.concatenate([xy, cf[:, None]], 1))
        files.append(f); labels.append(c)
        if (k + 1) % 50 == 0:
            print(f"    keypoints: {k + 1}/{len(items)}")
    labels, kps = np.array(labels), np.array(kps, dtype=np.float32)
    rel = [os.path.relpath(f, root) for f in files]
    np.savez(cache, files=np.array(rel), labels=labels, kps=kps,
             dropped=np.array([os.path.relpath(f, root) for f in dropped]))
    return files, labels, kps, dropped


def stratified_split(labels, test_frac=0.4, seed=0):
    """Same fraction of every class in the test set; fixed seed."""
    rng = np.random.default_rng(seed)
    test = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        test[idx[:int(round(test_frac * len(idx)))]] = True
    return np.flatnonzero(~test), np.flatnonzero(test)
