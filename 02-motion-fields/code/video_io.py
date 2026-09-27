"""
video_io.py
-----------
Small helpers for reading a fixed number of frames from a video file.

All five assignment videos are read through `load_frames`, so every later
stage (optical flow, block matching, player detection) works on exactly the
same pixels.  The 4K lifting clips are downscaled here with INTER_AREA,
which averages source pixels (i.e. it is a low-pass anti-aliasing filter),
so the downscale doubles as the first spatial-smoothing step.
"""
import cv2
import numpy as np


def load_frames(path, n_frames=50, start=0, max_width=None):
    """Read `n_frames` consecutive BGR frames starting at index `start`.

    Parameters
    ----------
    path : str         video file
    n_frames : int     how many frames to read (the assignment uses 50)
    start : int        first frame index
    max_width : int    if given and the video is wider, frames are resized so
                       that width == max_width (aspect ratio kept)

    Returns
    -------
    frames : list[np.ndarray]  BGR uint8 frames
    fps    : float             frame rate of the source video
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    frames = []
    while len(frames) < n_frames:
        ok, frame = cap.read()
        if not ok:                      # video shorter than requested
            break
        if max_width is not None and frame.shape[1] > max_width:
            scale = max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if len(frames) < 2:
        raise ValueError(f"{path}: need at least 2 frames, got {len(frames)}")
    return frames, fps


def to_gray_smoothed(frame, ksize=5, sigma=1.0):
    """Grayscale + small Gaussian blur.

    Both optical flow and block matching assume brightness constancy; the blur
    suppresses sensor noise and video-compression (macro-block) artefacts that
    would otherwise violate that assumption at the pixel level.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (ksize, ksize), sigma)
