"""
yolo_observe.py - YOLO11-pose keypoints as OBSERVATIONS (not predictions)
=======================================================================
The lecture allows YOLO-pose "only as observations, not as prediction". Here it is run
on the video frames and cached; the IK solver can use the detection at t+2 as the
data term y_i (with the YOLO confidence as weight w_i). The athlete is the largest
person box (other people sit in the background of the lab).
    python yolo_observe.py <clip.mp4> [<clip2.mp4> ...]
"""
import os
import sys
import numpy as np
import cv2


def run(video, model_path, out_path, imgsz=640):
    from ultralytics import YOLO
    model = YOLO(model_path if os.path.exists(model_path) else "yolo11m-pose.pt")
    cap = cv2.VideoCapture(video)
    res = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = model(f, imgsz=imgsz, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            res.append(np.full((17, 3), np.nan)); continue
        b = r.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
        res.append(np.c_[r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy()])
    cap.release()
    np.save(out_path, np.array(res))
    return np.array(res)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    model = os.path.join(os.path.dirname(here), "models", "yolo11m-pose.pt")
    for v in sys.argv[1:]:
        out = v.replace(".mp4", "_yolo.npy")
        a = run(v, model, out)
        print(v, a.shape)
