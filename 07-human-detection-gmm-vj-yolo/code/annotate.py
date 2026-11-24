"""
annotate.py - draw / check the ground-truth person boxes by hand
================================================================
    python annotate.py --case A          (soccer evaluation frames)
    python annotate.py --case B          (kettlebell evaluation frames)

Shows each evaluation frame with the boxes already stored in data/annotations.json.
  left mouse drag : draw a new box around a visible person
  right click     : delete the box under the mouse
  i               : switch between "person" boxes (green) and "ignore" boxes (orange,
                    soccer only: pitch-side people that should count neither as TP nor FP)
  z               : undo the last box
  n / space       : next frame (saves)
  q / Esc         : save and quit
Boxes are stored in the working resolution of each case (soccer 1280x720, kettlebell
video scaled to 960x540). The window is enlarged 1.5x for the soccer frames so small
players are easier to box.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2

import detectors as D
from run_video import read_segment

ROOT = os.path.dirname(HERE)
ANN = os.path.join(ROOT, "data", "annotations.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["A", "B"], required=True)
    args = ap.parse_args()
    C = D.CASES[args.case]
    ann = json.load(open(ANN)) if os.path.exists(ANN) else {}
    ann.setdefault(args.case, {})
    ann.setdefault(args.case + "_ignore", {})
    zoom = 1.5 if args.case == "A" else 1.6
    frames = {i: f for i, f in read_segment(os.path.join(ROOT, "data", C["video"]), min(C["eval_frames"]),
                                            max(C["eval_frames"]), C["scale"]) if i in C["eval_frames"]}
    state = dict(start=None, cur=None, ignore=False)

    for fi in C["eval_frames"]:
        people = ann[args.case].setdefault(str(fi), [])
        ign = ann[args.case + "_ignore"].setdefault(str(fi), [])
        win = f"annotate case {args.case} frame {fi}"

        def on_mouse(ev, x, y, flags, _):
            boxes = ign if state["ignore"] else people
            x, y = x / zoom, y / zoom
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["start"] = (x, y)
            elif ev == cv2.EVENT_MOUSEMOVE and state["start"] is not None:
                state["cur"] = (x, y)
            elif ev == cv2.EVENT_LBUTTONUP and state["start"] is not None:
                (x0, y0) = state["start"]
                if abs(x - x0) > 3 and abs(y - y0) > 3:
                    boxes.append([round(min(x0, x), 1), round(min(y0, y), 1), round(max(x0, x), 1), round(max(y0, y), 1)])
                state["start"] = state["cur"] = None
            elif ev == cv2.EVENT_RBUTTONDOWN:
                for k in range(len(boxes) - 1, -1, -1):
                    b = boxes[k]
                    if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                        boxes.pop(k); break

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        while True:
            img = cv2.resize(frames[fi], None, fx=zoom, fy=zoom)
            for bl, col in ((people, (0, 255, 0)), (ign, (0, 140, 255))):
                for b in bl:
                    cv2.rectangle(img, (int(b[0] * zoom), int(b[1] * zoom)), (int(b[2] * zoom), int(b[3] * zoom)), col, 1)
            boxes = ign if state["ignore"] else people
            if state["start"] and state["cur"]:
                (x0, y0), (x1, y1) = state["start"], state["cur"]
                cv2.rectangle(img, (int(x0 * zoom), int(y0 * zoom)), (int(x1 * zoom), int(y1 * zoom)), (0, 255, 255), 1)
            cv2.putText(img, f"frame {fi}: {len(people)} people, {len(ign)} ignore   mode: {'IGNORE' if state['ignore'] else 'person'}"
                        "  (drag=add  right-click=delete  i=mode  z=undo  n=next  q=quit)",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(win, img)
            k = cv2.waitKey(20) & 0xFF
            if k == ord("z") and boxes:
                boxes.pop()
            elif k == ord("i"):
                state["ignore"] = not state["ignore"]
            elif k in (ord("n"), ord(" ")):
                break
            elif k in (ord("q"), 27):
                json.dump(ann, open(ANN, "w"), indent=1)
                cv2.destroyAllWindows()
                return
        cv2.destroyWindow(win)
        json.dump(ann, open(ANN, "w"), indent=1)
    cv2.destroyAllWindows()
    print("saved", ANN)


if __name__ == "__main__":
    main()
