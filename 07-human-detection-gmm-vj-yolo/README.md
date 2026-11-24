# 07 – Finding people in video: GMM vs Viola–Jones vs YOLO

*Submitted 23 Nov 2026*

Three ways of detecting people, tried on two very different clips:

- **Case A – soccer:** `104.mp4` (Kaggle football videos dataset), frames 290–420. A high broadcast view of a goal-mouth scramble, 17–18 small overlapping players, camera almost still and then zooming in.
- **Case B – one person:** a kettlebell swing filmed on a tripod (course video `KBswingFL.mp4`).

Short version: YOLO wins on both, background subtraction only works while the camera and the person cooperate, and Viola–Jones didn't find a single person.

![Soccer frame 370: GMM, Viola–Jones, YOLO](outputs/compare_A_370.jpg)

## Methods

- **GMM:** OpenCV MOG2, shadow pixels removed, opening + closing, then keep person-sized upright blobs (for soccer, only on the grass).
- **Viola–Jones:** OpenCV's pretrained full-body Haar cascade (also tried upper/lower body).
- **YOLO:** YOLO11m (COCO), person class, confidence 0.25, NMS IoU 0.7.
- **Ground truth:** I boxed everyone on the pitch in 4 soccer frames (68 people) and the athlete in 4 kettlebell frames (`data/annotations.json`, editable with `annotate.py`). A detection counts if IoU ≥ 0.5.

## Results

Soccer, 68 people in 4 frames:

| | GMM | Viola–Jones | YOLO |
|---|---|---|---|
| TP / FP / FN | 37 / 19 / 31 | 0 / 6 / 68 | 65 / 3 / 3 |
| Precision | 0.66 | 0.00 | 0.96 |
| Recall | 0.54 | 0.00 | 0.96 |

Kettlebell, mean IoU with my box: GMM 0.35, Viola–Jones 0.00, YOLO 0.94. The GMM only sees what moves (arms, kettlebell, upper body); his legs never move, so they become background.

Some things I found by changing settings:
- Removing shadows helped on soccer (recall 0.44 → 0.54) but hurt on the kettlebell, where his darker arms in front of the wall look like shadow.
- Even the gentle zoom at the end of the soccer clip doubled the GMM foreground area. A real pan turns the crowd completely white.
- All 27 Viola–Jones cascade/scale/minNeighbors combinations gave zero correct detections. The cascades learned upright pedestrians seen from the side, not players from above or a man with his arms overhead.
- YOLO's sweet spot was confidence 0.25–0.5 with NMS IoU 0.5–0.7.

The GMM is still worth knowing: with a fixed camera (CCTV, a tactical cam) it's about 25× faster than YOLO on my laptop.

Report: [`report/Report_Human_Detection.pdf`](report/Report_Human_Detection.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python run_video.py --case B --show     # kettlebell, ~1 min
python run_video.py --case A --show     # soccer, ~10 min on a laptop CPU (add --no-vj to speed up)
python evaluate.py                      # TP/FP/FN, precision, recall, IoU + comparison figures
python experiments.py --show            # shadows, camera motion, Haar features, VJ and YOLO settings
```

Put `104.mp4` and `KBswingFL.mp4` in a `data/` folder next to `code/` (not included). The Haar cascades are in `models/` (from OpenCV); YOLO weights download automatically.

## Files

```
code/detectors.py     GMM (MOG2 + clean-up), Viola–Jones, YOLO, settings per case
code/run_video.py     runs all three on a clip with a live 4-view window
code/evaluate.py      metrics against the ground truth + comparison figures
code/experiments.py   parameter / condition studies
code/annotate.py      annotation tool
data/annotations.json my hand-drawn ground-truth boxes
outputs/              metrics_*.csv, compare_*.jpg, masks, experiments/
```
