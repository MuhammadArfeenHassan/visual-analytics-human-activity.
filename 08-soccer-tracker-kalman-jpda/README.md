# 08 – Multi-player soccer tracker from scratch

*Submitted 7 Dec 2026*

A tracker for soccer players where YOLO is **only** the detector. Everything else I wrote myself: the Kalman filter, the Hungarian algorithm, JPDA, the association cost, camera-motion compensation and track management. No tracker from any library (not Ultralytics' `track()`, not SORT/DeepSORT/ByteTrack, not OpenCV trackers).

Clip: `104.mp4` from the Kaggle football videos dataset (Arsenal vs Newcastle), frames 2236–2395, 6.4 s of one continuous wide shot with 15–19 players in view.

![Final tracks and IDs](outputs/final_tracks.jpg)

## How it works

1. **Detect** with YOLO11m (person class) at a low threshold, and let the tracker decide which boxes to trust.
2. **Camera motion** – estimate the pan with phase correlation on the background (players covered, score bar ignored) and move every track into the new frame.
3. **Predict** with a constant-velocity Kalman filter on the box `[cx, cy, w, h, ẋ, ẏ, ẇ, ḣ]`.
4. **Cost** for every track–detection pair inside the gate, with four terms: IoU, Mahalanobis distance (prediction deviation), appearance saliency (a saliency-weighted HSV histogram) and detection confidence.
5. **Hungarian** (my own Munkres with dummy rows/columns) for the one-to-one decision.
6. **JPDA** – when tracks compete for the same detections, score every joint hypothesis and get the probability β of each pairing. Each track then gets one update with the β-weighted evidence, so a near-tie doesn't get a hard wrong update.
7. **Track policy** – low-confidence boxes can update a track but never start one (the ByteTrack idea), new tracks need 3 matches in a row, lost tracks coast for up to 1 s with damped velocity.

![Referee and player crossing: with JPDA (top) vs hard Hungarian updates (bottom)](outputs/crossing_compare.jpg)

## Results

20 tracks in 160 frames, all confirmed, 15.9 tracks per frame on average. I checked every track by eye every 12 frames and around all the crowded moments and didn't find an identity switch.

To see what each part is worth I switched them off one at a time (ID switches / fragments against the checked tracks):

| Version | 25 fps | 12 fps | 8 fps |
|---|---|---|---|
| Full tracker | 0 / 0 | 17 / 8 | 11 / 7 |
| No JPDA (hard Hungarian) | 8 / 6 | 17 / 13 | 9 / 8 |
| No appearance term | 2 / 2 | 24 / 12 | 22 / 17 |
| IoU only (SORT-like) | 0 / 0 | 18 / 12 | 22 / 17 |
| Motion only (Mahalanobis) | 8 / 4 | 28 / 13 | 18 / 14 |
| No camera compensation | 0 / 0 | 44 / 21 | 58 / 42 |

JPDA is what keeps the referee and a player from swapping IDs when they cross, appearance halves the switches at low frame rates, and camera compensation matters most once the motion between frames gets bigger.

Report: [`report/Report_Soccer_Tracker.pdf`](report/Report_Soccer_Tracker.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python run_tracker.py --video <104.mp4> --show   # live 4-view window + tracking video (~30 s)
python figures.py --show                         # result figures
python experiments.py                            # ablations and lower frame rates (~4 min)
python hungarian.py                              # self-test of the Hungarian implementation
```

The YOLO detections for this segment are cached in `outputs/detections_2236_2395.json`, so no GPU is needed. The video itself isn't included (put it in `data/104.mp4` or pass `--video`).

## Files

```
code/tracker.py      one tracking step per frame: cost, gate, track policy
code/kalman.py       constant-velocity Kalman filter + β-weighted update
code/hungarian.py    Hungarian / Munkres with dummy nodes
code/jpda.py         joint association hypotheses and their probabilities
code/cues.py         pitch region, appearance saliency, camera motion
code/detect.py       YOLO detections (cached)
code/run_tracker.py  runs the tracker, live view, logs
code/figures.py, code/experiments.py, code/viz.py
outputs/             tracks.csv, ablations.csv, summary.json, figures
```
