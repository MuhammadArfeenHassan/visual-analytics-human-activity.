# 01 – Player detection + optical flow vs block matching

*Submitted 18 Sep 2026*

First assignment of the course. Two things in one:

1. **Motion.** On five clips (a soccer broadcast and four lifting videos: snatch and kettlebell swing, each filmed from the front and at 45°) I computed dense optical flow and block-matching motion for the first 50 frames and compared the two.
2. **Players.** On the soccer clip I found the players and split them into teams using only colour, position and time (no motion, no deep learning).

![Soccer: input with team dots, Farnebäck flow, block matching, both overlaid](results/soccer/snapshot.png)

## What I did

- **Optical flow:** OpenCV Farnebäck (window 25 px, 15 px for soccer because the players are small).
- **Block matching:** my own full-search block matching, 16×16 blocks, sum of absolute differences.
- **Comparison:** end-point error and angular error between the two fields, plus how well each one predicts the next frame (warp frame t+1 back, measure PSNR). DIS optical flow is a third opinion.
- **Players:** remove the grass by hue, cut off everything above the far touchline (RANSAC line fit), then **DBSCAN** on pixels in (x, y, 3·t) over a 3-frame window, so I don't need to know how many players there are. Each detection gets a colour histogram (18 hue bins + white + dark), and **K-means** (K = 4, picked by silhouette score) on the histograms from all 50 frames gives the two teams, the officials and the painted lines.

## Results

| Video | PSNR optical flow (dB) | PSNR block matching (dB) |
|---|---|---|
| Soccer | 38.7 | 32.9 |
| Snatch, front | 40.4 | 33.9 |
| Snatch, 45° | 39.9 | 34.8 |
| KB swing, front | 42.6 | 38.9 |
| KB swing, 45° | 41.9 | 37.8 |

- On the lifting videos optical flow is clearly better (3.7–6.6 dB higher PSNR).
- On the soccer clip block matching actually gets the camera pan right on the plain grass (about 8 px/frame), where Farnebäck sees almost nothing. PSNR doesn't show this because flat grass looks the same either way.
- Player detection averages 7.9 people per frame: 140 Bayern, 194 Leipzig and 61 officials over the 50 frames.

All numbers are in `results/summary.csv` and per frame pair in `results/<video>/metrics.csv`. The full write-up is in [`report/`](report/).

## Run it

```bash
cd code
pip install -r requirements.txt
python main.py --data <folder with the videos> --show
```

`--show` plays the results live while they are computed. `--videos soccer` runs just one clip.

## Data (not included)

- `114.mp4` – soccer clip (Bayern vs Leipzig) from the Kaggle football videos dataset
- `snatchF.mp4`, `snatchFL.mp4`, `KBswingF.mp4`, `KBswingFL.mp4` – course videos

## Files

```
code/main.py            runs everything
code/optical_flow.py    Farnebäck + DIS
code/block_matching.py  full-search block matching
code/motion_compare.py  EPE, angular error, PSNR of the predicted frame
code/soccer_players.py  DBSCAN detection + K-means teams
code/video_io.py        reading frames
results/                snapshots, time series, metrics per video
report/                 the report (PDF)
```
