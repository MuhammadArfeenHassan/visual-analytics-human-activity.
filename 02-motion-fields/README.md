# 02 – Motion fields: optical flow vs block matching

*Submitted 26 Sep 2026*

Same five videos as project 01, but this time the goal was to *show* the motion. For 50 consecutive frames of each video I computed two motion fields for every frame pair:

- (a) arrows for one random frame pair, optical flow next to block matching
- (b) a heatmap video of the motion magnitude for all 49 pairs

![Heatmap frame, soccer: optical flow (left) vs block matching (right)](outputs/soccer/b_heatmap_frame_41-42.png)

## What I did

- **Optical flow:** OpenCV Farnebäck. Gives a vector for every pixel, which is what a per-pixel heatmap needs.
- **Block matching (my own):** 16×16 blocks, SAD, ±32 px search. Exhaustive search took 1.8 s per pair, so I made it coarse-to-fine: exhaustive at 1/4 size, then refine ±2 px at 1/2 and full size, and also try the neighbours' vectors at the end so thin fast things like the barbell aren't lost. About 32× fewer operations, ~5× faster, and 97–99% of the vectors are the same as the exhaustive ones on the lifting videos.
- **Cleaning noisy vectors:** on flat or repeating surfaces many positions match equally well, so the vector is basically random. I replace a vector with its 3×3 neighbour median, but only if the median matches almost as well. A plain median filter smeared real edges and cost about 5 dB.
- Both plots use the same arrow scale and both heatmaps use one colour scale per video, so they can be compared directly.

## Results

| Video | Mean motion OF / BM (px) | OF time (ms) | BM time (ms) | Exhaustive BM (ms) |
|---|---|---|---|---|
| Soccer | 2.33 / 3.77 | 267 | 711 | 1800 |
| Snatch, front | 0.66 / 0.60 | 168 | 399 | 1813 |
| Snatch, 45° | 0.69 / 0.64 | 169 | 396 | 1810 |
| KB swing, front | 0.22 / 0.13 | 170 | 398 | 1810 |
| KB swing, 45° | 0.30 / 0.22 | 168 | 394 | 1770 |

Both methods agree on what moves (bar and arms, kettlebell, players). Optical flow follows the body outline; block matching shows the same thing in blocks and under-reports anything smaller than a block, like the kettlebell. Soccer was the hardest: the camera pans over grass with almost no texture, and 39% of blocks needed cleaning there vs 4–6% on the lifting videos.

Report: [`report/Report_Motion_Fields.pdf`](report/Report_Motion_Fields.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python main.py --data <folder with the 5 videos> --show
```

Takes about a minute per video. `--show` shows the (a) images and plays the (b) heatmap videos while they're made.

## Data (not included)

`114.mp4` from the Kaggle football videos dataset, plus the course videos `snatchF.mp4`, `snatchFL.mp4`, `KBswingF.mp4`, `KBswingFL.mp4`.

## Files

```
code/main.py            runs everything
code/optical_flow.py    Farnebäck
code/block_matching.py  coarse-to-fine + exhaustive block matching, vector cleaning
code/visualize.py       arrow plots and heatmap frames
code/video_io.py        reading 50 frames, downscaling, smoothing
outputs/<video>/        a_*.png arrows, b_heatmap_frame_*.png, raw vs cleaned BM, metrics.csv
```
