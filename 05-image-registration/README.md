# 05 – Image registration: body regions and camera motion

*Submitted 3 Nov 2026*

Both parts use the same tool: an affine Lucas–Kanade registration I wrote myself (`registration.py`, the inverse-compositional version from Baker & Matthews, coarse-to-fine on an image pyramid).

- **Part A:** register 65×65 px squares around 12 body joints from one frame to the next in a jump-rope video.
- **Part B:** register the *background* of a soccer broadcast to measure how the camera moves, then measure how far each player really ran.

![All frames stitched into the view of the first one, with each player's camera-compensated path](outputs/part_b/mosaic_trajectories.jpg)

## Part A – Regions around the joints

Frames 40–55 of the jump-rope video (one full jump). YOLO11-pose gives the joints (face points dropped → 12). The YOLO shift is only the starting guess; the final warp comes from the pixels. Error metric is mainly NCC because the arms change shading as they swing, plus RMSE since that's what Lucas–Kanade minimises.

| Alignment | Mean NCC | Mean RMSE |
|---|---|---|
| No motion | 0.61 | 37.9 |
| YOLO keypoint shift | 0.82 | 25.1 |
| Affine registration | 0.96 | 11.4 |

Averaged over 180 regions (12 joints × 15 frame pairs). Shoulders and elbows match almost perfectly; wrists and ankles are hardest because of motion blur. The wrist squares rotate up to ±17° per frame as the hands turn the rope, which makes sense.

## Part B – Camera motion in a soccer clip

`111.mp4` from the Kaggle football videos dataset, frames 273–292, where the camera pans right and zooms in a little. I masked out the players (YOLO11 boxes, enlarged) and the score bug / logo (pixels with sharp edges that never change), then fit one affine warp per frame pair on the background only, with Huber weights.

- Background NCC goes from 0.88 to 0.993 after registration, and OpenCV's ECC and a feature-based RANSAC fit agree with my warp to within 0.3–0.6 px.
- Without masking the overlays the estimate was off by 7 px per frame. Without masking the players it drifted 9 px over the clip.
- Removing camera motion changes the story a lot: the player chasing the ball barely moves in the image (26 px) because the camera follows him, but really covers 142 px. The stewards behind the touchline slide 200+ px in the image and only about 6 px once compensated, which is a nice sanity check.

Report: [`report/Report_Image_Registration.pdf`](report/Report_Image_Registration.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python part_a_regions.py --video <jumprope_F_blur.mp4> --show
python part_b_egomotion.py --video <111.mp4> --show
```

Data not included: `jumprope_F_blur.mp4` is course material, `111.mp4` is from the Kaggle football videos dataset. YOLO weights download automatically.

## Files

```
code/registration.py       inverse-compositional Lucas–Kanade (region + masked whole frame), NCC, RMSE
code/part_a_regions.py     Part A
code/part_b_egomotion.py   Part B
outputs/part_a/            region_registration.csv (all 180 regions), figures
outputs/part_b/            ego_motion.csv, player_displacement.csv, player_positions.csv, figures
```
