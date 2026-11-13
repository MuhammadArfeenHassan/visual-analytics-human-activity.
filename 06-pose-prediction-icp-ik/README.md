# 06 – Guessing the next pose: ICP vs inverse kinematics

*Submitted 12 Nov 2026*

If I know where an athlete's joints are at frames t and t+1, can I guess where they'll be at t+2? I tried the two approaches from class and scored them with MPJPE (average distance in pixels between my guess and the true pose):

- **(a) ICP** – treat the joints as a point cloud, find the rigid motion t → t+1 with my own ICP, apply it once more.
- **(b) Inverse kinematics** – treat the body as a chain of bones (24 parameters), fit it to t and t+1, continue the trend in joint-angle space, then clean it up by minimising an IK objective (stay near the trend, keep bone lengths, respect joint limits). Optionally with YOLO11-pose at t+2 as observations.

![MPJPE vs gap between frames](outputs/gap_sweep.png)

## Data

Two movements from [AthletePose3D](https://github.com/calvinyeungck/AthletePose3D), each from two synchronised cameras: a discus spin (cameras 5 and 6, 60 fps) and a run (cameras 3 and 4, 120 fps). Joints barely move between neighbouring frames at these frame rates, so the three frames are 33 ms apart. The dataset isn't included here because its licence doesn't allow redistribution.

## Results

MPJPE in pixels at t+2 (lower is better):

| Clip | Static | Const. velocity | (a) ICP | (b) IK | (b) IK + YOLO |
|---|---|---|---|---|---|
| Discus cam 5 | 9.76 | 1.05 | 10.15 | 1.31 | 2.25 |
| Discus cam 6 | 7.78 | 0.76 | 7.92 | 1.27 | 3.33 |
| Running cam 3 | 18.32 | 1.67 | 4.83 | 1.91 | 2.20 |
| Running cam 4 | 11.75 | 1.26 | 5.30 | 1.63 | 1.07 |
| **Average** | 11.90 | 1.19 | 7.05 | **1.53** | 2.21 |

- IK wins clearly over ICP (1.5 vs 7.0 px). A body isn't rigid: in the discus spin the legs are planted and only the arms swing, so one rigid motion basically says "nothing moves".
- The surprise was that plain constant velocity was slightly better than IK over 33 ms. With smooth frames, "keep doing what you were doing" is almost exactly right.
- To make sure I wasn't just lucky with the frames I ran every possible triplet (356 per discus view, 167 per running view) and longer gaps. At 33 ms IK cuts ICP's error by 35–55% on every clip. At 133 ms ICP starts swapping left and right legs (only 81–85% of matches right), even though it still "converges" in 2 iterations.

Report: [`report/Report_Pose_Prediction_ICP_IK.pdf`](report/Report_Pose_Prediction_ICP_IK.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python predict_pose.py --data <AthletePose3D clips folder> --show   # chosen triplets, ~1 min
python evaluate_all.py                                              # all triplets + sweeps, ~3 min
python yolo_observe.py <clip.mp4>                                   # YOLO keypoint cache for a clip
```

Expects the clip videos with their `*_coco.npy` ground truth and `cam_param.json` in a `data/` folder next to `code/`.

## Files

```
code/icp.py            2D rigid ICP (nearest neighbours + SVD), MPJPE
code/kinematics.py     kinematic chain, forward kinematics, IK fit and objective
code/predict_pose.py   the main assignment: triplets, (a), (b), MPJPE, figures
code/evaluate_all.py   robustness: all triplets, frame gaps, objective weights
code/yolo_observe.py   YOLO11-pose observations (cached)
outputs/               CSV tables and plots
```
