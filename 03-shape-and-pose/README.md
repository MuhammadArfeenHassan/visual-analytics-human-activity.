# 03 – 2D shape and human pose

*Submitted 10 Oct 2026*

Five frames of a front-view snatch (bar at mid-thigh, at the hips, full extension, dropping into the squat, standing with the bar overhead) and the full video they came from. Four parts:

- **A** – shape histogram of the body silhouette and how similar the five frames are
- **B** – Hu moments of the same silhouettes
- **C** – 2D skeleton with YOLO vs MediaPipe
- **D** – how much each joint moves over the whole video, as arrays and as a heatmap video

![Successive poses of the snatch](outputs/part_d/pose_sequence.png)

## What I did and what I found

**A – Shape histogram.** Body mask from YOLO11m-seg (biggest blob, holes filled). I split the area around the body centre into 12 directions × 6 rings, scaled to body size, and counted the fraction of the body in each cell. Compared with chi-square distance. The three "standing tall, arms down" frames come out about 0.05 apart, and the squat is the odd one out (about 0.2 from everything). It captures the rough layout of the limbs but loses anything inside the silhouette, like a bent arm in front of the torso.

**B – Hu moments.** Compared on a log scale using h1–h6 without the sign. I dropped h7 and the sign on purpose: these front views are almost symmetric, so the tiny values flip sign over a few pixels and made frames look far apart for no reason. Hu moments also pick out the squat, but they put the arms-up frame close to the arms-down ones because they ignore rotation. For pose, the shape histogram followed the movement better.

**C – YOLO vs MediaPipe** (face points left out). They're only 4–8% of a torso length apart on the 12 shared joints and never mix up left and right. YOLO puts the hips wider (COCO labels the side of the pelvis) and the knees/ankles a bit higher. The squat is where they disagree most (15–20% at the right knee and ankle) since the knees hide the shins. MediaPipe's extra hand and foot points are a nice bonus.

**D – Activity.** YOLO pose on all 77 frames, displacement of each of the 17 COCO points between consecutive frames → 17 arrays of 76 values (`outputs/part_d`). The heatmap video shows the key moment of the lift nicely: around frame 34 the head, shoulders and hips drop fast while the wrists barely move, so the bar stays still while he gets under it.

Report: [`report/Report_2D_Shape_and_Pose.pdf`](report/Report_2D_Shape_and_Pose.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python main.py --data <folder with the course files> --show
```

Expects `frame_00019.jpg`, `frame_00022.jpg`, `frame_00025.jpg`, `frame_00034.jpg`, `frame_00075.jpg` and `snatch_F_blur.mp4` (course material, not included). Models (YOLO11m-seg, YOLO11m-pose, MediaPipe pose landmarker) download on the first run. `--parts A B` runs only some parts. About 3–5 minutes on a laptop CPU.

## Files

```
code/part_a_shape_histogram.py   A: mask, shape histogram, chi-square / EMD
code/part_b_hu_moments.py        B: Hu moments, log-scale comparison
code/part_c_pose.py              C: YOLO vs MediaPipe
code/part_d_activity.py          D: displacement arrays + heatmap video
code/common.py, code/main.py     shared helpers, runs everything
outputs/part_a … part_d          figures and tables
```
