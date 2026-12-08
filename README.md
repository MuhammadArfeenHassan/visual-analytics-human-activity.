# Visual Analytics for Human Activity

My projects from the **Visual Analytics for Human Activity** course at Purdue University Indianapolis (Fall 2026). The course is about getting information out of videos of people: motion, shape, pose, detection and tracking, mostly in sports.

Each folder is one assignment: the code, the result figures and tables, and the report I handed in. Each one has its own README with what I did, the main results and how to run it.

| # | Project | Submitted | What it's about |
|---|---|---|---|
| 01 | [Player detection + optical flow vs block matching](01-player-detection-optical-flow/) | Sep 18, 2026 | Farnebäck optical flow vs my own block matching on soccer and weightlifting clips; players found with DBSCAN on (x, y, t) and split into teams with K-means on colour histograms. |
| 02 | [Motion fields: optical flow vs block matching](02-motion-fields/) | Sep 26, 2026 | Arrow plots and magnitude heatmap videos of both motion fields; coarse-to-fine block matching (~5× faster than exhaustive) and a cleaning step for noisy vectors. |
| 03 | [2D shape and human pose](03-shape-and-pose/) | Oct 10, 2026 | Shape histograms and Hu moments of body silhouettes, YOLO vs MediaPipe skeletons, and per-joint activity over a snatch video. |
| 04 | [MRF vs GCN for pose + soccer coverage MRF](04-mrf-vs-gcn-soccer-graph/) | Oct 25, 2026 | Yoga pose classification with a tree MRF vs a GCN, and a from-scratch MRF over a dynamic player graph that predicts which part of the pitch each player covers. |
| 05 | [Image registration: body regions and camera motion](05-image-registration/) | Nov 3, 2026 | My own affine Lucas–Kanade: registering regions around body joints, and estimating a broadcast camera's pan/zoom to get players' real displacement. |
| 06 | [Pose prediction: ICP vs inverse kinematics](06-pose-prediction-icp-ik/) | Nov 12, 2026 | Predicting the pose at t+2 from t and t+1 on AthletePose3D, with ICP and with a 2D kinematic chain + IK objective, scored with MPJPE. |
| 07 | [Human detection: GMM vs Viola–Jones vs YOLO](07-human-detection-gmm-vj-yolo/) | Nov 23, 2026 | Background subtraction, Haar cascades and YOLO11 on a soccer clip and a kettlebell swing, against my own ground-truth boxes (precision, recall, IoU). |
| 08 | [Multi-player soccer tracker from scratch](08-soccer-tracker-kalman-jpda/) | Dec 7, 2026 | Kalman filter, Hungarian algorithm, JPDA, a 4-term association cost and camera-motion compensation, all written from scratch, with ablations. |

## Tools

Python 3.9+, OpenCV, NumPy, SciPy, scikit-learn, Matplotlib, Ultralytics YOLO11 (detection, segmentation, pose), MediaPipe, PyTorch + PyTorch Geometric, pgmpy. Where the assignment asked for it, I wrote the algorithm myself instead of using a library (block matching, Lucas–Kanade, ICP, inverse kinematics, the coverage MRF, the Kalman filter, Hungarian algorithm and JPDA).

## Running a project

Every project stands on its own:

```bash
cd <project>/code
pip install -r requirements.txt
python <main script> --show
```

`--show` opens a window with the results as they're produced. The exact commands are in each project's README.

## Data

The videos and datasets are **not** in this repo (course videos, clips from the Kaggle football videos dataset, AthletePose3D, SoccerTrack v2 and the Yoga Poses dataset), either because of their licences or their size. Each README says which files it needs and where to get them. Model weights aren't included either; YOLO downloads them automatically on the first run.

— Arfeen Hassan
