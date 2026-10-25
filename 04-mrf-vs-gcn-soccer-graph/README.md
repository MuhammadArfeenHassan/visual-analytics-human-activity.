# 04 – MRF vs GCN for pose, and soccer as a dynamic graph

*Submitted 25 Oct 2026*

Two parts, both about treating things as graphs.

- **Part A:** classify yoga poses from a single skeleton with a Markov random field and with a graph convolutional network, and compare them.
- **Part B:** turn a soccer match into a dynamic player graph and use an MRF (written from scratch) to predict which area of the pitch each player can cover.

![Frame 499: players, velocities, Delaunay edges and coverage regions](outputs/part_b/graph_and_coverage_frame499.png)

## Part A – MRF vs GCN

Data: the public [Yoga Poses dataset](https://github.com/Manoj-2702/Yoga_Poses-Dataset) (8 poses, MIT licence). I removed 11 near-duplicate photos so the same picture can't land in train and test, then got the 17 COCO keypoints with YOLO11m-pose. 281 train / 189 test photos, same split for both models.

- **MRF:** the 12 body segments are the variables, each one takes one of 9 states (direction in 45° steps, or not visible). Segments that share a joint are connected, which gives a tree rooted at the trunk. For a tree the best MRF has a closed form (Chow–Liu), so I fit one per pose and pick the pose whose MRF makes the skeleton most likely. Built and checked with pgmpy.
- **GCN:** joints are nodes, the 19 COCO bones are edges. 3 GCNConv layers (PyTorch Geometric), global pooling, linear layer. Trained 300 epochs with mirroring, small rotations and jitter.

| | Accuracy | F1 (macro) | 5-fold CV accuracy |
|---|---|---|---|
| MRF | 0.921 | 0.921 | 0.928 ± 0.021 |
| GCN | 0.937 | 0.935 | 0.919 ± 0.025 |

Basically a tie. The interesting part is *where* they disagree: the MRF wins when one segment's direction is decisive (both forearms exactly horizontal = Warrior), and the GCN wins when the overall shape matters and the camera angle is unusual (the inverted V of Downward dog). Both suffer when YOLO misses a raised arm.

![Confusion matrices](outputs/part_a/confusion_matrices.png)

## Part B – Soccer coverage MRF

Data: [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) (CC BY 4.0), match 132877, a 40 s clip (1,000 frames, 22 players). The panorama is stitched from several cameras, so a single homography didn't fit; I used a thin-plate-spline warp between pitch and video instead (0.2 px median error on the control points).

- **Graph:** one vertex per player (position, velocity from the last 0.4 s, heading, acceleration, team, distance to the ball), edges from the Delaunay triangulation, rebuilt every frame.
- **MRF:** the pitch is a grid of 0.5 m cells, each cell's label is the player who gets there first within 2 s (or nobody). The unary cost is the arrival time; the pairwise terms smooth the borders (cheaper between players that are graph neighbours) and over time. Inference with checkerboard ICM in numpy.
- The MRF relabels about 3% of the cells compared with plain "fastest player wins", exactly the near-tie cells, and the share of cells that flicker between frames drops from 1.92% to 1.10%.

There's an interactive viewer where you pick a player and scrub through time.

Report: [`report/Report_MRF_vs_GCN_and_Soccer_MRF.pdf`](report/Report_MRF_vs_GCN_and_Soccer_MRF.pdf)

## Run it

```bash
cd code
pip install -r requirements.txt
python part_a/run_part_a.py --data <yoga dataset folder> --show
python part_b/run_part_b.py --gsr <clip_gsr.json> --video <clip.mp4> --show
python part_b/run_part_b.py --interactive      # pick a player, scrub through time
```

Data is not included: put the yoga dataset in `data/yoga/<pose>/` and the SoccerTrack v2 clip and its game-state JSON in `data/soccertrack_v2/` (or pass the paths). A full Part B run takes about 6 minutes.

## Files

```
code/part_a/   data.py, skeleton.py, mrf_tree.py (MRF), gcn_model.py (GCN), run_part_a.py
code/part_b/   soccer_data.py, camera_map.py (thin-plate spline), player_graph.py,
               coverage_mrf.py (energy + ICM), render.py, run_part_b.py
outputs/       metrics, confusion matrices, coverage figures, example graph JSONs
```
