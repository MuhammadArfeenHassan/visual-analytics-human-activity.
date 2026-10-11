"""
PART B - Hu moments
===================
The seven Hu moments of each body mask from Part A (same YOLO masks), and a
pairwise comparison.

Hu moments in one paragraph
---------------------------
From the central moments mu_pq of the mask (moments about the centroid ->
translation invariant), normalised as eta_pq = mu_pq / mu_00^(1+(p+q)/2)
(-> scale invariant), Hu (1962) built 7 combinations that are also invariant
to rotation:
    h1, h2      : 2nd order - how spread out / how elongated the body is
    h3 ... h6   : 3rd order - skewness / asymmetry of the mass distribution
    h7          : 3rd order, "skew" invariant - changes SIGN under mirroring
So the whole body shape is summarised by 7 numbers.

Distance metric (justification)
-------------------------------
1. Hu moments span many orders of magnitude (here h1 ~ 0.4, h7 ~ 1e-9), so
   comparing raw values would only compare h1. The usual fix is a log scale.
2. The sign is dropped:  L_i = log10 |h_i|.  Several 3rd-order moments are
   close to zero for these near-symmetric front views, and their sign flips
   with tiny, random asymmetries (a hand a few pixels higher). With the
   common signed-log transform -sign(h) log10|h| such a value jumps from
   about -8 to +8 for a meaningless change, and that jump dominates the
   distance (shown in the report: frame 25 looks "far" from frame 19 only
   because its h7 is -1e-6 instead of +1e-7).
3. h7 is left out: it is the "skew" invariant - exactly 0 for a mirror-
   symmetric shape and it changes sign when the shape is mirrored. Here it
   is 1e-6 ... 1e-9 for every image, i.e. pixel noise, and telling a pose
   from its mirror image is not what we want.
4. Main metric: Euclidean distance between log10|h1..h6| vectors,
       d(A, B) = || L_1..6(A) - L_1..6(B) ||_2
   (after the log every component varies on a similar scale, 0.1 ... 3).
   The 7-moment signed-log distance is also computed and saved, to show the
   problem described in point 2.
"""
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FRAMES, PHASE, show_file, save_matrix_csv
from part_a_shape_histogram import plot_matrix


def hu_moments(mask):
    """7 Hu moments of a binary mask (uint8 0/1)."""
    return cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()


def run(args, masks=None):
    out = os.path.join(args.out, "part_b")
    os.makedirs(out, exist_ok=True)
    print("\n================ PART B: Hu moments ================")

    # masks come from Part A (in memory, or re-read from part_a/mask_*.png)
    if masks is None:
        masks = {}
        for name in FRAMES:
            p = os.path.join(args.out, "part_a", f"mask_{name[:-4]}.png")
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(f"{p} not found - run Part A first")
            masks[name] = (m > 127).astype(np.uint8)

    H = np.array([hu_moments(masks[n]) for n in FRAMES])           # 5 x 7
    L = np.log10(np.abs(H) + 1e-30)                                  # log-magnitude
    S = -np.sign(H) * L                                              # signed log
    labels = [n[6:11].lstrip("0") for n in FRAMES]

    # (i) report: table of raw and log values
    with open(os.path.join(out, "hu_moments.csv"), "w") as fh:
        fh.write("frame," + ",".join(f"h{i}" for i in range(1, 8)) + "," +
                 ",".join(f"log10|h{i}|" for i in range(1, 8)) + "\n")
        for lab, h, l in zip(labels, H, L):
            fh.write(lab + "," + ",".join(f"{v:.6e}" for v in h) + "," +
                     ",".join(f"{v:.3f}" for v in l) + "\n")
    print("  frame     h1         h2         h3         h4         h5         h6         h7")
    for lab, h in zip(labels, H):
        print(f"  {lab:>5}  " + " ".join(f"{v:+.3e}" for v in h))

    # table as an image (for the screen recording / report)
    fig, ax = plt.subplots(figsize=(12, 2.2)); ax.axis("off")
    cells = [[PHASE[n]] + [f"{v:.3e}" for v in h] for n, h in zip(FRAMES, H)]
    tb = ax.table(cellText=cells, colLabels=["frame"] + [f"h{i}" for i in range(1, 8)],
                  loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.4)
    for k in range(8):
        tb[0, k].set_facecolor("#dde6f3")
    tb.auto_set_column_width(list(range(8)))
    ax.set_title("Hu moments of the YOLO body masks", fontsize=10)
    p_tab = os.path.join(out, "hu_table.png")
    fig.savefig(p_tab, dpi=140, bbox_inches="tight"); plt.close(fig)
    show_file("Part B - Hu moments", p_tab, args)

    # log-magnitude profile of every image
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for lab, n, l in zip(labels, FRAMES, L):
        ax.plot(range(1, 8), l, "o-", label=PHASE[n])
    ax.axvspan(6.5, 7.5, color="gray", alpha=0.15)
    ax.text(7, -2.2, "h7: ~0 for\nsymmetric\nshapes", ha="center", fontsize=7, color="dimgray")
    ax.set_xticks(range(1, 8)); ax.set_xticklabels([f"h{i}" for i in range(1, 8)])
    ax.set_ylabel("log10 |h_i|"); ax.set_title("Hu moments (log scale)", fontsize=10)
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)
    fig.tight_layout()
    p_prof = os.path.join(out, "hu_log_profile.png")
    fig.savefig(p_prof, dpi=130); plt.close(fig)
    show_file("Part B - Hu moments", p_prof, args)

    # (ii) pairwise comparison
    dist = lambda X: np.linalg.norm(X[:, None] - X[None], axis=2)
    D_main = dist(L[:, :6])            # main metric: log-magnitude, h1..h6
    D_signed = dist(S)                 # for comparison: signed log, all 7
    save_matrix_csv(os.path.join(out, "distance_hu_log_h1-h6.csv"), D_main, labels)
    save_matrix_csv(os.path.join(out, "distance_hu_signedlog_h1-h7.csv"), D_signed, labels)
    p1 = os.path.join(out, "distance_hu_log_h1-h6.png")
    p2 = os.path.join(out, "distance_hu_signedlog_h1-h7.png")
    plot_matrix(D_main, labels, "Hu moments: Euclidean on log10|h1..h6|", p1, fmt="{:.2f}")
    plot_matrix(D_signed, labels, "Hu moments: signed log, h1..h7 (unstable)", p2, fmt="{:.1f}")
    show_file("Part B - pairwise distances", p1, args)

    print("  distance (log|h1..h6|, Euclidean):")
    for lab, row in zip(labels, D_main):
        print(f"   {lab:>3}: " + "  ".join(f"{v:.2f}" for v in row))
    return H
