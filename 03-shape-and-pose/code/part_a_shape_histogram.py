"""
PART A - Shape histogram
========================
For each of the five images:
  1. get a binary mask of the person's body with YOLO instance segmentation
     (plus a little clean-up),
  2. compute a 2D shape histogram of that mask,
  3. plot it,
and then compare all histograms pairwise.

Shape histogram used here (Ankerst et al., "3D shape histograms", 2D form)
-------------------------------------------------------------------------
The plane around the body centroid is cut into a "spider web":
    * S angular sectors (12 x 30 deg) and
    * 6 concentric shells (rings) at 0.4, 0.8, 1.2, 1.6, 2.0 r_eq and an
      open outer shell (> 2.0 r_eq: the far ends of the limbs).
Each mask pixel falls into exactly one (shell, sector) cell. The histogram
is the fraction of body pixels in each cell (it sums to 1), so it describes
WHERE the body mass is relative to its centre.

    translation : removed (everything is measured from the centroid)
    scale       : removed (radii are in units of r_eq, the radius of a disc
                  with the same area as the body)
    rotation    : NOT removed on purpose - sector 0 always points right and
                  "up" is always up, so an upright pose and a lying pose
                  give different histograms (that is what we want for poses)

Why r_eq and not the largest radius r_max: r_max is set by ONE extreme
pixel (a hand overhead). Normalising by it would shrink the whole body into
the inner rings whenever the arms go up. r_eq depends on the whole area and
is therefore much more stable; pixels beyond the last edge go into the last
(open) shell, so nothing is lost.

Distance metrics
----------------
* Chi-square distance (main metric)
      d_chi2(h, g) = 1/2 * sum_i (h_i - g_i)^2 / (h_i + g_i)
  The standard bin-by-bin distance for normalised histograms (it is the one
  used with shape contexts). Dividing by (h_i + g_i) makes a difference in a
  sparsely filled cell (an arm in an outer ring) count as much as the same
  relative difference in a densely filled one (the torso), so thin limbs are
  not drowned by the torso. Range 0 (identical) .. 1 (no overlap).
* Earth Mover's Distance (cross-check)
  Bin-by-bin metrics treat neighbouring cells as unrelated, so an arm that
  moves 10 deg into the next sector counts as a full mismatch. EMD is the
  minimum "mass x distance" needed to turn one histogram into the other,
  with the ground distance = Euclidean distance between cell centres
  (in r_eq units). It is therefore tolerant to small shifts.
"""
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FRAMES, PHASE, SEG_MODEL, IMGSZ, yolo, largest_person, read_image,
                    fit_width, show, show_file, save_matrix_csv)

N_SECTORS = 12                                 # 30 deg each
SHELL_EDGES = np.array([0, 0.4, 0.8, 1.2, 1.6, 2.0, np.inf])   # in units of r_eq
N_SHELLS = len(SHELL_EDGES) - 1
SHELL_CENTRES = np.array([0.2, 0.6, 1.0, 1.4, 1.8, 2.2])        # last = open shell


# --------------------------------------------------------------------------
# 1. Person mask with YOLO
# --------------------------------------------------------------------------
def person_mask(img, models_dir):
    """Binary body mask (uint8 0/1, same size as the image).

    Pre-processing / post-processing:
      * YOLO runs at IMGSZ=1280 on the full frame and `retina_masks=True`
        returns the mask at the original resolution (instead of a blocky
        160x160 mask stretched to 4K).
      * Only class 0 (person) is kept, and only the largest person.
      * Clean-up: keep the largest connected component (removes small
        islands, e.g. a piece of the barbell), fill holes inside the body
        (the face blur or a shadow on the shirt can punch holes), and a 5x5
        closing to smooth the 1-2 px jagged border.
    """
    res = yolo(SEG_MODEL, models_dir)(img, imgsz=IMGSZ, retina_masks=True,
                                      classes=[0], verbose=False)[0]
    if res.masks is None or len(res.boxes) == 0:
        raise RuntimeError("YOLO found no person in the image")
    k = largest_person(res.boxes)
    m = (res.masks.data[k].cpu().numpy() > 0.5).astype(np.uint8)
    if m.shape != img.shape[:2]:                  # safety: resize to the image
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)    # fill holes
    return filled, float(res.boxes.conf[k])


# --------------------------------------------------------------------------
# 2. Shape histogram
# --------------------------------------------------------------------------
def shape_histogram(mask):
    """Shell x sector histogram of the mask pixels (sums to 1).

    Returns (hist [N_SHELLS x N_SECTORS], info dict with centroid and r_eq).
    """
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()                       # centroid
    r_eq = np.sqrt(len(xs) / np.pi)                     # equal-area radius
    dx, dy = xs - cx, cy - ys                           # dy > 0 = up
    r = np.hypot(dx, dy) / r_eq
    theta = np.mod(np.arctan2(dy, dx), 2 * np.pi)       # 0 = right, ccw
    sector = np.minimum((theta / (2 * np.pi) * N_SECTORS).astype(int), N_SECTORS - 1)
    shell = np.digitize(r, SHELL_EDGES[1:-1])           # 0..N_SHELLS-1
    H = np.zeros((N_SHELLS, N_SECTORS))
    np.add.at(H, (shell, sector), 1)
    H /= H.sum()
    return H, dict(cx=cx, cy=cy, r_eq=r_eq, r_max=float(r.max()), area=len(xs))


def chi2(h, g, eps=1e-12):
    h, g = h.ravel(), g.ravel()
    return 0.5 * np.sum((h - g) ** 2 / (h + g + eps))


def _signature(H):
    """Histogram -> OpenCV EMD signature rows [weight, x, y] (cell centres)."""
    th = (np.arange(N_SECTORS) + 0.5) * 2 * np.pi / N_SECTORS
    R, T = np.meshgrid(SHELL_CENTRES, th, indexing="ij")
    return np.stack([H.ravel(), (R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()],
                    1).astype(np.float32)


def emd(h, g):
    d, _, _ = cv2.EMD(_signature(h), _signature(g), cv2.DIST_L2)
    return float(d)


# --------------------------------------------------------------------------
# 3. Plots
# --------------------------------------------------------------------------
def overlay_grid(img, mask, info):
    """Image with the mask tinted and the spider-web grid drawn on top."""
    out = img.copy()
    tint = np.zeros_like(out)
    tint[:] = (0, 200, 255)
    out[mask > 0] = cv2.addWeighted(out, 0.45, tint, 0.55, 0)[mask > 0]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lw = max(2, img.shape[1] // 600)
    cv2.drawContours(out, cnts, -1, (0, 120, 255), lw)
    c = (int(info["cx"]), int(info["cy"]))
    rmax_draw = SHELL_EDGES[-2] * info["r_eq"]
    for e in SHELL_EDGES[1:-1]:
        cv2.circle(out, c, int(e * info["r_eq"]), (255, 255, 255), lw, cv2.LINE_AA)
    for s in range(N_SECTORS):
        a = s * 2 * np.pi / N_SECTORS
        p = (int(c[0] + rmax_draw * 1.15 * np.cos(a)), int(c[1] - rmax_draw * 1.15 * np.sin(a)))
        cv2.line(out, c, p, (255, 255, 255), max(1, lw // 2), cv2.LINE_AA)
    cv2.circle(out, c, 3 * lw, (0, 0, 255), -1)
    return out


def polar_axes_plot(ax, H, title, vmax):
    th_edges = np.linspace(0, 2 * np.pi, N_SECTORS + 1)
    r_edges = np.append(SHELL_EDGES[:-1], 2.4)       # draw the open shell to 2.4
    T, R = np.meshgrid(th_edges, r_edges)
    pc = ax.pcolormesh(T, R, H, cmap="viridis", vmin=0, vmax=vmax, shading="flat")
    ax.set_title(title, fontsize=9, pad=12)
    ax.set_yticks(SHELL_EDGES[1:-1]); ax.set_yticklabels([])
    ax.set_xticks(np.radians(np.arange(0, 360, 30)))
    ax.set_xticklabels([f"{d}°" if d % 90 == 0 else "" for d in range(0, 360, 30)], fontsize=7)
    ax.grid(True, color="white", lw=0.4, alpha=0.6)
    return pc


def plot_one(img, mask, info, H, name, path, vmax):
    fig = plt.figure(figsize=(13, 4.2))
    ax0 = fig.add_axes([0.0, 0.05, 0.36, 0.85])
    ax0.imshow(cv2.cvtColor(fit_width(overlay_grid(img, mask, info), 1000), cv2.COLOR_BGR2RGB))
    ax0.set_title(f"{PHASE[name]}: YOLO mask + grid", fontsize=10); ax0.axis("off")
    ax1 = fig.add_axes([0.385, 0.1, 0.2, 0.74], projection="polar")
    pc = polar_axes_plot(ax1, H, "shape histogram (polar view)", vmax)
    fig.colorbar(pc, ax=ax1, fraction=0.046, pad=0.15, label="fraction of body pixels")
    ax2 = fig.add_axes([0.71, 0.15, 0.28, 0.7])
    ax2.bar(np.arange(H.size), H.ravel(), color=plt.cm.viridis(np.repeat(np.linspace(0.15, 0.9, N_SHELLS), N_SECTORS)))
    for s in range(1, N_SHELLS):
        ax2.axvline(s * N_SECTORS - 0.5, color="gray", lw=0.6, ls=":")
    ax2.set_xticks([(s + 0.5) * N_SECTORS - 0.5 for s in range(N_SHELLS)])
    ax2.set_xticklabels([f"shell {s + 1}" for s in range(N_SHELLS)], fontsize=7)
    ax2.set_ylabel("fraction of body pixels"); ax2.set_title(f"same histogram, {H.size} bins (shell 1 = centre)", fontsize=9)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_matrix(M, labels, title, path, fmt="{:.3f}", cmap="magma_r"):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(M, cmap=cmap)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=0, fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    vmax = M.max() if M.max() > 0 else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.55 * vmax else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
# Part A driver
# --------------------------------------------------------------------------
def run(args):
    out = os.path.join(args.out, "part_a")
    os.makedirs(out, exist_ok=True)
    print("\n================ PART A: shape histogram ================")

    masks, hists, infos = {}, {}, {}
    for name in FRAMES:
        img = read_image(args.data, name)
        mask, conf = person_mask(img, args.models)
        H, info = shape_histogram(mask)
        masks[name], hists[name], infos[name] = mask, H, info
        cv2.imwrite(os.path.join(out, f"mask_{name[:-4]}.png"), mask * 255)
        print(f"  {name}: person conf {conf:.2f}, area {info['area']} px, "
              f"r_max = {info['r_max']:.2f} r_eq")

    vmax = max(H.max() for H in hists.values())
    for name in FRAMES:
        img = read_image(args.data, name)
        p = os.path.join(out, f"shape_hist_{name[:-4]}.png")
        plot_one(img, masks[name], infos[name], hists[name], name, p, vmax)
        show_file("Part A - shape histogram", p, args)

    # all five polar histograms side by side
    fig = plt.figure(figsize=(16, 3.6))
    for i, name in enumerate(FRAMES):
        ax = fig.add_subplot(1, 5, i + 1, projection="polar")
        pc = polar_axes_plot(ax, hists[name], PHASE[name], vmax)
    fig.colorbar(pc, ax=fig.axes, fraction=0.015, pad=0.02, label="fraction of body pixels")
    p_all = os.path.join(out, "shape_hist_all.png")
    fig.savefig(p_all, dpi=120, bbox_inches="tight"); plt.close(fig)
    show_file("Part A - shape histogram", p_all, args)

    # pairwise comparison
    labels = [n[6:11].lstrip("0") for n in FRAMES]          # "19", "22", ...
    n = len(FRAMES)
    D_chi = np.zeros((n, n)); D_emd = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D_chi[i, j] = chi2(hists[FRAMES[i]], hists[FRAMES[j]])
            D_emd[i, j] = emd(hists[FRAMES[i]], hists[FRAMES[j]])
    save_matrix_csv(os.path.join(out, "distance_chi2.csv"), D_chi, labels)
    save_matrix_csv(os.path.join(out, "distance_emd.csv"), D_emd, labels)
    np.save(os.path.join(out, "shape_histograms.npy"), np.stack([hists[f] for f in FRAMES]))
    p1 = os.path.join(out, "distance_chi2.png"); p2 = os.path.join(out, "distance_emd.png")
    plot_matrix(D_chi, labels, "Shape histograms: chi-square distance", p1)
    plot_matrix(D_emd, labels, "Shape histograms: EMD (r_eq units)", p2)
    show_file("Part A - pairwise distances", p1, args)
    show_file("Part A - pairwise distances", p2, args)

    print("  chi-square distance matrix (frames " + ", ".join(labels) + "):")
    for lab, row in zip(labels, D_chi):
        print(f"   {lab:>3}: " + "  ".join(f"{v:.3f}" for v in row))
    return masks
