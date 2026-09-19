"""
soccer_players.py
-----------------
Player detection and team assignment for the soccer (group) video using ONLY
colour + space (x, y) + time (frame index).  No motion information (no optical
flow, no block matching, no frame differencing) is used here.

Pipeline (one box per stage in the report diagram)
    1. Pre-processing   : spatial Gaussian blur of every frame
    2. Pitch mask       : HSV grass segmentation -> RANSAC line fit of the
                          far touchline, temporally smoothed by a median of
                          the line parameters over +-2 frames
    3. Candidate pixels : non-grass pixels below the touchline, minus the
                          fixed broadcast-logo box, cleaned by a 3x3
                          morphological opening (kills painted lines)
    4. DBSCAN (x, y, t) : density clustering of candidate pixels from a
                          3-frame sliding window -> one cluster per player
    5. Shape filter     : reject lines, ball, logo remnants by size / aspect
    6. Colour words     : 20-bin hue/white/dark histogram of each detection
                          (square-rooted -> Hellinger geometry)
    7. K-means (colour) : on the histograms of ALL detections in ALL 50
                          frames, K chosen by silhouette; the two most
                          populated clusters are Team A / Team B, the rest
                          (and far-away outliers) are "other" (referees...)
    7b. Split           : blobs holding both team colours are split in two
    8. Temporal vote    : each detection's team label is the posterior-weighted
                          vote of spatially nearby detections in frames t-2..t+2
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------------------------------
# Parameters (all in full-resolution 1280x720 pixel units)
# --------------------------------------------------------------------------
@dataclass
class SoccerParams:
    blur_ksize: int = 5            # spatial Gaussian pre-smoothing
    # grass in OpenCV HSV (H in 0..180): green hue, reasonably saturated
    grass_h_lo: int = 34           # grass hue is 36-41; yellow kits start ~30
    grass_h_hi: int = 90
    grass_s_min: int = 50
    mask_temporal_radius: int = 2  # temporal median of touchline fit (+-frames)
    touchline_margin: float = 2.0  # pixels below the fitted touchline
    open_ksize: int = 3            # morphological opening (removes pitch lines)
    min_thickness: float = 2.5     # max distance-transform value inside a blob
    # broadcast overlay (league logo) that sits ON the pitch -> excluded
    logo_box: tuple = (1085, 590, 1170, 672)   # x0, y0, x1, y1
    pixel_stride: int = 2          # sub-sample candidate pixels (speed)
    # DBSCAN in (x, y, tau*t)
    window: int = 1                # use frames t-window .. t+window
    tau: float = 3.0               # pixels per frame of "time distance"
    eps: float = 4.0               # neighbourhood radius (pixels)
    min_samples: int = 6
    # shape filter for a detection (measured in frame t only)
    min_points: int = 18           # * stride^2 ~= 70 px area
    min_height: int = 14
    max_height: int = 160
    max_aspect_w_over_h: float = 1.6
    # colour words (OpenCV HSV, 0..255 for S and V)
    chroma_s_min: int = 70
    chroma_v_min: int = 50
    white_v_min: int = 150
    # colour clustering
    k_candidates: tuple = (3, 4, 5, 6)
    split_frac: float = 0.25       # both teams own >=25% of a blob -> split
    split_min_aspect: float = 0.7  # ... and the blob is at least this wide (w/h)
    split_min_dx: float = 0.12     # ... and the two colour masses are side by side
    interior_dt: float = 1.5       # colour only from pixels >= 1.5 px inside
    line_white_frac: float = 0.8   # cluster >80% white = painted pitch markings
    # temporal label voting
    vote_radius: int = 2           # frames
    vote_dist: float = 30.0        # pixels


@dataclass
class Detection:
    frame: int
    cx: float
    cy: float
    bbox: tuple                    # x0, y0, x1, y1
    n_pixels: int
    descriptor: np.ndarray = None  # sqrt colour histogram (20-D)
    team: int = -1                 # 0 = team A, 1 = team B, 2 = other
    posterior: np.ndarray = None   # soft team probabilities (A, B, other)
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Stage 1-3: pre-processing, pitch mask, candidate pixels
# --------------------------------------------------------------------------
def grass_mask(frame_blur, p):
    """Binary mask of grass pixels (HSV thresholds on the blurred frame).

    HSV is used because the grass stripes differ mainly in V (brightness)
    while the hue stays green, so a hue/saturation rule is stripe-invariant.
    """
    hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return ((h >= p.grass_h_lo) & (h <= p.grass_h_hi) &
            (s >= p.grass_s_min)).astype(np.uint8)


def touchline_from_grass(g, rng):
    """Fit the far touchline y = m*x + c to the top edge of the grass.

    For every column we take the first row that is grass (in the largest
    grass component).  A touchline is a straight line in the image
    (perspective projection maps lines to lines), so a robust line fit is the
    right model: RANSAC ignores the columns where a player standing on the
    line pushes the grass edge down (those are outliers, not the boundary).
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    if n <= 1:
        return 0.0, 0.0
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    comp = lab == biggest
    has = comp.any(axis=0)
    xs = np.nonzero(has)[0][::4]
    ys = comp[:, xs].argmax(axis=0).astype(np.float64)
    best, best_inl = (0.0, float(np.median(ys))), -1
    for _ in range(200):                                 # RANSAC
        i, j = rng.choice(len(xs), 2, replace=False)
        if xs[i] == xs[j]:
            continue
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        c = ys[i] - m * xs[i]
        inl = np.abs(ys - (m * xs + c)) < 3.0
        if inl.sum() > best_inl:
            best_inl = inl.sum()
            best = tuple(np.polyfit(xs[inl], ys[inl], 1))  # least-squares refit
    return best


def pitch_mask_from_line(shape, m, c, margin):
    """Everything below the touchline (+margin px) is pitch."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    return (yy > m * xx + c + margin).astype(np.uint8)


def candidate_masks(frames, p):
    """Return per-frame (blurred frame, candidate-pixel mask)."""
    rng = np.random.default_rng(0)
    blurred = [cv2.GaussianBlur(f, (p.blur_ksize, p.blur_ksize), 0) for f in frames]
    grass = [grass_mask(b, p) for b in blurred]
    lines = np.array([touchline_from_grass(g, rng) for g in grass])

    # Temporal smoothing of the pitch boundary: the touchline parameters are
    # replaced by their median over frames t-r..t+r.  The camera pans
    # smoothly, so this removes single-frame fitting errors without lag.
    r = p.mask_temporal_radius
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_ksize, p.open_ksize))
    cands = []
    x0, y0, x1, y1 = p.logo_box
    for t in range(len(frames)):
        lo, hi = max(0, t - r), min(len(frames), t + r + 1)
        m, c = np.median(lines[lo:hi], axis=0)
        pitch = pitch_mask_from_line(grass[t].shape, m, c, p.touchline_margin)
        cand = ((pitch == 1) & (grass[t] == 0)).astype(np.uint8)
        cand[y0:y1, x0:x1] = 0                       # broadcast logo overlay
        # Morphological opening removes structures thinner than the kernel:
        # painted pitch lines (1-3 px) and compression speckle.
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, kernel)
        cands.append(cand.astype(bool))
    return blurred, cands


# --------------------------------------------------------------------------
# Stage 4-5: spatio-temporal DBSCAN + shape filter
# --------------------------------------------------------------------------
def _points_of(mask, t, stride):
    """(x, y, t) coordinates of the candidate pixels on a stride grid."""
    sub = mask[::stride, ::stride]
    ys, xs = np.nonzero(sub)
    return np.stack([xs * stride, ys * stride, np.full_like(xs, t)], 1)


def detect_frame(t, cands, p):
    """Detect player blobs in frame t with DBSCAN on a 3-frame (x,y,t) window.

    Why a temporal window: in a single frame a player's legs, a thin arm or a
    shadowed torso may be sparsely sampled and split into fragments or
    dropped as noise.  Pixels of the SAME player in frames t-1 and t+1 lie
    close in (x, y) and are one step away in t, so they raise the local
    density and glue the fragments together - temporal smoothing done inside
    the clustering rather than on the image.
    """
    T = len(cands)
    pts = []
    for s in range(max(0, t - p.window), min(T, t + p.window + 1)):
        pts.append(_points_of(cands[s], s, p.pixel_stride))
    pts = np.concatenate(pts, 0)
    if len(pts) == 0:
        return []

    feats = pts.astype(np.float32).copy()
    feats[:, 2] = (feats[:, 2] - t) * p.tau          # scaled time axis
    labels = DBSCAN(eps=p.eps, min_samples=p.min_samples).fit_predict(feats)

    # distance to the nearest background pixel = local "thickness" of a blob
    dt = cv2.distanceTransform(cands[t].astype(np.uint8), cv2.DIST_L2, 3)

    dets = []
    in_t = pts[:, 2] == t
    for k in np.unique(labels[in_t]):
        if k < 0:                                      # DBSCAN noise
            continue
        sel = in_t & (labels == k)
        xs, ys = pts[sel, 0], pts[sel, 1]
        n = int(sel.sum())
        x0, x1 = xs.min(), xs.max() + p.pixel_stride
        y0, y1 = ys.min(), ys.max() + p.pixel_stride
        w, h = x1 - x0, y1 - y0
        # Shape filter: players are vertical blobs of a plausible size.
        # Pitch lines are long & flat, the ball / noise is tiny.
        if n < p.min_points or h < p.min_height or h > p.max_height:
            continue
        if w / max(h, 1) > p.max_aspect_w_over_h:
            continue
        # Thickness: a player's torso contains a disk of radius >= ~3 px,
        # leftover fragments of painted lines do not.
        if dt[ys, xs].max() < p.min_thickness:
            continue
        dets.append(Detection(frame=t, cx=float(xs.mean()), cy=float(ys.mean()),
                              bbox=(int(x0), int(y0), int(x1), int(y1)),
                              n_pixels=n * p.pixel_stride ** 2,
                              extra=dict(xs=xs, ys=ys, dt=dt[ys, xs])))
    return dets


# --------------------------------------------------------------------------
# Stage 6: jersey colour descriptor (bag-of-colours histogram)
# --------------------------------------------------------------------------
N_HUE_BINS = 18            # 10 OpenCV-H units (20 degrees) each
N_BINS = N_HUE_BINS + 2    # + "white" + "dark/grey" achromatic bins


def colour_bins(bgr_pixels, p):
    """Quantise pixels into 20 colour words.

    Chromatic pixels (enough saturation and brightness) are binned by hue,
    which is invariant to the sun/shadow brightness change across the pitch.
    Achromatic pixels have an unstable hue, so they get their own two bins:
    white (e.g. Bayern shirts, shirt numbers) and dark (shadows, hair, boots).
    """
    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1], hsv[:, 2]
    chroma = (s >= p.chroma_s_min) & (v >= p.chroma_v_min)
    bins = np.where(chroma, (h * N_HUE_BINS) // 180, -1)
    bins = np.where(~chroma & (v >= p.white_v_min), N_HUE_BINS, bins)
    bins = np.where(bins < 0, N_HUE_BINS + 1, bins)
    return bins


def colour_descriptor(frame_blur, det, p):
    """Square-root normalised colour histogram of all pixels of a detection.

    A histogram is used instead of a mean colour because kits are multi-
    coloured: Bayern = white shirt + red stripes/shorts/socks.  The MEAN of
    white and red is a pink that does not exist on the kit and that drifts
    with the white/red ratio visible in each pose; a histogram keeps both
    modes.  The square root turns Euclidean distance into the Hellinger
    distance, the natural metric between probability distributions, so the
    Euclidean K-means that follows is well-founded.
    """
    xs, ys, dt = det.extra["xs"], det.extra["ys"], det.extra["dt"]
    # Boundary pixels are MIXED pixels: blur and 4:2:0 chroma sub-sampling
    # blend the kit with the green grass (red + green -> orange/yellow!).
    # Only interior pixels (>= 1.5 px from the grass) are used for colour.
    interior = dt >= p.interior_dt
    if interior.sum() >= 6:
        xs, ys = xs[interior], ys[interior]
        det.extra["xs"], det.extra["ys"] = xs, ys
    pix = frame_blur[ys, xs]
    bins = colour_bins(pix, p)
    det.extra["bins"] = bins
    hist = np.bincount(bins, minlength=N_BINS).astype(np.float64)
    return np.sqrt(hist / hist.sum())


# --------------------------------------------------------------------------
# Stage 7: team colour model (K-means, K by silhouette)
# --------------------------------------------------------------------------
def fit_team_model(dets, p, seed=0):
    """Cluster ALL detections of ALL frames by colour histogram.

    Pooling the 50 frames is a key use of time: one frame has ~10 players,
    50 frames give ~450 samples, so the colour clusters are stable.
    K-means is appropriate here (unlike for detection) because in Hellinger
    space each kit forms a compact, roughly spherical cloud, and the number
    of groups is small; K is chosen automatically by the silhouette score
    (teams + referees + pitch-line remnants, typically 3-5).  The two most
    populated clusters are the two teams (10 outfield players each vs. 1-3
    officials); everything else is 'other'.
    """
    X = np.stack([d.descriptor for d in dets])
    best = None
    for k in p.k_candidates:
        if k >= len(X):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sil = silhouette_score(X, km.labels_)
        if best is None or sil > best[1]:
            best = (km, sil)
    km, sil = best

    counts = np.bincount(km.labels_, minlength=km.n_clusters)
    team_c = np.argsort(-counts)[:2]
    centers = km.cluster_centers_
    # Deterministic naming: Team A = the cluster with more "red" hue mass
    red = lambda c: (c[0] ** 2 + c[N_HUE_BINS - 1] ** 2)   # hue ~0 / ~180
    if red(centers[team_c[0]]) < red(centers[team_c[1]]):
        team_c = team_c[::-1]

    # Outlier threshold: distances of the team members to their centre;
    # a detection further than median + 3*MAD is not a team player.
    d_all = np.linalg.norm(X - centers[km.labels_], axis=1)
    in_team = np.isin(km.labels_, team_c)
    med = np.median(d_all[in_team])
    mad = np.median(np.abs(d_all[in_team] - med)) + 1e-6
    sigma = med + 1e-6
    return dict(km=km, sil=sil, team_c=team_c, counts=counts,
                dist_thr=med + 3 * 1.4826 * mad, sigma=sigma)


def team_posteriors(model, X):
    """Soft (A, B, other) probabilities from distances to the cluster centres."""
    km = model["km"]
    C = km.cluster_centers_
    D = np.linalg.norm(X[:, None, :] - C[None], axis=2)          # N x K
    W = np.exp(-(D / model["sigma"]) ** 2)
    W /= W.sum(1, keepdims=True)
    a, b = model["team_c"]
    P = np.stack([W[:, a], W[:, b], 1 - W[:, a] - W[:, b]], 1)
    far = D.min(1) > model["dist_thr"]
    P[far] = [0.0, 0.0, 1.0]
    return P


def team_display_colors(model, dets):
    """BGR 'detected colour' of each team: mean chromatic colour of its pixels.

    Computed from the pixels that fall in the team's dominant hue bin, so the
    dot shows the real kit colour (e.g. Bayern red, Leipzig blue).
    """
    C = model["km"].cluster_centers_ ** 2       # back to probabilities
    out = []
    for c in model["team_c"]:
        hue_bin = int(np.argmax(C[c, :N_HUE_BINS]))
        hue = int((hue_bin + 0.5) * 180 / N_HUE_BINS)
        bgr = cv2.cvtColor(np.uint8([[[hue, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        out.append(tuple(int(v) for v in bgr))
    out.append((0, 255, 255))                  # other = yellow
    return out


# --------------------------------------------------------------------------
# Stage 7b: split blobs that contain two players of different teams
# --------------------------------------------------------------------------
def split_merged(dets, model, frame_blur, p):
    """If one DBSCAN blob holds pixels of BOTH team colours, split it.

    DBSCAN merges players who overlap in the image (density-connected).
    Each pixel's colour word votes for the team whose histogram gives that
    word more probability (ratio > 2); neutral words (skin, dark) abstain.
    If both teams own a substantial share, the blob is split into two
    detections at the mean x-y of each team's pixels - colour + space only.
    """
    C = model["km"].cluster_centers_ ** 2 + 1e-3
    a, b = model["team_c"]
    out = []
    for d in dets:
        bins = d.extra["bins"]
        ra = C[a, bins] / C[b, bins]
        va, vb = ra > 2.0, ra < 0.5
        n = len(bins)
        x0, y0, x1, y1 = d.bbox
        wide = (x1 - x0) >= p.split_min_aspect * (y1 - y0)   # two bodies side by side
        if wide and va.sum() >= p.split_frac * n and vb.sum() >= p.split_frac * n \
                and va.sum() >= 6 and vb.sum() >= 6:
            xs, ys = d.extra["xs"], d.extra["ys"]
            # a single player has team colours stacked vertically (shirt over
            # shorts); two merged players have them side by side
            if abs(xs[va].mean() - xs[vb].mean()) < p.split_min_dx * (y1 - y0):
                out.append(d)
                continue
            for team, sel in ((0, va), (1, vb)):
                nd = Detection(frame=d.frame, cx=float(xs[sel].mean()),
                               cy=float(ys[sel].mean()), bbox=d.bbox,
                               n_pixels=int(sel.sum()) * p.pixel_stride ** 2,
                               descriptor=d.descriptor,
                               extra=dict(split=True))
                nd.posterior = np.eye(3)[team]
                out.append(nd)
        else:
            out.append(d)
    return out


# --------------------------------------------------------------------------
# Stage 8: spatio-temporal label voting
# --------------------------------------------------------------------------
def temporal_vote(dets_per_frame, p):
    """Replace each detection's label by a vote over its space-time neighbours.

    Pure spatio-temporal proximity (same place, nearby frames) is used - no
    motion vectors.  Isolated misclassifications (e.g. a player seen mostly
    from the back in shadow for one frame) are corrected by the neighbouring
    frames in which the same player was classified correctly.
    """
    T = len(dets_per_frame)
    for t in range(T):
        for d in dets_per_frame[t]:
            acc = np.zeros(3)
            for s in range(max(0, t - p.vote_radius), min(T, t + p.vote_radius + 1)):
                for e in dets_per_frame[s]:
                    # other detections in the SAME frame are different
                    # players by construction -> they do not vote
                    if s == t and e is not d:
                        continue
                    dist = np.hypot(e.cx - d.cx, e.cy - d.cy)
                    if dist <= p.vote_dist:
                        # closer in space and time -> larger weight
                        w = np.exp(-(dist / p.vote_dist) ** 2) / (1 + abs(s - t))
                        acc += w * e.posterior
            d.team = int(np.argmax(acc))


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def detect_players(frames, p=None, verbose=True):
    """Run the full pipeline on a list of BGR frames.

    Returns (dets_per_frame, model, colors, cands) where dets_per_frame[t] is
    a list of Detection objects with .team in {0: A, 1: B, 2: other}.
    """
    p = p or SoccerParams()
    blurred, cands = candidate_masks(frames, p)

    dets_per_frame = []
    for t in range(len(frames)):
        dets = detect_frame(t, cands, p)
        for d in dets:
            d.descriptor = colour_descriptor(blurred[t], d, p)
        dets_per_frame.append(dets)
        if verbose and t % 10 == 0:
            print(f"  [soccer] frame {t:2d}: {len(dets)} blobs")

    all_dets = [d for ds in dets_per_frame for d in ds]
    model = fit_team_model(all_dets, p)

    # Remove pitch markings that survived the opening: they are the only
    # (almost) purely white objects on the pitch, so a colour cluster whose
    # centre is >80% "white" is painted lines, not people.
    C = model["km"].cluster_centers_ ** 2
    line_c = [k for k in range(len(C))
              if C[k, N_HUE_BINS] > p.line_white_frac and k not in model["team_c"]]
    lab = model["km"].labels_
    keep = {id(d) for d, l in zip(all_dets, lab) if l not in line_c}
    dets_per_frame = [[d for d in ds if id(d) in keep] for ds in dets_per_frame]
    all_dets = [d for ds in dets_per_frame for d in ds]
    P = team_posteriors(model, np.stack([d.descriptor for d in all_dets]))
    for d, pr in zip(all_dets, P):
        d.posterior = pr
    dets_per_frame = [split_merged(ds, model, blurred[t], p)
                      for t, ds in enumerate(dets_per_frame)]
    temporal_vote(dets_per_frame, p)
    colors = team_display_colors(model, all_dets)

    if verbose:
        all_dets = [d for ds in dets_per_frame for d in ds]
        n = np.bincount([d.team for d in all_dets], minlength=3)
        n_split = sum(1 for d in all_dets if d.extra.get("split"))
        print(f"  [soccer] K-means K={model['km'].n_clusters} "
              f"(silhouette={model['sil']:.2f}); detections A={n[0]} B={n[1]} "
              f"other={n[2]}; split detections={n_split}")
    return dets_per_frame, model, colors, cands


def draw_detections(frame, dets, colors, labels=("Team A", "Team B", "Other"),
                    show_boxes=False):
    """Superimpose one dot (team colour) at the mean x-y of every detection."""
    out = frame.copy()
    for d in dets:
        c = colors[d.team]
        if show_boxes:
            x0, y0, x1, y1 = d.bbox
            cv2.rectangle(out, (x0, y0), (x1, y1), c, 1)
        centre = (int(round(d.cx)), int(round(d.cy)))
        cv2.circle(out, centre, 9, (0, 0, 0), -1, cv2.LINE_AA)   # outline
        cv2.circle(out, centre, 7, c, -1, cv2.LINE_AA)
    # legend (top-right)
    W = out.shape[1]
    y = 30
    counts = np.bincount([d.team for d in dets], minlength=3)
    cv2.rectangle(out, (W - 190, 8), (W - 8, 88), (30, 30, 30), -1)
    for i, name in enumerate(labels):
        cv2.circle(out, (W - 170, y - 5), 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (W - 170, y - 5), 7, colors[i], -1, cv2.LINE_AA)
        cv2.putText(out, f"{name}: {counts[i]}", (W - 152, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return out
