"""
figures.py - result figures for the report (reads outputs/track_log.json)
=========================================================================
    python figures.py [--show]

  views_<t>.jpg       six views of the same moment t:
                        1 YOLO detections                2 Kalman predicted positions (+2-sigma)
                        3 predicted tracks over time     4 detection tracks over time
                        5 final tracks / positions       6 one player: all three paths together
  final_tracks.jpg    final tracks and IDs at three moments of the segment
  space_time.png      x and y of a few players over time: detections, predictions, final track
                      (camera motion removed: coordinates of the first frame)
  jpda_example.png    two tracks competing for two detections, with the association
                      probabilities beta
  cost_example.png    the four cost terms and the total cost for a crowded group of players
  crossing_compare.jpg the referee and a player cross: JPDA update vs hard Hungarian update
  id_gallery.jpg      every 12th frame of every track (used to check identities by eye)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import viz as V
from detect import read_segment


def load():
    L = json.load(open(os.path.join(OUT, "track_log.json")))
    fm = V.FrameMap(L["start"], [np.asarray(A) for A in L["camera"]])
    return L, fm


def rows_at(L, f):
    """{track id: history row} for frame f (confirmed tracks only)."""
    out = {}
    for t in L["tracks"]:
        for r in t["history"]:
            if r["frame"] == f and r["state"] == "confirmed":
                out[t["id"]] = r
    return out


def path(L, fm, tid, key, t, window, pt=V.foot):
    """Points of `key` (prior / det / post) of track tid over (t-window, t], mapped into frame t."""
    tr = [x for x in L["tracks"] if x["id"] == tid][0]
    pts = []
    for r in tr["history"]:
        if t - window < r["frame"] <= t and r[key] is not None and r["state"] == "confirmed":
            if key == "det" and not r["matched"]:
                continue
            pts.append(fm.to(pt(r[key]), r["frame"], t)[0])
    return np.array(pts)


def crop(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


def six_views(L, fm, frames, t, region, window, focus, fname):
    f = frames[t]
    R = rows_at(L, t)
    fr_info = [x for x in L["frames"] if x["frame"] == t][0]
    up = 2.0
    panels = []

    def finish(img, text):
        c = cv2.resize(crop(img, region), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        return V.title(c, text, 0.55)

    # 1 detections
    a = f.copy()
    for d in fr_info["dropped"]:
        cv2.rectangle(a, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (150, 150, 150), 1)
    for d in fr_info["dets"]:
        cv2.rectangle(a, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 255, 255), 1)
        cv2.putText(a, f"{d[4]:.2f}", (int(d[0]), int(d[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)
    panels.append(finish(a, f"1. YOLO detections, frame {t}"))
    # 2 predicted positions
    b = f.copy()
    for tid, r in R.items():
        if r["prior"] is None:
            continue
        col = V.colour(tid)
        V.dashed_rect(b, r["prior"], col, 1, 4)
        V.ellipse(b, V.centre(r["prior"]), r["prior_cov"], col, 2.0, 1)
        cv2.putText(b, str(tid), (int(r["prior"][0]), int(r["prior"][1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)
    panels.append(finish(b, "2. Kalman predicted positions (2-sigma)"))
    # 3 predicted tracks over time, 4 detection tracks over time, 5 final tracks
    for k, (key, text) in enumerate([("prior", f"3. predicted tracks, last {window} frames"),
                                     ("det", f"4. detection tracks, last {window} frames"),
                                     ("post", "5. final tracks and positions")]):
        c = f.copy()
        for tid, r in R.items():
            col = V.colour(tid)
            p = path(L, fm, tid, key, t, window)
            if key == "det":
                for q in p:
                    cv2.circle(c, (int(q[0]), int(q[1])), 1, col, -1, cv2.LINE_AA)
                V.trail(c, p, col, 1)
            else:
                V.trail(c, p, col, 1 if key == "prior" else 2)
            if key == "post":
                bx = r["post"]
                cv2.rectangle(c, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), col, 1)
                V.label(c, str(tid), (bx[0], bx[1]), col, 0.32)
        panels.append(finish(c, text))
    # 6 one player, the three paths together
    e = f.copy()
    for key, col, th in [("det", (0, 255, 255), 1), ("prior", (255, 120, 0), 1), ("post", (0, 0, 255), 2)]:
        p = path(L, fm, focus, key, t, window)
        V.trail(e, p, col, th)
        for q in p:
            cv2.circle(e, (int(q[0]), int(q[1])), 1, col, -1)
    r = R[focus]
    cv2.rectangle(e, (int(r["post"][0]), int(r["post"][1])), (int(r["post"][2]), int(r["post"][3])), (0, 0, 255), 1)
    p6 = finish(e, f"6. track {focus}: detections (yellow), predictions (blue), final (red)")
    panels.append(p6)
    pad = lambda x: np.pad(x, ((3, 3), (3, 3), (0, 0)), constant_values=255)
    grid = np.vstack([np.hstack([pad(x) for x in panels[:3]]), np.hstack([pad(x) for x in panels[3:]])])
    cv2.imwrite(os.path.join(OUT, fname), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return grid


def final_tracks(L, fm, frames, ts, window=50):
    tiles = []
    for t in ts:
        e = frames[t].copy()
        for tid, r in rows_at(L, t).items():
            col = V.colour(tid)
            V.trail(e, path(L, fm, tid, "post", t, window), col, 2)
            bx = r["post"]
            if r["matched"]:
                cv2.rectangle(e, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), col, 2)
            else:
                V.dashed_rect(e, bx, col, 2)
            V.label(e, str(tid), (bx[0], bx[1]), col, 0.45)
        tiles.append(V.title(e[60:], f"frame {t}: {len(rows_at(L, t))} confirmed tracks, last {window} frames"))
    img = np.vstack([np.pad(x, ((3, 3), (0, 0), (0, 0)), constant_values=255) for x in tiles])
    img = cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "final_tracks.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def track_series(L, fm, tid, t0):
    """Foot points of a track in the coordinates of frame t0: detections, predictions (+ std), final."""
    tr = [x for x in L["tracks"] if x["id"] == tid][0]
    S = dict(fd=[], d=[], fp=[], p=[], ps=[], fq=[], q=[])
    for r in tr["history"]:
        if r["state"] != "confirmed":
            continue
        if r["matched"] and r["det"] is not None:
            S["fd"].append(r["frame"]); S["d"].append(fm.to(V.foot(r["det"]), r["frame"], t0)[0])
        if r["prior"] is not None:
            S["fp"].append(r["frame"]); S["p"].append(fm.to(V.foot(r["prior"]), r["frame"], t0)[0])
            S["ps"].append(np.sqrt(np.diag(r["prior_cov"])))
        S["fq"].append(r["frame"]); S["q"].append(fm.to(V.foot(r["post"]), r["frame"], t0)[0])
    for k in ("d", "p", "ps", "q"):
        S[k] = np.array(S[k])
    return S


def space_time(L, fm, ids, zoom_id, zoom_range):
    """Top: x over time for a few players (camera motion removed: coordinates of the first
    frame). Bottom: one player, short window, so the three estimates can be told apart."""
    t0 = L["start"]
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    a0 = fig.add_subplot(gs[0, :])
    for tid in ids:
        S = track_series(L, fm, tid, t0)
        col = np.array(V.colour(tid)[::-1]) / 255
        a0.scatter(S["fd"], S["d"][:, 0], s=6, color=col, alpha=0.4, lw=0)
        a0.plot(S["fq"], S["q"][:, 0], color=col, lw=1.6, label=f"track {tid}")
    a0.set_ylabel(f"x (px, frame {t0})"); a0.grid(alpha=0.3); a0.legend(fontsize=7, ncol=len(ids), loc="upper left")
    a0.set_title("Players over time, camera motion removed (dots = detections, line = final track)", fontsize=9)
    S = track_series(L, fm, zoom_id, t0)
    lo, hi = zoom_range
    for k, ax in enumerate((fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))):
        md = (np.array(S["fd"]) >= lo) & (np.array(S["fd"]) <= hi)
        mp = (np.array(S["fp"]) >= lo) & (np.array(S["fp"]) <= hi)
        mq = (np.array(S["fq"]) >= lo) & (np.array(S["fq"]) <= hi)
        fp = np.array(S["fp"])[mp]
        ax.fill_between(fp, S["p"][mp, k] - 2 * S["ps"][mp, k], S["p"][mp, k] + 2 * S["ps"][mp, k],
                        color="#9ecae1", alpha=0.5, lw=0, label="prediction ± 2σ")
        ax.plot(fp, S["p"][mp, k], "x", color="#2171b5", ms=4, label="Kalman prediction")
        ax.plot(np.array(S["fd"])[md], S["d"][md, k], "o", color="#e6a700", ms=3.5, label="YOLO detection")
        ax.plot(np.array(S["fq"])[mq], S["q"][mq, k], "-", color="#d62728", lw=1.6, label="final track")
        ax.set_xlabel("frame"); ax.set_ylabel(("x" if k == 0 else "y") + f" (px, frame {t0})"); ax.grid(alpha=0.3)
        ax.set_title(f"track {zoom_id}, frames {lo}-{hi}: {'x' if k == 0 else 'y'} of the foot point", fontsize=9)
        if k == 1:
            ax.invert_yaxis()
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "space_time.png"), dpi=130); plt.close(fig)


def jpda_example(L, frames, f=2310, ids=(12, 15)):
    """Two tracks competing for the same two detections (the lecture's A/B example):
    left the image (predictions dashed, detections yellow), right the association
    probabilities beta as a bipartite graph (line width = beta)."""
    fr_info = [x for x in L["frames"] if x["frame"] == f][0]
    rows = {t["id"]: [r for r in t["history"] if r["frame"] == f][0] for t in L["tracks"] if t["id"] in ids}
    js = sorted({int(j) for r in rows.values() for j in r["beta"]})
    cols = {ids[0]: (255, 0, 255), ids[1]: (255, 200, 0)}                  # BGR: magenta, light blue
    e = frames[f].copy()
    for k, j in enumerate(js):
        d = fr_info["dets"][j]
        cv2.rectangle(e, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 255, 255), 1)
    for tid, r in rows.items():
        V.dashed_rect(e, r["prior"], cols[tid], 1, 3)
    boxes = [r["prior"] for r in rows.values()] + [fr_info["dets"][j] for j in js]
    x1 = int(min(b[0] for b in boxes)) - 40; x2 = int(max(b[2] for b in boxes)) + 40
    y1 = int(min(b[1] for b in boxes)) - 20; y2 = int(max(b[3] for b in boxes)) + 20
    c = cv2.resize(e[max(0, y1):y2, max(0, x1):x2], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    for k, j in enumerate(js):
        d = fr_info["dets"][j]
        side = d[2] + 2 if k == 0 else d[0] - 14
        cv2.putText(c, f"z{k + 1}", (int((side - max(0, x1)) * 4), int((d[3] - max(0, y1)) * 4) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw=dict(width_ratios=[1, 1.2]))
    ax[0].imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); ax[0].axis("off")
    ax[0].set_title(f"frame {f}: two predictions (dashed), two detections", fontsize=9)
    a = ax[1]
    names = {ids[0]: "A", ids[1]: "B"}
    for n, (tid, r) in enumerate(rows.items()):
        col = np.array(cols[tid][::-1]) / 255
        a.add_patch(plt.Circle((0, 1 - n), 0.12, color=col))
        a.text(-0.2, 1 - n, f"track {names[tid]}\n(ID {tid})", ha="right", va="center", fontsize=8)
        for k, j in enumerate(js):
            bv = r["beta"].get(str(j), 0.0)
            a.plot([0.12, 0.88], [1 - n, 1 - k], color=col, lw=0.5 + 9 * bv, alpha=0.8)
            q = 0.3 if k != n else 0.5                               # label position along the line
            a.text(0.12 + q * 0.76, (1 - n) + q * (n - k) + 0.07, f"β={bv:.2f}", fontsize=8, ha="center",
                   color=col * 0.7)
        a.text(0, 1 - n - 0.22, f"β0={r['beta0']:.2f}", fontsize=7, ha="center", color="gray")
    for k in range(len(js)):
        a.add_patch(plt.Rectangle((0.88, 1 - k - 0.1), 0.2, 0.2, color="#e6c200"))
        a.text(1.2, 1 - k, f"z{k + 1}", va="center", fontsize=9)
    a.set_xlim(-0.75, 1.45); a.set_ylim(-0.45, 1.35); a.set_aspect("equal"); a.axis("off")
    a.set_title("association probabilities (line width = β)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "jpda_example.png"), dpi=140); plt.close(fig)
    return {tid: dict(beta=r["beta"], beta0=r["beta0"], det=r["det"]) for tid, r in rows.items()}


def cost_example(frames, t, region):
    """Re-run the tracker up to frame t and plot the cost terms for the tracks/detections in region."""
    from detect import cached_detections
    from tracker import Tracker
    from cues import Appearance, pitch_mask
    from hungarian import assign
    L = json.load(open(os.path.join(OUT, "track_log.json")))
    dets = cached_detections(os.path.join(ROOT, "data", "104.mp4"), L["start"], L["end"])
    T = Tracker()
    for i in range(L["start"], t):
        T.step(frames[i], i, dets.get(i, []))
    f = frames[t]
    pitch = pitch_mask(f)
    kept, _ = T.filter_detections(dets[t], f.shape, pitch)
    from cues import warp_state
    A = T.cam.estimate(f, dets[t])
    tracks = []
    for tr in T.tracks:
        x, P = warp_state(tr.x, tr.P, A)
        x, P = T.kf.predict(x, P)
        tr2 = type("o", (), {})(); tr2.x, tr2.P, tr2.desc, tr2.id = x, P, tr.desc, tr.id
        tracks.append(tr2)
    x1, y1, x2, y2 = region
    inr = lambda b: x1 <= (b[0] + b[2]) / 2 <= x2 and y1 <= (b[1] + b[3]) / 2 <= y2
    from kalman import z_to_xyxy
    tracks = [tr for tr in tracks if inr(z_to_xyxy(tr.x))]
    kd = [d for d in kept if inr(d)]
    app = Appearance(f, pitch)
    C, terms, gate, d2 = T.cost_matrix(tracks, kd, app, [app.descriptor(d) for d in kd])
    matches, _, _ = assign(C, T.c_new)
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.0))
    names = [("iou", "1 - IoU"), ("mot", "d²_Mahalanobis / γ"), ("app", "d_appearance"), ("conf", "1 - confidence"),
             ("C", "total cost C (inf = gated)")]
    for a, (k, tl) in zip(ax, names):
        M = C if k == "C" else terms[k]
        Mshow = np.where(np.isfinite(M), M, np.nan)
        a.imshow(Mshow, cmap="viridis_r", vmin=0, vmax=1)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                a.text(j, i, "inf" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=6,
                       color="white" if np.isfinite(v) and v > 0.5 else "black")
        if k == "C":
            for i, j in matches:
                a.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=2))
        a.set_title(tl, fontsize=9)
        a.set_xticks(range(len(kd))); a.set_xticklabels([f"d{j}" for j in range(len(kd))], fontsize=6)
        a.set_yticks(range(len(tracks))); a.set_yticklabels([f"T{tr.id}" for tr in tracks], fontsize=6)
    fig.suptitle(f"Association cost for the players in a crowded area, frame {t} (red = Hungarian choice)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cost_example.png"), dpi=140); plt.close(fig)
    img = f.copy()
    for j, d in enumerate(kd):
        cv2.rectangle(img, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 255, 255), 1)
        cv2.putText(img, f"d{j}", (int(d[0]), int(d[3]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for tr in tracks:
        b = z_to_xyxy(tr.x)
        V.dashed_rect(img, b, V.colour(tr.id), 1, 3)
        cv2.putText(img, f"T{tr.id}", (int(b[0]), int(b[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, V.colour(tr.id), 1)
    c = cv2.resize(img[y1:y2, x1:x2], None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(OUT, "cost_example_frame.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 90])


def crossing_compare(frames, ids=(12, 15), ts=(2302, 2306, 2310, 2314, 2320), region=(150, 215, 390, 375)):
    """The referee and a player cross: full tracker vs the same tracker with hard (0/1)
    Hungarian updates instead of the JPDA-weighted update."""
    from detect import cached_detections
    from tracker import Tracker
    L = json.load(open(os.path.join(OUT, "track_log.json")))
    dets = cached_detections(os.path.join(ROOT, "data", "104.mp4"), L["start"], L["end"])
    out = {}
    for name, kw in (("JPDA update (ours)", {}), ("hard Hungarian update", dict(use_jpda=False))):
        T = Tracker(**kw)
        for i in range(L["start"], max(ts) + 1):
            T.step(frames[i], i, dets.get(i, []))
        out[name] = T
    # identify the two tracks in both runs by who they are at the first frame (IoU with the reference)
    ref = {t["id"]: {r["frame"]: r["post"] for r in t["history"]} for t in L["tracks"] if t["id"] in ids}
    rows = []
    x1, y1, x2, y2 = region
    for name, T in out.items():
        cells = []
        hist = {t.id: {r["frame"]: r for r in t.history} for t in T.all_tracks()}
        from tracker import iou_matrix
        pick = {}
        for rid in ids:
            b0 = ref[rid][ts[0]]
            best = max(hist, key=lambda k: iou_matrix([b0], [hist[k][ts[0]]["post"]])[0, 0] if ts[0] in hist[k] else 0)
            pick[best] = rid
        for t in ts:
            e = frames[t].copy()
            for tid, rid in pick.items():
                if t in hist[tid]:
                    col = (255, 0, 255) if rid == ids[0] else (255, 200, 0)
                    b = hist[tid][t]["post"]
                    cv2.rectangle(e, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 1)
                    cv2.putText(e, str(tid), (int(b[0]), int(b[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            c = cv2.resize(e[y1:y2, x1:x2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(c, (0, 0), (100, 24), (0, 0, 0), -1)
            cv2.putText(c, f"frame {t}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255))
        lab = np.full((cells[0].shape[0], 150, 3), 255, np.uint8)
        for k, w in enumerate(name.split(" ", 1)):
            cv2.putText(lab, w, (6, cells[0].shape[0] // 2 - 6 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([lab] + cells))
    cv2.imwrite(os.path.join(OUT, "crossing_compare.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def id_gallery(L, frames, step=12):
    want = list(range(L["start"] + 4, L["end"] + 1, step))
    rows = []
    for t in sorted(L["tracks"], key=lambda t: t["id"]):
        if not any(r["state"] == "confirmed" for r in t["history"]):
            continue
        cells = []
        for i in want:
            r = [r for r in t["history"] if r["frame"] == i]
            c = np.full((90, 50, 3), 40, np.uint8)
            if r:
                x1, y1, x2, y2 = [int(v) for v in r[0]["post"]]
                cr = frames[i][max(0, y1):y2, max(0, x1):x2]
                if cr.size:
                    c = cv2.resize(cr, (50, 90))
                if not r[0]["matched"]:
                    cv2.rectangle(c, (0, 0), (49, 89), (0, 0, 255), 2)
            cells.append(np.pad(c, ((1, 1), (1, 1), (0, 0)), constant_values=255))
        lab = np.full((92, 34, 3), 255, np.uint8)
        cv2.putText(lab, str(t["id"]), (3, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        rows.append(np.hstack([lab] + cells))
    head = np.full((22, rows[0].shape[1], 3), 255, np.uint8)
    for k, i in enumerate(want):
        cv2.putText(head, str(i), (34 + k * 52 + 6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    img = np.vstack([head] + rows)
    cv2.imwrite(os.path.join(OUT, "id_gallery.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    L, fm = load()
    frames = dict(read_segment(os.path.join(ROOT, "data", "104.mp4"), L["start"], L["end"]))
    six_views(L, fm, frames, 2300, (380, 180, 900, 470), 40, 1, "views_2300.jpg")
    six_views(L, fm, frames, 2385, (330, 200, 850, 490), 40, 16, "views_2385.jpg")
    final_tracks(L, fm, frames, [2270, 2330, 2390])
    space_time(L, fm, [1, 4, 6, 13, 18], 1, (2268, 2300))
    info = jpda_example(L, frames)
    print("JPDA example:", info)
    cost_example(frames, 2300, (380, 200, 700, 420))
    crossing_compare(frames)
    id_gallery(L, frames)
    if args.show:
        for f in ("views_2300.jpg", "views_2385.jpg", "final_tracks.jpg", "space_time.png", "jpda_example.png", "cost_example.png"):
            im = cv2.imread(os.path.join(OUT, f))
            s = min(1.0, 1500 / im.shape[1], 900 / im.shape[0])
            cv2.imshow("Tracker results", cv2.resize(im, None, fx=s, fy=s))
            cv2.waitKey(3500)
        cv2.destroyAllWindows()
    print("Done. Figures in", OUT)


if __name__ == "__main__":
    main()
