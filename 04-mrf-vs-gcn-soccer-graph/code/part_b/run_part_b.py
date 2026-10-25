"""
run_part_b.py - PART B: soccer as a dynamic graph, coverage map with an MRF
===========================================================================
    python run_part_b.py --show            # compute, export, play the results
    python run_part_b.py --interactive     # viewer: choose a player, scrub time

Steps
  1. load the public game-state data (bird's-eye positions of all players,
     25 fps) and the pitch->image homography          (soccer_data.py)
  2. build the dynamic player graph G_t for every frame: vertex attributes
     (position, velocity, trajectory, ...) and Delaunay edges with
     attributes (distance, closing speed, ...)         (player_graph.py)
  3. for every frame, solve the coverage MRF on a 0.5 m grid of the pitch
     (arrival-time unary + graph-aware spatial Potts + temporal term),
     prediction window W frames                       (coverage_mrf.py)
  4. outputs: per-player coverage over time, comparison with the plain
     "fastest arrival" rule, minimap video of the whole clip, and video
     overlays (transparent coverage drawn into the original camera view)
     where one player is selected                      (render.py)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import render as R
from coverage_mrf import CoverageMRF
from player_graph import DynamicPlayerGraph
from camera_map import PitchMapper
from soccer_data import FPS, load_gsr, load_homography, load_positions, load_video

# --------------------------------------------------------------------------
def compute_all(P, g, args):
    """Solve the MRF for every frame (and the unary-only baseline)."""
    mrf = CoverageMRF(P.shape[1], cell=args.cell, window_frames=args.window,
                      t_react=args.t_react, v_max=args.v_max, beta=args.beta,
                      kappa=args.kappa, gamma=args.gamma, beta0=args.beta0)
    base = CoverageMRF(P.shape[1], cell=args.cell, window_frames=args.window,
                       t_react=args.t_react, v_max=args.v_max)
    T = len(P)
    labels = np.zeros((T,) + mrf.shape, np.uint8)
    labels_u = np.zeros_like(labels)
    infos = []
    t0 = time.time()
    for t in range(T):
        adj = g.adjacency(t)
        L, _, info = mrf.solve(P[t], g.V[t], adj)
        Lu, _, _ = base.solve(P[t], g.V[t], adj, use_pairwise=False, use_temporal=False)
        labels[t], labels_u[t] = L, Lu
        infos.append(info)
        if t % 100 == 0:
            print(f"  frame {t:3d}/{T}: ICM {info['iters']} sweeps, energy "
                  f"{info['e_unary_only']:.1f} -> {info['e_final']:.1f}, {info['changed']} cells relabelled")
    print(f"  {T} frames in {time.time() - t0:.0f} s")
    return mrf, labels, labels_u, infos


def coverage_area(labels, n, cell):
    """m^2 covered by every player in every frame: (T x n)."""
    T = len(labels)
    A = np.zeros((T, n))
    for t in range(T):
        A[t] = np.bincount(labels[t].ravel(), minlength=n + 1)[1:] * cell * cell
    return A


def area_strip(A, i, t, width, height=90, col=(255, 255, 255)):
    """Small plot: selected player's covered area over the whole clip, cursor at t."""
    img = np.full((height, width, 3), 25, np.uint8)
    a = A[:, i]
    vmax = max(a.max() * 1.1, 1)
    xs = np.linspace(10, width - 10, len(a)).astype(int)
    ys = (height - 18 - a / vmax * (height - 34)).astype(int)
    cv2.polylines(img, [np.stack([xs, ys], 1)], False, col, 2, cv2.LINE_AA)
    cv2.line(img, (xs[t], 12), (xs[t], height - 14), (0, 255, 255), 1)
    cv2.putText(img, f"covered area of the selected player over the whole {len(a) / FPS:.0f} s clip: now {a[t]:.0f} m^2 "
                f"(max {a.max():.0f})   frame {t}, t = {t / FPS:.2f} s", (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (230, 230, 230), 1, cv2.LINE_AA)
    return img


def composite(frame, t, sel, labels, pal, H, crop, P, g, A, team, jersey, ball, width=1600):
    """[ panorama with overlay ]
       [ zoom on the selected player | minimap ]
       [ area-over-time strip ]"""
    L = labels[t]
    ov = R.overlay_on_video(frame, L, pal, H, select=sel)
    x0, y0, x1, y1 = crop
    pano = ov[y0:y1, x0:x1]
    pano = cv2.resize(pano, (width, int(pano.shape[0] * width / pano.shape[1])), interpolation=cv2.INTER_AREA)
    half = width // 2
    mm = R.minimap(L, pal, P[t], g.V[t], team, jersey, ball[t], edges=g.edges(t), select=sel,
                   title=f"bird's-eye view, frame {t}")
    mm = cv2.resize(mm, (half, int(mm.shape[0] * half / mm.shape[1])), interpolation=cv2.INTER_AREA)
    # zoom: 1500 x 640 px window of the camera image around the selected player
    if sel is not None:
        c = R.project(H, P[t, sel])[0]
    else:
        c = R.project(H, P[t].mean(0))[0]
    zh = min(760, int(0.6 * frame.shape[0]), int(frame.shape[1] * mm.shape[0] / mm.shape[1]))
    zw = int(zh * mm.shape[1] / mm.shape[0])            # same aspect as the minimap
    zx0 = int(np.clip(c[0] - zw / 2, 0, frame.shape[1] - zw)); zy0 = int(np.clip(c[1] - zh * 0.6, 0, frame.shape[0] - zh))
    zoom = cv2.resize(ov[zy0:zy0 + zh, zx0:zx0 + zw], (mm.shape[1], mm.shape[0]), interpolation=cv2.INTER_AREA)
    zoom = cv2.copyMakeBorder(zoom, 0, max(0, mm.shape[0] - zoom.shape[0]), 0, 0, cv2.BORDER_CONSTANT,
                              value=(25, 25, 25))
    name = "all players" if sel is None else f"player: team {'A' if team[sel] == 0 else 'B'} #{jersey[sel]}"
    cv2.putText(zoom, f"zoom - {name}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    bottom = np.hstack([zoom[:mm.shape[0]], mm])
    head = np.full((34, width, 3), 25, np.uint8)
    cv2.putText(head, f"Coverage MRF  |  {name}  |  frame {t}  (t = {t / FPS:.2f} s)", (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    parts = [head, pano, bottom]
    if sel is not None:
        parts.append(area_strip(A, sel, t, width))
    out = np.vstack(parts)
    return out[: out.shape[0] // 2 * 2, : out.shape[1] // 2 * 2]


# --------------------------------------------------------------------------
def figures(out, P, g, labels, labels_u, infos, A, team, jersey, ball, pal, H, frames, crop, args):
    snap = len(frames) // 2 if frames else min(37, len(P) - 1)     # snapshot frame for the figures
    # 1. graph snapshot with vertex/edge attributes
    t = snap
    mm = R.minimap(labels[t], pal, P[t], g.V[t], team, jersey, ball[t], edges=g.edges(t))
    cv2.imwrite(os.path.join(out, "graph_and_coverage_frame%03d.png" % t), mm)
    for tt in (0, t, len(P) - 1):
        with open(os.path.join(out, "graph_frame%03d.json" % tt), "w") as fh:
            json.dump(dict(frame=tt, time_s=tt / FPS, vertices=g.vertices(tt), edges=g.edges(tt)), fh, indent=1)

    # 2. unary-only ("fastest arrival") vs MRF, same frame
    tt = int(np.argmax([i["changed"] for i in infos[: len(infos)]]))
    a = R.minimap(labels_u[tt], pal, P[tt], g.V[tt], team, jersey, ball[tt],
                  title=f"unary only (fastest arrival), frame {tt}")
    b = R.minimap(labels[tt], pal, P[tt], g.V[tt], team, jersey, ball[tt],
                  title=f"MRF (unary + spatial + temporal), frame {tt}")
    diff = (labels_u[tt] != labels[tt])
    dimg = R.minimap(labels[tt], pal, P[tt], g.V[tt], team, jersey, ball[tt], alpha=0.15,
                     title=f"cells changed by the MRF: {int(diff.sum())}")
    up = cv2.resize(diff.astype(np.uint8), (dimg.shape[1], dimg.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    dimg[up] = (255, 0, 255)
    sep = np.full((a.shape[0], 8, 3), 255, np.uint8)
    cv2.imwrite(os.path.join(out, "unary_vs_mrf.png"), np.hstack([a, sep, b, sep, dimg]))

    # 3. flicker (fraction of cells that change owner from one frame to the next)
    fl_m = [np.mean(labels[k] != labels[k - 1]) * 100 for k in range(1, len(labels))]
    fl_u = [np.mean(labels_u[k] != labels_u[k - 1]) * 100 for k in range(1, len(labels))]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    ax[0].plot(np.arange(1, len(labels)) / FPS, fl_u, lw=0.8, label=f"fastest arrival only (mean {np.mean(fl_u):.2f}%)")
    ax[0].plot(np.arange(1, len(labels)) / FPS, fl_m, lw=0.8, label=f"MRF (mean {np.mean(fl_m):.2f}%)")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("% of cells changing owner")
    ax[0].set_title("Temporal stability of the coverage map", fontsize=10); ax[0].legend(fontsize=8)
    for i in range(len(team)):
        ax[1].plot(np.arange(len(A)) / FPS, A[:, i], lw=0.9,
                   color=np.array(pal[i + 1][::-1]) / 255, alpha=0.9)
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("covered area (m²)")
    ax[1].set_title(f"Area covered by each player within the {args.window}-frame window", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "stability_and_area.png"), dpi=130); plt.close(fig)

    # 4. overlay snapshots on the original video (all players, and one selected player)
    if frames:
        f = snap
        x0, y0, x1, y1 = crop
        allp = R.overlay_on_video(frames[f], labels[f], pal, H, select=None)[y0:y1, x0:x1]
        sel = int(np.argmax(A[f]))
        one = R.overlay_on_video(frames[f], labels[f], pal, H, select=sel)[y0:y1, x0:x1]
        cv2.imwrite(os.path.join(out, "overlay_all_players_frame%03d.jpg" % f), allp, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(out, "overlay_selected_player_frame%03d.jpg" % f), one, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # 5. effect of the prediction window W on one frame
    t = snap
    adj = g.adjacency(t)
    panels = []
    for W in (25, 50, 100, 10000):
        m = CoverageMRF(P.shape[1], cell=args.cell, window_frames=W, t_react=args.t_react, v_max=args.v_max,
                        beta=args.beta, kappa=args.kappa, gamma=args.gamma, beta0=args.beta0)
        Lw, _, _ = m.solve(P[t], g.V[t], adj, use_temporal=False)
        name = "no limit (dominance regions)" if W >= 10000 else f"W = {W} frames ({W / FPS:.0f} s)"
        panels.append(R.minimap(Lw, pal, P[t], g.V[t], team, jersey, ball[t], title=name))
    sep = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
    row1 = np.hstack([panels[0], sep, panels[1]]); row2 = np.hstack([panels[2], sep, panels[3]])
    cv2.imwrite(os.path.join(out, "window_effect.png"),
                np.vstack([row1, np.full((8, row1.shape[1], 3), 255, np.uint8), row2]))

    both_players = (labels > 0) & (labels_u > 0) & (labels != labels_u)
    frontier = (labels != labels_u) & ~both_players
    return dict(flicker_mrf=float(np.mean(fl_m)), flicker_unary=float(np.mean(fl_u)),
                mean_changed_contested_border=float(both_players.sum() / len(labels)),
                mean_changed_reach_frontier=float(frontier.sum() / len(labels)))


def write_video(path, frames_iter, fps):
    vw = None
    for img in frames_iter:
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        vw.write(img)
    if vw is not None:
        vw.release()


# --------------------------------------------------------------------------
def interactive(frames, labels, pal, H, crop, P, g, A, team, jersey, ball, fps):
    """Viewer: trackbar 'player' (0 = all, 1..22) and 'frame'. Keys:
    space = play/pause, a/d = previous/next frame, w/s = next/previous player,
    q or Esc = quit."""
    n_v = len(frames)
    win = "Part B - coverage MRF (space: play/pause, a/d: frame, w/s: player, q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("player", win, 1, len(team), lambda v: None)
    cv2.createTrackbar("frame", win, 0, n_v - 1, lambda v: None)
    playing, t = True, 0
    while True:
        sel_v = cv2.getTrackbarPos("player", win)
        t = cv2.getTrackbarPos("frame", win)
        sel = None if sel_v == 0 else sel_v - 1
        img = composite(frames[t], t, sel, labels, pal, H, crop, P, g, A, team, jersey, ball)
        cv2.imshow(win, img)
        k = cv2.waitKey(int(1000 / fps)) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord(" "):
            playing = not playing
        if k == ord("d"):
            t = min(n_v - 1, t + 1)
        if k == ord("a"):
            t = max(0, t - 1)
        if k == ord("w"):
            cv2.setTrackbarPos("player", win, min(len(team), sel_v + 1))
        if k == ord("s"):
            cv2.setTrackbarPos("player", win, max(0, sel_v - 1))
        if playing and k not in (ord("a"), ord("d")):
            t = (t + 1) % n_v
        cv2.setTrackbarPos("frame", win, t)
    cv2.destroyAllWindows()


def main():
    root = os.path.dirname(os.path.dirname(HERE))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["v2", "v1"], default="v2",
                    help="v2 = SoccerTrack v2 clip (default); v1 = SoccerTrack sample from SportsLabKit")
    ap.add_argument("--gsr", default=os.path.join(root, "data", "soccertrack_v2", "clip_gsr.json"),
                    help="(v2) game-state JSON")
    ap.add_argument("--positions", default=os.path.join(root, "data", "soccertrack", "sample_codf.csv"),
                    help="(v1) positions CSV")
    ap.add_argument("--keypoints", default=os.path.join(root, "data", "soccertrack", "soccer_keypoints.json"),
                    help="(v1) pitch landmarks for the homography")
    ap.add_argument("--video", default=None, help="video of the same clip (default per dataset)")
    ap.add_argument("--out", default=None, help="output folder (default outputs/part_b or part_b_v1)")
    ap.add_argument("--window", type=int, default=50, help="prediction window W (frames, 25 fps)")
    ap.add_argument("--cell", type=float, default=0.5, help="grid cell size (m)")
    ap.add_argument("--t_react", type=float, default=0.5)
    ap.add_argument("--v_max", type=float, default=6.0)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.10)
    ap.add_argument("--beta0", type=float, default=0.3, help="smoothing weight at the edge of the reachable zone")
    ap.add_argument("--players", nargs="*", type=int, default=None,
                    help="player indices (0-21) to render overlay videos for (default: 3 most active)")
    ap.add_argument("--fps", type=float, default=10.0, help="playback rate of exported videos")
    ap.add_argument("--show", action="store_true", help="play the results (screen recording)")
    ap.add_argument("--interactive", action="store_true", help="open the player-selection viewer")
    args = ap.parse_args()
    if args.video is None:
        args.video = os.path.join(root, "data", "soccertrack_v2", "clip.mp4") if args.dataset == "v2" \
            else os.path.join(root, "data", "soccertrack", "cool_vis.mp4")
    if args.out is None:
        args.out = os.path.join(root, "outputs", "part_b" if args.dataset == "v2" else "part_b_v1")
    os.makedirs(args.out, exist_ok=True)

    print(f"== Part B: data ({'SoccerTrack v2' if args.dataset == 'v2' else 'SoccerTrack sample'})")
    if args.dataset == "v2":
        G = load_gsr(args.gsr)
        P, team, jersey, ball = G["P"], G["team"], G["jersey"], G["ball"]
        mapper = PitchMapper(G["image_size"], pitch_pts=G["corr_pitch"], image_pts=G["corr_image"])
        msg = (f"{G['name']}, frames {G['frames'][0]}-{G['frames'][-1]}; camera map: thin-plate spline "
               f"from {len(G['corr_pitch']) - G['n_landmarks']} player + {G['n_landmarks']} pitch-line points, "
               f"median error {mapper.fit_error_px:.1f} px")
    else:
        P, team, jersey, ball = load_positions(args.positions)
        Hm, err = load_homography(args.keypoints)
        mapper = PitchMapper((6500, 1000), H=Hm)
        msg = f"homography from pitch landmarks, median error {err:.1f} px"
    frames = load_video(args.video, max_frames=len(P)) if os.path.exists(args.video) else []
    print(f"  {P.shape[1]} players, {len(P)} frames ({len(P) / FPS:.0f} s); video frames: {len(frames)}")
    print(f"  {msg}")
    H = R.VideoCamera(mapper, frames[0].shape[1], frames[0].shape[0]) if frames else None
    if frames:
        cv2.imwrite(os.path.join(args.out, "camera_mapping_check.jpg"), R.draw_pitch_lines_on_video(frames[0], H, (0, 0, 255), 2))

    print("== Part B: dynamic player graph")
    g = DynamicPlayerGraph(P, team, jersey, ball)
    ne = [len(g.edges(t)) for t in range(0, len(P), 25)]
    print(f"  vertices: {P.shape[1]}, Delaunay edges per frame: {min(ne)}-{max(ne)}; "
          f"median speed {np.median(np.linalg.norm(g.V, axis=2)):.1f} m/s")

    cache = os.path.join(args.out, "labels_cache.npz")
    key = np.array([args.window, args.cell, args.t_react, args.v_max, args.beta, args.kappa, args.gamma,
                    args.beta0])
    if os.path.exists(cache) and np.allclose(np.load(cache)["key"], key):
        z = np.load(cache, allow_pickle=True)
        labels, labels_u, infos = z["labels"], z["labels_u"], list(z["infos"])
        print("== Part B: coverage MRF (loaded from cache)")
    else:
        print(f"== Part B: coverage MRF on a {args.cell} m grid, window {args.window} frames "
              f"({args.window / FPS:.1f} s)")
        _, labels, labels_u, infos = compute_all(P, g, args)
        np.savez_compressed(cache, labels=labels, labels_u=labels_u, infos=np.array(infos, dtype=object), key=key)

    A = coverage_area(labels, len(team), args.cell)
    pal = R.palette(team)
    crop = R.pitch_bbox_in_image(H) if frames else None
    stats = figures(args.out, P, g, labels, labels_u, infos, A, team, jersey, ball, pal, H, frames, crop, args)
    stats.update(window_frames=args.window, cell_m=args.cell, t_react=args.t_react, v_max=args.v_max,
                 beta=args.beta, kappa=args.kappa, gamma=args.gamma, beta0=args.beta0,
                 mean_cells_relabelled=float(np.mean([i["changed"] for i in infos])),
                 n_cells=int(labels[0].size), mean_icm_sweeps=float(np.mean([i["iters"] for i in infos])),
                 mean_area_m2=A.mean(0).round(1).tolist(),
                 players=[f"{'A' if t == 0 else 'B'}#{j}" for t, j in zip(team, jersey)])
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    np.save(os.path.join(args.out, "coverage_area_m2.npy"), A)
    print(f"  flicker: fastest-arrival {stats['flicker_unary']:.2f}% -> MRF {stats['flicker_mrf']:.2f}% of "
          f"cells per frame; {stats['mean_cells_relabelled']:.0f} of {stats['n_cells']} cells relabelled on average")

    # ---- videos ----  (skipped when only the viewer is wanted and they already exist)
    if args.interactive and not args.show and os.path.exists(os.path.join(args.out, "overlay_all_players.mp4")):
        interactive(frames, labels, pal, H, crop, P, g, A, team, jersey, ball, args.fps)
        return
    print("== Part B: videos")
    write_video(os.path.join(args.out, "coverage_minimap_all_frames.mp4"),
                (R.minimap(labels[t], pal, P[t], g.V[t], team, jersey, ball[t], edges=g.edges(t),
                           title=f"coverage MRF, all players, t = {t / FPS:.2f} s") for t in range(len(P))),
                fps=FPS)
    if args.players:
        sel_players = args.players
    else:   # default: the 3 players with the most opponents as graph neighbours (most contested space)
        n_v = max(len(frames), 1)
        opp = np.zeros(len(team))
        for t in range(n_v):
            for e in g.edges(t):
                if not e["same_team"]:
                    opp[e["i"]] += 1; opp[e["j"]] += 1
        sel_players = [int(i) for i in np.argsort(-opp)[:3]]
    if frames:
        n_v = len(frames)
        write_video(os.path.join(args.out, "overlay_all_players.mp4"),
                    (composite(frames[t], t, None, labels, pal, H, crop, P, g, A, team, jersey, ball)
                     for t in range(n_v)), fps=args.fps)
        for i in sel_players:
            write_video(os.path.join(args.out, f"overlay_player_{'A' if team[i] == 0 else 'B'}{jersey[i]}.mp4"),
                        (composite(frames[t], t, int(i), labels, pal, H, crop, P, g, A, team, jersey, ball)
                         for t in range(n_v)), fps=args.fps)
        print(f"  overlay videos for {n_v} frames, players "
              + ", ".join(f"{'A' if team[i] == 0 else 'B'}#{jersey[i]}" for i in sel_players))

    # ---- display ----
    if args.show and frames:
        win = "Part B - coverage MRF"
        for i in [None] + [int(s) for s in sel_players]:
            for rep in range(2):
                for t in range(len(frames)):
                    img = composite(frames[t], t, i, labels, pal, H, crop, P, g, A, team, jersey, ball)
                    cv2.imshow(win, cv2.resize(img, None, fx=0.8, fy=0.8))
                    if (cv2.waitKey(int(1000 / args.fps)) & 0xFF) == 27:
                        break
        for f in ("unary_vs_mrf.png", "stability_and_area.png"):
            img = cv2.imread(os.path.join(args.out, f))
            s = min(1.0, 1500 / img.shape[1])
            cv2.imshow(win, cv2.resize(img, None, fx=s, fy=s)); cv2.waitKey(3500)
        cv2.destroyAllWindows()
    if args.interactive and frames:
        interactive(frames, labels, pal, H, crop, P, g, A, team, jersey, ball, args.fps)
    print(f"Done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
