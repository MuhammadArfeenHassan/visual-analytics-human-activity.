"""
render.py - drawing the coverage maps (bird's-eye minimap and video overlay)
"""
import cv2
import numpy as np
import matplotlib

from soccer_data import PITCH_H, PITCH_W

PX_PER_M = 8                     # minimap resolution


def palette(team):
    """One colour per player (BGR): team 0 = blues/greens, team 1 = reds/yellows."""
    cols = [(0, 0, 0)]           # label 0 = nobody
    n0, n1 = int(np.sum(team == 0)), int(np.sum(team == 1))
    c0 = matplotlib.colormaps["winter"](np.linspace(0, 1, max(n0, 2)))
    c1 = matplotlib.colormaps["autumn"](np.linspace(0, 0.9, max(n1, 2)))
    k0 = k1 = 0
    for t in team:
        if t == 0:
            r, g, b, _ = c0[k0]; k0 += 1
        else:
            r, g, b, _ = c1[k1]; k1 += 1
        cols.append((int(255 * b), int(255 * g), int(255 * r)))
    return np.array(cols, np.uint8)


def team_colour(t):
    return (230, 140, 30) if t == 0 else (40, 60, 230)


def label_raster(L, pal, select=None):
    """Label grid -> colour image at PX_PER_M + alpha mask.

    select = None : every player's region in its colour
    select = i    : only player i's region (labels are 1-based player+1)
    """
    ny, nx = L.shape
    up = cv2.resize(L.astype(np.uint8), (int(PITCH_W * PX_PER_M), int(PITCH_H * PX_PER_M)),
                    interpolation=cv2.INTER_NEAREST)
    col = pal[up]
    if select is None:
        mask = up > 0
    else:
        mask = up == select + 1
    return col, mask, up


def draw_pitch(img, s=PX_PER_M, col=(235, 235, 235), t=1):
    """Pitch markings (105 x 68 m) on an image whose pixels are metres * s."""
    P = lambda x, y: (int(round(x * s)), int(round(y * s)))
    cv2.rectangle(img, P(0, 0), P(PITCH_W, PITCH_H), col, t)
    cv2.line(img, P(52.5, 0), P(52.5, 68), col, t)
    cv2.circle(img, P(52.5, 34), int(9.15 * s), col, t)
    for x0, sgn in ((0, 1), (105, -1)):
        cv2.rectangle(img, P(x0, 34 - 20.16), P(x0 + sgn * 16.5, 34 + 20.16), col, t)
        cv2.rectangle(img, P(x0, 34 - 9.16), P(x0 + sgn * 5.5, 34 + 9.16), col, t)
    return img


def minimap(L, pal, pos, vel, team, jersey, ball=None, edges=None, select=None,
            alpha=0.55, title=None):
    """Bird's-eye view: coverage regions + players + graph edges + velocities."""
    s = PX_PER_M
    W, Hh = int(PITCH_W * s), int(PITCH_H * s)
    base = np.full((Hh, W, 3), (45, 85, 50), np.uint8)
    col, mask, up = label_raster(L, pal, None)
    a = np.where(mask[..., None], alpha if select is None else 0.25, 0.0)
    if select is not None:
        a[up == select + 1] = 0.8
    img = (base * (1 - a) + col * a).astype(np.uint8)
    # region borders
    edge = (cv2.morphologyEx(up, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)
    img[edge] = (img[edge] * 0.4).astype(np.uint8)
    draw_pitch(img)
    P = lambda p: (int(round(p[0] * s)), int(round(p[1] * s)))
    if edges is not None:                           # player graph G_t
        for e in edges:
            c = (200, 200, 200) if e["same_team"] else (0, 230, 255)
            cv2.line(img, P(pos[e["i"]]), P(pos[e["j"]]), c, 1, cv2.LINE_AA)
    for i, (p, v) in enumerate(zip(pos, vel)):
        r = 9 if i == select else 6
        cv2.arrowedLine(img, P(p), P(p + v * 1.0), (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, P(p), r, team_colour(team[i]), -1, cv2.LINE_AA)
        cv2.circle(img, P(p), r, (255, 255, 255) if i == select else (20, 20, 20), 2 if i == select else 1,
                   cv2.LINE_AA)
        cv2.putText(img, str(jersey[i]), (P(p)[0] - 5, P(p)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if ball is not None and np.isfinite(ball).all():
        cv2.circle(img, P(ball), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, P(ball), 4, (0, 0, 0), 1, cv2.LINE_AA)
    if title:
        cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class VideoCamera:
    """Pitch <-> video pixels for one video, with the cv2.remap lookup tables.

    `mapper` (camera_map.PitchMapper) works in the annotation pixel space; the
    video may be scaled (e.g. 4096 -> 1920 px wide), handled by self.s.
    """
    def __init__(self, mapper, video_w, video_h):
        self.mapper = mapper
        self.s = video_w / mapper.w
        self.size = (video_w, video_h)
        self.map_x, self.map_y = mapper.remap_tables(video_w, video_h, PX_PER_M)

    def to_video(self, pitch_xy):
        return self.mapper.forward(pitch_xy) * self.s


def overlay_on_video(frame, L, pal, cam, select=None, alpha_sel=0.55, alpha_other=0.18):
    """Draw the coverage raster into the camera view.

    Every video pixel looks up which pitch-raster pixel it shows (cam.map_x,
    cam.map_y, built once from the pitch<->image mapping), so the same code
    works for a homography and for the non-linear panoramic mapping.
    """
    col, mask, up = label_raster(L, pal, None)
    lab_w = cv2.remap(up, cam.map_x, cam.map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=0)
    col_w = pal[lab_w]
    h, w = frame.shape[:2]
    a = np.zeros((h, w), np.float32)
    if select is None:
        a[lab_w > 0] = alpha_sel * 0.8
    else:
        a[lab_w > 0] = alpha_other
        a[lab_w == select + 1] = alpha_sel
    out = (frame * (1 - a[..., None]) + col_w * a[..., None]).astype(np.uint8)
    if select is not None:                          # outline the selected region
        m = (lab_w == select + 1).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_pitch_lines_on_video(frame, cam, col=(255, 255, 255), t=1):
    """Projected pitch markings (used to check the camera mapping)."""
    out = frame.copy()
    segs = [((0, 0), (105, 0)), ((105, 0), (105, 68)), ((105, 68), (0, 68)), ((0, 68), (0, 0)),
            ((52.5, 0), (52.5, 68)), ((0, 13.84), (16.5, 13.84)), ((16.5, 13.84), (16.5, 54.16)),
            ((16.5, 54.16), (0, 54.16)), ((105, 13.84), (88.5, 13.84)), ((88.5, 13.84), (88.5, 54.16)),
            ((88.5, 54.16), (105, 54.16))]
    for a, b in segs:
        q = cam.to_video(np.linspace(a, b, 60)).astype(np.int32)
        cv2.polylines(out, [q], False, col, t, cv2.LINE_AA)
    th = np.linspace(0, 2 * np.pi, 100)
    q = cam.to_video(np.stack([52.5 + 9.15 * np.cos(th), 34 + 9.15 * np.sin(th)], 1)).astype(np.int32)
    cv2.polylines(out, [q], True, col, t, cv2.LINE_AA)
    return out


def pitch_bbox_in_image(cam, margin=30):
    """Video rectangle that contains the projected pitch (to crop the panorama)."""
    edge = np.concatenate([np.linspace((0, 0), (105, 0), 40), np.linspace((105, 0), (105, 68), 40),
                           np.linspace((105, 68), (0, 68), 40), np.linspace((0, 68), (0, 0), 40)])
    q = cam.to_video(edge)
    w, h = cam.size
    x0, y0 = np.maximum(q.min(0) - margin, 0).astype(int)
    x1, y1 = np.minimum(q.max(0) + margin, [w, h]).astype(int)
    return x0, y0, x1, y1


def project(cam, p):
    return cam.to_video(p)
