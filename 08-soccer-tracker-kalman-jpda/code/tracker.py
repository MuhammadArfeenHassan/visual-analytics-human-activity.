"""
tracker.py - multi-player tracker written from scratch
======================================================
One step per frame (see the diagram in the report):

 1. DETECT      YOLO boxes (person class) for the frame; drop boxes with conf < conf_min,
                too small/large boxes and boxes whose foot point is not on the grass.
 2. CAMERA      estimate the camera warp prev -> current (cues.CameraMotion) and move every
                track's Kalman state into the current frame's coordinates.
 3. PREDICT     Kalman prediction of every track (kalman.KalmanBox): predicted box + covariance.
 4. COST        for every track i and detection j inside the gate
                    C_ij = l_iou (1 - IoU_ij) + l_mot d2_ij / gamma + l_app d_app,ij + l_conf (1 - c_j)
                IoU of predicted and detected box | Mahalanobis deviation from the Kalman
                prediction (normalised by the gate gamma) | Bhattacharyya distance between
                the track's appearance model and the detection's saliency-weighted colour
                histogram | YOLO confidence.  (The weights are normalised to sum to 1.)
                Gate: d2 <= gamma (99% chi-square, 4 dof), or IoU > 0.3, or the predicted box
                lies mostly inside the detection. Pairs outside the gate: C_ij = inf.
 5. DECIDE      Hungarian algorithm (hungarian.py, with dummy nodes of cost C_new) on C:
                the one-to-one identity decision (who is who) used for track management.
 6. EVIDENCE    joint probabilistic association (jpda.py): probabilities beta_ij of all joint
                hypotheses inside each cluster of competing tracks, from g_ij = exp(-C_ij/tau).
 7. UPDATE      each track's Kalman update uses the beta-weighted sum of the innovations of
                all its gated detections (kalman.pda_update) - the weighted sum of hypothesis
                evidence - and then the hypotheses are discarded (no history of hypotheses).
 8. MANAGE      new tracks, confirmation, coasting and deletion (policy below).

Track policy
  * new track   : a detection left unmatched by the Hungarian step, with conf >= conf_new,
                  that does not overlap an existing track's prediction (IoU < 0.3), is not
                  mostly (> 50%) inside a detection that was matched (part of a player) and does
                  not contain most of an existing track's predicted box (a half-hidden player
                  re-emerging).
                  It starts TENTATIVE.
  * confirm     : a tentative track becomes CONFIRMED after n_init consecutive matches;
                  a tentative track that misses a frame is deleted (false-positive filter).
  * missed      : a confirmed track without a match keeps its prediction (coasts), its
                  covariance grows and its velocity is damped (x0.9 per frame); it is deleted after max_age frames without a match,
                  or as soon as its predicted box leaves the image.
  * appearance  : the track's colour model is updated (running average) only from confident
                  matched detections that do not overlap another detection, so that a model
                  is not polluted during an occlusion.
  * detections  : below conf_min, off the pitch or of implausible size -> discarded before
                  association; low-confidence detections (conf_min..conf_new) may update an
                  existing track but never start a new one; unmatched ones are discarded.
"""
import numpy as np

from kalman import KalmanBox, xyxy_to_z, z_to_xyxy
from hungarian import assign
from jpda import association_probabilities
from cues import Appearance, CameraMotion, bhattacharyya, pitch_mask, warp_state

CHI2_4_99 = 13.277          # 99% quantile of chi-square with 4 degrees of freedom (gate)


def iou_matrix(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def contained(d, boxes):
    """Largest fraction of box d covered by one of the boxes."""
    B = np.asarray(boxes, float)
    ix = np.clip(np.minimum(d[2], B[:, 2]) - np.maximum(d[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(d[3], B[:, 3]) - np.maximum(d[1], B[:, 1]), 0, None)
    return float((ix * iy).max() / max((d[2] - d[0]) * (d[3] - d[1]), 1e-9))


class Track:
    _next = 1

    def __init__(self, x, P, desc, frame):
        self.id = Track._next; Track._next += 1
        self.x, self.P = x, P
        self.desc = desc
        self.hits, self.age, self.miss = 1, 1, 0
        self.state = "tentative"
        self.born = frame
        self.history = []          # per frame: dict(frame, prior, post, det, matched)


class Tracker:
    def __init__(self, w_iou=0.3, w_mot=0.3, w_app=0.25, w_conf=0.15, tau=0.1, c_new=0.7, p_d=0.9,
                 conf_min=0.1, conf_new=0.5, n_init=3, max_age=25, min_h=15, max_h=400,
                 use_camera=True, use_jpda=True, alpha_app=0.85, coast_damp=0.9, terms=("iou", "mot", "app", "conf")):
        self.w = dict(iou=w_iou, mot=w_mot, app=w_app, conf=w_conf)
        self.tau, self.c_new, self.p_d = tau, c_new, p_d
        self.conf_min, self.conf_new = conf_min, conf_new
        self.n_init, self.max_age = n_init, max_age
        self.min_h, self.max_h = min_h, max_h
        self.use_camera, self.use_jpda = use_camera, use_jpda
        self.alpha = alpha_app
        self.coast_damp = coast_damp               # velocity is trusted less while a track coasts
        self.terms = terms                         # which cost terms are used (for ablations)
        self.kf = KalmanBox()
        self.cam = CameraMotion()
        self.tracks, self.dead = [], []
        Track._next = 1
        self.A_hist = []           # camera warps, for drawing past positions in the current frame

    # ------------------------------------------------------------------
    def filter_detections(self, dets, frame_shape, pitch):
        """Detection policy before association. Returns kept boxes and the reason for each dropped one."""
        keep, dropped = [], []
        H, W = frame_shape[:2]
        for d in dets:
            x1, y1, x2, y2, c = d
            h = y2 - y1
            fx, fy = int(np.clip((x1 + x2) / 2, 0, W - 1)), int(np.clip(y2 - 1, 0, H - 1))
            if c < self.conf_min:
                dropped.append((d, "low confidence"))
            elif not (self.min_h <= h <= self.max_h):
                dropped.append((d, "size"))
            elif pitch[fy, fx] == 0:
                dropped.append((d, "off the pitch"))
            else:
                keep.append(d)
        return keep, dropped

    def cost_matrix(self, tracks, dets, app, descs):
        """C (n, m), the four terms separately, gate (n, m) bool, Mahalanobis d2 (n, m)."""
        n, m = len(tracks), len(dets)
        terms = {k: np.zeros((n, m)) for k in ("iou", "mot", "app", "conf")}
        d2 = np.full((n, m), np.inf)
        if n == 0 or m == 0:
            return np.zeros((n, m)), terms, np.zeros((n, m), bool), d2
        Z = np.array([xyxy_to_z(d) for d in dets])
        pred = np.array([z_to_xyxy(t.x) for t in tracks])
        I = iou_matrix(pred, np.array(dets)[:, :4])
        conf = np.array([d[4] for d in dets])
        for i, t in enumerate(tracks):
            d2[i], _ = self.kf.mahalanobis(t.x, t.P, Z)
            for j in range(m):
                terms["app"][i, j] = bhattacharyya(t.desc, descs[j])
        terms["iou"] = 1 - I
        terms["mot"] = np.minimum(d2 / CHI2_4_99, 1.0)
        terms["conf"] = np.repeat((1 - conf)[None, :], n, 0)
        C = sum(self.w[k] * terms[k] for k in self.terms) / sum(self.w[k] for k in self.terms)
        # fraction of each predicted box that lies inside each detection: a player who was
        # half hidden (small box) and re-appears whole gives a big jump in box size, which the
        # Mahalanobis gate alone would reject
        inside = np.array([[contained(p, [d[:4]]) for d in dets] for p in pred])
        gate = (d2 <= CHI2_4_99) | (I > 0.3) | (inside > 0.7)   # 99% ellipse, clear overlap, or re-emerging
        C = np.where(gate, C, np.inf)
        return C, terms, gate, d2

    # ------------------------------------------------------------------
    def step(self, frame, frame_idx, raw_dets):
        pitch = pitch_mask(frame)
        dets, dropped = self.filter_detections(raw_dets, frame.shape, pitch)
        app = Appearance(frame, pitch)
        descs = [app.descriptor(d) for d in dets]

        # camera motion: move all states into the current frame
        A = self.cam.estimate(frame, raw_dets) if self.use_camera else np.eye(3)
        self.A_hist.append(A)
        for t in self.tracks:
            t.x, t.P = warp_state(t.x, t.P, A)

        # Kalman prediction
        for t in self.tracks:
            t.x, t.P = self.kf.predict(t.x, t.P)
            t.age += 1
        priors = {t.id: (t.x.copy(), t.P.copy()) for t in self.tracks}

        # association cost, Hungarian decision, joint-probabilistic evidence
        C, terms, gate, d2 = self.cost_matrix(self.tracks, dets, app, descs)
        matches, um_t, um_d = assign(C, self.c_new)
        if self.use_jpda:
            beta, beta0, n_ev = association_probabilities(np.where(gate, C, 1e9), gate, self.tau, self.c_new, self.p_d)
        else:                                          # ablation: hard assignment = beta is 0/1
            beta, beta0, n_ev = np.zeros(C.shape), np.ones(len(self.tracks)), 0
            for i, j in matches:
                beta[i, j], beta0[i] = 1.0, 0.0
        matched = dict(matches)
        Zall = np.array([xyxy_to_z(d) for d in dets]) if dets else np.zeros((0, 4))
        Idd = iou_matrix(np.array(dets)[:, :4], np.array(dets)[:, :4]) if dets else np.zeros((0, 0))
        if len(dets):
            np.fill_diagonal(Idd, 0)

        # update every track with the beta-weighted evidence of its gated detections
        for i, t in enumerate(self.tracks):
            js = np.where(gate[i])[0] if len(dets) else []
            if len(js) and beta[i, js].sum() > 1e-6:
                t.x, t.P = self.kf.pda_update(t.x, t.P, Zall[js], beta[i, js], beta0[i])
            if i in matched:
                j = matched[i]
                t.hits += 1; t.miss = 0
                if t.state == "tentative" and t.hits >= self.n_init:
                    t.state = "confirmed"
                if descs[j] is not None and dets[j][4] >= self.conf_new and (Idd[j].max() if len(dets) > 1 else 0) < 0.2:
                    t.desc = descs[j] if t.desc is None else self.alpha * t.desc + (1 - self.alpha) * descs[j]
            else:
                t.miss += 1
                t.x[4:] *= self.coast_damp            # coasting: slowly forget the velocity

        match_ids = [(self.tracks[i].id, int(j)) for i, j in matches]

        # log this frame for every existing track
        for i, t in enumerate(self.tracks):
            j = matched.get(i)
            t.history.append(dict(frame=frame_idx, prior=z_to_xyxy(priors[t.id][0]).tolist(),
                                  prior_cov=priors[t.id][1][:2, :2].tolist(),
                                  post=z_to_xyxy(t.x).tolist(), det=None if j is None else dets[j][:5],
                                  matched=j is not None, state=t.state,
                                  beta={int(jj): round(float(beta[i, jj]), 3) for jj in (np.where(gate[i])[0] if len(dets) else [])},
                                  beta0=round(float(beta0[i]), 3),
                                  cost=None if j is None else {k: round(float(terms[k][i, j]), 3) for k in terms} | {"C": round(float(C[i, j]), 3)}))

        # deletion
        H, W = frame.shape[:2]
        alive = []
        for t in self.tracks:
            cx, cy = t.x[0], t.x[1]
            out_of_view = not (0 <= cx < W and 0 <= cy < H)
            if (t.state == "tentative" and t.miss > 0) or t.miss > self.max_age or out_of_view:
                t.end_reason = "tentative missed" if t.state == "tentative" else ("left view" if out_of_view else "too long unmatched")
                self.dead.append(t)
            else:
                alive.append(t)
        self.tracks = alive

        # new tracks from unmatched, confident detections that do not duplicate a track
        new_ids = []
        pred_boxes = np.array([z_to_xyxy(t.x) for t in self.tracks]) if self.tracks else np.zeros((0, 4))
        matched_boxes = np.array([dets[j][:4] for _, j in matches]) if matches else np.zeros((0, 4))
        for j in um_d:
            d = dets[j]
            if d[4] < self.conf_new:
                continue                                    # low-confidence leftover: discarded
            if len(pred_boxes) and iou_matrix(pred_boxes, [d[:4]]).max() > 0.3:
                continue                                    # would duplicate an existing track
            if len(matched_boxes) and contained(d, matched_boxes) > 0.5:
                continue                                    # mostly inside a matched player: a partial / double detection
            if len(pred_boxes) and max(contained(pb, [d[:4]]) for pb in pred_boxes) > 0.6:
                continue                                    # an existing (occluded) track re-emerging: not a new player
            x, P = self.kf.initiate(xyxy_to_z(d))
            t = Track(x, P, descs[j], frame_idx)
            t.history.append(dict(frame=frame_idx, prior=None, prior_cov=None, post=list(d[:4]), det=d[:5],
                                  matched=True, state="tentative", beta={}, beta0=0.0, cost=None))
            self.tracks.append(t)
            new_ids.append(t.id)

        return dict(frame=frame_idx, dets=dets, dropped=dropped, matches=match_ids, new=new_ids, n_events=n_ev,
                    camera=A.tolist(), confirmed=[t.id for t in self.tracks if t.state == "confirmed"])

    def all_tracks(self):
        return self.dead + self.tracks
