"""
kinematics.py - 2D skeleton as a kinematic chain: forward kinematics (FK),
analytic inverse kinematics (IK) and the optimisation-based IK used for prediction
==================================================================================
Follows Lecture S7 ("shape registration: from points to posture"):

  * the athlete is a kinematic chain: root (pelvis) -> hips -> knees -> ankles,
    root -> torso (neck) -> shoulders -> elbows -> wrists
  * joints = state variables, bones = links, root = global placement
  * each bone has a LOCAL angle relative to its parent bone, so global angles
    are obtained by composing the transforms from the root to the end-effector
  * FK:  p = f(q)                q = (root x, root y, local angles phi_b, lengths l_b)
  * IK:  q* = argmin_q  sum_i w_i ||y_i - f_i(q)||^2 + lambda R(q)
         R(q): temporal smoothness (same trend as t -> t+1), limb lengths,
         joint limits.

The joint set is the 12 COCO body joints (face points excluded, as suggested in the
lecture). Two "virtual" joints are used inside the chain: the pelvis (mid-hip,
the root) and the neck (mid-shoulder). They are not evaluated.
"""
import numpy as np
from scipy.optimize import least_squares

COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
BODY = COCO[5:]                                     # the 12 evaluated joints
BODY_IDX = list(range(5, 17))

# chain nodes: index 0 = pelvis (root), 1 = neck, then the 12 body joints
NODES = ["pelvis", "neck"] + BODY
NI = {n: i for i, n in enumerate(NODES)}
# segments = links of the chain, (parent node, child node(s), parent segment)
#  - the torso goes from the pelvis (root) to the neck; its angle is the global body orientation
#  - the hip and shoulder girdles are rigid bars through the pelvis / neck: one angle (relative to
#    the torso) and one half-width each; they carry the left and right hip / shoulder
#  - every limb bone has an angle relative to its parent segment and a length
SEGS = [("torso", "pelvis", "neck", -1),
        ("hips", "pelvis", ("l_hip", "r_hip"), 0),
        ("shoulders", "neck", ("l_shoulder", "r_shoulder"), 0),
        ("l_upper_arm", "l_shoulder", "l_elbow", 2), ("l_forearm", "l_elbow", "l_wrist", 3),
        ("r_upper_arm", "r_shoulder", "r_elbow", 2), ("r_forearm", "r_elbow", "r_wrist", 5),
        ("l_thigh", "l_hip", "l_knee", 1), ("l_shank", "l_knee", "l_ankle", 7),
        ("r_thigh", "r_hip", "r_knee", 1), ("r_shank", "r_knee", "r_ankle", 9)]
NB = len(SEGS)                                      # 11 segments -> q has 2 + 11 + 11 = 24 numbers
SEG_NAMES = [s[0] for s in SEGS]
# hinge joints whose bend should not flip direction (anatomical joint limits, 2D):
# the angle of the distal segment relative to the proximal one
HINGES = {"l_elbow": 4, "r_elbow": 6, "l_knee": 8, "r_knee": 10}


def nodes_from_body(P):
    """(12,2) body joints -> (14,2) chain nodes incl. virtual pelvis and neck."""
    P = np.asarray(P, float)
    pelvis = (P[BODY.index("l_hip")] + P[BODY.index("r_hip")]) / 2
    neck = (P[BODY.index("l_shoulder")] + P[BODY.index("r_shoulder")]) / 2
    return np.vstack([pelvis, neck, P])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------
# forward kinematics
# --------------------------------------------------------------------------
def fk(q):
    """q = [root_x, root_y, phi_0..phi_10, logl_0..logl_10] -> (14,2) node positions.
    Transforms compose from the root outwards: the global angle of a segment is the
    global angle of its parent plus its own local angle (rotating the torso rotates
    everything attached to it)."""
    phi = q[2:2 + NB]
    L = np.exp(np.clip(q[2 + NB:2 + 2 * NB], -5, 9))
    pos = np.zeros((len(NODES), 2))
    pos[0] = q[:2]
    glob = np.zeros(NB)
    for s, (name, p, c, ps) in enumerate(SEGS):
        glob[s] = phi[s] + (glob[ps] if ps >= 0 else 0.0)
        u = np.array([np.cos(glob[s]), np.sin(glob[s])])
        if isinstance(c, tuple):                    # girdle: left = centre + w u, right = centre - w u
            pos[NI[c[0]]] = pos[NI[p]] + L[s] * u
            pos[NI[c[1]]] = pos[NI[p]] - L[s] * u
        else:
            pos[NI[c]] = pos[NI[p]] + L[s] * u
    return pos


def body_from_nodes(N):
    return N[2:]


# --------------------------------------------------------------------------
# analytic IK (exact for a full set of 2D joints)
# --------------------------------------------------------------------------
def ik_analytic(P):
    """(12,2) observed joints -> q that reproduces them exactly (closed-form geometry)."""
    N = nodes_from_body(P)
    glob = np.zeros(NB); L = np.zeros(NB)
    for s, (name, p, c, ps) in enumerate(SEGS):
        d = (N[NI[c[0]]] - N[NI[c[1]]]) / 2 if isinstance(c, tuple) else N[NI[c]] - N[NI[p]]
        glob[s] = np.arctan2(d[1], d[0]); L[s] = max(np.hypot(*d), 1e-3)
    phi = np.array([glob[s] if SEGS[s][3] < 0 else wrap(glob[s] - glob[SEGS[s][3]]) for s in range(NB)])
    return np.concatenate([N[0], phi, np.log(L)])


# --------------------------------------------------------------------------
# optimisation-based IK
# --------------------------------------------------------------------------
def ik_optimise(q_prior, L_ref, obs=None, w_obs=None, q_init=None, lam_trend=1.0, lam_len=1.0,
                lam_lim=10.0, lam_obs=1.0, bend_sign=None, lim_tol=np.radians(10)):
    """q* = argmin  lam_obs sum_i w_i ||y_i - f_i(q)||^2              (data term, optional)
                  + lam_trend ||q - q_prior||^2  (in px)             (temporal smoothness / same trend)
                  + lam_len  sum_b (l_b - L_ref_b)^2                 (limb lengths)
                  + lam_lim  sum_hinges max(0, -s_h phi_h - tol)^2   (joint limits: no flipped bend)

    All residuals are expressed in pixels: an angle change of a bone is multiplied by the
    bone's length (= the arc its end point travels), so the weights are comparable.
    obs   : (12,2) observed joints at t+2 (e.g. YOLO-pose), or None
    w_obs : (12,) confidence weights of the observations
    """
    qp = q_prior.copy()
    Lp = np.exp(qp[2 + NB:])

    def residuals(q):
        r = []
        # temporal smoothness: root in px, angles as arc length, lengths in px
        r.append(np.sqrt(lam_trend) * (q[:2] - qp[:2]))
        r.append(np.sqrt(lam_trend) * Lp * wrap(q[2:2 + NB] - qp[2:2 + NB]))
        L = np.exp(q[2 + NB:])
        r.append(np.sqrt(lam_trend) * (L - Lp))
        # limb-length prior (projected lengths stay close to those seen at t, t+1)
        r.append(np.sqrt(lam_len) * (L - L_ref))
        # joint limits (2D): elbows/knees keep the bending direction they had at t, t+1
        if bend_sign is not None:
            lim = []
            for h, b in HINGES.items():
                s = bend_sign[h]
                lim.append(Lp[b] * max(0.0, -s * q[2 + b] - lim_tol) if s != 0 else 0.0)
            r.append(np.sqrt(lam_lim) * np.array(lim))
        # data term: weighted distance between observed and predicted joints
        if obs is not None:
            pred = body_from_nodes(fk(q))
            w = np.ones(len(obs)) if w_obs is None else np.asarray(w_obs)
            r.append((np.sqrt(lam_obs * w)[:, None] * (pred - obs)).ravel())
        return np.concatenate([np.atleast_1d(x).ravel() for x in r])

    x0 = qp.copy() if q_init is None else q_init.copy()
    # log-lengths stay between 0.5 px and 3000 px (keeps the solver away from degenerate poses)
    lo = np.full(len(x0), -np.inf); hi = np.full(len(x0), np.inf)
    lo[2 + NB:], hi[2 + NB:] = np.log(0.5), np.log(3000.0)
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    with np.errstate(all="ignore"):
        sol = least_squares(residuals, x0, method="trf", x_scale="jac", max_nfev=2000, bounds=(lo, hi))
    return sol.x, dict(cost=float(sol.cost), nfev=int(sol.nfev), success=bool(sol.success))


def extrapolate_q(q_t, q_t1):
    """Same trend t+1 -> t+2 as t -> t+1, in joint space (root, local angles, log-lengths)."""
    d = q_t1 - q_t
    d[2:2 + NB] = wrap(d[2:2 + NB])
    d[2 + NB:] = np.clip(d[2 + NB:], -0.3, 0.3)      # projected lengths cannot change by > 35% per step
    q = q_t1 + d
    q[2:2 + NB] = wrap(q[2:2 + NB])
    return q


def bend_signs(q_t, q_t1, min_deg=5.0):
    """Bending direction of each hinge at t and t+1 (0 if nearly straight or inconsistent)."""
    s = {}
    for h, b in HINGES.items():
        a0, a1 = q_t[2 + b], q_t1[2 + b]
        if np.sign(a0) == np.sign(a1) and min(abs(a0), abs(a1)) > np.radians(min_deg):
            s[h] = int(np.sign(a1))
        else:
            s[h] = 0
    return s


def ik_fit(target, q_init=None, w=None):
    """IK loop of the lecture for a frame WITH a target pose (frames t and t+1):
    propose q -> FK -> error to the target -> update q   (nonlinear least squares).
    Initialised with the previous frame's q (or the analytic solution for the first
    frame); with all 12 joints given the fit is exact up to numerical precision."""
    target = np.asarray(target, float)
    w = np.ones(len(target)) if w is None else np.asarray(w, float)
    x0 = ik_analytic(target) if q_init is None else np.asarray(q_init, float).copy()

    def res(q):
        return (np.sqrt(w)[:, None] * (body_from_nodes(fk(q)) - target)).ravel()

    sol = least_squares(res, x0, method="lm", max_nfev=5000)
    q = sol.x.copy()
    q[2:2 + NB] = wrap(q[2:2 + NB])
    return q, dict(rmse=float(np.sqrt(np.mean(sol.fun ** 2))), nfev=int(sol.nfev))
