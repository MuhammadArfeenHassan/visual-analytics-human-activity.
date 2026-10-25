"""
player_graph.py - the dynamic graph of players G_t = (V_t, E_t)
===============================================================
Vertices (one per visible player, 22 here), attributes at frame t:
    pos        p_i(t)  position on the pitch (m)
    vel        v_i(t)  velocity (m/s) - least-squares slope of the last
                       0.4 s of positions (causal: only the past is used,
                       because the coverage is a prediction)
    speed, heading     |v_i|, direction of v_i (deg)
    acc        a_i(t)  change of velocity over 0.4 s (m/s^2)
    trajectory         positions over the last 1 s (for display / context)
    team, jersey
    dist_ball          distance to the ball (m), NaN if the ball is off-pitch

Edges (who competes with whom for space): the Delaunay triangulation of the
player positions. Two players are linked if their regions of the pitch can
touch - exactly the pairs whose dominance borders matter. Attributes:
    dist       |p_i - p_j|                     (m)
    rel_vel    |v_i - v_j|                     (m/s)
    closing    -d/dt |p_i - p_j|               (m/s, > 0 = getting closer)
    same_team  1 if teammates, 0 if opponents
"""
import numpy as np
from scipy.spatial import Delaunay

from soccer_data import FPS


def velocities(P, win=10):
    """Causal velocity: least-squares slope of the last `win` positions.

    Raw frame-to-frame differences are noisy (the tracker jitters by a few
    cm per frame, i.e. several m/s); fitting a line through 0.4 s of past
    positions removes most of it while staying responsive.
    """
    T = len(P)
    V = np.zeros_like(P)
    for t in range(T):
        a = max(0, t - win + 1)
        if t - a < 2:
            continue
        tt = (np.arange(a, t + 1) - t) / FPS
        tt = tt - tt.mean()
        seg = P[a:t + 1] - P[a:t + 1].mean(0)
        V[t] = np.tensordot(tt, seg, axes=(0, 0)) / np.sum(tt ** 2)
    return V


class DynamicPlayerGraph:
    def __init__(self, P, team, jersey, ball):
        self.P, self.team, self.jersey, self.ball = P, team, jersey, ball
        self.V = velocities(P)
        self.A = np.zeros_like(self.V)
        self.A[10:] = (self.V[10:] - self.V[:-10]) * FPS / 10

    def vertices(self, t):
        p, v = self.P[t], self.V[t]
        traj = self.P[max(0, t - int(FPS)):t + 1].transpose(1, 0, 2)
        db = np.linalg.norm(p - self.ball[t], axis=1) if np.isfinite(self.ball[t]).all() \
            else np.full(len(p), np.nan)
        return [dict(id=i, team=int(self.team[i]), jersey=int(self.jersey[i]),
                     pos=p[i].round(2).tolist(), vel=v[i].round(2).tolist(),
                     speed=float(np.linalg.norm(v[i])),
                     heading=float(np.degrees(np.arctan2(v[i, 1], v[i, 0]))),
                     acc=self.A[t, i].round(2).tolist(),
                     trajectory=traj[i].round(2).tolist(),
                     dist_ball=None if np.isnan(db[i]) else float(db[i]))
                for i in range(len(p))]

    def edges(self, t):
        """Delaunay edges with their attributes."""
        p, v = self.P[t], self.V[t]
        tri = Delaunay(p)
        E = set()
        for s in tri.simplices:
            for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                E.add((min(a, b), max(a, b)))
        out = []
        for i, j in sorted(E):
            d = p[j] - p[i]
            dist = float(np.linalg.norm(d))
            closing = float(-np.dot(d, v[j] - v[i]) / max(dist, 1e-6))
            out.append(dict(i=int(i), j=int(j), dist=dist,
                            rel_vel=float(np.linalg.norm(v[j] - v[i])),
                            closing=closing, same_team=int(self.team[i] == self.team[j])))
        return out

    def adjacency(self, t):
        """Boolean N x N adjacency of G_t (used by the MRF's pairwise term)."""
        n = self.P.shape[1]
        Adj = np.eye(n, dtype=bool)
        for e in self.edges(t):
            Adj[e["i"], e["j"]] = Adj[e["j"], e["i"]] = True
        return Adj
