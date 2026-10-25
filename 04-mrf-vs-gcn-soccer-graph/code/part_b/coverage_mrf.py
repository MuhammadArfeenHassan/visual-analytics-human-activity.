"""
coverage_mrf.py - "who covers which part of the pitch" as an MRF (from scratch)
==============================================================================
The pitch is cut into a grid of cells s (0.5 m x 0.5 m -> 210 x 136 cells).
Every cell gets a label  l_s in {0, 1, ..., N}:  player 1..N covers it, or 0 =
nobody can reach it within the time window.

A player covers a cell if they can get there faster than everyone else
(within the prediction window of W frames = tau seconds).

Arrival time (vertex attributes -> unary evidence)
    T_i(s) = t_r + || s - (p_i + v_i * t_r) || / v_max
  For a reaction time t_r the player keeps drifting with their current
  velocity v_i, then runs straight to s at top speed v_max.

MRF energy for frame t (labelling L = {l_s}):
    E(L) =   sum_s  D_s(l_s)                                   (unary)
           + sum_(s,r) in grid  V_t(l_s, l_r)                  (spatial pairwise)
           + sum_s  gamma * [ l_s != l_s^(t-1) ]               (temporal pairwise)

    D_s(i) = T_i(s)            for a player i      (seconds)
    D_s(0) = tau               ("nobody" wins where no one arrives in time)

    V_t(i, j) = 0                     if i == j
              = beta                  if i, j are neighbours in the player graph G_t
              = beta * beta0          if one of them is "nobody" (edge of the
                                      reachable zone: only lightly smoothed)
              = beta * kappa          otherwise - a border between two players
                                      who are not Delaunay neighbours is
                                      physically implausible
  and the probability model is the Gibbs distribution P(L) ~ exp(-E(L) / T0).

Without the pairwise terms, the minimum of E is simply "fastest arrival
wins" (argmin of the unary). The pairwise terms add what that rule ignores:
  * spatial smoothness: isolated speckles at near-tie borders are removed,
  * graph consistency: borders only between players who are graph neighbours,
  * temporal consistency: a cell does not flip owner from one frame to the
    next unless the arrival-time advantage is larger than gamma
    (velocity noise otherwise makes the borders flicker).

Inference: Iterated Conditional Modes (Besag 1986) on a checkerboard schedule
(cells of one colour are conditionally independent given the other colour,
so they are all updated at once), started from the unary-only solution;
each sweep can only lower E, and it stops when no label changes.
The temporal term uses the MAP labelling of the previous frame, i.e. the
dynamic MRF is solved frame by frame (filtering).
"""
import numpy as np

from soccer_data import PITCH_H, PITCH_W


class CoverageMRF:
    def __init__(self, n_players, cell=0.5, window_frames=50, fps=25.0,
                 t_react=0.5, v_max=6.0, beta=0.15, kappa=4.0, gamma=0.10, beta0=0.3,
                 max_iter=15):
        self.N, self.cell = n_players, cell
        self.tau = window_frames / fps                  # prediction horizon (s)
        self.t_react, self.v_max = t_react, v_max
        self.beta, self.kappa, self.gamma, self.max_iter = beta, kappa, gamma, max_iter
        self.beta0 = beta0
        nx, ny = int(round(PITCH_W / cell)), int(round(PITCH_H / cell))
        xs = (np.arange(nx) + 0.5) * cell
        ys = (np.arange(ny) + 0.5) * cell
        self.gx, self.gy = np.meshgrid(xs, ys)          # cell centres (ny x nx)
        self.shape = (ny, nx)
        yy, xx = np.indices(self.shape)
        self.black = (yy + xx) % 2 == 0                 # checkerboard colours
        self.prev = None                                # previous frame's labels

    # ------------------------------------------------------------------
    def arrival_times(self, pos, vel):
        """T_i(s) for all players and cells: (N x ny x nx), seconds."""
        start = pos + vel * self.t_react                # where reaction ends
        dx = self.gx[None] - start[:, 0, None, None]
        dy = self.gy[None] - start[:, 1, None, None]
        return self.t_react + np.hypot(dx, dy) / self.v_max

    def unary(self, T):
        """D: ((N+1) x ny x nx); label 0 = nobody (cost tau)."""
        return np.concatenate([np.full((1,) + self.shape, self.tau), T], 0)

    def pairwise_matrix(self, adj):
        """V_t as an (N+1) x (N+1) table from the player adjacency of G_t."""
        n = self.N + 1
        Vm = np.full((n, n), self.beta * self.kappa)
        Vm[1:, 1:][adj] = self.beta
        # the edge of the reachable zone is set by physics, not by a contest
        # with another player, so it is only lightly regularised
        Vm[0, :] = Vm[:, 0] = self.beta * self.beta0
        np.fill_diagonal(Vm, 0.0)
        return Vm

    # ------------------------------------------------------------------
    def _neighbour_cost(self, L, Vm):
        """sum over the 4 grid neighbours r of V(l, l_r), for every label l."""
        cost = np.zeros((Vm.shape[0],) + self.shape)
        for sl_dst, sl_src in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                               ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                               ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                               ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            cost[(slice(None),) + sl_dst] += Vm[:, L[sl_src]]
        return cost

    def energy(self, L, D, Vm, prev):
        e = np.take_along_axis(D, L[None], 0).sum()
        e += Vm[L[1:, :], L[:-1, :]].sum() + Vm[L[:, 1:], L[:, :-1]].sum()
        if prev is not None:
            e += self.gamma * np.count_nonzero(L != prev)
        return float(e)

    def solve(self, pos, vel, adj, use_pairwise=True, use_temporal=True):
        """MAP labelling of one frame. Returns labels (ny x nx) and info."""
        T = self.arrival_times(pos, vel)
        D = self.unary(T)
        L = D.argmin(0)                                 # unary-only = fastest arrival
        L0 = L.copy()
        Vm = self.pairwise_matrix(adj)
        prev = self.prev if use_temporal else None
        info = dict(e_unary_only=None, e_final=None, iters=0, changed=0)
        if use_pairwise:
            info["e_unary_only"] = self.energy(L, D, Vm, prev)
            for it in range(self.max_iter):
                changed = 0
                for colour in (self.black, ~self.black):
                    cost = D + self._neighbour_cost(L, Vm)
                    if prev is not None:
                        cost += self.gamma * (np.arange(self.N + 1)[:, None, None] != prev[None])
                    best = cost.argmin(0)
                    upd = colour & (best != L)
                    L[upd] = best[upd]
                    changed += int(upd.sum())
                info["iters"] = it + 1
                if changed == 0:
                    break
            info["e_final"] = self.energy(L, D, Vm, prev)
        info["changed"] = int(np.count_nonzero(L != L0))
        self.prev = L.copy()
        return L, T, info

    def reset(self):
        self.prev = None
