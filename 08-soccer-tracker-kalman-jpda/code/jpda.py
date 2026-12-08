"""
jpda.py - joint probabilistic data association, "decide and discard"
====================================================================
Lecture S9: instead of carrying hypotheses forward in time (MHT), joint probabilistic
association weighs, at the current frame only, every joint association hypothesis and
updates each track with the probability-weighted evidence; afterwards the hypotheses are
discarded.

Joint hypothesis (event) theta: every track gets at most one detection or none (missed),
every detection goes to at most one track or is "new / clutter". Its probability

    P(theta | Z_t)  ∝  prod_{(i,j) in theta} [ P_D * g_ij / kappa ]  *  prod_{i missed} (1 - P_D)

    g_ij  = exp(-C_ij / tau)       evidence of pair (i, j) from the association cost C_ij
    kappa = exp(-C_new / tau)      evidence that a detection is new / clutter
                                   (C_new = the same dummy cost the Hungarian step uses)
    P_D   = detection probability

Marginal association probabilities
    beta_ij = sum of P(theta) over the events that contain (i, j)
    beta_i0 = sum of P(theta) over the events where track i is missed

Tracks are first split into clusters that share gated detections; events are enumerated
exactly inside each cluster (small in practice). If a cluster would have too many events,
a per-track normalisation (PDA, ignoring exclusivity) is used instead.
"""
import numpy as np


def clusters(gate):
    """Connected components of the bipartite gating graph. gate: (n_tracks, n_dets) bool."""
    n, m = gate.shape
    seen_t, out = set(), []
    for s in range(n):
        if s in seen_t or not gate[s].any():
            continue
        tr, de, stack = {s}, set(), [s]
        while stack:
            i = stack.pop()
            for j in np.where(gate[i])[0]:
                if j not in de:
                    de.add(j)
                    for k in np.where(gate[:, j])[0]:
                        if k not in tr:
                            tr.add(k); stack.append(k)
        seen_t |= tr
        out.append((sorted(tr), sorted(de)))
    return out


def association_probabilities(C, gate, tau=0.1, c_new=0.7, p_d=0.9, max_events=50000):
    """Returns beta (n, m) and beta0 (n,), plus the number of joint events evaluated."""
    n, m = C.shape
    beta = np.zeros((n, m))
    beta0 = np.ones(n)
    n_events = 0
    for tr, de in clusters(gate):
        # per-pair weight: P_D g_ij / kappa = P_D exp(-(C_ij - C_new) / tau)
        w = {(i, j): p_d * np.exp(-(C[i, j] - c_new) / tau) for i in tr for j in de if gate[i, j]}
        miss = 1.0 - p_d
        # count events cheaply first
        options = [[None] + [j for j in de if gate[i, j]] for i in tr]
        if np.prod([len(o) for o in options], dtype=float) > max_events:
            for i in tr:                                   # fallback: independent PDA per track
                js = [j for j in de if gate[i, j]]
                tot = miss + sum(w[(i, j)] for j in js)
                beta0[i] = miss / tot
                for j in js:
                    beta[i, j] = w[(i, j)] / tot
            continue
        acc_b = {k: 0.0 for k in w}
        acc_0 = {i: 0.0 for i in tr}
        total = 0.0

        def rec(k, used, prob, chosen):
            nonlocal total, n_events
            if k == len(tr):
                total += prob; n_events += 1
                for i, j in chosen:
                    if j is None:
                        acc_0[i] += prob
                    else:
                        acc_b[(i, j)] += prob
                return
            i = tr[k]
            for j in options[k]:
                if j is None:
                    rec(k + 1, used, prob * miss, chosen + [(i, None)])
                elif j not in used:
                    rec(k + 1, used | {j}, prob * w[(i, j)], chosen + [(i, j)])

        rec(0, frozenset(), 1.0, [])
        for (i, j), v in acc_b.items():
            beta[i, j] = v / total
        for i, v in acc_0.items():
            beta0[i] = v / total
    return beta, beta0, n_events
