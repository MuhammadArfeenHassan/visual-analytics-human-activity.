"""
mrf_tree.py - MRF classifier: one tree-structured MRF over body bones per pose
==============================================================================
Method (existing, published):
  * Body as a tree of parts with pairwise potentials between connected parts
    = pictorial structures (Fischler & Elschlager 1973; Felzenszwalb &
    Huttenlocher 2005, IJCV 61(1)).
  * For a tree, the maximum-likelihood MRF has a closed form (Chow & Liu
    1968, IEEE Trans. Inf. Theory 14(3)):
        P(x) = prod_v P(x_v) * prod_(u,v) P(x_u, x_v) / (P(x_u) P(x_v))
    i.e. unary potentials = bone marginals, pairwise potentials = how much
    two connected bones co-occur in each relative orientation. Z = 1.
  * Classification with one generative model per class ("Bayesian multinet",
    Friedman, Geiger & Goldszmidt 1997, Machine Learning 29):
        class = argmax_c  log P(c) + log P(x | MRF_c)
Implementation: pgmpy (Ankan & Panda, SciPy 2015) - MarkovNetwork +
DiscreteFactor for the potentials, BeliefPropagation for inference (used to
verify Z = 1 and to get per-bone marginals).

Random variables: the 12 bones of the COCO body skeleton, each with
9 states (8 orientations of 45 deg + "not visible"). Edges: bones that share
a joint (kinematic tree, see skeleton.BONE_TREE).
"""
import numpy as np
from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.inference import BeliefPropagation
try:                                    # pgmpy >= 1.1 renamed the class
    from pgmpy.models import DiscreteMarkovNetwork as MarkovNetwork
except ImportError:                     # older pgmpy
    from pgmpy.models import MarkovNetwork

from skeleton import BONE_NAMES, BONE_TREE, N_ORIENT, bone_states

K = N_ORIENT + 1          # states per bone


class TreeMRFClassifier:
    def __init__(self, n_classes, alpha=1.0):
        self.n_classes = n_classes
        self.alpha = alpha          # Laplace smoothing (pseudo-counts)
        self.models = []            # one pgmpy MarkovNetwork per class
        self.log_unary = []         # cached log potentials for fast scoring
        self.log_pair = []
        self.log_prior = None

    # ------------------------------------------------------------------
    def fit(self, states_list, labels):
        """states_list: list of {bone: state} dicts; labels: class ids."""
        labels = np.asarray(labels)
        X = np.array([[s[b] for b in BONE_NAMES] for s in states_list])
        counts = np.bincount(labels, minlength=self.n_classes).astype(float)
        self.log_prior = np.log((counts + 1) / (counts.sum() + self.n_classes))
        bi = {b: i for i, b in enumerate(BONE_NAMES)}
        for c in range(self.n_classes):
            Xc = X[labels == c]
            a = self.alpha
            # unary: P(x_v), smoothed
            P1 = {b: (np.bincount(Xc[:, bi[b]], minlength=K) + a) / (len(Xc) + a * K)
                  for b in BONE_NAMES}
            # pairwise: P(x_u, x_v), smoothed  -> potential P(u,v) / (P(u) P(v))
            pair = {}
            for u, v in BONE_TREE:
                J = np.full((K, K), a / K)
                np.add.at(J, (Xc[:, bi[u]], Xc[:, bi[v]]), 1)
                J /= J.sum()
                # renormalise marginals of J so the tree factorisation is exact
                pu, pv = J.sum(1), J.sum(0)
                P1[u], P1[v] = pu, pv
                pair[(u, v)] = J / np.outer(pu, pv)
            # build the pgmpy MRF
            mn = MarkovNetwork()
            mn.add_nodes_from(BONE_NAMES)
            mn.add_edges_from(BONE_TREE)
            fac = [DiscreteFactor([b], [K], P1[b]) for b in BONE_NAMES]
            fac += [DiscreteFactor([u, v], [K, K], pair[(u, v)].ravel()) for u, v in BONE_TREE]
            mn.add_factors(*fac)
            mn.check_model()
            self.models.append(mn)
            self.log_unary.append({b: np.log(P1[b]) for b in BONE_NAMES})
            self.log_pair.append({e: np.log(p) for e, p in pair.items()})
        return self

    def partition_function(self, c):
        """Z of class c's MRF, computed with pgmpy belief propagation.

        After calibration every clique belief is the (unnormalised) joint of
        that clique, so summing one of them gives Z. For the closed-form tree
        MLE it must be 1 - a check that the potentials are consistent.
        """
        bp = BeliefPropagation(self.models[c])
        bp.calibrate()
        belief = next(iter(bp.get_clique_beliefs().values()))
        return float(belief.values.sum())

    # ------------------------------------------------------------------
    def log_likelihood_terms(self, states, c):
        """Per-bone contribution to log P(x | class c).

        Each bone gets its unary term plus half of each pairwise term it is
        part of, so the contributions sum exactly to the log-likelihood.
        Used to explain decisions (which bones support / contradict a class).
        """
        t = {b: self.log_unary[c][b][states[b]] for b in BONE_NAMES}
        for (u, v), lp in self.log_pair[c].items():
            val = lp[states[u], states[v]]
            t[u] += val / 2
            t[v] += val / 2
        return t

    def class_scores(self, states):
        """log P(c) + log P(x | c) for every class."""
        return np.array([self.log_prior[c] + sum(self.log_likelihood_terms(states, c).values())
                         for c in range(self.n_classes)])

    def predict_proba(self, states_list):
        S = np.array([self.class_scores(s) for s in states_list])
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        return P / P.sum(1, keepdims=True)

    def predict(self, states_list):
        return self.predict_proba(states_list).argmax(1)


def states_from_keypoints(kps):
    return [bone_states(k) for k in kps]
