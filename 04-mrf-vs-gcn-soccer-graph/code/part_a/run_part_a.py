"""
run_part_a.py - PART A: yoga pose classification, MRF vs GCN
============================================================
    python run_part_a.py --data ../../data/yoga --show

Pipeline
  1. images -> COCO keypoints with pre-trained YOLO11m-pose   (data.py)
  2. same stratified train/test split for both methods        (data.py)
  3. MRF: one tree MRF over the 12 body bones per pose class  (mrf_tree.py)
     GCN: 3-layer GCN over the 17-joint COCO skeleton         (gcn_model.py)
     both trained on the train split (+ mirrored copies)
  4. metrics on the test split: accuracy, macro precision / recall / F1,
     confusion matrices, plus 5-fold cross-validation for stability
  5. figures: predictions of both methods drawn on the original photos,
     and an analysis of the photos where the two methods disagree
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold

import data as D
from gcn_model import GCNClassifier
from mrf_tree import TreeMRFClassifier, states_from_keypoints
from skeleton import (BONE_NAMES, COCO_EDGES, COCO_NAMES, bone_segment, mirror)

GREEN, RED, MRF_COL, GCN_COL = (60, 200, 60), (40, 40, 230), (200, 120, 0), (0, 140, 255)


# --------------------------------------------------------------------------
# training helpers (identical data for both methods)
# --------------------------------------------------------------------------
def train_both(kps, labels, seed=0):
    # MRF: original + mirrored skeletons (left/right versions of a pose)
    k_aug = np.concatenate([kps, np.stack([mirror(k) for k in kps])])
    l_aug = np.concatenate([labels, labels])
    mrf = TreeMRFClassifier(len(D.CLASSES)).fit(states_from_keypoints(k_aug), l_aug)
    # GCN: mirroring (and small rotations/jitter) is done on the fly in training
    gcn = GCNClassifier(len(D.CLASSES), seed=seed).fit(kps, labels)
    return mrf, gcn


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


# --------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------
def draw_pose(img, kp, thr=0.3, col=(255, 255, 255)):
    out = img.copy()
    t = max(2, img.shape[1] // 250)
    for a, b in COCO_EDGES:
        if kp[a, 2] > thr and kp[b, 2] > thr:
            cv2.line(out, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), col, t, cv2.LINE_AA)
    for j in range(17):
        if kp[j, 2] > thr:
            cv2.circle(out, tuple(kp[j, :2].astype(int)), int(t * 1.6), (0, 200, 255), -1, cv2.LINE_AA)
    return out


def resize_h(img, kp, h):
    s = h / img.shape[0]
    out = cv2.resize(img, (int(round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)
    k = kp.copy(); k[:, :2] *= s
    return out, k


def banner(img, lines):
    """Text lines in a dark band under the image: (text, colour) tuples."""
    h = 26 * len(lines) + 10
    band = np.full((h, img.shape[1], 3), 30, np.uint8)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(band, txt, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
    return np.vstack([img, band])


def prediction_card(f, kp, y, pm, pg, prob_m, prob_g, h=360):
    img, k = resize_h(cv2.imread(f), kp, h)
    img = draw_pose(img, k)
    if img.shape[1] < 330:                  # keep room for the text lines
        pad = 330 - img.shape[1]
        img = cv2.copyMakeBorder(img, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ok = lambda p: GREEN if p == y else RED
    return banner(img, [(f"true: {D.NICE[D.CLASSES[y]]}", (230, 230, 230)),
                        (f"MRF: {D.NICE[D.CLASSES[pm]]} ({prob_m:.2f})", ok(pm)),
                        (f"GCN: {D.NICE[D.CLASSES[pg]]} ({prob_g:.2f})", ok(pg))])


def tile(cards, ncol, pad=6):
    h = max(c.shape[0] for c in cards)
    cards = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for c in cards]
    rows = []
    for i in range(0, len(cards), ncol):
        row = cards[i:i + ncol]
        row = [cv2.copyMakeBorder(c, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in row]
        rows.append(np.hstack(row))
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    return np.vstack(rows)


def disagreement_figure(f, kp, y, pm, pg, mrf, gcn, path, h=520):
    """Why did they disagree?  Left: MRF evidence per bone; right: GCN saliency.

    MRF panel: each bone is coloured by its log-likelihood ratio
        log P(bone | MRF class) - log P(bone | GCN class)
    (green = the bone looks like the MRF's answer, red = like the GCN's).
    GCN panel: each joint's circle size = gradient magnitude of the GCN's
    winning logit w.r.t. that joint's position (which joints mattered).
    """
    img0 = cv2.imread(f)
    img, k = resize_h(img0, kp, h)
    st = states_from_keypoints([kp])[0]
    tm, tg = mrf.log_likelihood_terms(st, pm), mrf.log_likelihood_terms(st, pg)
    llr = {b: tm[b] - tg[b] for b in BONE_NAMES}
    vmax = max(1e-6, max(abs(v) for v in llr.values()))

    left = (img * 0.55).astype(np.uint8)
    t = max(3, h // 90)
    for b in BONE_NAMES:
        p, q = bone_segment(k, b)
        r = np.clip(llr[b] / vmax, -1, 1)
        col = (40, 210, 60) if r > 0.15 else (50, 60, 230) if r < -0.15 else (200, 200, 200)
        cv2.line(left, tuple(p.astype(int)), tuple(q.astype(int)), col, t + int(4 * abs(r)), cv2.LINE_AA)
    top = sorted(llr.items(), key=lambda kv: -abs(kv[1]))[:3]

    sal = gcn.joint_saliency(kp, pg)
    sal = sal / max(sal.max(), 1e-9)
    right = draw_pose((img * 0.55).astype(np.uint8), k, col=(180, 180, 180))
    for j in range(17):
        if kp[j, 2] > 0.3:
            cv2.circle(right, tuple(k[j, :2].astype(int)), int(4 + 22 * sal[j]), GCN_COL, 2, cv2.LINE_AA)
    topj = np.argsort(-sal)[:3]

    pm_p = mrf.predict_proba([st])[0]; pg_p = gcn.predict_proba([kp])[0]
    left = banner(left, [(f"MRF says {D.NICE[D.CLASSES[pm]]} ({pm_p[pm]:.2f})", GREEN if pm == y else RED),
                         ("green bone: fits MRF answer, red: fits GCN answer", (220, 220, 220)),
                         ("strongest: " + ", ".join(b for b, _ in top), (220, 220, 220))])
    right = banner(right, [(f"GCN says {D.NICE[D.CLASSES[pg]]} ({pg_p[pg]:.2f})", GREEN if pg == y else RED),
                           ("circle size = GCN saliency of the joint", (220, 220, 220)),
                           ("top joints: " + ", ".join(COCO_NAMES[j] for j in topj), (220, 220, 220))])
    head = np.full((40, left.shape[1] * 2 + 10, 3), 255, np.uint8)
    cv2.putText(head, f"{os.path.basename(f)}   true pose: {D.NICE[D.CLASSES[y]]}", (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    fig = np.vstack([head, np.hstack([left, np.full((left.shape[0], 10, 3), 255, np.uint8), right])])
    cv2.imwrite(path, fig)
    return fig, dict(file=os.path.basename(f), true=D.CLASSES[y], mrf=D.CLASSES[pm], gcn=D.CLASSES[pg],
                     p_mrf=float(pm_p[pm]), p_gcn=float(pg_p[pg]),
                     mrf_top_bones={b: round(v, 2) for b, v in top},
                     gcn_top_joints=[COCO_NAMES[j] for j in topj])


def plot_confusions(y, pm, pg, path):
    names = [D.NICE[c] for c in D.CLASSES]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
    for a, p, title in ((ax[0], pm, "MRF (tree over bones)"), (ax[1], pg, "GCN (COCO skeleton)")):
        C = confusion_matrix(y, p, labels=range(len(names)))
        a.imshow(C, cmap="Blues")
        for i in range(len(names)):
            for j in range(len(names)):
                if C[i, j]:
                    a.text(j, i, C[i, j], ha="center", va="center", fontsize=9,
                           color="white" if C[i, j] > C.max() / 2 else "black")
        a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8)
        a.set_xlabel("predicted"); a.set_ylabel("true")
        a.set_title(f"{title}: accuracy {accuracy_score(y, p):.3f}", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_f1(y, pm, pg, path):
    names = [D.NICE[c] for c in D.CLASSES]
    fm = f1_score(y, pm, average=None, labels=range(len(names)), zero_division=0)
    fg = f1_score(y, pg, average=None, labels=range(len(names)), zero_division=0)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(x - 0.2, fm, 0.4, label="MRF", color="#3b78c2")
    ax.bar(x + 0.2, fg, 0.4, label="GCN", color="#f08c2e")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("F1 score"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Per-class F1 on the test set", fontsize=10); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def show(win, img, args, ms=None):
    if not args.show:
        return
    s = min(1.0, 1500 / img.shape[1], 900 / img.shape[0])
    cv2.imshow(win, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    if (cv2.waitKey(args.still_ms if ms is None else ms) & 0xFF) == 27:
        args.show = False
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------
def main():
    root = os.path.dirname(os.path.dirname(HERE))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(root, "data", "yoga"))
    ap.add_argument("--out", default=os.path.join(root, "outputs", "part_a"))
    ap.add_argument("--model", default=os.path.join(root, "models", "yolo11m-pose.pt"))
    ap.add_argument("--show", action="store_true", help="display results (screen recording)")
    ap.add_argument("--still_ms", type=int, default=2500)
    ap.add_argument("--no_cv", action="store_true", help="skip 5-fold cross-validation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("== Part A: data")
    items = D.list_images(args.data)
    uniq = D.deduplicate(items)
    print(f"  {len(items)} images, {len(items) - len(uniq)} near-duplicates removed")
    files, labels, kps, dropped = D.extract_keypoints(uniq, args.model,
                                                      os.path.join(args.out, "keypoints_cache.npz"), args.data)
    print(f"  keypoints for {len(files)} images ({len(dropped)} without a detected person)")
    tr, te = D.stratified_split(labels)
    print(f"  train {len(tr)} / test {len(te)} images, {len(D.CLASSES)} classes")

    print("== Part A: training MRF and GCN on the same train split")
    mrf, gcn = train_both(kps[tr], labels[tr])
    print(f"  MRF partition function (class 0, pgmpy BP): Z = {mrf.partition_function(0):.6f}")

    st_te = states_from_keypoints(kps[te])
    Pm, Pg = mrf.predict_proba(st_te), gcn.predict_proba(kps[te])
    pm, pg, y = Pm.argmax(1), Pg.argmax(1), labels[te]
    res = dict(n_test=int(len(te)), n_train=int(len(tr)), n_classes=len(D.CLASSES),
               classes=D.CLASSES, n_images=len(items), n_duplicates=len(items) - len(uniq),
               n_no_person=len(dropped), mrf=metrics(y, pm), gcn=metrics(y, pg),
               agreement=float(np.mean(pm == pg)),
               both_right=int(np.sum((pm == y) & (pg == y))), only_mrf=int(np.sum((pm == y) & (pg != y))),
               only_gcn=int(np.sum((pm != y) & (pg == y))), both_wrong=int(np.sum((pm != y) & (pg != y))))
    for m in ("mrf", "gcn"):
        r = res[m]
        print(f"  {m.upper()}: accuracy {r['accuracy']:.3f}  precision {r['precision']:.3f}  "
              f"recall {r['recall']:.3f}  F1 {r['f1']:.3f}")
    print(f"  agreement {res['agreement']:.3f}; both right {res['both_right']}, only MRF {res['only_mrf']}, "
          f"only GCN {res['only_gcn']}, both wrong {res['both_wrong']}")

    # 5-fold cross-validation (all images), same folds for both methods
    if not args.no_cv:
        print("== Part A: 5-fold cross-validation")
        accs = {"mrf": [], "gcn": []}
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(kps, labels)):
            m_, g_ = train_both(kps[a], labels[a], seed=k)
            accs["mrf"].append(accuracy_score(labels[b], m_.predict(states_from_keypoints(kps[b]))))
            accs["gcn"].append(accuracy_score(labels[b], g_.predict(kps[b])))
            print(f"  fold {k + 1}: MRF {accs['mrf'][-1]:.3f}  GCN {accs['gcn'][-1]:.3f}")
        res["cv"] = {m: dict(mean=float(np.mean(v)), std=float(np.std(v)), folds=[float(x) for x in v])
                     for m, v in accs.items()}

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "true", "mrf", "p_mrf", "gcn", "p_gcn"])
        for i, idx in enumerate(te):
            w.writerow([os.path.relpath(files[idx], args.data), D.CLASSES[y[i]], D.CLASSES[pm[i]],
                        f"{Pm[i, pm[i]]:.3f}", D.CLASSES[pg[i]], f"{Pg[i, pg[i]]:.3f}"])

    # ---------------- figures ----------------
    p_cm = os.path.join(args.out, "confusion_matrices.png"); plot_confusions(y, pm, pg, p_cm)
    p_f1 = os.path.join(args.out, "per_class_f1.png"); plot_f1(y, pm, pg, p_f1)

    # two test photos per class with both predictions on the image
    rng = np.random.default_rng(1)
    cards, show_cards = [], []
    for c in range(len(D.CLASSES)):
        idx = np.flatnonzero(y == c)
        for i in rng.choice(idx, min(2, len(idx)), replace=False):
            cards.append(prediction_card(files[te[i]], kps[te[i]], y[i], pm[i], pg[i], Pm[i, pm[i]], Pg[i, pg[i]]))
    grid = tile(cards, 4)
    p_grid = os.path.join(args.out, "examples_grid.jpg"); cv2.imwrite(p_grid, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # every disagreement: a card + a detailed explanation figure
    dis = np.flatnonzero(pm != pg)
    ddir = os.path.join(args.out, "disagreements"); os.makedirs(ddir, exist_ok=True)
    info = []
    for i in dis:
        name = os.path.splitext(os.path.basename(files[te[i]]))[0]
        _, d = disagreement_figure(files[te[i]], kps[te[i]], y[i], pm[i], pg[i], mrf, gcn,
                                   os.path.join(ddir, f"{D.CLASSES[y[i]]}_{name}.jpg"))
        info.append(d)
    with open(os.path.join(ddir, "disagreements.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    dcards = [prediction_card(files[te[i]], kps[te[i]], y[i], pm[i], pg[i], Pm[i, pm[i]], Pg[i, pg[i]], h=300)
              for i in dis]
    if dcards:
        cv2.imwrite(os.path.join(args.out, "disagreements_grid.jpg"), tile(dcards, 6), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"  {len(dis)} disagreements -> {ddir}")

    # ---------------- display for the screen recording ----------------
    if args.show:
        show("Part A - MRF vs GCN on test photos", grid, args, 4000)
        for i in range(len(te)):
            card = prediction_card(files[te[i]], kps[te[i]], y[i], pm[i], pg[i], Pm[i, pm[i]], Pg[i, pg[i]], h=520)
            show("Part A - test photo", card, args, 350)
        for f in sorted(os.listdir(ddir))[:6]:
            if f.endswith(".jpg"):
                show("Part A - disagreement", cv2.imread(os.path.join(ddir, f)), args, 3000)
        show("Part A - confusion matrices", cv2.imread(p_cm), args, 4000)
        show("Part A - per-class F1", cv2.imread(p_f1), args, 3000)
        cv2.destroyAllWindows()
    print(f"Done. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
