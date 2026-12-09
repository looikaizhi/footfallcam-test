"""Choose the train / test split of the public fisheye data and the cross-validation folds of the training places by
code (stratified by place), instead of by hand.

Rules
  1. The unit is a PLACE, never a frame or a video: videos of the same place (large_office + large_office_2,
     jewelry_store + jewelry_store_2, exhibition + exhibition_setup, all 8 CEPDOF videos) go to the same split and
     fold, otherwise the background of a held-out place is learned in training.
  2. CEPDOF (one room) is training data only, and is thinned evenly per video so that it is at most --cepdof-share of
     the training images (otherwise one room dominates what the model learns).
  3. Test places: exhaustive search over all 2^n assignments of the WEPDTOF places; keep those with test at
     --test-share of the images (± --tol) and at least --min-places places, then pick the one whose test looks most
     like train: L1 distance between the person-size histograms (size at the 640 px network input: < 20, 20-32,
     32-48, 48-72, > 72 px) + people-per-image difference. Ties -> fixed order, so the result is reproducible.
     The test places are used once, for the final numbers.
  4. Every stage-1 choice (input size, frozen layers, number of epochs) is made by cross-validation over the training
     places instead (person_det/cv_base.py): the WEPDTOF training places are dealt into --folds folds of about equal
     image count (largest place first, into the fold with the fewest images); CEPDOF is in training in every fold.
Per place it reports: images, people per image, median person size, share of people < 32 px.
  python -m src.data_prep.split_public            dry run: prints the place table, the current and the proposed split
  python -m src.data_prep.split_public --write    also writes data/labels/public_split.json (read by build_public_dataset)
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common import LABELS, load_gt
from src.data_prep.build_public_dataset import load_manifests

BINS = [0, 20, 32, 48, 72, 1e4]
SPLITS = ("train", "test")
SPLIT_FILE = LABELS / "public_split.json"


def place_of(source, video):
    if source == "cepdof":
        return "cepdof_room"
    return re.sub(r"(_2|_setup)$", "", video)


def person_table(index):
    """one row per labelled person: place, image, size at the 640 px input"""
    sz, rows = {}, []
    for r in index.itertuples():
        if r.video not in sz:
            sz[r.video] = cv2.imread(r.image).shape[:2]
        h, w = sz[r.video]
        for x1, y1, x2, y2 in load_gt(r.image, w, h):
            rows.append((r.place, r.image, np.sqrt((x2 - x1) * (y2 - y1)) / max(h, w) * 640))
    return pd.DataFrame(rows, columns=["place", "image", "side"])


def place_features(index, P):
    f = index.groupby("place").agg(source=("source", "first"), videos=("video", "nunique"), images=("image", "size"))
    f["people_per_img"] = (P.groupby("place").size() / f.images).round(1)
    f["median_px"] = P.groupby("place").side.median().round(0)
    f["share_lt32"] = P.groupby("place").side.apply(lambda x: (x < 32).mean()).round(2)
    H = P.assign(b=pd.cut(P.side, BINS, labels=False)).groupby(["place", "b"]).size().unstack(fill_value=0)
    return f, H.reindex(f.index).fillna(0)


def split_stats(f, H, assign):
    """assign: place -> split.  Size histogram, people per image, image share per split"""
    out = {}
    for s in SPLITS:
        pl = [p for p in f.index if assign[p] == s]
        h = H.loc[pl].sum(); n = f.loc[pl].images.sum()
        out[s] = dict(images=int(n), share=n / f.images.sum(), hist=(h / max(1, h.sum())).values,
                      ppi=h.sum() / max(1, n), lt32=float(h.iloc[:2].sum() / max(1, h.sum())))
    return out


def score(st):
    tr, te = st["train"], st["test"]
    return np.abs(te["hist"] - tr["hist"]).sum() + abs(te["ppi"] - tr["ppi"]) / max(1, tr["ppi"])


def search(f, H, test_share, tol, min_places):
    free = [p for p in f.index if f.source[p] != "cepdof"]
    N, Hm = f.images.values.astype(float), H.values.astype(float)
    idx = {p: i for i, p in enumerate(f.index)}
    fixed = np.array([1.0 if f.source[p] == "cepdof" else 0.0 for p in f.index])
    A = np.array(list(itertools.product(range(2), repeat=len(free))), dtype=np.int8)  # 0 train 1 test
    M = np.zeros((len(A), 2, len(f)))
    for k, p in enumerate(free):
        for s in range(2):
            M[:, s, idx[p]] = A[:, k] == s
    M[:, 0] += fixed
    share = (M @ N) / N.sum()
    ok = (np.abs(share[:, 1] - test_share) <= tol) & ((A == 1).sum(1) >= min_places)
    M, A = M[ok], A[ok]
    h = M @ Hm; ppi = h.sum(2) / (M @ N); h = h / h.sum(2, keepdims=True)
    s = np.abs(h[:, 1] - h[:, 0]).sum(1) + np.abs(ppi[:, 1] - ppi[:, 0]) / ppi[:, 0]
    best = int(np.argmin(s))
    assign = {p: "train" for p in f.index}
    assign.update({p: SPLITS[A[best, k]] for k, p in enumerate(free)})
    return assign, int(ok.sum())


def make_folds(f, assign, k):
    """WEPDTOF training places -> fold 0..k-1, about equal image count (largest place first, into the lightest fold)"""
    places = sorted((p for p in f.index if assign[p] == "train" and f.source[p] != "cepdof"),
                    key=lambda p: (-f.images[p], p))
    load, fold = [0] * k, {}
    for p in places:
        j = int(np.argmin(load)); fold[p] = j; load[j] += int(f.images[p])
    return fold


def show(name, f, H, assign, fold=None):
    st = split_stats(f, H, assign)
    print(f"\n{name}   (distance of test to train: {score(st):.3f})")
    for s in SPLITS:
        v = st[s]; pl = sorted(p for p in f.index if assign[p] == s)
        print(f"  {s:5s} {v['images']:5d} img ({v['share']:.0%})  people/img {v['ppi']:4.1f}  <32 px {v['lt32']:.0%}  "
              f"size hist {np.round(v['hist'], 2)}  {pl}")
    for j in sorted(set((fold or {}).values())):
        pl = sorted(p for p in fold if fold[p] == j)
        print(f"  fold {j}  {int(f.images[pl].sum()):4d} img  {pl}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cepdof-share", type=float, default=0.4, help="max share of CEPDOF in the training images")
    ap.add_argument("--test-share", type=float, default=0.15)
    ap.add_argument("--tol", type=float, default=0.04)
    ap.add_argument("--min-places", type=int, default=3)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    index = load_manifests()
    index["place"] = [place_of(s, v) for s, v in zip(index.source, index.video)]
    P = person_table(index)
    f, H = place_features(index, P)
    print(f.to_string())
    if SPLIT_FILE.exists():
        cur = json.load(open(SPLIT_FILE))["places"]
        show("current split (public_split.json)", f, H, {p: "test" if cur.get(p) == "test" else "train" for p in f.index})
    # thin CEPDOF evenly per video so that it is at most cepdof_share of the training images (estimated on the search
    # result; the WEPDTOF training part is known only after the search, so iterate twice)
    keep = index
    for _ in range(2):
        assign, n_ok = search(*place_features(keep, P[P.image.isin(keep.image)]), a.test_share, a.tol, a.min_places)
        w_train = index[(index.source != "cepdof") & index.place.map(assign).eq("train")].shape[0]
        n_cep = int(a.cepdof_share / (1 - a.cepdof_share) * w_train)
        cep = index[index.source == "cepdof"]
        sel = pd.concat([g.iloc[np.linspace(0, len(g) - 1, max(1, round(n_cep * len(g) / len(cep)))).round().astype(int)]
                         for _, g in cep.groupby("video")])
        keep = pd.concat([index[index.source != "cepdof"], sel])
    f2, H2 = place_features(keep, P[P.image.isin(keep.image)])
    fold = make_folds(f2, assign, a.folds)
    show(f"proposed split ({n_ok} assignments met the share / place constraints; CEPDOF thinned to {len(sel)} images)",
         f2, H2, assign, fold)
    if a.write:
        out = dict(note=__doc__.splitlines()[0], cepdof_images=sorted(sel.image.map(lambda p: Path(p).name)),
                   places=assign, folds=fold, videos={v: place_of(s, v) for s, v in zip(index.source, index.video)})
        json.dump(out, open(SPLIT_FILE, "w"), indent=1)
        print("->", SPLIT_FILE)


if __name__ == "__main__":
    main()
