"""Name-tag model comparison and few-shot learning curve (val = model choice, test = reported once).

Methods (all score one orientation-normalised person crop; higher = name tag on the chest)
  cls_lr    frozen ImageNet yolo11n-cls features of the chest region + logistic regression
  dino_lr   frozen DINOv2 ViT-S/14 features (timm, self-supervised, strong few-shot features) + logistic regression
  tagdet    YOLO11n name-tag detector on the chest (detector.py); score = best tag-box confidence
Few-shot learning curve: the LR methods trained with N = 5 / 10 / 20 / 40 / all real positives of the training split
(spread over time).
Metrics per split: AP (crop level), top1 (in frames where the tag is visible, the staff is the top-scoring person),
and at the threshold that keeps 90 % of the VAL positives: staff-without-tag and other people above it.
  python main.py compare-tag [--tagdet tagdet_all_real=outputs/train/tagdet_real/weights/best.pt
                              tagdet_10_real=outputs/train/tagdet_10/weights/best.pt]
Writes outputs/name_tag/compare.csv, learning_curve.csv, compare.png (--plot-only redraws the figure)
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.common import DATA, OUT, WEIGHTS, chest

TAG = DATA / "name_tag"
RES = OUT / "name_tag"


def embedder(kind):
    import torch
    if kind == "cls":
        from ultralytics import YOLO
        m = YOLO(str(WEIGHTS / "yolo11n-cls.pt"))
        return lambda ims: np.vstack([e.cpu().numpy() for e in m.embed(ims, imgsz=224, verbose=False)])
    import timm
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def f(ims):
        x = np.stack([(cv2.resize(im, (224, 224))[..., ::-1] / 255.0 - mean) / std for im in ims]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            return m(torch.tensor(x, dtype=torch.float32)).numpy()
    return f


def embeddings(kind, idx):
    """L2-normalised embedding of the chest region of every crop in index.csv (cached per model)"""
    p = TAG / f"emb_{kind}.npz"
    if p.exists():
        z = np.load(p)
        if "X" in z.files and len(z["X"]) == len(idx):
            return z["X"]
    f, paths, out = embedder(kind), [TAG / r.split / r.cls / r.file for r in idx.itertuples()], []
    for i in range(0, len(paths), 64):
        out.append(f([chest(cv2.imread(str(q))) for q in paths[i:i + 64]]))
    X = np.vstack(out); X = X / np.linalg.norm(X, axis=1, keepdims=True)
    np.savez(p, X=X)
    return X


def metrics(df, s, thr):
    y = (df.cls == "pos").values
    top = [g.sort_values("s").iloc[-1].cls == "pos" for _, g in df.assign(s=s).groupby("frame")
           if (g.cls == "pos").any() and (g.kind == "other").any()]
    r = dict(AP=round(average_precision_score(y, s), 3), top1=f"{sum(top)}/{len(top)}",
             top1_rate=round(sum(top) / max(1, len(top)), 3), recall_at_thr=round(float((s[y] >= thr).mean()), 3))
    for k in ("staff_n", "other"):
        m = (df.kind == k).values
        r[f"{k}_above_thr"] = f"{int((s[m] >= thr).sum())}/{int(m.sum())}"
    return r


def pick_real(idx, n):
    pos = idx[(idx.split == "train") & (idx.cls == "pos")].sort_values("frame")
    if n is None or n >= len(pos):
        return pos.index
    return pos.index[np.linspace(0, len(pos) - 1, n).round().astype(int)]


def lr_scores(X, idx, n_real):
    tr = idx[(idx.split == "train") & (idx.cls == "neg")].index.append(pick_real(idx, n_real))
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(X[tr], (idx.loc[tr, "cls"] == "pos").values)
    return m.predict_proba(X)[:, 1]


def evaluate(name, idx, s):
    v, t = (idx.split == "val").values, (idx.split == "test").values
    yv = (idx.cls[v] == "pos").values
    thr = float(np.quantile(s[v][yv], 0.1))
    return [dict(method=name, split=sp, thr=round(thr, 3), **metrics(idx[m], s[m], thr)) for sp, m in (("val", v), ("test", t))]


BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"


def plot():
    """left: test AP per method; right: few-shot curve of the LR heads (val AP)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = pd.read_csv(RES / "compare.csv"); R = R[R.split == "test"].set_index("method").AP
    C = pd.read_csv(RES / "learning_curve.csv")
    groups = [("yolo11n-cls + LR (all real)", "cls_lr"), ("DINOv2-S + LR (all real)", "dino_lr"),
              ("YOLO tag detector (all real)", "tagdet_all_real"), ("YOLO tag detector (10 real)", "tagdet_10_real")]
    groups = [g for g in groups if g[1] in R.index]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(groups))[::-1]; v = [R[g[1]] for g in groups]
    ax[0].barh(y, v, height=0.5, color=BLUE)
    for yy, vv in zip(y, v):
        ax[0].text(vv + 0.01, yy, f"{vv:.2f}", va="center", fontsize=8, color=INK)
    ax[0].set_yticks(y, [g[0] for g in groups], fontsize=9); ax[0].set_xlim(0, 1.12); ax[0].set_xlabel("test AP (crop level)")
    ax[0].set_title("Name-tag models, held-out test blocks", fontsize=10, loc="left")
    for m, mk, col, name in (("cls_lr", "o", BLUE, "yolo11n-cls + LR"), ("dino_lr", "s", ORANGE, "DINOv2-S + LR")):
        d = C[C.method == m]
        ax[1].plot(d.n_real, d.val_AP, color=col, lw=2, marker=mk, ms=6, label=name)
    ax[1].set_xscale("log"); ax[1].minorticks_off(); ax[1].set_xticks([5, 10, 20, 40, 74], ["5", "10", "20", "40", "74"]); ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("real positive crops used for training"); ax[1].set_ylabel("val AP")
    ax[1].legend(fontsize=7, frameon=False, loc="center right"); ax[1].set_title("Few-shot curve (feature + LR heads)", fontsize=10, loc="left")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False); x.tick_params(colors=MUTED, labelsize=8); x.grid(axis="x" if x is ax[0] else "y", color="#e6e6e6", lw=0.8)
        x.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(RES / "compare.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tagdet", nargs="*", default=[], help="name=weights of trained tag detectors to include")
    ap.add_argument("--skip-curve", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    if a.plot_only:
        return plot()
    RES.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(TAG / "index.csv")
    rows, curve = [], []
    for kind in ("cls", "dino"):
        X = embeddings(kind, idx)
        rows += evaluate(f"{kind}_lr", idx, lr_scores(X, idx, None))
        if not a.skip_curve:
            for n in (5, 10, 20, 40, None):
                s = lr_scores(X, idx, n); v = (idx.split == "val").values
                r = metrics(idx[v], s[v], 0.5)
                curve.append(dict(method=f"{kind}_lr", n_real=n or int((idx.split.eq('train') & idx.cls.eq('pos')).sum()),
                                  val_AP=r["AP"], val_top1=r["top1_rate"]))
    if a.tagdet:
        from src.name_tag.detector import TagDetector
        crops = [cv2.imread(str(TAG / r.split / r.cls / r.file)) for r in idx.itertuples()]
        for spec in a.tagdet:
            name, w = spec.split("=")
            s, _ = TagDetector(w)(crops)
            rows += evaluate(name, idx, s)
    R = pd.DataFrame(rows); R.to_csv(RES / "compare.csv", index=False); print(R.to_string(index=False))
    if curve:
        C = pd.DataFrame(curve); C.to_csv(RES / "learning_curve.csv", index=False); print(C.to_string(index=False))
    if (RES / "learning_curve.csv").exists():
        plot()


if __name__ == "__main__":
    main()
