"""Data analysis: does each training stage really make the model better?

  python main.py report
For every trained model: its performance on the validation and the test set before and after training, and its
training / validation losses per epoch.
  stage 1   person detector   COCO yolo11n (before) -> trained on public fisheye data (after);
                              val = 4-fold cross-validation over the public training places (cv_base.py, out-of-fold
                              scores at the fixed epoch count), test = public test places; mAP50 per place, then the
                              mean over places (public_eval.py)
  stage 2   person detector   stage 1 (before) -> fine-tuned on the sample.mp4 train blocks (after);
                              val / test = labelled frames of the sample.mp4 val / test blocks (AP50, every person)
  name tag  name-tag detector no training (before: a random ranking, AP = share of positives) -> trained (after);
                              val / test = name-tag crops of the val / test blocks (AP over person crops)
  pipeline  full answer       with the stage-1 (before) or the stage-2 (after) person detector;
                              val / test blocks, recall = frames where the name-tagged staff member is found
                              within 30 px after the lock
Validation sets choose the epoch / thresholds; test sets were never used for training or any choice.

Outputs (outputs/analysis/model_report/):
  val_test.png / stage_metrics.csv   before / after on val and test, one panel per stage (P, R and more in the csv)
  training_curves.png                box / cls / dfl loss on the training and the validation set per epoch, val
                                     mAP50 per epoch; the dashed line marks the epoch that was kept
  person_det.csv                     COCO / stage 1 / stage 2 on the labelled sample.mp4 frames per split
  staff_coverage.csv                 share of the name-tagged staff member's frames with a person box, per phase
  tracking.csv                       recall / precision / centre error per split and phase for each pipeline run
Pipeline runs it reads: outputs/runs/<name>/{detections.npz, tag_scores.npz, staff_track_pred.csv}
(`python main.py run --person weights/X.pt --out-dir outputs/runs/<name>`; for coco only
`python main.py detect --model weights/yolo11n.pt --out outputs/runs/coco/detections.npz`).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis.evaluate_track import SEGMENTS, analyze  # noqa: E402
from src.common import DATA, LABELS, OUT, WEIGHTS, block_of, iou, load_dets, load_gt, match  # noqa: E402
from src.person_det.public_eval import MEAN  # noqa: E402

RES = OUT / "analysis" / "model_report"
RUNS = OUT / "runs"
STAGE1_CV = OUT / "cv" / "cv_960_unfrozen"  # the cross-validation run of the settings weights/person_base.pt was trained with
SPLITS = ("train", "val", "test")
BEFORE, AFTER, TRAIN_C, VAL_C = "#9dc8f7", "#1757ac", "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def ap50(scores, tps, n_gt):
    """all-point interpolated AP at IoU 0.5 from every prediction's (confidence, true-positive flag)"""
    o = np.argsort(-np.asarray(scores)); tp = np.asarray(tps, float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / max(1, n_gt), ctp / np.maximum(1, ctp + cfp)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def person_det(models, conf=0.25):
    from ultralytics import YOLO
    paths = {s: [l.strip() for l in open(DATA / "person_det" / f"{s}.txt") if l.strip()] for s in SPLITS}
    rows = []
    for name, w in models:
        m = YOLO(str(w))
        for s, ps in paths.items():
            sc, tps, n_gt, tp, fp = [], [], 0, 0, 0
            for p, r in zip(ps, m.predict(ps, imgsz=640, conf=0.01, iou=0.5, classes=[0], verbose=False)):
                h, w_ = r.orig_img.shape[:2]; gt = load_gt(p, w_, h)
                pr = np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]])
                pr = pr[np.argsort(-pr[:, 4])]
                t, _ = match(pr, gt, 0.5)
                sc += list(pr[:, 4]); tps += list(t); n_gt += len(gt)
                k = pr[:, 4] >= conf; tp += int(t[k].sum()); fp += int((~t[k]).sum())
            P, R = tp / max(1, tp + fp), tp / max(1, n_gt)
            rows.append(dict(model=name, split=s, frames=len(ps), people=n_gt, P=round(P, 3), R=round(R, 3),
                             F1=round(2 * P * R / max(1e-9, P + R), 3), AP50=round(ap50(sc, tps, n_gt), 3)))
    return pd.DataFrame(rows)


def phase_of(f):
    for a, b, txt in SEGMENTS:
        if a <= f <= b:
            return txt
    return None


def staff_coverage(names, conf=0.25):
    gt = pd.read_csv(LABELS / "staff_track.csv").set_index("frame")
    gt = gt[gt.x1.notna()]
    rows = []
    for name in names:
        D = load_dets(RUNS / name / "detections.npz")
        for f, g in gt.iterrows():
            d = D[f]; d = d[d[:, 4] >= conf]
            o = iou(d[:, :4], np.array([[g.x1, g.y1, g.x2, g.y2]], float))[:, 0] if len(d) else np.zeros(1)
            rows.append(dict(model=name, frame=f, split=block_of(f)[1], phase=phase_of(f), found=bool(o.max() >= 0.5)))
    E = pd.DataFrame(rows)
    by = lambda col: E.groupby(["model", col]).found.agg(found="sum", frames="size").reset_index().rename(columns={col: "group"})  # noqa: E731
    seated = E.phase.isin([SEGMENTS[0][2], SEGMENTS[-1][2]])  # seated at the rim, at the start and at the end
    ho = E[seated & E.split.isin(["val", "test"])].groupby("model").found.agg(found="sum", frames="size").reset_index()
    C = pd.concat([by("phase").assign(by="phase"), by("split").assign(by="split"),
                   ho.assign(group="seated, val + test blocks", by="held-out seated"),
                   E.groupby("model").found.agg(found="sum", frames="size").reset_index().assign(group="all", by="all")])
    C["rate"] = (C.found / C.frames).round(3)
    return C[["model", "by", "group", "found", "frames", "rate"]]


def tracking(names):
    rows = []
    for name in names:
        pred = RUNS / name / "staff_track_pred.csv"
        if not pred.exists():
            continue
        m = analyze(pred, out_dir=RUNS / name / "analysis")
        L = m["after_lock"]
        rows.append(dict(model=name, group="all after lock", lock_frame=L["lock_frame"], recall=L["recall"],
                         precision=L["precision"], err_median_px=L["err_median_px"], correct=L["correct"], gt_frames=L["gt_frames"],
                         tag_frames_on_path=m["tag_frames_on_path"]))
        for s, v in m["after_lock_by_split"].items():
            rows.append(dict(model=name, group=f"{s} blocks", lock_frame=L["lock_frame"], recall=v["recall"], precision=v["precision"],
                             err_median_px=v["err_median_px"], correct=v["correct"], gt_frames=v["gt_frames"]))
        for s in m["segments"]:
            if "recall" in s:
                rows.append(dict(model=name, group=s["phase"], lock_frame=L["lock_frame"], recall=s["recall"], precision=None,
                                 err_median_px=s["err_median_px"], correct=s["correct"], gt_frames=s["gt_frames"]))
    return pd.DataFrame(rows)


def train_args(w):
    """training settings stored in a weight file (input size, epochs, data, ...)"""
    import torch
    return torch.load(w, map_location="cpu", weights_only=False)["train_args"]


def stage1_args():
    return train_args(WEIGHTS / "person_base.pt")


def public_eval(models):
    """every model on the public test places (the stage-1 data): mAP per place and the mean over places
    (public_eval.py) -> one row per model and place. Each model runs at the input size it was trained at; COCO
    yolo11n, the stage-1 starting point, at the stage-1 size, so that the stage-1 before / after uses one size."""
    from src.person_det.public_eval import evaluate, images
    def size(w):
        a = train_args(w)
        return stage1_args()["imgsz"] if Path(a["data"]).name == "coco.yaml" else a["imgsz"]
    return pd.concat([evaluate(w, images("test"), imgsz=size(w)).assign(model=name, split="test", imgsz=size(w))
                      for name, w in models], ignore_index=True)


def stage1_cv(cv_dir):
    """cross-validation of the stage-1 settings (cv_base.py): mean over the training places of the out-of-fold
    scores, before training (epoch 0 = COCO) and at the epoch count of weights/person_base.pt"""
    P = pd.read_csv(Path(cv_dir) / "places.csv")
    m = P.groupby("epoch")[["mAP50", "P", "R"]].mean().round(3)
    e = int(stage1_args()["epochs"])
    return pd.DataFrame([dict(model="coco", split="val", place=MEAN, **m.loc[0]),
                         dict(model="stage1", split="val", place=MEAN, epoch=e, **m.loc[e])])


def tag_eval(weights=WEIGHTS / "name_tag_det.pt"):
    from src.name_tag.compare import metrics
    from src.name_tag.detector import TagDetector
    T = DATA / "name_tag"; idx = pd.read_csv(T / "index.csv"); idx = idx[idx.split.isin(["val", "test"])]
    s, _ = TagDetector(weights)([cv2.imread(str(T / r.split / r.cls / r.file)) for r in idx.itertuples()])
    v = (idx.split == "val").values
    thr = float(np.quantile(s[v & (idx.cls == "pos").values], 0.1))
    rows = []
    for split in ("val", "test"):
        m = (idx.split == split).values; d = idx[m]
        r = metrics(d, s[m], thr)
        rows.append(dict(split=split, crops=int(m.sum()), positives=int((d.cls == "pos").sum()), AP=r["AP"],
                         chance_AP=round(float((d.cls == "pos").mean()), 3), top1=r["top1"], recall_at_thr=r["recall_at_thr"],
                         staff_n_above_thr=r["staff_n_above_thr"], other_above_thr=r["other_above_thr"], thr=round(thr, 3)))
    return pd.DataFrame(rows)


def stage_table(pub, Pd, tag, T):
    rows = []
    for split in ("val", "test"):
        for state, model in (("before", "coco"), ("after", "stage1")):  # val = cross-validation over the training places
            r = pub[(pub.model == model) & (pub.split == split) & (pub.place == MEAN)].iloc[0]
            rows.append(dict(stage="1 person detector (public data)", state=state, model=model, split=split,
                             metric="mAP50, mean over places", value=r.mAP50, P=r.P, R=r.R))
        for state, model in (("before", "stage1"), ("after", "stage2")):
            r = Pd[(Pd.model == model) & (Pd.split == split)].iloc[0]
            rows.append(dict(stage="2 person detector (sample.mp4)", state=state, model=model, split=split, metric="AP50",
                             value=r.AP50, P=r.P, R=r.R))
        r = tag[tag.split == split].iloc[0]
        rows.append(dict(stage="name-tag detector", state="before", model="no training (random)", split=split, metric="AP",
                         value=r.chance_AP))
        rows.append(dict(stage="name-tag detector", state="after", model="name_tag_det", split=split, metric="AP", value=r.AP,
                         R=r.recall_at_thr))
        for state, model in (("before", "stage1"), ("after", "stage2")):
            q = T[(T.model == model) & (T.group == f"{split} blocks")]
            if len(q):
                q = q.iloc[0]
                rows.append(dict(stage="pipeline (name-tagged staff member found)", state=state, model=f"with {model}",
                                 split=split, metric="recall", value=q.recall, P=q.precision, R=q.recall))
    return pd.DataFrame(rows)


def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)


def plot_val_test(S):
    stages = list(dict.fromkeys(S.stage))
    fig, ax = plt.subplots(1, len(stages), figsize=(3.4 * len(stages), 4.2), sharey=True)
    for a, st in zip(ax, stages):
        d = S[S.stage == st]; x = np.arange(2)
        for k, (state, col) in enumerate((("before", BEFORE), ("after", AFTER))):
            q = d[d.state == state].set_index("split").reindex(["val", "test"])
            b = a.bar(x + (k - 0.5) * 0.38, q.value, width=0.36, color=col, label=f"{state}: {q.model.iloc[0]}")
            for bb, v in zip(b, q.value):
                a.text(bb.get_x() + bb.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=INK)
        a.set_xticks(x, ["validation set", "test set"], fontsize=9); a.set_ylim(0, 1.15); style(a)
        a.set_title(f"{st}\n{d.metric.iloc[0]}", fontsize=9, loc="left")
        a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    plt.tight_layout(); plt.savefig(RES / "val_test.png", dpi=150); plt.close(fig)


def training_curves(runs):
    """runs: (title, results.csv, cv epochs.csv or None). Rows: box / cls / dfl loss (train vs val), val mAP50; dashed =
    kept epoch. With a cv file (stage 1: fixed epoch count, no per-epoch validation) the last row is the
    cross-validation mAP50 per epoch (mean over the training places, band = min / max fold) and the last epoch is kept.
    A run whose results.csv is not on this machine (e.g. trained elsewhere) is left out."""
    for title, p, _ in runs:
        if not Path(p).exists():
            print(f"training curves: {p} not found, '{title.splitlines()[0]}' left out")
    runs = [r for r in runs if Path(r[1]).exists()]
    fig, ax = plt.subplots(4, len(runs), figsize=(4.2 * len(runs), 9), sharex="col", squeeze=False)
    for j, (title, p, cv) in enumerate(runs):
        r = pd.read_csv(p); r.columns = [c.strip() for c in r.columns]
        if cv is None:
            best = int(r.epoch[(0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]).idxmax()])
        else:
            best = int(r.epoch.max())
        for i, loss in enumerate(("box_loss", "cls_loss", "dfl_loss")):
            ax[i, j].plot(r.epoch, r[f"train/{loss}"], color=TRAIN_C, lw=2, label="training set")
            top = r[f"train/{loss}"].iloc[1:].max()
            if cv is None:
                ax[i, j].plot(r.epoch, r[f"val/{loss}"], color=VAL_C, lw=2, label="validation set")
                top = max(top, r[f"val/{loss}"].iloc[1:].max())
            ax[i, j].set_ylabel(loss.replace("_", " "), fontsize=8); ax[i, j].set_ylim(0, top * 1.15)
        if cv is None:
            ax[3, j].plot(r.epoch, r["metrics/mAP50(B)"], color=VAL_C, lw=2, marker="o", ms=3)
            ax[3, j].set_ylabel("val mAP50", fontsize=8)
            kept = f"kept: epoch {best} (dashed), val mAP50 {r['metrics/mAP50(B)'][r.epoch == best].iloc[0]:.2f}"
        else:
            E = pd.read_csv(cv); E = E[E.epoch >= 1]
            ax[3, j].fill_between(E.epoch, E.fold_min, E.fold_max, color=VAL_C, alpha=0.15, lw=0, label="min / max fold")
            ax[3, j].plot(E.epoch, E.mAP50_mean_over_places, color=VAL_C, lw=2, marker="o", ms=3, label="mean over places")
            ax[3, j].set_ylabel("cross-validation mAP50", fontsize=8); ax[3, j].legend(fontsize=7, frameon=False, loc="lower right")
            kept = (f"fixed: {best} epochs (dashed), CV mAP50 "
                    f"{E.mAP50_mean_over_places[E.epoch == best].iloc[0]:.2f}" if best in set(E.epoch) else f"fixed: {best} epochs")
        ax[3, j].set_xlabel("epoch", fontsize=8); ax[3, j].set_ylim(0, 1.05)
        ax[3, j].set_title(kept, fontsize=8, loc="left", color=INK)
        for i in range(4):
            ax[i, j].axvline(best, color=MUTED, lw=1, ls="--"); style(ax[i, j])
        ax[3, j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax[0, j].set_title(title, fontsize=10, loc="left")
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.005, "Loss y-ranges are set from epoch 2 on, so a very high epoch-1 value can run off the top.\n"
             "Training losses are measured on augmented (mosaic) images, validation losses on plain images.",
             fontsize=7, color=MUTED)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(RES / "training_curves.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[f"coco={WEIGHTS / 'yolo11n.pt'}", f"stage1={WEIGHTS / 'person_base.pt'}",
                                                     f"stage2={WEIGHTS / 'person_det.pt'}"])
    ap.add_argument("--reuse", action="store_true", help="reuse person_det.csv / public_eval.csv (skip detector evaluation)")
    ap.add_argument("--cv", default=str(STAGE1_CV), help="cross-validation run of the stage-1 settings (cv_base.py)")
    a = ap.parse_args(argv)
    RES.mkdir(parents=True, exist_ok=True)
    models = [tuple(s.split("=", 1)) for s in a.models if Path(s.split("=", 1)[1]).exists()]
    names = [m for m, _ in models]
    Pd = pd.read_csv(RES / "person_det.csv") if a.reuse else person_det(models); Pd.to_csv(RES / "person_det.csv", index=False)
    pub = pd.read_csv(RES / "public_eval.csv") if a.reuse else public_eval(models); pub.to_csv(RES / "public_eval.csv", index=False)
    pub = pd.concat([pub, stage1_cv(a.cv)], ignore_index=True)
    tag = tag_eval(); tag.to_csv(RES / "name_tag_eval.csv", index=False)
    C = staff_coverage([n for n in names if (RUNS / n / "detections.npz").exists()]); C.to_csv(RES / "staff_coverage.csv", index=False)
    T = tracking(names); T.to_csv(RES / "tracking.csv", index=False)
    S = stage_table(pub, Pd, tag, T); S.to_csv(RES / "stage_metrics.csv", index=False)
    plot_val_test(S)
    TR = OUT / "train"
    training_curves([("Stage 1 person detector\n(cross-validation over the public training places)", TR / "person_base/results.csv",
                      Path(a.cv) / "epochs.csv"),
                     ("Stage 2 person detector\n(val = sample.mp4 val blocks)", TR / "person_det/results.csv", None),
                     ("Name-tag detector\n(val = name-tag val crops)", TR / "tagdet_real/results.csv", None)])
    pd.set_option("display.width", 220)
    for t in (pub, Pd, tag, S):
        print(t.to_string(index=False), "\n")
    print("->", RES)


if __name__ == "__main__":
    main()
