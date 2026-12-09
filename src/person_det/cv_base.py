"""4-fold cross-validation of the stage-1 settings over the public training places (sample.mp4 is never used).

The WEPDTOF training places are dealt into 4 folds (data_prep/split_public.py); CEPDOF is in training in every fold.
Fold k trains COCO yolo11n on CEPDOF + the other three folds with the given settings (train_base.fit), keeps a
checkpoint after every epoch, and scores each checkpoint on the places of fold k (mAP50 per place, public_eval.py).
So every training place is scored by models that never saw it, and per epoch
  mAP50 = mean over all training places (each scored by the model of its own fold)
          ; min / max over the folds show the spread.
The final stage-1 run keeps the LAST epoch of the same schedule, so the CV number that matters is the last epoch's;
the curve shows whether the schedule's length is right (still rising at the end -> longer; peaked early and fell ->
shorter, then cross-validate the shorter schedule: with cosine decay epoch e of a long run is not a run of e epochs).
Epoch 0 = COCO yolo11n before any training (same places, same input size).
Output outputs/cv/<name>/: places.csv (fold, epoch, place, metrics), epochs.csv (per epoch: mean over places, fold
means, min / max fold), fold<k>/ (ultralytics run). A fold whose places.csv rows exist is skipped (resumable).
  python main.py cv-person-base --name cv_960_unfrozen [--imgsz 960 --freeze 0 --lr0 0.001 --batch 8 --epochs 12]
"""
import argparse
import subprocess
import sys

import pandas as pd

from src.common import DATA, OUT, WEIGHTS
from src.person_det.public_eval import MEAN, evaluate, images
from src.person_det.train_base import add_settings, fit

CV = DATA / "person_base" / "cv"


def summarise(P):
    """places.csv rows -> per epoch: mean over places, each fold's mean, min / max of the fold means"""
    F = P.groupby(["epoch", "fold"]).mAP50.mean().unstack()
    E = pd.DataFrame(dict(mAP50_mean_over_places=P.groupby("epoch").mAP50.mean(),
                          mAP50_95_mean_over_places=P.groupby("epoch").mAP50_95.mean(),
                          fold_min=F.min(1), fold_max=F.max(1)))
    return E.join(F.add_prefix("fold")).round(3).reset_index()


def run_fold(a, k, out):
    """train fold k, score every epoch's checkpoint on its held-out places, append the rows to places.csv"""
    idx = images("train"); held = idx[idx.fold == k]
    rows = [evaluate(WEIGHTS / "yolo11n.pt", held, imgsz=a.imgsz).assign(epoch=0)]
    fit(a, CV / f"fold{k}" / "data.yaml", out, f"fold{k}", save_period=1)
    for e in range(a.epochs):
        ck = out / f"fold{k}" / "weights" / f"epoch{e}.pt"  # ultralytics counts epochs from 0
        rows.append(evaluate(ck, held, imgsz=a.imgsz).assign(epoch=e + 1))
        ck.unlink()
    R = pd.concat(rows, ignore_index=True)
    pf = out / "places.csv"
    P = pd.concat([pd.read_csv(pf) if pf.exists() else None, R[R.place != MEAN].assign(fold=k)], ignore_index=True)
    P.to_csv(pf, index=False)
    print(f"fold {k}: {sorted(held.place.unique())}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_settings(ap)
    ap.add_argument("--name", required=True, help="outputs/cv/<name>")
    ap.add_argument("--fold", type=int, default=None, help="run this fold only (in-process); default: every pending fold")
    argv = sys.argv[1:] if argv is None else list(argv)
    a = ap.parse_args(argv)
    out = (OUT / "cv" / a.name).resolve(); out.mkdir(parents=True, exist_ok=True)
    if a.fold is not None:
        return run_fold(a, a.fold, out)
    pf = out / "places.csv"
    for k in sorted(int(f) for f in images("train").fold.dropna().unique()):
        if pf.exists() and k in set(pd.read_csv(pf).fold):
            print(f"fold {k}: done, skipped"); continue
        # one process per fold: a long run of trainings and evaluations in one process keeps growing in memory
        subprocess.run([sys.executable, "-m", "src.person_det.cv_base", *argv, "--fold", str(k)], check=True)
    P = pd.read_csv(pf)
    E = summarise(P); E.to_csv(out / "epochs.csv", index=False)
    pd.set_option("display.width", 200)
    print(E.to_string(index=False))
    last, best = E.iloc[-1], E[E.epoch > 0].sort_values("mAP50_mean_over_places", ascending=False).iloc[0]
    print(f"last epoch {int(last.epoch)} (what the final run keeps): mAP50 mean over places "
          f"{last.mAP50_mean_over_places}; best epoch {int(best.epoch)}: {best.mAP50_mean_over_places} -> {out}")


if __name__ == "__main__":
    main()
