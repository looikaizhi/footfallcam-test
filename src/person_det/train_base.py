"""Stage 1: person detector (YOLO11n, single class) trained on the public overhead-fisheye data only.

Start: COCO-pretrained yolo11n.pt. Data: data/person_base/train.txt = every public training place (CEPDOF thinned +
the WEPDTOF training places; data_prep/split_public.py + build_public_dataset.py). sample.mp4 is never used.
The model is trained for a FIXED number of epochs and the last epoch is kept: no epoch is chosen on held-out data. The
settings and the epoch count are chosen by 4-fold cross-validation over the training places (cv_base.py). The test
places are scored once at the end: mAP50 per place and the mean over places (public_eval.py).
Fixed choices: degrees 0 (rotating axis-aligned boxes inflates them), up-down and left-right flips (a top-down view
has no 'up'), AdamW with cosine decay, mosaic off for the last 3 epochs.
  python main.py train-person-base [--install] [--resume [--workers 0]]     (--install copies last.pt to weights/person_base.pt)
"""
import argparse
import json
import shutil

from ultralytics import YOLO

from src.common import DATA, OUT, WEIGHTS, device
from src.person_det.public_eval import MEAN, evaluate, images, mean_of


def add_settings(ap):
    """the training settings shared by the final run and the cross-validation (cv_base.py)"""
    ap.add_argument("--model", default=str(WEIGHTS / "yolo11n.pt"), help="COCO-pretrained YOLO11n")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (10 = YOLO11 backbone)")
    ap.add_argument("--batch", type=int, default=8, help="8 fits 960 px in 4 GB of GPU memory (the loss is still "
                    "accumulated over 64 images per optimiser step)")
    ap.add_argument("--workers", type=int, default=2, help="data-loader processes (each needs ~1 GB of RAM on Windows)")
    ap.add_argument("--device", default=None, help="default: first CUDA GPU if available, else cpu")


def fit(a, data, project, name, **extra):
    """train COCO yolo11n with settings a on data (yaml) for a.epochs; no per-epoch validation (val=False: ultralytics
    only scores the final epoch on the yaml's val entry)"""
    return YOLO(a.model).train(
        data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=device(a.device), workers=a.workers,
        project=str(project), name=name, exist_ok=True, single_cls=True, val=False,
        degrees=0.0, flipud=0.5, fliplr=0.5, scale=0.3, translate=0.1, mosaic=1.0, close_mosaic=3,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        optimizer="AdamW", lr0=a.lr0, freeze=a.freeze, warmup_epochs=1.0, cos_lr=True, plots=True, **extra)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_settings(ap)
    ap.add_argument("--name", default="person_base")
    ap.add_argument("--install", action="store_true", help="copy last.pt to weights/person_base.pt")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from its last.pt")
    a = ap.parse_args(argv)
    project = (OUT / "train").resolve()
    last = project / a.name / "weights" / "last.pt"
    if a.resume:
        YOLO(str(last)).train(resume=True, workers=a.workers)  # fewer workers when a run died for lack of memory
    else:
        fit(a, DATA / "person_base/data.yaml", project, a.name)
    imgsz = YOLO(str(last)).ckpt["train_args"]["imgsz"]  # the run's own size (also after --resume)
    t = evaluate(last, images("test"), imgsz=imgsz, batch=a.batch)
    (OUT / "person_det").mkdir(parents=True, exist_ok=True)
    json.dump(dict(mean_over_places=mean_of(t), per_place=t[t.place != MEAN].to_dict("records")),
              open(OUT / "person_det" / "base_public_test.json", "w"), indent=1)
    print(t.to_string(index=False)); print("final:", last)
    if a.install:
        WEIGHTS.mkdir(exist_ok=True); shutil.copy2(last, WEIGHTS / "person_base.pt"); print("installed -> weights/person_base.pt")


if __name__ == "__main__":
    main()
