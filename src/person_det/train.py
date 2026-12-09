"""Stage 2: fine-tune the stage-1 person detector on sample.mp4 (the person detector used by the pipeline).

Start: weights/person_base.pt = stage 1 (YOLO11n trained on the public overhead-fisheye train places, train_base.py).
Data (data_prep/build_person_dataset.py -> data/person_det/data.yaml): the labelled frames of the sample.mp4
TRAIN blocks x (1 + 19 rotated copies, ellipse-exact boxes); val = labelled frames of the VAL blocks (the epoch
with the best val fitness is kept); the labelled TEST-block frames are only scored by `python main.py report`.
Writes weights/person_det.pt (--install); stage 1 (person_base.pt) is never overwritten.
Choices: degrees 0 (rotating axis-aligned boxes inflates them; rotation is done offline, exactly), flips on
(top-down view has no 'up'), AdamW lr 3e-4 with the backbone frozen (keeps the pretrained
features), 20 epochs, close mosaic for the last 3 epochs.
  python main.py train-person [--install]       (--install copies best.pt to weights/person_det.pt)
"""
import argparse
import shutil

from ultralytics import YOLO

from src.common import DATA, OUT, WEIGHTS, device


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA / "person_det/data.yaml"))
    ap.add_argument("--model", default=str(WEIGHTS / "person_base.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="default: first CUDA GPU if available, else cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.0003)
    ap.add_argument("--freeze", type=int, default=10, help="freeze the first N layers (10 = YOLO11 backbone)")
    ap.add_argument("--close-mosaic", type=int, default=3)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the training data (smoke test)")
    ap.add_argument("--name", default="person_det")
    ap.add_argument("--install", action="store_true", help="copy best.pt to weights/person_det.pt")
    a = ap.parse_args(argv)
    a.device = device(a.device)
    project = str((OUT / "train").resolve())
    YOLO(a.model).train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device, workers=a.workers,
        project=project, name=a.name, exist_ok=True, single_cls=True, fraction=a.fraction,
        degrees=0.0, flipud=0.5, fliplr=0.5, scale=0.3, translate=0.1, mosaic=1.0, close_mosaic=a.close_mosaic,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        optimizer="AdamW", lr0=a.lr0, freeze=a.freeze, warmup_epochs=1.0, cos_lr=True, patience=30, plots=True)
    best = OUT / "train" / a.name / "weights" / "best.pt"
    print("trained:", best)
    if a.install:
        shutil.copy2(best, WEIGHTS / "person_det.pt"); print("installed -> weights/person_det.pt")


if __name__ == "__main__":
    main()
