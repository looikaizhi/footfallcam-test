"""Name-tag detector: YOLO11n trained to find the tag (one class) on the chest of an orientation-normalised person crop.

Input of the detector = the chest region (common.CHEST_ROI, 154 x 106 px) of the 192 px person crop
(src.common.norm_crop(img, box, size=192)), so the 6-20 px tag keeps its native resolution and inference stays at
about 1 ms per person. A person's tag score = the highest tag-box confidence on his chest (0 if none).

Training data (data/name_tag/yolo/<name>/, built here):
  real      training-split positives with a verified tag box (data/labels/tag_boxes.json); --real-n keeps only N of
            them (spread over time) for the few-shot learning curve, each written round(all / N) times so the
            positive : negative ratio stays that of the full set (10 positives against all negatives alone teach
            the detector to fire on nothing)
  negatives training-split staff-without-tag + every other person, as background images (empty label files).
            A random subset of the other people made the detector depend on the draw: two subsets of nearly the
            same pool gave test AP 0.996 and 0.909, and the val split (19 positives, AP 1.0 for both) cannot tell.
  val       the val split (real crops only), used for early stopping / model choice
  python main.py train-tag [--name tagdet_real] [--real-n 10] [--epochs 12] [--install]
No horizontal flips: the crop is orientation-normalised and the tag is always on the same side of the chest.
"""
import argparse
import json
import shutil

import cv2
import numpy as np
import pandas as pd

from src.common import CHEST_ROI, DATA, LABELS, OUT, WEIGHTS
from src.common import device as pick_device

TAG = DATA / "name_tag"


class TagDetector:
    def __init__(self, weights, imgsz=224, device=None):
        from ultralytics import YOLO
        self.m, self.imgsz, self.device = YOLO(str(weights)), imgsz, pick_device(device)

    def __call__(self, crops192, batch=64):
        """tag score + best tag box (in chest-crop coords) for a list of 192 px person crops"""
        y0, y1, x0, x1 = CHEST_ROI
        S, B = [], []
        for i in range(0, len(crops192), batch):
            ims = [c[y0:y1, x0:x1] for c in crops192[i:i + batch]]
            for r in self.m.predict(ims, imgsz=self.imgsz, conf=0.001, iou=0.5, device=self.device, verbose=False):
                if len(r.boxes):
                    k = int(r.boxes.conf.argmax()); S.append(float(r.boxes.conf[k])); B.append(r.boxes.xyxy[k].tolist())
                else:
                    S.append(0.0); B.append(None)
        return np.array(S), B


def chest_label(box):
    y0, y1, x0, x1 = CHEST_ROI; W, H = x1 - x0, y1 - y0
    bx1, by1, bx2, by2 = np.clip([box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0], 0, [W, H, W, H])
    return f"0 {(bx1 + bx2) / 2 / W:.6f} {(by1 + by2) / 2 / H:.6f} {(bx2 - bx1) / W:.6f} {(by2 - by1) / H:.6f}\n"


def build(name, real_n=None):
    idx = pd.read_csv(TAG / "index.csv"); tb = json.load(open(LABELS / "tag_boxes.json"))["frames"]
    root = TAG / "yolo" / name
    if root.exists():
        shutil.rmtree(root)
    y0, y1, x0, x1 = CHEST_ROI
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True); (root / split / "labels").mkdir(parents=True)
        d = idx[idx.split == split]
        pos = d[d.cls == "pos"]; pos = pos[[tb.get(str(f), {}).get("box") is not None for f in pos.frame]]
        neg = d[d.cls == "neg"]
        rep = 1
        if split == "train" and real_n is not None and real_n < len(pos):
            rep = max(1, round(len(pos) / real_n)) if real_n else 1
            pos = pos.sort_values("frame").iloc[np.linspace(0, len(pos) - 1, real_n).round().astype(int)] if real_n else pos.iloc[:0]
        files = []
        for r in pd.concat([pos, neg]).itertuples():
            im = cv2.imread(str(TAG / split / r.cls / r.file))[y0:y1, x0:x1]
            label = chest_label(tb[str(r.frame)]["box"]) if r.cls == "pos" else ""
            for k in range(rep if r.cls == "pos" else 1):
                stem = r.file[:-4] + (f"_x{k}" if rep > 1 and r.cls == "pos" else "")
                cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), im)
                (root / split / "labels" / f"{stem}.txt").write_text(label)
                files.append(str((root / split / "images" / f"{stem}.jpg").resolve()))
        (root / f"{split}.txt").write_text("\n".join(files) + "\n")
        print(f"{name} {split}: {len(pos)} positives" + (f" x {rep}" if rep > 1 else "") + f", {len(neg)} negatives")
    (root / "data.yaml").write_text(f"path: {root}\ntrain: train.txt\nval: val.txt\nnames:\n  0: name_tag\n")
    return root / "data.yaml"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="tagdet_real")
    ap.add_argument("--real-n", type=int, default=None, help="keep N real training positives (default all)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--install", action="store_true", help="copy best.pt to weights/name_tag_det.pt")
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    data = build(a.name, a.real_n)
    YOLO(str(WEIGHTS / "yolo11n.pt")).train(data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=pick_device(), workers=a.workers,
                             project=str((OUT / "train").resolve()), name=a.name, exist_ok=True, single_cls=True,
                             degrees=10, flipud=0.0, fliplr=0.0, scale=0.25, translate=0.1, mosaic=0.5, close_mosaic=5,
                             hsv_h=0.01, hsv_s=0.4, hsv_v=0.4, optimizer="AdamW", lr0=0.001, cos_lr=True,
                             warmup_epochs=1.0, patience=100, plots=False)
    best = OUT / "train" / a.name / "weights" / "best.pt"
    print("trained:", best)
    if a.install:
        shutil.copy2(best, WEIGHTS / "name_tag_det.pt"); print("installed -> weights/name_tag_det.pt")


if __name__ == "__main__":
    main()
