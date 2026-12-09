"""Run the person detector over every frame of a video and store all boxes (conf >= 0.05) for the later stages.
  python main.py run   (or: python -m src.person_det.detect --video data/sample.mp4 --out outputs/detections.npz)
Output npz: dets (N,5) x1 y1 x2 y2 conf, splits (frame boundaries for np.split).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.common import OUT, VIDEO, WEIGHTS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="default weights/person_det.pt (stage 2), else person_base.pt (stage 1)")
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", default=str(OUT / "detections.npz"))
    a = ap.parse_args(argv)
    a.model = a.model or str(WEIGHTS / ("person_det.pt" if (WEIGHTS / "person_det.pt").exists() else "person_base.pt"))
    model = YOLO(a.model, task="detect")
    cap = cv2.VideoCapture(a.video); dets, tt = [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        r = model.predict(img, classes=[0], conf=a.conf, imgsz=a.imgsz, iou=0.5, verbose=False)[0]
        tt.append(time.perf_counter() - t)
        dets.append(np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]]).astype(np.float32))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, dets=np.concatenate(dets), splits=np.cumsum([len(d) for d in dets])[:-1])
    print(f"{len(dets)} frames, {np.mean([len(d) for d in dets]):.1f} boxes/frame, "
          f"{1000 * np.median(tt[5:]):.1f} ms/frame median ({model.predictor.device}, imgsz {a.imgsz}) -> {a.out}")


if __name__ == "__main__":
    main()
