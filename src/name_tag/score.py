"""Name-tag score (+ whole-person appearance embedding) for every detection of a video: input of the tracker.

For each detection with conf >= --conf: orientation-normalised 192 px crop (common.norm_crop) -> chest region ->
YOLO name-tag detector (weights/name_tag_det.pt, name_tag/detector.py). Stored per detection:
  s       tag score = confidence of the best tag box on the chest (0 if none)
  tagbox  that box in 192 px crop coordinates (NaN if none), drawn by the 4-panel video
  app     whole-person yolo11n-cls embedding of the same crop (the tracker learns the locked person's look from it)
The tag detector is trained on the TRAIN blocks of sample.mp4 only, so its scores on val / test blocks are held out.
  python main.py score --dets outputs/detections.npz --out outputs/tag_scores.npz
"""
import argparse
import time

import cv2
import numpy as np

from src.common import CHEST_ROI, OUT, VIDEO, WEIGHTS, load_dets, norm_crop
from src.name_tag.detector import TagDetector

SIZE = 192


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--dets", default=str(OUT / "detections.npz"))
    ap.add_argument("--weights", default=str(WEIGHTS / "name_tag_det.pt"))
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--out", default=str(OUT / "tag_scores.npz"))
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    D = load_dets(a.dets)
    tag, app = TagDetector(a.weights), YOLO(str(WEIGHTS / "yolo11n-cls.pt"))
    cap = cv2.VideoCapture(a.video); f = -1
    rows, crops, S, BX, A, t = [], [], [], [], [], dict(tag=0.0, app=0.0)

    def flush():
        nonlocal crops
        if crops:
            t0 = time.perf_counter(); s, b = tag(crops); t1 = time.perf_counter()
            X = np.vstack([e.cpu().numpy() for e in app.embed(crops, imgsz=224, verbose=False)])
            t["tag"] += t1 - t0; t["app"] += time.perf_counter() - t1
            S.extend(s); BX.extend(b); A.append(X / np.linalg.norm(X, axis=1, keepdims=True))
        crops = []

    while True:
        ok, img = cap.read(); f += 1
        if not ok or f >= len(D):
            break
        for k, b in enumerate(D[f]):
            if b[4] >= a.conf:
                rows.append((f, k, *b[:5])); crops.append(norm_crop(img, b, size=SIZE))
        if len(crops) >= 64:
            flush()
    flush()
    R = np.array(rows)
    y0, x0 = CHEST_ROI[0], CHEST_ROI[2]
    tb = np.array([[np.nan] * 4 if b is None else [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0] for b in BX])
    np.savez(a.out, frame=R[:, 0].astype(int), det=R[:, 1].astype(int), box=R[:, 2:6], conf=R[:, 6],
             s=np.array(S), tagbox=tb, app=np.vstack(A).astype(np.float16))
    n = len(R)
    print(f"{n} detections, tag detector {1000 * t['tag'] / n:.2f} ms + appearance {1000 * t['app'] / n:.2f} ms "
          f"per detection (device {tag.device}) -> {a.out}")


if __name__ == "__main__":
    main()
