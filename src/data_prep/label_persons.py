"""Person boxes on sample.mp4 for detector training / testing -> data/labels/person_boxes.json

35 labelled frames; each frame's train / val / test role comes from its 2 s block (src.common.block_of), not from
this file. Labels were chosen by eye from detector candidates (data/labels/candidates: base_dets.npz conf >= 0.05 +
yolo11x_dets.npz conf >= 0.1), missing people restored from the candidates, posters / empty chairs / duplicate boxes
left out.
File format: {frame: {"boxes": [[x1, y1, x2, y2], ...]}}
  python main.py label-persons sheet 37          # 2x review image: labelled boxes green, other candidates grey +
                                                 #   index; unlabelled frame: proposal
  python main.py label-persons propose 37        # JSON entry proposed for an unlabelled frame
"""
import argparse
import json

import cv2
import numpy as np

from src.common import LABELS, OUT, iou, read_frames

FILE = LABELS / "person_boxes.json"


def candidates(f, _c={}):
    if not _c:
        s = np.load(LABELS / "candidates/base_dets.npz"); t = np.load(LABELS / "candidates/yolo11x_dets.npz")
        _c["S"] = np.split(s["dets"], s["splits"]); _c["T"] = np.split(t["dets"], t["splits"])
    a, b = _c["S"][f], _c["T"][f]
    a = a[a[:, 4] >= 0.05]; b = b[b[:, 4] >= 0.1]
    if len(a) and len(b):
        b = b[iou(b[:, :4], a[:, :4]).max(1) < 0.7]
    c = np.vstack([a[:, :5], b[:, :5]])
    return c[np.argsort(-c[:, 4])]


def load():
    return {int(k): v for k, v in json.load(open(FILE)).items()} if FILE.exists() else {}


def propose(f, lab):
    """candidates with conf >= 0.4 + the best match of every box of the nearest labelled frame (boxes with no
    matching candidate are carried over as they are)"""
    c = candidates(f); keep = [c[i, :4] for i in np.where(c[:, 4] >= 0.4)[0]]
    if lab:
        g = min(lab, key=lambda x: abs(x - f)); pb = np.array(lab[g]["boxes"]).reshape(-1, 4)
        m = iou(c[:, :4], pb) if len(c) else np.zeros((0, len(pb)))
        for j in range(len(pb)):
            i = int(m[:, j].argmax()) if len(c) else -1
            cand = c[i, :4] if i >= 0 and m[i, j] >= 0.5 else pb[j]
            if not keep or iou(np.array(keep), cand[None]).max() < 0.7:
                keep.append(cand)
    return np.array(keep).reshape(-1, 4)


def sheet(f, lab):
    c = candidates(f)
    boxes = np.array(lab[f]["boxes"]).reshape(-1, 4) if f in lab else propose(f, lab)
    img = cv2.resize(read_frames([f])[f], None, fx=2, fy=2)
    for i, b in enumerate(c):
        x1, y1, x2, y2 = (b[:4] * 2).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(img, str(i), (x1 + 3, y2 - 4), 0, 0.5, (200, 200, 200), 1)
    for b in boxes:
        x1, y1, x2, y2 = (b * 2).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x in range(0, 1920, 160):
        cv2.putText(img, str(x // 2), (x, 1430), 0, 0.6, (0, 0, 255), 2)
    for y in range(0, 1440, 160):
        cv2.putText(img, str(y // 2), (2, y + 20), 0, 0.6, (0, 0, 255), 2)
    cv2.putText(img, f"frame {f} {'LABELLED' if f in lab else 'proposal'} {len(boxes)} people", (700, 40), 0, 1.1, (0, 0, 255), 3)
    p = OUT / "labels" / f"persons_{f:04d}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img); print(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheet", "propose"])
    ap.add_argument("frame", type=int)
    a = ap.parse_args(argv)
    lab = load()
    if a.cmd == "sheet":
        sheet(a.frame, lab)
    else:
        print(json.dumps({str(a.frame): dict(boxes=propose(a.frame, lab).round(1).tolist())}))


if __name__ == "__main__":
    main()
