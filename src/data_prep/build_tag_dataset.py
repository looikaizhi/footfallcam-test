"""Build the name-tag dataset -> data/name_tag/{train,val,test}/{pos,neg}/*.jpg + index.csv

Every crop is orientation-normalised (src.common.norm_crop: head up, chest below) at 192 px, which is about the
native resolution of a person here (box side x 1.15 = 80-140 px), so the 6-12 px tag is not shrunk.
Labels (data/labels/staff_track.csv + data/labels/tag_windows.json):
  pos      staff, frame inside a tag-visible window (white shirt or black jacket, tag on the chest seen)
  staff_n  staff, tag not visible (back turned, bent over, side-on, blurred); every 2nd frame
  other    every other person (candidate detections conf >= 0.4, IoU < 0.2 with the staff box); every 3rd frame.
           A candidate is kept only if the stage-2 person detector (person_det_dets.npz) also finds it (conf >= 0.25,
           IoU >= 0.5): stage 1 fires every few frames on the same laptops, wall poster and partition, about 15 % of
           the conf >= 0.4 candidates on the reviewed frames (person_boxes.json). Stage 2 was fine-tuned on those
           reviews; on the val + test reviewed frames it keeps 118 / 129 people and 3 / 22 non-people. A position
           blacklist does not work: people sit at the same desks in other frames.
Frames within 1 of a window edge, 'uncertain' windows and gap frames are skipped.
Split = the 2 s blocks of src.common.block_of (train / val / test).
index.csv: split, cls (pos / neg), kind (pos / staff_n / other), frame, box, outfit, file.
  python main.py prepare
"""
import csv
import json
import shutil

import cv2
import pandas as pd

from src.common import DATA, LABELS, VIDEO, block_of, iou, load_dets, norm_crop

OUT = DATA / "name_tag"
SIZE = 192
STAGE2 = LABELS / "candidates/person_det_dets.npz"  # weights/person_det.pt boxes, rewritten by `python main.py prepare`
W = json.load(open(LABELS / "tag_windows.json"))
TAG_WINDOWS, UNCERTAIN = [tuple(x) for x in W["visible"]], [tuple(x) for x in W["uncertain"]]


def tag_state(f):
    """1 tag visible, 0 not visible, None uncertain"""
    if any(a <= f <= b for a, b in UNCERTAIN):
        return None
    for a, b in TAG_WINDOWS:
        if a <= f <= b:
            return 1
        if a - 1 <= f <= b + 1:
            return None
    return 0


def main(argv=None):
    staff = pd.read_csv(LABELS / "staff_track.csv").set_index("frame")
    S = load_dets(LABELS / "candidates/base_dets.npz"); S2 = load_dets(STAGE2)
    for sub in ("train", "val", "test"):
        shutil.rmtree(OUT / sub, ignore_errors=True)  # crops of an earlier build must not survive
        for c in ("pos", "neg"):
            (OUT / sub / c).mkdir(parents=True)
    for p in OUT.glob("emb_*.npz"):  # embedding caches of src.name_tag.compare follow the old index
        p.unlink()
    cap = cv2.VideoCapture(str(VIDEO)); f = -1; rows = []
    while True:
        ok, img = cap.read(); f += 1
        if not ok:
            break
        role = block_of(f)[1]
        if role == "gap":
            continue
        d = S[f]; d = d[d[:, 4] >= 0.4]
        sb = None
        if f in staff.index and not pd.isna(staff.loc[f, "x1"]) and staff.loc[f, "source"] != "ambiguous":
            sb = staff.loc[f, ["x1", "y1", "x2", "y2"]].values.astype(float)
            t = tag_state(f)
            if t is not None and (t or f % 2 == 0):
                kind = "pos" if t else "staff_n"; name = f"{kind}_{f:05d}.jpg"; cls = "pos" if t else "neg"
                cv2.imwrite(str(OUT / role / cls / name), norm_crop(img, sb, size=SIZE))
                rows.append(dict(split=role, cls=cls, kind=kind, frame=f, x1=sb[0], y1=sb[1], x2=sb[2], y2=sb[3],
                                 outfit=staff.loc[f, "outfit"], file=name))
        if f % 3 == 0:
            if sb is not None and len(d):
                d = d[iou(d[:, :4], sb[None])[:, 0] < 0.2]
            e = S2[f]; e = e[e[:, 4] >= 0.25]
            d = d[iou(d[:, :4], e[:, :4]).max(1) >= 0.5] if len(d) and len(e) else d[:0]
            for k, b in enumerate(d):
                name = f"other_{f:05d}_{k:02d}.jpg"
                cv2.imwrite(str(OUT / role / "neg" / name), norm_crop(img, b, size=SIZE))
                rows.append(dict(split=role, cls="neg", kind="other", frame=f, x1=b[0], y1=b[1], x2=b[2], y2=b[3],
                                 outfit="", file=name))
    df = pd.DataFrame(rows).round({"x1": 1, "y1": 1, "x2": 1, "y2": 1})
    df.to_csv(OUT / "index.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(df.groupby(["split", "kind"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
