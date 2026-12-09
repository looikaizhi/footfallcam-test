"""Person detector on the public overhead-fisheye places: mAP per place and the mean over places.

Pooled over all boxes, a split's score is decided by its most crowded place (one shop can hold more than half of the
people of a split); the mean over places weighs every place equally, so it measures how well the detector carries
over to a new place. Every public number of the project (training, cross-validation, report) comes from here.
"""
import shutil
import tempfile

import pandas as pd
from ultralytics import YOLO

from src.common import DATA, device

INDEX = DATA / "person_base" / "index.csv"
MEAN = "mean over places"


def images(split=None, places=None):
    """rows of data/person_base/index.csv (image, place, boxes, split) for a split and / or a list of places"""
    d = pd.read_csv(INDEX)
    if split is not None:
        d = d[d.split == split]
    if places is not None:
        d = d[d.place.isin(places)]
    return d


def evaluate(weights, rows, imgsz=640, batch=16):
    """rows: index rows (image, place, boxes) -> one row per place + the mean over places
    (mAP50, mAP50-95, P, R; ultralytics val, person class only)"""
    m, tmp, out = YOLO(str(weights)), tempfile.mkdtemp(), []
    for place, g in rows.groupby("place"):
        open(f"{tmp}/{place}.txt", "w").write("\n".join(g.image) + "\n")
        open(f"{tmp}/{place}.yaml", "w").write(f"path: {tmp}\ntrain: {place}.txt\nval: {place}.txt\nnames:\n  0: person\n")
        r = m.val(data=f"{tmp}/{place}.yaml", imgsz=imgsz, batch=batch, workers=0, device=device(), classes=[0],
                  plots=False, verbose=False, project=tmp, name=place)
        out.append(dict(place=place, images=len(g), people=int(g.boxes.sum()), mAP50=float(r.box.map50),
                        mAP50_95=float(r.box.map), P=float(r.box.mp), R=float(r.box.mr)))
    shutil.rmtree(tmp, ignore_errors=True)
    df = pd.DataFrame(out)
    mean = dict(place=MEAN, images=int(df.images.sum()), people=int(df.people.sum()),
                **df[["mAP50", "mAP50_95", "P", "R"]].mean().to_dict())
    return pd.concat([df, pd.DataFrame([mean])], ignore_index=True).round(3)


def mean_of(table):
    """the 'mean over places' row of an evaluate() table as a dict"""
    return table[table.place == MEAN].iloc[0].to_dict()
