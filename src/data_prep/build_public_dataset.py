"""Stage-1 person dataset from the public overhead-fisheye data -> data/person_base/

Input: data/public/<source>/{images,labels,manifest.csv}, written by convert_public.py (CEPDOF and WEPDTOF, every 5th
annotated frame, at most 300 per video, ellipse-rule boxes).
The split is chosen by code, not by hand: split_public.py groups the videos into places, keeps CEPDOF (one room) in
training thinned to at most 40 % of the training images, picks the test places so that they have the same person-size
mix as train, and deals the WEPDTOF training places into cross-validation folds. It writes data/labels/public_split.json;
this script only applies it (CEPDOF frames that were thinned out get split "unused").
Writes
  train.txt, test.txt, data.yaml     final stage-1 training (train = every training place; the test places are only
                                     scored once at the end, so data.yaml points its val entry at test.txt)
  cv/fold<k>/{train,val}.txt + data.yaml   fold k: val = the places of fold k, train = CEPDOF + the other folds
  index.csv                          one row per image: source, video, image, boxes, place, split, fold
  python main.py prepare-public          (= split_public --write, then this script)
"""
import json
from pathlib import Path

import pandas as pd

from src.common import DATA, LABELS

PUB = DATA / "public"
OUT = DATA / "person_base"
SPLIT_FILE = LABELS / "public_split.json"


def load_manifests():
    rows = []
    for src in ("cepdof", "wepdtof"):
        m = pd.read_csv(PUB / src / "manifest.csv")
        for r in m.itertuples():
            img = PUB / src / "images" / r.image.replace("\\", "/").split("/")[-1]
            rows.append(dict(source=src, video=r.video[len(src) + 1:], image=str(img.resolve()), boxes=r.n_boxes))
    return pd.DataFrame(rows)


def write_set(d, train, val):
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.txt").write_text("\n".join(sorted(train)) + "\n")
    (d / "val.txt").write_text("\n".join(sorted(val)) + "\n")
    (d / "data.yaml").write_text(f"path: {d}\ntrain: train.txt\nval: val.txt\nnames:\n  0: person\n")


def main(argv=None):
    df = load_manifests()
    sp = json.load(open(SPLIT_FILE))
    cep = set(sp["cepdof_images"])
    df["place"] = df.video.map(sp["videos"])
    df["split"] = df.place.map(sp["places"])
    df.loc[(df.source == "cepdof") & ~df.image.map(lambda p: Path(p).name).isin(cep), "split"] = "unused"
    df["fold"] = df.place.map(sp["folds"]).astype("Int64")
    assert df.split.notna().all(), "video without a place in public_split.json: rerun split_public --write"
    OUT.mkdir(parents=True, exist_ok=True)
    for s in ("train", "test"):
        (OUT / f"{s}.txt").write_text("\n".join(sorted(df[df.split == s].image)) + "\n")
    (OUT / "val.txt").unlink(missing_ok=True)
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: train.txt\nval: test.txt\nnames:\n  0: person\n")
    tr = df[df.split == "train"]
    fold = tr.fold.fillna(-1).astype(int)  # -1 = CEPDOF: in training in every fold
    for k in sorted(set(fold) - {-1}):
        write_set(OUT / "cv" / f"fold{k}", tr[fold != k].image.tolist(), tr[fold == k].image.tolist())
    df.to_csv(OUT / "index.csv", index=False)
    t = df.groupby("split").agg(images=("image", "size"), boxes=("boxes", "sum"), places=("place", "nunique"))
    print(t.to_string())
    print(df[df.split != "unused"].groupby(["split", "fold", "place"], dropna=False).size().to_string())


if __name__ == "__main__":
    main()
