"""Build the sample.mp4 person dataset (stage 2 fine-tuning data and the held-out check) -> data/person_det/

  train/ val/ test/  the 35 labelled frames of sample.mp4 (data/labels/person_boxes.json), split by the 2 s block
                     of each frame (data/labels/split.json, common.block_of; no labelled frame falls in a gap)
  train_rot/         19 rotated copies of every train frame (about the optical centre, ellipse-exact boxes,
                     rotate_aug.py): the camera sees people at every heading, a few frames do not
  lists              train.txt / val.txt / test.txt, all.txt (all 35 frames: none is seen by the stage-1 model),
                     train_aug.txt = train + train_rot
  data.yaml          train = train_aug.txt, val = val.txt, test = test.txt
  python main.py prepare
"""
import json
import shutil

import cv2

from src.common import DATA, LABELS, block_of, read_frames
from src.data_prep.rotate_aug import augment

OUT = DATA / "person_det"
K, SEED = 19, 1


def main(argv=None):
    lab = json.load(open(LABELS / "person_boxes.json"))
    frames = sorted(int(f) for f in lab)
    F = read_frames(frames)
    lists = {r: [] for r in ("train", "val", "test")}
    for f in frames:
        role = block_of(f)[1]
        if role not in lists:
            continue
        (OUT / role / "images").mkdir(parents=True, exist_ok=True); (OUT / role / "labels").mkdir(parents=True, exist_ok=True)
        stem = f"sample_{f:06d}"; h, w = F[f].shape[:2]
        p = OUT / role / "images" / f"{stem}.jpg"
        cv2.imwrite(str(p), F[f]); lists[role].append(str(p.resolve()))
        (OUT / role / "labels" / f"{stem}.txt").write_text("\n".join(
            f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            for x1, y1, x2, y2 in lab[str(f)]["boxes"]))
    for role, l in lists.items():
        (OUT / f"{role}.txt").write_text("\n".join(l) + "\n")
    (OUT / "all.txt").write_text("\n".join(sorted(sum(lists.values(), []))) + "\n")
    shutil.rmtree(OUT / "train_rot", ignore_errors=True)  # copies of an earlier build must not survive
    rot = augment(lists["train"], OUT / "train_rot", K, SEED)
    (OUT / "train_aug.txt").write_text("\n".join(lists["train"] + rot) + "\n")
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: train_aug.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: person\n")
    print(f"person_det: train {len(lists['train'])} (+{len(set(rot))} rotated), val {len(lists['val'])}, "
          f"test {len(lists['test'])} -> {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
