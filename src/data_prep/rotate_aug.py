"""Offline rotation augmentation for overhead fisheye frames with HBB labels.

A ceiling fisheye camera mounted at a different heading = the whole image rotated about the
optical centre. Ultralytics' own `degrees` rotates the 4 box corners and takes their envelope,
which inflates boxes up to 2x at 45 deg. Here each box is treated as its inscribed ellipse
(same convention as our ellipse labels): rotating an axis-aligned ellipse with semi-axes a, b
by t gives an exact bounding box with half-sizes
    hw = sqrt((a cos t)^2 + (b sin t)^2),  hh = sqrt((a sin t)^2 + (b cos t)^2)
so the label stays tight.

Usage: python -m src.data_prep.rotate_aug --list frames.txt --out DIR --k 3  (used by build_person_dataset)
  writes DIR/images/<stem>_<copy>_r<deg>.jpg and DIR/labels/<stem>_<copy>_r<deg>.txt and prints the image paths.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.common import load_gt


def rotate_sample(img, boxes, deg, centre=None, fill=114):
    """boxes: (N,4) xyxy pixels. Returns rotated image and boxes (centre kept inside the image)."""
    h, w = img.shape[:2]
    cx0, cy0 = centre if centre is not None else (w / 2, h / 2)
    M = cv2.getRotationMatrix2D((cx0, cy0), deg, 1.0)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(fill, fill, fill))
    if len(boxes) == 0:
        return out, boxes
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, np.ones(len(boxes))], 1)
    nc = c @ M.T
    a, b = (boxes[:, 2] - boxes[:, 0]) / 2, (boxes[:, 3] - boxes[:, 1]) / 2
    t = np.deg2rad(deg)
    hw = np.hypot(a * np.cos(t), b * np.sin(t))
    hh = np.hypot(a * np.sin(t), b * np.cos(t))
    nb = np.stack([nc[:, 0] - hw, nc[:, 1] - hh, nc[:, 0] + hw, nc[:, 1] + hh], 1)
    inside = (nc[:, 0] > 0) & (nc[:, 0] < w) & (nc[:, 1] > 0) & (nc[:, 1] < h)
    nb = np.clip(nb[inside], 0, [w, h, w, h])
    return out, nb


def augment(paths, out, k=3, seed=0):
    """k rotated copies of every image in `paths` (labels in the sibling labels/ dir) -> list of new image paths"""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    new = []
    for p in paths:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        boxes = load_gt(p, w, h)
        base = rng.uniform(0, 360)
        for i in range(k):  # spread the k angles around the circle
            deg = (base + i * 360 / k + rng.uniform(-30, 30)) % 360
            im2, b2 = rotate_sample(img, boxes, deg)
            stem = f"{Path(p).stem}_{i:02d}_r{int(deg):03d}"  # copy index: two angles can round to one degree
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), im2)
            (out / "labels" / f"{stem}.txt").write_text("\n".join(
                f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                for x1, y1, x2, y2 in b2))
            new.append(str((out / "images" / f"{stem}.jpg").resolve()))
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="txt with image paths (labels next to them in labels/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3, help="rotated copies per image")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    paths = [l.strip() for l in open(args.list) if l.strip()]
    print("\n".join(augment(paths, args.out, args.k, args.seed)))


if __name__ == "__main__":
    main()
