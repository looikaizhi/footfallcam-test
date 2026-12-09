"""Convert the public overhead-fisheye datasets CEPDOF and WEPDTOF to YOLO format (data/public).

Builds data/public/<name>/ (images, labels, manifest.csv), the data the stage-1 person detector
(weights/person_base.pt) is trained on; data_prep/build_public_dataset.py then makes the scene split.

Source format (per video, one COCO-like JSON):
  images:      [{id, file_name, width, height}, ...]
  annotations: [{image_id, bbox: [cx, cy, w, h, angle], person_id, ...}, ...]
  angle = clockwise rotation in degrees.
Label rule: the rotated box is replaced by the axis-aligned box of the ellipse inscribed in it
(Kalra et al., ICCV 2021), which stays tight around the person whatever the angle.

WEPDTOF ships ROI_maps/<video>.png: only people inside the ROI are annotated, so pixels outside it are painted
grey (114), otherwise un-annotated people would be learned as background.
Reads straight from the downloaded .zip (no full extraction) or from an extracted directory. Every --every-th frame is kept (at most
--max-per-video per video) and resized so the longest side is --max-size (labels are normalised, so they are unaffected).

LICENCE: CEPDOF = ODbL 1.0 (attribution + share-alike); WEPDTOF = non-commercial research use only
(CC BY 4.0 NC). Check before using a trained model in a commercial product.
  python main.py prepare-public --src CEPDOF.zip --name cepdof     (then the same for WEPDTOF)
"""
import argparse
import csv
import json
import math
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from src.common import DATA


def ellipse_hbb(cx, cy, w, h, deg):
    """Axis-aligned box of the ellipse inscribed in the rotated box -> (x1, y1, x2, y2)."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    hw = math.hypot(w / 2 * c, h / 2 * s)
    hh = math.hypot(w / 2 * s, h / 2 * c)
    return cx - hw, cy - hh, cx + hw, cy + hh


def corners(cx, cy, w, h, deg):
    """4 corners (tl, tr, br, bl) of a box rotated clockwise by deg (image coords, y down)."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    local = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return local @ np.array([[c, s], [-s, c]]) + [cx, cy]


class Source:
    """Uniform access to files in a zip or a directory."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None
        if self.zip:
            self.names = [n for n in self.zip.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        else:
            self.names = [str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file()]
        self.by_base = {}
        for n in self.names:
            p = PurePosixPath(n)
            self.by_base.setdefault(p.name, []).append(n)

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def jsons(self):
        return sorted(n for n in self.names if n.endswith(".json") and "annotation" in n.lower())

    def roi(self, video):
        """WEPDTOF: ROI_maps/<video>.png, white = annotated region. None if absent."""
        for c in self.by_base.get(f"{video}.png", []):
            if "ROI" in c:
                m = cv2.imdecode(np.frombuffer(self.read(c), np.uint8), cv2.IMREAD_GRAYSCALE)
                return m > 127
        return None

    def find_image(self, video, fname):
        cands = self.by_base.get(PurePosixPath(fname).name, [])
        for c in cands:  # prefer the file inside a folder named after the video
            if video in PurePosixPath(c).parts:
                return c
        return cands[0] if len(cands) == 1 else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="dataset .zip or extracted directory")
    ap.add_argument("--name", required=True, help="source tag, e.g. cepdof / wepdtof")
    ap.add_argument("--out", default=None, help="default data/public/<name>")
    ap.add_argument("--every", type=int, default=5, help="take every N-th annotated frame (neighbours are near-duplicates)")
    ap.add_argument("--max-per-video", type=int, default=300, help="cap per video (evenly thinned), keeps scenes balanced")
    ap.add_argument("--max-size", type=int, default=1024, help="resize longest side (0 = keep)")
    ap.add_argument("--check", type=int, default=4, help="write N visualisations to <out>/check/")
    args = ap.parse_args(argv)

    src = Source(args.src)
    out = Path(args.out or DATA / "public" / args.name)
    for sub in ("images", "labels", "check"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    jsons = src.jsons()
    print(f"{len(jsons)} annotation files in {args.src}")
    n_img = n_box = n_chk = 0
    with open(out / "manifest.csv", "w", newline="") as mf:
        wr = csv.writer(mf)
        wr.writerow(["image", "video", "frame", "n_boxes"])
        for js in jsons:
            video = PurePosixPath(js).stem
            data = json.loads(src.read(js))
            anns = {}
            for a in data.get("annotations", []):
                anns.setdefault(a["image_id"], []).append(a)
            imgs = sorted(data.get("images", []), key=lambda im: im["file_name"])
            idx = list(range(0, len(imgs), args.every))
            if args.max_per_video and len(idx) > args.max_per_video:
                idx = [idx[i] for i in np.linspace(0, len(idx) - 1, args.max_per_video).round().astype(int)]
            nv = 0
            roi = src.roi(video)  # people outside the ROI are NOT annotated -> grey them out
            for k in sorted(set(int(i) for i in idx)):
                im = imgs[k]
                name = src.find_image(video, im["file_name"])
                if name is None:
                    print(f"  missing image {video}/{im['file_name']}")
                    continue
                img = cv2.imdecode(np.frombuffer(src.read(name), np.uint8), cv2.IMREAD_COLOR)
                H, W = img.shape[:2]
                if roi is not None:
                    m = roi if roi.shape == (H, W) else cv2.resize(roi.astype(np.uint8), (W, H)) > 0
                    img[~m] = 114
                lines, polys = [], []
                for a in anns.get(im["id"], []):
                    cx, cy, w, h, deg = a["bbox"][:5]
                    p = corners(cx, cy, w, h, deg)
                    polys.append(p)
                    ex1, ey1, ex2, ey2 = ellipse_hbb(cx, cy, w, h, deg)
                    x1, y1 = np.clip([ex1, ey1], 0, [W, H])
                    x2, y2 = np.clip([ex2, ey2], 0, [W, H])
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                                 f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                if n_chk < args.check and polys and nv == 0:  # one check image per video (first few videos)
                    vis = img.copy()
                    for p, a in zip(polys, anns.get(im["id"], [])):
                        cv2.polylines(vis, [p.astype(np.int32)], True, (0, 255, 0), 4)
                        ex1, ey1, ex2, ey2 = ellipse_hbb(*a["bbox"][:5])
                        cv2.rectangle(vis, (int(ex1), int(ey1)), (int(ex2), int(ey2)), (255, 255, 0), 3)
                        cv2.line(vis, tuple(((p[0] + p[1]) / 2).astype(int)), tuple(p.mean(0).astype(int)), (0, 0, 255), 4)
                    cv2.imwrite(str(out / "check" / f"{args.name}_{video}.jpg"), cv2.resize(vis, (800, int(800 * H / W))))
                    n_chk += 1
                if args.max_size and max(H, W) > args.max_size:
                    s = args.max_size / max(H, W)
                    img = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
                stem = f"{args.name}_{video}_{PurePosixPath(im['file_name']).stem}"
                dst = out / "images" / f"{stem}.jpg"
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines))
                wr.writerow([str(dst.resolve()), f"{args.name}_{video}", k, len(lines)])
                n_img += 1; nv += 1
                n_box += len(lines)
            print(f"  {video}: {len(imgs)} annotated frames -> {nv} sampled, {W}x{H}, ROI={'yes' if roi is not None else 'no'}")
    print(f"{args.name}: {len(jsons)} videos, {n_img} images, {n_box} boxes -> {out}\n"
          f"check/: green = rotated annotation, cyan = ellipse-rule box, red line = rotated box 'up' direction")


if __name__ == "__main__":
    main()
