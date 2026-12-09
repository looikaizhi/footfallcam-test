"""Staff ground-truth trajectory (semi-automatic, every pin reviewed by eye) -> data/labels/staff_track.csv

Boxes always come from detector candidates (data/labels/candidates: base_dets.npz = weights/person_base.pt,
conf >= 0.05; yolo11x_dets.npz = COCO YOLO11x on 4 rotated copies of each frame, conf >= 0.1; near-duplicates
removed), never drawn by hand except frames with no candidate.
  overrides  data/labels/staff_overrides.json  {frame: {"near": [x, y]} | {"cand": k} | {"box": [x1,y1,x2,y2]}
                                                 | {"occluded": true}, "outfit": "white" | "black"}
  propose    between two consecutive pins a greedy chain (constant-velocity guess + size + colour) runs forward
             from the first and backward from the second; it is trusted only if it lands on the other pin
             (forward-backward consistency); disagreements are kept as 'ambiguous'.
  output     frame,x1,y1,x2,y2,cx,cy,source,tag_visible,outfit   source = reviewed (pinned) | chained |
             ambiguous (chains disagree, excluded from xy error) | occluded | manual
Usage:
  python -m src.data_prep.label_staff sheets 0 1340 5               # review images with candidates
  python -m src.data_prep.label_staff export [--install]                    # write the track (--install: GT)
  python -m src.data_prep.label_staff check 0 650 10                        # spot-check sheet of the GT
Note: proposing caches the HSV image of every frame (~2.8 GB RAM).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common import LABELS, OUT, VIDEO, iou, read_frames

ANCHORS = {100: (105, 420), 330: (105, 495), 365: (555, 200), 450: (527, 149), 555: (555, 105), 630: (480, 570)}


def load_candidates():
    s = np.load(LABELS / "candidates/base_dets.npz"); S = np.split(s["dets"], s["splits"])
    t = np.load(LABELS / "candidates/yolo11x_dets.npz"); T = np.split(t["dets"], t["splits"])
    C = []
    for a, b in zip(S, T):
        a = a[a[:, 4] >= 0.05]; b = b[b[:, 4] >= 0.1]
        if len(a) and len(b):  # drop YOLO11x boxes that duplicate a base box
            b = b[iou(b[:, :4], a[:, :4]).max(1) < 0.7]
        c = np.vstack([a, b])
        C.append(c[np.argsort(-c[:, 4])])
    return C


def load_overrides():
    p = LABELS / "staff_overrides.json"
    return {int(k): v for k, v in json.load(open(p)).items()} if p.exists() else {}


_HSV = {}


def _hist(f, b):
    """Colour descriptor of the inner half of a box (torso), HSV 8x4x4, L1-normalised."""
    if not _HSV:
        cap = cv2.VideoCapture(str(VIDEO)); i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            _HSV[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV); i += 1
    x1, y1, x2, y2 = np.array(b[:4]).astype(int); w, h = x2 - x1, y2 - y1
    c = _HSV[f][max(0, y1 + h // 4):max(1, y2 - h // 4), max(0, x1 + w // 4):max(1, x2 - w // 4)]
    hst = cv2.calcHist([c], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return hst / max(hst.sum(), 1)


def propose(C, overrides, anchors=ANCHORS, gate=70):
    """Per-frame box (or None). Overrides and anchors pin the chain. Between two pins a greedy chain
    (constant-velocity prediction + size + colour) runs forward from the first and backward from the
    second; a chain is trusted only if it ends on the other pin (forward-backward consistency).
    If neither or both arrive and they disagree, both are kept and the frames show as CONFLICT."""
    n = len(C)
    pins = {}
    for f, v in overrides.items():
        if "cand" in v:
            pins[f] = C[f][v["cand"], :4]
        elif "box" in v:
            pins[f] = np.array(v["box"], float)
        elif "near" in v:  # candidate whose centre is closest to the given point
            c = C[f]; d = np.hypot((c[:, 0] + c[:, 2]) / 2 - v["near"][0], (c[:, 1] + c[:, 3]) / 2 - v["near"][1])
            pins[f] = c[d.argmin(), :4]
        elif v.get("occluded"):
            pins[f] = None
    for f, (x, y) in anchors.items():
        if f not in pins and len(C[f]):
            c = C[f]; d = np.hypot((c[:, 0] + c[:, 2]) / 2 - x, (c[:, 1] + c[:, 3]) / 2 - y)
            pins[f] = c[d.argmin(), :4]
    out = {}

    def run(start, step):
        """Greedy chain from a pin until the next pin (exclusive). Returns {frame: box} and the last box."""
        chain = {}
        box = pins[start]; vel = np.zeros(2); miss = 0; f = start + step
        tmpl = _hist(start, box)
        while 0 <= f < n:
            if f in pins:
                break
            if box is None:
                return chain, None
            c = np.array(box[:2] + box[2:]) / 2 + vel * (miss + 1)
            cand = C[f]
            if len(cand):
                cc = np.stack([(cand[:, 0] + cand[:, 2]) / 2, (cand[:, 1] + cand[:, 3]) / 2], 1)
                d = np.hypot(*(cc - c).T)
                size = np.hypot(box[2] - box[0], box[3] - box[1])
                score = d / (gate + 20 * miss) + 0.5 * np.abs(np.log(np.hypot(cand[:, 2] - cand[:, 0], cand[:, 3] - cand[:, 1]) / size))
                near = np.where(d < gate + 20 * miss)[0]
                for j in near:  # appearance: 1 - histogram intersection with a slowly updated template
                    score[j] += 1.5 * (1 - np.minimum(_hist(f, cand[j]), tmpl).sum())
                k = near[score[near].argmin()] if len(near) else score.argmin()
                if d[k] < gate + 20 * miss:
                    nb = cand[k, :4]
                    nc = (nb[:2] + nb[2:]) / 2
                    vel = 0.6 * vel + 0.4 * (nc - (np.array(box[:2] + box[2:]) / 2)) / (miss + 1)
                    box = nb; miss = 0; chain[f] = nb
                    tmpl = 0.9 * tmpl + 0.1 * _hist(f, nb)
                    f += step
                    continue
            miss += 1
            if miss > 12:
                return chain, None
            f += step
        return chain, box

    def reaches(end, pin):  # chain end lands on the other pin
        if end is None or pin is None:
            return False
        return np.hypot(*((end[:2] + end[2:]) / 2 - (pin[:2] + pin[2:]) / 2)) < 60

    ps = sorted(pins)
    for p in ps:
        if pins[p] is not None:
            out.setdefault(p, []).append(pins[p])
    for a, b in zip(ps, ps[1:]):
        fw, fend = run(a, 1) if pins[a] is not None else ({}, None)
        bw, bend = run(b, -1) if pins[b] is not None else ({}, None)
        okf, okb = reaches(fend, pins[b]), reaches(bend, pins[a])
        if okf and not okb:
            use = [fw]
        elif okb and not okf:
            use = [bw]
        else:  # both or neither consistent: keep both, agreement shows as one box, disagreement as a conflict
            use = [fw, bw]
        for ch in use:
            for f, nb in ch.items():
                out.setdefault(f, []).append(nb)
    if ps and pins[ps[0]] is not None:
        for f, nb in run(ps[0], -1)[0].items():
            out.setdefault(f, []).append(nb)
    if ps and pins[ps[-1]] is not None:
        for f, nb in run(ps[-1], 1)[0].items():
            out.setdefault(f, []).append(nb)
    # where forward and backward chains disagree keep both -> flagged for review
    return out, pins


def sheets(args):
    C = load_candidates(); ov = load_overrides(); P, pins = propose(C, ov)
    idx = list(range(args.start, args.end + 1, args.step))
    F = read_frames(idx)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tiles, last = [], np.array([480, 360])
    for f in idx:
        img = F[f].copy()
        props = P.get(f, [])
        conflict = len(props) > 1 and iou(np.array(props[:1]), np.array(props[1:])).min() < 0.5
        for k, b in enumerate(C[f]):
            x1, y1, x2, y2 = b[:4].astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
            cv2.putText(img, str(k), (x1 + 2, y1 + 12), 0, 0.4, (255, 255, 0), 1)
        for j, b in enumerate(props):
            x1, y1, x2, y2 = np.array(b).astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0) if j == 0 else (0, 0, 255), 2)
        if props:
            last = (np.array(props[0][:2]) + np.array(props[0][2:])) / 2
        cx, cy = last.astype(int)
        h, w = img.shape[:2]
        x0, y0 = int(np.clip(cx - 150, 0, w - 300)), int(np.clip(cy - 150, 0, h - 300))
        crop = cv2.resize(img[y0:y0 + 300, x0:x0 + 300], (300, 300))
        tag = "PIN" if f in pins else ("CONFLICT" if conflict else ("none" if not props else ""))
        cv2.putText(crop, f"{f} {tag}", (4, 18), 0, 0.6, (0, 0, 255), 2)
        tiles.append(crop)
    for s in range(0, len(tiles), 24):
        t = tiles[s:s + 24]
        while len(t) % 6:
            t.append(np.zeros_like(t[0]))
        cv2.imwrite(str(out / f"review_{idx[s]:04d}.jpg"), np.vstack([np.hstack(t[k:k + 6]) for k in range(0, len(t), 6)]))
    print(f"{len(tiles)} frames -> {out}")


def export(args):
    C = load_candidates(); ov = load_overrides(); P, pins = propose(C, ov)
    rows = ["frame,x1,y1,x2,y2,cx,cy,source,tag_visible,outfit"]
    outfit = "white"
    for f in range(len(C)):
        o = ov.get(f, {})
        outfit = o.get("outfit", outfit)
        tagv = "" if o.get("tag") is None else str(o["tag"])
        if o.get("occluded"):
            rows.append(f"{f},,,,,,,occluded,{tagv},{outfit}")
            continue
        if "box" in o:
            b, src = o["box"], "manual"
        elif f in P:
            amb = len(P[f]) > 1 and iou(np.array(P[f][:1]), np.array(P[f][1:])).min() < 0.5
            b, src = P[f][0], ("reviewed" if f in pins else "ambiguous" if amb else "chained")
        else:
            continue
        x1, y1, x2, y2 = [float(v) for v in b]
        rows.append(f"{f},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{(x1 + x2) / 2:.1f},{(y1 + y2) / 2:.1f},{src},{tagv},{outfit}")
    dst = LABELS / "staff_track.csv" if args.install else OUT / "labels" / "staff_track.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} frames written to {dst}")


def check(args):
    """spot-check sheet of the GT: 240 px crop per sampled frame; green reviewed, yellow chained, red ambiguous"""
    d = pd.read_csv(LABELS / "staff_track.csv").set_index("frame")
    idx = list(range(args.start, args.end + 1, args.step)); F = read_frames(idx); t = []
    col = {"reviewed": (0, 255, 0), "chained": (0, 255, 255), "ambiguous": (0, 0, 255), "manual": (255, 0, 255)}
    for f in idx:
        im = F[f].copy(); txt = f"{f} -"; cx, cy = 480, 360
        if f in d.index and not pd.isna(d.loc[f, "x1"]):
            r = d.loc[f]; p = np.array([r.x1, r.y1, r.x2, r.y2]).astype(int)
            cv2.rectangle(im, tuple(p[:2]), tuple(p[2:]), col.get(r.source, (255, 255, 255)), 2)
            cv2.circle(im, (int(r.cx), int(r.cy)), 4, (0, 0, 255), -1); cx, cy = int(r.cx), int(r.cy)
            txt = f"{f} {r.source[:3]} {r.outfit}"
        x0, y0 = int(np.clip(cx - 120, 0, 720)), int(np.clip(cy - 120, 0, 480))
        c = cv2.resize(im[y0:y0 + 240, x0:x0 + 240], (240, 240)); cv2.putText(c, txt, (3, 16), 0, 0.5, (0, 0, 255), 2); t.append(c)
    while len(t) % 10:
        t.append(np.zeros_like(t[0]))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    p = out / f"check_{args.start:04d}_{args.end:04d}.jpg"
    cv2.imwrite(str(p), np.vstack([np.hstack(t[i:i + 10]) for i in range(0, len(t), 10)])); print(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheets", "export", "check"])
    ap.add_argument("start", nargs="?", type=int, default=0)
    ap.add_argument("end", nargs="?", type=int, default=1340)
    ap.add_argument("step", nargs="?", type=int, default=5)
    ap.add_argument("--out", default=str(OUT / "labels"))
    ap.add_argument("--install", action="store_true", help="export: overwrite data/labels/staff_track.csv")
    a = ap.parse_args(argv)
    {"sheets": sheets, "export": export, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
