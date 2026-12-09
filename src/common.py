"""Shared paths and helpers for every stage of the pipeline."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = DATA / "labels"
WEIGHTS = ROOT / "weights"
OUT = ROOT / "outputs"
VIDEO = DATA / "sample.mp4"

# sample.mp4 is cut into 2 s blocks (data/labels/split.json); per phase of the video (seated / white shirt /
# black jacket / back to the seat) the blocks are assigned to train / val / test (70 / 15 / 15 %). Frames within
# GAP of a boundary between blocks of different roles belong to no split, so no training frame touches a
# val / test frame.
_SPLIT = json.load(open(LABELS / "split.json"))
BLOCK, GAP = _SPLIT["block"], _SPLIT["gap"]
ROLES = {int(k): v["role"] for k, v in _SPLIT["blocks"].items()}
CENTRE = (480, 360)  # optical centre of the fisheye image


def device(d=None):
    """torch device for ultralytics: the given one, else the first CUDA GPU if there is one, else the CPU"""
    if d:
        return d
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def label_path(img_path):
    """YOLO label file of an image: .../images/x.jpg -> .../labels/x.txt (works with / and \\ separators)"""
    parts = list(Path(img_path).parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_gt(img_path, w, h):
    """xyxy pixel boxes of an image's YOLO label file (w, h = image size)"""
    p = label_path(img_path)
    a = np.loadtxt(p, ndmin=2) if p.exists() and p.stat().st_size else np.zeros((0, 5))
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def block_of(f):
    """(block index, 'train' | 'val' | 'test' | 'gap') of frame f of sample.mp4"""
    b = min(f // BLOCK, max(ROLES))
    role = ROLES[b]
    lo, hi = b * BLOCK, (b + 1) * BLOCK - 1
    if (b - 1 in ROLES and ROLES[b - 1] != role and f - lo < GAP) or \
            (b + 1 in ROLES and ROLES[b + 1] != role and hi - f < GAP):
        role = "gap"
    return b, role


def iou(a, b):
    """IoU matrix between (N,>=4) and (M,>=4) xyxy boxes"""
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (A[:, None] + B[None] - i + 1e-9)


def match(pred, gt, thr):
    """pred sorted by conf desc -> (tp flag per pred, matched flag per gt); one-to-one, greedy by confidence"""
    m = iou(pred[:, :4], gt)
    tp, used = np.zeros(len(pred), bool), np.zeros(len(gt), bool)
    for i in range(len(pred)):
        if len(gt) == 0:
            break
        row = np.where(used, -1, m[i]); j = int(row.argmax())
        if row[j] >= thr:
            tp[i], used[j] = True, True
    return tp, used


def read_frames(idx, video=VIDEO):
    """{frame index: BGR image} for the requested frames (one sequential pass)"""
    cap = cv2.VideoCapture(str(video)); want = set(int(i) for i in idx); F = {}; i = 0
    while want:
        ok, f = cap.read()
        if not ok or i > max(want):
            break
        if i in want:
            F[i] = f
        i += 1
    return F


def load_dets(path):
    """per-frame list of (N,5) arrays x1 y1 x2 y2 conf from a detections npz (dets + splits)"""
    z = np.load(path)
    return np.split(z["dets"], z["splits"])


def norm_crop(img, box, centre=CENTRE, size=128, scale=1.15):
    """Orientation-normalised person crop: in an overhead fisheye a person lies along the radius with the head
    toward the rim; rotate about the person's centre so the outward radius points up (head up, chest below),
    cut a square of 1.15 x the longer box side, resize to `size`."""
    x1, y1, x2, y2 = box[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = cx - centre[0], cy - centre[1]
    ang = np.degrees(np.arctan2(dx, -dy)) if np.hypot(dx, dy) > 20 else 0.0
    side = scale * max(x2 - x1, y2 - y1)
    M = cv2.getRotationMatrix2D((cx, cy), ang, size / side)
    M[0, 2] += size / 2 - cx; M[1, 2] += size / 2 - cy
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


CHEST = (0.28, 0.68, 0.2, 0.8)  # y0, y1, x0, x1 of the normalised crop where the name tag sits
CHEST_ROI = (38, 144, 19, 173)  # y0, y1, x0, x1 of the chest crop inside the 192 px person crop (tag detector input)


def chest(crop, region=CHEST):
    y0, y1, x0, x1 = region
    h, w = crop.shape[:2]
    return crop[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
