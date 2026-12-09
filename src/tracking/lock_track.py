"""Tracking algorithm: offline lock-and-track of the name-tag staff member.

One global path through the per-frame person detections (Viterbi, forward + reversed pass):

  path cost = sum of link costs - rewards                                   (minimised)

Link i (frame t) -> j (frame t+k, k <= max_skip missed frames):
  motion      distance between j and i extrapolated with the path velocity (or stopped / turned), in box
              sizes; free up to 0.25 box/frame (95 % of the staff's real moves), quadratic beyond, hard gate
  size        hinge on |log size ratio|
  colour      HSV Bhattacharyya distance to a slowly updated template carried along the path (follows the
              jacket change while he stands alone, a jump to a differently dressed person stays expensive)
  takeover    jumping onto a spot another person occupied for the last occ_w frames (seated people)
  swap        leaving a person whose detections continue for a person who was already visible (two people
              seen at once = identity swap)
  skip        c_skip per missed frame; frames before the path starts cost only c_pre each (the identity is
              unknown before the first name-tag sighting, so the path may begin there instead of being pinned to
              whoever is visible at frame 0); frames after its end cost c_skip
Rewards per detection:
  name tag    chest tag score > tag0 (name_tag/score.py) -> the LOCK: nothing else says who the staff is
  look        after pass 1 the frames tied to tag evidence (extended from tag frames while the margin is high,
              stopped at the first close encounter) teach his whole-person look in every outfit seen
              (logistic regression on the embeddings), used as a log-odds reward; app_iters iterations
The hinges make every physically plausible move cost ~0, so a fast walker is not penalised against a seated
person; only discontinuities cost.
Ambiguity   min-marginals from the reversed pass: margin(t) = best path through any other person minus the
            optimum; margin < `ambiguous` -> state 'ambiguous' (e.g. two similar people passing)
Lock rule   identity is reported only from the first name-tag sighting on; earlier frames are 'unlocked'.

Output CSV: frame, x1, y1, x2, y2, cx, cy (= the xy coordinate), state (unlocked / track / interp /
ambiguous / none), margin, tag_score, app_score, det;  JSON: run info (lock frame, passes, timings).
  python main.py track            (or: python -m src.tracking.lock_track --dets ... --tags ... --out ...)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common import OUT, VIDEO, iou, load_dets

P = dict(conf=0.1, max_skip=14, c_skip=0.5, c_pre=0.1, sig=0.25, sig_pow=0.5, gate=3.0, w_lin=0.1, w_motion=2.0,
         size0=0.3, w_size=3.0, col0=0.5, w_col=4.0, tmpl_rate=0.1, w_conf=0.5,
         tag0=0.5, r_tag=3.0,                                   # lock: name-tag reward
         c_takeover=10.0, occ_w=15, c_swap=10.0, swap_w=5,      # exclusivity: seated people / swaps
         app_iters=3, trust_margin=3.0, trust_iou=0.4, app_C=0.5, r_app=0.5, app_clip=3.0, app_neg=0.2,
         ambiguous=2.0, vmax_k=5, lock_tag=0.6)


# ---------------------------------------------------------------- appearance
def hists(D, cache, video=VIDEO):
    """HSV 8x4x4 histogram of the inner half of every detection (one pass over the video, cached; the cache is reused
    only for exactly the same detections)."""
    key = hashlib.sha1(b"".join(np.ascontiguousarray(d).tobytes() for d in D)).hexdigest()
    if Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        if "key" in z.files and str(z["key"]) == key:
            return list(z["H"])
    cap = cv2.VideoCapture(str(video)); H = []
    for d in D:
        _, img = cap.read()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h = np.zeros((len(d), 128), np.float32)
        for k, b in enumerate(d):
            if b[4] < 0.1:
                continue
            x1, y1, x2, y2 = b[:4]; w, hh = x2 - x1, y2 - y1
            r = hsv[int(max(0, y1 + hh / 4)):int(y2 - hh / 4) + 1, int(max(0, x1 + w / 4)):int(x2 - w / 4) + 1]
            v = cv2.calcHist([r], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
            h[k] = v / max(v.sum(), 1)
        H.append(h)
    np.savez(cache, H=np.array(H, dtype=object), key=key); return H


def bhatt_mat(A, B):
    return np.sqrt(np.clip(1 - np.sqrt(A) @ np.sqrt(B).T, 0, None))


# ---------------------------------------------------------------- Viterbi
def prepare(D, H, S):
    B = [d[d[:, 4] >= P["conf"], :4] for d in D]

    def occupancy(b, frames):
        hits = [iou(b, B[g]).max(1) >= 0.5 if len(B[g]) else np.zeros(len(b), bool) for g in frames if 0 <= g < len(B)]
        return np.mean(hits, 0) if hits else np.zeros(len(b))
    W = P["occ_w"]
    F = []
    for f, d in enumerate(D):
        keep = np.where(d[:, 4] >= P["conf"])[0]
        b = d[keep, :4]
        F.append(dict(t=f, k=keep, box=b, c=(b[:, :2] + b[:, 2:]) / 2, s=np.sqrt(np.prod(b[:, 2:] - b[:, :2], 1)).clip(10),
                      h=H[f][keep] if len(keep) else np.zeros((0, 128)), conf=d[keep, 4],
                      tag=np.array([S.get((f, int(k)), 0.0) for k in keep]),
                      occ_past=occupancy(b, range(f - W, f)) if len(b) else np.zeros(0),
                      occ_future=occupancy(b, range(f + 1, f + W + 1)) if len(b) else np.zeros(0)))
        F[-1]["occ"] = F[-1]["occ_past"]
    # frame-to-frame IoU chains (one-to-one, IoU >= 0.5): who stays visible where
    from scipy.optimize import linear_sum_assignment
    succ = []
    for t in range(len(F) - 1):
        a, b = F[t]["box"], F[t + 1]["box"]; nx = np.full(len(a), -1)
        if len(a) and len(b):
            M = iou(a, b); r, c = linear_sum_assignment(-M)
            for i, j in zip(r, c):
                if M[i, j] >= 0.5:
                    nx[i] = j
        succ.append(nx)
    succ.append(np.full(len(F[-1]["box"]), -1))
    cid, nid = [np.full(len(fr["box"]), -1) for fr in F], 0
    for fr in F:
        fr["back"] = np.zeros(len(fr["box"]), int)
    for t, fr in enumerate(F):
        for i in range(len(fr["box"])):
            if cid[t][i] < 0:
                cid[t][i] = nid; nid += 1
            j = succ[t][i]
            if j >= 0:
                cid[t + 1][j] = cid[t][i]; F[t + 1]["back"][j] = min(P["swap_w"], fr["back"][i] + 1)
    for t in range(len(F) - 1, -1, -1):
        fr = F[t]; fr["chain"] = cid[t]; fr["fwd"] = np.zeros(len(fr["box"]), int)
        for i, j in enumerate(succ[t]):
            if j >= 0:
                fr["fwd"][i] = min(P["swap_w"], F[t + 1]["fwd"][j] + 1)
    return F


def link(a, a_vel, b, k, a_tmpl=None):
    """cost matrix (len(a), len(b)) of linking the detections of one frame (path velocities a_vel) to those
    k frames later."""
    kk = min(k, P["vmax_k"])  # do not extrapolate a walk for more than vmax_k frames
    d = np.minimum(np.linalg.norm((a["c"] + a_vel * kk)[:, None] - b["c"][None], axis=2),  # keeps walking
                   np.linalg.norm(a["c"][:, None] - b["c"][None], axis=2)) / a["s"][:, None]  # stops / turns
    z = d / (P["sig"] * k ** P["sig_pow"])
    cost = P["w_lin"] * z + P["w_motion"] * np.clip(z - 1, 0, None) ** 2
    cost[z > P["gate"]] = np.inf  # no teleporting
    cost += P["w_size"] * np.clip(np.abs(np.log(b["s"][None] / a["s"][:, None])) - P["size0"] * np.sqrt(k), 0, None)
    # colour vs the appearance template carried along the path (slowly updated -> follows the jacket change
    # while he stands alone, but a switch to a differently dressed person stays expensive)
    cost += P["w_col"] * np.clip(bhatt_mat(a["h"] if a_tmpl is None else a_tmpl, b["h"]) - P["col0"], 0, None)
    # takeover: jumping onto a spot that somebody else already occupied for most of the last occ_w frames
    # (seated people) while the path was elsewhere; staying on the same spot is not a takeover
    # identity swap: leaving detection i for another person j while i's own chain stays visible afterwards and
    # j's chain was already visible before -> two people seen at once, the path swapped them
    if P["c_swap"]:
        other = b["chain"][None] != a["chain"][:, None]
        cost = cost + P["c_swap"] * other * (a["fwd"][:, None] + b["back"][None]) / (2 * P["swap_w"])
    if P["c_takeover"]:
        away = iou(a["box"], b["box"]) < 0.3
        cost = cost + P["c_takeover"] * np.clip(b["occ"][None] - 0.5, 0, None) * 2 * away
    return cost + P["c_skip"] * (k - 1)


def unary(fr):
    u = P["w_conf"] * (1 - fr["conf"]) - P["r_tag"] * np.clip(fr["tag"] - P["tag0"], 0, None) / (1 - P["tag0"])
    if "papp" in fr:  # learned look of the locked person: log-odds, clipped
        p = np.clip(fr["papp"], 0.02, 0.98)
        # reward for looking like him (up to app_clip); a frame where he looks unlike himself (half hidden,
        # blurred) costs at most app_neg, less than skipping it, so partial visibility is not punished
        u = u - P["r_app"] * np.clip(np.log(p / (1 - p)), -P["app_neg"], P["app_clip"])
    return u


def viterbi(F, c_start):
    """A[t][j] = cost of the best path that starts anywhere (c_start per uncovered frame before it) and ends on
    detection j of frame t.  Velocity and colour template of each state are those of its best incoming path."""
    A, V, BP, T = [], [], [], []
    for t, fr in enumerate(F):
        m = len(fr["c"]); u = unary(fr)
        a = c_start * t + u  # path starts here
        bp = np.full((m, 2), -1); v = np.zeros((m, 2)); tm = fr["h"].copy()
        for k in range(1, P["max_skip"] + 1):
            if t - k < 0 or not m:
                break
            pr = F[t - k]
            if not len(pr["c"]):
                continue
            C = A[t - k][:, None] + link(pr, V[t - k], fr, k, T[t - k]) + u[None]
            i = C.argmin(0); c = C[i, np.arange(m)]
            better = c < a
            a = np.where(better, c, a); bp[better] = np.c_[np.full(better.sum(), t - k), i[better]]
            v[better] = (0.6 * V[t - k][i] + 0.4 * (fr["c"] - pr["c"][i]) / k)[better]
            tm[better] = ((1 - P["tmpl_rate"]) * T[t - k][i] + P["tmpl_rate"] * fr["h"])[better]
        A.append(a); V.append(v); BP.append(bp); T.append(tm)
    return A, V, BP


def solve(F):
    """one global path (forward Viterbi) + per-frame margin from the reversed pass"""
    n = len(F)
    A, _, BP = viterbi(F, P["c_pre"])
    ends = [(A[t].min() + P["c_skip"] * (n - 1 - t), t, int(A[t].argmin())) for t in range(n) if len(A[t])]
    best, t, j = min(ends)
    path = []
    while t >= 0:
        path.append((t, j)); t, j = BP[t][j]
    path = path[::-1]
    Ar = viterbi([dict(fr, occ=fr["occ_future"], fwd=fr["back"], back=fr["fwd"]) for fr in F[::-1]], P["c_skip"])[0][::-1]
    mm = [A[t] + Ar[t] - unary(F[t]) for t in range(n)]
    margin = np.full(n, np.nan)
    for t, j in path:
        other = iou(F[t]["box"], F[t]["box"][j][None])[:, 0] < 0.3
        margin[t] = (mm[t][other].min() - mm[t][j]) if other.any() else np.inf
    return path, margin, float(best)


def trusted_frames(F, path, margin):
    """Frames whose path detection is tied to tag evidence: from every tag-positive path frame, extend forward and
    backward while the margin stays >= trust_margin (dips of <= 5 frames allowed) and stop at the first encounter
    (path box overlapping another person's, IoU > trust_iou): identity is not certain past a close pass."""
    on = {t: j for t, j in path}
    seeds = [t for t, j in path if F[t]["tag"][j] >= P["lock_tag"]]
    keep = set()
    for s0 in seeds:
        for step in (1, -1):
            t, bad = s0, 0
            while 0 <= t < len(F) and bad <= 5:
                if t in on:
                    fr = F[t]; o = iou(fr["box"], fr["box"][on[t]][None])[:, 0]; o[on[t]] = 0
                    if o.max(initial=0) > P["trust_iou"]:  # encounter: identity not certain past this point
                        break
                if t in on and margin[t] >= P["trust_margin"]:
                    keep.add(t); bad = 0
                else:
                    bad += 1
                t += step
    return sorted(keep)


def learn_appearance(F, path, frames):
    """Logistic regression on whole-person embeddings: path detection (positive) vs every other detection of the
    same frames (negative).  Learns the locked person's look in every outfit seen while locked."""
    from sklearn.linear_model import LogisticRegression
    on = dict(path); X, y = [], []
    for t in frames:
        fr = F[t]; j = on[t]
        far = iou(fr["box"], fr["box"][j][None])[:, 0] < 0.3
        X.append(fr["app"][j]); y.append(1)
        X += list(fr["app"][far]); y += [0] * int(far.sum())
    clf = LogisticRegression(C=P["app_C"], class_weight="balanced", max_iter=3000).fit(np.array(X, np.float32), y)
    for fr in F:
        fr["papp"] = clf.predict_proba(fr["app"].astype(np.float32))[:, 1] if len(fr["app"]) else np.zeros(0)
    return clf, int(sum(y)), len(y) - int(sum(y))


def run(D, H, S, APP):
    n = len(D)
    t0 = time.perf_counter()
    F = prepare(D, H, S)
    for fr in F:
        fr["app"] = np.array([APP.get((fr["t"], int(k)), np.zeros(APP["dim"])) for k in fr["k"]]).reshape(len(fr["k"]), APP["dim"])
    t1 = time.perf_counter()
    path, margin, best = solve(F)
    passes = [dict(pass_=1, cost=round(best, 1))]
    for it in range(P["app_iters"]):
        tr = trusted_frames(F, path, margin)
        _, npos, nneg = learn_appearance(F, path, tr)
        path, margin, best = solve(F)
        passes.append(dict(pass_=it + 2, trusted=[int(tr[0]), int(tr[-1])] if tr else [], n_trusted=len(tr), pos=npos, neg=nneg,
                           cost=round(best, 1)))
    t2 = time.perf_counter()
    box = np.full((n, 4), np.nan); state = np.array(["none"] * n, dtype=object)
    tag = np.full(n, np.nan); det = np.full(n, -1); papp = np.full(n, np.nan)
    for t, j in path:
        fr = F[t]
        box[t] = fr["box"][j]; state[t] = "track" if margin[t] >= P["ambiguous"] else "ambiguous"
        tag[t] = fr["tag"][j]; det[t] = fr["k"][j]; papp[t] = fr.get("papp", np.full(len(fr["k"]), np.nan))[j]
    for (ta, _), (tb, _) in zip(path[:-1], path[1:]):
        for t in range(ta + 1, tb):
            w = (t - ta) / (tb - ta)
            box[t] = (1 - w) * box[ta] + w * box[tb]; state[t] = "interp"
    # the identity is only known once the name tag has been seen: nothing is reported before the first lock
    lock = int(np.nanargmax(np.nan_to_num(tag, nan=0) >= P["lock_tag"])) if np.nanmax(np.nan_to_num(tag, nan=0)) >= P["lock_tag"] else n
    box[:lock] = np.nan; state[:lock] = "unlocked"
    info = dict(lock_frame=lock, path_frames=[int(path[0][0]), int(path[-1][0])], n_dets_on_path=len(path), passes=passes,
                tag_frames_on_path=int(np.nansum(tag >= P["lock_tag"])),
                ms_per_frame_prepare=round(1000 * (t1 - t0) / n, 3), ms_per_frame_solve=round(1000 * (t2 - t1) / n, 3))
    return dict(box=box, state=state, margin=margin, tag=tag, papp=papp, det=det, F=F, path=path), info


def save(res, info, out_csv):
    b = res["box"]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(frame=np.arange(len(b)), x1=b[:, 0].round(1), y1=b[:, 1].round(1), x2=b[:, 2].round(1),
                      y2=b[:, 3].round(1), cx=((b[:, 0] + b[:, 2]) / 2).round(1), cy=((b[:, 1] + b[:, 3]) / 2).round(1),
                      state=res["state"], margin=np.round(res["margin"], 2), tag_score=np.round(res["tag"], 3),
                      app_score=np.round(res["papp"], 3), det=res["det"])).to_csv(out_csv, index=False)
    json.dump(dict(info=info, params=P), open(Path(out_csv).with_suffix(".json"), "w"), indent=1, default=int)


def track(dets, tags, out_csv, video=VIDEO, overrides=()):
    for kv in overrides:
        k, v = kv.split("="); P[k] = type(P[k])(float(v))
    D = load_dets(dets)
    H = hists(D, Path(dets).with_name(Path(dets).stem + "_hsv.npz"), video)
    tz = np.load(tags)
    S = {(int(f), int(k)): float(s) for f, k, s in zip(tz["frame"], tz["det"], tz["s"])}
    APP = {(int(f), int(k)): e for f, k, e in zip(tz["frame"], tz["det"], tz["app"].astype(np.float32))}
    APP["dim"] = tz["app"].shape[1]
    res, info = run(D, H, S, APP)
    save(res, info, out_csv)
    print(json.dumps({k: info[k] for k in ("lock_frame", "tag_frames_on_path", "ms_per_frame_prepare", "ms_per_frame_solve")}))
    return res, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", default=str(OUT / "detections.npz"))
    ap.add_argument("--tags", default=str(OUT / "tag_scores.npz"))
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--out", default=str(OUT / "staff_track_pred.csv"))
    ap.add_argument("--set", nargs="*", default=[], help="override parameters, e.g. sig=0.3")
    a = ap.parse_args(argv)
    track(a.dets, a.tags, a.out, a.video, a.set)


if __name__ == "__main__":
    main()
