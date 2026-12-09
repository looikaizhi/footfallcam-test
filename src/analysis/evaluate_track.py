"""Data analysis: compare the tracked staff path with the labelled ground truth.

  python main.py analyze [--pred outputs/staff_track_pred.csv]
Outputs (outputs/analysis/):
  metrics.json         overall + after-lock recall / precision / centre error, the same per split of the 2 s blocks
                       (train / val / test, data/labels/split.json: the name-tag detector only learned from train
                       blocks, the tracker settings were chosen on train + val, test is the held-out number),
                       per-phase table, wrong segments (>= 5 frames off by > 30 px), how many wrong frames were
                       flagged 'ambiguous'
  per_frame_eval.csv   frame, has_gt, has_pred, iou, err (centre distance in px), state
  trajectory.png       x and y of the box centre over time: ground truth vs prediction (coloured by state),
                       frames where the name tag is seen are ticked
A frame is correct when prediction and ground truth both exist and their centres are <= 30 px apart.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import LABELS, OUT, block_of, iou  # noqa: E402
from src.tracking.lock_track import P as TRACK_P  # noqa: E402

TAG = TRACK_P["lock_tag"]  # a path frame with tag score >= TAG = name tag seen

TOL = 30


def phases():
    """phases of sample.mp4 (data/labels/split.json): per-phase table and plot annotations"""
    B = json.load(open(LABELS / "split.json"))["blocks"]
    out = []
    for k in sorted(B, key=int):
        a, b = B[k]["frames"]
        if out and out[-1][2] == B[k]["phase"]:
            out[-1][1] = b
        else:
            out.append([a, b, B[k]["phase"]])
    return [tuple(x) for x in out]


SEGMENTS = phases()


def per_frame(pred, gt):
    rows = []
    for f, p in pred.iterrows():
        g = gt.loc[f] if f in gt.index else None
        has_g = g is not None and not np.isnan(g.x1)
        has_p = not np.isnan(p.x1)
        r = dict(frame=f, has_gt=has_g, has_pred=has_p, iou=np.nan, err=np.nan, state=p.state)
        if has_g and has_p:
            r["iou"] = float(iou([[p.x1, p.y1, p.x2, p.y2]], [[g.x1, g.y1, g.x2, g.y2]])[0, 0])
            r["err"] = float(np.hypot(p.cx - g.cx, p.cy - g.cy))
        rows.append(r)
    return pd.DataFrame(rows)


def summary(E):
    ok = E.has_gt & E.has_pred & (E.err <= TOL)
    n_g, n_p = int(E.has_gt.sum()), int(E.has_pred.sum())
    return dict(gt_frames=n_g, pred_frames=n_p, correct=int(ok.sum()),
                wrong=int((E.has_gt & E.has_pred & (E.err > TOL)).sum()),
                missed=int((E.has_gt & ~E.has_pred).sum()), false_present=int((~E.has_gt & E.has_pred).sum()),
                recall=round(ok.sum() / max(1, n_g), 3), precision=round(ok.sum() / max(1, n_p), 3),
                err_median_px=round(float(E.err[ok].median()), 1) if ok.any() else None,
                err_p90_px=round(float(E.err[ok].quantile(0.9)), 1) if ok.any() else None,
                mean_iou_correct=round(float(E.iou[ok].mean()), 3) if ok.any() else None)


def wrong_segments(E, min_len=5):
    wrong = (E.has_gt & E.has_pred & (E.err > TOL)).values
    segs, s0 = [], None
    for f, w in zip(E.frame.values, list(wrong) + [False]):
        if w and s0 is None:
            s0 = f
        if not w and s0 is not None:
            if f - s0 >= min_len:
                segs.append((int(s0), int(f - 1)))
            s0 = None
    if s0 is not None and E.frame.iloc[-1] - s0 + 1 >= min_len:
        segs.append((int(s0), int(E.frame.iloc[-1])))
    return segs


def plot(pred, gt, out):
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    col = {"track": "#1f77b4", "interp": "#7fb3d5", "ambiguous": "#d62728"}
    g = gt.reset_index()
    for i, c in enumerate(("cx", "cy")):
        ax[i].plot(g.frame, g[c], color="#2ca02c", lw=4, alpha=0.35, label="ground truth (staff)")
        for s, cc in col.items():
            m = pred.state == s
            ax[i].scatter(pred.index[m], pred[c][m], s=3, color=cc, label=f"prediction: {s}")
        t = pred.tag_score >= TAG
        ax[i].scatter(pred.index[t], pred[c][t], s=12, marker="|", color="k", label=f"name tag seen (score >= {TAG})")
        ax[i].set_ylabel(c + " (px)")
    for a, _, txt in SEGMENTS:
        ax[0].annotate(txt, (a, 1.02), xycoords=("data", "axes fraction"), fontsize=8)
        for x in ax:
            x.axvline(a, color="0.8", lw=0.8)
    ax[1].set_xlabel("frame (25 fps)")
    ax[1].legend(loc="lower right", fontsize=7, ncol=3, markerscale=3)
    plt.tight_layout(); plt.savefig(out, dpi=130); plt.close(fig)


def analyze(pred_csv, gt_csv=LABELS / "staff_track.csv", out_dir=OUT / "analysis"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(pred_csv).set_index("frame")
    gt = pd.read_csv(gt_csv).set_index("frame")
    E = per_frame(pred, gt)
    m = summary(E)
    m["wrong_segments"] = wrong_segments(E)
    locked = pred.index[pred.state != "unlocked"]
    L0 = int(locked.min()) if len(locked) else len(pred)
    m["after_lock"] = dict(lock_frame=L0, **summary(E[E.frame >= L0]))
    role = E.frame.map(lambda f: block_of(int(f))[1])
    m["after_lock_by_split"] = {r: summary(E[(E.frame >= L0) & (role == r)]) for r in ("train", "val", "test")}
    m["segments"] = []
    for a, b, txt in SEGMENTS:  # only the locked part of each phase is scored
        if b < L0:
            m["segments"].append(dict(frames=f"{a}-{b}", phase=txt, status="unlocked (before the first name-tag sighting)"))
            continue
        s = summary(E[(E.frame >= max(a, L0)) & (E.frame <= b)])
        m["segments"].append(dict(frames=f"{max(a, L0)}-{b}", phase=txt,
                                  **{k: s[k] for k in ("gt_frames", "correct", "recall", "err_median_px")}))
    bad = E.has_gt & E.has_pred & (E.err > TOL)
    m["ambiguous_frames"] = int((E.state == "ambiguous").sum())
    m["wrong_among_ambiguous"] = int((bad & (E.state == "ambiguous")).sum())
    m["wrong_among_confident"] = int((bad & E.state.isin(["track", "interp"])).sum())
    m["tag_frames_on_path"] = int((pred.tag_score >= TAG).sum())
    js = Path(pred_csv).with_suffix(".json")
    if js.exists():
        info = json.load(open(js))["info"]
        m["timing_ms_per_frame"] = {k: info[k] for k in info if k.startswith("ms_per_frame")}
    E.to_csv(out_dir / "per_frame_eval.csv", index=False)
    json.dump(m, open(out_dir / "metrics.json", "w"), indent=1, default=int)
    plot(pred, gt, out_dir / "trajectory.png")
    a = m["after_lock"]
    print(f"lock frame {L0}: after lock recall {a['recall']}  precision {a['precision']}  "
          f"median error {a['err_median_px']} px  | wrong segments {m['wrong_segments']}")
    for r, v in m["after_lock_by_split"].items():
        print(f"  {r:>5} blocks after lock: recall {v['recall']}  precision {v['precision']}  ({v['correct']}/{v['gt_frames']})  "
              f"median error {v['err_median_px']} px")
    for s in m["segments"]:
        print(f"  {s['frames']:>10}  {s['phase']:<38} " + (s["status"] if "status" in s else
              f"recall {s['recall']}  ({s['correct']}/{s['gt_frames']})  median err {s['err_median_px']} px"))
    print(f"ambiguous frames {m['ambiguous_frames']}, wrong among them {m['wrong_among_ambiguous']}, "
          f"wrong among confident {m['wrong_among_confident']}  -> {out_dir}")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default=str(OUT / "staff_track_pred.csv"))
    ap.add_argument("--gt", default=str(LABELS / "staff_track.csv"))
    ap.add_argument("--out", default=str(OUT / "analysis"))
    a = ap.parse_args(argv)
    analyze(a.pred, a.gt, a.out)


if __name__ == "__main__":
    main()
