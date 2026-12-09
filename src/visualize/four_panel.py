"""Four-panel view of the whole pipeline, frame by frame:

  1 Original video        the input frame
  2 Person detection      every person box of the detector (conf >= --det-conf), with the count
  3 Name-tag recognition  every person's name-tag score; boxes with score >= --tag-thr are the name-tag wearer
                      (inset: the orientation-normalised chest crop of the best-scoring person with the detected tag box)
  4 Name-tagged staff     the locked name-tagged staff member (lock_track.py): box, (x, y) = box centre, trajectory since the lock;
                      before the first name-tag sighting the panel says it is waiting for the tag

  python main.py visualize                     # -> outputs/pipeline_4panel.mp4 (H.264)
  python main.py visualize --show --start 340  # live window: space = pause, n = next frame, q / Esc = quit
Inputs (defaults = the outputs of `python main.py run`): outputs/detections.npz, outputs/tag_scores.npz,
outputs/staff_track_pred.csv.
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common import CHEST_ROI, OUT, VIDEO, load_dets, norm_crop

GREEN, YELLOW, ORANGE, GREY, RED = (60, 220, 60), (0, 230, 255), (0, 150, 255), (170, 170, 170), (60, 60, 230)


def text(canvas, items):
    """draw (x, y, string, size, bgr) items: text on a black box, (x, y) = top-left corner"""
    for x, y, s, size, col in items:
        if not s:
            continue
        scale = size / 30
        (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(canvas, (x - 4, y - 3), (x + w + 4, y + h + base + 3), (0, 0, 0), -1)
        cv2.putText(canvas, s, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--dets", default=str(OUT / "detections.npz"))
    ap.add_argument("--tags", default=str(OUT / "tag_scores.npz"))
    ap.add_argument("--track", default=str(OUT / "staff_track_pred.csv"))
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--tag-thr", type=float, default=0.6)
    ap.add_argument("--scale", type=float, default=0.75, help="size of each panel relative to the video")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--out", help="output .mp4 (default outputs/pipeline_4panel.mp4 unless --show)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    if not a.out and not a.show:
        a.out = str(OUT / "pipeline_4panel.mp4")

    D = load_dets(a.dets)
    tz = np.load(a.tags)
    T = {(int(f), int(k)): float(s) for f, k, s in zip(tz["frame"], tz["det"], tz["s"])}
    TB = {(int(f), int(k)): b for f, k, b in zip(tz["frame"], tz["det"], tz["tagbox"])}
    tr = pd.read_csv(a.track).set_index("frame")
    locked = tr[tr.state != "unlocked"]
    lock_frame = int(locked.index.min()) if len(locked) else None

    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pw, ph = int(W * a.scale) // 2 * 2, int(H * a.scale) // 2 * 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    writer = None
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{2 * pw}x{2 * ph}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", a.out],
                                  stdin=subprocess.PIPE)
    if a.show:
        cv2.namedWindow("staff name-tag pipeline", cv2.WINDOW_NORMAL)
    f, paused = a.start - 1, False
    while True:
        if not paused or f < a.start:
            ok, img = cap.read(); f += 1
            if not ok or f > a.end:
                break
        s = a.scale
        d = D[f] if f < len(D) else np.zeros((0, 5))
        keep = np.where(d[:, 4] >= a.det_conf)[0]
        sc = lambda b: tuple(int(v * s) for v in b)  # noqa: E731
        p1 = cv2.resize(img, (pw, ph))
        # ---- 2 detections
        p2 = p1.copy()
        for k in keep:
            x1, y1, x2, y2 = sc(d[k, :4])
            cv2.rectangle(p2, (x1, y1), (x2, y2), YELLOW, 2)
        # ---- 3 name-tag recognition
        p3 = p1.copy(); tags = [(T.get((f, int(k)), 0.0), k) for k in keep]
        for t, k in tags:
            x1, y1, x2, y2 = sc(d[k, :4])
            hit = t >= a.tag_thr
            cv2.rectangle(p3, (x1, y1), (x2, y2), GREEN if hit else GREY, 3 if hit else 1)
            if hit or t >= 0.5:
                cv2.putText(p3, f"{t:.2f}", (x1 + 2, max(14, y1 - 4)), 0, 0.5, GREEN if hit else GREY, 2 if hit else 1)
        best = max(tags) if tags else None
        if best:
            c = norm_crop(img, d[best[1], :4], size=192); tb = TB.get((f, int(best[1])))
            if tb is not None and not np.isnan(tb[0]) and best[0] >= 0.25:
                cv2.rectangle(c, (int(tb[0]), int(tb[1])), (int(tb[2]), int(tb[3])), GREEN if best[0] >= a.tag_thr else GREY, 1)
            y0, y1, x0, x1 = CHEST_ROI
            p3[ph - 100:ph - 10, pw - 142:pw - 10] = cv2.resize(c[y0:y1, x0:x1], (132, 90))
            cv2.rectangle(p3, (pw - 142, ph - 100), (pw - 10, ph - 10), GREEN if best[0] >= a.tag_thr else GREY, 2)
        # ---- 4 tracking
        p4 = p1.copy()
        r = tr.loc[f] if f in tr.index else None
        if lock_frame is not None and f >= lock_frame:
            hist = locked.loc[lock_frame:f].dropna(subset=["cx"])
            pts = (hist[["cx", "cy"]].values * s).astype(np.int32)
            recent = int(3 * fps)  # last 3 s bright and thick, older history thin and faint
            if len(pts) > recent:
                cv2.polylines(p4, [pts[:len(pts) - recent + 1]], False, (90, 90, 160), 1, cv2.LINE_AA)
            cv2.polylines(p4, [pts[-recent:]], False, RED, 3, cv2.LINE_AA)
            if r is not None and not np.isnan(r.x1):
                x1, y1, x2, y2 = sc([r.x1, r.y1, r.x2, r.y2])
                col = {"track": GREEN, "interp": (120, 200, 120), "ambiguous": ORANGE}.get(r.state, GREEN)
                cv2.rectangle(p4, (x1, y1), (x2, y2), col, 3)
                cv2.circle(p4, (int(r.cx * s), int(r.cy * s)), 5, RED, -1)
        canvas = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        cv2.line(canvas, (pw, 0), (pw, 2 * ph), (255, 255, 255), 2); cv2.line(canvas, (0, ph), (2 * pw, ph), (255, 255, 255), 2)
        n_tag = sum(t >= a.tag_thr for t, _ in tags)
        items = [(10, 8, f"1 Original video   frame {f}   {f / fps:5.1f} s", 20, (255, 255, 255)),
                 (pw + 10, 8, f"2 Person detection   {len(keep)} people", 20, YELLOW),
                 (10, ph + 8, "3 Name-tag recognition   " + (f"name tag found on {n_tag}" if n_tag else "no name tag in this frame"),
                  20, GREEN if n_tag else (255, 255, 255)),
                 (pw - 230, 2 * ph - 128, f"top tag score {best[0]:.2f}" if best else "", 16, (255, 255, 255))]
        if lock_frame is None or f < lock_frame:
            items.append((pw + 10, ph + 8, "4 Name-tagged staff   waiting for the name tag...", 20, (255, 255, 255)))
        elif r is not None and not np.isnan(r.x1):
            st = {"track": "tracking", "interp": "tracking (interpolated)", "ambiguous": "tracking (ambiguous)"}.get(r.state, r.state)
            items.append((pw + 10, ph + 8, f"4 Name-tagged staff   {st}   (x, y) = ({r.cx:.0f}, {r.cy:.0f})", 20,
                          ORANGE if r.state == "ambiguous" else GREEN))
            items.append((pw + 10, ph + 38, f"locked since frame {lock_frame}", 16, (255, 255, 255)))
        else:
            items.append((pw + 10, ph + 8, "4 Name-tagged staff   not visible in this frame", 20, (255, 255, 255)))
        canvas = text(canvas, items)
        if writer:
            writer.stdin.write(canvas.tobytes())
        if a.show:
            cv2.imshow("staff name-tag pipeline", canvas)
            key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("n") and paused:
                ok, img = cap.read(); f += 1
                if not ok:
                    break
    if writer:
        writer.stdin.close(); writer.wait(); print("wrote", a.out)
    if a.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
