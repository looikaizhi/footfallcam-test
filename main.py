"""Staff name-tag detection and tracking: one entry point for every stage.

  python main.py prepare-public     public fisheye data (CEPDOF + WEPDTOF) -> data/person_base (place split chosen by code)
                                    [--lists-only: only rewrite the lists from data/public + public_split.json]
  python main.py cv-person-base     4-fold cross-validation of the stage-1 settings over the public training places
  python main.py train-person-base  stage 1 person detector, COCO yolo11n -> public data -> weights/person_base.pt
  python main.py prepare            sample.mp4 person frames (data/person_det), name-tag crops (data/name_tag)
  python main.py train-tag          YOLO name-tag detector on the chest (real tags) -> weights/name_tag_det.pt
  python main.py compare-tag        name-tag model comparison + few-shot learning curve -> outputs/name_tag/
  python main.py run                detect -> name-tag score -> lock-and-track -> outputs/staff_track_pred.csv
  python main.py analyze            compare the track with the ground truth -> outputs/analysis/
  python main.py report             every stage on val / test before and after training + loss curves -> outputs/analysis/model_report/
  python main.py visualize          4-panel video (original / persons / name tag / track) -> outputs/pipeline_4panel.mp4
  python main.py all                prepare, train-tag, run, analyze, visualize (uses the shipped person weights)

Stage 2: train-person fine-tunes person_base.pt on the sample.mp4 train blocks -> person_det.pt.
Single stages: detect, score, track.  Labelling tools: label-staff, label-persons.
Every command passes its remaining arguments to its module; `python main.py <command> -h` lists them.
"""
import argparse
import sys
from pathlib import Path

from src.common import OUT, VIDEO, WEIGHTS

COMMANDS = {
    "prepare-public": None,
    "cv-person-base": "src.person_det.cv_base",
    "train-person-base": "src.person_det.train_base",
    "prepare": None,
    "train-person": "src.person_det.train",
    "train-tag": "src.name_tag.detector",
    "compare-tag": "src.name_tag.compare",
    "detect": "src.person_det.detect",
    "score": "src.name_tag.score",
    "track": "src.tracking.lock_track",
    "run": None,
    "analyze": "src.analysis.evaluate_track",
    "report": "src.analysis.model_report",
    "visualize": "src.visualize.four_panel",
    "all": None,
    "label-staff": "src.data_prep.label_staff",
    "label-persons": "src.data_prep.label_persons",
}


def call(module, argv=()):
    import importlib
    print(f"\n=== {module} {' '.join(map(str, argv))}", flush=True)
    importlib.import_module(module).main([str(a) for a in argv])


def prepare_public(argv):
    if "--lists-only" in argv:  # data/public and public_split.json already exist (e.g. copied to another machine):
        call("src.data_prep.build_public_dataset")  # only rewrite the image lists with this machine's paths
        return
    call("src.data_prep.convert_public", argv)
    call("src.data_prep.split_public", ["--write"])
    call("src.data_prep.build_public_dataset")


def prepare(argv):
    call("src.data_prep.build_person_dataset", argv)
    from src.data_prep.build_tag_dataset import STAGE2  # stage-2 boxes that filter the 'other' crops: rebuilt
    call("src.person_det.detect", ["--model", WEIGHTS / "person_det.pt", "--out", STAGE2])  # so they follow person_det.pt
    call("src.data_prep.build_tag_dataset")


def run(argv):
    ap = argparse.ArgumentParser(prog="main.py run", description="detect -> name-tag score -> track")
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--person", default=None, help="person weights (default weights/person_det.pt = stage 2, else person_base.pt)")
    a = ap.parse_args(argv)
    o = Path(a.out_dir); o.mkdir(parents=True, exist_ok=True)
    dets, tags, pred = o / "detections.npz", o / "tag_scores.npz", o / "staff_track_pred.csv"
    call("src.person_det.detect", ["--video", a.video, "--out", dets] + (["--model", a.person] if a.person else []))
    call("src.name_tag.score", ["--video", a.video, "--dets", dets, "--out", tags])
    call("src.tracking.lock_track", ["--video", a.video, "--dets", dets, "--tags", tags, "--out", pred])
    print(f"\nstaff track (frame, x1..y2, cx, cy = xy coordinate, state) -> {pred}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "prepare-public":
        prepare_public(argv)
    elif cmd == "prepare":
        prepare(argv)
    elif cmd == "run":
        run(argv)
    elif cmd == "all":
        prepare([]); call("src.name_tag.detector", ["--install"]); run([])
        call("src.analysis.evaluate_track"); call("src.visualize.four_panel")
    else:
        call(COMMANDS[cmd], argv)


if __name__ == "__main__":
    main()
