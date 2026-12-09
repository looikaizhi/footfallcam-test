# Name-Tag Staff Detection and Tracking

Input: `data/sample.mp4`, an overhead fisheye camera, 960×720, 25 fps, 1341 frames.

The task:
1. Find the frames that contain the staff member wearing a name tag (called **the name-tagged staff member** below).
2. Give his xy coordinate (box centre) in every one of those frames.

The pipeline has three stages: **person detection → name-tag detection on the chest → name-tag-locked global tracking**.

```
frame ─► (1) YOLO11n fisheye person detector (stage 1: public data → stage 2: sample.mp4 train blocks), imgsz 640
             └► per person: rotate to a head-up pose, 192 px crop ─► chest region ─► (2) YOLO11n name-tag detector = tag score
                                                                 └► whole-person yolo11n-cls features (to learn his appearance)
         (3) global Viterbi path: motion / size / colour / exclusivity costs − name-tag reward − learned-appearance reward
             ─► per frame: box of the name-tagged staff member, (x, y), state
```

The rest of this README follows the work in order:

1. [Data preprocessing](#1-data-preprocessing): the public datasets and their split, then the labelling of sample.mp4.
2. [Model training](#2-model-training): the YOLO11 person detector (trained on public data, then fine-tuned) and the name-tag detector.
3. [Tracking the target](#3-tracking-the-target): the lock-and-track algorithm and its results.
4. [Visualisation](#4-visualisation): the 4-panel video, the trajectory plot and the model report.

## Project layout

```
.
├── main.py                 single entry point (commands below)
├── requirements.txt
├── src/
│   ├── common.py           paths, train / val / test block split, IoU, box matching, frame reading, orientation-normalised crop
│   ├── data_prep/          public-data conversion and split, dataset building, augmentation, labelling tools
│   ├── person_det/         person detector: stage 1, cross-validation, stage 2, public-place evaluation, detection
│   ├── name_tag/           name-tag detector, model comparison, tag scores
│   ├── tracking/           lock-and-track (lock_track.py)
│   ├── analysis/           track evaluation, model report
│   └── visualize/          4-panel video / live window
├── data.zip                labels, sample.mp4 and task.pdf; unpacked into data/ (data/ itself is not committed)
├── data/
│   ├── sample.mp4, task.pdf
│   ├── labels/             all manual labels and the splits (see 1.3)
│   ├── public/, person_base/   public frames and stage-1 lists (created by `prepare-public`)
│   └── person_det/, name_tag/  sample.mp4 datasets (created by `prepare`)
├── weights/
│   ├── person_base.pt      stage-1 person detector (public training places only)
│   ├── person_det.pt       stage-2 person detector (used by the pipeline)
│   ├── name_tag_det.pt     name-tag detector (used by the pipeline)
│   ├── yolo11n.pt          COCO start weights of both detectors
│   └── yolo11n-cls.pt      ImageNet classifier, frozen appearance features
├── docs/                   solution.docx (short write-up); figures/ holds copies of the outputs/ images and video the README shows
└── outputs/                everything the pipeline writes (cross-validation runs in outputs/cv/)
```

## Usage

```bash
pip install -r requirements.txt
```

```bash
python -m zipfile -e data.zip data
```

```bash
python main.py all
```

`all` runs prepare → train-tag → run → analyze → visualize with the shipped `weights/person_det.pt`.

`data/` and `outputs/` are not committed. `data.zip` holds the inputs that cannot be rebuilt; after changing a label in
`data/labels/`, pack it again:

```bash
python -m zipfile -c data.zip data/labels data/sample.mp4 data/task.pdf
```

`data/public` (780 MB, licensed by Boston University) is not in the archive; it is only needed by the stage-1
commands `prepare-public`, `cv-person-base`, `train-person-base` and `report`.

Any further arguments are passed to the stage's module; `python main.py <command> -h` lists them.

### Running the pipeline

| Command | What it does | Output |
|---|---|---|
| `python main.py prepare` | sample.mp4 person frames, stage-2 boxes that filter the other-people crops, name-tag crops | `data/person_det/`, `data/labels/candidates/person_det_dets.npz`, `data/name_tag/` |
| `python main.py train-tag [--install]` | name-tag detector | `outputs/train/tagdet_real/` (`--install` → `weights/name_tag_det.pt`) |
| `python main.py run [--video X.mp4] [--person W.pt] [--out-dir D]` | detect → tag score → lock-and-track (default person model: stage 2) | `outputs/detections.npz`, `tag_scores.npz`, **`staff_track_pred.csv`** |
| `python main.py detect` / `score` / `track` | the three steps of `run`, one at a time | the same files as `run` |
| `python main.py analyze` | compare the track with the ground truth | `outputs/analysis/metrics.json`, `per_frame_eval.csv`, `trajectory.png` |
| `python main.py visualize [--show]` | 4 panels: original / people / name tag / trajectory of the name-tagged staff member | `outputs/pipeline_4panel.mp4` |

### Reproducing the experiments

| Command | What it does | Output |
|---|---|---|
| `python main.py prepare-public [--lists-only]` | public data → YOLO labels → place split and folds chosen by code (`--lists-only`: rebuild the lists only) | `data/public/`, `data/person_base/` |
| `python main.py cv-person-base --name N [settings]` | 4-fold cross-validation of stage-1 settings: every training place scored after every epoch by a model that never saw it | `outputs/cv/N/places.csv`, `epochs.csv` |
| `python main.py train-person-base [--install]` | stage-1 person detector with the chosen settings and fixed epoch count, then one evaluation on the public test places | `outputs/train/person_base/`, `outputs/person_det/base_public_test.json` |
| `python main.py train-person [--install]` | stage 2: fine-tune stage 1 on the sample.mp4 train blocks | `outputs/train/person_det/` (`--install` → `weights/person_det.pt`) |
| `python main.py compare-tag [--tagdet name=weights ...]` | name-tag model comparison | `outputs/name_tag/compare.csv`, `learning_curve.csv`, `compare.png` |
| `python main.py report` | every stage on its validation and test set before / after training, loss curves | `outputs/analysis/model_report/val_test.png`, `training_curves.png`, `stage_metrics.csv` |

`data/public` is rebuilt from the downloaded datasets (see 1.1):

```bash
python main.py prepare-public --src CEPDOF.zip --name cepdof
```

```bash
python main.py prepare-public --src WEPDTOF.zip --name wepdtof
```

### Running on another machine with a GPU (Windows / Linux)

Every training and evaluation command uses the first CUDA GPU when PyTorch sees one and the CPU otherwise
(`--device cpu` or `--device 0` forces a choice). The image lists under `data/person_base`, `data/person_det` and
`data/name_tag` hold absolute paths, so they are rebuilt on the new machine instead of being copied.

1. Clone the repository and unpack `data.zip` (see Usage). For the stage-1 commands, also copy `data/public/` or
   rebuild it from the downloaded datasets.
2. Install PyTorch with CUDA first (the command for your driver is on pytorch.org), then the rest, and check the GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

```bash
pip install -r requirements.txt
```

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

3. Rebuild the lists (only if `data/public/` was copied) and the sample.mp4 datasets, then train / run as usual:

```bash
python main.py prepare-public --lists-only
```

```bash
python main.py prepare
```

`visualize` also needs `ffmpeg` on the PATH. GPU and CPU training give slightly different numbers, so compare
models trained on the same machine. Stage 1 trains at 960 px with batch 8, which needs about 2.5 GB of GPU memory.

### Result file

`outputs/staff_track_pred.csv` has the columns `frame, x1, y1, x2, y2, cx, cy, state, margin, tag_score, app_score, det`.

| `state` | Meaning |
|---|---|
| `track`, `interp`, `ambiguous` | the name-tagged staff member is in the frame (task 1); `(cx, cy)` is his coordinate (task 2) |
| `ambiguous` | a similar person is close and the decision margin is below 2: treat the coordinate as unreliable |
| `none` | locked, but the name-tagged staff member is not found in this frame |
| `unlocked` | before the first name-tag sighting: nothing says yet who the name-tagged staff member is |

`tag_score ≥ 0.6` marks a frame where the name tag itself was detected.

## 1. Data preprocessing

### 1.1 Public datasets

COCO-trained detectors see people from the side; under an overhead fisheye they see heads and shoulders at every
angle. Before touching sample.mp4, the person detector therefore learns this view from two public overhead-fisheye
datasets of Boston University. Both are requested from the BU website.

| | CEPDOF | WEPDTOF |
|---|---|---|
| Full name | Challenging Events for Person Detection from Overhead Fisheye images | in-the-Wild Events for People Detection and Tracking from Overhead Fisheye cameras |
| Scenes | one room, 8 videos (normal and crowded activity, lunch, edge cases, lights off, infrared) | 13 different places, 16 videos (offices, shops, kindergarten, warehouse, …) |
| Annotation | rotated person boxes with person IDs | rotated person boxes with person IDs, plus a region-of-interest map per video |
| Kept here | 2221 images, 15365 boxes | 2036 images, 18331 boxes |
| Licence | ODbL 1.0 (attribution, share-alike) | CC BY-NC 4.0 (non-commercial research only) |

Conversion (`convert_public.py`):

- **Boxes.** Each rotated box is replaced by the axis-aligned box of the ellipse inscribed in it, which stays tight around the person at any angle.
- **Frames.** Consecutive frames are almost identical, so every 5th annotated frame is kept, at most 300 per video, resized to a longest side of 1024 px.
- **Region of interest.** WEPDTOF only labels people inside its ROI map, so pixels outside it are painted grey; otherwise unlabelled people would be learned as background.

The 14 places differ a lot in crowding and person size (`python -m src.data_prep.split_public` prints this table):

| Place | Dataset | Videos | Images | People per image | Median person size | People < 32 px |
|---|---|---|---|---|---|---|
| cepdof_room | CEPDOF | 8 | 2221 | 6.9 | 60 px | 4 % |
| call_center | WEPDTOF | 1 | 122 | 27.9 | 29 px | 59 % |
| convenience_store | WEPDTOF | 1 | 215 | 6.1 | 41 px | 18 % |
| empty_store | WEPDTOF | 1 | 72 | 1.0 | 34 px | 36 % |
| exhibition | WEPDTOF | 2 | 438 | 8.7 | 41 px | 38 % |
| it_office | WEPDTOF | 1 | 84 | 14.5 | 27 px | 73 % |
| jewelry_store | WEPDTOF | 2 | 180 | 4.6 | 33 px | 49 % |
| kindergarten | WEPDTOF | 1 | 110 | 18.1 | 33 px | 47 % |
| large_office | WEPDTOF | 2 | 140 | 6.1 | 34 px | 39 % |
| printing_store | WEPDTOF | 1 | 211 | 7.2 | 32 px | 50 % |
| repair_store | WEPDTOF | 1 | 190 | 9.0 | 48 px | 9 % |
| street_grocery | WEPDTOF | 1 | 47 | 5.7 | 98 px | 1 % |
| tech_store | WEPDTOF | 1 | 127 | 3.9 | 21 px | 63 % |
| warehouse | WEPDTOF | 1 | 100 | 8.5 | 26 px | 85 % |

Person sizes are measured at the 640 px network input.

### 1.2 Splitting the public data by its distribution

The split is chosen by code (`split_public.py`), not by hand:

- **The unit is a place**, never a frame or a video: videos of the same place (large_office + large_office_2, jewelry_store + jewelry_store_2, exhibition + exhibition_setup, the 8 CEPDOF videos) stay in one split and one fold, so no held-out background is seen in training.
- **CEPDOF is training data only.** It is one room with mostly large people, so it is thinned evenly per video to 40 % of the training images (1051 of 2221 images) so that it does not dominate.
- **Test places are chosen to match the training distribution.** Every assignment of the WEPDTOF places is tried; 553 of them give a test set with 15 ± 4 % of the images and at least 3 places. Among those, the one is kept whose person-size histogram and people per image are closest to the training set. The test places are scored once, after the final training.
- **Validation = 4-fold cross-validation.** There is no separate validation split. Every stage-1 choice is made by cross-validation over the training places: the WEPDTOF training places are dealt into 4 folds of about equal image count (largest place first, into the lightest fold); CEPDOF is in training in every fold.

| Part | Images | People per image | People < 32 px | Size mix (< 20 / 20–32 / 32–48 / 48–72 / > 72 px) |
|---|---|---|---|---|
| train | 2633 (CEPDOF 1051 + WEPDTOF 1582) | 8.3 | 32 % | 12 / 20 / 27 / 25 / 15 % |
| test | 454 | 8.3 | 39 % | 18 / 21 / 29 / 20 / 12 % |

| Part | Images | Places |
|---|---|---|
| test | 454 | it_office (84), jewelry_store (180), repair_store (190) |
| train | 2633 | cepdof_room + the 10 places of the folds |
| fold 0 | 438 | exhibition |
| fold 1 | 397 | convenience_store (215), empty_store (72), kindergarten (110) |
| fold 2 | 380 | call_center (122), printing_store (211), street_grocery (47) |
| fold 3 | 367 | large_office (140), tech_store (127), warehouse (100) |

**Metric: mean over places.** mAP50 is computed per place and then averaged over places (`public_eval.py`). Pooling all images would let the largest place decide: repair_store, for example, has office chairs that are easily mistaken for people.

### 1.3 sample.mp4: split and labelling

**Split.** The video is cut into 27 blocks of 2 s. Blocks are assigned to train / val / test (19 / 4 / 4, ≈ 70 / 15 / 15 %) inside each phase, so every split sees the seated, white-shirt and jacket phases. Frames within 6 frames of a boundary between blocks of different splits belong to no split. sample.mp4 is never used to train stage 1.

| Phase | Blocks | val | test |
|---|---|---|---|
| seated at the rim | 0–6 | 2 | 5 |
| white shirt, walking | 7–12 | 11 | 9 |
| black jacket, walking | 13–24 | 16, 21 | 18, 23 |
| back to the seat | 25–26 | – | – |

**Labelling: AI-assisted, checked by a person.** The labels are made by three roles. No box is drawn from scratch: every coordinate comes from a detector box.

| Role | Responsible for |
|---|---|
| Detector (automatic) | Proposes every candidate box: the stage-1 model (`person_base.pt`, conf ≥ 0.05) plus COCO YOLO11x on 4 rotated copies of each frame (conf ≥ 0.1, boxes that duplicate a stage-1 box removed), stored in `data/labels/candidates/`. |
| Claude (reviews images) | The tools draw the candidates as numbered boxes on review sheets. Claude goes through them one by one and only makes choices: keep, delete, restore a missed candidate, or judge whether a box is the name-tagged staff member and whether the tag is visible. It does not draw boxes, because its own coordinate estimates can be 10–20 px off. |
| Human (final check) | Decides the key identity questions (e.g. whether the man in the white shirt is the staff member, whether the person in the black jacket is the same man), spot-checks about 10 % of the labels, and confirms that the labels are correct before the next step uses them. |

| Label file | How it is made | Tool |
|---|---|---|
| `person_boxes.json` (35 frames, 787 boxes) | Per frame, the candidates are drawn with their numbers and an entry is proposed (candidates with conf ≥ 0.4 plus the matches of the nearest labelled frame); the review keeps the people, drops posters, empty chairs and duplicates, and restores missed people from the candidates. A later audit removed 84 boxes on static objects (see below). | `python main.py label-persons sheet F` / `propose F` |
| `staff_track.csv` | Pins in `staff_overrides.json` (61 pick the candidate nearest a point, 19 mark him occluded, plus outfit changes). Between two pins a chain (constant velocity + size + colour) runs forward from the first and backward from the second; it is trusted only where both directions agree, otherwise the frames are `ambiguous` and left out of the xy error. Result: 67 reviewed, 1226 chained, 17 ambiguous, 19 occluded frames. | `python main.py label-staff sheets 0 1340 5`, `check 0 650 10`, `export --install` (without `--install` the track goes to `outputs/labels/`) |
| `tag_windows.json` | Every 2nd frame is reviewed on the head-up chest crop at native resolution: tag `visible` or `uncertain` (partly visible, too blurred). Odd frames between two visible frames count as visible; uncertain frames are left out. | review sheets |
| `tag_boxes.json` | The tag box inside the 192 px crop, proposed by template matching against the tag photo in `task.pdf` and checked by eye. | review sheets |

**Audit of `person_boxes.json`.** Because `propose` carries the boxes of the nearest labelled frame forward, a box that was wrongly kept once was kept in every later frame. Boxes that stay at the same place across many labelled frames were checked frame by frame at native resolution, and 84 that hold no person were removed: a laptop at the bottom edge (29 boxes, frames 187–1328), a white jacket lying on a desk at the top (26, frames 312–1328; in frames 12–112 a person sits there and those 4 boxes stay) and the dark floor under that desk (29). Where a person walks into such a box, he has his own box. The stage-2 detector, the name-tag crops and every result below were rebuilt from the corrected labels.

**Name-tag crops.** The tag is `visible` in 150 frames (first seen at frame 320, on both the white shirt and the jacket). Of 123 tag boxes, 4 could not be placed reliably and are not used. The other people come from the stage-1 candidates (conf ≥ 0.4) that the stage-2 detector also finds (conf ≥ 0.25, IoU ≥ 0.5, `data/labels/candidates/person_det_dets.npz`): stage 1 alone fires every few frames on the same laptop, wall poster, partition and desks, 18.5 % of its candidates on the labelled val + test frames are not people; with the stage-2 check 2.6 % are, and 111 of 123 people are kept. A position blacklist does not work, because people sit at the same desks in other frames.

| Split | Name-tagged staff member, tag visible (positives) | Same person, tag hidden | Other people |
|---|---|---|---|
| train | 74 | 342 | 2954 |
| val | 19 | 52 | 623 |
| test | 30 | 51 | 542 |

## 2. Model training

The public test places and the sample.mp4 test blocks were never used for training or any choice, so **the test numbers are the honest ones**; every detector gains about as much there as on its validation data, so none was tuned to it. On the public data the validation number of stage 1 is its cross-validation score (each place scored by a model that never saw it). On sample.mp4, stage 2 and the name-tag detector learned from train blocks and chose their epoch on val blocks.

### 2.1 Person detector, stage 1: YOLO11n on public data (`src/person_det`)

**Training.** Stage 1 starts from COCO yolo11n and trains on all public training places: imgsz 960, nothing frozen, AdamW lr 1e-3 with cosine decay, batch 8, flips, no online rotation (rotating axis-aligned boxes inflates them), mosaic off for the last 3 epochs. It trains for a **fixed 12 epochs and keeps the last epoch**: no epoch is picked on held-out data, so nothing is tuned to the test places.

**Choosing the settings: 4-fold cross-validation (`outputs/cv/`).** Fold k trains COCO yolo11n on CEPDOF plus the other three folds, saves a checkpoint after every epoch and scores each checkpoint on the places of fold k. Every training place is therefore scored by models that never saw it, and per epoch the score is the mean over all 10 training places. Epoch 0 is COCO yolo11n before any training, at the same input size. Two settings were compared, both for 12 epochs:

- **960, nothing frozen:** imgsz 960, nothing frozen, lr 1e-3. It is meant for the many small people in the public places.
- **640, backbone frozen:** imgsz 640, backbone frozen, lr 3e-4.

| Epoch | 0 (COCO) | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| **960, nothing frozen** | 0.313 | 0.334 | 0.372 | 0.373 | 0.403 | 0.407 | 0.424 | 0.412 | **0.419** |
| 640, backbone frozen | 0.231 | 0.328 | 0.363 | 0.365 | 0.390 | 0.364 | 0.382 | 0.380 | 0.384 |

- **Settings.** 960 with nothing frozen is ahead from epoch 8 on, by 0.03–0.04 mAP50 (mAP50-95 0.210 vs 0.176 at epoch 12). It wins 6 of the 10 places, ties 1 and loses 3.
- **Epoch count.** The curve is flat from about epoch 9 on, so a fixed 12 epochs is trained and the last epoch is kept.

**Results.**

| Data | Metric | Before (COCO yolo11n) | After stage 1 |
|---|---|---|---|
| public training places, **cross-validation** (10 places) | mAP50, mean over places | 0.31 | **0.42** |
| public **test** places (3 places, 454 images) | mAP50, mean over places | 0.43 | **0.53** |
| sample.mp4 val frames (never trained on), input 640 | AP50 | 0.25 | **0.58** |

Stage 1 is the large first step on this camera; stage 2 closes the rest.

### 2.2 Person detector, stage 2: fine-tuning on sample.mp4

**Training.** Stage 2 fine-tunes stage 1 on the 26 labelled frames of the sample.mp4 train blocks, each with 19 rotated copies (520 images; boxes recomputed from their inscribed ellipse): imgsz 640, backbone frozen (10 layers), AdamW lr 3e-4 with cosine decay, 20 epochs. The epoch is chosen on the 5 labelled val-block frames (epoch 17); the 4 test-block frames are never used for training or any choice. It is written to a separate `person_det.pt`; stage 1 is kept.

**Results.**

| Data | Metric | Before (stage 1) | After stage 2 |
|---|---|---|---|
| sample.mp4 **val** blocks (5 frames, 112 people) | AP50 | 0.58 | **0.96** |
| sample.mp4 **test** blocks (4 frames, 89 people) | AP50 | 0.50 | **0.95** |

**Stage 2 is specialised to this camera.** On the public test places it falls from 0.53 to 0.19 mAP50, so stage 1 is kept as the general model and stage 2 is a separate file.

Share of his frames with a person box (IoU ≥ 0.5, conf ≥ 0.25, `staff_coverage.csv`):

| Model | seated at the rim | walking | back to the seat | seated, val + test blocks only |
|---|---|---|---|---|
| COCO | 0.00 | 0.60 | 0.04 | 0 / 76 |
| stage 1 | 0.09 | 0.96 | 0.68 | 0 / 76 |
| stage 2 | **0.84** | **0.96** | **0.82** | **67 / 76** |

Stage 1 hardly finds him while he sits at the rim of the image; stage 2, trained on this camera, finds him in 84 % of those frames, also in the held-out blocks. All 76 held-out seated frames come before the first name-tag sighting, so they are not part of the answer.

### 2.3 Name-tag detector (`src/name_tag`)

**Design.**

- **Crop.** Every detected person is rotated about his centre so that the outward radius points up (head up, chest below), then cut out at 192 px, close to the native resolution.
- **Detector.** A YOLO11n detector with one class (`name_tag`) runs on the chest region (154 × 106 px) of the crop. The tag is about 16 × 10 px there. Training data: the training-split positives with their tag boxes, the name-tagged staff member with the tag hidden and every other person (2954) as background images. All of them are used, not a random subset: two random subsets of 1000 from nearly the same pool gave test AP 0.996 and 0.909, and the val split cannot tell such models apart (both val AP 1.000, see below). The tag score of a person is the confidence of the best tag box. No horizontal flips: the tag is always on the same side of the chest.

**Choosing the model (`outputs/name_tag/compare.csv`).** Three kinds of models were compared on the same crops. Choices were made on the val split; the test split was used once to report.

| Model | val AP | test AP | test: name-tagged staff member ranked first when the tag is visible | test: same person with the tag hidden / others above threshold |
|---|---|---|---|---|
| yolo11n-cls features + logistic regression | 0.951 | 0.964 | 10 / 10 | 5 / 51, 0 / 542 |
| DINOv2-S features + logistic regression | 0.966 | 0.964 | 10 / 10 | 2 / 51, 0 / 542 |
| **YOLO tag detector, real tags (chosen)** | **1.000** | 0.933 | 9 / 10 | **1 / 51, 0 / 542** |
| YOLO tag detector, 10 real tags | 1.000 | 0.935 | 9 / 10 | 1 / 51, 0 / 542 |

The threshold keeps 90 % of the val positives.

- **Choice.** The tag detector is the only model that separates every val crop (AP 1.000) and it is chosen on val. On test the logistic-regression heads are ahead in AP (0.964 vs 0.933): the detector barely fires on 5 test positives in two short stretches (frames 464–466 and 941–942, score 0–0.3), and the only negative it scores high is the name-tagged staff member himself with the tag hidden (frame 932, 0.74). It gives no other person a score above 0.00 on val or test, which is what the tracker needs: a tag reward can only go to him.
- **Few-shot.** The tag detector with only 10 real tags is as good as with all 70 usable ones (test AP 0.935 vs 0.933). The 10 are each used 7 times so that positives and the 3296 negatives keep the ratio of the full set; used once, the detector learns to fire on nothing (AP at chance). The feature + logistic-regression heads reach val AP ≈ 0.89–0.97 from 5 positives on. A small fixed object in a fixed place on the chest needs few examples once the crop is normalised.

**Results.** AP over person crops; before training a random ranking scores the share of positives.

| Data | Before training | After training |
|---|---|---|
| name-tag **val** crops (694, 19 with a tag) | 0.03 | **1.00** |
| name-tag **test** crops (623, 30 with a tag) | 0.05 | **0.93** |

## 3. Tracking the target

### 3.1 Algorithm: lock-and-track (`src/tracking/lock_track.py`, offline)

One globally optimal path is found through all detections with conf ≥ 0.1 (Viterbi, forward and reversed pass). There is no heuristic ID stitching: the output is a single global path.

- **Link costs.** Motion (constant velocity or stop / turn; moves up to 0.25 box sizes per frame are free, larger moves cost quadratically, hard gate), size ratio, HSV colour against a slowly updated template, exclusivity (jumping onto a spot another person occupied, or an identity swap), and up to 14 skipped frames.
- **Name-tag reward.** A tag score above 0.5 is rewarded. This is the lock: nothing else says who the name-tagged staff member is.
- **Learned appearance (self-trained, no labels).** After the first pass, frames tied to tag evidence (extended from tag frames while the margin is high, stopped at the first close encounter) teach his whole-person look; the log-odds are added as a reward, over 3 iterations.
- **Ambiguity and lock rule.** The reversed pass gives the margin to the best path through any other person; below 2 the frame is `ambiguous`. Identity is reported from the first path frame with tag score ≥ 0.6 on.
- **Path start.** Frames before the path starts cost 0.1 each, frames after its end 0.5 (the cost of a missed frame). The identity is unknown until the tag is seen, so the path may begin at the first tag sighting instead of being pinned to whoever is visible at frame 0.

The tag thresholds (0.5 reward, 0.6 lock) were set from the val-split score distribution: all 19 val positives score above 0.6 and no other person scores above 0.00; the only negative above 0.5 is the name-tagged staff member himself with the tag hidden (one val crop, 0.54), so the reward still goes to the right person. The start cost (0.1 per frame before the path) was chosen on the train + val blocks: charging those frames as much as a missed frame (0.5) pins the path to whoever is visible at frame 0 and delays the lock.

### 3.2 Results: final answer with each person model

Same name-tag detector and tracker settings, only the person model changes. A frame is correct when the centre error is ≤ 30 px.

| After the lock | stage 1: recall / precision | **stage 2: recall / precision** | stage 2 median error |
|---|---|---|---|
| lock frame | 335 | 321 (tag first visible at 320) | – |
| train blocks | 0.839 / 0.823 | **0.947 / 0.929** | 3.8 px |
| val blocks | 0.947 / 0.939 | **0.965 / 0.956** | 5.8 px |
| **test blocks** | **0.991 / 0.982** | 0.973 / 0.965 | 4.3 px |
| **all frames** | 0.891 / 0.879 | **0.956 / 0.943** | 4.2 px |

Val and test blocks fall in the walking phases, where stage 1 already finds the name-tagged staff member: stage 2 is 2 frames ahead on the val blocks (109 vs 107 of 113) and 2 frames behind on the test blocks (110 vs 112 of 113). Stage 2 wins overall because only it follows him back to his seat (a train-block phase).

| Phase (stage 2) | Recall | Median error |
|---|---|---|
| seated at the rim (from the lock, 321–349) | 0.862 | 6.7 px |
| white shirt, walking | 0.940 | 6.0 px |
| black jacket, walking | 0.982 | 3.4 px |
| back to the seat (1250–1340) | **0.866** (stage 1: 0.000) | 4.3 px |

- **While he walks** (frames 350–1249) the track is right in 94–98 % of the frames with a median error of 3–6 px.
- **Back to the seat.** At frames 1250–1268 he walks fast back to his chair past seated people (about 300 px in 16 frames) and the detector finds him only weakly. The path slips in this stretch (1252–1267) and once more at 1300–1307, but comes back to him: 71 of the 82 frames are right. With stage 1 the path stays on a seated person and never recovers.
- **The return is fragile.** Whether the path comes back depends on small differences between trained models. Two stage-2 detectors and two tag detectors trained on nearly the same data were crossed: 3 of the 4 pairs follow him back (0.866), one pair stays on a seated person (0.024; overall 0.888 instead of 0.95). The walking phases change by at most a few frames between the pairs. A model that is retrained can lose this phase.
- **What is left: short slips.** After the lock 44 frames point at the wrong person and 14 report him where he is not in view. They are short: 18 single frames, 9 runs of 2–3 frames, the longest 8 frames. They fall at close encounters (median distance from him to the nearest other person 40 px, against 99 px in correct frames) and are spread over the phases (seated 4, white shirt 20, jacket 14, back to the seat 20).
- **`ambiguous` marks part of the return.** 74 frames are `ambiguous`, 71 of them in the return to the seat; 65 are right and 9 are wrong (1262–1267, 1304–1307). The other 49 slips are reported as `track` / `interp`, so dropping `ambiguous` frames removes few mistakes and loses correct frames.

### 3.3 Speed

On an RTX 3050 Ti Laptop GPU (4 GB), tracking on the CPU:

| Step | Time |
|---|---|
| Person detection (imgsz 640, one frame at a time) | 12–15 ms / frame (median) |
| Name-tag detector + appearance features (batches of 64 crops) | ≈ 0.8 + 1.1 ms / person |
| Tracking (offline, 4 passes) | 2–5 ms / frame preparation + 31–43 ms / frame solving |

## 4. Visualisation

### 4.1 Four-panel video (`python main.py visualize`)

`outputs/pipeline_4panel.mp4` shows every stage of the pipeline side by side, frame by frame
(`--show --start 340` opens a live window instead: space = pause, n = next frame, q = quit):

1. **Original video**, with frame number and time.
2. **Person detection**: every person box (conf ≥ 0.25) and the count.
3. **Name-tag recognition**: every person's tag score; boxes with score ≥ 0.6 are green, and the inset shows the head-up chest crop of the best-scoring person with the detected tag box.
4. **Name-tagged staff member**: the locked box, its (x, y) and the trajectory since the lock; before the first tag sighting the panel says it is waiting for the tag.

[![four-panel video, frames 300–450: the lock at frame 321](docs/figures/pipeline_4panel.gif)](docs/figures/pipeline_4panel.mp4)

Frames 300–450, around the lock at frame 321; click for the whole video ([docs/figures/pipeline_4panel.mp4](docs/figures/pipeline_4panel.mp4)).

### 4.2 Trajectory against the ground truth (`python main.py analyze`)

x and y of the box centre over time: ground truth against the prediction (coloured by `state`), with ticks where the name tag is seen. After frame 1250 he walks back to his seat; the prediction leaves the ground truth only briefly (1252–1267, 1300–1307) and follows him to the seat, mostly as `ambiguous` (3.2).

![trajectory](docs/figures/trajectory.png)

### 4.3 Model report (`python main.py report`)

Before / after training on the validation and test sets for every stage (the numbers of 2.1–2.3 and 3.2):

![val and test](docs/figures/val_test.png)

Losses per epoch. Blue = training set, orange = validation set; the dashed line is the epoch that was kept.

![training curves](docs/figures/training_curves.png)

- **Stage 1** has no validation set (the epoch count is fixed); its last row shows the cross-validation mean over places with the range of the 4 folds. The training losses fall steadily over all 12 epochs and the cross-validation score is flat at 0.41–0.42 from epoch 8 on.
- **Stage 2.** Training and validation losses fall together and stay close; val mAP50 is flat at 0.95–0.96 from epoch 9 on and epoch 17 is kept. No sign of overfitting.
