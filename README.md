# CAD-to-Robot: from a CAD file to a detected real part, without manual labelling

**Status: work in progress.** A part designed in code was 3D-printed, and a detector trained **only on synthetic images rendered from its CAD file** finds the real part in **19 of 19** test photos, with **zero false detections**. Next: robot pick with a Franka arm in simulation.

<p align="center">
  <img src="docs/synth_v5_sample.png" width="32%" alt="Synthetic training image (v5): the CAD V-block in a randomised scene">
  <img src="docs/real_v5_two_blocks.jpg" width="32%" alt="v5 on a real photo: both printed V-blocks found, bushing ignored">
  <img src="docs/real_v5_ignores_cube.jpg" width="32%" alt="v5 on a real photo: V-block found, puzzle cube ignored">
</p>
<p align="center"><em>Left: synthetic training image rendered from the CAD file. Middle: real photo, both printed V-blocks (yellow and black) found, the similar yellow bushing ignored. Right: V-block found, the puzzle cube from earlier experiments ignored. No real image was used for training.</em></p>

## The problem

Programming and commissioning are a large share of a robot system's cost, and every new part needs new vision training data, usually hundreds of photos labelled by hand. This project tests a faster path: **CAD file -> automatically labelled synthetic images -> detector -> robot**, with every step measured on real hardware.

## Pipeline

```
CAD part (code) -> 3D print (real part)
       |
       +-> Isaac Sim synthetic scenes (randomised, auto-labelled) -> YOLO detector -> real-photo test
                                                                              -> (next) robot pick in simulation, then real arm
```

## Headline result: CAD V-block (v5)

The test part is a **V-block** (30 x 50 x 25 mm), designed in Python (`scripts/00_make_part.py`) and printed in yellow and black. A **flanged bushing** in the same yellow plastic serves as a look-alike distractor.

Real test: a USB webcam fixed about 45 cm above a table, looking steeply down, like a work-cell camera. Near-duplicate photos are removed automatically (`scripts/05_eval_real.py`), leaving 19 unique photos.

| Test | Result |
| --- | --- |
| V-block found (unique photos) | **19 / 19** |
| False detections (bushing, toy figure, puzzle cube, table) | **0** |
| Scenes with both V-blocks: both found | 2 / 2 (training only ever showed one part per scene) |
| Synthetic validation (100 images): precision / recall / mAP50 / mAP50-95 | 0.998 / 0.97 / 0.99 / 0.942 |
| Inference | 3.7 ms per image (RTX 3060 laptop) |

**What made it work:**
- **The camera matches the deployment.** A first version followed the part from 0.45-1.4 m away: the V-block was only 11-40 px in the images. A fixed "cell camera" (45 cm, 75 deg tilt, small random jitter) makes it ~55-60 px and matches how a real cell is built.
- **The test camera must match too.** An earlier test with a laptop webcam at a low, oblique angle (30-50 deg) found the part in 21 of 27 photos; all misses were low side views that training never covered. With the webcam mounted like the training camera: 19 of 19.
- **Lessons from the cube experiments below:** textures everywhere so "detailed" is not a shortcut, mostly plain part colours, random stable poses (upright, upside down, on its side, on its end), box clutter, and dark scenes.

**Limits (honest):** 19 unique photos on one white table is a small test set; more photos with dim light and other backgrounds are planned. 2D boxes alone are not enough to grasp: the robot step needs position and orientation.

## How we got here: four cube versions

Before the CAD part, a 5-6 cm patterned puzzle cube was used to develop the method (29 unique real photos, 10 of them very dark). Each version removed one shortcut the model had learned:

| Run | Change | Real photos: cube found | Extra wrong boxes | Plain-cube recall |
| --- | --- | --- | --- | --- |
| v1 | grey cube, fixed camera | 0 / 29 | 8 photos with wrong boxes only | - |
| v2 | random colours, distractors, lighting, camera pose | 8 / 29 | 0 | 0.98 |
| v3 | textured part (tiles, letters, flowers), dark scenes | 29 / 29 | 15 photos | 0.75 |
| v4 | textures on floor, table and clutter; plain part 25% | 21 / 29 (conf 0.15) | **0** | 0.968 |

- **Synthetic scores say almost nothing about real performance:** all versions score ~0.99 mAP50 on their own synthetic images.
- v3 learned "the only detailed object = part" and boxed clutter; tested on the older plain-cube images, its recall fell to 0.75. **Checking new models on old data** became a fixed step.
- v4 removed both problems. Its remaining misses (faces with one continuous picture, cube in the image corner) were understood, but **I stopped tuning on the same 29 photos** to avoid fitting the test set, and moved to a plain CAD part, which is closer to real factory parts.

## Synthetic validation (own validation sets, 100 images each)

| Run | Training data | Precision | Recall | mAP50 | mAP50-95 | Training | Inference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | 500 grey cubes, fixed camera, 50 epochs | 1.00 | 1.00 | 0.995 | 0.954 | 3.2 min | 4.5 ms |
| v2 | 1000 randomised cubes, 80 epochs | 0.999 | 0.98 | 0.985 | 0.936 | 8.9 min | 3.8 ms |
| v3 | 1000 textured cubes, dark scenes | 0.99 | 1.00 | 0.995 | 0.951 | 8.9 min | 3.3 ms |
| v4 | 1000: textures everywhere, plain part 25%, box clutter | 0.999 | 1.00 | 0.995 | 0.937 | 8.9 min | 3.6 ms |
| v5 | 1000: CAD V-block, stable poses, bushing distractor, cell camera | 0.998 | 0.97 | 0.99 | 0.942 | ~9 min | 3.7 ms |

## The parts, designed in code

`scripts/00_make_part.py` builds both parts with numpy only, as watertight meshes (STL in mm for printing, OBJ in metres for Isaac Sim):

- **V-block** (30 x 50 x 25 mm): side profile with a 90 deg V-groove, relief slot and chamfers, extruded 50 mm.
- **Flanged bushing** (diameter 40 x 30 mm, 12 mm bore): half cross-section revolved around the axis, like a lathe.

Every size is a setting, so a new part variant is one edit away.

## How the synthetic scenes are built (v5)

- **The CAD file is loaded directly** and rested on the table in a random stable pose, computed from the mesh so it never floats or sinks.
- **Two looks per object:** part, table, floor and clutter boxes each have a texture material and a plain material; every frame picks one. Textures are drawn with Pillow (`01_make_textures.py`, `01_make_bg_textures.py`).
- **Look-alike distractor:** the bushing appears in half the frames, unlabelled.
- **Cell camera:** height, tilt, direction and aim point are settings, with small random jitter; the part lies anywhere in a 30 x 30 cm work area, so it also appears near the image edges.

## Tools

NVIDIA Isaac Sim 6.2 with Omniverse Replicator, USD (meshes, UVs, UsdPreviewSurface materials), Ultralytics YOLO11, PyTorch 2.11 with CUDA, numpy, Pillow. Laptop with RTX 3060 (6 GB) and 16 GB RAM: 1000 images render in about 6-8 minutes, training takes about 9 minutes.

## Repository structure

```
cad/                             Part models (STL for printing, OBJ for Isaac Sim) and preview
scenes/                          Work cell with Franka arm and the V-block, built in the Isaac Sim GUI
scripts/00_make_part.py          Designs the V-block and the flanged bushing -> STL + OBJ
scripts/01_make_textures.py      Cube-face texture atlases (tiles, letters, flowers)
scripts/01_make_bg_textures.py   Background textures (wood, tiles, speckle, packaging, ...)
scripts/02_generate_data*.py     Synthetic data: v1-v4 (cube), v5 (CAD V-block, cell camera)
scripts/03_check_labels.py       Draws the saved boxes onto images to verify labels
scripts/04_to_yolo.py            Converts Isaac Sim output to a YOLO dataset (90/10 split)
scripts/05_eval_real.py          Tests a model on real photos; counts near-duplicates once
scripts/06_move_duplicates.py    Moves near-duplicate photos out of a test folder
runs/v1/ ... runs/v5/            Training results and trained models (best.pt)
docs/                            Images used in this README
```

## How to run (v5)

```bat
:: Python environment for parts, textures, conversion, training and tests
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics

python scripts\00_make_part.py
python scripts\01_make_textures.py
python scripts\01_make_bg_textures.py

:: Synthetic data with Isaac Sim's Python, then check the labels
C:\isaacsim\python.bat scripts\02_generate_data_v5.py
python scripts\03_check_labels.py

:: Convert, train, test on real photos
python scripts\04_to_yolo.py
yolo detect train data=data\yolo_v5\data.yaml model=yolo11n.pt epochs=80 imgsz=640 batch=16 workers=2 project=runs name=v5
python scripts\05_eval_real.py runs\v5\weights\best.pt data\real_test_vblock
```

## What went wrong and how I fixed it

- **Half-rendered first frames:** the renderer had not converged. Fix: 8 render subframes per capture.
- **Missing labels in 20-40% of images:** the new stage was not Z-up. Found by drawing the labels on the images.
- **539 of 1000 images without the part:** the Replicator camera kept its own rotation. Fix: a plain camera with one transform.
- **A better model that was worse:** v3 improved the real hit rate but lost a quarter of plain cubes. Found by testing on old data.
- **CAD import 100x too small and on its side:** the Isaac Sim importer assumed centimetres and Y-up and added its own scale and rotation. The data script now reads the OBJ itself.
- **Tiny part in the images:** the first v5 camera was too far away (11-40 px boxes). Fix: a fixed cell camera.
- **Inflated test sets, twice:** duplicate photos (copies, double clicks). Fix: an automatic near-duplicate check before every evaluation.

## Next steps

- [ ] More real test photos: dim light, other table surfaces
- [ ] Robot pick in simulation: Franka grasps the V-block, first with its true position, then with the detector (100 trials, success rate)
- [ ] Camera mode "wrist" (camera on the robot hand) next to "cell"
- [ ] Time the full "new part to detector" run with the bushing as the new part
- [ ] Real robot arm, if available

## Author

Venkatesh Vishal Patil, M.Sc. AI & Robotics, Hochschule Hof
