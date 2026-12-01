# CAD-to-Robot: from a CAD file to a detected real part, without manual labelling

**Status: work in progress.** A part designed in code was 3D-printed. A detector trained **only on synthetic images rendered from its CAD file** finds the real part in **19 of 19** test photos with **zero false detections**, and in a simulated live cell, where parts arrive one by one, **camera -> detector -> Franka pick succeeds for 96 of 100 parts**, with a camera position error of **1.0 mm** and **24 ms** per detection. Next: a physics conveyor, ROS 2 and a real arm.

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

## Robot pick in simulation: 100 / 100

<p align="center"><img src="docs/sim_pick.gif" width="70%" alt="Franka arm picking the CAD V-block in Isaac Sim"></p>

A Franka arm in Isaac Sim picks the same V-block (loaded from the CAD file) and places it at a target, 100 times in a row. Before each trial the part gets a random position in a 20 x 30 cm area, a random rotation and a random stable pose (upright, upside down, on its side, on its end). The robot gets the part's true position from the simulator for now; the detector replaces that in the next step.

Robot control builds on NVIDIA's pick-and-place example (cuMotion RMPflow motion planner, pick/place state machine); `scripts/10_sim_pick.py` adds the CAD part, randomised trials, judging (lifted > 5 cm, placed within 5 cm) and a CSV log.

| Step | Result | What I learned |
| --- | --- | --- |
| First trials | 2 / 5 | The hand stopped 2 cm above the 25 mm tall part: the planner keeps the fingers away from the ground |
| Planner ignores the ground plane | 19 / 20 | Turning the gripper to the part's rotation mattered less than I expected (both sides fit the gripper) |
| 100 trials | 85 / 100 | One planner error left the arm twisted, and every later trial failed: a chain failure |
| Home reset after a failure | 92 / 100 | All 8 failures were in the approach move; **every grasp that was attempted held (92 / 92)** |
| Pick zone moved away from the place spot | 93 / 100 | Hypothesis tested and **rejected**: distance to the place spot was not the cause |
| Failures clustered at the far edge of the work area (15 / 15) -> each cycle starts from the home pose | **100 / 100** | The reactive planner struggled with the long move from the place pose to far parts |

**Honest limits:** the home move is an instant reset in simulation (a real robot needs about a second for it); the robot knows the true part position; physics and planner are NVIDIA's defaults. Per-trial results: `runs/sim_pick/`.

## Full chain in simulation: camera -> detector -> robot, 95 / 100

<p align="center"><img src="docs/sim_camera_view.png" width="40%" alt="What the simulated cell camera sees: the V-block on the table, seen from 45 cm above"></p>

The robot no longer gets the part's position from the simulator. A fixed cell camera (45 cm above the table, 75 deg tilt, the same setup as the v5 training data and the real webcam test) takes a picture, the v5 detector finds the V-block, and the box centre is turned into a table position by intersecting the camera ray with the table plane (pinhole camera model). The Franka picks there (`scripts/12_sim_pick_vision.py`).

| Measure | Result (100 random poses) |
| --- | --- |
| Part detected | 95 / 100 |
| Camera position error (detected vs. true centre) | **1.0 mm mean, 2.3 mm max** |
| Successful picks | **95 / 100** |
| Picks of detected parts | **95 / 95** (even a 0.37 confidence detection was enough) |

**The 5 misses:** two are poses where the V-block, seen from above, is just a plain yellow rectangle (upside down, on its side). That is exactly what the box-shaped distractors in training looked like, and the model had learned that such boxes are *not* the part. Two misses lie on a white grid-line crossing; one is a plain miss. Next fixes to try: a lower camera tilt so the V-profile is visible, and distractors that do not share the V-block's proportions.

**Limits (version 1 of the chain):** x/y come from the camera; the grasp height and gripper rotation still come from the simulator. Pictures are captured first and detected in one batch (the detector runs in a separate Python environment); each part is put back into the identical pose before its pick, so the robot sees exactly the scene that was detected. A live, picture-by-picture loop is the next step.

## Live cell: parts arrive one by one, 96 / 100

In a real cell, parts arrive one at a time, and each one is seen, detected and picked before the next arrives. The batch run above was rebuilt into exactly that loop:

```
new part arrives -> camera takes ONE picture -> detector finds it -> robot picks -> next part
```

The detector runs as a small **server** (`scripts/13_detector_server.py`) that loads the model once and answers each picture over a local network port. Starting Python for every picture took about 5 s; the server answers in milliseconds. `scripts/14_sim_pick_live.py` runs the cell and measures every cycle.

| Measure | Result (100 parts) |
| --- | --- |
| Detected | 96 / 100 |
| Detection time per picture | **23.5 ms** (GPU shared with the running simulation) |
| Camera position error | 1.0 mm mean, 2.2 mm max |
| Cycle time per part | 10.4 s (almost all robot motion; detection is under 1 % of the cycle) |
| Successful picks | **96 / 100**, i.e. **96 / 96** of the detected parts |

The 4 misses are the same poses as in the batch run, so the live loop changes nothing about accuracy; it makes the system work the way a production cell does.

**Conveyor (in progress):** a first version with a belt (`scripts/15_sim_pick_conveyor.py`) brings each part from outside the camera view into the cell and stops it in the camera area; 5 / 5 parts were detected (28.7 ms, 1.2 mm error) and picked, although the detector never saw a belt in training. In that version the part is moved along the belt by the script. The next version uses NVIDIA's physics conveyor, where the belt carries the part by friction (`scripts/16-17_*`, not working yet: the belt does not move the part).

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
scripts/07_sim_pick_vblock.py    One simulated pick of the CAD V-block (first test)
scripts/08-10_sim_pick*.py       Repeated sim pick trials; 10 is the final version
scripts/11-12_sim_pick_vision.py Full chain: camera -> v5 detector -> pick; 12 is the robust version
scripts/13_detector_server.py    Keeps the detector loaded; answers one picture at a time (local port)
scripts/14_sim_pick_live.py      Live cell: parts arrive one by one, measures detection and cycle time
scripts/15_sim_pick_conveyor.py  Live cell with a belt (part moved by the script)
scripts/16-17_*conveyor_physics  Physics conveyor (work in progress)
runs/sim_pick/                   Per-trial CSV logs of the sim pick runs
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

:: Robot pick in simulation (100 trials), then the full chain with the camera and detector
C:\isaacsim\python.bat scripts\10_sim_pick.py --trials 100 --rotate --home-each
C:\isaacsim\python.bat scripts\12_sim_pick_vision.py --trials 100

:: Live cell (starts the detector server by itself)
C:\isaacsim\python.bat scripts\14_sim_pick_live.py --parts 100
```

## What went wrong and how I fixed it

- **Half-rendered first frames:** the renderer had not converged. Fix: 8 render subframes per capture.
- **Missing labels in 20-40% of images:** the new stage was not Z-up. Found by drawing the labels on the images.
- **539 of 1000 images without the part:** the Replicator camera kept its own rotation. Fix: a plain camera with one transform.
- **A better model that was worse:** v3 improved the real hit rate but lost a quarter of plain cubes. Found by testing on old data.
- **CAD import 100x too small and on its side:** the Isaac Sim importer assumed centimetres and Y-up and added its own scale and rotation. The data script now reads the OBJ itself.
- **Tiny part in the images:** the first v5 camera was too far away (11-40 px boxes). Fix: a fixed cell camera.
- **Robot hand stopped 2 cm above the part:** NVIDIA's controller accepts 1.5 cm position error, and the planner kept the fingers clear of the ground. Found by reading the controller source. Fix: the ground plane is ignored by the planner.
- **One failure ruined all later trials:** the arm was left in a twisted pose. Fix: reset to the home pose.
- **A 100-trial run that hung for an hour:** the simulation stopped playing during the long detector pause, and the script waited forever (its log stayed empty because Python buffers output written to a file). Fix: restart the simulation automatically, a step limit per trial, and unbuffered progress output.
- **Inflated test sets, twice:** duplicate photos (copies, double clicks). Fix: an automatic near-duplicate check before every evaluation.

## Next steps

- [ ] More real test photos: dim light, other table surfaces
- [x] Robot pick in simulation with the true part position: 100 / 100
- [x] Robot pick in simulation with the detector: 95 / 100, camera error 1.0 mm
- [ ] Rotation and height from the image too (not from the simulator)
- [x] Live loop: parts one by one, detector as a persistent server: 96 / 100, 23.5 ms per picture
- [ ] Physics conveyor (belt carries the part by friction)
- [ ] Detector as a ROS 2 node
- [ ] Camera mode "wrist" (camera on the robot hand) next to "cell"
- [ ] Time the full "new part to detector" run with the bushing as the new part
- [ ] Real robot arm, if available

## Author

Venkatesh Vishal Patil, M.Sc. AI & Robotics, Hochschule Hof
