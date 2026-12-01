"""17_sim_pick_conveyor_physics.py - live cell with NVIDIA's physics conveyor (no scripted motion).

The belt is a real rigid body turned into a conveyor with NVIDIA's create_conveyor_belt
(isaacsim.asset.gen.conveyor): the belt carries each part by friction, so parts can slip or turn a
little, like on a real line. A light barrier (the part's position, as a real sensor would see it)
switches the belt off when the part enters the camera area; the part comes to rest by friction.
Then: camera takes ONE picture -> detector server (13) -> robot picks -> next part.
The true pose used for judging and for the gripper rotation is read AFTER the ride.
Writes runs/sim_pick/conveyor_physics_trials.csv.

Run (watch it; test with 5 parts, then 100):
    C:\\isaacsim\\python.bat C:\\cad2robot\\scripts\\16_sim_pick_conveyor_physics.py --parts 5
"""
from __future__ import annotations

import csv
import json
import socket
import subprocess
import time
import math
import os
import random
import sys

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": "--headless" in sys.argv})

import omni.kit.app
import omni.replicator.core as rep
import omni.physics.tensors as physics_tensors

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.examples", True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import omni.usd
import warp as wp
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import RmpFlowController, load_cumotion_supported_robot
from isaacsim.robot_motion.examples.manipulation import (
    GripperCommand,
    JointGripperController,
    ManipulationScenario,
    PickPlaceController,
)
from pxr import Gf, UsdGeom, UsdPhysics, Vt

_ROBOT_PATH = "/World/robot"
_PART_PATH = "/World/VBlock"
_PHYSICS_DT = 1.0 / 60.0

# ---- Settings you can change ----
ROTATE = True                        # gripper turns to the part (from the simulator)
_unused = "--rotate" in sys.argv     # NEW: turn the gripper to the part's rotation
HOME_EACH = True                    # every cycle starts from home (as in the 100/100 run)
_unused2 = "--home-each" in sys.argv   # every cycle starts from the home pose
NUM_TRIALS = int(sys.argv[sys.argv.index("--parts") + 1]) if "--parts" in sys.argv else 5
SEED = 7
PART_OBJ = r"C:\cad2robot\cad\part_a_vblock.obj"
OUT_CSV = r"C:\cad2robot\runs\sim_pick\conveyor_physics_trials.csv"
IMG_DIR = r"C:\cad2robot\runs\sim_pick\conveyor_physics_images"
SERVER = r"C:\cad2robot\scripts\13_detector_server.py"
PORT = 5055
# NEW in 15: conveyor belt along the y axis, running towards +y
BELT_X = 0.45                        # belt centre line (x)
BELT_WIDTH = 0.16                    # metres
BELT_START_Y, BELT_END_Y = -0.80, 0.10
BELT_SPEED = 0.20                    # m/s
BELT_TOP = 0.02                      # belt surface 2 cm above the floor (parts must not touch the floor)
TRAVEL_TIMEOUT = 10.0                # seconds; if the part does not arrive, it counts as a jam
STOP_Y = (-0.15, 0.05)               # the belt stops somewhere here (camera area), like a light barrier
LANE = 0.03                          # parts lie up to +-3 cm off the belt centre line
MODEL = r"C:\cad2robot\runs\v5\weights\best.pt"
VENV_PY = r"C:\cad2robot\.venv\Scripts\python.exe"
CONF = 0.25
# Cell camera, same numbers as the v5 training data
CAM_HEIGHT = 0.45
CAM_TILT = 75.0
FOCAL_MM, APERTURE_MM, RES = 18.0, 20.955, 640
PICK_X = (0.35, 0.55)                # pick area in front of the robot (metres)
PICK_Y = (-0.20, 0.10)
PLACE_XY = (0.45, 0.35)
TRIAL_TIMEOUT = 40.0                 # seconds of simulated time per trial
MIN_GRASP_Z = 0.015                  # NEW: never grasp lower than 1.5 cm (fingertips stay above the ground)
PART_COLOR = (0.95, 0.85, 0.1)
# Stable poses (rotation about X, rotation about Y) and how often they occur, as in data v5
POSES = [((0, 0), 4), ((180, 0), 1), ((0, 90), 1), ((0, -90), 1), ((90, 0), 1)]
POSE_NAMES = {(0, 0): "upright", (180, 0): "upside_down", (0, 90): "side", (0, -90): "side",
              (90, 0): "on_end"}

random.seed(SEED)


def load_obj(path):
    verts, faces = [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(p) for p in parts[1:4]])
            elif parts[0] == "f":
                faces.append([int(p.split("/")[0]) - 1 for p in parts[1:4]])
    return np.array(verts), np.array(faces)


VERTS, FACES = load_obj(PART_OBJ)


def spawn_vblock(stage):
    mesh = UsdGeom.Mesh.Define(stage, _PART_PATH)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in VERTS]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(FACES)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in FACES.reshape(-1)]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*PART_COLOR)]))
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.45, 0.0, 0.0))
    part = RigidPrim([_PART_PATH])
    GeomPrim([_PART_PATH], apply_collision_apis=True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")
    return part


def random_pose():
    """Random stable pose. Returns (pose name, position of the mesh origin, quaternion wxyz,
    grasp point = centre of the part's bounding box)."""
    (rx, ry) = random.choices([p for p, _ in POSES], [w for _, w in POSES])[0]
    yaw = random.uniform(0, 360)
    # X first, then Y, then Z (Gf multiplies in the order the rotations are applied)
    rot = (Gf.Rotation(Gf.Vec3d(1, 0, 0), rx) * Gf.Rotation(Gf.Vec3d(0, 1, 0), ry)
           * Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
    m = np.array(Gf.Matrix3d(rot))                         # row-vector convention: v' = v @ m
    rotated = VERTS @ m
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    x, y = random.uniform(*PICK_X), random.uniform(*PICK_Y)
    origin = np.array([x, y, -lo[2]])                      # lift so the lowest point touches the ground
    centre = origin + (lo + hi) / 2                        # middle of the part in the world
    q = rot.GetQuat()
    quat = [q.GetReal(), *q.GetImaginary()]
    return POSE_NAMES[(rx, ry)], yaw, origin, quat, centre


def quat_mul(a, b):
    """Multiply two quaternions (w, x, y, z): first rotate by b, then by a."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def gripper_orientation(part_yaw, base_orientation):
    """NEW: the default top-down grasp, turned about the vertical axis by the part's rotation.
    Both sides of the V-block (30 and 50 mm) fit between the fingers (80 mm), so a quarter turn
    is as good as no turn: only -45..+45 degrees are needed, which keeps the wrist away from its limit."""
    yaw = ((part_yaw + 45.0) % 90.0) - 45.0                   # NEW in 10: at most 45 degrees
    half = math.radians(yaw) / 2
    return quat_mul([math.cos(half), 0.0, 0.0, math.sin(half)], list(base_orientation))


def make_goal(pick, place, orientation=None):
    names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
    kwargs = {"spatial_space": names,
              "positions": (names, wp.array([pick, place], dtype=wp.float32, device="cpu"))}
    if orientation is not None:                                # NEW: same gripper rotation for pick and place
        kwargs["orientations"] = (names, wp.array([orientation, orientation], dtype=wp.float32, device="cpu"))
    return mg.RobotState(sites=mg.SpatialState.from_name(**kwargs))


def make_controller(scenario):
    cumotion_robot = load_cumotion_supported_robot(scenario.robot_config.name)
    tool_frame = scenario.robot_config.tool.controller_frame
    arm = RmpFlowController(cumotion_robot=cumotion_robot, cumotion_world_interface=scenario.world_interface,
                            robot_joint_space=scenario.joint_space, robot_site_space=scenario.site_space,
                            tool_frame=tool_frame)
    g = scenario.robot_config.gripper
    a = {"robot_joint_space": scenario.joint_space, "joint_names": g.joint_names,
         "open_positions": g.open_positions, "closed_positions": g.closed_positions,
         "position_tolerance": g.position_tolerance, "velocity_tolerance": g.velocity_tolerance,
         "minimum_close_fraction": g.minimum_close_fraction}
    return PickPlaceController(
        arm_controller=arm,
        gripper_open_controller=JointGripperController(**a, command=GripperCommand.OPEN),
        gripper_close_controller=JointGripperController(**a, command=GripperCommand.CLOSE),
        robot_site_space=scenario.site_space, tool_frame=tool_frame,
        controller_to_grasp_position=scenario.robot_config.tool.controller_to_grasp_position,
        controller_to_grasp_orientation=scenario.robot_config.tool.controller_to_grasp_orientation,
        grasp_orientation=scenario.robot_config.grasp_orientation, approach_height=0.20)


def send_home(scenario):
    """NEW in 10: put the arm straight back into its home pose (from NVIDIA's robots.py)."""
    art = scenario.articulation
    names = list(art.dof_names)
    valid = [i for i, kind in enumerate(art.dof_types) if kind != physics_tensors.DofType.Invalid]
    q = art.get_dof_positions().numpy()[0].copy()
    for name, value in scenario.robot_config.default_joint_positions:
        q[names.index(name)] = value
    art.set_dof_positions([q[valid]], dof_indices=valid)
    art.set_dof_velocities([np.zeros(len(valid))], dof_indices=valid)
    art.set_dof_position_targets([q[valid]], dof_indices=valid)


def step_physics(n):
    for _ in range(n):
        simulation_app.update()



# ---------------- NEW in 11: camera ----------------
def make_camera(stage, target):
    """Fixed cell camera looking at 'target' from the +x side, 45 cm above the table, 75 deg down."""
    cam = UsdGeom.Camera.Define(stage, "/World/CellCam")
    cam.GetFocalLengthAttr().Set(FOCAL_MM)
    cam.GetHorizontalApertureAttr().Set(APERTURE_MM)
    cam.GetVerticalApertureAttr().Set(APERTURE_MM)          # square image, square pixels
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    back = CAM_HEIGHT / math.tan(math.radians(CAM_TILT))
    eye = Gf.Vec3d(target[0] + back, target[1], CAM_HEIGHT)
    world = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(target[0], target[1], 0.0), Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(world)
    rp = rep.create.render_product("/World/CellCam", (RES, RES))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(rp)
    return world, rgb


def pixel_to_table(u, v, cam_world, plane_z):
    """Turn a pixel into a point on the horizontal plane z = plane_z (pinhole camera model).
    USD cameras look along -Z, with +X right and +Y up in the image."""
    f_px = RES * FOCAL_MM / APERTURE_MM                     # focal length in pixels
    d_cam = Gf.Vec3d((u - RES / 2) / f_px, -(v - RES / 2) / f_px, -1.0)
    origin = cam_world.ExtractTranslation()
    d = cam_world.TransformDir(d_cam)
    s = (plane_z - origin[2]) / d[2]
    return np.array([origin[0] + s * d[0], origin[1] + s * d[1]])


def capture(rgb, path):
    from PIL import Image
    rep.orchestrator.step(rt_subframes=8)
    data = rgb.get_data()
    Image.fromarray(np.asarray(data)[:, :, :3]).save(path)



# ---------------- NEW in 14: talk to the detector server ----------------
def start_detector():
    """Start 13_detector_server.py in the training venv and wait until it says READY."""
    proc = subprocess.Popen([VENV_PY, SERVER, MODEL, str(CONF)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:                                    # wait for the model to load
        print("  detector:", line.strip(), flush=True)
        if line.startswith("READY"):
            break
    else:
        raise RuntimeError("Detector server did not start (see the lines above)")
    sock = socket.create_connection(("127.0.0.1", PORT), timeout=60)
    return proc, sock, sock.makefile("rw")


def detect(stream, path):
    """Send one picture path, get one answer back."""
    stream.write(path + "\n")
    stream.flush()
    return json.loads(stream.readline())


def run_pick(scenario, controller, part, goal, settled, t):
    """One pick and place (same as in 10). Returns (reason, max lift, final position, time)."""
    reason = ""
    if not controller.reset(scenario.read_robot_state(), goal, t=t):
        reason = controller.failure_reason or "reset failed"
    start, max_h, loops = t, 0.0, 0
    while not reason and simulation_app.is_running() and not controller.is_done and not controller.failed:
        simulation_app.update()
        loops += 1
        if loops > TRIAL_TIMEOUT / _PHYSICS_DT * 3:            # FIX: give up even if the sim stopped moving
            reason = "stuck (simulation not advancing)"
            break
        if not app_utils.is_playing():                         # FIX: restart the simulation if it was paused
            app_utils.play()
            continue
        if SimulationManager.is_simulating():
            t += _PHYSICS_DT
            scenario.sync_world()
            desired = controller.forward(scenario.read_robot_state(), goal, t)
            if desired is None:
                reason = controller.failure_reason or "no command"
                break
            scenario.apply_robot_state(desired)
            max_h = max(max_h, float(part.get_world_poses()[0].numpy()[0, 2]) - float(settled[2]))
            if t - start > TRIAL_TIMEOUT:
                reason = "timeout"
    if controller.failed and not reason:
        reason = controller.failure_reason or "controller failed"
    step_physics(60)
    return reason, max_h, part.get_world_poses()[0].numpy()[0], t


def place_part(part, origin, quat):
    if not app_utils.is_playing():                             # FIX
        app_utils.play()
    part.set_world_poses(positions=[origin.tolist()], orientations=[quat])
    part.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
    step_physics(30)
    return part.get_world_poses()[0].numpy()[0]



# ---------------- NEW in 16: NVIDIA physics conveyor ----------------
_BELT_PATH = "/World/ConveyorBelt"


def spawn_conveyor(stage):
    """A solid belt (kinematic rigid body with collision) + NVIDIA's conveyor graph on it."""
    from isaacsim.asset.gen.conveyor import create_conveyor_belt
    length = BELT_END_Y - BELT_START_Y
    c = UsdGeom.Cube.Define(stage, _BELT_PATH)
    c.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(BELT_X, (BELT_START_Y + BELT_END_Y) / 2, BELT_TOP / 2))
    xf.AddScaleOp().Set(Gf.Vec3f(BELT_WIDTH, length, BELT_TOP))
    c.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(0.12, 0.12, 0.13)]))
    prim = c.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr().Set(True)   # belt itself does not move
    node = create_conveyor_belt(stage, prim)
    inputs = [a.GetName() for a in node.GetAttributes() if a.GetName().startswith("inputs:")]
    print("Conveyor node inputs:", inputs, flush=True)
    return node


def set_conveyor(node, on, before_play=False):
    """Switch the belt on (BELT_SPEED along +y) or off.
    FIX in 17: while the simulation runs, the conveyor graph ignores plain USD changes; its inputs must be
    set through OmniGraph (og.Controller). Before Play, the USD value is what the graph starts with."""
    import omni.graph.core as og
    path = str(node.GetPath())
    values = {"inputs:enabled": bool(on), "inputs:velocity": float(BELT_SPEED if on else 0.0),
              "inputs:direction": (0.0, 1.0, 0.0)}
    for name, value in values.items():
        attr = node.GetAttribute(name)
        if attr:
            attr.Set(Gf.Vec3f(*value) if name.endswith("direction") else value)     # USD (start value)
        if not before_play:
            try:
                og.Controller.set(og.Controller.attribute(f"{path}.{name}"), value)  # running graph
            except Exception as exc:                                                  # show, don't hide
                print(f"  could not set {name} via OmniGraph: {exc}", flush=True)


def part_state(part, quat0, yaw0):
    """Read the part's REAL pose: centre of its bounding box and its current yaw (after the ride)."""
    pos, q = part.get_world_poses()
    pos, q = pos.numpy()[0], q.numpy()[0]
    rot = Gf.Rotation(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))
    m = np.array(Gf.Matrix3d(rot))
    pts = VERTS @ m
    centre = pos + (pts.min(axis=0) + pts.max(axis=0)) / 2
    # yaw change: follow one body direction that was horizontal at the start
    rot0 = Gf.Rotation(Gf.Quatd(float(quat0[0]), Gf.Vec3d(*map(float, quat0[1:]))))
    m0 = np.array(Gf.Matrix3d(rot0))
    b = np.array([1.0, 0.0, 0.0]) @ m0.T                       # body vector that pointed along world x
    w1 = b @ m
    yaw = yaw0 + math.degrees(math.atan2(w1[1], w1[0]))
    return pos, centre, yaw


def convey_part(part, node, origin, quat):
    """Drop the part at the start of the belt and let the conveyor carry it until the light barrier."""
    stop_y = random.uniform(*STOP_Y)
    start = np.array([BELT_X + random.uniform(-LANE, LANE), BELT_START_Y + 0.05, origin[2] + BELT_TOP + 0.002])
    part.set_world_poses(positions=[start.tolist()], orientations=[quat])
    part.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
    step_physics(20)                                           # let it land on the belt
    set_conveyor(node, True)
    y_start = float(part.get_world_poses()[0].numpy()[0, 1])
    steps, arrived = 0, False
    while steps < TRAVEL_TIMEOUT / _PHYSICS_DT:
        if not app_utils.is_playing():
            app_utils.play()
        simulation_app.update()
        steps += 1
        y = float(part.get_world_poses()[0].numpy()[0, 1])
        if steps == int(1.0 / _PHYSICS_DT):                    # after 1 s: is the belt carrying it?
            print(f"  belt check: part moved {100 * (y - y_start):.1f} cm in 1 s "
                  f"(expected ~{100 * BELT_SPEED:.0f} cm)", flush=True)
        if y >= stop_y:                                        # light barrier
            arrived = True
            break
    set_conveyor(node, False)
    step_physics(60)                                           # part comes to rest by friction
    return arrived


def main():
    SimulationManager.setup_simulation(dt=_PHYSICS_DT, device="cpu")
    scenario = ManipulationScenario("franka", robot_prim_path=_ROBOT_PATH)
    scenario.setup_scene()
    stage = omni.usd.get_context().get_stage()
    part = spawn_vblock(stage)
    belt_node = spawn_conveyor(stage)                          # NEW in 16
    set_conveyor(belt_node, False, before_play=True)           # FIX in 17: direction + speed known before Play
    ground = tuple(str(p.GetPath()) for p in stage.Traverse() if "ground" in str(p.GetPath()).lower())
    scenario.initialize_world_binding(exclude_prim_paths=(_PART_PATH, _BELT_PATH) + ground)
    controller = make_controller(scenario)
    work_centre = ((PICK_X[0] + PICK_X[1]) / 2, (PICK_Y[0] + PICK_Y[1]) / 2)
    cam_world, rgb = make_camera(stage, work_centre)
    rep.orchestrator.set_capture_on_play(False)
    os.makedirs(IMG_DIR, exist_ok=True)

    print("Starting the detector server ...", flush=True)
    proc, sock, stream = start_detector()                      # loaded ONCE, before the cell starts

    simulation_app.update()
    app_utils.play()
    simulation_app.update()

    rows, t = [], 0.0
    try:
        for k in range(1, NUM_TRIALS + 1):
            cycle_start = time.perf_counter()
            # 1. A new part arrives: dropped on the belt, CARRIED BY THE CONVEYOR to the light barrier
            pose, yaw0, origin, quat, centre = random_pose()
            arrived = convey_part(part, belt_node, origin, quat)   # NEW in 16
            settled, true_centre, yaw = part_state(part, quat, yaw0)
            if not arrived:
                rows.append([k, pose, round(yaw0), "", "", "", "", "", "",
                             round(time.perf_counter() - cycle_start, 1), "FAIL", "conveyor jam (did not arrive)"])
                print(f"Part {k:3d}/{NUM_TRIALS}: {pose:11s} -> FAIL conveyor jam", flush=True)
                continue
            # 2. The camera takes ONE picture
            path = os.path.join(IMG_DIR, f"part_{k:03d}.png")
            capture(rgb, path)
            if not app_utils.is_playing():                     # rendering can pause the sim; keep it running
                app_utils.play()
            # 3. The detector finds the part (live, milliseconds)
            ans = detect(stream, path)
            if ans["box"] is None:
                rows.append([k, pose, round(yaw), "", ans["ms"], "", "", "", "",
                             round(time.perf_counter() - cycle_start, 1), "FAIL", "not detected"])
                print(f"Part {k:3d}/{NUM_TRIALS}: {pose:11s} detect {ans['ms']:5.1f} ms -> FAIL not detected", flush=True)
                continue
            x0, y0, x1, y1 = ans["box"]
            xy = pixel_to_table((x0 + x1) / 2, (y0 + y1) / 2, cam_world, float(true_centre[2]))
            err_mm = 1000 * math.hypot(xy[0] - true_centre[0], xy[1] - true_centre[1])
            # 4. The robot picks at the detected position
            z = max(float(true_centre[2]), BELT_TOP + MIN_GRASP_Z)
            goal = make_goal((float(xy[0]), float(xy[1]), z), (PLACE_XY[0], PLACE_XY[1], z),
                             gripper_orientation(yaw, scenario.robot_config.grasp_orientation))
            reason, max_h, final, t = run_pick(scenario, controller, part, goal, settled, t)
            off = math.hypot(final[0] - PLACE_XY[0], final[1] - PLACE_XY[1])
            lifted, placed = max_h > 0.05, off < 0.05
            if not reason and not lifted:
                reason = "not lifted (slipped or missed)"
            elif not reason and not placed:
                reason = f"dropped / placed {off * 100:.0f} cm off"
            ok = controller.is_done and lifted and placed and not reason
            send_home(scenario)
            step_physics(60)
            cycle = time.perf_counter() - cycle_start
            rows.append([k, pose, round(yaw), round(ans["conf"], 2), ans["ms"], round(err_mm, 1),
                         round(max_h * 100, 1), round(off * 100, 1), ans["boxes"], round(cycle, 1),
                         "SUCCESS" if ok else "FAIL", reason])
            print(f"Part {k:3d}/{NUM_TRIALS}: {pose:11s} detect {ans['ms']:5.1f} ms  conf {ans['conf']:.2f}  "
                  f"error {err_mm:4.1f} mm  cycle {cycle:5.1f} s -> {'SUCCESS' if ok else 'FAIL'} {reason}",
                  flush=True)
    finally:
        try:
            stream.write("QUIT\n")
            stream.flush()
        except OSError:
            pass
        sock.close()
        proc.terminate()

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "pose", "yaw_deg", "confidence", "detect_ms", "camera_error_mm", "lift_cm",
                    "place_error_cm", "num_boxes", "cycle_s", "result", "reason"])
        w.writerows(rows)

    det = [r for r in rows if r[5] != ""]
    total = sum(r[10] == "SUCCESS" for r in rows)
    print("\n================ SUMMARY ================", flush=True)
    print(f"detected      : {len(det)}/{len(rows)}")
    if det:
        print(f"detect time   : mean {np.mean([r[4] for r in det]):.1f} ms")
        print(f"camera error  : mean {np.mean([r[5] for r in det]):.1f} mm, max {np.max([r[5] for r in det]):.1f} mm")
    print(f"cycle time    : mean {np.mean([r[9] for r in rows]):.1f} s per part (simulation on this laptop)")
    print(f"picks         : {total}/{len(rows)} = {100 * total / len(rows):.0f}%")
    print(f"Saved {OUT_CSV}")
    print("=========================================", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
