"""08_sim_pick_trials.py - repeated pick trials of the CAD V-block (true position, no camera yet).

Same robot, planner and pick/place logic as 07 (NVIDIA example, Apache-2.0). New:
  - NUM_TRIALS picks in a row; before each, the V-block is moved to a random spot on the ground,
    with a random rotation and a random stable pose (upright, upside down, on a side, on its end)
  - the gripper does NOT turn to match the part (baseline: "position only, no orientation")
  - every trial is judged (lifted > 5 cm, placed within 5 cm) and written to a CSV file
Test with NUM_TRIALS = 5 first, then set 100.

Run:
    C:\\isaacsim\\python.bat C:\\cad2robot\\scripts\\08_sim_pick_trials.py
Add --headless to run without a window (faster).
"""
from __future__ import annotations

import csv
import math
import os
import random
import sys

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": "--headless" in sys.argv})

import omni.kit.app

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
NUM_TRIALS = 5                       # test with 5, then 100
SEED = 7
PART_OBJ = r"C:\cad2robot\cad\part_a_vblock.obj"
OUT_CSV = r"C:\cad2robot\runs\sim_pick\trials_position_only.csv"
PICK_X = (0.35, 0.55)                # pick area in front of the robot (metres)
PICK_Y = (-0.20, 0.20)
PLACE_XY = (0.45, 0.35)
TRIAL_TIMEOUT = 40.0                 # seconds of simulated time per trial
MIN_GRASP_Z = 0.02                   # NEW: never grasp lower than 2 cm (planner keeps fingers away from the ground)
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


def make_goal(pick, place):
    names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
    return mg.RobotState(sites=mg.SpatialState.from_name(
        spatial_space=names, positions=(names, wp.array([pick, place], dtype=wp.float32, device="cpu"))))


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


def step_physics(n):
    for _ in range(n):
        simulation_app.update()


def main():
    SimulationManager.setup_simulation(dt=_PHYSICS_DT, device="cpu")
    scenario = ManipulationScenario("franka", robot_prim_path=_ROBOT_PATH)
    scenario.setup_scene()
    part = spawn_vblock(omni.usd.get_context().get_stage())
    scenario.initialize_world_binding(exclude_prim_paths=(_PART_PATH,))
    controller = make_controller(scenario)

    simulation_app.update()
    app_utils.play()
    simulation_app.update()

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows, t = [], 0.0
    for trial in range(1, NUM_TRIALS + 1):
        # 1. Put the part at a random spot, in a random pose, and let it settle
        pose, yaw, origin, quat, centre = random_pose()
        part.set_world_poses(positions=[origin.tolist()], orientations=[quat])
        part.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        step_physics(30)
        # true grasp point = where the part's centre really is after settling
        settled = part.get_world_poses()[0].numpy()[0]
        grasp = centre + (settled - origin)
        grasp[2] = max(float(grasp[2]), MIN_GRASP_Z)             # NEW: stay out of the ground safety zone
        goal = make_goal(tuple(map(float, grasp)), (PLACE_XY[0], PLACE_XY[1], float(grasp[2])))

        # 2. Run one pick and place
        reason = ""
        if not controller.reset(scenario.read_robot_state(), goal, t=t):
            reason = controller.failure_reason or "reset failed"
        start, max_h = t, 0.0
        while not reason and simulation_app.is_running() and not controller.is_done and not controller.failed:
            simulation_app.update()
            if app_utils.is_playing() and SimulationManager.is_simulating():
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

        # 3. Judge the trial
        final = part.get_world_poses()[0].numpy()[0]
        off = math.hypot(final[0] - PLACE_XY[0], final[1] - PLACE_XY[1])
        lifted, placed = max_h > 0.05, off < 0.05
        if not reason and not lifted:
            reason = "not lifted (slipped or missed)"
        elif not reason and not placed:
            reason = f"dropped / placed {off * 100:.0f} cm off"
        ok = controller.is_done and lifted and placed and not reason
        rows.append([trial, pose, round(yaw), round(float(grasp[0]), 3), round(float(grasp[1]), 3),
                     round(max_h * 100, 1), round(off * 100, 1), "SUCCESS" if ok else "FAIL", reason])
        done = sum(r[7] == "SUCCESS" for r in rows)
        print(f"Trial {trial:3d}/{NUM_TRIALS}: {pose:11s} yaw {yaw:5.0f}  -> {'SUCCESS' if ok else 'FAIL'} "
              f"{reason}   (so far {done}/{trial})")

    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["trial", "pose", "yaw_deg", "x", "y", "lift_cm", "place_error_cm", "result", "reason"])
        w.writerows(rows)

    # Summary per pose
    print("\n================ SUMMARY ================")
    for name in sorted(set(r[1] for r in rows)):
        sub = [r for r in rows if r[1] == name]
        print(f"{name:11s}: {sum(r[7] == 'SUCCESS' for r in sub)}/{len(sub)}")
    total = sum(r[7] == "SUCCESS" for r in rows)
    print(f"TOTAL      : {total}/{len(rows)} = {100 * total / len(rows):.0f}%")
    print(f"Saved {OUT_CSV}")
    print("=========================================")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
