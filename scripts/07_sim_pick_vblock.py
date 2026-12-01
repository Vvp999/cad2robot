"""07_sim_pick_vblock.py - the Franka picks the CAD V-block in Isaac Sim (step 1: true position).

Based on NVIDIA's example standalone_examples/api/isaacsim.robot_motion.examples/manipulation/pick_place.py
(Apache-2.0). The robot, RMPflow motion planner, gripper and pick/place state machine are unchanged.
Everything new is marked with  # NEW cad2robot :
  - the red cube is replaced by the V-block, loaded from cad\\part_a_vblock.obj (the printed part)
  - the pick position is the part's TRUE position from the simulator (no camera yet)
  - the result is printed as SUCCESS / FAIL with the reason, ready for repeated trials later

Run:
    C:\\isaacsim\\python.bat C:\\cad2robot\\scripts\\07_sim_pick_vblock.py
"""
from __future__ import annotations

import math

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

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
    PickPlacePhase,
)
from pxr import Gf, UsdGeom, UsdPhysics, Vt

_ROBOT_PATH = "/World/robot"
_PART_PATH = "/World/VBlock"                                   # NEW cad2robot
_PHYSICS_DT = 1.0 / 60.0

# ---- Settings you can change ----                          # NEW cad2robot
PART_OBJ = r"C:\cad2robot\cad\part_a_vblock.obj"
PICK_XY = (0.45, 0.0)          # where the V-block stands (metres, robot base at 0,0)
PART_YAW = 0.0                 # rotation of the V-block around the vertical axis (degrees)
PLACE_XY = (0.45, 0.35)        # where it should be put down
GRASP_HEIGHT = 0.0125          # grasp at half the part height (25 mm part -> 12.5 mm)
PART_COLOR = (0.95, 0.85, 0.1) # yellow, like the print


def load_obj(path):                                            # NEW cad2robot (same reader as v5)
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


def spawn_vblock(stage):                                       # NEW cad2robot
    """Create the V-block mesh at the pick spot, as a physical object the gripper can hold."""
    verts, faces = load_obj(PART_OBJ)
    mesh = UsdGeom.Mesh.Define(stage, _PART_PATH)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in verts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in faces.reshape(-1)]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*PART_COLOR)]))
    xf = UsdGeom.Xformable(mesh.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(PICK_XY[0], PICK_XY[1], 0.0))   # the mesh's bottom is at z = 0
    xf.AddRotateZOp().Set(PART_YAW)
    part = RigidPrim([_PART_PATH])                              # makes it a rigid body (it can fall, be lifted)
    GeomPrim([_PART_PATH], apply_collision_apis=True)          # gives it a collision shape
    # A moving mesh needs a convex collision shape; the hull fills the V-groove, which is fine
    # because the fingers grip the outer sides.
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")
    return part


def make_goal(pick, place):
    names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
    return mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=names,
            positions=(names, wp.array([pick, place], dtype=wp.float32, device="cpu")),
        )
    )


def make_controller(scenario):
    """Unchanged from NVIDIA's example (Franka, joint gripper)."""
    cumotion_robot = load_cumotion_supported_robot(scenario.robot_config.name)
    tool_frame = scenario.robot_config.tool.controller_frame
    arm = RmpFlowController(
        cumotion_robot=cumotion_robot,
        cumotion_world_interface=scenario.world_interface,
        robot_joint_space=scenario.joint_space,
        robot_site_space=scenario.site_space,
        tool_frame=tool_frame,
    )
    g = scenario.robot_config.gripper
    arguments = {
        "robot_joint_space": scenario.joint_space,
        "joint_names": g.joint_names,
        "open_positions": g.open_positions,
        "closed_positions": g.closed_positions,
        "position_tolerance": g.position_tolerance,
        "velocity_tolerance": g.velocity_tolerance,
        "minimum_close_fraction": g.minimum_close_fraction,
    }
    return PickPlaceController(
        arm_controller=arm,
        gripper_open_controller=JointGripperController(**arguments, command=GripperCommand.OPEN),
        gripper_close_controller=JointGripperController(**arguments, command=GripperCommand.CLOSE),
        robot_site_space=scenario.site_space,
        tool_frame=tool_frame,
        controller_to_grasp_position=scenario.robot_config.tool.controller_to_grasp_position,
        controller_to_grasp_orientation=scenario.robot_config.tool.controller_to_grasp_orientation,
        grasp_orientation=scenario.robot_config.grasp_orientation,
        approach_height=0.20,
    )


def main():
    SimulationManager.setup_simulation(dt=_PHYSICS_DT, device="cpu")
    scenario = ManipulationScenario("franka", robot_prim_path=_ROBOT_PATH)
    scenario.setup_scene()

    stage = omni.usd.get_context().get_stage()
    part = spawn_vblock(stage)                                 # NEW cad2robot

    # NEW cad2robot: the part is left out of the planner's obstacle list (the gripper must reach it)
    scenario.initialize_world_binding(exclude_prim_paths=(_PART_PATH,))
    controller = make_controller(scenario)
    goal = make_goal((PICK_XY[0], PICK_XY[1], GRASP_HEIGHT), (PLACE_XY[0], PLACE_XY[1], GRASP_HEIGHT))

    simulation_app.update()
    app_utils.play()
    simulation_app.update()

    t = 0.0
    if not controller.reset(scenario.read_robot_state(), goal, t=t):
        raise RuntimeError(controller.failure_reason or "PickPlaceController reset failed.")

    max_height = 0.0
    last_phase = None
    while simulation_app.is_running() and not controller.is_done and not controller.failed:
        simulation_app.update()
        if app_utils.is_playing() and SimulationManager.is_simulating():
            t += _PHYSICS_DT
            scenario.sync_world()
            desired = controller.forward(scenario.read_robot_state(), goal, t)
            if desired is None:
                raise RuntimeError(controller.failure_reason or "PickPlaceController returned no command.")
            scenario.apply_robot_state(desired)
            if controller.phase is not last_phase:                     # NEW cad2robot: show progress
                print(f"[{t:5.1f} s] phase: {controller.phase.name}")
                last_phase = controller.phase
            max_height = max(max_height, float(part.get_world_poses()[0].numpy()[0, 2]))

    # Let the part come to rest, then judge the result         # NEW cad2robot
    for _ in range(60):
        simulation_app.update()
    final = part.get_world_poses()[0].numpy()[0]
    off = math.hypot(final[0] - PLACE_XY[0], final[1] - PLACE_XY[1])
    lifted = max_height > 0.05
    placed = off < 0.05
    print("\n================ RESULT ================")
    print(f"controller: {'done' if controller.is_done else 'FAILED: ' + str(controller.failure_reason)}")
    print(f"part lifted to {max_height * 100:.1f} cm (needs > 5 cm): {'yes' if lifted else 'NO'}")
    print(f"part ends {off * 100:.1f} cm from the place target (needs < 5 cm): {'yes' if placed else 'NO'}")
    print("SUCCESS" if (controller.is_done and lifted and placed) else "FAIL")
    print("========================================")

    for _ in range(180):                                      # keep the window open 3 s to look
        simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
