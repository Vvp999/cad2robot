"""02_generate_data_v5.py - v5: the CAD part (V-block) instead of the cube.

Same scene randomisation as v4 (textured floor/table, box clutter, dark scenes), plus:
  - the part is loaded from cad\\part_a_vblock.obj (the same file that was 3D-printed)
  - it lies in a random stable pose: upright, upside down, on its side, on its end
  - mostly plain colours (like the printed parts), sometimes textured
  - the flanged bushing (cad\\part_b_bushing.obj) appears as a distractor: plain plastic, NOT the target
  - a fixed cell camera (45 cm above the table, 75 deg down) with small jitter; the part lies
    anywhere in a 30 x 30 cm work area, so it also appears near the image edges
Everything new compared to v4 is marked with  # NEW v5
Run with Isaac Sim's Python:
    C:\\isaacsim\\python.bat scripts\\02_generate_data_v5.py
"""
import glob
import math
import os
import random

import numpy as np                                                     # NEW v5

from isaacsim import SimulationApp
simulation_app = SimulationApp(launch_config={"headless": False})

import carb.settings
import omni.usd
import omni.replicator.core as rep
import isaacsim.core.experimental.utils.stage as stage_utils
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

# ---- Settings you can change ----
NUM_FRAMES = 1000                      # test with 20, then set to 1000
OUT_DIR = r"C:\cad2robot\data\v5"                                      # NEW v5
PART_OBJ = r"C:\cad2robot\cad\part_a_vblock.obj"                       # NEW v5: the target part
DISTRACTOR_OBJ = r"C:\cad2robot\cad\part_b_bushing.obj"                # NEW v5: similar part, not the target
TEXTURE_DIR = r"C:\cad2robot\data\textures"
BG_TEXTURE_DIR = r"C:\cad2robot\data\bg_textures"
TABLE_TOP_Z = 0.2
NUM_DISTRACTORS = 5
NUM_BOXES = 6
PART_TEXTURED_SHARE = 0.25           # NEW v5: the part is mostly plain now (like printed parts)
BUSHING_SHARE = 0.5                  # NEW v5: how often the bushing is in the scene
TABLE_TEXTURED_SHARE = 0.5
FLOOR_TEXTURED_SHARE = 0.6
UV_SCALE = 8.0                       # NEW v5: texture repeats every 1/8 m on the CAD parts

# NEW v5: fixed cell camera, like a real work cell - with small random jitter between images
WORK_CENTER = (0.55, 0.0)            # middle of the work area on the table (x, y in metres)
WORK_HALF = 0.15                     # the part is placed within +-15 cm of the middle (30 x 30 cm area)
CAM_HEIGHT = 0.45                    # camera height above the table top (metres)
CAM_TILT = 75.0                      # degrees down from horizontal (90 = straight down)
CAM_AZIMUTH = 0.0                    # direction the camera looks from (0 = from the +x side)
JITTER_POS = 0.05                    # +- metres on camera position and height
JITTER_ANGLE = 10.0                  # +- degrees on tilt and direction

# Stable resting poses of the V-block: (rotation about X, rotation about Y) in degrees, with weights
VBLOCK_POSES = [((0, 0), 4),         # upright, groove on top (most common)
                ((180, 0), 1),       # upside down, groove facing the table
                ((0, 90), 1),        # on its side
                ((0, -90), 1),       # on the other side
                ((90, 0), 1)]        # standing on its end
BUSHING_POSES = [((0, 0), 3), ((180, 0), 1), ((90, 0), 1)]   # flange down, flange up, lying


def add_ops(prim):
    """Give an object its own move / rotate / scale controls."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    return (xf.AddTranslateOp(opSuffix="c2r"),
            xf.AddRotateXYZOp(opSuffix="c2r"),
            xf.AddScaleOp(opSuffix="c2r"))


def rand_color(min_v=0.0):
    return Gf.Vec3f(random.uniform(min_v, 1), random.uniform(min_v, 1), random.uniform(min_v, 1))


def set_color(prim, color):
    pv = UsdGeom.Gprim(prim).CreateDisplayColorPrimvar()
    pv.SetInterpolation(UsdGeom.Tokens.constant)
    pv.Set(Vt.Vec3fArray([color]))


def make_box_mesh(path, uv_mode="tile", repeat=1.0):
    """Box mesh for table, floor and clutter boxes (as in v4)."""
    h = 0.5
    faces = [
        [(h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h)],
        [(-h, h, -h), (-h, -h, -h), (-h, -h, h), (-h, h, h)],
        [(h, h, -h), (-h, h, -h), (-h, h, h), (h, h, h)],
        [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)],
        [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)],
        [(h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h)],
    ]
    normals = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    points, uvs, nrm = [], [], []
    for f, corners in enumerate(faces):
        points += corners
        uvs += [(0, 0), (repeat, 0), (repeat, repeat), (0, repeat)]
        nrm += [normals[f]] * 4
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(24))))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in nrm]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs]))
    return mesh.GetPrim()


# NEW v5: read an OBJ file (our own simple format: "v x y z" and "f a b c" lines, metres)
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


# NEW v5: turn the OBJ triangles into a USD mesh, with flat normals and box-projected UVs
def make_cad_mesh(path, verts, faces):
    corners = verts[faces].reshape(-1, 3)                               # 3 corners per triangle
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    normals = np.repeat(n, 3, axis=0)
    # UVs: project each triangle onto the plane it faces most (like wrapping paper around a box)
    uvs = []
    for c, nrm in zip(corners, normals):
        axis = int(np.argmax(np.abs(nrm)))
        u, v = [(1, 2), (0, 2), (0, 1)][axis]
        uvs.append((c[u] * UV_SCALE, c[v] * UV_SCALE))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in corners]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(corners)))))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in normals]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs]))
    return mesh.GetPrim()


# NEW v5: how far below its centre an object reaches after a rotation (so it sits exactly on the table)
def lowest_z(verts, rx, ry):
    ax, ay = math.radians(rx), math.radians(ry)
    rot_x = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    rot_y = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rotated = verts @ (rot_y @ rot_x).T                                # X first, then Y (rotation about Z
    return rotated[:, 2].min()                                         # does not change the height)


def pick_pose(poses):
    return random.choices([p for p, _ in poses], [w for _, w in poses])[0]


def make_texture_material(path, wrap):
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    roughness = surface.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    roughness.Set(0.5)
    st_reader = UsdShade.Shader.Define(stage, path + "/StReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, path + "/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    file_input = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat, file_input, roughness


def make_plain_material(path):
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    roughness = surface.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    roughness.Set(0.5)
    color = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat, color, roughness


class Look:
    """Each object has a texture material AND a plain material; each frame binds one (as in v4)."""
    def __init__(self, prim, name, wrap):
        self.binding = UsdShade.MaterialBindingAPI.Apply(prim)
        self.tex_mat, self.tex_file, self.tex_rough = make_texture_material(f"/World/Looks/{name}Tex", wrap)
        self.plain_mat, self.plain_color, self.plain_rough = make_plain_material(f"/World/Looks/{name}Plain")

    def textured(self, path, roughness=0.5):
        self.tex_file.Set(Sdf.AssetPath(path))
        self.tex_rough.Set(roughness)
        self.binding.Bind(self.tex_mat)

    def plain(self, color, roughness=0.5):
        self.plain_color.Set(color)
        self.plain_rough.Set(roughness)
        self.binding.Bind(self.plain_mat)


def plain_part_color():
    """Grey/black/white 40% of the time (like metal and plastic), otherwise any colour."""
    if random.random() < 0.4:
        v = random.uniform(0.03, 0.9)
        return Gf.Vec3f(v, v, v)
    return rand_color()


# ---- 0. Files ----
atlases = sorted(glob.glob(os.path.join(TEXTURE_DIR, "atlas_*.png")))
bg_textures = sorted(glob.glob(os.path.join(BG_TEXTURE_DIR, "bg_*.png")))
for path in (PART_OBJ, DISTRACTOR_OBJ):                                # NEW v5
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}. Run scripts\\00_make_part.py first.")
if not atlases or not bg_textures:
    raise SystemExit("Textures missing. Run 01_make_textures.py and 01_make_bg_textures.py first.")
part_verts, part_faces = load_obj(PART_OBJ)                            # NEW v5
bush_verts, bush_faces = load_obj(DISTRACTOR_OBJ)
size = part_verts.max(axis=0) - part_verts.min(axis=0)
print(f"Part size: {size[0]*1000:.0f} x {size[1]*1000:.0f} x {size[2]*1000:.0f} mm, "
      f"{len(part_faces)} triangles")                                  # should say 30 x 50 x 25 mm

# ---- 1. Stage ----
stage_utils.create_new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
rep.orchestrator.set_capture_on_play(False)
carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)

# ---- 2. Scene objects ----
rep.functional.create.xform(name="World")
rep.functional.create.dome_light(intensity=500, parent="/World", name="DomeLight")

floor = make_box_mesh("/World/Floor", "tile", repeat=6.0)
floor_t, _, floor_s = add_ops(floor)
floor_t.Set(Gf.Vec3d(0.0, 0.0, -0.005))
floor_s.Set(Gf.Vec3f(6.0, 6.0, 0.01))
floor_look = Look(floor, "Floor", "repeat")

table = make_box_mesh("/World/Table", "tile", repeat=1.0)
table_t, _, table_s = add_ops(table)
table_t.Set(Gf.Vec3d(0.55, 0.0, 0.1))
table_s.Set(Gf.Vec3f(0.8, 1.0, 0.2))
table_look = Look(table, "Table", "repeat")

# NEW v5: the part is the CAD V-block
part_prim = make_cad_mesh("/World/Part", part_verts, part_faces)
rep.functional.modify.semantics(part_prim, {"class": "part"}, mode="add")
part_t, part_r, part_s = add_ops(part_prim)
part_s.Set(Gf.Vec3f(1.0, 1.0, 1.0))                                    # real size, never scaled
part_look = Look(part_prim, "Part", "repeat")

# NEW v5: the bushing, a similar plastic part that must NOT be detected (no label)
bush_prim = make_cad_mesh("/World/Bushing", bush_verts, bush_faces)
bush_t, bush_r, bush_s = add_ops(bush_prim)
bush_s.Set(Gf.Vec3f(1.0, 1.0, 1.0))
bush_look = Look(bush_prim, "Bushing", "repeat")

dome = stage.GetPrimAtPath("/World/DomeLight")
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
_, sun_r, _ = add_ops(sun.GetPrim())

distractors = []
for k in range(NUM_DISTRACTORS):
    kind = random.choice([UsdGeom.Sphere, UsdGeom.Cylinder, UsdGeom.Cone])
    g = kind.Define(stage, f"/World/Distractor{k}")
    g.GetRadiusAttr().Set(0.5)
    if kind is not UsdGeom.Sphere:
        g.GetHeightAttr().Set(1.0)
    distractors.append((g.GetPrim(), *add_ops(g.GetPrim())))

boxes = []
for k in range(NUM_BOXES):
    prim = make_box_mesh(f"/World/Box{k}", "tile", repeat=1.0)
    boxes.append((prim, *add_ops(prim), Look(prim, f"Box{k}", "repeat")))


def box_dims():
    longest = random.uniform(0.06, 0.25)
    shortest = random.uniform(0.015, longest / 2)
    middle = random.uniform(shortest, longest)
    dims = [longest, shortest, middle]
    random.shuffle(dims)
    return dims


def floor_spot():
    while True:
        x, y = random.uniform(-0.6, 1.7), random.uniform(-1.3, 1.3)
        if abs(x - 0.55) > 0.5 or abs(y) > 0.6:
            return x, y


# ---- 3. Camera ----
cam = UsdGeom.Camera.Define(stage, "/World/MyCam")
cam.GetFocalLengthAttr().Set(18.0)
cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp(opSuffix="c2r")
rp = rep.create.render_product("/World/MyCam", (640, 640), name="PartCam")


def place_camera(eye, target):
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cam_op.Set(view.GetInverse())


# ---- 3b. Texture warm-up ----
part_t.Set(Gf.Vec3d(0.55, 0.0, TABLE_TOP_Z - lowest_z(part_verts, 0, 0)))
place_camera((1.0, 0.0, 0.6), (0.55, 0.0, TABLE_TOP_Z))
all_textures = atlases + bg_textures
for k, path in enumerate(all_textures):
    table_look.textured(path)
    for _ in range(3):
        simulation_app.update()
    if (k + 1) % 20 == 0:
        print(f"Warm-up: loaded {k + 1}/{len(all_textures)} textures")

# ---- 4. Writer ----
os.makedirs(OUT_DIR, exist_ok=True)
backend = rep.backends.get("DiskBackend")
backend.initialize(output_dir=OUT_DIR)
writer = rep.writers.get("BasicWriter")
writer.initialize(backend=backend, rgb=True, bounding_box_2d_tight=True)
writer.attach(rp)

# ---- 5. Randomise and capture ----
for i in range(NUM_FRAMES):
    # NEW v5: V-block in a random stable pose, resting exactly on the table
    rx, ry = pick_pose(VBLOCK_POSES)
    px = WORK_CENTER[0] + random.uniform(-WORK_HALF, WORK_HALF)          # NEW v5: inside the work area
    py = WORK_CENTER[1] + random.uniform(-WORK_HALF, WORK_HALF)
    part_r.Set(Gf.Vec3f(rx, ry, random.uniform(0, 360)))
    part_t.Set(Gf.Vec3d(px, py, TABLE_TOP_Z - lowest_z(part_verts, rx, ry)))
    if random.random() < PART_TEXTURED_SHARE:
        part_look.textured(random.choice(bg_textures), random.uniform(0.2, 0.8))
    else:
        part_look.plain(plain_part_color(), random.uniform(0.2, 0.8))

    # NEW v5: bushing distractor, on the table, not touching the part
    img = UsdGeom.Imageable(bush_prim)
    if random.random() < BUSHING_SHARE:
        img.MakeVisible()
        while True:
            bx, by = 0.55 + random.uniform(-0.32, 0.32), random.uniform(-0.42, 0.42)
            if math.hypot(bx - px, by - py) > 0.08:
                break
        brx, bry = pick_pose(BUSHING_POSES)
        bush_r.Set(Gf.Vec3f(brx, bry, random.uniform(0, 360)))
        bush_t.Set(Gf.Vec3d(bx, by, TABLE_TOP_Z - lowest_z(bush_verts, brx, bry)))
        bush_look.plain(plain_part_color(), random.uniform(0.2, 0.8))
    else:
        img.MakeInvisible()

    if random.random() < TABLE_TEXTURED_SHARE:
        table_look.textured(random.choice(bg_textures), random.uniform(0.3, 0.9))
    else:
        table_look.plain(rand_color(0.5) if random.random() < 0.6 else rand_color(), random.uniform(0.3, 0.9))
    if random.random() < FLOOR_TEXTURED_SHARE:
        floor_look.textured(random.choice(bg_textures), random.uniform(0.3, 0.9))
    else:
        floor_look.plain(rand_color(), random.uniform(0.3, 0.9))

    for prim, t, r, s in distractors:
        img = UsdGeom.Imageable(prim)
        if random.random() < 0.7:
            img.MakeVisible()
            while True:
                dx_, dy_ = 0.55 + random.uniform(-0.38, 0.38), random.uniform(-0.48, 0.48)
                if math.hypot(dx_ - px, dy_ - py) > 0.08:                 # NEW v5: never inside the part
                    break
            d = random.uniform(0.02, 0.10)
            s.Set(Gf.Vec3f(d, d, d))
            t.Set(Gf.Vec3d(dx_, dy_, TABLE_TOP_Z + d / 2))
            r.Set(Gf.Vec3f(random.choice([0, 90]), 0, random.uniform(0, 360)))
            set_color(prim, rand_color() if random.random() < 0.7 else Gf.Vec3f(0.03, 0.03, 0.03))
        else:
            img.MakeInvisible()

    for prim, t, r, s, look in boxes:
        img = UsdGeom.Imageable(prim)
        if random.random() < 0.8:
            img.MakeVisible()
            dx, dy, dz = box_dims()
            s.Set(Gf.Vec3f(dx, dy, dz))
            if random.random() < 0.5:
                while True:
                    bx, by = 0.55 + random.uniform(-0.3, 0.3), random.uniform(-0.4, 0.4)
                    if math.hypot(bx - px, by - py) > 0.06 + max(dx, dy) / 2:
                        break
                base_z = TABLE_TOP_Z
            else:
                bx, by = floor_spot()
                base_z = 0.0
            t.Set(Gf.Vec3d(bx, by, base_z + dz / 2))
            r.Set(Gf.Vec3f(0, 0, random.uniform(0, 360)))
            pick = random.random()
            if pick < 0.5:
                look.textured(random.choice(bg_textures), random.uniform(0.2, 0.9))
            elif pick < 0.8:
                look.textured(random.choice(atlases), random.uniform(0.2, 0.9))
            else:
                look.plain(rand_color(), random.uniform(0.2, 0.9))
        else:
            img.MakeInvisible()

    dome.GetAttribute("inputs:intensity").Set(10 ** random.uniform(math.log10(8), math.log10(1500)))
    dome.GetAttribute("inputs:color").Set(rand_color(0.75))
    sun.GetIntensityAttr().Set(0.0 if random.random() < 0.4 else random.uniform(0, 2500))
    sun_r.Set(Gf.Vec3f(random.uniform(20, 70), 0.0, random.uniform(0, 360)))

    # NEW v5: fixed cell camera with small jitter (the part is NOT followed by the camera)
    tilt = math.radians(min(88.0, CAM_TILT + random.uniform(-JITTER_ANGLE, JITTER_ANGLE)))
    az = math.radians(CAM_AZIMUTH + random.uniform(-JITTER_ANGLE, JITTER_ANGLE))
    height = CAM_HEIGHT + random.uniform(-JITTER_POS, JITTER_POS)
    target = (WORK_CENTER[0] + random.uniform(-JITTER_POS, JITTER_POS),
              WORK_CENTER[1] + random.uniform(-JITTER_POS, JITTER_POS), TABLE_TOP_Z)
    back = height / math.tan(tilt)                                     # how far the camera sits back
    eye = (target[0] + back * math.cos(az), target[1] + back * math.sin(az), TABLE_TOP_Z + height)
    place_camera(eye, target)

    for _ in range(3):
        simulation_app.update()

    print(f"Frame {i + 1}/{NUM_FRAMES}")
    rep.orchestrator.step(rt_subframes=8)

rep.orchestrator.wait_until_complete()
writer.detach()
rp.destroy()
simulation_app.close()
