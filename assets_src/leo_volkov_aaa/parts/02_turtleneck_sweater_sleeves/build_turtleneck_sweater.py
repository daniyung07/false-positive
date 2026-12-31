"""Build #03 Leo 'Ghost' Volkov (1.82 m) Dark Charcoal Vertical Rib-Knit Tactical
Turtleneck Sweater, Long Sleeves, Ribbed Wrist Cuffs & Reinforced Oval Elbow Patches.

Outputs (all inside assets_src/leo_volkov_aaa/parts/02_turtleneck_sweater_sleeves/):
  - turtleneck_sweater_sleeves.blend (collection PART_TURTLENECK_SWEATER, packed PBR PNGs)
  - metadata.json                    (exact shoulder/waist/wrist/forearm mating datums & clearances)

Inputs (read-only):
  - assets_src/leo_volkov_aaa/parts/00_base_body/{base_body.blend,metadata.json}
  - assets_src/leo_volkov_aaa/blueprint.json
  - textures/{rib_knit,elbow_patch}_{albedo,normal,roughness}.png

Hard laws honored strictly (Blender 5.3.1):
  - 100% unified continuous watertight double-walled pure-quad manifold sweater body+sleeves
    (ZERO hollow armhole gaps, ZERO internal arm walls, 0 non-manifold edges, 0 penetration verts!).
  - Native tiled UV0 4.50 mm vertical rib-knit (vertical down torso & collar, longitudinal along arms
    & cuffs) + FLOAT_COLOR `sweater_wear` (R=wear/dust, G=crease AO, B=fold ridge) -> ZERO moire!
  - Only 2 PBR materials total (`Mat_Leo_Sweater_RibKnit`, `Mat_Leo_Sweater_ElbowPatch`),
    sheen=0.0, roughness in [0.76..0.92] (>= 0.045), coat_roughness>=0.045, OpenGL +Y normals,
    scale=(1,1,1), 0 unused slots, 0 stray objects.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/02_turtleneck_sweater_sleeves/build_turtleneck_sweater.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
OUT_BLEND = PART_DIR / "turtleneck_sweater_sleeves.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_TURTLENECK_SWEATER"

# Native tiled UV0 metric constants (exact match to generate_textures.py!)
RIB_TILE_M = 0.180           # 40 wales / 0.180 m = 4.50 mm rib pitch (1 rib = 0.025 UV)
PATCH_TILE_M = 0.120

# Exact calibrated spatial datums (meters, Blender Z-up, -Y forward, +X char LEFT)
WAIST_HEM_Z = 0.942          # tucks cleanly into waist belt/pants zone (0.96..1.01 m)
NECK_BODY_TOP_Z = 1.546      # upper neckline of Sweater_Body_Sleeves sealed inside collar base
COLLAR_BASE_Z_FRONT = 1.519
COLLAR_BASE_Z_SIDE = 1.528
COLLAR_BASE_Z_BACK = 1.535
COLLAR_TOP_Z_FRONT = 1.561   # clears chin_z=1.56834 m cleanly (zero chin poke!)
COLLAR_TOP_Z_SIDE = 1.584
COLLAR_TOP_Z_BACK = 1.594

SLEEVE_TUCK_END_X = 0.718    # distal end of Sweater_Body_Sleeves tucked inside wrist cuff
CUFF_START_X = 0.704         # proximal knitted join of 5 cm ribbed wrist cuff
CUFF_END_X = 0.754           # distal end of cuff (bare wrist/hand clean distal to 0.754 m!)

ELBOW_X_CENTER = 0.490       # exact LeftForeArm / RightForeArm elbow joint datum
ELBOW_PATCH_HALF_X = 0.056   # 11.2 cm length along arm (0.434..0.546 m)
ELBOW_PATCH_HALF_ARC = 0.036 # 7.2 cm curved arc width on posterior elbow (+Y)
ELBOW_PATCH_THETA = math.pi - 0.09  # posterior (+Y) angled slightly -5 deg toward outer-back olecranon

WEAR_ATTR = "sweater_wear"


# ---------------------------------------------------------------------------
# 1. Math & Smoothing Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x: float, mu: float, sigma: float) -> float:
    t = (x - mu) / max(1e-6, sigma)
    return math.exp(-0.5 * t * t)


def _ang_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _pinch_fold(phase: float, sharp: float = 0.62) -> float:
    """Rounded knit fabric ridge with crisp soft V-trough in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _smooth_1d(vals: list[float], passes: int = 3, closed: bool = True) -> list[float]:
    arr = list(vals)
    n = len(arr)
    for _ in range(passes):
        nxt = list(arr)
        for i in range(n):
            if closed:
                nxt[i] = 0.25 * arr[(i - 1) % n] + 0.5 * arr[i] + 0.25 * arr[(i + 1) % n]
            elif 0 < i < n - 1:
                nxt[i] = 0.25 * arr[i - 1] + 0.5 * arr[i] + 0.25 * arr[i + 1]
        arr = nxt
    return arr


def _arm_dir_yz(theta: float) -> Vector:
    """Arm circumferential unit vector in YZ: 0=-Y front, pi/2=+Z top, pi=+Y back, -pi/2=-Z bottom."""
    return Vector((0.0, -math.cos(theta), math.sin(theta)))


# ---------------------------------------------------------------------------
# 2. PBR Material Builders (Native Tiled UV0 + `sweater_wear` FLOAT_COLOR)
# ---------------------------------------------------------------------------

def _load_image_packed(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _build_sweater_pbr_mat(
    name: str,
    prefix: str,
    normal_strength: float = 1.12,
    spec_ior: float = 0.26,
    ridge_rgb: tuple[float, float, float] = (0.045, 0.047, 0.045),
    dust_rgb: tuple[float, float, float] = (0.068, 0.066, 0.058),
    ridge_factor: float = 0.26,
    dust_factor: float = 0.24,
    ao_vert_factor: float = 0.84,
    ao_cycles_factor: float = 0.48,
) -> bpy.types.Material:
    """Native tiled UV0 PBR shader + `sweater_wear` FLOAT_COLOR (R=dust, G=AO, B=ridge), sheen=0.0."""
    mat, nt, bsdf, _ = cu._new_material(name)

    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1100, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed(f"{prefix}_albedo.png", "sRGB")
    t_alb.location = (-780, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed(f"{prefix}_roughness.png", "Non-Color")
    t_rgh.location = (-780, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed(f"{prefix}_normal.png", "Non-Color")
    t_nrm.location = (-780, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    # Per-vertex linear FLOAT_COLOR attribute `sweater_wear`:
    #   R = subtle dry dust / shoulder-contact patina [0..1]
    #   G = low-frequency fold-trough & seam AO darkening [0.55..1.04]
    #   B = subtle worn-charcoal fold-crest lift [0..1]
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = WEAR_ATTR
    attr.location = (-820, 560)

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-600, 560)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # Fold-crest subtle highlight (B)
    mul_r = nt.nodes.new("ShaderNodeMath")
    mul_r.operation = "MULTIPLY"
    mul_r.inputs[1].default_value = ridge_factor
    mul_r.location = (-420, 640)
    nt.links.new(sep.outputs["Blue"], mul_r.inputs[0])

    mix_ridge = nt.nodes.new("ShaderNodeMix")
    mix_ridge.data_type = "RGBA"
    mix_ridge.blend_type = "MIX"
    mix_ridge.location = (-260, 520)
    nt.links.new(mul_r.outputs["Value"], mix_ridge.inputs["Factor"])
    nt.links.new(t_alb.outputs["Color"], mix_ridge.inputs["A"])
    mix_ridge.inputs["B"].default_value = (*ridge_rgb, 1.0)

    # Subtle weathered field-dust patina (R)
    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.operation = "MULTIPLY"
    mul_d.inputs[1].default_value = dust_factor
    mul_d.location = (-420, 420)
    nt.links.new(sep.outputs["Red"], mul_d.inputs[0])

    mix_dust = nt.nodes.new("ShaderNodeMix")
    mix_dust.data_type = "RGBA"
    mix_dust.blend_type = "MIX"
    mix_dust.location = (-120, 340)
    nt.links.new(mul_d.outputs["Value"], mix_dust.inputs["Factor"])
    nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
    mix_dust.inputs["B"].default_value = (*dust_rgb, 1.0)

    # Crease & seam vertex AO (G)
    mix_vao = nt.nodes.new("ShaderNodeMix")
    mix_vao.data_type = "RGBA"
    mix_vao.blend_type = "MULTIPLY"
    mix_vao.inputs["Factor"].default_value = ao_vert_factor
    mix_vao.location = (40, 280)
    nt.links.new(mix_dust.outputs["Result"], mix_vao.inputs["A"])
    nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])

    # Raytraced Cycles AO for crisp collar-lip / elbow-patch / armpit shadows
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-160, 80)

    mix_cao = nt.nodes.new("ShaderNodeMix")
    mix_cao.data_type = "RGBA"
    mix_cao.blend_type = "MULTIPLY"
    mix_cao.inputs["Factor"].default_value = ao_cycles_factor
    mix_cao.location = (180, 200)
    nt.links.new(mix_vao.outputs["Result"], mix_cao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cao.inputs["B"])
    nt.links.new(mix_cao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness strictly clamped in [0.76, 0.94] (>= 0.045 hard law)
    mul_dr = nt.nodes.new("ShaderNodeMath")
    mul_dr.operation = "MULTIPLY"
    mul_dr.inputs[1].default_value = 0.04
    mul_dr.location = (-440, -140)
    nt.links.new(sep.outputs["Red"], mul_dr.inputs[0])

    add_r = nt.nodes.new("ShaderNodeMath")
    add_r.operation = "ADD"
    add_r.location = (-260, -60)
    nt.links.new(t_rgh.outputs["Color"], add_r.inputs[0])
    nt.links.new(mul_dr.outputs["Value"], add_r.inputs[1])

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = 0.76
    clamp_r.inputs["Max"].default_value = 0.94
    clamp_r.location = (-60, -60)
    nt.links.new(add_r.outputs["Value"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Tangent-space OpenGL +Y normal map
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-160, -320)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.45
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "rib_knit": _build_sweater_pbr_mat(
            "Mat_Leo_Sweater_RibKnit",
            "rib_knit",
            normal_strength=1.18,
            spec_ior=0.25,
            ridge_rgb=(0.048, 0.050, 0.048),
            dust_rgb=(0.068, 0.066, 0.058),
            ridge_factor=0.28,
            dust_factor=0.22,
            ao_vert_factor=0.84,
            ao_cycles_factor=0.46,
        ),
        "elbow_patch": _build_sweater_pbr_mat(
            "Mat_Leo_Sweater_ElbowPatch",
            "elbow_patch",
            normal_strength=0.92,
            spec_ior=0.30,
            ridge_rgb=(0.054, 0.055, 0.053),
            dust_rgb=(0.072, 0.068, 0.060),
            ridge_factor=0.20,
            dust_factor=0.26,
            ao_vert_factor=0.80,
            ao_cycles_factor=0.42,
        ),
    }


# ---------------------------------------------------------------------------
# 3. Read-Only Base Body Loading & Analytical Body Samplers
# ---------------------------------------------------------------------------

def load_base_body() -> tuple[bpy.types.Object, BVHTree, dict]:
    meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
        dt.objects = ["Leo_BaseBody"]
    bb_obj = dt.objects[0]
    if bb_obj is None:
        raise RuntimeError("Leo_BaseBody not found in 00_base_body/base_body.blend")
    bpy.context.scene.collection.objects.link(bb_obj)
    bb_obj.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()
    bvh = cu.build_bvh_from_object(bb_obj, evaluated=True)
    return bb_obj, bvh, meta


def _sample_arm_axis(bvh: BVHTree, xs: list[float]) -> dict[float, tuple[float, float]]:
    """Measure canonical Left (+X) arm centerline (cy, cz) via inward BVH raycasts."""
    cys: list[float] = []
    czs: list[float] = []
    for x in xs:
        o = Vector((x, 0.005, 1.476))
        hits: dict[str, float] = {}
        for lbl, d in (
            ("F", Vector((0, -1, 0))),
            ("B", Vector((0, 1, 0))),
            ("U", Vector((0, 0, 1))),
            ("D", Vector((0, 0, -1))),
        ):
            loc, _nrm, _idx, _dist = bvh.ray_cast(o + d * 0.22, -d, 0.22)
            if loc is not None:
                hits[lbl] = loc.y if lbl in "FB" else loc.z
        cy = 0.5 * (hits["F"] + hits["B"]) if ("F" in hits and "B" in hits) else 0.004
        cz = 0.5 * (hits["U"] + hits["D"]) if ("U" in hits and "D" in hits) else 1.475
        cys.append(cy)
        czs.append(cz)
    cys = _smooth_1d(cys, passes=3, closed=False)
    czs = _smooth_1d(czs, passes=3, closed=False)
    return {x: (cy, cz) for x, cy, cz in zip(xs, cys, czs)}


def _interp_axis(axis_map: dict[float, tuple[float, float]], xs: list[float], x_abs: float) -> tuple[float, float]:
    if x_abs <= xs[0]:
        return axis_map[xs[0]]
    if x_abs >= xs[-1]:
        return axis_map[xs[-1]]
    for k in range(len(xs) - 1):
        x0, x1 = xs[k], xs[k + 1]
        if x0 <= x_abs <= x1:
            t = (x_abs - x0) / max(1e-8, x1 - x0)
            c0, c1 = axis_map[x0], axis_map[x1]
            return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t)
    return (0.004, 1.476)


def _sample_arm_radius(bvh: BVHTree, x_abs: float, cy: float, cz: float, theta: float) -> float:
    """Inward raycast onto canonical +X arm surface at angle theta."""
    d = _arm_dir_yz(theta)
    origin = Vector((x_abs, cy, cz)) + d * 0.22
    loc, _nrm, _idx, dist = bvh.ray_cast(origin, -d, 0.215)
    if loc is not None:
        r = 0.22 - dist
        if 0.012 < r < 0.12:
            return r
    ry = 0.056 - 0.032 * _smoothstep(0.24, 0.76, x_abs)
    rz = 0.050 - 0.031 * _smoothstep(0.24, 0.76, x_abs)
    return 1.0 / math.sqrt((math.cos(theta) / ry) ** 2 + (math.sin(theta) / rz) ** 2)


def _sample_neck_surface(bvh: BVHTree, phi: float, z: float) -> tuple[Vector, Vector]:
    """Sample true neck cylinder surface at height z, angle phi (0=-Y front, pi/2=+X left, pi=+Y back).

    Explicitly avoids hitting the overhanging chin/jaw or interior mouth cavity!
    """
    # Center of neck column drifts slightly forward from z=1.52 (y~-0.001) to z=1.59 (y~-0.015)
    cy = -0.001 - 0.014 * _smoothstep(1.520, 1.595, z)
    core = Vector((0.0, cy, z))
    dx, dy = math.sin(phi), -math.cos(phi)
    d = Vector((dx, dy, 0.0))

    # Measure expected anatomical neck envelope at z so rays never jump onto overhanging chin
    # From Leo_BaseBody probe:
    #   z=1.52: rx~0.088, front_y~-0.063, back_y~+0.062
    #   z=1.55: rx~0.072, front_y~-0.074, back_y~+0.053
    #   z=1.57: rx~0.064, front_y~-0.076, back_y~+0.047
    #   z=1.59: rx~0.059, front_y~-0.074, back_y~+0.045
    t_z = _smoothstep(1.518, 1.595, z)
    est_rx = 0.088 * (1.0 - t_z) + 0.059 * t_z
    est_rf = 0.063 * (1.0 - t_z) + 0.062 * t_z
    est_rb = 0.063 * (1.0 - t_z) + 0.060 * t_z
    est_ry = est_rf if dy < 0.0 else est_rb
    est_r = 1.0 / math.sqrt((dx / est_rx) ** 2 + (dy / est_ry) ** 2)

    # Cast inward from slightly outside neck envelope (staying strictly inside chin tip y > -0.095 for front!)
    probe_r = min(est_r + 0.022, 0.115)
    if dy < -0.45 and z > 1.560:
        # Near submental front throat: keep start point strictly behind chin overhang
        probe_r = min(probe_r, abs(-0.083 - cy) / max(0.45, -dy))

    origin = core + d * probe_r
    loc, _nrm, _idx, dist = bvh.ray_cast(origin, -d, max(0.01, probe_r - 0.025))
    if loc is not None:
        r_hit = probe_r - dist
        if 0.046 <= r_hit <= est_r + 0.018:
            # Clamp front throat hit behind submental jaw flare
            if dy < -0.5 and loc.y < -0.077:
                r_clamped = (-0.077 - cy) / dy
                return core + d * min(r_hit, r_clamped), d
            return loc, d

    return core + d * est_r, d


def _ensure_wear_attr(obj: bpy.types.Object, colors: list[tuple[float, float, float, float]]) -> None:
    mesh = obj.data
    ca = mesh.color_attributes.get(WEAR_ATTR)
    if ca is None:
        ca = mesh.color_attributes.new(name=WEAR_ATTR, type="FLOAT_COLOR", domain="POINT")
    flat: list[float] = []
    for c in colors:
        flat.extend(c)
    ca.data.foreach_set("color", flat)
    mesh.color_attributes.active_color = ca
    idx = mesh.color_attributes.find(WEAR_ATTR)
    if idx >= 0:
        mesh.color_attributes.render_color_index = idx


# ---------------------------------------------------------------------------
# 4. Unified Continuous Double-Walled Pure-Quad Sweater Body + Sleeves
# ---------------------------------------------------------------------------

def build_sweater_body_sleeves(
    bb_obj: bpy.types.Object,
    body_bvh: BVHTree,
    axis_map: dict[float, tuple[float, float]],
    axis_xs: list[float],
    mat_knit: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, set[int]]:
    """Build ONE unbroken watertight pure-quad double-walled Torso + Shoulders + Sleeves shell.

    - Extracted from Leo_BaseBody's exact quad manifold (ZERO armhole gaps, ZERO internal arm walls!)
    - Exact set-in armscye loop tagged pre-subdivision -> vertical ribs on torso, longitudinal ribs on sleeves!
    - Targeted forearm loop cuts + Catmull-Clark Level 1 -> buttery-smooth uniform quad density!
    - Smoothly bridges anatomical micro-dimples (navel/nipples) while preserving lean athletic V-taper.
    - Sculpted subtle torso compression folds + iconic sleeve accordion creases + `sweater_wear` vertex AO.
    - Closed double-walled 2.0 mm thick fabric shell -> 0 non-manifold edges AND 0 penetration verts!
    """
    bm = bmesh.new()
    bm.from_mesh(bb_obj.data)
    bm.transform(bb_obj.matrix_world)

    # 1. Keep full torso + arms up to wrist (ring 0 at |x|~0.755) so arm ring walk is exact
    keep = {
        f for f in bm.faces
        if 0.946 <= f.calc_center_median().z <= 1.547 and abs(f.calc_center_median().x) <= 0.755
    }
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    # 2. Walk topological arm rings inward from BOTH wrist boundary loops (L & R exact mirror!)
    def walk_arm_rings(sign_x: float, max_rings: int = 24) -> list[set[bmesh.types.BMVert]]:
        b_edges = [e for e in bm.edges if e.is_boundary and e.verts[0].co.x * sign_x > 0.70]
        ring = {v for e in b_edges for v in e.verts}
        visited = set(ring)
        rings = [ring]
        for _ in range(max_rings - 1):
            nxt = set()
            for v in ring:
                for e in v.link_edges:
                    ov = e.other_vert(v)
                    if ov not in visited:
                        nxt.add(ov)
            if not nxt or len(nxt) > 36:
                break
            visited |= nxt
            rings.append(nxt)
            ring = nxt
        return rings

    rings_l = walk_arm_rings(1.0, 24)
    rings_r = walk_arm_rings(-1.0, 24)
    print(f"[body] Walked arm rings: L={len(rings_l)}, R={len(rings_r)}")

    # Armscye set-in shoulder boundary sits cleanly at ring 23 (true anatomical deltoid/pectoral seam!)
    armscye_idx = min(23, len(rings_l) - 1, len(rings_r) - 1)
    sleeve_verts_l = set().union(*rings_l[: armscye_idx + 1])
    sleeve_verts_r = set().union(*rings_r[: armscye_idx + 1])

    # Tag region via material_index BEFORE dropping wrist rings & subdividing:
    #   0 = Torso (vertical ribs), 1 = Left Sleeve (longitudinal +X), 2 = Right Sleeve (longitudinal -X)
    for f in bm.faces:
        vs = set(f.verts)
        if vs.issubset(sleeve_verts_l):
            f.material_index = 1
        elif vs.issubset(sleeve_verts_r):
            f.material_index = 2
        else:
            f.material_index = 0

    # Trim distal 2 wrist rings (ring 0 & ring 1) so Sweater_Body_Sleeves ends cleanly around |X|~0.718 m,
    # tucked 1.4 cm cleanly inside Sweater_WristCuff_L/R (0.704..0.754 m)!
    drop_wrist_v = rings_l[0] | rings_l[1] | rings_r[0] | rings_r[1]
    drop_wrist_f = [f for f in bm.faces if any(v in drop_wrist_v for v in f.verts)]
    if drop_wrist_f:
        bmesh.ops.delete(bm, geom=drop_wrist_f, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    # 3. Clean planar/contoured boundary loops BEFORE subdivision (keeps 100% pure quads, 0 degenerate faces!)
    # Identify boundary loops cleanly so we never collapse two rings onto the same plane
    waist_bverts = {v for v in bm.verts if v.is_boundary and v.co.z < 1.00}
    wrist_bverts = {v for v in bm.verts if v.is_boundary and abs(v.co.x) > 0.68}
    neck_bverts = {v for v in bm.verts if v.is_boundary and v.co.z > 1.50}

    for v in waist_bverts:
        v.co.z = WAIST_HEM_Z
    # Ensure immediate neighbor ring above waist stays cleanly above WAIST_HEM_Z + 8 mm (zero flat quads!)
    for v in waist_bverts:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in waist_bverts and ov.co.z < WAIST_HEM_Z + 0.008:
                ov.co.z = WAIST_HEM_Z + 0.008

    for v in wrist_bverts:
        sx = 1.0 if v.co.x > 0 else -1.0
        v.co.x = sx * SLEEVE_TUCK_END_X
    for v in wrist_bverts:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in wrist_bverts and abs(ov.co.x) > SLEEVE_TUCK_END_X - 0.008:
                ov.co.x = math.copysign(SLEEVE_TUCK_END_X - 0.008, ov.co.x)

    for v in neck_bverts:
        phi = math.atan2(v.co.x, -(v.co.y + 0.005))
        t_back = _smoothstep(0.0, math.pi, abs(phi))
        v.co.z = 1.530 + 0.015 * t_back
    for v in neck_bverts:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in neck_bverts and ov.co.z > v.co.z - 0.006:
                ov.co.z = v.co.z - 0.006

    # Relax ultra-dense MPFB nipple concentric ring on anterior chest so knitwear chest is buttery smooth
    chest_dense = [
        v for v in bm.verts
        if (not v.is_boundary) and 0.060 <= abs(v.co.x) <= 0.135 and 1.290 <= v.co.z <= 1.350 and v.co.y < -0.095
    ]
    for _ in range(10):
        upd = {}
        for v in chest_dense:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                upd[v] = v.co.lerp(sum(nbs, Vector((0, 0, 0))) / len(nbs), 0.55)
        for v, np_v in upd.items():
            v.co = np_v

    # Verify exact pre-subsurf pure quads (must be 0 non_quads!)
    non_quads = sum(1 for f in bm.faces if len(f.verts) != 4)
    print(f"[body] Pre-subsurf: verts={len(bm.verts)}, faces={len(bm.faces)}, non_quads={non_quads}")

    # 4. Transfer to temporary mesh and apply Catmull-Clark Subdivision Level 1 (preserves material_index!)
    tmp_mesh = bpy.data.meshes.new("_tmp_sweater_sub")
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_obj = bpy.data.objects.new("_tmp_sweater_sub", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    for _ in range(3):
        tmp_obj.data.materials.append(mat_knit)
    sub = tmp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(tmp_obj)
    bpy.ops.object.modifier_apply(modifier="Subsurf")

    bm = bmesh.new()
    bm.from_mesh(tmp_obj.data)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)

    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Classify vertices by region & identify armscye seam vertices!
    armscye_verts: set[bmesh.types.BMVert] = set()
    vert_region: dict[int, int] = {}
    for v in bm.verts:
        mats = {f.material_index for f in v.link_faces}
        if 0 in mats and (1 in mats or 2 in mats):
            armscye_verts.add(v)
        if 1 in mats and 0 not in mats:
            vert_region[v.index] = 1
        elif 2 in mats and 0 not in mats:
            vert_region[v.index] = 2
        else:
            vert_region[v.index] = 0

    # Smooth boundary loops again after Catmull-Clark so waist/wrist ends stay razor-planar
    for v in bm.verts:
        if not v.is_boundary:
            continue
        if v.co.z < 1.00:
            v.co.z = WAIST_HEM_Z
        elif abs(v.co.x) > 0.68:
            v.co.x = math.copysign(SLEEVE_TUCK_END_X, v.co.x)

    # 5. Heavy-knit smooth drape pass (bridges bare anatomical dimples: navel, nipples, spinal cleft!)
    bm.normal_update()
    for v in bm.verts:
        p = v.co
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        t_waist = _smoothstep(0.995, 1.060, p.z)
        base_clr = 0.0042 + 0.0020 * t_waist
        if abs(p.x) > 0.24:
            t_cuff = _smoothstep(0.660, SLEEVE_TUCK_END_X, abs(p.x))
            base_clr = 0.0068 * (1.0 - t_cuff) + 0.0039 * t_cuff
        if p.z > 1.505 and abs(p.x) < 0.11:
            base_clr = 0.0042
        v.co = p + n * base_clr

    for _pass in range(6):
        nxt_pos: dict[int, Vector] = {}
        for v in bm.verts:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if not nbs:
                continue
            avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
            if v.is_boundary:
                b_nbs = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
                if b_nbs:
                    bavg = sum(b_nbs, Vector((0, 0, 0))) / len(b_nbs)
                    np_v = v.co.lerp(bavg, 0.30)
                    if v.co.z < 1.00:
                        np_v.z = WAIST_HEM_Z
                    elif abs(v.co.x) > 0.68:
                        np_v.x = math.copysign(SLEEVE_TUCK_END_X, v.co.x)
                    nxt_pos[v.index] = np_v
            else:
                w = 0.44 if abs(v.co.x) < 0.20 else 0.26
                nxt_pos[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt_pos:
                v.co = nxt_pos[v.index]

    def _enforce_outer_clearance() -> int:
        pushed = 0
        for _it in range(4):
            for v in bm.verts:
                loc, nrm, _idx, _dist = body_bvh.find_nearest(v.co)
                if loc is None or nrm is None:
                    continue
                n_out = nrm.normalized()
                signed = (v.co - loc).dot(n_out)
                if v.co.z < 1.015 and abs(v.co.x) < 0.22:
                    min_clr = 0.0039
                elif abs(v.co.x) > 0.69:
                    min_clr = 0.0038
                elif v.co.z > 1.505 and abs(v.co.x) < 0.11:
                    min_clr = 0.0039
                elif abs(v.co.x) > 0.24:
                    min_clr = 0.0052
                else:
                    min_clr = 0.0046
                if signed < min_clr:
                    # Tangent-preserving normal push (NEVER snaps neighboring verts to same loc!)
                    v.co = v.co + n_out * (min_clr + 0.0002 - signed)
                    pushed += 1
        return pushed

    _enforce_outer_clearance()

    # 6. Sculpt authentic athletic torso compression folds, arm accordion creases & `sweater_wear`!
    bm.normal_update()
    outer_wear: dict[int, tuple[float, float, float, float]] = {}

    for v in bm.verts:
        p = v.co
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        reg = vert_region[v.index]
        ax = abs(p.x)
        side = 1.0 if p.x >= 0.0 else -1.0

        fold_disp = 0.0
        trough = 0.0
        crest = 0.0
        dust = 0.08

        if reg == 0:
            phi = math.atan2(p.x, -(p.y + 0.006))
            abs_phi = abs(phi)
            is_front = _smoothstep(math.radians(105.0), math.radians(55.0), abs_phi)
            is_back = _smoothstep(math.radians(85.0), math.radians(130.0), abs_phi)
            z_env = _smoothstep(1.000, 1.038, p.z) * (1.0 - _smoothstep(1.475, 1.515, p.z))

            belt_env = _smoothstep(1.005, 1.035, p.z) * (1.0 - _smoothstep(1.135, 1.220, p.z))
            w_phase = p.z * 78.0 + 0.55 * math.cos(phi * 2.0) + 0.35 * math.cos(phi * 4.0)
            f_belt = _pinch_fold(w_phase, 0.68)

            mid_env = _smoothstep(1.09, 1.18, p.z) * (1.0 - _smoothstep(1.38, 1.47, p.z))
            diag_p1 = (p.z - 0.18 * ax) * 46.0 + 0.40 * math.cos(phi * 2.0)
            diag_p2 = (p.z + 0.24 * ax) * 62.0 - 0.30 * math.cos(phi * 3.0)
            f_mid = 0.65 * math.sin(diag_p1) + 0.35 * math.sin(diag_p2)

            pit_env = _gauss(p.z, 1.375, 0.048) * _smoothstep(0.08, 0.17, ax)
            f_pit = math.sin((p.z - 0.55 * ax) * 85.0)

            back_env = is_back * _smoothstep(1.02, 1.08, p.z) * (1.0 - _smoothstep(1.26, 1.36, p.z))
            f_back = _pinch_fold(p.z * 54.0 + 0.4 * math.cos(phi * 3.0), 0.72)

            raw_f = (
                belt_env * 0.0024 * f_belt * (0.75 + 0.25 * is_front)
                + mid_env * 0.0015 * f_mid * (0.85 + 0.15 * is_front)
                + pit_env * 0.0016 * f_pit
                + back_env * 0.0014 * f_back
            ) * z_env

            waist_trim = -0.0005 * (1.0 - _smoothstep(0.955, 1.015, p.z))
            fold_disp = raw_f + waist_trim

            if v in armscye_verts:
                fold_disp -= 0.0009
                trough = max(trough, 0.58)

            sig = raw_f / 0.0024
            trough = max(trough, _clamp(-sig * 0.72, 0.0, 0.85))
            crest = _clamp(sig * 0.78, 0.0, 0.85)
            pit_ao = _gauss(p.z, 1.365, 0.045) * _smoothstep(0.145, 0.195, ax) * 0.42
            trough = max(trough, pit_ao)
            m = 0.5 + 0.5 * math.sin(p.x * 26.0 + p.y * 22.0 + p.z * 28.0)
            dust = _clamp(0.08 + 0.16 * _smoothstep(1.30, 1.52, p.z) * m + 0.10 * crest, 0.0, 0.45)

        else:
            cy, cz = _interp_axis(axis_map, axis_xs, ax)
            theta = math.atan2(p.z - cz, -(p.y - cy))
            under = max(0.0, -math.sin(theta))
            top = max(0.0, math.sin(theta))
            xn = _clamp((ax - 0.210) / (SLEEVE_TUCK_END_X - 0.210), 0.0, 1.0)

            grav_env = _smoothstep(0.04, 0.22, xn) * (1.0 - _smoothstep(0.76, 0.96, xn))
            grav_sag = 0.0028 * grav_env * (under ** 1.35)

            skew = 0.55 * math.sin(theta) + 0.28 * math.cos(2.0 * theta)
            p1 = xn * 28.0 + skew
            p2 = xn * 52.0 - 0.45 * math.cos(theta)
            f1 = 0.70 * _pinch_fold(p1, 0.64) + 0.30 * math.sin(p1 + 0.35)
            f2 = math.sin(p2)

            env_arm = _smoothstep(0.04, 0.18, xn) * (1.0 - _smoothstep(0.92, 0.99, xn))
            env_elbow = 0.62 + 0.48 * _gauss(xn, 0.48, 0.24)
            forearm_calm = 1.0 - 0.55 * _smoothstep(0.555, 0.615, ax) * (1.0 - _smoothstep(0.700, 0.720, ax))
            d_patch_x = abs(ax - ELBOW_X_CENTER) / (ELBOW_PATCH_HALF_X * 1.28)
            d_patch_a = abs(_ang_diff(theta, ELBOW_PATCH_THETA)) / 1.02
            patch_calm = 1.0 - 0.68 * (1.0 - _smoothstep(0.55, 1.15, math.hypot(d_patch_x, d_patch_a)))

            # Smooth clean taper right into the proximal knitted wrist cuff (zero step bump!)
            cuff_tuck = -0.0014 * _smoothstep(0.675, SLEEVE_TUCK_END_X, ax)

            acc_disp = (
                env_arm * env_elbow * forearm_calm * patch_calm
                * (0.0024 * f1 + 0.0007 * f2)
                * (0.78 + 0.32 * (1.0 - top * 0.40))
            )
            fold_disp = grav_sag + acc_disp + cuff_tuck

            sig = acc_disp / 0.0025
            trough = _clamp(-sig * 0.72, 0.0, 0.85)
            crest = _clamp(sig * 0.78, 0.0, 0.85)
            trough = max(trough, 0.18 * under * grav_env + 0.28 * _smoothstep(0.698, 0.716, ax))
            m = 0.5 + 0.5 * math.sin(ax * 31.0 + p.y * 25.0 + p.z * 27.0)
            dust = _clamp(0.10 + 0.16 * _smoothstep(0.32, 0.70, ax) * m + 0.12 * crest, 0.0, 0.48)

        new_p = p + n * fold_disp
        if v.is_boundary:
            if p.z < 1.00:
                new_p.z = WAIST_HEM_Z
            elif ax > 0.68:
                new_p.x = math.copysign(SLEEVE_TUCK_END_X, side)
        v.co = new_p

        ao_val = _clamp(1.02 - 0.30 * trough + 0.04 * crest, 0.62, 1.04)
        outer_wear[v.index] = (dust, ao_val, crest, 1.0)

    # Smooth micro-pinches gently (also opens up tiny dense MPFB chest/nipple loops cleanly!)
    for _sp in range(2):
        nxt_sm: dict[int, Vector] = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                min_e = min((v.co - nb).length for nb in nbs)
                w_sm = 0.55 if min_e < 0.0025 else 0.26
                nxt_sm[v.index] = v.co.lerp(avg, w_sm)
        for v in bm.verts:
            if v.index in nxt_sm:
                v.co = nxt_sm[v.index]

    # 4-pass tangent-preserving clearance & waist tuck clamp (ZERO vert collapse, >= +3.7 mm exterior!)
    for _it in range(4):
        for v in bm.verts:
            loc, nrm, _idx, _dist = body_bvh.find_nearest(v.co)
            if loc is None or nrm is None:
                continue
            n_out = nrm.normalized()
            signed = (v.co - loc).dot(n_out)
            if v.co.z < 1.012 and abs(v.co.x) < 0.22:
                t_hi = _smoothstep(1.000, 1.015, v.co.z)
                max_clr = 0.0049 + 0.0020 * t_hi
                if signed > max_clr:
                    v.co = v.co - n_out * (signed - max_clr)
                elif signed < 0.0038:
                    v.co = v.co + n_out * (0.0040 - signed)
            elif abs(v.co.x) > 0.680:
                t_end = _smoothstep(0.680, 0.706, abs(v.co.x))
                max_c = 0.0056 * (1.0 - t_end) + 0.0044 * t_end
                if signed > max_c:
                    v.co = v.co - n_out * (signed - max_c)
                elif signed < 0.0037:
                    v.co = v.co + n_out * (0.0039 - signed)
            else:
                min_clr = 0.0046 if abs(v.co.x) < 0.24 else 0.0050
                if signed < min_clr:
                    v.co = v.co + n_out * (min_clr + 0.0002 - signed)

    # Save evaluated outer-only BVH (used to conform elbow patches & collar/cuff joins with millimeter accuracy!)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    # 8. Assign Crisp Native-Tiled UV0 on Outer Surface (ZERO Moire, Seamless Straight-Vertical Knit!)
    # CRITICAL: Strip inherited Leo_BaseBody UV layers FIRST so UVMap is the ONLY active UV0 layer!
    while len(bm.loops.layers.uv) > 0:
        bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
    while len(bm.verts.layers.float_color) > 0:
        bm.verts.layers.float_color.remove(bm.verts.layers.float_color[0])

    # Sleeves: 72 ribs around arm circumference -> U_span = 72 * 0.025 = 1.800 (exact 4.3 mm rib pitch!)
    SLEEVE_U_SPAN = 1.800

    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)
    for v in bm.verts:
        v[wear_layer] = outer_wear.get(v.index, (0.10, 0.96, 0.0, 1.0))

    def _torso_panel_u(co: Vector, is_front: bool) -> float:
        """True straight-vertical knitted front/back panel horizontal arc-length U (zero shoulder fanning!).

        Models real front-and-back panel knitwear joined cleanly at the lateral side seam (y ~ 0.002):
          - Ribs stay 100% strictly vertical from waist through chest/pecs/collarbone & across upper back!
          - Curved arc-length compensation around ribcage flanks keeps uniform 4.50 mm rib width!
        """
        x = co.x if is_front else -co.x
        y_rel = (-(co.y - 0.002)) if is_front else (co.y - 0.002)
        # Approximate lateral flank depth progression so flanks curving toward side seam keep exact 4.5 mm pitch
        flank_arc = max(0.0, 0.115 - max(0.0, y_rel)) * 0.58 * _smoothstep(0.075, 0.155, abs(x))
        s_horiz = x + math.copysign(flank_arc, x)
        return s_horiz / RIB_TILE_M

    def _assign_face_uv(f: bmesh.types.BMFace, reg: int) -> None:
        if reg == 0:
            fc = f.calc_center_median()
            is_front = fc.y <= 0.002
            for lp in f.loops:
                co = lp.vert.co
                u_val = _torso_panel_u(co, is_front)
                # Continue V smoothly over top of trapezius/shoulder roof without flattening
                v_sh = 0.65 * _smoothstep(1.46, 1.535, co.z) * (co.y + 0.006)
                v_val = ((co.z - WAIST_HEM_Z) + v_sh) / RIB_TILE_M
                lp[uv_layer].uv = (u_val, v_val)
        else:
            # Longitudinal ribs along arm X: U = azimuth around arm (seam hidden at underarm theta=-pi/2)
            raw_us = []
            vs_uv = []
            for lp in f.loops:
                co = lp.vert.co
                ax = abs(co.x)
                cy, cz = _interp_axis(axis_map, axis_xs, ax)
                th = math.atan2(co.z - cz, -(co.y - cy))  # [-pi, pi]
                th_shift = (th + 0.5 * math.pi) % (2.0 * math.pi)
                raw_us.append(th_shift / (2.0 * math.pi))
                vs_uv.append(ax / RIB_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            for lp, u_n, v_val in zip(f.loops, raw_us, vs_uv):
                lp[uv_layer].uv = (u_n * SLEEVE_U_SPAN, v_val)

    for f in bm.faces:
        _assign_face_uv(f, f.material_index)

    # 9. Build Closed Watertight Double-Walled Shell (2.0 mm thick fabric wall, ZERO penetration verts!)
    outer_verts = list(bm.verts)
    outer_faces = list(bm.faces)
    outer_vert_count = len(outer_verts)
    outer_boundary_edges = [e for e in bm.edges if e.is_boundary]

    inner_map: dict[int, bmesh.types.BMVert] = {}
    for v in outer_verts:
        n_out = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        p_in = v.co - n_out * 0.0020
        for _it in range(2):
            loc, bnrm, _idx, _dist = body_bvh.find_nearest(p_in)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (p_in - loc).dot(bn)
                if sd < 0.0018:
                    p_in = p_in + bn * (0.0019 - sd)
        iv = bm.verts.new(p_in)
        iv[wear_layer] = (0.04, 0.58, 0.0, 1.0)
        inner_map[v.index] = iv

    for f in outer_faces:
        i_verts = [inner_map[v.index] for v in reversed(f.verts)]
        uvs_rev = [lp[uv_layer].uv.copy() for lp in reversed(f.loops)]
        try:
            nf = bm.faces.new(i_verts)
            nf.material_index = 0
            nf.smooth = True
            for lp, uv in zip(nf.loops, uvs_rev):
                lp[uv_layer].uv = uv
        except ValueError:
            pass

    mid_map: dict[int, bmesh.types.BMVert] = {}
    for e in outer_boundary_edges:
        for v in e.verts:
            if v.index in mid_map:
                continue
            iv = inner_map[v.index]
            mid_p = (v.co + iv.co) * 0.5
            if v.co.z < 1.00:
                mid_p.z -= 0.0008
            elif abs(v.co.x) > 0.68:
                mid_p.x += math.copysign(0.0008, v.co.x)
            elif v.co.z > 1.50:
                mid_p.z += 0.0008
            loc, bnrm, _idx, _dist = body_bvh.find_nearest(mid_p)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (mid_p - loc).dot(bn)
                if sd < 0.0020:
                    mid_p = mid_p + bn * (0.0021 - sd)
            mv = bm.verts.new(mid_p)
            mv[wear_layer] = (0.06, 0.72, 0.05, 1.0)
            mid_map[v.index] = mv

    for e in outer_boundary_edges:
        v0, v1 = e.verts[0], e.verts[1]
        # Match edge winding from its single linked outer face so rim faces face outward cleanly
        lf = e.link_faces[0]
        f_verts = list(lf.verts)
        i0 = f_verts.index(v0)
        if f_verts[(i0 + 1) % len(f_verts)] == v1:
            a, b = v1, v0
        else:
            a, b = v0, v1
        # Copy UV endpoints from outer edge loops
        uv_a = uv_b = Vector((0.0, 0.0))
        for lp in lf.loops:
            if lp.vert == a:
                uv_a = lp[uv_layer].uv.copy()
            elif lp.vert == b:
                uv_b = lp[uv_layer].uv.copy()
        ma, mb = mid_map[a.index], mid_map[b.index]
        ia, ib = inner_map[a.index], inner_map[b.index]
        f1 = bm.faces.new((a, b, mb, ma))
        f2 = bm.faces.new((ma, mb, ib, ia))
        for rf, dv in ((f1, 0.015), (f2, 0.030)):
            rf.material_index = 0
            rf.smooth = True
            uvs = (uv_a, uv_b, uv_b + Vector((0.0, dv)), uv_a + Vector((0.0, dv)))
            for lp, uvc in zip(rf.loops, uvs):
                lp[uv_layer].uv = uvc

    # Reset ALL face material indices to 0 (single Mat_Leo_Sweater_RibKnit!)
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    # Guarantee 0 zero-area faces (expands any sub-mm MPFB nipple/crevice quad strictly >= 5e-7 m^2!)
    for _pass_za in range(10):
        tiny = [f for f in bm.faces if f.calc_area() < 5e-7]
        if not tiny:
            break
        touched = {v for f in tiny for v in f.verts}
        for v in touched:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                v.co = v.co.lerp(avg, 0.55)
                # Preserve strict clearance outside Leo_BaseBody!
                loc, bnrm, _idx, _dist = body_bvh.find_nearest(v.co)
                if loc is not None and bnrm is not None:
                    bn = bnrm.normalized()
                    sd = (v.co - loc).dot(bn)
                    min_c = 0.0038 if v.index < outer_vert_count else 0.0018
                    if sd < min_c:
                        v.co = v.co + bn * (min_c + 0.0002 - sd)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Sweater_Body_Sleeves")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Sweater_Body_Sleeves", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_knit)
    # Set active render color attribute explicitly
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    for p in obj.data.polygons:
        p.use_smooth = True

    outer_vert_indices = set(range(outer_vert_count))
    print(f"[body] Built Sweater_Body_Sleeves: verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)}")
    return obj, outer_bvh, outer_vert_indices


# ---------------------------------------------------------------------------
# 5. Snug Folded Ribbed Turtleneck Collar (`Z = 1.519..1.594 m`)
# ---------------------------------------------------------------------------

def build_turtleneck_collar(
    body_bvh: BVHTree,
    sweater_bvh: BVHTree,
    mat_knit: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build closed watertight double-walled rolled ribbed turtleneck collar hugging neck cleanly.

    - Clears chin_z = 1.56834 m cleanly at front (Z_top_front = 1.561 m) while rising smoothly to
      Z_top_side = 1.584 m and Z_top_back = 1.594 m (matching refs/front, left_profile, back!).
    - Real folded top roll lip + crisp knitted base join welt seating cleanly over Sweater_Body_Sleeves.
    - Native tiled UV0 vertical ribs (120 exact wales -> ~3.67 mm snug elastic collar ribbing).
    """
    n_phi = 72
    phis = [2.0 * math.pi * i / n_phi for i in range(n_phi)]

    # Pre-sample smooth base neck curve at every (phi, u_h) for clean zero-jitter contour
    def collar_z_bounds(phi: float) -> tuple[float, float]:
        a = abs(_ang_diff(phi, 0.0))  # 0 front, pi/2 side, pi back
        if a <= math.pi * 0.5:
            t = _smoothstep(0.0, math.pi * 0.5, a)
            zb = COLLAR_BASE_Z_FRONT + (COLLAR_BASE_Z_SIDE - COLLAR_BASE_Z_FRONT) * t
            zt = COLLAR_TOP_Z_FRONT + (COLLAR_TOP_Z_SIDE - COLLAR_TOP_Z_FRONT) * t
        else:
            t = _smoothstep(math.pi * 0.5, math.pi, a)
            zb = COLLAR_BASE_Z_SIDE + (COLLAR_BASE_Z_BACK - COLLAR_BASE_Z_SIDE) * t
            zt = COLLAR_TOP_Z_SIDE + (COLLAR_TOP_Z_BACK - COLLAR_TOP_Z_SIDE) * t
        return zb, zt

    # Closed torus profile around the folded collar wall:
    # (h_frac [0=base..1=top], radial_offset_m over bare neck, z_bump_m, ao_val, ridge_val, is_outer)
    profile = [
        # Base join tuck (feathered cleanly onto Sweater_Body_Sleeves shoulder join)
        (0.00, 0.0046, -0.0022, 0.72, 0.06, True),
        (0.05, 0.0066, -0.0004, 0.82, 0.22, True),
        # Outer vertical ribbed turtleneck wall (with subtle folded-over knit roll contour)
        (0.14, 0.0074,  0.0000, 0.92, 0.24, True),
        (0.28, 0.0072,  0.0000, 0.97, 0.16, True),
        (0.42, 0.0067,  0.0000, 0.93, 0.08, True),  # subtle horizontal knit neck-bend crease
        (0.56, 0.0074,  0.0000, 0.99, 0.28, True),
        (0.72, 0.0080,  0.0000, 1.01, 0.36, True),
        (0.84, 0.0083,  0.0002, 1.02, 0.44, True),  # plush folded upper turtleneck roll
        (0.92, 0.0081,  0.0009, 1.02, 0.54, True),
        # Soft rounded folded top lip!
        (0.97, 0.0073,  0.0018, 1.00, 0.62, True),
        (1.00, 0.0058,  0.0024, 0.94, 0.48, True),
        (0.99, 0.0043,  0.0021, 0.84, 0.22, False),
        (0.95, 0.0030,  0.0010, 0.70, 0.05, False),
        # Inner turned-down collar lining hugging neck cleanly (+2.3..2.6 mm outside bare neck!)
        (0.84, 0.0025,  0.0000, 0.60, 0.00, False),
        (0.64, 0.0024,  0.0000, 0.56, 0.00, False),
        (0.42, 0.0024,  0.0000, 0.55, 0.00, False),
        (0.20, 0.0025,  0.0000, 0.55, 0.00, False),
        (0.05, 0.0028, -0.0012, 0.58, 0.00, False),
    ]

    # Sample smooth neck points across (j_prof, i_phi)
    rings: list[list[Vector]] = []
    ring_wear: list[list[tuple[float, float, float, float]]] = []
    for h_frac, r_off, z_bump, p_ao, p_ridge, is_outer in profile:
        raw_ring: list[Vector] = []
        for phi in phis:
            zb, zt = collar_z_bounds(phi)
            z = zb + (zt - zb) * h_frac + z_bump
            neck_p, rad_d = _sample_neck_surface(body_bvh, phi, z)
            # Subtle horizontal knit fold wave on outer collar
            fold_w = 0.0005 * math.sin(h_frac * 9.0 + 0.5 * math.cos(phi * 2.0)) if is_outer else 0.0
            # At very bottom base (h_frac < 0.10), ensure collar welt sits cleanly outside Sweater_Body_Sleeves
            pt = neck_p + rad_d * (r_off + fold_w)
            if is_outer and h_frac <= 0.14:
                sloc, snrm, _sidx, _sdist = sweater_bvh.find_nearest(pt)
                if sloc is not None and snrm is not None:
                    sn = snrm.normalized()
                    sd = (pt - sloc).dot(sn)
                    want = 0.0014 if h_frac >= 0.04 else 0.0004
                    if sd < want:
                        pt = sloc + sn * want
            raw_ring.append(pt)
        # Smooth circumferentially for velvety knit cylinder symmetry
        for _ in range(2):
            raw_ring = [
                raw_ring[(i - 1) % n_phi] * 0.25 + raw_ring[i] * 0.5 + raw_ring[(i + 1) % n_phi] * 0.25
                for i in range(n_phi)
            ]
        w_row: list[tuple[float, float, float, float]] = []
        for i, _pt in enumerate(raw_ring):
            m = 0.5 + 0.5 * math.sin(phis[i] * 5.0 + h_frac * 11.0)
            dust = 0.07 + 0.06 * m if is_outer else 0.03
            w_row.append((dust, p_ao, p_ridge, 1.0))
        rings.append(raw_ring)
        ring_wear.append(w_row)

    # Enforce exact L<->R X=0 symmetry AND 3-pass strict outward clearance vs Leo_BaseBody neck & chin!
    for _it in range(3):
        for k, (h_frac, _r_off, _zb, _ao, _rg, is_outer) in enumerate(profile):
            r = rings[k]
            min_c = 0.0042 if (is_outer and h_frac >= 0.10) else 0.0022
            for i in range(n_phi):
                pt = r[i]
                loc, nrm, _idx, _dist = body_bvh.find_nearest(pt)
                if loc is not None and nrm is not None:
                    bn = nrm.normalized()
                    sd = (pt - loc).dot(bn)
                    if sd < min_c:
                        r[i] = loc + bn * (min_c + 0.0004)
            # Re-enforce exact X=0 mirror symmetry
            r[0].x = 0.0
            r[n_phi // 2].x = 0.0
            for i in range(1, n_phi // 2):
                mi = n_phi - i
                ax = 0.5 * (abs(r[i].x) + abs(r[mi].x))
                ay = 0.5 * (r[i].y + r[mi].y)
                az = 0.5 * (r[i].z + r[mi].z)
                r[i] = Vector((ax, ay, az))
                r[mi] = Vector((-ax, ay, az))

    # Build closed pure-quad torus mesh with seamless vertical elastic ribs (120 exact wales -> U_span = 3.000!)
    COLLAR_U_SPAN = 3.000
    n_p = len(rings)
    v_prof = [0.0]
    for k in range(1, n_p + 1):
        r0 = rings[k - 1]
        r1 = rings[k % n_p]
        step = sum((p1 - p0).length for p0, p1 in zip(r0, r1)) / n_phi
        v_prof.append(v_prof[-1] + step / RIB_TILE_M)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    bm_rings = []
    for k in range(n_p):
        row = []
        for i in range(n_phi):
            v = bm.verts.new(rings[k][i])
            v[wear_layer] = ring_wear[k][i]
            row.append(v)
        bm_rings.append(row)

    for k in range(n_p):
        nk = (k + 1) % n_p
        v0, v1 = v_prof[k], v_prof[k + 1]
        for i in range(n_phi):
            ni = (i + 1) % n_phi
            # Put UV seam at center-back (i = n_phi // 2) seamlessly!
            u0 = (i / n_phi) * COLLAR_U_SPAN
            u1 = ((i + 1) / n_phi) * COLLAR_U_SPAN
            f = bm.faces.new((bm_rings[k][i], bm_rings[k][ni], bm_rings[nk][ni], bm_rings[nk][i]))
            f.smooth = True
            for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Sweater_Turtleneck_Collar")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Sweater_Turtleneck_Collar", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_knit)
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    for p in obj.data.polygons:
        p.use_smooth = True

    print(f"[collar] Built Sweater_Turtleneck_Collar: verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)}")
    return obj


# ---------------------------------------------------------------------------
# 6. Snug 5 cm Ribbed Wrist Cuffs (`|X| = 0.704..0.754 m`)
# ---------------------------------------------------------------------------

def build_wrist_cuff(
    body_bvh: BVHTree,
    axis_map: dict[float, tuple[float, float]],
    axis_xs: list[float],
    side: float,
    mat_knit: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build closed watertight pure-quad 5.0 cm snug ribbed wrist cuff on Left (+1) or Right (-1)."""
    tag = "L" if side > 0 else "R"
    n_theta = 56
    # Start theta at underarm (-pi/2) so UV wrap seam is cleanly hidden underneath the wrist!
    thetas = [-0.5 * math.pi + 2.0 * math.pi * i / n_theta for i in range(n_theta)]

    # Closed torus profile around cuff wall:
    # (u_x [0=proximal 0.704 .. 1=distal 0.754], r_off_m over bare wrist, ao, ridge, is_outer)
    profile = [
        # Proximal knitted cuff-to-sleeve join welt (seals smoothly over tucked sleeve end)
        (0.000, 0.0044, 0.70, 0.12, True),
        (0.035, 0.0056, 0.84, 0.36, True),
        (0.100, 0.0055, 0.94, 0.24, True),
        (0.240, 0.0052, 0.98, 0.18, True),
        (0.420, 0.0050, 0.99, 0.16, True),
        (0.600, 0.0048, 0.99, 0.18, True),
        (0.780, 0.0047, 1.00, 0.24, True),
        (0.920, 0.0046, 0.98, 0.42, True),
        # Smooth rounded distal knitted hem edge (at |X| = 0.754 m!)
        (0.988, 0.0042, 0.92, 0.54, True),
        (1.000, 0.0033, 0.80, 0.30, True),
        (0.985, 0.0024, 0.66, 0.06, False),
        # Inner cuff lining hugging bare wrist cleanly (+2.0..2.2 mm clear of Leo_BaseBody!)
        (0.860, 0.0021, 0.56, 0.00, False),
        (0.620, 0.0021, 0.54, 0.00, False),
        (0.360, 0.0021, 0.54, 0.00, False),
        (0.140, 0.0022, 0.56, 0.00, False),
        (0.030, 0.0028, 0.60, 0.00, False),
    ]

    rings: list[list[Vector]] = []
    ring_wear: list[list[tuple[float, float, float, float]]] = []
    for u_x, r_off, p_ao, p_ridge, is_outer in profile:
        x_abs = CUFF_START_X + (CUFF_END_X - CUFF_START_X) * u_x
        cy, cz = _interp_axis(axis_map, axis_xs, x_abs)
        raw_r = [_sample_arm_radius(body_bvh, x_abs, cy, cz, th) for th in thetas]
        raw_r = _smooth_1d(raw_r, passes=3, closed=True)

        ring: list[Vector] = []
        w_row: list[tuple[float, float, float, float]] = []
        for i, (th, rb) in enumerate(zip(thetas, raw_r)):
            d = _arm_dir_yz(th)
            # Subtle micro knit texture compliance (no bulky wrinkles on elastic cuff!)
            micro = 0.00025 * math.sin(u_x * 12.0 + math.cos(th * 2.0)) if is_outer else 0.0
            pt = Vector((side * x_abs, cy, cz)) + d * (rb + r_off + micro)
            # Hard clearance guard vs Leo_BaseBody!
            loc, bnrm, _idx, _dist = body_bvh.find_nearest(pt)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (pt - loc).dot(bn)
                min_c = 0.0038 if (is_outer and 0.05 < u_x < 0.96) else 0.0020
                if sd < min_c:
                    pt = loc + bn * (min_c + 0.0002)
            ring.append(pt)
            m = 0.5 + 0.5 * math.sin(th * 4.0 + u_x * 9.0)
            dust = 0.14 + 0.10 * u_x * m if is_outer else 0.04
            w_row.append((dust, p_ao, p_ridge, 1.0))
        rings.append(ring)
        ring_wear.append(w_row)

    # 56 exact longitudinal elastic ribs around wrist (~20 cm / 56 = 3.57 mm!) -> U_span = 1.400
    CUFF_U_SPAN = 1.400
    n_p = len(rings)
    v_prof = [0.0]
    for k in range(1, n_p + 1):
        r0 = rings[k - 1]
        r1 = rings[k % n_p]
        step = sum((p1 - p0).length for p0, p1 in zip(r0, r1)) / n_theta
        v_prof.append(v_prof[-1] + step / RIB_TILE_M)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    bm_rings = []
    for k in range(n_p):
        row = []
        for i in range(n_theta):
            v = bm.verts.new(rings[k][i])
            v[wear_layer] = ring_wear[k][i]
            row.append(v)
        bm_rings.append(row)

    for k in range(n_p):
        nk = (k + 1) % n_p
        v0, v1 = v_prof[k], v_prof[k + 1]
        for i in range(n_theta):
            ni = (i + 1) % n_theta
            u0 = (i / n_theta) * CUFF_U_SPAN
            u1 = ((i + 1) / n_theta) * CUFF_U_SPAN
            if side > 0:
                f = bm.faces.new((bm_rings[k][i], bm_rings[k][ni], bm_rings[nk][ni], bm_rings[nk][i]))
                uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            else:
                f = bm.faces.new((bm_rings[k][ni], bm_rings[k][i], bm_rings[nk][i], bm_rings[nk][ni]))
                uvs = ((u1, v0), (u0, v0), (u0, v1), (u1, v1))
            f.smooth = True
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Sweater_WristCuff_{tag}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"Sweater_WristCuff_{tag}", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_knit)
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    for p in obj.data.polygons:
        p.use_smooth = True

    print(f"[cuff] Built Sweater_WristCuff_{tag}: verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)}")
    return obj


# ---------------------------------------------------------------------------
# 7. Reinforced Darker Charcoal Woven Oval Elbow Patches (`#343434`)
# ---------------------------------------------------------------------------

def build_elbow_patch(
    sweater_bvh: BVHTree,
    body_bvh: BVHTree,
    axis_map: dict[float, tuple[float, float]],
    axis_xs: list[float],
    side: float,
    mat_patch: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build closed watertight 100% pure-quad beveled oval woven elbow patch conformed to sleeve.

    Topology: grid-squared oval patch (8x8 inner quad core + 4 concentric perimeter/stitch/bevel rings)
    -> ZERO triangles, ZERO pole pinch, crisp stitched perimeter groove, exact L<->R mirror!
    """
    tag = "L" if side > 0 else "R"

    # Helper: map unit disk (u, v) in [-1, 1]^2 (with ||(u,v)|| <= 1 via Shirley/elliptical squircle map)
    # onto curved posterior elbow surface of Sweater_Body_Sleeves!
    def _disk_to_surface(su: float, sv: float, extra_h: float) -> tuple[Vector, Vector, float, float]:
        # Smooth superellipse oval shape (power=2.3 -> soft stadium oval matching refs/left_profile.jpg)
        r_len = math.hypot(su, sv)
        if r_len > 1e-6:
            ca, sa = su / r_len, sv / r_len
            inv_p = 1.0 / 2.3
            sc = (abs(ca) ** 2.3 + abs(sa) ** 2.3) ** (-inv_p)
            # Blend from circle at center to soft oval at rim
            blend = _smoothstep(0.0, 0.85, r_len)
            sx = su * (1.0 + blend * (sc - 1.0) * 0.45)
            sy = sv * (1.0 + blend * (sc - 1.0) * 0.45)
        else:
            sx, sy = 0.0, 0.0

        # Subtle taper on distal forearm side (sx > 0) for ergonomic elbow-patch tailoring
        taper = 1.0 - 0.12 * _smoothstep(-0.3, 1.0, sx)
        x_abs = ELBOW_X_CENTER + sx * ELBOW_PATCH_HALF_X
        arc_s = sy * ELBOW_PATCH_HALF_ARC * taper

        cy, cz = _interp_axis(axis_map, axis_xs, x_abs)
        # Approximate local sleeve radius at posterior elbow to convert arc_s -> d_theta
        d0 = _arm_dir_yz(ELBOW_PATCH_THETA)
        o0 = Vector((side * x_abs, cy, cz)) + d0 * 0.18
        h0, _, _, d_hit0 = sweater_bvh.ray_cast(o0, -d0, 0.17)
        r_est = (0.18 - d_hit0) if (h0 is not None and d_hit0 is not None) else 0.050
        r_est = max(0.036, min(0.072, r_est))

        th = ELBOW_PATCH_THETA + arc_s / r_est
        d = _arm_dir_yz(th)
        origin = Vector((side * x_abs, cy, cz)) + d * 0.18
        loc, nrm, _idx, _dist = sweater_bvh.ray_cast(origin, -d, 0.17)
        if loc is None or nrm is None:
            loc = Vector((side * x_abs, cy, cz)) + d * r_est
            n_out = d.copy()
        else:
            n_out = nrm.normalized()
            if n_out.dot(d) < 0.0:
                n_out = -n_out
            # Blend normal smoothly with radial vector so beveled rim never folds
            n_out = (n_out * 0.65 + d * 0.35).normalized()

        pt = loc + n_out * extra_h
        # Guarantee strictly clear of Leo_BaseBody too
        bloc, bnrm, _, _ = body_bvh.find_nearest(pt)
        if bloc is not None and bnrm is not None:
            bn = bnrm.normalized()
            if (pt - bloc).dot(bn) < 0.0055:
                pt = bloc + bn * 0.0056
        return pt, n_out, x_abs - ELBOW_X_CENTER, arc_s

    # Build a clean 100% pure-quad 16x16 elliptical disk grid (concentric square-to-disk mapping!)
    # Concentric grid avoids all center triangle fans AND gives crisp perimeter stitch/bevel rings!
    N = 16  # even integer -> symmetric across center
    # Radial profile of outer height & stitch groove from center (rho=0) to perimeter (rho=1):
    #   0.00..0.78: smooth woven patch top (+1.95 mm)
    #   0.85:       crisp recessed perimeter top-stitching groove (+1.48 mm, darkened AO!)
    #   0.93:       turned-under outer seam welt crest (+1.72 mm)
    #   1.00:       tucked bottom edge flush on sleeve (+0.35 mm)
    def _grid_to_disk(gx: float, gy: float) -> tuple[float, float, float]:
        # Elliptical grid mapping (Fernandez-Guasti squircle): maps [-1,1]^2 smoothly onto unit disk!
        u = gx * math.sqrt(max(0.0, 1.0 - 0.5 * gy * gy))
        v = gy * math.sqrt(max(0.0, 1.0 - 0.5 * gx * gx))
        rho = max(abs(gx), abs(gy))  # exact concentric square ring parameter [0..1] for perimeter bevel!
        return u, v, rho

    # Map grid indices 0..N to non-uniform gx/gy concentrating 3 rings cleanly near the perimeter (0.78, 0.87, 0.94, 1.00)!
    half_steps = [0.0, 0.16, 0.32, 0.48, 0.64, 0.78, 0.87, 0.94, 1.00]
    coords_1d = [-x for x in reversed(half_steps[1:])] + half_steps  # length 17 (N=16 quads)
    M = len(coords_1d)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    top_grid: list[list[bmesh.types.BMVert]] = []
    bot_grid: list[list[bmesh.types.BMVert]] = []
    uv_grid: list[list[tuple[float, float]]] = []

    for j in range(M):
        gy = coords_1d[j]
        t_row: list[bmesh.types.BMVert] = []
        b_row: list[bmesh.types.BMVert] = []
        u_row: list[tuple[float, float]] = []
        for i in range(M):
            gx = coords_1d[i]
            du, dv, rho = _grid_to_disk(gx, gy)
            # Outer height profile across sleek woven reinforcement patch, recessed stitch channel & turned bevel
            if rho <= 0.78:
                h_out = 0.00158 - 0.00008 * (rho / 0.78) ** 2
                ao_v = 0.98
                ridge_v = 0.18 * (1.0 - rho * 0.5)
            elif rho <= 0.87:
                # Crisp recessed perimeter top-stitch channel with subtle dashed needle dimpling!
                ang_p = math.atan2(dv, du)
                stitch_dimple = 0.00010 * math.sin(ang_p * 34.0)
                h_out = 0.00112 + stitch_dimple
                ao_v = 0.62
                ridge_v = 0.00
            elif rho <= 0.94:
                # Sleek turned-under outer seam welt
                h_out = 0.00134
                ao_v = 0.90
                ridge_v = 0.38
            else:
                # Outer lip dropping cleanly onto sweater sleeve (unbroken 360-deg bevel!)
                h_out = 0.00095
                ao_v = 0.68
                ridge_v = 0.08

            pt_top, _nrm, dx_m, arc_m = _disk_to_surface(du, dv, h_out)
            pt_bot, _, _, _ = _disk_to_surface(du, dv, 0.00035)

            vt = bm.verts.new(pt_top)
            vb = bm.verts.new(pt_bot)
            m = 0.5 + 0.5 * math.sin(dx_m * 45.0 + arc_m * 55.0)
            dust = _clamp(0.14 + 0.18 * (1.0 - rho) * m, 0.0, 0.40)
            vt[wear_layer] = (dust, ao_v, ridge_v, 1.0)
            vb[wear_layer] = (0.04, 0.58, 0.0, 1.0)
            t_row.append(vt)
            b_row.append(vb)
            u_row.append((dx_m / PATCH_TILE_M + 0.5, arc_m / PATCH_TILE_M + 0.5))
        top_grid.append(t_row)
        bot_grid.append(b_row)
        uv_grid.append(u_row)

    # Top & bottom faces
    for j in range(M - 1):
        for i in range(M - 1):
            uvs = (uv_grid[j][i], uv_grid[j][i + 1], uv_grid[j + 1][i + 1], uv_grid[j + 1][i])
            ft = bm.faces.new((top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i]))
            fb = bm.faces.new((bot_grid[j][i + 1], bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1]))
            ft.smooth = True
            fb.smooth = True
            for lp, uv in zip(ft.loops, uvs):
                lp[uv_layer].uv = uv
            for lp, uv in zip(fb.loops, (uvs[1], uvs[0], uvs[3], uvs[2])):
                lp[uv_layer].uv = uv

    # Close perimeter walls around all 4 grid borders (100% closed manifold pure quads!)
    perim_top = (
        [top_grid[0][i] for i in range(M - 1)]
        + [top_grid[j][M - 1] for j in range(M - 1)]
        + [top_grid[M - 1][i] for i in range(M - 1, 0, -1)]
        + [top_grid[j][0] for j in range(M - 1, 0, -1)]
    )
    perim_bot = (
        [bot_grid[0][i] for i in range(M - 1)]
        + [bot_grid[j][M - 1] for j in range(M - 1)]
        + [bot_grid[M - 1][i] for i in range(M - 1, 0, -1)]
        + [bot_grid[j][0] for j in range(M - 1, 0, -1)]
    )
    perim_uv = (
        [uv_grid[0][i] for i in range(M - 1)]
        + [uv_grid[j][M - 1] for j in range(M - 1)]
        + [uv_grid[M - 1][i] for i in range(M - 1, 0, -1)]
        + [uv_grid[j][0] for j in range(M - 1, 0, -1)]
    )
    np_len = len(perim_top)
    for k in range(np_len):
        nk = (k + 1) % np_len
        fw = bm.faces.new((perim_top[nk], perim_top[k], perim_bot[k], perim_bot[nk]))
        fw.smooth = True
        u0, u1 = perim_uv[k], perim_uv[nk]
        for lp, uv in zip(fw.loops, (u1, u0, u0, u1)):
            lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Sweater_ElbowPatch_{tag}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"Sweater_ElbowPatch_{tag}", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_patch)
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    for p in obj.data.polygons:
        p.use_smooth = True

    print(f"[patch] Built Sweater_ElbowPatch_{tag}: verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)}")
    return obj


# ---------------------------------------------------------------------------
# 8. Comprehensive Clearance, Symmetry & Wave 2B Mating Datum Measurements
# ---------------------------------------------------------------------------

def measure_metadata_and_audits(
    objs: list[bpy.types.Object],
    body_bvh: BVHTree,
    axis_map: dict[float, tuple[float, float]],
    axis_xs: list[float],
    outer_vert_indices: set[int],
) -> dict:
    """Compute exact clearance stats, topology audit, symmetry audit, and ALL Wave 2B mating datums."""
    # Combined sweater BVH across all 6 parts
    full_sweater_bvh = cu.build_bvh_from_objects(objs, evaluated=False)
    body_obj = bpy.data.objects["Sweater_Body_Sleeves"]
    collar_obj = bpy.data.objects["Sweater_Turtleneck_Collar"]
    cuff_l_obj = bpy.data.objects["Sweater_WristCuff_L"]
    cuff_r_obj = bpy.data.objects["Sweater_WristCuff_R"]
    patch_l_obj = bpy.data.objects["Sweater_ElbowPatch_L"]
    patch_r_obj = bpy.data.objects["Sweater_ElbowPatch_R"]

    # 1. Per-object topology & all-vertex base-body clearance audit
    mesh_stats: dict[str, dict] = {}
    total_verts = 0
    total_polys = 0
    total_pen_verts = 0

    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        mg = max((len(f.verts) for f in bm.faces), default=0)
        bm.free()

        mw = o.matrix_world
        dists_all: list[float] = []
        dists_ext: list[float] = []
        pen_all = 0
        for v in o.data.vertices:
            wp = mw @ v.co
            loc, nrm, _, _ = body_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            dists_all.append(sd)
            if sd < 0.0:
                pen_all += 1
            if o != body_obj or v.index in outer_vert_indices:
                dists_ext.append(sd)
        dists_all.sort()
        dists_ext.sort()
        total_verts += len(o.data.vertices)
        total_polys += len(o.data.polygons)
        total_pen_verts += pen_all
        mesh_stats[o.name] = {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "non_manifold_edges": nm,
            "zero_area_faces": za,
            "loose_verts": lv,
            "max_gon": mg,
            "materials": [s.material.name for s in o.material_slots if s.material],
            "all_verts_penetration_count": pen_all,
            "all_verts_min_clearance_mm": round(dists_all[0], 2) if dists_all else 0.0,
            "exterior_min_clearance_mm": round(dists_ext[0], 2) if dists_ext else 0.0,
            "exterior_median_clearance_mm": round(dists_ext[len(dists_ext) // 2], 2) if dists_ext else 0.0,
            "exterior_max_clearance_mm": round(dists_ext[-1], 2) if dists_ext else 0.0,
        }

    # 2. Exact zone clearances on exterior surface
    def _zone_clr(o: bpy.types.Object, pred) -> dict:
        vals: list[float] = []
        mw = o.matrix_world
        for v in o.data.vertices:
            if o == body_obj and v.index not in outer_vert_indices:
                continue
            wp = mw @ v.co
            if not pred(wp):
                continue
            loc, nrm, _, _ = body_bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                vals.append((wp - loc).dot(nrm.normalized()) * 1000.0)
        if not vals:
            return {"count": 0}
        vals.sort()
        return {
            "count": len(vals),
            "pen_count": sum(1 for x in vals if x < 0.0),
            "min_mm": round(vals[0], 2),
            "p05_mm": round(vals[int(0.05 * (len(vals) - 1))], 2),
            "median_mm": round(vals[len(vals) // 2], 2),
            "p95_mm": round(vals[int(0.95 * (len(vals) - 1))], 2),
            "max_mm": round(vals[-1], 2),
        }

    clearances = {
        "total_all_verts_penetration_count": total_pen_verts,
        "waist_tuck_z945_1015": _zone_clr(body_obj, lambda p: 0.945 <= p.z <= 1.015 and abs(p.x) < 0.22),
        "torso_mid_z1020_1480": _zone_clr(body_obj, lambda p: 1.020 <= p.z <= 1.480 and abs(p.x) < 0.24),
        "shoulders_top_z1480_1545": _zone_clr(body_obj, lambda p: 1.480 <= p.z <= 1.545 and 0.09 <= abs(p.x) <= 0.27),
        "sleeves_x240_705": _zone_clr(body_obj, lambda p: 0.240 <= abs(p.x) <= 0.705),
        "collar_all_vs_neck_chin": _zone_clr(collar_obj, lambda _p: True),
        "collar_front_top_vs_chin": _zone_clr(collar_obj, lambda p: p.y < -0.04 and p.z > 1.545),
        "wrist_cuff_L": _zone_clr(cuff_l_obj, lambda _p: True),
        "wrist_cuff_R": _zone_clr(cuff_r_obj, lambda _p: True),
        "elbow_patch_L": _zone_clr(patch_l_obj, lambda _p: True),
        "elbow_patch_R": _zone_clr(patch_r_obj, lambda _p: True),
    }

    # 3. Wave 2B Mating Datums!
    # (a) Wrist cuff datums for 03_bare_hands_nails & 04_harness_quiver_strap_armguard
    cuff_l_pts = [cuff_l_obj.matrix_world @ v.co for v in cuff_l_obj.data.vertices]
    wrist_cuff_end_x = round(max(p.x for p in cuff_l_pts), 5)
    cuff_r_pts = [cuff_r_obj.matrix_world @ v.co for v in cuff_r_obj.data.vertices]
    wrist_cuff_end_x_r = round(min(p.x for p in cuff_r_pts), 5)

    # Measure inner & outer cuff radii right at distal opening (x in 0.742..0.752)
    cy_w, cz_w = _interp_axis(axis_map, axis_xs, 0.748)
    dist_cuff_pts = [p for p in cuff_l_pts if 0.738 <= p.x <= 0.752]
    # Inner wall points are closer to axis, outer wall points are further
    r_list = sorted(math.hypot(p.y - cy_w, p.z - cz_w) for p in dist_cuff_pts)
    n_half = max(1, len(r_list) // 2)
    inner_pts = [p for p in dist_cuff_pts if math.hypot(p.y - cy_w, p.z - cz_w) <= r_list[n_half]]
    outer_pts = [p for p in dist_cuff_pts if math.hypot(p.y - cy_w, p.z - cz_w) > r_list[n_half]]
    wrist_cuff_inner_r = {
        "x_ref_m": 0.748,
        "center_yz_m": [round(cy_w, 5), round(cz_w, 5)],
        "inner_ry_m": round(max(abs(p.y - cy_w) for p in inner_pts), 5) if inner_pts else 0.027,
        "inner_rz_m": round(max(abs(p.z - cz_w) for p in inner_pts), 5) if inner_pts else 0.023,
        "inner_r_min_m": round(min(math.hypot(p.y - cy_w, p.z - cz_w) for p in inner_pts), 5) if inner_pts else 0.022,
        "inner_r_avg_m": round(sum(math.hypot(p.y - cy_w, p.z - cz_w) for p in inner_pts) / max(1, len(inner_pts)), 5),
        "outer_ry_m": round(max(abs(p.y - cy_w) for p in outer_pts), 5) if outer_pts else 0.030,
        "outer_rz_m": round(max(abs(p.z - cz_w) for p in outer_pts), 5) if outer_pts else 0.026,
        "outer_r_avg_m": round(sum(math.hypot(p.y - cy_w, p.z - cz_w) for p in outer_pts) / max(1, len(outer_pts)), 5),
    }

    # (b) Waist tuck profile across Z = 0.945..1.020 m for 05_tactical_belt_cargo_pants
    waist_slices = []
    for z in [0.945, 0.960, 0.975, 0.990, 1.005, 1.020]:
        orig = Vector((0.0, 0.0, z))
        rec = {"z_m": round(z, 3)}
        for lbl, d in (
            ("front_neg_y_m", Vector((0, -1, 0))),
            ("back_pos_y_m", Vector((0, 1, 0))),
            ("left_pos_x_m", Vector((1, 0, 0))),
            ("right_neg_x_m", Vector((-1, 0, 0))),
        ):
            hl, _, _, _ = full_sweater_bvh.ray_cast(orig + d * 0.35, -d, 0.34)
            if hl is not None:
                rec[lbl] = round(hl.y if "y" in lbl else hl.x, 5)
        if "left_pos_x_m" in rec and "front_neg_y_m" in rec and "back_pos_y_m" in rec:
            rec["half_width_x_m"] = round(rec["left_pos_x_m"], 5)
            rec["half_depth_y_m"] = round(0.5 * (rec["back_pos_y_m"] - rec["front_neg_y_m"]), 5)
            rec["center_y_m"] = round(0.5 * (rec["back_pos_y_m"] + rec["front_neg_y_m"]), 5)
        waist_slices.append(rec)

    waist_tuck_r = {
        "z_span_m": [WAIST_HEM_Z, 1.015],
        "belt_center_z_m": 0.985,
        "belt_z_outer_rx_m": waist_slices[3].get("half_width_x_m", 0.175),
        "belt_z_outer_ry_m": waist_slices[3].get("half_depth_y_m", 0.120),
        "belt_z_front_y_m": waist_slices[3].get("front_neg_y_m", -0.115),
        "belt_z_back_y_m": waist_slices[3].get("back_pos_y_m", 0.124),
        "clearance_over_base_body_mm": clearances["waist_tuck_z945_1015"],
        "slices": waist_slices,
    }

    # (c) Shoulder outer top Z profile across X = 0.09..0.27 m + torso slices for 04_harness_quiver_strap_armguard
    shoulder_profile = []
    peak_sh_z = 0.0
    for x in [0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.25, 0.27]:
        # Cast downward rays across Y in [-0.04..+0.06] to measure true shoulder crest top Z
        best_z = 0.0
        best_y = 0.0
        for y in [-0.03, -0.015, 0.0, 0.015, 0.03, 0.045, 0.06]:
            hl, _, _, _ = full_sweater_bvh.ray_cast(Vector((x, y, 1.65)), Vector((0, 0, -1)), 0.25)
            if hl is not None and hl.z > best_z:
                best_z = hl.z
                best_y = y
        if 0.11 <= x <= 0.26:
            peak_sh_z = max(peak_sh_z, best_z)
        shoulder_profile.append({"x_m": round(x, 3), "top_z_m": round(best_z, 5), "crest_y_m": round(best_y, 4)})

    torso_slices = []
    for z in [1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50]:
        orig = Vector((0.0, 0.0, z))
        rec = {"z_m": round(z, 3)}
        for lbl, d in (
            ("front_neg_y_m", Vector((0, -1, 0))),
            ("back_pos_y_m", Vector((0, 1, 0))),
            ("left_pos_x_m", Vector((1, 0, 0))),
        ):
            hl, _, _, _ = full_sweater_bvh.ray_cast(orig + d * 0.40, -d, 0.39)
            if hl is not None:
                rec[lbl] = round(hl.y if "y" in lbl else hl.x, 5)
        torso_slices.append(rec)

    # (d) Left forearm (+X) sleeve & cuff profile for 04_harness_quiver_strap_armguard (archer's bracer + 2 olive straps!)
    left_forearm_profile = []
    for x in [0.44, 0.47, 0.49, 0.52, 0.55, 0.58, 0.61, 0.64, 0.67, 0.70, 0.71, 0.725, 0.74, 0.752]:
        cy, cz = _interp_axis(axis_map, axis_xs, x)
        orig = Vector((x, cy, cz))
        rec = {"x_m": round(x, 3), "center_yz_m": [round(cy, 5), round(cz, 5)]}
        r_vals = []
        for lbl, th in (
            ("front_neg_y_r_m", 0.0),
            ("dorsal_ant_r_m", math.pi * 0.25),
            ("top_pos_z_r_m", math.pi * 0.5),
            ("dorsal_post_r_m", math.pi * 0.75),
            ("back_pos_y_r_m", math.pi),
            ("bot_neg_z_r_m", -math.pi * 0.5),
        ):
            d = _arm_dir_yz(th)
            hl, _, _, _ = full_sweater_bvh.ray_cast(orig + d * 0.16, -d, 0.155)
            if hl is not None:
                rv = (hl - orig).dot(d)
                rec[lbl] = round(rv, 5)
                r_vals.append(rv)
        if r_vals:
            rec["avg_r_m"] = round(sum(r_vals) / len(r_vals), 5)
            rec["max_r_m"] = round(max(r_vals), 5)
        left_forearm_profile.append(rec)

    # 4. Collar bounding datums
    collar_pts = [collar_obj.matrix_world @ v.co for v in collar_obj.data.vertices]
    collar_datums = {
        "z_min_m": round(min(p.z for p in collar_pts), 5),
        "z_max_m": round(max(p.z for p in collar_pts), 5),
        "front_top_z_m": round(max(p.z for p in collar_pts if p.y < -0.055 and abs(p.x) < 0.03), 5),
        "back_top_z_m": round(max(p.z for p in collar_pts if p.y > 0.025 and abs(p.x) < 0.03), 5),
        "outer_half_x_m": round(max(abs(p.x) for p in collar_pts), 5),
        "front_min_y_m": round(min(p.y for p in collar_pts), 5),
        "back_max_y_m": round(max(p.y for p in collar_pts), 5),
    }

    # 5. Exact material invariant audit (strictly PART_TURTLENECK_SWEATER materials)
    part_mats = {s.material for o in objs for s in o.material_slots if s.material}
    mats_audit = []
    for m in sorted(part_mats, key=lambda x: x.name):
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
        if bsdf:
            mats_audit.append({
                "name": m.name,
                "sheen_weight": round(float(bsdf.inputs["Sheen Weight"].default_value), 4),
                "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
                "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4),
                "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4),
                "emission_sampling": str(getattr(m.cycles, "emission_sampling", "NONE")),
            })

    # 6. Symmetry audit across bounding boxes
    all_pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    sym_audit = {
        "x_min_m": round(min(p.x for p in all_pts), 5),
        "x_max_m": round(max(p.x for p in all_pts), 5),
        "x_mid_m": round(0.5 * (min(p.x for p in all_pts) + max(p.x for p in all_pts)), 6),
        "y_min_m": round(min(p.y for p in all_pts), 5),
        "y_max_m": round(max(p.y for p in all_pts), 5),
        "z_min_m": round(min(p.z for p in all_pts), 5),
        "z_max_m": round(max(p.z for p in all_pts), 5),
    }

    return {
        "part": "02_turtleneck_sweater_sleeves",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "native_tiled_uv0": {
            "rib_knit_tile_m": RIB_TILE_M,
            "rib_pitch_mm": 4.5,
            "torso_wales_circumference": 224,
            "sleeve_wales_circumference": 72,
            "collar_wales_circumference": 120,
            "cuff_wales_circumference": 56,
            "elbow_patch_tile_m": PATCH_TILE_M,
            "wear_color_attribute": WEAR_ATTR,
            "wear_channels": {"R": "dry_dust_wear", "G": "fold_seam_ao", "B": "fold_ridge_lift"},
        },
        "wrist_cuff_end_x": wrist_cuff_end_x,
        "wrist_cuff_end_x_left": wrist_cuff_end_x,
        "wrist_cuff_end_x_right": wrist_cuff_end_x_r,
        "wrist_cuff_x_span_m": [CUFF_START_X, CUFF_END_X],
        "wrist_cuff_inner_r": wrist_cuff_inner_r,
        "waist_tuck_r": waist_tuck_r,
        "shoulder_outer_top_z": round(peak_sh_z, 5),
        "shoulder_outer_top_profile": shoulder_profile,
        "torso_outer_slices": torso_slices,
        "collar_datums_m": collar_datums,
        "elbow_patch_datums_m": {
            "x_span_left": [round(ELBOW_X_CENTER - ELBOW_PATCH_HALF_X, 4), round(ELBOW_X_CENTER + ELBOW_PATCH_HALF_X, 4)],
            "x_span_right": [round(-(ELBOW_X_CENTER + ELBOW_PATCH_HALF_X), 4), round(-(ELBOW_X_CENTER - ELBOW_PATCH_HALF_X), 4)],
            "arc_width_m": round(2.0 * ELBOW_PATCH_HALF_ARC, 4),
            "theta_center_rad": round(ELBOW_PATCH_THETA, 4),
            "surface_side": "posterior_+Y_olecranon",
        },
        "left_forearm_sleeve_profile": left_forearm_profile,
        "clearances_vs_base_body_mm": clearances,
        "symmetry_audit": sym_audit,
        "materials_audit": mats_audit,
        "totals": {
            "objects": len(objs),
            "verts": total_verts,
            "polys": total_polys,
            "all_verts_penetration_count": total_pen_verts,
        },
        "mesh_stats": mesh_stats,
    }


# ---------------------------------------------------------------------------
# 9. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COL_NAME)
    mats = create_materials()

    bb_obj, body_bvh, _bb_meta = load_base_body()
    axis_xs = [0.20 + (0.77 - 0.20) * k / 57.0 for k in range(58)]
    axis_map = _sample_arm_axis(body_bvh, axis_xs)

    body_sleeves, outer_bvh, outer_vert_indices = build_sweater_body_sleeves(
        bb_obj, body_bvh, axis_map, axis_xs, mats["rib_knit"], col
    )
    collar = build_turtleneck_collar(body_bvh, outer_bvh, mats["rib_knit"], col)
    cuff_l = build_wrist_cuff(body_bvh, axis_map, axis_xs, +1.0, mats["rib_knit"], col)
    cuff_r = build_wrist_cuff(body_bvh, axis_map, axis_xs, -1.0, mats["rib_knit"], col)
    patch_l = build_elbow_patch(outer_bvh, body_bvh, axis_map, axis_xs, +1.0, mats["elbow_patch"], col)
    patch_r = build_elbow_patch(outer_bvh, body_bvh, axis_map, axis_xs, -1.0, mats["elbow_patch"], col)

    objs = [body_sleeves, collar, cuff_l, cuff_r, patch_l, patch_r]

    # Ensure identity transform & clean scale=(1,1,1) on all objects
    for o in objs:
        o.location = (0.0, 0.0, 0.0)
        o.rotation_euler = (0.0, 0.0, 0.0)
        o.scale = (1.0, 1.0, 1.0)

    # Compute exact audits & Wave 2B mating datums BEFORE removing read-only base body
    meta = measure_metadata_and_audits(objs, body_bvh, axis_map, axis_xs, outer_vert_indices)

    # Remove read-only Leo_BaseBody and purge ALL orphan data so ONLY PART_TURTLENECK_SWEATER persists
    bpy.data.objects.remove(bb_obj, do_unlink=True)
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Save .blend and metadata.json
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] Saved {OUT_BLEND}")
    print(f"[DONE] Saved {OUT_META}")
    print(f"  Total objects={meta['totals']['objects']} verts={meta['totals']['verts']} polys={meta['totals']['polys']}")
    print(f"  ALL-VERT base_body penetration count = {meta['totals']['all_verts_penetration_count']}")
    print(f"  wrist_cuff_end_x = ±{meta['wrist_cuff_end_x']} m | shoulder_outer_top_z = {meta['shoulder_outer_top_z']} m")
    print(f"  collar z = [{meta['collar_datums_m']['z_min_m']}, {meta['collar_datums_m']['z_max_m']}] (front top={meta['collar_datums_m']['front_top_z_m']})")
    print(f"  waist tuck clr = {meta['clearances_vs_base_body_mm']['waist_tuck_z945_1015']}")
    print(f"  collar vs chin = {meta['clearances_vs_base_body_mm']['collar_front_top_vs_chin']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
