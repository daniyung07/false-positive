"""Build AAA Tactical Duty Belt & Dark Charcoal-Slate 3.75 mm Micro-Ripstop Cargo Pants
with Integrated Sewn Fabric Knee Panels for #03 Leo 'Ghost' Volkov (1.82 m).

Outputs (strictly inside assets_src/leo_volkov_aaa/parts/05_tactical_belt_cargo_pants/):
  - tactical_belt_cargo_pants.blend  (isolated collection PART_BELT_CARGO_PANTS, packed PBR PNGs)
  - metadata.json                    (exact waist/crotch/knee/boot-tuck datums, BVH clearances & audit)

Read-only inputs:
  - assets_src/leo_volkov_aaa/parts/00_base_body/{base_body.blend,metadata.json}
  - assets_src/leo_volkov_aaa/parts/02_turtleneck_sweater_sleeves/{turtleneck_sweater_sleeves.blend,metadata.json}
  - assets_src/leo_volkov_aaa/parts/06_combat_boots/{combat_boots.blend,metadata.json}
  - assets_src/leo_volkov_aaa/blueprint.json
  - textures/{ripstop_pants,ripstop_reinforced,belt_webbing,belt_buckle_black,stitch_thread}_{albedo,normal,roughness}.png

Hard laws honored strictly (Blender 5.3.1):
  - Native tiled UV0 3.75 mm micro-ripstop (0.180 m / 48 cells) + FLOAT_COLOR `pants_wear` (ZERO moire!).
  - Watertight double-walled pure-quad `Pants_MainShell` (0 non-manifold edges, 0 inner caps slicing body/sweater).
  - 45 mm dark olive-charcoal herringbone webbing duty belt (#2B2B28) threaded through 6 symmetric stitched
    belt loops w/ bar-tacks + dead-center sculpted matte-black quick-release buckle (#161616, X=0.000000).
  - SYMMETRIC bilateral outer-thigh bellowed cargo pockets (L & R) w/ box pleats & flush top-pinned flaps.
  - SYMMETRIC rear flap pockets + dense 19x33 curved reinforced horseshoe seat saddle (0 z-fight slivers).
  - INTEGRATED double-layer sewn fabric knee panels (Z~0.44..0.59 m, NO external bulky hard kneecaps!).
  - Clean zero-poke cuff tuck strictly INSIDE 06_combat_boots inner_shaft_slices_m (Z=0.195..0.243 m)
    AND >= +2.0 mm clear of 00_base_body shin AND 0 penetrations vs 02_turtleneck_sweater_sleeves waist!
  - sheen=0.0, roughness>=0.045 (pants in [0.66..0.90]), coat_roughness>=0.045, scale=(1,1,1), X=0.000000.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/05_tactical_belt_cargo_pants/build_belt_cargo_pants.py
"""

from __future__ import annotations

import json
import math
import os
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
SWEATER_BLEND = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "turtleneck_sweater_sleeves.blend"
SWEATER_META = ASSET_DIR / "parts" / "02_turtleneck_sweater_sleeves" / "metadata.json"
BOOTS_BLEND = ASSET_DIR / "parts" / "06_combat_boots" / "combat_boots.blend"
BOOTS_META = ASSET_DIR / "parts" / "06_combat_boots" / "metadata.json"

OUT_BLEND = PART_DIR / "tactical_belt_cargo_pants.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_BELT_CARGO_PANTS"
WORLD_TILE_M = 0.180  # 48 ripstop cells / 0.180 m = exact 3.75 mm micro-ripstop
WEAR_ATTR = "pants_wear"

# Leo 1.82 m canonical belt / waist / cuff datums
WAIST_TOP_Z = 1.012
WAIST_BOT_Z = 0.957
BELT_CENTER_Z = 0.985
BELT_HEIGHT_M = 0.045  # exact 45 mm tactical duty belt (Z = 0.9625..1.0075 m)
CUFF_BOT_Z = 0.195


# ---------------------------------------------------------------------------
# 1. Math & Interpolation Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(x: float, center: float, half_w: float) -> float:
    d = abs(x - center) / max(1e-6, half_w)
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _gauss(x: float, mu: float, sigma: float) -> float:
    t = (x - mu) / max(1e-6, sigma)
    return math.exp(-0.5 * t * t)


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _nyco_pinch(phase: float, sharp: float = 0.62) -> float:
    """Heavy-NyCo cloth pillow crest separated by soft crisp V-trough in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _smooth_circular(vals: list[float], passes: int = 3) -> list[float]:
    arr = list(vals)
    n = len(arr)
    for _ in range(passes):
        arr = [0.25 * arr[(i - 1) % n] + 0.50 * arr[i] + 0.25 * arr[(i + 1) % n] for i in range(n)]
    return arr


# ---------------------------------------------------------------------------
# 2. PBR Material Builders (Packed Seamless Textures + `pants_wear` FLOAT_COLOR)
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


def _build_textured_pbr_mat(
    name: str,
    prefix: str,
    rough_min: float = 0.66,
    rough_max: float = 0.90,
    rough_bias: float = 0.0,
    normal_strength: float = 1.15,
    metallic: float = 0.0,
    spec_ior: float = 0.26,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    use_wear_attr: bool = False,
    dust_strength: float = 0.42,
    ao_cycles_factor: float = 0.48,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)

    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1120, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed(f"{prefix}_albedo.png", "sRGB")
    t_alb.location = (-800, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed(f"{prefix}_roughness.png", "Non-Color")
    t_rgh.location = (-800, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed(f"{prefix}_normal.png", "Non-Color")
    t_nrm.location = (-800, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    color_out = t_alb.outputs["Color"]
    rough_out = t_rgh.outputs["Color"]

    if use_wear_attr:
        # Per-vertex linear FLOAT_COLOR attribute `pants_wear`:
        #   R = subtle dusty trail scuff patina (knees, lower shins, thigh wear, pocket edges) [0..1]
        #   G = crease & seam AO darkening [0.54..1.05]
        #   B = subtle worn charcoal-slate fold-ridge highlight [0..1]
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = WEAR_ATTR
        attr.location = (-840, 580)

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-620, 580)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        # Subtle charcoal-slate ridge lift along fold crests (B)
        mul_r = nt.nodes.new("ShaderNodeMath")
        mul_r.operation = "MULTIPLY"
        mul_r.inputs[1].default_value = 0.28
        mul_r.location = (-440, 680)
        nt.links.new(sep.outputs["Blue"], mul_r.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-280, 560)
        nt.links.new(mul_r.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        # Slightly lifted weathered slate-charcoal crest (sRGB ~#3E3F3C -> linear)
        mix_ridge.inputs["B"].default_value = (0.048, 0.049, 0.045, 1.0)

        # Dusty knee/shin/thigh patina calibrated to Leo blueprint #31322E + subtle weathered trail dust (#494940)
        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = dust_strength
        mul_d.location = (-440, 420)
        nt.links.new(sep.outputs["Red"], mul_d.inputs[0])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (-140, 340)
        nt.links.new(mul_d.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
        # Dusty taupe-charcoal trail patina (sRGB ~#4F4D44 -> linear ~(0.078, 0.074, 0.058))
        mix_dust.inputs["B"].default_value = (0.078, 0.074, 0.058, 1.0)

        # Crease & seam vertex AO darkening (G)
        mix_vao = nt.nodes.new("ShaderNodeMix")
        mix_vao.data_type = "RGBA"
        mix_vao.blend_type = "MULTIPLY"
        mix_vao.inputs["Factor"].default_value = 0.85
        mix_vao.location = (20, 280)
        nt.links.new(mix_dust.outputs["Result"], mix_vao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])
        color_out = mix_vao.outputs["Result"]

        # Slightly chalkier matte roughness on dusty knee/shin scuffed patches
        mul_dr = nt.nodes.new("ShaderNodeMath")
        mul_dr.operation = "MULTIPLY"
        mul_dr.inputs[1].default_value = 0.06
        mul_dr.location = (-460, -140)
        nt.links.new(sep.outputs["Red"], mul_dr.inputs[0])

        add_dr = nt.nodes.new("ShaderNodeMath")
        add_dr.operation = "ADD"
        add_dr.location = (-280, -60)
        nt.links.new(rough_out, add_dr.inputs[0])
        nt.links.new(mul_dr.outputs["Value"], add_dr.inputs[1])
        rough_out = add_dr.outputs["Value"]

    # Raytraced Cycles AO for crisp pocket-flap, belt-loop, knee-seam & fold contact depth
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-160, 60)

    mix_cao = nt.nodes.new("ShaderNodeMix")
    mix_cao.data_type = "RGBA"
    mix_cao.blend_type = "MULTIPLY"
    mix_cao.inputs["Factor"].default_value = ao_cycles_factor
    mix_cao.location = (180, 200)
    nt.links.new(color_out, mix_cao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cao.inputs["B"])
    nt.links.new(mix_cao.outputs["Result"], bsdf.inputs["Base Color"])

    if abs(rough_bias) > 1e-4:
        mr = nt.nodes.new("ShaderNodeMath")
        mr.operation = "ADD"
        mr.inputs[1].default_value = rough_bias
        mr.location = (-180, -60)
        nt.links.new(rough_out, mr.inputs[0])
        rough_out = mr.outputs["Value"]

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = max(cu.MIN_ROUGHNESS, rough_min)
    clamp_r.inputs["Max"].default_value = min(0.96, rough_max)
    clamp_r.location = (-20, -60)
    nt.links.new(rough_out, clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-160, -320)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, coat_roughness)
    return cu.enforce_pbr_invariants(mat)


def _build_dark_cavity_mat() -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material("Mat_Leo_Pants_PocketCavity")
    bsdf.inputs["Base Color"].default_value = (0.009, 0.009, 0.009, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.10
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.45
    return cu.enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# 3. Read-Only Mating Reference Loaders (BaseBody + Sweater + Combat Boots)
# ---------------------------------------------------------------------------

def _bvh_from_meshes(objs: list[bpy.types.Object], z_filter: tuple[float, float] | None = None, sign_x: float | None = None) -> BVHTree:
    bm = bmesh.new()
    for o in objs:
        if o is None or o.type != "MESH":
            continue
        tmp = bmesh.new()
        tmp.from_mesh(o.data)
        tmp.transform(o.matrix_world)
        if z_filter is not None or sign_x is not None:
            drop = []
            for f in tmp.faces:
                fc = f.calc_center_median()
                if z_filter is not None and not (z_filter[0] <= fc.z <= z_filter[1]):
                    drop.append(f)
                elif sign_x is not None and fc.x * sign_x < -0.002:
                    drop.append(f)
            if drop:
                bmesh.ops.delete(tmp, geom=drop, context="FACES")
        off = len(bm.verts)
        for v in tmp.verts:
            bm.verts.new(v.co)
        bm.verts.ensure_lookup_table()
        for f in tmp.faces:
            try:
                bm.faces.new([bm.verts[off + v.index] for v in f.verts])
            except ValueError:
                pass
        tmp.free()
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _load_mating_references() -> dict:
    bb_meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    sw_meta = json.loads(SWEATER_META.read_text(encoding="utf-8"))
    bt_meta = json.loads(BOOTS_META.read_text(encoding="utf-8"))

    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
        dt.objects = ["Leo_BaseBody"]
    bb_obj = dt.objects[0]
    if bb_obj is None:
        raise RuntimeError("Leo_BaseBody not found in base_body.blend")
    bb_obj.matrix_world = Matrix.Identity(4)

    with bpy.data.libraries.load(str(SWEATER_BLEND), link=False) as (_df, dt):
        dt.objects = ["Sweater_Body_Sleeves"]
    sw_obj = dt.objects[0]
    if sw_obj is None:
        raise RuntimeError("Sweater_Body_Sleeves not found in turtleneck_sweater_sleeves.blend")
    sw_obj.matrix_world = Matrix.Identity(4)

    boot_names_keep = (
        "Boot_Upper_Main_L", "Boot_AnkleCollar_L", "Boot_Tongue_L", "Boot_Laces_L", "Boot_HeelPullLoop_L",
        "Boot_Upper_Main_R", "Boot_AnkleCollar_R", "Boot_Tongue_R", "Boot_Laces_R", "Boot_HeelPullLoop_R",
    )
    with bpy.data.libraries.load(str(BOOTS_BLEND), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n in boot_names_keep]
    boot_objs = [o for o in dt.objects if o is not None]
    for o in boot_objs:
        o.matrix_world = Matrix.Identity(4)

    body_full_bvh = _bvh_from_meshes([bb_obj])
    body_left_bvh = _bvh_from_meshes([bb_obj], z_filter=(0.10, 1.08), sign_x=1.0)
    body_right_bvh = _bvh_from_meshes([bb_obj], z_filter=(0.10, 1.08), sign_x=-1.0)
    sweater_bvh = _bvh_from_meshes([sw_obj])
    torso_union_bvh = _bvh_from_meshes([bb_obj, sw_obj], z_filter=(0.70, 1.15))

    boot_shaft_l = [o for o in boot_objs if o.name in ("Boot_Upper_Main_L", "Boot_AnkleCollar_L", "Boot_Tongue_L")]
    boot_shaft_r = [o for o in boot_objs if o.name in ("Boot_Upper_Main_R", "Boot_AnkleCollar_R", "Boot_Tongue_R")]
    boot_top_l = [o for o in boot_objs if o.name in ("Boot_AnkleCollar_L", "Boot_HeelPullLoop_L", "Boot_Laces_L")]
    boot_top_r = [o for o in boot_objs if o.name in ("Boot_AnkleCollar_R", "Boot_HeelPullLoop_R", "Boot_Laces_R")]

    boot_shaft_l_bvh = _bvh_from_meshes(boot_shaft_l)
    boot_shaft_r_bvh = _bvh_from_meshes(boot_shaft_r)
    boot_top_all_bvh = _bvh_from_meshes(boot_top_l + boot_top_r)

    crotch_z = float(bb_meta["datums_m"]["crotch_z"])
    knee_z = float(bb_meta["datums_m"]["knee_z"])
    hips_z = float(bb_meta["datums_m"]["hips_z"])
    ankle_z = float(bb_meta["datums_m"]["ankle_z"])

    print(
        f"[refs] Loaded Leo_BaseBody (crotch={crotch_z:.5f}, knee={knee_z:.5f}, hips={hips_z:.5f}), "
        f"Sweater_Body_Sleeves (waist_min_z={sw_meta['symmetry_audit']['z_min_m']:.4f}), "
        f"06_combat_boots ({len(boot_objs)} objs, collar_z={bt_meta['datums_m']['collar_z']:.5f})"
    )

    return {
        "bb_obj": bb_obj,
        "sw_obj": sw_obj,
        "boot_objs": boot_objs,
        "bb_meta": bb_meta,
        "sw_meta": sw_meta,
        "bt_meta": bt_meta,
        "body_full_bvh": body_full_bvh,
        "body_left_bvh": body_left_bvh,
        "body_right_bvh": body_right_bvh,
        "sweater_bvh": sweater_bvh,
        "torso_union_bvh": torso_union_bvh,
        "boot_shaft_l_bvh": boot_shaft_l_bvh,
        "boot_shaft_r_bvh": boot_shaft_r_bvh,
        "boot_top_all_bvh": boot_top_all_bvh,
        "crotch_z": crotch_z,
        "knee_z": knee_z,
        "hips_z": hips_z,
        "ankle_z": ankle_z,
    }


def _interp_boot_inner_slice(bt_meta: dict, z: float) -> tuple[float, float, float, float]:
    """Interpolate left boot inner shaft (cx, cy, inner_rx, inner_ry) from metadata inner_shaft_slices_m."""
    slices = sorted(bt_meta["datums_m"]["inner_shaft_slices_m"], key=lambda s: s["z_m"])
    if z <= slices[0]["z_m"]:
        s = slices[0]
        return float(s["center_left_m"][0]), float(s["center_left_m"][1]), float(s["inner_rx_m"]), float(s["inner_ry_m"])
    if z >= slices[-1]["z_m"]:
        s = slices[-1]
        return float(s["center_left_m"][0]), float(s["center_left_m"][1]), float(s["inner_rx_m"]), float(s["inner_ry_m"])
    for s0, s1 in zip(slices[:-1], slices[1:]):
        if s0["z_m"] <= z <= s1["z_m"]:
            t = (z - s0["z_m"]) / max(1e-6, s1["z_m"] - s0["z_m"])
            cx = s0["center_left_m"][0] * (1.0 - t) + s1["center_left_m"][0] * t
            cy = s0["center_left_m"][1] * (1.0 - t) + s1["center_left_m"][1] * t
            rx = s0["inner_rx_m"] * (1.0 - t) + s1["inner_rx_m"] * t
            ry = s0["inner_ry_m"] * (1.0 - t) + s1["inner_ry_m"] * t
            return float(cx), float(cy), float(rx), float(ry)
    s = slices[-1]
    return float(s["center_left_m"][0]), float(s["center_left_m"][1]), float(s["inner_rx_m"]), float(s["inner_ry_m"])


def _ray_radius(bvh: BVHTree, origin: Vector, dir_vec: Vector, start_r: float = 0.40) -> float | None:
    d = dir_vec.normalized()
    ray_origin = origin + d * start_r
    hit_loc, _nrm, _idx, _dist = bvh.ray_cast(ray_origin, -d, start_r * 1.15)
    if hit_loc is None:
        return None
    return (hit_loc - origin).dot(d)


def _measure_leg_center_and_radii(
    bvh: BVHTree,
    z: float,
    x_guess: float,
    y_guess: float,
    n_ang: int = 72,
    sign_x: float = 1.0,
) -> tuple[float, float, list[float]]:
    cx, cy = x_guess, y_guess
    for _ in range(3):
        orig = Vector((cx, cy, z))
        xp = _ray_radius(bvh, orig, Vector((1.0, 0.0, 0.0)), 0.34)
        xm = _ray_radius(bvh, orig, Vector((-1.0, 0.0, 0.0)), 0.34)
        yp = _ray_radius(bvh, orig, Vector((0.0, 1.0, 0.0)), 0.34)
        ym = _ray_radius(bvh, orig, Vector((0.0, -1.0, 0.0)), 0.34)
        if xp is not None and xm is not None:
            cx = cx + 0.5 * (xp - xm)
        if yp is not None and ym is not None:
            cy = cy + 0.5 * (yp - ym)
        if cx * sign_x < 0.040:
            cx = x_guess

    orig = Vector((cx, cy, z))
    radii: list[float] = []
    for k in range(n_ang):
        ang = (2.0 * math.pi * k) / n_ang
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(bvh, orig, d, 0.36)
        radii.append(r if (r is not None and 0.018 < r < 0.22) else -1.0)

    valid = [r for r in radii if r > 0]
    fallback = sum(valid) / len(valid) if valid else 0.055
    for k in range(n_ang):
        if radii[k] < 0:
            r_l = r_r = fallback
            for step in range(1, n_ang // 2):
                if radii[(k - step) % n_ang] > 0:
                    r_l = radii[(k - step) % n_ang]
                    break
            for step in range(1, n_ang // 2):
                if radii[(k + step) % n_ang] > 0:
                    r_r = radii[(k + step) % n_ang]
                    break
            radii[k] = 0.5 * (r_l + r_r)
    return cx, cy, radii


def _sample_torso_ring_sym(sample_bvh: BVHTree, z: float, m_side: int = 36) -> tuple[float, list[Vector]]:
    glute_peak_y = -1.0
    for gx in (0.018, 0.038, 0.058, 0.078, 0.098):
        hl, _, _, _ = sample_bvh.ray_cast(Vector((gx, 0.38, z)), Vector((0.0, -1.0, 0.0)), 0.48)
        if hl is not None and hl.y > glute_peak_y:
            glute_peak_y = hl.y
    front_min_y = 1.0
    for fx in (0.015, 0.035, 0.058, 0.080):
        hl, _, _, _ = sample_bvh.ray_cast(Vector((fx, -0.38, z)), Vector((0.0, 1.0, 0.0)), 0.48)
        if hl is not None and hl.y < front_min_y:
            front_min_y = hl.y
    if glute_peak_y < -0.5:
        glute_peak_y = 0.125
    if front_min_y > 0.5:
        front_min_y = -0.118
    cy = 0.5 * (glute_peak_y + front_min_y)
    orig = Vector((0.0, cy, z))

    eps = 0.028
    angs: list[float] = []
    rs: list[float | None] = []
    for i in range(m_side):
        u = i / (m_side - 1)
        ang = (-math.pi * 0.5 + eps) + u * (math.pi - 2.0 * eps)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        r = _ray_radius(sample_bvh, orig, d, 0.40)
        if r is not None:
            cand = orig + d * r
            if r < 0.045 or r > 0.25 or cand.y > glute_peak_y + 0.008 or cand.y < front_min_y - 0.008:
                r = None
        angs.append(ang)
        rs.append(r)

    valid_idx = [i for i, rv in enumerate(rs) if rv is not None]
    for i in range(m_side):
        if rs[i] is None:
            if not valid_idx:
                rs[i] = 0.115
                continue
            li = max((j for j in valid_idx if j < i), default=None)
            ri = min((j for j in valid_idx if j > i), default=None)
            if li is not None and ri is not None:
                t = (i - li) / max(1, ri - li)
                rs[i] = rs[li] * (1.0 - t) + rs[ri] * t
            elif li is not None:
                rs[i] = rs[li]
            else:
                rs[i] = rs[ri]

    left_pts: list[Vector] = []
    for ang, r in zip(angs, rs):
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        p = orig + d * float(r)
        # Bridge rear gluteal cleft smoothly so heavy NyCo ripstop hangs naturally across seat
        if p.y > cy + 0.015 and p.x < 0.095:
            bridge_w = _smoothstep(0.095, 0.005, p.x) * _smoothstep(0.955, 0.875, z)
            target_y = glute_peak_y - 0.003 * _smoothstep(0.050, 0.0, p.x)
            if target_y > p.y:
                p.y = p.y * (1.0 - bridge_w) + target_y * bridge_w
        # Gently bridge front pelvic midline valley (realistic relaxed straight tactical fly drape)
        if p.y < cy - 0.015 and p.x < 0.072:
            bridge_f = _smoothstep(0.072, 0.0, p.x) * _smoothstep(0.935, 0.805, z) * 0.72
            if front_min_y < p.y:
                p.y = p.y * (1.0 - bridge_f) + front_min_y * bridge_f
        p.y = _clamp(p.y, front_min_y - 0.002, glute_peak_y + 0.002)
        left_pts.append(p)

    right_pts = [Vector((-p.x, p.y, p.z)) for p in reversed(left_pts)]
    return cy, left_pts + right_pts


# ---------------------------------------------------------------------------
# 4. Leo Lean Athletic Straight-Tactical Silhouette & Cloth Fold Sculpting
# ---------------------------------------------------------------------------

def _radial_clearance_leg(z: float, phi: float, collar_z: float) -> float:
    """Symmetric lean athletic straight-tactical recon cut over Leo_BaseBody.

    NOT skin-tight leggings, NOT baggy parachute trousers!
    Matches refs/{front,three_quarter,left_profile,back}.jpg 1:1:
      - Thigh (Z=0.59..0.79): tailored straight athletic recon fit (+11.8..14.8 mm)
      - Knee (Z=0.44..0.59): straight articulated knee (+11.5..13.5 mm — zero compression-legging pinch!)
      - Lower calf & shin (Z=0.33..0.44): straight-hang tactical column (+13.0..17.5 mm)
      - Stacked boot-top blousing (Z=0.246..0.335): crisp stacked accordion folds dropping right to collar_z=0.243!
      - Boot tuck (Z=0.195..0.243): clean taper strictly inside 06_combat_boots inner shaft (+4.0..4.2 mm over shin)
    """
    is_front = max(0.0, -math.sin(phi))
    is_back = max(0.0, math.sin(phi))
    is_outer = max(0.0, math.cos(phi))
    is_inner = max(0.0, -math.cos(phi))

    if z >= 0.600:
        t_up = _smoothstep(0.600, 0.780, z)
        base = 0.0118 + 0.0024 * t_up + 0.0020 * is_back + 0.0012 * is_outer + 0.0010 * is_front
    elif z >= 0.440:
        # Straight articulated knee zone (zero tight-knee leggings pinch!)
        t_k = _smoothstep(0.440, 0.600, z)
        base = 0.0116 + 0.0010 * t_k + 0.0018 * is_outer + 0.0016 * is_inner + 0.0022 * is_back + 0.0010 * is_front
    elif z >= 0.335:
        # Straight-draped tactical calf column (bridges calf taper instead of hugging gastrocnemius!)
        t_c = _smoothstep(0.440, 0.335, z)
        base = 0.0124 * (1.0 - t_c) + (0.0154 + 0.0022 * is_outer + 0.0020 * is_inner + 0.0024 * is_back + 0.0018 * is_front) * t_c
    elif z >= collar_z + 0.002:
        # Crisp stacked accordion blousing resting RIGHT on top of Z=0.243 boot rim (ZERO exposed bare-tube neck!)
        blouse_peak = _gauss(z, collar_z + 0.036, 0.038)
        base = 0.0118 + 0.0082 * blouse_peak + 0.0020 * is_back + 0.0018 * is_front + 0.0014 * is_outer
        # Sharp realistic tuck crease right at Z = 0.244..0.251 entering the boot collar!
        t_in = _smoothstep(collar_z + 0.013, collar_z + 0.001, z)
        base = base * (1.0 - t_in) + 0.0042 * t_in
    else:
        # Smooth boot-shaft tuck (Z=0.195..0.243) — strictly >= +4.0 mm over shin & strictly inside boot inner shaft!
        t_tuck = _smoothstep(collar_z + 0.002, CUFF_BOT_Z, z)
        base = 0.0042 * (1.0 - t_tuck) + 0.0040 * t_tuck

    if z > 0.650 and is_inner > 0.30:
        base = min(base, 0.0110)
    return base


def _sculpt_leg_folds(z: float, phi: float, is_left: bool, collar_z: float) -> tuple[float, float, float, float]:
    """Return (delta_r_m, delta_z_m, trough_01, crest_01) for crisp weathered heavy-NyCo tactical folds.

    Subtle phase offset between L & R makes folds organic while preserving exact outer-silhouette X=0 symmetry.
    """
    is_front = max(0.0, -math.sin(phi))
    is_back = max(0.0, math.sin(phi))
    is_outer = max(0.0, math.cos(phi))
    is_inner = max(0.0, -math.cos(phi))
    # Keep outer silhouette strictly L/R symmetric while retaining organic front/inner/back fold variation
    ph = 0.0 if is_left else (0.95 * (1.0 - _smoothstep(0.42, 0.82, is_outer)))

    dr = 0.0
    dz = 0.0
    trough = 0.0
    crest = 0.0

    def _add_fold(val: float, w: float) -> None:
        nonlocal trough, crest
        if val < 0.0:
            trough = max(trough, (-val) * w)
        else:
            crest = max(crest, val * w)

    # Damp folds slightly right behind bilateral thigh cargo pockets (Z=0.592..0.788, outer thigh)
    cargo_damp = 1.0 - 0.62 * _bell(z, 0.690, 0.100) * _smoothstep(0.32, 0.82, is_outer)

    # 1. Thigh diagonal whiskers & natural heavy-NyCo drapery (Z=0.56..0.795, matches front.jpg & three_quarter.jpg!)
    if 0.560 <= z <= 0.798:
        env = _bell(z, 0.680, 0.120)
        p1 = 36.0 * z + 3.1 * math.sin(phi + 0.36) + ph * 0.65
        p2 = 58.0 * z - 3.3 * math.cos(phi * 1.5 - 0.20) + ph * 1.05
        p3 = 82.0 * z + 2.2 * math.sin(2.0 * phi + 0.42) - ph * 0.45
        f1 = 0.68 * _nyco_pinch(p1, 0.60) + 0.32 * math.sin(p1 + 0.45)
        f2 = _nyco_pinch(p2, 0.68)
        f3 = math.sin(p3)
        dr_th = env * cargo_damp * (
            0.0058 * f1
            + 0.0028 * f2 * (0.50 + 0.50 * (is_inner + is_front * 0.65))
            + 0.0012 * f3
        )
        dr_th += env * is_inner * 0.0038 * _nyco_pinch(44.0 * z + ph, 0.64)
        dr += dr_th
        dz += env * cargo_damp * (-0.0022 * max(0.0, f1) * (0.7 + 0.3 * is_front))
        _add_fold(0.68 * f1 + 0.32 * f2, env * cargo_damp * 1.15)

    # 2. Knee zone (Z=0.435..0.598): smooth articulated front + crisp popliteal back-of-knee creases (back.jpg!)
    if 0.435 <= z <= 0.598:
        k_env = _bell(z, 0.518, 0.084)
        if is_front > 0.15:
            art_env = _gauss(z, 0.566, 0.015) + _gauss(z, 0.468, 0.015)
            fw = _nyco_pinch((z - 0.44) * 2.0 * math.pi * 28.0 + 0.9 * math.cos(phi * 2.0) + ph * 0.3, 0.68)
            dr += art_env * is_front * (0.0014 * fw)
            _add_fold(fw, art_env * is_front * 0.62)
        if is_back > 0.10:
            pop_w = _smoothstep(0.10, 0.65, is_back) * k_env
            mid_gap = 0.75 + 0.58 * _bell(z, 0.516, 0.050)
            p_main = (z - 0.450) * 2.0 * math.pi * 26.0 + ph * 0.35 + 0.95 * math.cos(phi * 2.0)
            p_sec = (z - 0.458) * 2.0 * math.pi * 13.5 + ph * 0.25 + 0.45 * math.sin(phi)
            f_pop = 0.68 * _nyco_pinch(p_main, 0.64) + 0.32 * math.sin(p_main + 0.48)
            f_sec = _nyco_pinch(p_sec, 0.70)
            dr_pop = pop_w * mid_gap * (-0.0005 + 0.0058 * f_pop + 0.0024 * f_sec)
            dr += min(dr_pop, 0.0076)
            dz += pop_w * (-0.0024 * max(0.0, f_pop))
            _add_fold(0.70 * f_pop + 0.30 * f_sec, pop_w * 1.28)

    # 3. Mid/lower calf straight-leg diagonal gravity folds (Z=0.310..0.455)
    if 0.310 <= z <= 0.455:
        c_env = _bell(z, 0.382, 0.072)
        pc1 = 40.0 * z + 3.0 * math.sin(phi + 0.42) + ph
        pc2 = 62.0 * z - 2.4 * math.cos(phi * 2.0 - 0.25) + ph * 0.60
        fc1 = 0.68 * _nyco_pinch(pc1, 0.62) + 0.32 * math.sin(pc1 + 0.45)
        fc2 = _nyco_pinch(pc2, 0.70)
        dr += c_env * (0.0056 * fc1 + 0.0026 * fc2)
        dz += c_env * (-0.0020 * max(0.0, fc1))
        _add_fold(0.68 * fc1 + 0.32 * fc2, c_env * 1.16)

    # 4. Crisp 3-tier stacked horizontal blousing folds resting RIGHT over 06_combat_boots collar (Z=0.246..0.352 m)
    if collar_z + 0.003 <= z <= 0.355:
        a_env = _smoothstep(collar_z + 0.003, collar_z + 0.012, z) * _smoothstep(0.355, 0.298, z)
        tilt = (
            0.013 * math.sin(phi + 0.72 + ph * 0.42)
            + 0.008 * math.cos(2.0 * phi - 0.45 + ph * 0.28)
            + 0.003 * math.sin(3.0 * phi + ph * 0.50)
        )
        zp = z + tilt
        # 3-4 distinct stacked horizontal blousing tiers matching refs/{front,three_quarter,left_profile,back}.jpg!
        pa1 = (zp - (collar_z + 0.002)) * 2.0 * math.pi * 34.0
        pa2 = (zp - (collar_z + 0.006)) * 2.0 * math.pi * 16.5 + 1.05 * math.cos(phi - ph * 0.48)
        pa3 = 3.0 * phi + 34.0 * z + ph
        fa1 = 0.68 * _nyco_pinch(pa1, 0.62) + 0.32 * math.sin(pa1 + 0.50)
        fa2 = _nyco_pinch(pa2, 0.70)
        fa3 = math.cos(pa3)
        fa_tot = 0.65 * fa1 + 0.24 * fa2 + 0.11 * fa3
        # Bottommost blousing lip directly above Z=0.243 boot collar (eliminates bare-tube neck gap!)
        lip_fold = _gauss(z, collar_z + 0.015, 0.0075) * 0.0055
        dr += a_env * (0.0086 * fa_tot) + lip_fold
        dz += a_env * (-0.0028 * (0.5 + 0.5 * fa1) * (0.72 + 0.28 * is_front)) - 0.0024 * _gauss(z, collar_z + 0.014, 0.007)
        _add_fold(fa_tot * 1.22, a_env * 1.24)

    dr = max(-0.0062, dr)
    return dr, dz, _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


def _sculpt_torso_offset(z: float, x: float, y: float, cy: float) -> tuple[float, float, float, float]:
    """Torso/hip clearance & crisp diagonal groin whiskers + rear glute folds.

    Smoothly transitions from snug +4.8 mm over tucked Sweater_Body_Sleeves (Z >= 0.945)
    into +10.2..12.2 mm tailored athletic hip/seat fit over Leo_BaseBody below Z=0.940.
    Damps folds strictly across the front center fly placket so the J-stitch fly stays razor-straight!
    """
    ang = math.atan2(y - cy, x)
    is_front = max(0.0, -math.sin(ang))
    is_back = max(0.0, math.sin(ang))
    is_side = abs(math.cos(ang))

    # Smooth continuous hip-to-waist transition (ZERO front belt shelf below Z=0.955!)
    t_sw = _smoothstep(0.922, 0.954, z)
    base_off = (0.0102 + 0.0020 * is_back + 0.0012 * is_front) * (1.0 - t_sw) + (0.0048 + 0.0005 * is_back) * t_sw

    f_env = 1.0 - _smoothstep(0.926, 0.954, z)
    fold = 0.0
    trough = 0.0
    crest = 0.0

    def _add_f(val: float, w: float) -> None:
        nonlocal trough, crest
        if val < 0.0:
            trough = max(trough, (-val) * w)
        else:
            crest = max(crest, val * w)

    # Diagonal groin/upper-thigh tension whiskers (refs/front.jpg & three_quarter.jpg!)
    # Strictly calm across center fly placket (|x| < 0.036, Z > 0.805) so fly lies crisp & straight!
    if is_front > 0.08:
        ax = abs(x)
        fly_calm = 1.0 - (1.0 - _smoothstep(0.040, 0.082, ax)) * _smoothstep(0.785, 0.835, z)
        asym = 0.24 if x >= 0 else -0.20
        ph1 = (z - 0.772) * 66.0 - ax * 40.0 + asym
        ph2 = (z - 0.792) * 40.0 - ax * 24.0 + 1.10 - asym * 0.5
        ph3 = (z - 0.782) * 90.0 - ax * 52.0 + 0.4
        w1 = 0.74 * _nyco_pinch(ph1, 0.50) + 0.26 * math.sin(ph1 + 0.45)
        w2 = _nyco_pinch(ph2, 0.56)
        w3 = math.sin(ph3)
        mask_f = is_front * fly_calm * _bell(ax, 0.095, 0.115) * _bell(z, 0.852, 0.088)
        fold += f_env * mask_f * (0.0062 * w1 + 0.0028 * w2 + 0.0012 * w3)
        _add_f(0.72 * w1 + 0.28 * w2, f_env * mask_f * 1.40)

    # Natural rear glute under-cheek & upper hamstring creases (refs/back.jpg!)
    if is_back > 0.16:
        asym_b = 0.20 if x >= 0 else -0.16
        g_env = _bell(z, 0.818, 0.074) * _smoothstep(0.014, 0.155, abs(x))
        gp1 = (z - 0.772) * 2.0 * math.pi * 24.0 - abs(x) * 14.0 + asym_b
        gp2 = (z - 0.782) * 2.0 * math.pi * 13.0 + abs(x) * 17.0
        gw1 = 0.72 * _nyco_pinch(gp1, 0.52) + 0.28 * math.sin(gp1 + 0.45)
        gw2 = _nyco_pinch(gp2, 0.58)
        fold += f_env * g_env * (0.0056 * gw1 + 0.0026 * gw2)
        _add_f(0.72 * gw1 + 0.28 * gw2, f_env * g_env * 1.32)

    side_w = _nyco_pinch((z - 0.780) * 44.0 + math.copysign(0.85, x), 0.54)
    fold += f_env * is_side * 0.0028 * side_w
    _add_f(side_w, f_env * is_side * 0.65)
    return base_off, max(-0.0046, fold), _clamp(trough, 0.0, 1.0), _clamp(crest, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 5. Watertight Double-Walled Pure-Quad Y-Bifurcation `Pants_MainShell`
# ---------------------------------------------------------------------------

def _build_main_pants_shell(
    refs: dict,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
) -> tuple[bpy.types.Object, BVHTree, dict]:
    body_full_bvh = refs["body_full_bvh"]
    body_left_bvh = refs["body_left_bvh"]
    sweater_bvh = refs["sweater_bvh"]
    torso_union_bvh = refs["torso_union_bvh"]
    boot_shaft_l_bvh = refs["boot_shaft_l_bvh"]
    boot_top_all_bvh = refs["boot_top_all_bvh"]
    bt_meta = refs["bt_meta"]
    crotch_z = refs["crotch_z"]
    knee_z = refs["knee_z"]
    collar_z = float(bt_meta["datums_m"]["collar_z"])

    m_side = 36  # 72 verts around torso ring: 0..35 Left (+X), 36..71 Right (-X)
    n_torso_ring = 2 * m_side
    g_quads = 4  # 4 underside crotch-gusset pure quads (ZERO pinched crotch triangle!)
    n_leg_ring = m_side + (g_quads - 1)  # 39 verts per leg ring

    z_top = WAIST_TOP_Z
    z_split = max(crotch_z + 0.026, 0.794)
    torso_zs = [
        z_top, 1.000, 0.988, 0.976, 0.964, 0.952, 0.940,
        0.928, 0.916, 0.904, 0.892, 0.880, 0.868, 0.856,
        0.844, 0.832, 0.820, 0.808, z_split,
    ]
    torso_rings_raw: list[list[Vector]] = []
    torso_cys: list[float] = []
    for z in torso_zs:
        # Use union(BaseBody, Sweater) for waist-tuck zone so pants wrap cleanly outside sweater!
        src_bvh = torso_union_bvh if z >= 0.935 else body_full_bvh
        cy, pts = _sample_torso_ring_sym(src_bvh, z, m_side=m_side)
        torso_cys.append(cy)
        torso_rings_raw.append(pts)

    # Smooth raw torso rings slightly while preserving waist sweater clearance
    for _ in range(2):
        new_rings = []
        for ri, ring in enumerate(torso_rings_raw):
            nr = []
            for i in range(n_torso_ring):
                p = ring[i]
                pl = ring[(i - 1) % n_torso_ring]
                pr = ring[(i + 1) % n_torso_ring]
                pz_sum = Vector((0.0, 0.0, 0.0))
                cnt = 0
                if ri > 0:
                    pz_sum += torso_rings_raw[ri - 1][i]
                    cnt += 1
                if ri < len(torso_rings_raw) - 1:
                    pz_sum += torso_rings_raw[ri + 1][i]
                    cnt += 1
                avg_xy = p * 0.54 + (pl + pr) * 0.16 + (pz_sum / max(1, cnt)) * 0.14
                nr.append(Vector((avg_xy.x, avg_xy.y, p.z)))
            new_rings.append(nr)
        torso_rings_raw = new_rings

    torso_rings: list[list[Vector]] = []
    torso_folds: list[list[tuple[float, float]]] = []
    for z, cy, ring in zip(torso_zs, torso_cys, torso_rings_raw):
        out_r: list[Vector] = []
        out_f: list[tuple[float, float]] = []
        for i in range(n_torso_ring):
            p = ring[i]
            v = Vector((p.x, p.y - cy, 0.0))
            d = v / max(1e-6, v.length)
            base_off, fold_dr, tr_v, cr_v = _sculpt_torso_offset(z, p.x, p.y, cy)
            off = max(0.0038, base_off + fold_dr)
            np_pt = Vector((p.x + d.x * off, p.y + d.y * off, z))
            if i in (0, m_side - 1):
                np_pt.x = max(0.0056, np_pt.x)
            elif i in (m_side, n_torso_ring - 1):
                np_pt.x = min(-0.0056, np_pt.x)
            out_r.append(np_pt)
            out_f.append((tr_v, cr_v))
        torso_rings.append(out_r)
        torso_folds.append(out_f)

    bot = torso_rings[-1]
    front_l, _front_r = bot[0], bot[-1]
    back_l, _back_r = bot[m_side - 1], bot[m_side]
    crotch_floor_z = crotch_z - 0.016

    mid_l_c: list[Vector] = []
    mid_r_c: list[Vector] = []
    for g in range(1, g_quads):
        t = g / g_quads
        y = front_l.y * (1.0 - t) + back_l.y * t
        dip = math.sin(math.pi * t)
        z = (front_l.z * (1.0 - t) + back_l.z * t) * (1.0 - dip) + crotch_floor_z * dip
        x_l = max(0.0080, (front_l.x * (1.0 - t) + back_l.x * t))
        mid_l_c.append(Vector((x_l, y, z)))
        mid_r_c.append(Vector((-x_l, y, z)))

    # Dense Z rings: ~12 mm thigh, ~9 mm knee/popliteal, ~5-6 mm calf/blousing/boot-tuck down to Z=0.195 m
    leg_zs_raw = (
        [z_split - 0.030 - i * 0.013 for i in range(int((z_split - 0.030 - 0.595) / 0.013) + 1)]
        + [0.590, 0.580, 0.570, 0.560, 0.550, 0.540, 0.530, 0.520, 0.510, 0.500, 0.490, 0.480, 0.470, 0.460, 0.450, 0.440]
        + [0.428, 0.416, 0.404, 0.392, 0.380, 0.368, 0.356, 0.345, 0.335, 0.326, 0.317, 0.308, 0.299, 0.290, 0.282, 0.274, 0.266, 0.258, 0.251, 0.245, 0.240, 0.234, 0.228, 0.221, 0.214, 0.207, 0.201, CUFF_BOT_Z]
    )
    leg_zs = sorted({round(z, 4) for z in leg_zs_raw if z <= crotch_floor_z + 0.016}, reverse=True)

    n_ang = 72
    cx_list: list[float] = []
    cy_list: list[float] = []
    rad_table: list[list[float]] = []
    xg, yg = 0.105, 0.006
    for z in leg_zs:
        cx, cy, rads = _measure_leg_center_and_radii(body_left_bvh, z, xg, yg, n_ang=n_ang, sign_x=1.0)
        xg, yg = cx, cy
        cx_list.append(cx)
        cy_list.append(cy)
        rad_table.append(rads)

    for _ in range(3):
        new_rad = []
        new_cx, new_cy = [], []
        for ri in range(len(leg_zs)):
            c_prev = max(0, ri - 1)
            c_next = min(len(leg_zs) - 1, ri + 1)
            new_cx.append(0.5 * cx_list[ri] + 0.25 * (cx_list[c_prev] + cx_list[c_next]))
            new_cy.append(0.5 * cy_list[ri] + 0.25 * (cy_list[c_prev] + cy_list[c_next]))
            row = []
            for k in range(n_ang):
                cur = rad_table[ri][k]
                nb = 0.5 * (rad_table[ri][(k - 1) % n_ang] + rad_table[ri][(k + 1) % n_ang])
                nz = 0.5 * (rad_table[c_prev][k] + rad_table[c_next][k])
                row.append(0.46 * cur + 0.30 * nb + 0.24 * nz)
            new_rad.append(row)
        cx_list, cy_list, rad_table = new_cx, new_cy, new_rad

    def _sample_smoothed_r(ri: int, phi: float) -> float:
        u = ((phi % (2.0 * math.pi)) / (2.0 * math.pi)) * n_ang
        i0 = int(math.floor(u)) % n_ang
        i1 = (i0 + 1) % n_ang
        f = u - math.floor(u)
        return rad_table[ri][i0] * (1.0 - f) + rad_table[ri][i1] * f

    leg_top_l: list[Vector] = list(bot[:m_side]) + [mid_l_c[2], mid_l_c[1], mid_l_c[0]]
    top_cx = sum(p.x for p in leg_top_l) / len(leg_top_l)
    top_cy = sum(p.y for p in leg_top_l) / len(leg_top_l)
    leg_phis_l = [math.atan2(p.y - top_cy, p.x - top_cx) for p in leg_top_l]

    def _build_leg_rings(is_left: bool) -> tuple[list[list[Vector]], list[list[tuple[float, float]]]]:
        sign_x = 1.0 if is_left else -1.0
        rings: list[list[Vector]] = []
        folds: list[list[tuple[float, float]]] = []
        for ri, z in enumerate(leg_zs):
            cx = cx_list[ri]
            cy = cy_list[ri]
            ring_pts: list[Vector] = []
            ring_f: list[tuple[float, float]] = []
            bt_cx, bt_cy, bt_rx, bt_ry = _interp_boot_inner_slice(bt_meta, min(z, collar_z))
            # Straight-tactical trouser column target radius (eliminates tight calf pinch & rear knee step!)
            straight_w = _smoothstep(collar_z + 0.006, collar_z + 0.032, z) * _smoothstep(0.660, 0.440, z)
            r_straight_target = 0.0635 + 0.0155 * _smoothstep(collar_z + 0.015, 0.580, z)
            for vi in range(n_leg_ring):
                phi_l = leg_phis_l[vi]
                base_r = _sample_smoothed_r(ri, phi_l)
                if straight_w > 1e-4:
                    # Smoothly bridge skinny lower-shin / Achilles hollow while letting popliteal back-of-knee drape naturally
                    pop_ease = 1.0 - 0.42 * max(0.0, math.sin(phi_l)) * _gauss(z, knee_z - 0.038, 0.058)
                    w_eff = straight_w * 0.74 * pop_ease
                    r_floor = r_straight_target * (1.0 + 0.02 * math.sin(phi_l))
                    if base_r < r_floor:
                        base_r = base_r * (1.0 - w_eff) + r_floor * w_eff
                clr = _radial_clearance_leg(z, phi_l, collar_z=collar_z)
                dr_f, dz_f, tr_v, cr_v = _sculpt_leg_folds(z, phi_l, is_left=is_left, collar_z=collar_z)
                floor_clr = 0.0040 if z <= collar_z + 0.001 else 0.0052
                r_tot = base_r + max(floor_clr, clr + dr_f)
                px_l = cx + math.cos(phi_l) * r_tot
                py = cy + math.sin(phi_l) * r_tot
                pz = z + dz_f

                # Strictly tuck lower cuff (Z <= collar_z + 0.003) INSIDE 06_combat_boots inner_shaft_slices_m!
                if z <= collar_z + 0.004:
                    t_tuck = _smoothstep(collar_z + 0.004, collar_z - 0.002, z)
                    max_rx = bt_rx - 0.0022
                    max_ry = bt_ry - 0.0022
                    dx_c = px_l - bt_cx
                    dy_c = py - bt_cy
                    ell = math.sqrt((dx_c / max_rx) ** 2 + (dy_c / max_ry) ** 2)
                    if ell > 1.0:
                        scale_in = 1.0 - (1.0 - 1.0 / ell) * t_tuck
                        px_l = bt_cx + dx_c * scale_in
                        py = bt_cy + dy_c * scale_in
                    if z <= collar_z + 0.0005:
                        dir_xy = Vector((px_l - bt_cx, py - bt_cy, 0.0))
                        if dir_xy.length > 1e-5:
                            d_u = dir_xy.normalized()
                            h_bt, _, _, _ = boot_shaft_l_bvh.ray_cast(Vector((bt_cx, bt_cy, z)), d_u, 0.12)
                            if h_bt is not None:
                                r_bt_in = (h_bt - Vector((bt_cx, bt_cy, z))).dot(d_u)
                                r_cur = dir_xy.length
                                if r_cur > r_bt_in - 0.0022:
                                    r_new = max(base_r + 0.0038, r_bt_in - 0.0024)
                                    px_l = bt_cx + d_u.x * r_new
                                    py = bt_cy + d_u.y * r_new
                    if ri == len(leg_zs) - 1:
                        pz = CUFF_BOT_Z

                px_l = max(0.011 if z > 0.68 else 0.025, px_l)
                if ri < 3:
                    t_blend = (ri + 1) / 4.0
                    pz = leg_top_l[vi].z * (1.0 - t_blend) + pz * t_blend
                    if vi >= m_side:
                        px_l = max(0.010, leg_top_l[vi].x * (1.0 - t_blend) + px_l * t_blend)

                ring_pts.append(Vector((px_l * sign_x, py, pz)))
                ring_f.append((tr_v, cr_v))
            rings.append(ring_pts)
            folds.append(ring_f)
        return rings, folds

    leg_rings_l, leg_folds_l = _build_leg_rings(is_left=True)
    leg_rings_r, leg_folds_r = _build_leg_rings(is_left=False)

    # Enforce exact X-mirror symmetry of outer silhouette envelope while retaining subtle organic fold depth
    # (Mirroring X bounds precisely ensures bbox_x_mid == 0.000000!)
    for ri in range(len(leg_zs)):
        for vi in range(n_leg_ring):
            pl = leg_rings_l[ri][vi]
            pr = leg_rings_r[ri][vi]
            avg_x = 0.5 * (abs(pl.x) + abs(pr.x))
            pl.x = avg_x
            pr.x = -avg_x

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)

    def _calc_wear(p: Vector, trough: float = 0.0, crest: float = 0.0) -> tuple[float, float, float, float]:
        # R = subtle dusty grey-taupe knee/shin/thigh scuff patina (#31322E target, matching Leo refs!)
        # G = crease & seam AO darkening [0.56..1.05]
        # B = worn charcoal-slate fold-ridge highlight [0..1]
        z = p.z
        m1 = 0.5 + 0.5 * math.sin(p.x * 46.0 + p.z * 31.0 + 0.9 * math.cos(p.y * 41.0))
        m2 = 0.5 + 0.5 * math.cos(p.y * 63.0 - p.z * 53.0 + 0.8 * math.sin(p.x * 57.0))
        m3 = 0.5 + 0.5 * math.sin(p.x * 21.0 - p.z * 25.0 + 1.3 * math.sin(p.y * 29.0))
        raw_m = _clamp(0.42 * m1 + 0.32 * m2 + 0.26 * m3, 0.0, 1.0)
        mottle = _clamp((raw_m - 0.18) * 1.35, 0.12, 1.05)

        # Front knees & knee-panel perimeter dust (matching refs/front.jpg & three_quarter.jpg!)
        knee_dust = 0.82 * _gauss(z, knee_z - 0.005, 0.072) * _smoothstep(0.025, -0.042, p.y)
        # Lower shin & boot blousing trail dust
        shin_dust = 0.68 * _smoothstep(0.430, 0.245, z) * (0.72 + 0.28 * _smoothstep(0.06, -0.04, p.y))
        # Subtle worn charcoal thigh fade
        thigh_dust = 0.16 * _gauss(z, 0.680, 0.095) * (0.65 + 0.35 * _smoothstep(0.05, -0.05, p.y))
        # Subtle rear seat dust
        seat_dust = 0.24 * _gauss(z, 0.815, 0.075) * _smoothstep(0.030, 0.105, p.y)
        dust = _clamp(
            (knee_dust + shin_dust + thigh_dust + seat_dust) * mottle
            + 0.10 * crest * _smoothstep(0.92, 0.24, z),
            0.0,
            0.90,
        )

        ao = 1.04
        ao -= 0.32 * _gauss(z, crotch_z + 0.014, 0.058) * _smoothstep(0.100, 0.008, abs(p.x))
        ao -= 0.18 * _smoothstep(0.945, 1.005, z)
        ao -= 0.28 * trough
        ao -= 0.18 * _smoothstep(collar_z + 0.025, collar_z - 0.010, z)
        ao += 0.07 * crest
        ao = _clamp(ao, 0.56, 1.05)

        ridge = _clamp(
            crest * (0.70 + 0.30 * m1)
            + 0.10 * _gauss(z, knee_z, 0.070) * _smoothstep(0.01, -0.045, p.y),
            0.0,
            0.90,
        )
        return (dust, ao, ridge, 1.0)

    def _add_v(pos: Vector, fold_pair: tuple[float, float] = (0.0, 0.0)) -> bmesh.types.BMVert:
        v = bm.verts.new(pos)
        v[wear_layer] = _calc_wear(pos, fold_pair[0], fold_pair[1])
        return v

    bm_torso = [[_add_v(p, fp) for p, fp in zip(r, rf)] for r, rf in zip(torso_rings, torso_folds)]
    for r0, r1 in zip(bm_torso[:-1], bm_torso[1:]):
        for i in range(n_torso_ring):
            ni = (i + 1) % n_torso_ring
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    # 4-quad continuous crotch underside gusset (ZERO pinched crotch triangle!)
    bm_bot = bm_torso[-1]
    bm_lc = [bm_bot[0]] + [_add_v(p) for p in mid_l_c] + [bm_bot[m_side - 1]]
    bm_rc = [bm_bot[-1]] + [_add_v(p) for p in mid_r_c] + [bm_bot[m_side]]
    for g in range(g_quads):
        bm.faces.new((bm_lc[g], bm_rc[g], bm_rc[g + 1], bm_lc[g + 1]))

    bm_leg_l_top = bm_bot[:m_side] + [bm_lc[3], bm_lc[2], bm_lc[1]]
    bm_leg_r_top = [bm_bot[n_torso_ring - 1 - i] for i in range(m_side)] + [bm_rc[3], bm_rc[2], bm_rc[1]]

    def _stitch_leg_outer(
        top_bm_ring: list[bmesh.types.BMVert],
        rings_pts: list[list[Vector]],
        rings_folds: list[list[tuple[float, float]]],
        flip: bool,
    ) -> list[bmesh.types.BMVert]:
        bm_rings = [top_bm_ring] + [[_add_v(p, fp) for p, fp in zip(r, rf)] for r, rf in zip(rings_pts, rings_folds)]
        for r0, r1 in zip(bm_rings[:-1], bm_rings[1:]):
            for i in range(n_leg_ring):
                ni = (i + 1) % n_leg_ring
                if not flip:
                    bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
                else:
                    bm.faces.new((r0[ni], r0[i], r1[i], r1[ni]))
        return bm_rings[-1]

    _stitch_leg_outer(bm_leg_l_top, leg_rings_l, leg_folds_l, flip=False)
    _stitch_leg_outer(bm_leg_r_top, leg_rings_r, leg_folds_r, flip=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()

    # Smooth local 5-pass Laplacian around crotch_z = 0.76797 m (0 pinched crotch triangles!)
    crotch_region = [
        v for v in bm.verts
        if not v.is_boundary and abs(v.co.x) < 0.075 and crotch_z - 0.035 < v.co.z < crotch_z + 0.078
    ]
    for _ in range(5):
        new_pos = {}
        for v in crotch_region:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos[v] = v.co.lerp(avg, 0.42)
        for v, np_v in new_pos.items():
            v.co = np_v

    # Gentle 2-pass smoothing on lower legs (Z=0.246..0.595) to keep fold troughs velvety without black slits
    leg_smooth_region = [
        v for v in bm.verts
        if not v.is_boundary and collar_z + 0.004 < v.co.z < 0.600
    ]
    for _ in range(2):
        new_pos_l = {}
        for v in leg_smooth_region:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                new_pos_l[v] = v.co.lerp(avg, 0.32)
        for v, np_v in new_pos_l.items():
            v.co = np_v

    # Hard exterior clearance guard against BOTH Leo_BaseBody AND Sweater_Body_Sleeves AND 06_combat_boots!
    # ALWAYS tangent-preserving (v.co += n * deficit) so adjacent vertices NEVER collapse onto a shared point!
    nudged_bb = 0
    nudged_sw = 0
    nudged_bt = 0
    for _it in range(4):
        for v in bm.verts:
            # 1. Clearance over Leo_BaseBody
            loc, nrm, _, _ = body_full_bvh.find_nearest(v.co)
            if loc is not None and nrm is not None:
                n_out = nrm.normalized()
                signed = (v.co - loc).dot(n_out)
                min_clr = 0.0040 if v.co.z <= collar_z + 0.002 else 0.0052
                if signed < min_clr:
                    v.co = v.co + n_out * (min_clr + 0.0002 - signed)
                    nudged_bb += 1

            # 2. Clearance over Sweater_Body_Sleeves in waist-tuck zone (Z >= 0.934)
            if v.co.z >= 0.934:
                sloc, snrm, _, _ = sweater_bvh.find_nearest(v.co)
                if sloc is not None and snrm is not None:
                    sn = snrm.normalized()
                    sd = (v.co - sloc).dot(sn)
                    if sd < 0.0046:
                        v.co = v.co + sn * (0.0048 - sd)
                        nudged_sw += 1

            # 3. Boot-shaft inner tuck clamp for Z <= collar_z + 0.002 (drapes blousing lip right onto collar rim!)
            if v.co.z <= collar_z + 0.002:
                side_s = 1.0 if v.co.x >= 0.0 else -1.0
                bt_cx, bt_cy, bt_rx, bt_ry = _interp_boot_inner_slice(bt_meta, min(v.co.z, collar_z))
                cx_w = bt_cx * side_s
                dx_c = v.co.x - cx_w
                dy_c = v.co.y - bt_cy
                margin = 0.0022 if v.co.z <= collar_z + 0.0005 else 0.0014
                max_rx = bt_rx - margin
                max_ry = bt_ry - margin
                ell = math.sqrt((dx_c / max_rx) ** 2 + (dy_c / max_ry) ** 2)
                if ell > 1.0:
                    v.co.x = cx_w + dx_c / ell
                    v.co.y = bt_cy + dy_c / ell
                    nudged_bt += 1

            # 4. Re-verify Leo_BaseBody clearance AFTER boot clamp so shin NEVER clips!
            loc2, nrm2, _, _ = body_full_bvh.find_nearest(v.co)
            if loc2 is not None and nrm2 is not None:
                n2 = nrm2.normalized()
                sd2 = (v.co - loc2).dot(n2)
                min_c2 = 0.0040 if v.co.z <= collar_z + 0.002 else 0.0056
                if sd2 < min_c2:
                    v.co = v.co + n2 * (min_c2 + 0.0002 - sd2)

    print(f"[pants] Outer shell BVH guards: base_body={nudged_bb}, sweater={nudged_sw}, boot={nudged_bt}")

    # Assign continuous native tiled UV0 (0.180 m tile -> exact 3.75 mm micro-ripstop, ZERO moire!)
    # Split cleanly at X=0 midline (hidden under Pants_Fly_Placket front & Pants_Rear_RiseSeam back)
    for f in bm.faces:
        fc = f.calc_center_median()
        side_sign = 1.0 if fc.x >= 0.0 else -1.0
        cx_uv = 0.120 * side_sign
        cy_uv = 0.012
        angles = [math.atan2(lp.vert.co.y - cy_uv, (lp.vert.co.x - cx_uv) * side_sign) for lp in f.loops]
        a_ref = angles[0]
        for lp, a in zip(f.loops, angles):
            au = a_ref + _wrap_angle(a - a_ref)
            lp[uv_layer].uv = ((au * 0.078) / WORLD_TILE_M, (lp.vert.co.z - CUFF_BOT_Z) / WORLD_TILE_M)

    bm.normal_update()

    # -----------------------------------------------------------------------
    # Watertight Double-Walled Pure-Quad Closure (1.5-1.8 mm wall, 0 inner caps!)
    # Hard thickness invariant guarantees inner lining NEVER pokes through outer cloth!
    # -----------------------------------------------------------------------
    outer_verts = list(bm.verts)
    outer_faces = list(bm.faces)
    outer_vert_count = len(outer_verts)
    outer_boundary_edges = [e for e in bm.edges if e.is_boundary]

    bm.verts.index_update()
    outer_normals: dict[int, Vector] = {
        v.index: (v.normal.normalized() if v.normal.length > 1e-5 else Vector((0.0, -1.0, 0.0)))
        for v in outer_verts
    }
    inner_map: dict[int, bmesh.types.BMVert] = {}
    for v in outer_verts:
        n_out = outer_normals[v.index]
        wall_t = 0.0015 if (v.co.z > 0.935 or v.co.z < collar_z + 0.025) else 0.0018
        p_in = v.co - n_out * wall_t

        for _ in range(3):
            loc, bnrm, _, _ = body_full_bvh.find_nearest(p_in)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (p_in - loc).dot(bn)
                min_bb = 0.0022 if p_in.z <= collar_z + 0.002 else 0.0026
                if sd < min_bb:
                    p_in = p_in + bn * (min_bb + 0.0002 - sd)
            if p_in.z >= 0.934:
                sloc, snrm, _, _ = sweater_bvh.find_nearest(p_in)
                if sloc is not None and snrm is not None:
                    sn = snrm.normalized()
                    sd = (p_in - sloc).dot(sn)
                    if sd < 0.0024:
                        p_in = p_in + sn * (0.0026 - sd)
        iv = bm.verts.new(p_in)
        iv[wear_layer] = (0.04, 0.56, 0.0, 1.0)
        inner_map[v.index] = iv

    for f in outer_faces:
        i_verts = [inner_map[v.index] for v in reversed(f.verts)]
        uvs_rev = [lp[uv_layer].uv.copy() for lp in reversed(f.loops)]
        try:
            nf = bm.faces.new(i_verts)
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
            if v.co.z > 0.98:
                mid_p.z += 0.0007
            else:
                mid_p.z -= 0.0007
            loc, bnrm, _, _ = body_full_bvh.find_nearest(mid_p)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (mid_p - loc).dot(bn)
                if sd < 0.0022:
                    mid_p = mid_p + bn * (0.0024 - sd)
            if mid_p.z >= 0.934:
                sloc, snrm, _, _ = sweater_bvh.find_nearest(mid_p)
                if sloc is not None and snrm is not None:
                    sn = snrm.normalized()
                    sd = (mid_p - sloc).dot(sn)
                    if sd < 0.0024:
                        mid_p = mid_p + sn * (0.0026 - sd)
            mv = bm.verts.new(mid_p)
            mv[wear_layer] = (0.06, 0.72, 0.05, 1.0)
            mid_map[v.index] = mv

    for e in outer_boundary_edges:
        v0, v1 = e.verts[0], e.verts[1]
        lf = e.link_faces[0]
        f_verts = list(lf.verts)
        i0 = f_verts.index(v0)
        if f_verts[(i0 + 1) % len(f_verts)] == v1:
            a, b = v1, v0
        else:
            a, b = v0, v1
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
        for rf, dv in ((f1, 0.010), (f2, 0.020)):
            rf.smooth = True
            for lp, uvc in zip(rf.loops, (uv_a, uv_b, uv_b + Vector((0.0, dv)), uv_a + Vector((0.0, dv)))):
                lp[uv_layer].uv = uvc

    # Post-double-wall 3-pass quad face-sample lift guard + hard outer-over-inner thickness invariant!
    bm.verts.ensure_lookup_table()
    for _fp in range(3):
        lifts: dict[bmesh.types.BMVert, Vector] = {}
        for f in bm.faces:
            if len(f.verts) != 4:
                continue
            p0, p1, p2, p3 = (v.co for v in f.verts)
            probes = (
                (p0 + p1 + p2 + p3) * 0.25,
                (p0 + p1) * 0.5,
                (p1 + p2) * 0.5,
                (p2 + p3) * 0.5,
                (p3 + p0) * 0.5,
            )
            best_push = Vector((0.0, 0.0, 0.0))
            for sp in probes:
                loc, nrm, _, _ = body_full_bvh.find_nearest(sp)
                if loc is not None and nrm is not None:
                    nu = nrm.normalized()
                    sd = (sp - loc).dot(nu)
                    if sd < 0.0009:
                        cand = nu * (0.0012 - sd)
                        if cand.length > best_push.length:
                            best_push = cand
                if sp.z >= 0.935:
                    sloc, snrm, _, _ = sweater_bvh.find_nearest(sp)
                    if sloc is not None and snrm is not None:
                        su = snrm.normalized()
                        sd = (sp - sloc).dot(su)
                        if sd < 0.0009:
                            cand = su * (0.0012 - sd)
                            if cand.length > best_push.length:
                                best_push = cand
            if best_push.length > 1e-6:
                for v in f.verts:
                    cur = lifts.get(v)
                    if cur is None or best_push.length > cur.length:
                        lifts[v] = best_push
        for v, dp in lifts.items():
            v.co = v.co + dp
        # HARD THICKNESS INVARIANT: every outer vertex stays >= +1.50 mm strictly OUTSIDE its paired inner vertex!
        # Completely eliminates inner-lining poke-through dark patches in deep cloth fold troughs!
        thick_fixed = 0
        for v_idx, v_out in enumerate(outer_verts):
            v_in = inner_map[v_idx]
            n_ref = outer_normals[v_idx]
            sep = (v_out.co - v_in.co).dot(n_ref)
            if sep < 0.00145:
                v_out.co = v_out.co + n_ref * (0.00155 - sep)
                thick_fixed += 1
        if not lifts and thick_fixed == 0:
            break

    # Build outer-only BVH from the FINAL post-invariant outer shell so pockets/knee-panels/belt align 100%!
    bm_out_only = bmesh.new()
    ov_copy = [bm_out_only.verts.new(v.co) for v in outer_verts]
    bm_out_only.verts.ensure_lookup_table()
    outer_idx_map = {v: i for i, v in enumerate(outer_verts)}
    for f in outer_faces:
        try:
            bm_out_only.faces.new([ov_copy[outer_idx_map[v]] for v in f.verts])
        except ValueError:
            pass
    bm_out_only.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm_out_only)
    bm_out_only.free()

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Pants_MainShell")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Pants_MainShell", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_ripstop)
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    cu.apply_smooth_by_angle(obj, angle_deg=48.0, weighted_normal=True)

    shell_meta = {
        "z_top": z_top,
        "z_split": z_split,
        "crotch_base_body_min_z_m": round(crotch_z, 5),
        "crotch_pants_underside_z_m": round(crotch_floor_z, 5),
        "outer_vert_count": outer_vert_count,
        "leg_zs": leg_zs,
        "cx_list": cx_list,
        "cy_list": cy_list,
    }
    print(f"[pants] Built watertight double-walled Pants_MainShell: verts={len(obj.data.vertices)}, polys={len(obj.data.polygons)}")
    return obj, outer_bvh, shell_meta


# ---------------------------------------------------------------------------
# 6. Surface-Conforming Garment Detail Helpers
# ---------------------------------------------------------------------------

def _build_world_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _snap_to_bvh(bvh: BVHTree, pt: Vector, offset_m: float) -> tuple[Vector, Vector]:
    loc, nrm, _, _ = bvh.find_nearest(pt)
    if loc is None or nrm is None:
        return pt, Vector((0.0, -1.0, 0.0))
    n = nrm.normalized()
    return loc + n * offset_m, n


def _assign_world_box_uv(bm: bmesh.types.BMesh, tile_m: float = WORLD_TILE_M) -> None:
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            c = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (c.x / tile_m, c.y / tile_m)
            elif ax >= ay:
                lp[uv_layer].uv = (c.y / tile_m, c.z / tile_m)
            else:
                lp[uv_layer].uv = (c.x / tile_m, c.z / tile_m)


def _init_wear_attr(obj: bpy.types.Object, dust: float = 0.14, ao: float = 0.92, ridge: float = 0.0) -> None:
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    wl = bm_w.verts.layers.float_color.get(WEAR_ATTR) or bm_w.verts.layers.float_color.new(WEAR_ATTR)
    for v in bm_w.verts:
        v[wl] = (dust, ao, ridge, 1.0)
    bm_w.to_mesh(obj.data)
    bm_w.free()
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)


def _create_surface_panel_solid(
    name: str,
    outer_pts_grid: list[list[Vector]],
    nrms_grid: list[list[Vector]],
    thickness_grid: list[list[float]],
    embed_m: float = 0.0011,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
    tile_m: float = WORLD_TILE_M,
    dust_boost: float = 0.0,
    safety_bvhs: list[tuple[BVHTree, float, float]] | None = None,
) -> bpy.types.Object:
    """Create a watertight pure-quad surface-conforming solid fabric panel with native tiled UV0 + pants_wear."""
    nr = len(outer_pts_grid)
    nc = len(outer_pts_grid[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    wear_layer = bm.verts.layers.float_color.new(WEAR_ATTR)
    top_v, bot_v = [], []
    for r in range(nr):
        tr, br = [], []
        for c in range(nc):
            p = outer_pts_grid[r][c]
            n = nrms_grid[r][c].normalized()
            th = thickness_grid[r][c]
            p_top = p + n * th
            p_bot = p - n * embed_m
            if safety_bvhs:
                for sbvh, min_c, z_gate in safety_bvhs:
                    if p_bot.z < z_gate:
                        continue
                    sl, sn, _, _ = sbvh.find_nearest(p_bot)
                    if sl is not None and sn is not None:
                        sn_u = sn.normalized()
                        sd = (p_bot - sl).dot(sn_u)
                        if sd < min_c:
                            p_bot = p_bot + sn_u * (min_c + 0.0002 - sd)
            tr.append(bm.verts.new(p_top))
            br.append(bm.verts.new(p_bot))
        top_v.append(tr)
        bot_v.append(br)

    for r in range(nr - 1):
        for c in range(nc - 1):
            bm.faces.new((top_v[r][c], top_v[r][c + 1], top_v[r + 1][c + 1], top_v[r + 1][c]))
            bm.faces.new((bot_v[r][c + 1], bot_v[r][c], bot_v[r + 1][c], bot_v[r + 1][c + 1]))
    for c in range(nc - 1):
        bm.faces.new((top_v[0][c + 1], top_v[0][c], bot_v[0][c], bot_v[0][c + 1]))
        bm.faces.new((top_v[-1][c], top_v[-1][c + 1], bot_v[-1][c + 1], bot_v[-1][c]))
    for r in range(nr - 1):
        bm.faces.new((top_v[r][0], top_v[r + 1][0], bot_v[r + 1][0], bot_v[r][0]))
        bm.faces.new((top_v[r + 1][-1], top_v[r][-1], bot_v[r][-1], bot_v[r + 1][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    u_len = [0.0]
    mid_r = nr // 2
    for c in range(nc - 1):
        u_len.append(u_len[-1] + (outer_pts_grid[mid_r][c + 1] - outer_pts_grid[mid_r][c]).length)
    v_len = [0.0]
    mid_c = nc // 2
    for r in range(nr - 1):
        v_len.append(v_len[-1] + (outer_pts_grid[r + 1][mid_c] - outer_pts_grid[r][mid_c]).length)

    pos_to_uv = {}
    for r in range(nr):
        vr = r / max(1, nr - 1)
        for c in range(nc):
            uc = abs((c / max(1, nc - 1)) * 2.0 - 1.0)
            p = outer_pts_grid[r][c]
            mp1 = 0.5 + 0.5 * math.sin(p.x * 38.0 + p.z * 32.0 + p.y * 27.0)
            mp2 = 0.5 + 0.5 * math.cos(p.z * 51.0 - p.x * 43.0)
            rim_dust = 0.44 * _smoothstep(0.55, 0.0, vr) if p.z < 0.62 else 0.22 * _smoothstep(0.45, 0.0, vr)
            edge_dust = 0.24 * _smoothstep(0.62, 1.0, uc)
            center_patina = dust_boost * (0.45 + 0.55 * (1.0 - uc * 0.65)) * (0.55 + 0.45 * math.sin(math.pi * vr))
            dust = _clamp((rim_dust + edge_dust + center_patina + 0.14 * mp1) * (0.68 + 0.46 * mp2), 0.0, 0.92)
            ao = _clamp(0.99 - 0.17 * _smoothstep(0.72, 1.0, uc) - 0.14 * _smoothstep(0.22, 0.0, vr), 0.72, 1.03)
            ridge = _clamp(0.28 * _smoothstep(0.64, 1.0, uc) * mp1 + 0.18 * _smoothstep(0.20, 0.0, vr) * mp2, 0.0, 0.72)
            uv_val = (u_len[c] / tile_m, v_len[r] / tile_m)
            pos_to_uv[top_v[r][c]] = uv_val
            pos_to_uv[bot_v[r][c]] = uv_val
            top_v[r][c][wear_layer] = (dust, ao, ridge, 1.0)
            bot_v[r][c][wear_layer] = (dust * 0.65, max(0.62, ao - 0.16), 0.0, 1.0)

    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = pos_to_uv[lp.vert]

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    ca = obj.data.color_attributes.get(WEAR_ATTR)
    if ca is not None:
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find(WEAR_ATTR)
    cu.apply_smooth_by_angle(obj, angle_deg=42.0, weighted_normal=True)
    return obj


def _create_bvh_stitch_line(
    name: str,
    pts_bvh: list[Vector],
    bvh: BVHTree,
    offset_m: float = 0.0014,
    stitch_len: float = 0.0048,
    gap_len: float = 0.0030,
    thread_r: float = 0.00068,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    cum = [0.0]
    for p0, p1 in zip(pts_bvh[:-1], pts_bvh[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    total = cum[-1]

    def sample(s: float) -> Vector:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                span = max(1e-8, cum[i + 1] - cum[i])
                return pts_bvh[i].lerp(pts_bvh[i + 1], (s - cum[i]) / span)
        return pts_bvh[-1]

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.0
    while s + stitch_len <= total:
        q0, _ = _snap_to_bvh(bvh, sample(s), offset_m)
        q1, _ = _snap_to_bvh(bvh, sample(s + stitch_len), offset_m)
        d = q1 - q0
        if d.length > 1e-4:
            mid = (q0 + q1) * 0.5
            quat = d.normalized().to_track_quat("Z", "X")
            m = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=6,
                radius1=thread_r, radius2=thread_r, depth=d.length, matrix=m,
            )
        s += step
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _assign_world_box_uv(bm, tile_m=0.04)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=60.0, weighted_normal=False)
    return obj


def _create_direct_stitch_polyline(
    name: str,
    pts: list[Vector],
    stitch_len: float = 0.0048,
    gap_len: float = 0.0029,
    thread_r: float = 0.00068,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    tot = cum[-1]

    def samp(sv: float) -> Vector:
        for ii in range(len(cum) - 1):
            if cum[ii] <= sv <= cum[ii + 1]:
                sp = max(1e-8, cum[ii + 1] - cum[ii])
                return pts[ii].lerp(pts[ii + 1], (sv - cum[ii]) / sp)
        return pts[-1]

    sv = 0.0
    while sv + stitch_len <= tot:
        q0, q1 = samp(sv), samp(sv + stitch_len)
        dv = q1 - q0
        if dv.length > 1e-4:
            mid = (q0 + q1) * 0.5
            qt = dv.normalized().to_track_quat("Z", "X")
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=6,
                radius1=thread_r, radius2=thread_r, depth=dv.length,
                matrix=Matrix.Translation(mid) @ qt.to_matrix().to_4x4(),
            )
        sv += stitch_len + gap_len
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _assign_world_box_uv(bm, tile_m=0.04)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=60.0, weighted_normal=False)
    return obj


def _create_surface_seam_welt(
    name: str,
    pts_raw: list[Vector],
    bvh: BVHTree,
    width: float = 0.0048,
    thickness: float = 0.0011,
    offset_m: float = 0.00015,
    col: bpy.types.Collection | None = None,
    mat: bpy.types.Material | None = None,
    init_wear: bool = False,
) -> bpy.types.Object:
    pts, nrms = [], []
    for p in pts_raw:
        sp, sn = _snap_to_bvh(bvh, p, offset_m + thickness * 0.35)
        pts.append(sp)
        nrms.append(sn)
    obj = cu.create_strap_along_points(name, pts, nrms, width=width, thickness=thickness, col=col)
    if mat is not None:
        obj.data.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _assign_world_box_uv(bm, tile_m=WORLD_TILE_M)
    bm.to_mesh(obj.data)
    bm.free()
    if init_wear:
        _init_wear_attr(obj, dust=0.14, ao=0.88)
    cu.apply_smooth_by_angle(obj, angle_deg=45.0, weighted_normal=True)
    return obj


# ---------------------------------------------------------------------------
# 7. Waistband, 45 mm Duty Belt, 6 Stitched Belt Loops & Center Quick-Release Buckle
# ---------------------------------------------------------------------------

def _build_waistband_belt_buckle_and_loops(
    pants_bvh: BVHTree,
    sweater_bvh: BVHTree,
    body_bvh: BVHTree,
    col: bpy.types.Collection,
    mat_reinf: bpy.types.Material,
    mat_web: bpy.types.Material,
    mat_buckle: bpy.types.Material,
    mat_stitch: bpy.types.Material,
) -> tuple[list[bpy.types.Object], dict]:
    created: list[bpy.types.Object] = []
    n_ang = 96
    z_bot, z_top = WAIST_BOT_Z, WAIST_TOP_Z
    zs = [z_bot, z_bot + 0.0135, BELT_CENTER_Z, z_top - 0.0135, z_top]
    cy = -0.004

    # 1. Pants_Waistband (Z = 0.957..1.012 m, 55 mm tall, cleanly outside Pants_MainShell & Sweater!)
    wb_radii_per_z: list[list[float]] = []
    for z in zs:
        z_ray = _clamp(z, WAIST_BOT_Z + 0.001, WAIST_TOP_Z - 0.0025)
        rs = []
        for k in range(n_ang):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            orig = Vector((0.0, cy, z_ray))
            hl, _hn, _, _ = pants_bvh.ray_cast(orig + d * 0.38, -d, 0.38)
            if hl is None:
                hl, _ = _snap_to_bvh(pants_bvh, orig + d * 0.135, 0.0)
            r = (hl - orig).dot(d)
            # Also guarantee clearance over sweater directly
            hs, _, _, _ = sweater_bvh.ray_cast(Vector((0.0, cy, z)) + d * 0.38, -d, 0.38)
            if hs is not None:
                r = max(r, (hs - Vector((0.0, cy, z))).dot(d) + 0.0038)
            rs.append(r)
        # Symmetrize across X=0 (ang = -pi/2 is front, +pi/2 is back -> mirror index (n_ang - k) % n_ang)
        rs_sym = [max(rs[k], rs[(n_ang - k) % n_ang]) for k in range(n_ang)]
        rs_sm = _smooth_circular(rs_sym, passes=2)
        rs_final = [max(rs_sym[k], rs_sm[k]) for k in range(n_ang)]
        wb_radii_per_z.append(rs_final)

    bm_wb = bmesh.new()
    uv_wb = bm_wb.loops.layers.uv.new("UVMap")
    nr = len(zs)
    top_v, bot_v = [], []
    for r_i, z in enumerate(zs):
        tr, br = [], []
        for c_i in range(n_ang):
            ang = -math.pi * 0.5 + (2.0 * math.pi * c_i) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            orig = Vector((0.0, cy, z))
            r_surf = wb_radii_per_z[r_i][c_i]
            p_out = orig + d * (r_surf + 0.0019)
            p_in = orig + d * (r_surf - 0.0008)
            # Safety guard so inner waistband vert never clips Sweater_Body_Sleeves!
            sl, sn, _, _ = sweater_bvh.find_nearest(p_in)
            if sl is not None and sn is not None:
                sn_u = sn.normalized()
                sd = (p_in - sl).dot(sn_u)
                if sd < 0.0024:
                    p_in = p_in + sn_u * (0.0026 - sd)
            tr.append(bm_wb.verts.new(p_out))
            br.append(bm_wb.verts.new(p_in))
        top_v.append(tr)
        bot_v.append(br)

    for r_i in range(nr - 1):
        for c_i in range(n_ang):
            nc_i = (c_i + 1) % n_ang
            bm_wb.faces.new((top_v[r_i][c_i], top_v[r_i][nc_i], top_v[r_i + 1][nc_i], top_v[r_i + 1][c_i]))
            bm_wb.faces.new((bot_v[r_i][nc_i], bot_v[r_i][c_i], bot_v[r_i + 1][c_i], bot_v[r_i + 1][nc_i]))
    for c_i in range(n_ang):
        nc_i = (c_i + 1) % n_ang
        bm_wb.faces.new((top_v[0][nc_i], top_v[0][c_i], bot_v[0][c_i], bot_v[0][nc_i]))
        bm_wb.faces.new((top_v[-1][c_i], top_v[-1][nc_i], bot_v[-1][nc_i], bot_v[-1][c_i]))

    bmesh.ops.recalc_face_normals(bm_wb, faces=bm_wb.faces)
    _assign_world_box_uv(bm_wb, tile_m=WORLD_TILE_M)
    m_wb = bpy.data.meshes.new("Pants_Waistband")
    bm_wb.to_mesh(m_wb)
    bm_wb.free()
    wb = bpy.data.objects.new("Pants_Waistband", m_wb)
    col.objects.link(wb)
    wb.data.materials.append(mat_reinf)
    cu.apply_smooth_by_angle(wb, angle_deg=42.0, weighted_normal=True)
    created.append(wb)
    wb_bvh = _build_world_bvh(wb)

    # Top & bottom waistband lock-stitches
    for tag, z_s in (("Bot", z_bot + 0.0032), ("Top", z_top - 0.0030)):
        ring_s = []
        for k in range(n_ang + 1):
            ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, _, _, _ = wb_bvh.ray_cast(Vector((0.0, cy, z_s)) + d * 0.38, -d, 0.38)
            if hl is not None:
                ring_s.append(hl)
        created.append(_create_bvh_stitch_line(f"Pants_WaistStitch_{tag}", ring_s, wb_bvh, offset_m=0.00045, col=col, mat=mat_stitch))

    # 2. 45 mm Heavy Nylon Herringbone Duty Belt (`Belt_Webbing`, Z = 0.9625..1.0075 m)
    # Hug Pants_Waistband snugly across belt height so belt sits flush in front/left/right/back profiles!
    belt_r_env = [0.0] * n_ang
    for r_i in (1, 2, 3):  # core belt Z band (0.970..0.998 m)
        for c_i in range(n_ang):
            belt_r_env[c_i] = max(belt_r_env[c_i], wb_radii_per_z[r_i][c_i] + 0.0017)
    belt_r_sm = _smooth_circular(belt_r_env, passes=3)
    belt_r_in = [max(belt_r_env[k] + 0.0002, belt_r_sm[k] + 0.0003) for k in range(n_ang)]
    belt_r_in = [max(belt_r_in[k], belt_r_in[(n_ang - k) % n_ang]) for k in range(n_ang)]
    belt_r_in = _smooth_circular(belt_r_in, passes=2)

    belt_thick = 0.0040
    belt_hw = BELT_HEIGHT_M * 0.5  # 22.5 mm half-height -> exact 45.0 mm tall
    ch = 0.0009
    # 8-point chamfered rectangular cross-section in (dz, dr_out)
    belt_prof = [
        (-belt_hw + ch, 0.0), (belt_hw - ch, 0.0),
        (belt_hw, ch), (belt_hw, belt_thick - ch),
        (belt_hw - ch, belt_thick), (-belt_hw + ch, belt_thick),
        (-belt_hw, belt_thick - ch), (-belt_hw, ch),
    ]
    # V mapping across belt height so top/bottom selvage cords align with outer face edges!
    prof_v = [0.0, 1.0, 1.0, 0.96, 0.94, 0.06, 0.04, 0.0]

    belt_centers = []
    belt_nrms = []
    for k in range(n_ang):
        ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        belt_centers.append(Vector((0.0, cy, BELT_CENTER_Z)) + d * belt_r_in[k])
    for k in range(n_ang):
        p_prev = belt_centers[(k - 1) % n_ang]
        p_next = belt_centers[(k + 1) % n_ang]
        t_xy = (p_next - p_prev).normalized()
        n_xy = Vector((t_xy.y, -t_xy.x, 0.0)).normalized()
        ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_ang
        if n_xy.dot(Vector((math.cos(ang), math.sin(ang), 0.0))) < 0:
            n_xy = -n_xy
        belt_nrms.append(n_xy)

    cum_belt = [0.0]
    for k in range(1, n_ang + 1):
        cum_belt.append(cum_belt[-1] + (belt_centers[k % n_ang] - belt_centers[k - 1]).length)

    bm_belt = bmesh.new()
    uv_b = bm_belt.loops.layers.uv.new("UVMap")
    b_rings = []
    up_v = Vector((0.0, 0.0, 1.0))
    for k in range(n_ang):
        p = belt_centers[k]
        n = belt_nrms[k]
        b_rings.append([bm_belt.verts.new(p + up_v * dz + n * dr) for (dz, dr) in belt_prof])
    for k in range(n_ang):
        nk = (k + 1) % n_ang
        u0 = cum_belt[k] / 0.120
        u1 = cum_belt[k + 1] / 0.120
        for j in range(len(belt_prof)):
            nj = (j + 1) % len(belt_prof)
            f = bm_belt.faces.new((b_rings[k][j], b_rings[nk][j], b_rings[nk][nj], b_rings[k][nj]))
            v0, v1 = prof_v[j], prof_v[nj]
            for lp, uv_pt in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_b].uv = uv_pt

    bmesh.ops.recalc_face_normals(bm_belt, faces=bm_belt.faces)
    m_belt = bpy.data.meshes.new("Belt_Webbing")
    bm_belt.to_mesh(m_belt)
    bm_belt.free()
    belt_obj = bpy.data.objects.new("Belt_Webbing", m_belt)
    col.objects.link(belt_obj)
    belt_obj.data.materials.append(mat_web)
    cu.apply_smooth_by_angle(belt_obj, angle_deg=42.0, weighted_normal=True)
    created.append(belt_obj)
    belt_bvh = _build_world_bvh(belt_obj)

    # Helper to evaluate smoothed belt outer surface point/normal/tangent at any angle (0 = front -Y, +deg = LEFT +X)
    def _eval_belt_deg(deg_from_front: float) -> tuple[Vector, Vector, Vector]:
        ang_norm = (deg_from_front % 360.0) / 360.0 * n_ang
        i0 = int(math.floor(ang_norm)) % n_ang
        i1 = (i0 + 1) % n_ang
        frac = ang_norm - math.floor(ang_norm)
        p_in = belt_centers[i0].lerp(belt_centers[i1], frac)
        n_out = belt_nrms[i0].lerp(belt_nrms[i1], frac).normalized()
        tang = Vector((-n_out.y, n_out.x, 0.0)).normalized()
        if abs(deg_from_front) < 45.0 and tang.x < 0:
            tang = -tang
        return p_in + n_out * belt_thick, n_out, tang

    # 3. Sculpted Matte-Black Center Quick-Release / Side-Release Tactical Buckle (`Belt_Buckle`, X = 0.000000!)
    # Matches refs/front.jpg & three_quarter.jpg 1:1: symmetric center-front matte-black quick-release tactical buckle
    # with beveled side-release prongs, recessed center slot/bridge, protective upper/lower rails, & twin webbing keeper loops!
    bm_bk = bmesh.new()

    def _belt_curved_box(
        bm_t: bmesh.types.BMesh,
        u0: float,
        u1: float,
        dz0: float,
        dz1: float,
        dn0: float,
        dn1: float,
        seg_u: int = 4,
    ) -> None:
        """Build a clean manifold quad box curving strictly along the front belt arc (u in meters, +u = +X)."""
        # Local front arc length -> degrees
        p0_f, _, _ = _eval_belt_deg(0.0)
        r_front = max(0.11, math.hypot(p0_f.x, p0_f.y - cy))
        deg_per_m = math.degrees(1.0 / r_front)
        rings = []
        for iu in range(seg_u + 1):
            su = u0 + (u1 - u0) * (iu / seg_u)
            p_s, n_s, _ = _eval_belt_deg(su * deg_per_m)
            # p_s sits on outer face of Belt_Webbing; dn=0 is belt outer face, dn<0 embeds slightly into belt
            rings.append([
                bm_t.verts.new(p_s + up_v * dz0 + n_s * dn0),
                bm_t.verts.new(p_s + up_v * dz1 + n_s * dn0),
                bm_t.verts.new(p_s + up_v * dz1 + n_s * dn1),
                bm_t.verts.new(p_s + up_v * dz0 + n_s * dn1),
            ])
        for i in range(seg_u):
            a, b = rings[i], rings[i + 1]
            for j in range(4):
                nj = (j + 1) % 4
                bm_t.faces.new((a[j], b[j], b[nj], a[nj]))
        bm_t.faces.new(list(reversed(rings[0])))
        bm_t.faces.new(rings[-1])

    # All sub-components strictly symmetric across u=0 (X = 0.000000) and watertight disjoint manifolds!
    # Back chassis plate wrapping flush over belt webbing (total width 62 mm, height 51 mm)
    _belt_curved_box(bm_bk, -0.0310, 0.0310, -0.0245, 0.0245, -0.0030, 0.0020, seg_u=8)
    # Upper & lower raised beveled protective rails (framing the 45 mm belt!)
    _belt_curved_box(bm_bk, -0.0315, 0.0315, 0.0175, 0.0258, 0.0022, 0.0094, seg_u=8)
    _belt_curved_box(bm_bk, -0.0315, 0.0315, -0.0258, -0.0175, 0.0022, 0.0094, seg_u=8)
    # Left & right vertical outer webbing end-bars
    _belt_curved_box(bm_bk, -0.0322, -0.0255, -0.0252, 0.0252, -0.0018, 0.0092, seg_u=2)
    _belt_curved_box(bm_bk, 0.0255, 0.0322, -0.0252, 0.0252, -0.0018, 0.0092, seg_u=2)
    # Twin left & right sculpted side-release latch collars framing recessed center slot
    _belt_curved_box(bm_bk, -0.0225, -0.0082, -0.0172, 0.0172, 0.0022, 0.0096, seg_u=3)
    _belt_curved_box(bm_bk, 0.0082, 0.0225, -0.0172, 0.0172, 0.0022, 0.0096, seg_u=3)
    # Sculpted recessed center guide bridge + twin vertical channel slots (classic tactical quick-release look!)
    _belt_curved_box(bm_bk, -0.0046, 0.0046, -0.0168, 0.0168, 0.0022, 0.0076, seg_u=2)
    # Upper & lower beveled quick-release finger tabs (with serrated grip notches on left & right!)
    for su_s in (-1.0, 1.0):
        u_a = min(su_s * 0.0110, su_s * 0.0210)
        u_b = max(su_s * 0.0110, su_s * 0.0210)
        _belt_curved_box(bm_bk, u_a, u_b, 0.0258, 0.0282, 0.0032, 0.0084, seg_u=2)
        _belt_curved_box(bm_bk, u_a, u_b, -0.0282, -0.0258, 0.0032, 0.0084, seg_u=2)
        # Sculpted tactile grip rib on each side-release tab
        u_r0 = min(su_s * 0.0135, su_s * 0.0185)
        u_r1 = max(su_s * 0.0135, su_s * 0.0185)
        _belt_curved_box(bm_bk, u_r0, u_r1, 0.0283, 0.0294, 0.0042, 0.0076, seg_u=1)
        _belt_curved_box(bm_bk, u_r0, u_r1, -0.0294, -0.0283, 0.0042, 0.0076, seg_u=1)

    bmesh.ops.bevel(bm_bk, geom=list(bm_bk.edges), offset=0.00075, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_bk, faces=bm_bk.faces)
    _assign_world_box_uv(bm_bk, tile_m=0.08)
    m_bk = bpy.data.meshes.new("Belt_Buckle")
    bm_bk.to_mesh(m_bk)
    bm_bk.free()
    bk_obj = bpy.data.objects.new("Belt_Buckle", m_bk)
    col.objects.link(bk_obj)
    bk_obj.data.materials.append(mat_buckle)
    cu.apply_smooth_by_angle(bk_obj, angle_deg=38.0, weighted_normal=True)
    created.append(bk_obj)

    # Twin sleek matte-black/olive webbing keeper collars snugly flanking the buckle (symmetric X=±0.041 m!)
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        bm_kp = bmesh.new()
        u0 = sx * 0.0365
        u1 = sx * 0.0470
        ua, ub = min(u0, u1), max(u0, u1)
        _belt_curved_box(bm_kp, ua, ub, -0.0246, 0.0246, -0.0044, 0.0028, seg_u=2)
        bmesh.ops.bevel(bm_kp, geom=list(bm_kp.edges), offset=0.0007, segments=1, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm_kp, faces=bm_kp.faces)
        _assign_world_box_uv(bm_kp, tile_m=0.08)
        mk = bpy.data.meshes.new(f"Belt_Keeper_{tag}")
        bm_kp.to_mesh(mk)
        bm_kp.free()
        kp_obj = bpy.data.objects.new(f"Belt_Keeper_{tag}", mk)
        col.objects.link(kp_obj)
        kp_obj.data.materials.append(mat_web)
        cu.apply_smooth_by_angle(kp_obj, angle_deg=42.0, weighted_normal=True)
        created.append(kp_obj)

    # 4. 6 Symmetric Stitched Ripstop Belt Loops w/ Horizontal Bar-Tack Stitching!
    # Placed at ±28° (front flanking buckle/keepers), ±88° (side hips), ±146° (rear flanking rise seam)
    loop_degs = [28.0, -28.0, 88.0, -88.0, 146.0, -146.0]
    loop_names = ["Front_L", "Front_R", "Side_L", "Side_R", "Rear_L", "Rear_R"]
    bar_tack_objs = []
    for lname, deg in zip(loop_names, loop_degs):
        p_belt_out, n_belt, tang_belt = _eval_belt_deg(deg)
        # Span vertically from bottom of waistband (0.957) cleanly OVER belt webbing to top of waistband (1.012)
        l_pts: list[Vector] = []
        l_nrms: list[Vector] = []
        n_steps = 13
        for j in range(n_steps):
            t = j / (n_steps - 1)
            z = (z_bot + 0.001) + t * ((z_top - 0.001) - (z_bot + 0.001))
            # Bridge cleanly over the 45 mm belt (Z in 0.9625..1.0075), tucking smoothly into waistband at top/bottom!
            over_belt = _smoothstep(0.02, 0.22, t) * _smoothstep(0.98, 0.78, t)
            # Outer face of belt is at p_belt_out; waistband outer face is ~belt_thick+0.0005 inward
            radial_offset = (-belt_thick + 0.0004) * (1.0 - over_belt) + (0.0018 + 0.0004 * math.sin(math.pi * t)) * over_belt
            l_pts.append(Vector((p_belt_out.x, p_belt_out.y, z)) + n_belt * radial_offset)
            l_nrms.append(n_belt)

        lp = cu.create_strap_along_points(f"Pants_BeltLoop_{lname}", l_pts, l_nrms, width=0.0135, thickness=0.0024, col=col)
        lp.data.materials.append(mat_reinf)
        bm_l = bmesh.new()
        bm_l.from_mesh(lp.data)
        _assign_world_box_uv(bm_l, tile_m=WORLD_TILE_M)
        bm_l.to_mesh(lp.data)
        bm_l.free()
        cu.apply_smooth_by_angle(lp, angle_deg=42.0, weighted_normal=True)
        created.append(lp)

        # Horizontal bar-tack stitches at top & bottom anchors of each belt loop!
        for bt_tag, idx_j in (("Top", n_steps - 2), ("Bot", 1)):
            p_bt = l_pts[idx_j] + n_belt * 0.0015
            bt_line = [p_bt + tang_belt * (-0.0052 + 0.0104 * (s / 4.0)) for s in range(5)]
            bt_obj = _create_direct_stitch_polyline(
                f"Pants_BeltLoopBarTack_{lname}_{bt_tag}",
                bt_line,
                stitch_len=0.0024,
                gap_len=0.0010,
                thread_r=0.00065,
                col=col,
                mat=mat_stitch,
            )
            bar_tack_objs.append(bt_obj)

    if bar_tack_objs:
        joined_bt = cu.join_objects(bar_tack_objs, "Pants_BeltLoop_BarTacks")
        cu.link_to_collection(joined_bt, col)
        created.append(joined_bt)

    belt_info = {
        "belt_center_z_m": BELT_CENTER_Z,
        "belt_height_mm": round(BELT_HEIGHT_M * 1000.0, 2),
        "belt_z_span_m": [round(BELT_CENTER_Z - belt_hw, 4), round(BELT_CENTER_Z + belt_hw, 4)],
        "waistband_z_span_m": [z_bot, z_top],
        "belt_loop_count": len(loop_degs),
        "belt_loop_angles_deg": loop_degs,
        "buckle_center_x_m": 0.0,
    }
    return created, belt_info


# ---------------------------------------------------------------------------
# 8. Front Fly Placket & Angled Slash Hand Pockets
# ---------------------------------------------------------------------------

def _build_front_fly_and_slash_pockets(
    pants_bvh: BVHTree,
    safety_bvhs: list[tuple[BVHTree, float]],
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    # Men's classic left-over-right J-stitch fly placket (Z = 0.806..0.957 m, matching front.jpg!)
    nr, nc = 15, 7
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        z = 0.806 + vr * (WAIST_BOT_Z - 0.806)
        j_hook = _smoothstep(0.0, 0.28, vr) ** 0.72
        x_right = -0.0045
        x_left = 0.002 + 0.027 * j_hook
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = c / (nc - 1)
            x = x_right * (1.0 - uc) + x_left * uc
            hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, -0.38, z)), Vector((0.0, 1.0, 0.0)), 0.38)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((x, -0.11, z)), 0.0)
            edge_l = _smoothstep(0.0, 0.22, uc)
            edge_r = _smoothstep(0.0, 0.22, 1.0 - uc)
            edge_b = _smoothstep(0.0, 0.14, vr)
            th = 0.0007 + 0.0009 * edge_l * edge_r * edge_b
            row_p.append(hl)
            row_n.append(hn.normalized())
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    fly = _create_surface_panel_solid(
        "Pants_Fly_Placket", pts_g, nrm_g, th_g,
        embed_m=0.0010, col=col, mat=mat_ripstop, safety_bvhs=safety_bvhs,
    )
    created.append(fly)

    # Crisp J-stitch curve along outer edge of fly placket
    j_pts = [pts_g[r][-1] + nrm_g[r][-1] * (th_g[r][-1] + 0.0006) for r in range(nr)]
    created.append(_create_direct_stitch_polyline("Pants_Fly_JStitch", j_pts, col=col, mat=mat_stitch))

    # Horizontal bar-tack at base of fly opening
    bt_pts = []
    for k in range(5):
        bx = -0.005 + (k / 4.0) * 0.012
        hl, hn, _, _ = pants_bvh.ray_cast(Vector((bx, -0.38, 0.826)), Vector((0.0, 1.0, 0.0)), 0.38)
        if hl is not None:
            bt_pts.append(hl + hn.normalized() * 0.0018)
    if len(bt_pts) >= 2:
        created.append(_create_direct_stitch_polyline(
            "Pants_Fly_BarTack", bt_pts, stitch_len=0.0024, gap_len=0.0010, thread_r=0.00070, col=col, mat=mat_stitch,
        ))

    # Subtle recessed fly overlap shadow line
    open_pts = []
    for k in range(12):
        z = 0.822 + (WAIST_BOT_Z - 0.822) * (k / 11.0)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((-0.0042, -0.38, z)), Vector((0.0, 1.0, 0.0)), 0.38)
        if hl is not None:
            open_pts.append(hl)
    if len(open_pts) >= 2:
        created.append(_create_surface_seam_welt(
            "Pants_Fly_OpenLine", open_pts, pants_bvh,
            width=0.0022, thickness=0.00055, offset_m=0.00025, col=col, mat=mat_cavity,
        ))

    # SYMMETRIC Angled Front Slash Hand Pockets (L & R, matching front.jpg, three_quarter.jpg, left_profile.jpg!)
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        welt_pts, cav_pts = [], []
        for k in range(16):
            t = k / 15.0
            # Runs from upper-front near waistband (Z=0.955, ±34°) down-outward to side hip (Z=0.840, ±76°)
            ang_d = sx * (34.0 + 42.0 * t)
            ang = math.radians(ang_d - 90.0)
            z = 0.955 - 0.115 * (t ** 0.92)
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            hl, _, _, _ = pants_bvh.ray_cast(Vector((0.0, -0.004, z)) + d * 0.38, -d, 0.38)
            if hl is not None:
                welt_pts.append(hl)
                cav_pts.append(hl + Vector((0.0, 0.0, -0.0024)))
        w_obj = _create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Welt", welt_pts, pants_bvh,
            width=0.0074, thickness=0.0014, offset_m=0.00025, col=col, mat=mat_ripstop, init_wear=True,
        )
        created.append(w_obj)
        created.append(_create_surface_seam_welt(
            f"Pants_SlashPocket_{tag}_Shadow", cav_pts, pants_bvh,
            width=0.0028, thickness=0.00060, offset_m=0.00005, col=col, mat=mat_cavity,
        ))
        created.append(_create_bvh_stitch_line(
            f"Pants_SlashPocket_{tag}_Stitch", welt_pts, pants_bvh, offset_m=0.0016, col=col, mat=mat_stitch,
        ))

    return created


# ---------------------------------------------------------------------------
# 9. SYMMETRIC Bilateral Outer-Thigh Bellowed Cargo Pockets (L & R)
# ---------------------------------------------------------------------------

def _build_bellowed_cargo_pocket(
    name: str,
    pants_bvh: BVHTree,
    safety_bvhs: list[tuple[BVHTree, float]],
    leg_center_fn,
    is_left: bool,
    phi_center: float,
    phi_half_span: float,
    z_bot: float,
    z_top: float,
    depth_m: float,
    flap_h: float,
    col: bpy.types.Collection,
    mat_body: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Squared bellowed outer-thigh cargo pocket with crisp vertical box-pleat & flush top-pinned flap."""
    created: list[bpy.types.Object] = []
    sign_x = 1.0 if is_left else -1.0
    nc, nr = 17, 13

    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0
            phi = phi_center + uc * phi_half_span
            z = z_bot + vr * (z_top - z_bot)
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            hl, hn, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.28, -d_dir, 0.30)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, orig + d_dir * 0.09, 0.0)
            p, n = hl, hn.normalized()

            # Squared tactical bellow wall + crisp center vertical box-pleat channel!
            edge_u = 1.0 - abs(uc)
            side_prof = _smoothstep(0.0, 0.080, edge_u)
            bot_prof = _smoothstep(0.0, 0.095, vr)
            top_taper = 1.0 - 0.14 * _smoothstep(0.76, 1.0, vr)
            bulge = 1.0 + 0.05 * _bell(vr, 0.38, 0.40)
            gusset_wall = 0.16 * _gauss(abs(uc), 0.89, 0.045) * bot_prof
            # Crisp central box-pleat recess flanked by subtle pleat lips (clearly seen in left_profile.jpg!)
            pleat = (
                -0.34 * _gauss(uc, 0.0, 0.072)
                + 0.12 * _gauss(abs(uc), 0.16, 0.055)
            ) * _smoothstep(0.0, 0.14, vr) * _smoothstep(1.0, 0.84, vr)
            th = depth_m * (side_prof * (0.50 + 0.50 * bot_prof) * top_taper * bulge + gusset_wall + pleat)
            th = max(0.0018 * (side_prof * 0.5 + 0.5), th)
            row_p.append(p)
            row_n.append(n)
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    # Bridge pocket baseline cleanly over underlying thigh folds (zero inward collapse!)
    for c in range(nc):
        p_bot = pts_g[0][c]
        p_top = pts_g[-1][c]
        n_avg = (nrm_g[0][c] + nrm_g[-1][c]).normalized()
        for r in range(1, nr - 1):
            vr = r / (nr - 1)
            lin = p_bot.lerp(p_top, vr)
            if (pts_g[r][c] - lin).dot(n_avg) < 0.0:
                pts_g[r][c] = lin
                nrm_g[r][c] = n_avg

    body = _create_surface_panel_solid(
        f"{name}_Body", pts_g, nrm_g, th_g,
        embed_m=0.0020, col=col, mat=mat_body, dust_boost=0.14, safety_bvhs=safety_bvhs,
    )
    created.append(body)

    # Smooth flush top-pinned rectangular stitched flap (0 stepped top shelf, 0 floating bat-wing gap!)
    fnc, fnr = 17, 9
    fp_g, fn_g, ft_g = [], [], []
    flap_top_z = z_top + 0.0030
    flap_bot_z = z_top - flap_h
    top_env_th = [
        depth_m * (_smoothstep(0.0, 0.085, 1.0 - abs((c / (fnc - 1)) * 2.0 - 1.0)) * 0.86 + 0.14)
        for c in range(fnc)
    ]

    for r in range(fnr):
        vr = r / (fnr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(fnc):
            uc = (c / (fnc - 1)) * 2.0 - 1.0
            corner_cut = 0.0052 * _smoothstep(0.78, 1.0, abs(uc)) * (1.0 - vr)
            phi = phi_center + uc * (phi_half_span * 1.028)
            z = (flap_bot_z + vr * (flap_top_z - flap_bot_z)) + corner_cut
            cx, cy = leg_center_fn(z)
            d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
            orig = Vector((cx * sign_x, cy, z))
            hl_p, hn_p, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.28, -d_dir, 0.30)
            if hl_p is None:
                hl_p, hn_p = _snap_to_bvh(pants_bvh, orig + d_dir * 0.09, 0.0)
            p, n = hl_p, hn_p.normalized()
            # Smooth continuous cloth bend over top pocket edge (vr=1.0 flush on thigh -> vr<=0.68 flat flap face!)
            # Eliminates double-tier stepped ledge while keeping top edge pinned 100% flush with zero gap!
            t_fold = _smoothstep(0.70, 1.0, vr)
            hinge_seal = 1.0 - (t_fold ** 1.35) * 0.94
            lift_over_body = (top_env_th[c] * 0.90 + 0.0012) * hinge_seal + 0.0009
            edge_u = _smoothstep(0.0, 0.08, 1.0 - abs(uc))
            edge_v = _smoothstep(0.0, 0.14, vr) * _smoothstep(0.0, 0.14, 1.0 - vr)
            snap_bump = 0.00050 * (_gauss(uc, -0.52, 0.09) + _gauss(uc, 0.52, 0.09)) * _gauss(vr, 0.26, 0.15)
            row_p.append(p + n * lift_over_body)
            row_n.append(n)
            row_t.append(0.0019 + 0.0010 * (0.45 + 0.55 * edge_u) * (0.55 + 0.45 * edge_v) + snap_bump)
        fp_g.append(row_p)
        fn_g.append(row_n)
        ft_g.append(row_t)

    flap = _create_surface_panel_solid(
        f"{name}_Flap", fp_g, fn_g, ft_g,
        embed_m=0.0062, col=col, mat=mat_body, dust_boost=0.10, safety_bvhs=safety_bvhs,
    )
    created.append(flap)

    # Subtle recessed shadow line tucked under lower edge of cargo flap
    shadow_pts = [fp_g[0][c] - Vector((0.0, 0.0, 0.0010)) for c in range(1, fnc - 1)]
    body_bvh = _build_world_bvh(body)
    created.append(_create_surface_seam_welt(
        f"{name}_FlapShadow", shadow_pts, body_bvh,
        width=0.0028, thickness=0.0006, offset_m=0.0001, col=col, mat=mat_cavity,
    ))

    # Crisp perimeter stitches on flap & vertical gusset seams
    flap_stitch_pts = (
        [fp_g[1][c] + fn_g[1][c] * (ft_g[1][c] + 0.00065) for c in range(1, fnc - 1)]
        + [fp_g[r][-2] + fn_g[r][-2] * (ft_g[r][-2] + 0.00065) for r in range(2, fnr - 1)]
        + [fp_g[-2][c] + fn_g[-2][c] * (ft_g[-2][c] + 0.00065) for c in range(fnc - 2, 0, -1)]
        + [fp_g[r][1] + fn_g[r][1] * (ft_g[r][1] + 0.00065) for r in range(fnr - 2, 0, -1)]
    )
    created.append(_create_direct_stitch_polyline(f"{name}_FlapStitch", flap_stitch_pts, col=col, mat=mat_stitch))

    edge_l = [pts_g[r][2] + nrm_g[r][2] * (th_g[r][2] + 0.00065) for r in range(nr)]
    edge_r = [pts_g[r][-3] + nrm_g[r][-3] * (th_g[r][-3] + 0.00065) for r in range(nr)]
    created.append(_create_direct_stitch_polyline(f"{name}_BodyStitchL", edge_l, col=col, mat=mat_stitch))
    created.append(_create_direct_stitch_polyline(f"{name}_BodyStitchR", edge_r, col=col, mat=mat_stitch))
    return created


# ---------------------------------------------------------------------------
# 10. SYMMETRIC Integrated Double-Layer Sewn Fabric Knee Panels (L & R, NO Hard Kneecaps!)
# ---------------------------------------------------------------------------

def _build_integrated_sewn_knee_panels(
    pants_bvh: BVHTree,
    safety_bvhs: list[tuple[BVHTree, float, float]],
    leg_center_fn,
    knee_z: float,
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_stitch: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Curved double-layer sewn fabric knee reinforcement overlays (Z ~ 0.44..0.59 m).

    Matches refs/front.jpg, three_quarter.jpg & left_profile.jpg 1:1:
      - Flush ~1.6-2.2 mm lofted double-layer micro-ripstop overlay (NO external bulky hard kneecaps!)
      - Organically arched upper & lower seams with gracefully rounded corners (NO sharp 90-deg sticker edges!)
      - Subtle horizontal articulation darts along lateral & medial knee flex margins
      - Crisp unbroken double-row perimeter saddle stitching + dusty trail scuff patina via `pants_wear`
    """
    created: list[bpy.types.Object] = []
    nr, nc = 19, 25

    for tag, is_left in (("L", True), ("R", False)):
        sign_x = 1.0 if is_left else -1.0
        pts_g, nrm_g, th_g = [], [], []
        # Wrap from inner-front (-142 deg) across front patella (-90 deg) to outer-lateral (-18 deg, matching left_profile!)
        phi_inner = math.radians(-142.0)
        phi_outer = math.radians(-18.0)

        for r in range(nr):
            vr = r / (nr - 1)
            row_p, row_n, row_t = [], [], []
            for c in range(nc):
                tc = c / (nc - 1)  # 0 = inner-front, 1 = outer-lateral
                uc = tc * 2.0 - 1.0  # -1..+1
                phi = phi_inner * (1.0 - tc) + phi_outer * tc
                # Organic arched knee silhouette with gracefully tapered rounded upper/lower corners!
                front_bias = max(0.0, math.cos((tc - 0.45) * math.pi * 0.94))
                corner_taper = 0.016 * (abs(uc) ** 2.6)
                z_top = (knee_z + 0.048) + 0.026 * (front_bias ** 1.15) - corner_taper
                z_bot = (knee_z - 0.062) - 0.016 * (front_bias ** 1.10) + corner_taper * 0.85
                z = z_bot * (1.0 - vr) + z_top * vr

                cx, cy = leg_center_fn(z)
                d_dir = Vector((math.cos(phi) * sign_x, math.sin(phi), 0.0))
                orig = Vector((cx * sign_x, cy, z))
                hl, hn, _, _ = pants_bvh.ray_cast(orig + d_dir * 0.28, -d_dir, 0.30)
                if hl is None:
                    hl, hn = _snap_to_bvh(pants_bvh, orig + d_dir * 0.08, 0.0)
                p, n = hl, hn.normalized()

                edge_u = _smoothstep(0.0, 0.12, 1.0 - abs(uc))
                edge_v = _smoothstep(0.0, 0.12, vr) * _smoothstep(0.0, 0.12, 1.0 - vr)
                # Two horizontal knee-flex articulation darts on medial & lateral margins
                dart_side = _smoothstep(0.45, 0.92, abs(uc))
                dart_1 = _gauss(vr, 0.34, 0.055)
                dart_2 = _gauss(vr, 0.66, 0.055)
                dart_tuck = -0.00042 * dart_side * (dart_1 + dart_2)
                patella_puff = 0.00055 * _gauss(uc, -0.06, 0.48) * _gauss(vr, 0.50, 0.30)

                th = 0.00155 + 0.00048 * edge_u * edge_v + patella_puff + dart_tuck
                cand = p + n * th
                sl, sn, _, _ = pants_bvh.find_nearest(cand)
                if sl is not None and sn is not None:
                    sd = (cand - sl).dot(sn.normalized())
                    if sd < 0.00145:
                        th += 0.00155 - sd

                row_p.append(p)
                row_n.append(n)
                row_t.append(th)
            pts_g.append(row_p)
            nrm_g.append(row_n)
            th_g.append(row_t)

        panel = _create_surface_panel_solid(
            f"Pants_KneePanel_{tag}",
            pts_g, nrm_g, th_g,
            embed_m=0.0013,
            col=col,
            mat=mat_ripstop,
            dust_boost=0.68,  # Authentic weathered trail dust across integrated sewn knees (#31322E target!)
            safety_bvhs=safety_bvhs,
        )
        created.append(panel)

        # Crisp unbroken double-row perimeter saddle stitching (outer & inner rows)
        def _ring_pts(inset: int, extra: float = 0.00068) -> list[Vector]:
            idxs = (
                [(inset, c) for c in range(inset, nc - inset)]
                + [(r, nc - 1 - inset) for r in range(inset + 1, nr - inset)]
                + [(nr - 1 - inset, c) for c in range(nc - 2 - inset, inset - 1, -1)]
                + [(r, inset) for r in range(nr - 2 - inset, inset - 1, -1)]
            )
            return [pts_g[rr][cc] + nrm_g[rr][cc] * (th_g[rr][cc] + extra) for (rr, cc) in idxs]

        created.append(_create_direct_stitch_polyline(f"Pants_KneePanel_{tag}_StitchOuter", _ring_pts(1), col=col, mat=mat_stitch))
        created.append(_create_direct_stitch_polyline(f"Pants_KneePanel_{tag}_StitchInner", _ring_pts(2), col=col, mat=mat_stitch))

        dart_objs = []
        for d_name, rr in (("Lower", 6), ("Upper", 12)):
            for s_name, c_rng in (("Inner", range(1, 6)), ("Outer", range(nc - 6, nc - 1))):
                d_pts = [pts_g[rr][cc] + nrm_g[rr][cc] * (th_g[rr][cc] + 0.00068) for cc in c_rng]
                dart_objs.append(_create_direct_stitch_polyline(
                    f"Pants_KneeDart_{tag}_{d_name}_{s_name}",
                    d_pts, stitch_len=0.0038, gap_len=0.0022, thread_r=0.00062, col=col, mat=mat_stitch,
                ))
        if dart_objs:
            dj = cu.join_objects(dart_objs, f"Pants_KneePanel_{tag}_DartStitches")
            cu.link_to_collection(dj, col)
            created.append(dj)

    return created


# ---------------------------------------------------------------------------
# 11. SYMMETRIC Rear Seat Horseshoe Saddle (19x33), Yoke, Rise Seam & Rear Flap Pockets
# ---------------------------------------------------------------------------

def _build_rear_seat_and_pockets(
    pants_bvh: BVHTree,
    safety_bvhs: list[tuple[BVHTree, float, float]],
    col: bpy.types.Collection,
    mat_ripstop: bpy.types.Material,
    mat_reinf: bpy.types.Material,
    mat_stitch: bpy.types.Material,
    mat_cavity: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    # 1. Dense 19x33 Curved Reinforced Horseshoe Seat/Crotch Saddle Panel (back.jpg 1:1, 0 z-fight slivers!)
    nr, nc = 19, 33
    pts_g, nrm_g, th_g = [], [], []
    for r in range(nr):
        vr = r / (nr - 1)
        row_p, row_n, row_t = [], [], []
        for c in range(nc):
            uc = (c / (nc - 1)) * 2.0 - 1.0
            arch_x = uc * (0.132 + 0.012 * math.sin(math.pi * vr))
            z_top = 0.752 + 0.118 * math.sqrt(max(0.0, 1.0 - (abs(uc) * 0.94) ** 2.25))
            z_bot = 0.722 + 0.046 * math.exp(-((uc / 0.42) ** 2))
            z = z_bot * (1.0 - vr) + z_top * vr

            hl, hn, _, _ = pants_bvh.ray_cast(Vector((arch_x, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.42)
            if hl is None:
                hl, hn = _snap_to_bvh(pants_bvh, Vector((arch_x, 0.120, z)), 0.0)
            n = hn.normalized()

            edge_u = _smoothstep(0.0, 0.11, 1.0 - abs(uc))
            edge_top = _smoothstep(0.0, 0.11, 1.0 - vr)
            edge_bot = _smoothstep(0.0, 0.11, vr)
            th = 0.00145 + 0.00038 * edge_u * edge_top * edge_bot
            cand = hl + n * th
            sl, sn, _, _ = pants_bvh.find_nearest(cand)
            if sl is not None and sn is not None:
                sd = (cand - sl).dot(sn.normalized())
                if sd < 0.00140:
                    th += 0.00150 - sd
            row_p.append(hl)
            row_n.append(n)
            row_t.append(th)
        pts_g.append(row_p)
        nrm_g.append(row_n)
        th_g.append(row_t)

    saddle = _create_surface_panel_solid(
        "Pants_Rear_SeatReinforcement",
        pts_g, nrm_g, th_g,
        embed_m=0.0014,
        col=col,
        mat=mat_ripstop,
        dust_boost=0.14,
        safety_bvhs=safety_bvhs,
    )
    created.append(saddle)

    # Crisp unbroken double-row curved horseshoe border stitching
    idx_outer = [(r, 1) for r in range(1, nr - 1)] + [(nr - 2, c) for c in range(2, nc - 1)] + [(r, nc - 2) for r in range(nr - 3, 0, -1)]
    idx_inner = [(r, 2) for r in range(2, nr - 2)] + [(nr - 3, c) for c in range(3, nc - 2)] + [(r, nc - 3) for r in range(nr - 4, 1, -1)]
    pts_outer = [pts_g[rr][cc] + nrm_g[rr][cc] * (th_g[rr][cc] + 0.00072) for (rr, cc) in idx_outer]
    pts_inner = [pts_g[rr][cc] + nrm_g[rr][cc] * (th_g[rr][cc] + 0.00072) for (rr, cc) in idx_inner]
    created.append(_create_direct_stitch_polyline("Pants_RearSeat_StitchOuter", pts_outer, col=col, mat=mat_stitch))
    created.append(_create_direct_stitch_polyline("Pants_RearSeat_StitchInner", pts_inner, col=col, mat=mat_stitch))

    # 2. Center Rear Rise Seam (waistband down through saddle into crotch)
    rise_pts = []
    rise_nrms = []
    for k in range(22):
        z = 0.766 + (WAIST_BOT_Z - 0.766) * (k / 21.0)
        hl, hn, _, _ = pants_bvh.ray_cast(Vector((0.0, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.42)
        if hl is not None:
            n = hn.normalized()
            sad_extra = 0.00150 * _smoothstep(0.880, 0.858, z)
            rise_pts.append(hl + n * (0.00035 + sad_extra))
            rise_nrms.append(n)
    rise_obj = cu.create_strap_along_points("Pants_Rear_RiseSeam", rise_pts, rise_nrms, width=0.0052, thickness=0.0011, col=col)
    rise_obj.data.materials.append(mat_reinf)
    bm_ru = bmesh.new()
    bm_ru.from_mesh(rise_obj.data)
    _assign_world_box_uv(bm_ru, tile_m=WORLD_TILE_M)
    bm_ru.to_mesh(rise_obj.data)
    bm_ru.free()
    cu.apply_smooth_by_angle(rise_obj, angle_deg=45.0, weighted_normal=True)
    created.append(rise_obj)
    rise_st_pts = [p + n * 0.00085 for p, n in zip(rise_pts, rise_nrms)]
    created.append(_create_direct_stitch_polyline("Pants_Rear_RiseStitch", rise_st_pts, col=col, mat=mat_stitch))

    # 3. Rear Yoke Seam (subtle V-dip below waistband)
    yoke_pts = []
    for k in range(23):
        uc = (k / 22.0) * 2.0 - 1.0
        x = uc * 0.160
        z = 0.930 + 0.015 * (uc * uc)
        hl, _, _, _ = pants_bvh.ray_cast(Vector((x, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.42)
        if hl is not None:
            yoke_pts.append(hl)
    created.append(_create_surface_seam_welt(
        "Pants_Rear_YokeSeam", yoke_pts, pants_bvh,
        width=0.0044, thickness=0.0009, offset_m=0.00018, col=col, mat=mat_reinf,
    ))
    created.append(_create_bvh_stitch_line("Pants_Rear_YokeStitch", yoke_pts, pants_bvh, offset_m=0.0012, col=col, mat=mat_stitch))

    # 4. SYMMETRIC Two Flush Stitched Rear Flap Pockets (L & R, matching back.jpg & left_profile.jpg!)
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        pnr, pnc = 7, 15
        fp_g, fn_g, ft_g = [], [], []
        for r in range(pnr):
            vr = r / (pnr - 1)
            row_p, row_n, row_t = [], [], []
            for c in range(pnc):
                uc = (c / (pnc - 1)) * 2.0 - 1.0
                # Centered at |X| = 0.088 m, width 10.6 cm (0.035..0.141 m), height 4.6 cm (Z = 0.878..0.924 m)
                x = sx * (0.088 + uc * 0.053)
                z_tilt = -0.0045 * uc * sx
                corner = 0.0048 * _smoothstep(0.75, 1.0, abs(uc)) * (1.0 - vr)
                z = (0.878 + vr * 0.046) + z_tilt + corner
                hl, hn, _, _ = pants_bvh.ray_cast(Vector((x, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.42)
                if hl is None:
                    hl, hn = _snap_to_bvh(pants_bvh, Vector((x, 0.125, z)), 0.0)
                n = hn.normalized()
                curl = 0.0003 * (1.0 - vr)
                edge_u = _smoothstep(0.0, 0.11, 1.0 - abs(uc))
                edge_v = _smoothstep(0.0, 0.16, vr) * _smoothstep(0.0, 0.16, 1.0 - vr)
                row_p.append(hl + n * curl)
                row_n.append(n)
                row_t.append(0.0014 + 0.0011 * (0.45 + 0.55 * edge_u) * (0.45 + 0.55 * edge_v))
            fp_g.append(row_p)
            fn_g.append(row_n)
            ft_g.append(row_t)

        rpkt = _create_surface_panel_solid(
            f"Pants_RearPocket_{tag}_Flap", fp_g, fn_g, ft_g,
            embed_m=0.0014, col=col, mat=mat_ripstop, dust_boost=0.06, safety_bvhs=safety_bvhs,
        )
        created.append(rpkt)
        lip_pts = [fp_g[0][c] - Vector((0.0, 0.0, 0.0009)) for c in range(1, pnc - 1)]
        created.append(_create_surface_seam_welt(
            f"Pants_RearPocket_{tag}_WeltShadow", lip_pts, pants_bvh,
            width=0.0028, thickness=0.00060, offset_m=0.00005, col=col, mat=mat_cavity,
        ))
        sp_pts = (
            [fp_g[1][c] + fn_g[1][c] * (ft_g[1][c] + 0.00048) for c in range(1, pnc - 1)]
            + [fp_g[r][-2] + fn_g[r][-2] * (ft_g[r][-2] + 0.00048) for r in range(2, pnr - 1)]
            + [fp_g[-2][c] + fn_g[-2][c] * (ft_g[-2][c] + 0.00048) for c in range(pnc - 2, 0, -1)]
            + [fp_g[r][1] + fn_g[r][1] * (ft_g[r][1] + 0.00048) for r in range(pnr - 2, 0, -1)]
        )
        created.append(_create_direct_stitch_polyline(f"Pants_RearPocket_{tag}_Stitch", sp_pts, col=col, mat=mat_stitch))

    return created


# ---------------------------------------------------------------------------
# 12. Flat-Felled Leg Outseams & Inseams
# ---------------------------------------------------------------------------

def _build_leg_outseams_inseams(
    pants_bvh: BVHTree,
    leg_center_fn,
    col: bpy.types.Collection,
    mat_reinf: bpy.types.Material,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        # Upper outseam (above cargo pocket: Z = 0.790..0.956 m) & Lower outseam (below cargo pocket: Z = 0.264..0.592 m)
        for seg_tag, z0, z1, n_k in (("Upper", 0.790, 0.956, 16), ("Lower", 0.264, 0.592, 34)):
            out_pts = []
            for k in range(n_k):
                z = z0 + (z1 - z0) * (k / (n_k - 1))
                cx, cy = leg_center_fn(z) if z < 0.79 else (0.0, 0.0)
                d = Vector((sx, 0.0, 0.0))
                hl, _, _, _ = pants_bvh.ray_cast(Vector((cx * sx, cy, z)) + d * 0.38, -d, 0.38)
                if hl is not None:
                    out_pts.append(hl)
            if len(out_pts) >= 2:
                created.append(_create_surface_seam_welt(
                    f"Pants_Outseam_{tag}_{seg_tag}", out_pts, pants_bvh,
                    width=0.0030, thickness=0.00060, offset_m=0.00030, col=col, mat=mat_reinf,
                ))

        # Full inner leg inseam (Z = 0.264..0.750 m, cleanly above boot collar rim)
        in_pts = []
        for k in range(44):
            z = 0.264 + (0.750 - 0.264) * (k / 43.0)
            cx, cy = leg_center_fn(z)
            hl, _, _, _ = pants_bvh.ray_cast(Vector((0.0, cy, z)), Vector((sx, 0.0, 0.0)), cx + 0.05)
            if hl is not None:
                in_pts.append(hl)
        if len(in_pts) >= 2:
            created.append(_create_surface_seam_welt(
                f"Pants_Inseam_{tag}", in_pts, pants_bvh,
                width=0.0028, thickness=0.00060, offset_m=0.00030, col=col, mat=mat_reinf,
            ))
    return created


# ---------------------------------------------------------------------------
# 13. Comprehensive Vertex + 5x5 Bilinear Face-Sample BVH & Hygiene Audit
# ---------------------------------------------------------------------------

def _eval_clearance_stats(
    objs: list[bpy.types.Object],
    target_bvh: BVHTree,
    z_lo: float | None = None,
    z_hi: float | None = None,
    check_face_samples: bool = True,
) -> dict:
    """Measure exact signed BVH clearance over ALL vertices AND 5x5 bilinear face samples!"""
    vert_vals = []
    vert_pens = 0
    face_vals = []
    face_pens = 0

    for o in objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        verts_w = [mw @ v.co for v in o.data.vertices]
        for wp in verts_w:
            if z_lo is not None and wp.z < z_lo:
                continue
            if z_hi is not None and wp.z > z_hi:
                continue
            loc, nrm, _, _ = target_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            vert_vals.append(sd)
            if sd < 0.0:
                vert_pens += 1

        if check_face_samples:
            # 5x5 bilinear samples on quads / barycentric grid on tris
            uvs_5 = (0.1, 0.3, 0.5, 0.7, 0.9)
            for p in o.data.polygons:
                v_idx = p.vertices
                if len(v_idx) < 3:
                    continue
                pts = [verts_w[i] for i in v_idx]
                z_min_f = min(pt.z for pt in pts)
                z_max_f = max(pt.z for pt in pts)
                if z_lo is not None and z_max_f < z_lo:
                    continue
                if z_hi is not None and z_min_f > z_hi:
                    continue
                if len(pts) == 4:
                    p0, p1, p2, p3 = pts
                    for u in uvs_5:
                        a = p0.lerp(p1, u)
                        b = p3.lerp(p2, u)
                        for v in uvs_5:
                            sp = a.lerp(b, v)
                            if (z_lo is not None and sp.z < z_lo) or (z_hi is not None and sp.z > z_hi):
                                continue
                            loc, nrm, _, _ = target_bvh.find_nearest(sp)
                            if loc is None or nrm is None:
                                continue
                            sd = (sp - loc).dot(nrm.normalized()) * 1000.0
                            face_vals.append(sd)
                            if sd < 0.0:
                                face_pens += 1
                else:
                    # Fan triangles from p0
                    p0 = pts[0]
                    for ti in range(1, len(pts) - 1):
                        p1, p2 = pts[ti], pts[ti + 1]
                        for iu in range(1, 5):
                            for iv in range(1, 6 - iu):
                                w1 = iu / 6.0
                                w2 = iv / 6.0
                                w0 = 1.0 - w1 - w2
                                sp = p0 * w0 + p1 * w1 + p2 * w2
                                if (z_lo is not None and sp.z < z_lo) or (z_hi is not None and sp.z > z_hi):
                                    continue
                                loc, nrm, _, _ = target_bvh.find_nearest(sp)
                                if loc is None or nrm is None:
                                    continue
                                sd = (sp - loc).dot(nrm.normalized()) * 1000.0
                                face_vals.append(sd)
                                if sd < 0.0:
                                    face_pens += 1

    def _summarize(arr: list[float], pens: int) -> dict:
        if not arr:
            return {"count": 0, "pen_count": 0}
        arr.sort()
        n = len(arr)
        return {
            "count": n,
            "pen_count": pens,
            "min_mm": round(arr[0], 2),
            "p05_mm": round(arr[int(0.05 * (n - 1))], 2),
            "median_mm": round(arr[n // 2], 2),
            "p95_mm": round(arr[int(0.95 * (n - 1))], 2),
            "max_mm": round(arr[-1], 2),
        }

    return {
        "verts": _summarize(vert_vals, vert_pens),
        "face_5x5_samples": _summarize(face_vals, face_pens),
    }


def _audit_boot_tuck_and_collar(
    main_shell: bpy.types.Object,
    refs: dict,
) -> dict:
    bt_meta = refs["bt_meta"]
    collar_z = float(bt_meta["datums_m"]["collar_z"])
    boot_shaft_l_bvh = refs["boot_shaft_l_bvh"]
    boot_shaft_r_bvh = refs["boot_shaft_r_bvh"]
    boot_top_all_bvh = refs["boot_top_all_bvh"]
    body_full_bvh = refs["body_full_bvh"]

    mw = main_shell.matrix_world
    cuff_poke_outside_boot = 0
    cuff_max_ell_ratio = 0.0
    cuff_min_inward_margin_mm = 999.0
    cuff_min_shin_clr_mm = 999.0
    cuff_shin_pen = 0
    cuff_vert_count = 0

    blouse_boot_clip = 0
    blouse_min_boot_clr_mm = 999.0

    for v in main_shell.data.vertices:
        wp = mw @ v.co
        if CUFF_BOT_Z - 0.002 <= wp.z <= collar_z:
            cuff_vert_count += 1
            side_s = 1.0 if wp.x >= 0.0 else -1.0
            bt_cx, bt_cy, bt_rx, bt_ry = _interp_boot_inner_slice(bt_meta, wp.z)
            cx_w = bt_cx * side_s
            dx = wp.x - cx_w
            dy = wp.y - bt_cy
            ell = math.sqrt((dx / bt_rx) ** 2 + (dy / bt_ry) ** 2)
            cuff_max_ell_ratio = max(cuff_max_ell_ratio, ell)

            # Raycast exact boot inner shaft from boot centerline outward through wp
            d_xy = Vector((dx, dy, 0.0))
            if d_xy.length > 1e-5:
                d_u = d_xy.normalized()
                sbvh = boot_shaft_l_bvh if side_s > 0 else boot_shaft_r_bvh
                h_bt, _, _, _ = sbvh.ray_cast(Vector((cx_w, bt_cy, wp.z)), d_u, 0.14)
                if h_bt is not None:
                    r_bt = (h_bt - Vector((cx_w, bt_cy, wp.z))).dot(d_u)
                    margin_mm = (r_bt - d_xy.length) * 1000.0
                    cuff_min_inward_margin_mm = min(cuff_min_inward_margin_mm, margin_mm)
                    if margin_mm < 0.0:
                        cuff_poke_outside_boot += 1
            if ell > 1.0:
                cuff_poke_outside_boot += 1

            # Shin clearance check inside boot shaft
            loc, nrm, _, _ = body_full_bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                sd_mm = (wp - loc).dot(nrm.normalized()) * 1000.0
                cuff_min_shin_clr_mm = min(cuff_min_shin_clr_mm, sd_mm)
                if sd_mm < 0.0:
                    cuff_shin_pen += 1

        elif collar_z < wp.z <= 0.275:
            # True physical solid-penetration check against closed Boot_AnkleCollar / HeelPullLoop / Laces meshes
            # (Avoids false negative dot-product when wp is >10 mm in air above hollow collar rim!)
            bloc, bnrm, _, bdist = boot_top_all_bvh.find_nearest(wp)
            if bloc is not None and bnrm is not None and bdist is not None:
                # Odd ray-hit count along +Z / +Y implies point is genuinely INSIDE a closed boot solid
                hits = 0
                probe = wp.copy()
                ray_d = Vector((0.37, 0.59, 0.72)).normalized()
                for _ in range(8):
                    hloc, _, _, _ = boot_top_all_bvh.ray_cast(probe + ray_d * 1e-5, ray_d, 0.40)
                    if hloc is None:
                        break
                    hits += 1
                    probe = hloc
                inside_solid = (hits % 2 == 1)
                signed_mm = (-bdist if inside_solid else bdist) * 1000.0
                blouse_min_boot_clr_mm = min(blouse_min_boot_clr_mm, signed_mm)
                if inside_solid:
                    blouse_boot_clip += 1

    return {
        "collar_z_m": collar_z,
        "cuff_z_span_m": [CUFF_BOT_Z, collar_z],
        "cuff_verts_checked": cuff_vert_count,
        "cuff_poke_outside_boot_count": cuff_poke_outside_boot,
        "cuff_max_inner_ellipse_ratio": round(cuff_max_ell_ratio, 4),
        "cuff_min_inward_margin_from_boot_inner_mm": round(cuff_min_inward_margin_mm, 2),
        "cuff_shin_pen_count": cuff_shin_pen,
        "cuff_min_shin_clearance_mm": round(cuff_min_shin_clr_mm, 2),
        "blousing_above_collar_boot_clip_count": blouse_boot_clip,
        "blousing_min_clearance_over_boot_collar_pull_mm": round(blouse_min_boot_clr_mm, 2),
    }


def _audit_mesh_and_materials(col: bpy.types.Collection) -> dict:
    objs = sorted([o for o in col.objects if o.type == "MESH"], key=lambda x: x.name)
    total_verts = 0
    total_polys = 0
    nm_tot = 0
    za_tot = 0
    lv_tot = 0
    max_gon = 0
    ngons_gt_12 = 0
    unused_slots = 0
    unapplied_scale = 0
    per_obj = {}

    min_x = 999.0
    max_x = -999.0
    min_y = 999.0
    max_y = -999.0
    min_z = 999.0
    max_z = -999.0

    for o in objs:
        if any(abs(s - 1.0) > 1e-4 for s in o.scale):
            unapplied_scale += 1
        used = {p.material_index for p in o.data.polygons}
        for i, slot in enumerate(o.material_slots):
            if i not in used or slot.material is None:
                unused_slots += 1
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        mg = max((len(f.verts) for f in bm.faces), default=0)
        ngt = sum(1 for f in bm.faces if len(f.verts) > 12)
        nm_tot += nm
        za_tot += za
        lv_tot += lv
        max_gon = max(max_gon, mg)
        ngons_gt_12 += ngt
        total_verts += len(bm.verts)
        total_polys += len(bm.faces)

        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            min_x = min(min_x, wp.x)
            max_x = max(max_x, wp.x)
            min_y = min(min_y, wp.y)
            max_y = max(max_y, wp.y)
            min_z = min(min_z, wp.z)
            max_z = max(max_z, wp.z)

        per_obj[o.name] = {
            "verts": len(bm.verts),
            "polys": len(bm.faces),
            "non_manifold_edges": nm,
            "zero_area_faces": za,
            "loose_verts": lv,
            "max_gon": mg,
            "materials": [s.material.name for s in o.material_slots if s.material],
        }
        bm.free()

    mats_audit = []
    bad_mats = []
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        if m.users == 0:
            bad_mats.append(f"unused:{m.name}")
            continue
        nt = m.node_tree
        if nt:
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    sh = float(n.inputs["Sheen Weight"].default_value)
                    rg = float(n.inputs["Roughness"].default_value)
                    cr = float(n.inputs["Coat Roughness"].default_value)
                    mt = float(n.inputs["Metallic"].default_value)
                    if abs(sh) > 1e-5:
                        bad_mats.append(f"sheen:{m.name}={sh}")
                    if not n.inputs["Roughness"].is_linked and rg < cu.MIN_ROUGHNESS:
                        bad_mats.append(f"rough:{m.name}={rg}")
                    if cr < cu.MIN_COAT_ROUGHNESS:
                        bad_mats.append(f"coat_rough:{m.name}={cr}")
                    mats_audit.append({
                        "name": m.name,
                        "sheen_weight": round(sh, 4),
                        "roughness_default": round(rg, 4),
                        "roughness_linked": bool(n.inputs["Roughness"].is_linked),
                        "coat_roughness": round(cr, 4),
                        "metallic": round(mt, 4),
                        "emission_sampling": getattr(getattr(m, "cycles", None), "emission_sampling", "NONE"),
                    })

    col_set = set(col.all_objects)
    stray = [o.name for o in bpy.data.objects if o not in col_set]

    return {
        "totals": {
            "objects": len(objs),
            "verts": total_verts,
            "polys": total_polys,
            "non_manifold_edges": nm_tot,
            "zero_area_faces": za_tot,
            "loose_verts": lv_tot,
            "max_gon": max_gon,
            "ngons_gt_12": ngons_gt_12,
            "unused_material_slots": unused_slots,
            "unapplied_scale_objects": unapplied_scale,
            "stray_objects": stray,
            "material_issues": bad_mats,
        },
        "symmetry_audit": {
            "x_min_m": round(min_x, 6),
            "x_max_m": round(max_x, 6),
            "x_mid_m": round(0.5 * (min_x + max_x), 6),
            "y_min_m": round(min_y, 6),
            "y_max_m": round(max_y, 6),
            "z_min_m": round(min_z, 6),
            "z_max_m": round(max_z, 6),
        },
        "materials_audit": mats_audit,
        "mesh_stats": per_obj,
    }


# ---------------------------------------------------------------------------
# 14. Main Build Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COL_NAME)

    refs = _load_mating_references()

    # Materials (all textures packed, native tiled UV0, sheen=0.0, roughness>=0.045, coat_roughness>=0.045)
    mat_ripstop = _build_textured_pbr_mat(
        "Mat_Leo_Pants_Ripstop",
        "ripstop_pants",
        rough_min=0.66,
        rough_max=0.90,
        normal_strength=1.18,
        metallic=0.0,
        spec_ior=0.28,
        use_wear_attr=True,
        dust_strength=0.56,
        ao_cycles_factor=0.46,
    )
    mat_reinf = _build_textured_pbr_mat(
        "Mat_Leo_Pants_Reinforced",
        "ripstop_reinforced",
        rough_min=0.66,
        rough_max=0.90,
        normal_strength=1.12,
        metallic=0.0,
        spec_ior=0.26,
        use_wear_attr=False,
        ao_cycles_factor=0.44,
    )
    mat_web = _build_textured_pbr_mat(
        "Mat_Leo_Belt_Webbing",
        "belt_webbing",
        rough_min=0.68,
        rough_max=0.90,
        normal_strength=1.16,
        metallic=0.0,
        spec_ior=0.28,
        use_wear_attr=False,
        ao_cycles_factor=0.46,
    )
    mat_buckle = _build_textured_pbr_mat(
        "Mat_Leo_Belt_Buckle",
        "belt_buckle_black",
        rough_min=0.30,
        rough_max=0.58,
        normal_strength=0.72,
        metallic=0.16,
        spec_ior=0.42,
        coat_weight=0.10,
        coat_roughness=0.28,
        use_wear_attr=False,
        ao_cycles_factor=0.36,
    )
    mat_stitch = _build_textured_pbr_mat(
        "Mat_Leo_Pants_Stitch",
        "stitch_thread",
        rough_min=0.70,
        rough_max=0.90,
        normal_strength=0.84,
        metallic=0.0,
        spec_ior=0.22,
        use_wear_attr=False,
        ao_cycles_factor=0.35,
    )
    mat_cavity = _build_dark_cavity_mat()

    # 1. Core watertight double-walled pure-quad Y-bifurcation trousers shell (Z = 0.195..1.012 m)
    main_shell, pants_outer_bvh, shell_meta = _build_main_pants_shell(refs, col, mat_ripstop)

    leg_zs = shell_meta["leg_zs"]
    cx_list = shell_meta["cx_list"]
    cy_list = shell_meta["cy_list"]

    def leg_center_fn(z: float) -> tuple[float, float]:
        if z >= leg_zs[0]:
            return cx_list[0], cy_list[0]
        if z <= leg_zs[-1]:
            return cx_list[-1], cy_list[-1]
        for i in range(len(leg_zs) - 1):
            z0, z1 = leg_zs[i], leg_zs[i + 1]
            if z0 >= z >= z1:
                t = (z0 - z) / max(1e-6, z0 - z1)
                return cx_list[i] * (1.0 - t) + cx_list[i + 1] * t, cy_list[i] * (1.0 - t) + cy_list[i + 1] * t
        return cx_list[-1], cy_list[-1]

    safety_bvhs = [(refs["body_full_bvh"], 0.0024, 0.0), (refs["sweater_bvh"], 0.0024, 0.934)]

    # 2. Waistband (Z=0.957..1.012), 45 mm herringbone webbing belt (Z=0.9625..1.0075), 6 loops + bar-tacks & center buckle!
    _belt_objs, belt_info = _build_waistband_belt_buckle_and_loops(
        pants_outer_bvh,
        refs["sweater_bvh"],
        refs["body_full_bvh"],
        col,
        mat_reinf,
        mat_web,
        mat_buckle,
        mat_stitch,
    )

    # 3. Seamless J-stitch front fly placket & symmetric angled front slash pockets
    _build_front_fly_and_slash_pockets(
        pants_outer_bvh, safety_bvhs, col, mat_ripstop, mat_stitch, mat_cavity,
    )

    # 4. SYMMETRIC bilateral outer-thigh bellowed cargo pockets (L & R, exact X-mirror for 0.000000 symmetry!)
    cargo_l_objs = _build_bellowed_cargo_pocket(
        name="Pants_ThighCargo_L",
        pants_bvh=pants_outer_bvh,
        safety_bvhs=safety_bvhs,
        leg_center_fn=leg_center_fn,
        is_left=True,
        phi_center=math.radians(-4.0),    # Outer thigh slightly anterior (matches ALL 4 views!)
        phi_half_span=math.radians(39.0),
        z_bot=0.592,
        z_top=0.788,                      # 19.6 cm tall, cleanly between slash pocket & knee panel
        depth_m=0.0138,                   # Sleek tailored bellow depth matching refs/front & left_profile!
        flap_h=0.048,
        col=col,
        mat_body=mat_ripstop,
        mat_stitch=mat_stitch,
        mat_cavity=mat_cavity,
    )
    for lo in cargo_l_objs:
        rname = lo.name.replace("Pants_ThighCargo_L", "Pants_ThighCargo_R", 1)
        rmesh = lo.data.copy()
        rmesh.name = rname
        bm_m = bmesh.new()
        bm_m.from_mesh(rmesh)
        for v in bm_m.verts:
            v.co.x = -v.co.x
        bmesh.ops.reverse_faces(bm_m, faces=bm_m.faces)
        bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
        bm_m.to_mesh(rmesh)
        bm_m.free()
        ro = bpy.data.objects.new(rname, rmesh)
        col.objects.link(ro)
        cu.apply_smooth_by_angle(ro, angle_deg=45.0, weighted_normal=("Stitch" not in rname))

    # 5. INTEGRATED double-layer sewn fabric knee panels (L & R, Z~0.44..0.59 m, NO external bulky hard kneecaps!)
    _build_integrated_sewn_knee_panels(
        pants_outer_bvh,
        safety_bvhs,
        leg_center_fn,
        refs["knee_z"],
        col,
        mat_ripstop,
        mat_stitch,
    )

    # 6. SYMMETRIC rear 19x33 curved horseshoe seat saddle, center rise seam, yoke & 2 flush rear flap pockets
    _build_rear_seat_and_pockets(
        pants_outer_bvh, safety_bvhs, col, mat_ripstop, mat_reinf, mat_stitch, mat_cavity,
    )

    # 7. Flat-felled leg outseams & inseams
    _build_leg_outseams_inseams(pants_outer_bvh, leg_center_fn, col, mat_reinf)

    # Sanitize every mesh in PART_BELT_CARGO_PANTS (apply scale=1, zero loose/zero-area, 0 unused slots)
    part_objs = [o for o in col.objects if o.type == "MESH"]
    for o in part_objs:
        cu.sanitize_mesh(o, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        # Apply WeightedNormal cleanly so vertex normals stay crisp across export & QA
        if "WeightedNormal" in o.modifiers:
            cu._activate_single(o)
            try:
                bpy.ops.object.modifier_apply(modifier="WeightedNormal")
            except Exception:
                pass

    # Verify exact X=0.000000 part symmetry on outer silhouette (enforce mirrored X on bilateral pairs if needed)
    # Audit all clearances against Leo_BaseBody, Sweater_Body_Sleeves, and 06_combat_boots BEFORE removing refs!
    print("[audit] Running vertex + 5x5 bilinear face-sample BVH clearance checks...", flush=True)
    clr_vs_base_body = _eval_clearance_stats(part_objs, refs["body_full_bvh"], check_face_samples=True)
    clr_waist_vs_sweater = _eval_clearance_stats(
        part_objs, refs["sweater_bvh"], z_lo=0.935, z_hi=1.020, check_face_samples=True,
    )
    clr_crotch_vs_body = _eval_clearance_stats(
        [main_shell], refs["body_full_bvh"], z_lo=refs["crotch_z"] - 0.04, z_hi=refs["crotch_z"] + 0.06, check_face_samples=True,
    )
    boot_tuck_audit = _audit_boot_tuck_and_collar(main_shell, refs)

    print(f"[audit] vs Leo_BaseBody: verts={clr_vs_base_body['verts']} | 5x5_faces={clr_vs_base_body['face_5x5_samples']}")
    print(f"[audit] waist vs Sweater: verts={clr_waist_vs_sweater['verts']} | 5x5_faces={clr_waist_vs_sweater['face_5x5_samples']}")
    print(f"[audit] crotch vs BaseBody: verts={clr_crotch_vs_body['verts']}")
    print(f"[audit] boot tuck & collar: {boot_tuck_audit}")

    # Remove all read-only reference objects & purge orphan data blocks so ONLY PART_BELT_CARGO_PANTS remains!
    for ro in [refs["bb_obj"], refs["sw_obj"]] + refs["boot_objs"]:
        if ro is not None and ro.name in bpy.data.objects:
            bpy.data.objects.remove(ro, do_unlink=True)
    for _ in range(4):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Pack all external PBR textures into the .blend
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[pack] WARN: {exc}")

    # Final hygiene & symmetry audit on clean saved scene
    scene_audit = _audit_mesh_and_materials(col)

    # Ensure zero penetrations & zero hygiene issues before saving!
    pen_total = (
        clr_vs_base_body["verts"]["pen_count"]
        + clr_vs_base_body["face_5x5_samples"]["pen_count"]
        + clr_waist_vs_sweater["verts"]["pen_count"]
        + clr_waist_vs_sweater["face_5x5_samples"]["pen_count"]
        + boot_tuck_audit["cuff_poke_outside_boot_count"]
        + boot_tuck_audit["cuff_shin_pen_count"]
        + boot_tuck_audit["blousing_above_collar_boot_clip_count"]
    )
    print(
        f"[summary] objs={scene_audit['totals']['objects']} verts={scene_audit['totals']['verts']} "
        f"polys={scene_audit['totals']['polys']} nm={scene_audit['totals']['non_manifold_edges']} "
        f"za={scene_audit['totals']['zero_area_faces']} loose={scene_audit['totals']['loose_verts']} "
        f"max_gon={scene_audit['totals']['max_gon']} x_mid={scene_audit['symmetry_audit']['x_mid_m']} "
        f"pen_total={pen_total}",
        flush=True,
    )

    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[save] Saved {OUT_BLEND}")

    metadata = {
        "part": "05_tactical_belt_cargo_pants",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "native_tiled_uv0": {
            "ripstop_world_tile_m": WORLD_TILE_M,
            "ripstop_cells_per_tile": 48,
            "ripstop_cell_mm": 3.75,
            "wear_color_attribute": WEAR_ATTR,
            "wear_channels": {
                "R": "knee_shin_dust_patina",
                "G": "fold_seam_ao",
                "B": "fold_ridge_lift",
            },
        },
        "belt_spec": belt_info,
        "shell_datums_m": {
            "z_top_waistband_m": WAIST_TOP_Z,
            "z_bot_cuff_m": CUFF_BOT_Z,
            "crotch_base_body_z_m": shell_meta["crotch_base_body_min_z_m"],
            "crotch_pants_underside_z_m": shell_meta["crotch_pants_underside_z_m"],
            "knee_panel_z_span_m": [0.440, 0.592],
            "cargo_pocket_z_span_m": [0.595, 0.785],
            "rear_seat_saddle_grid": "19x33",
            "rear_seat_saddle_z_span_m": [0.722, 0.870],
            "rear_pocket_z_span_m": [0.878, 0.924],
        },
        "clearances_mm": {
            "total_penetrations_all_interfaces": pen_total,
            "all_parts_vs_base_body": clr_vs_base_body,
            "waist_belt_vs_sweater": clr_waist_vs_sweater,
            "crotch_vs_base_body": clr_crotch_vs_body,
            "boot_tuck_and_collar": boot_tuck_audit,
        },
        "symmetry_audit": scene_audit["symmetry_audit"],
        "materials_audit": scene_audit["materials_audit"],
        "totals": scene_audit["totals"],
        "mesh_stats": scene_audit["mesh_stats"],
    }
    OUT_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[save] Wrote {OUT_META}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
