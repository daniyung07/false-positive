"""Build Sgt. Marcus 'Zero' Cole's Two-Tone Crye G3 Combat Shirt, Rolled Cuffs,
Left Fireteam Zero Morale Patch, Bare Right Forearm & Left Bloodied Gauze Bandage.

Collection: PART_COMBAT_SHIRT_ARMS
Saved to:   assets_src/marcus_zero_aaa/parts/03_combat_shirt_arms/combat_shirt_arms.blend
Metadata:   assets_src/marcus_zero_aaa/parts/03_combat_shirt_arms/metadata.json

Blender 5.3.1 Hard Laws honored strictly:
  - Read-only base_body.blend input (removed before saving so only PART_COMBAT_SHIRT_ARMS persists).
  - Zero removed 4.x APIs (uses shade_smooth_by_angle + WeightedNormal, AgX - Punchy, Cycles CPU OIDN).
  - Clean manifold closed meshes (0 non-manifold edges, 0 zero-area faces, 0 loose verts, scale 1,1,1).
  - Zero unused material slots, roughness >= 0.045 everywhere.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
OUT_BLEND = PART_DIR / "combat_shirt_arms.blend"
OUT_META = PART_DIR / "metadata.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# Exact Spatial Layout Constants (meters, Blender Z-up, -Y fwd, +X char LEFT)
# ---------------------------------------------------------------------------
TORSO_Z_MIN = 0.985        # tucks cleanly inside waist belt/pants
TORSO_Z_MAX_BACK = 1.576   # supports mandarin collar base at back nape
TORSO_Z_MAX_SIDE = 1.568   # supports mandarin collar base at sides
TORSO_Z_V_APEX = 1.515     # open front V-collar notch exposing throat skin

COLLAR_Z_TOP_BACK = 1.613  # standing steel-blue ripstop mandarin collar nape
COLLAR_Z_TOP_SIDE = 1.600
COLLAR_Z_BOT_BACK = 1.562
COLLAR_WALL_THICK = 0.0052

SLEEVE_END_X = 0.558       # distal end of steel-blue sleeve body
CUFF_X_START = 0.552       # proximal rolled cuff edge (overlaps sleeve end)
CUFF_X_END = 0.594         # distal edge of double-rolled pale-grey cuff (~4.2 cm wide)

FOREARM_X_START = 0.574    # tucked cleanly inside rolled cuff cavity
FOREARM_X_END = 0.752      # exact wrist joint datum (cleanly inside glove cuff, zero palm-heel flare!)

BANDAGE_X_START = 0.630    # leaves 3.6 cm bare skin (0.594..0.630) matching front/back refs!
BANDAGE_X_END = 0.746      # runs cleanly up behind left glove cuff (11.6 cm span)
BANDAGE_TURNS = 11.2
BANDAGE_WIDTH = 0.0235
BANDAGE_THICK = 0.0018

POCKET_X_START = 0.258     # angled upper-sleeve Crye G3 bicep pocket X range
POCKET_X_END = 0.386
POCKET_THETA_CENTER = math.pi * 0.5 - 0.14  # dorsal (+Z) tilted slightly forward (-Y) so lateral when arm lowered!
POCKET_HALF_ARC = 0.048    # half-width around circumference (~9.6 cm wide)


# ---------------------------------------------------------------------------
# 1. Texture-Backed PBR Material Builders (OpenGL +Y normals, rough >= 0.045)
# ---------------------------------------------------------------------------

def _load_img(filename: str, non_color: bool = False) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    img.pack()
    return img


def _make_pbr_tex_mat(
    name: str,
    albedo_file: str,
    normal_file: str | None = None,
    rough_file: str | None = None,
    rough_default: float = 0.85,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 1.0,
    sheen: float = 0.0,
    sss: float = 0.0,
    specular: float = 0.34,
    ao_dark: float = 0.48,
    ao_dist: float = 0.055,
    coat: float = 0.0,
    wear_attr: str | None = None,
    dust_factor: float = 0.42,
    ridge_factor: float = 0.28,
    dust_rgb: tuple[float, float, float] = (0.125, 0.120, 0.095),
    ridge_rgb: tuple[float, float, float] = (0.109, 0.156, 0.215),
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1160, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-960, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-680, 260)
    tex_alb.image = _load_img(albedo_file, non_color=False)
    nt.links.new(mp.outputs["Vector"], tex_alb.inputs["Vector"])

    color_out = tex_alb.outputs["Color"]

    if wear_attr is not None:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = wear_attr
        attr.location = (-740, 560)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-520, 560)
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        mul_r = nt.nodes.new("ShaderNodeMath")
        mul_r.operation = "MULTIPLY"
        mul_r.inputs[1].default_value = ridge_factor
        mul_r.location = (-380, 660)
        nt.links.new(sep.outputs["Blue"], mul_r.inputs[0])

        mix_ridge = nt.nodes.new("ShaderNodeMix")
        mix_ridge.data_type = "RGBA"
        mix_ridge.blend_type = "MIX"
        mix_ridge.location = (-260, 560)
        nt.links.new(mul_r.outputs["Value"], mix_ridge.inputs["Factor"])
        nt.links.new(color_out, mix_ridge.inputs["A"])
        mix_ridge.inputs["B"].default_value = (*ridge_rgb, 1.0)

        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = dust_factor
        mul_d.location = (-380, 440)
        nt.links.new(sep.outputs["Red"], mul_d.inputs[0])

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.location = (-160, 380)
        nt.links.new(mul_d.outputs["Value"], mix_dust.inputs["Factor"])
        nt.links.new(mix_ridge.outputs["Result"], mix_dust.inputs["A"])
        mix_dust.inputs["B"].default_value = (*dust_rgb, 1.0)

        mix_vao = nt.nodes.new("ShaderNodeMix")
        mix_vao.data_type = "RGBA"
        mix_vao.blend_type = "MULTIPLY"
        mix_vao.inputs["Factor"].default_value = 0.94
        mix_vao.location = (-20, 320)
        nt.links.new(mix_dust.outputs["Result"], mix_vao.inputs["A"])
        nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])
        color_out = mix_vao.outputs["Result"]

    if ao_dark > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.location = (-340, 120)
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_dist
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (120, 260)
        mix_ao.inputs["Factor"].default_value = ao_dark
        nt.links.new(color_out, mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(color_out, bsdf.inputs["Base Color"])

    if rough_file is not None:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.location = (-600, -40)
        tex_r.image = _load_img(rough_file, non_color=True)
        nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
        # Clamp strictly >= 0.045
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-260, -40)
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.045
        mr.inputs["To Max"].default_value = 0.99
        nt.links.new(tex_r.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = cu._clamp_rough(rough_default)

    if normal_file is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.location = (-600, -340)
        tex_n.image = _load_img(normal_file, non_color=True)
        nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.location = (-240, -320)
        nrm_node.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_n.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = specular
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Sheen Roughness"].default_value = 0.65
    if sss > 0.0:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Scale"].default_value = 0.012
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    if coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.36
    return mat


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "knit": _make_pbr_tex_mat(
            "Mat_CombatShirt_KnitCharcoal",
            "knit_albedo.png", "knit_normal.png", "knit_roughness.png",
            uv_scale=(2.4, 2.4, 1.0), normal_strength=0.95, sheen=0.0, specular=0.28, ao_dark=0.52,
        ),
        "ripstop": _make_pbr_tex_mat(
            "Mat_CombatShirt_RipstopBlue",
            "ripstop_albedo.png", "ripstop_normal.png", "ripstop_roughness.png",
            uv_scale=(2.6, 2.6, 1.0), normal_strength=1.08, sheen=0.0, specular=0.29, ao_dark=0.56,
            wear_attr="shirt_wear", dust_factor=0.34, ridge_factor=0.24,
            dust_rgb=(0.086, 0.080, 0.065), ridge_rgb=(0.061, 0.093, 0.138),
        ),
        "ripstop_plain": _make_pbr_tex_mat(
            "Mat_CombatShirt_RipstopPlain",
            "ripstop_albedo.png", "ripstop_normal.png", "ripstop_roughness.png",
            uv_scale=(2.6, 2.6, 1.0), normal_strength=1.05, sheen=0.0, specular=0.29, ao_dark=0.56,
        ),
        "ripstop_seam": _make_pbr_tex_mat(
            "Mat_CombatShirt_RipstopSeam",
            "ripstop_albedo.png", "ripstop_normal.png", "ripstop_roughness.png",
            uv_scale=(3.4, 3.4, 1.0), normal_strength=0.78, sheen=0.0, specular=0.28, ao_dark=0.68,
        ),
        "cuff_lining": _make_pbr_tex_mat(
            "Mat_CombatShirt_CuffLining",
            "cuff_lining_albedo.png", "cuff_lining_normal.png", "cuff_lining_roughness.png",
            uv_scale=(2.6, 2.6, 1.0), normal_strength=0.92, sheen=0.0, specular=0.25, ao_dark=0.62,
            wear_attr="cuff_wear", dust_factor=0.32, ridge_factor=0.18,
            dust_rgb=(0.088, 0.083, 0.069), ridge_rgb=(0.145, 0.155, 0.168),
        ),
        "velcro": _make_pbr_tex_mat(
            "Mat_CombatShirt_VelcroLoop",
            "velcro_loop_albedo.png", "velcro_loop_normal.png", "velcro_loop_roughness.png",
            uv_scale=(2.5, 2.5, 1.0), normal_strength=1.35, sheen=0.0, specular=0.18, ao_dark=0.55,
        ),
        "patch_zero": _make_pbr_tex_mat(
            "Mat_Patch_FireteamZero",
            "patch_zero_albedo.png", "patch_zero_normal.png", "patch_zero_roughness.png",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=1.30, sheen=0.0, specular=0.26, ao_dark=0.30,
        ),
        "gauze": _make_pbr_tex_mat(
            "Mat_Bandage_BloodiedGauze",
            "gauze_albedo.png", "gauze_normal.png", "gauze_roughness.png",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=1.35, sheen=0.0, specular=0.28, ao_dark=0.45,
        ),
        "skin": _make_pbr_tex_mat(
            "Mat_Forearm_WeatheredSkin",
            "forearm_skin_albedo.png", "forearm_skin_normal.png", "forearm_skin_roughness.png",
            uv_scale=(1.0, 1.0, 1.0), normal_strength=0.58, sheen=0.0, sss=0.26, specular=0.38, ao_dark=0.34, coat=0.0,
        ),
        "zip_metal": cu.build_gunmetal_material("Mat_Zipper_Gunmetal", (0.045, 0.048, 0.052), roughness=0.34, metallic=0.82),
        "zip_tape": cu.build_polymer_material("Mat_Zipper_Tape", (0.020, 0.022, 0.026), roughness=0.72, metallic=0.0, coat=0.02),
    }


# ---------------------------------------------------------------------------
# 2. Math & Base-Body BVH Sampling Helpers
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-8, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _ang_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _load_base_body_bvh() -> tuple[BVHTree, dict]:
    meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Marcus_BaseBody"]
    body = dt.objects[0]
    bpy.context.scene.collection.objects.link(body)
    bpy.context.view_layer.update()
    bvh = cu.build_bvh_from_object(body, evaluated=True)
    bpy.data.objects.remove(body, do_unlink=True)
    return bvh, meta


def _smooth_grid_1d(vals: list[float], passes: int = 2, closed: bool = True) -> list[float]:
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
    """Circumferential unit vector in YZ plane: 0=-Y front, pi/2=+Z dorsal, pi=+Y back, 3pi/2=-Z volar."""
    return Vector((0.0, -math.cos(theta), math.sin(theta)))


def _sample_arm_axis(bvh: BVHTree, side: float, xs: list[float]) -> dict[float, tuple[float, float]]:
    """Measure arm centerline (cy, cz) from canonical Left (+X) half of base_body (mirrored for Right per #14)."""
    cys, czs = [], []
    for x in xs:
        # Always sample +X canonical arm so both sleeves/cuffs/forearms match symmetric MARCUS_RIG wrist Z=1.5139 m!
        o = Vector((x, 0.007, 1.519))
        hits = {}
        for lbl, d in (("F", Vector((0, -1, 0))), ("B", Vector((0, 1, 0))), ("U", Vector((0, 0, 1))), ("D", Vector((0, 0, -1)))):
            loc, _nrm, _idx, _dist = bvh.ray_cast(o, d, 0.22)
            if loc is not None:
                hits[lbl] = loc.y if lbl in "FB" else loc.z
        cy = 0.5 * (hits["F"] + hits["B"]) if ("F" in hits and "B" in hits) else 0.007
        cz = 0.5 * (hits["U"] + hits["D"]) if ("U" in hits and "D" in hits) else 1.518
        if x < 0.25:
            t = _smoothstep(0.18, 0.25, x)
            cy = 0.008 * (1.0 - t) + cy * t
            cz = 1.490 * (1.0 - t) + cz * t
        cys.append(cy)
        czs.append(cz)
    cys = _smooth_grid_1d(cys, passes=3, closed=False)
    czs = _smooth_grid_1d(czs, passes=3, closed=False)
    return {x: (cy, cz) for x, cy, cz in zip(xs, cys, czs)}


def _sample_arm_radius(bvh: BVHTree, side: float, x: float, cy: float, cz: float, theta: float) -> float:
    """Inward raycast from canonical Left (+X) arm half so Left & Right arms are symmetric on MARCUS_RIG."""
    d = _arm_dir_yz(theta)
    origin = Vector((x, cy, cz)) + d * 0.22
    loc, _nrm, _idx, dist = bvh.ray_cast(origin, -d, 0.21)
    if loc is not None:
        r = 0.22 - dist
        if 0.014 < r < 0.115:
            return r
    ry = 0.062 - 0.037 * _smoothstep(0.22, 0.75, x)
    rz = 0.056 - 0.037 * _smoothstep(0.22, 0.75, x)
    return 1.0 / math.sqrt((math.cos(theta) / ry) ** 2 + (math.sin(theta) / rz) ** 2)


def _sample_torso_point(bvh: BVHTree, phi: float, z: float) -> Vector:
    """Sample torso/neck surface at vertical height z and angle phi (0=-Y front, pi/2=+X left, pi=+Y back)."""
    dx = math.sin(phi)
    dy = -math.cos(phi)
    d = Vector((dx, dy, 0.0))
    # Above armpit (z > 1.375), arms shoot laterally — clamp ray origin inside shoulder core!
    max_r = 0.34 if z < 1.36 else (0.185 if z < 1.545 else 0.15)
    # Actually cast from outside inward for Z < 1.36 and Z >= 1.555, and handle arm band 1.36..1.555 cleanly
    if 1.36 <= z < 1.555 and abs(dx) > 0.72:
        # Use outward ray from spine core clamped against lateral torso wall
        loc, _nrm, _idx, dist = bvh.ray_cast(Vector((0.0, 0.006, z)), d, 0.22)
        r = min(dist, 0.185 + 0.032 * _smoothstep(1.36, 1.46, z) * (1.0 - _smoothstep(1.48, 1.555, z))) if loc else 0.19
        return Vector((0.0, 0.006, z)) + d * r
    origin = Vector((0.0, 0.006, z)) + d * max_r
    loc, _nrm, _idx, dist = bvh.ray_cast(origin, -d, max_r - 0.02)
    if loc is not None:
        r = max_r - dist
        if 0.038 < r < 0.235:
            return loc
    # Fallback ellipse
    return Vector((0.0, 0.006, z)) + d * (0.155 if z < 1.54 else 0.068)


def _build_closed_uv_shell(
    name: str,
    rings: list[list[Vector]],
    u_vals: list[float],
    v_vals: list[float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    cap_start: bool = True,
    cap_end: bool = True,
    smooth_angle_deg: float | None = 65.0,
    attr_name: str | None = None,
    ring_colors: list[list[tuple[float, float, float, float]]] | None = None,
) -> bpy.types.Object:
    """Create a watertight quad loft with exact per-ring/per-vert cylindrical UVs (handles seam wrap cleanly!)."""
    nr = len(rings)
    nv = len(rings[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    vcol_layer = bm.verts.layers.float_color.new(attr_name) if (attr_name and ring_colors is not None) else None
    bm_rings = []
    for r_idx, ring in enumerate(rings):
        row = []
        for i_idx, p in enumerate(ring):
            v = bm.verts.new(p)
            if vcol_layer is not None:
                v[vcol_layer] = ring_colors[r_idx][i_idx]
            row.append(v)
        bm_rings.append(row)

    for r in range(nr - 1):
        v0, v1 = v_vals[r], v_vals[r + 1]
        for i in range(nv):
            ni = (i + 1) % nv
            f = bm.faces.new((bm_rings[r][i], bm_rings[r][ni], bm_rings[r + 1][ni], bm_rings[r + 1][i]))
            u0 = u_vals[i]
            u1 = u_vals[i + 1]  # u_vals has length nv + 1 so seam wrap never folds back!
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    if cap_start:
        c0 = sum(rings[0], Vector((0, 0, 0))) / nv
        cv = bm.verts.new(c0)
        if vcol_layer is not None:
            cv[vcol_layer] = (0.2, 0.70, 0.0, 1.0)
        v0 = v_vals[0]
        for i in range(nv):
            ni = (i + 1) % nv
            f = bm.faces.new((bm_rings[0][ni], bm_rings[0][i], cv))
            for loop in f.loops:
                loop[uv_layer].uv = (u_vals[i], v0)
    if cap_end:
        c1 = sum(rings[-1], Vector((0, 0, 0))) / nv
        cv = bm.verts.new(c1)
        if vcol_layer is not None:
            cv[vcol_layer] = (0.2, 0.70, 0.0, 1.0)
        v1 = v_vals[-1]
        for i in range(nv):
            ni = (i + 1) % nv
            f = bm.faces.new((bm_rings[-1][i], bm_rings[-1][ni], cv))
            for loop in f.loops:
                loop[uv_layer].uv = (u_vals[i], v1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    if smooth_angle_deg is None:
        for p in obj.data.polygons:
            p.use_smooth = True
    else:
        cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 3. Torso Knit Shirt, Raglan Boundary, Standing Mandarin Collar & Zipper
# ---------------------------------------------------------------------------

def _torso_top_z(phi: float) -> float:
    """Open front V-collar curving cleanly around sides to nape base."""
    # phi=0 front (-Y), |phi|=pi back (+Y)
    a = abs(_ang_diff(phi, 0.0))  # 0..pi
    # Steep V opening across front +/- 36 deg, settling gently along sides & back
    if a < math.radians(38.0):
        t = a / math.radians(38.0)
        return TORSO_Z_V_APEX + (TORSO_Z_MAX_SIDE - TORSO_Z_V_APEX) * (t ** 0.72)
    t2 = _smoothstep(math.radians(38.0), math.pi, a)
    return TORSO_Z_MAX_SIDE + (TORSO_Z_MAX_BACK - TORSO_Z_MAX_SIDE) * t2


def _raglan_seam_x(theta: float) -> float:
    """Diagonal raglan seam |X| around arm/shoulder matching refs/back.jpg & refs/front.jpg!

    Pulls cleanly across upper chest/pectoral crease (front) and diagonal scapula (back)
    so sleeves flow naturally from the shoulder/collar without bolero-shrug appearance.
    """
    cos_t = math.cos(theta)  # +1 front, -1 back
    sin_t = math.sin(theta)  # +1 top (+Z), -1 bottom (-Z)
    base = 0.148
    top_pull = -0.056 * max(0.0, sin_t) ** 1.25    # hugs collar edge over trapezius/shoulder cap
    front_push = 0.012 * max(0.0, cos_t) ** 1.1    # clean charcoal chest triangle inside shoulder strap
    back_diag = -0.022 * max(0.0, -cos_t) * max(0.0, sin_t + 0.35)  # crisp diagonal scapula slope in back.jpg!
    pit_push = 0.024 * max(0.0, -sin_t) ** 1.15    # flows smoothly under armpit gusset
    return max(0.090, min(0.188, base + top_pull + front_push + back_diag + pit_push))


def build_knit_torso(bvh: BVHTree, mats: dict, col: bpy.types.Collection) -> bpy.types.Object:
    n_phi = 72
    n_z = 40
    phis = [2.0 * math.pi * i / n_phi for i in range(n_phi)]

    outer_rings: list[list[Vector]] = []
    v_vals: list[float] = []

    for j in range(n_z):
        t = j / (n_z - 1)
        ring: list[Vector] = []
        raw_pts: list[Vector] = []
        for phi in phis:
            z_top = _torso_top_z(phi)
            z = TORSO_Z_MIN + (z_top - TORSO_Z_MIN) * t
            p = _sample_torso_point(bvh, phi, z)
            raw_pts.append(p)
        for _pass_i in range(2):
            sm = []
            for i in range(n_phi):
                sm.append(raw_pts[(i - 1) % n_phi] * 0.25 + raw_pts[i] * 0.5 + raw_pts[(i + 1) % n_phi] * 0.25)
            raw_pts = sm

        for phi, p in zip(phis, raw_pts):
            z = p.z
            rad_dir = Vector((p.x, p.y - 0.006, 0.0))
            rad_dir = rad_dir.normalized() if rad_dir.length > 1e-5 else Vector((math.sin(phi), -math.cos(phi), 0.0))

            # Solid +6.4 mm athletic clearance (zero chest/hem/armpit poke-through!)
            base_off = 0.0064 + 0.0014 * _smoothstep(1.00, 1.07, z) * (1.0 - _smoothstep(1.12, 1.25, z))
            w_env = (1.0 - _smoothstep(1.02, 1.12, z)) * _smoothstep(0.985, 1.005, z)
            wrinkle = w_env * (
                0.0040 * (1.0 - abs(math.sin(z * 58.0 + 0.8 * math.sin(phi * 3.0))))
                + 0.0020 * math.sin(phi * 7.0 + z * 22.0)
            )
            mid_fold = 0.0014 * math.sin(phi * 4.0 + z * 18.0) * _smoothstep(1.08, 1.18, z) * (1.0 - _smoothstep(1.42, 1.50, z))
            lat_ease = 0.0024 * (abs(math.sin(phi)) ** 1.3) * _smoothstep(1.28, 1.44, z)
            neck_tuck = -0.0010 * _smoothstep(0.92, 1.0, t) * _smoothstep(math.radians(32), math.radians(55), abs(_ang_diff(phi, 0.0)))
            ring.append(p + rad_dir * (base_off + wrinkle + mid_fold + lat_ease + neck_tuck))
        outer_rings.append(ring)
        v_vals.append(t * 1.15)

    # Guarantee 0% poke-through on every outer ring vertex against actual Marcus_BaseBody BVH!
    for j in range(n_z):
        for i, p in enumerate(outer_rings[j]):
            loc, nrm, _idx, _dist = bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                delta = p - loc
                if delta.dot(nrm) < 0.0052:
                    outer_rings[j][i] = loc + nrm.normalized() * 0.0056

    bot_lip = [p + Vector((0, 0, -0.003)) - Vector((p.x, p.y - 0.006, 0)).normalized() * 0.0028 for p in outer_rings[0]]
    bot_in = [p + Vector((0, 0, 0.015)) - Vector((p.x, p.y - 0.006, 0)).normalized() * 0.0072 for p in outer_rings[0]]
    top_lip = [p + Vector((0, 0, 0.001)) - Vector((p.x, p.y - 0.006, 0)).normalized() * 0.0030 for p in outer_rings[-1]]
    top_in = [p + Vector((0, 0, -0.012)) - Vector((p.x, p.y - 0.006, 0)).normalized() * 0.0062 for p in outer_rings[-1]]

    all_rings = [bot_in, bot_lip] + outer_rings + [top_lip, top_in]
    all_v = [-0.04, -0.01] + v_vals + [v_vals[-1] + 0.01, v_vals[-1] + 0.03]
    u_vals = [i / n_phi * 1.35 for i in range(n_phi + 1)]

    return _build_closed_uv_shell(
        "Shirt_Knit_Torso", all_rings, u_vals, all_v, mats["knit"], col,
        cap_start=True, cap_end=True, smooth_angle_deg=None,
    )


def build_mandarin_collar_and_zipper(bvh: BVHTree, mats: dict, col: bpy.types.Collection) -> list[bpy.types.Object]:
    """Standing steel-blue ripstop mandarin collar wrapping sides & back nape with open front V-placket."""
    objs: list[bpy.types.Object] = []
    n_u = 48
    n_v = 10

    def edge_angle(v: float) -> float:
        return math.radians(11.0 + 27.0 * (v ** 0.85))

    def collar_pt(side_u: float, v: float, radial_off: float) -> Vector:
        gap = edge_angle(v)
        phi = gap + (2.0 * math.pi - 2.0 * gap) * side_u
        a = abs(_ang_diff(phi, 0.0))
        t_back = _smoothstep(math.radians(28.0), math.pi, a)
        z_bot = (TORSO_Z_V_APEX + 0.012) + (COLLAR_Z_BOT_BACK - (TORSO_Z_V_APEX + 0.012)) * (t_back ** 0.65)
        z_top = (TORSO_Z_V_APEX + 0.046) + (COLLAR_Z_TOP_BACK - (TORSO_Z_V_APEX + 0.046)) * (t_back ** 0.55)
        if a < math.radians(105.0):
            z_top = min(z_top, COLLAR_Z_TOP_SIDE - 0.018 * (1.0 - a / math.radians(105.0)))
        z = z_bot + (z_top - z_bot) * v

        dx, dy = math.sin(phi), -math.cos(phi)
        d = Vector((dx, dy, 0.0))
        origin = Vector((0.0, 0.006, z)) + d * 0.14
        loc, _nrm, _idx, dist = bvh.ray_cast(origin, -d, 0.12)
        if loc is not None and 0.042 < (0.14 - dist) < 0.105:
            base_p = loc
        else:
            base_p = Vector((0.0, 0.006, z)) + Vector((dx * 0.070, dy * 0.068, 0.0))
        flare = 0.0048 + 0.0036 * (v ** 1.4) + 0.0022 * (1.0 - v)
        return base_p + d * (flare + radial_off)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    outer_g = [[bm.verts.new(collar_pt(i / (n_u - 1), j / (n_v - 1), COLLAR_WALL_THICK)) for i in range(n_u)] for j in range(n_v)]
    inner_g = [[bm.verts.new(collar_pt(i / (n_u - 1), j / (n_v - 1), 0.0)) for i in range(n_u)] for j in range(n_v)]

    def add_quad(v0, v1, v2, v3, uv0, uv1, uv2, uv3, mat_idx=0):
        f = bm.faces.new((v0, v1, v2, v3))
        f.material_index = mat_idx
        for loop, uv in zip(f.loops, (uv0, uv1, uv2, uv3)):
            loop[uv_layer].uv = uv

    for j in range(n_v - 1):
        v0, v1 = j / (n_v - 1) * 0.30, (j + 1) / (n_v - 1) * 0.30
        for i in range(n_u - 1):
            u0, u1 = i / (n_u - 1) * 1.4, (i + 1) / (n_u - 1) * 1.4
            add_quad(outer_g[j][i], outer_g[j][i + 1], outer_g[j + 1][i + 1], outer_g[j + 1][i], (u0, v0), (u1, v0), (u1, v1), (u0, v1), 0)
            add_quad(inner_g[j][i + 1], inner_g[j][i], inner_g[j + 1][i], inner_g[j + 1][i + 1], (u1, v0), (u0, v0), (u0, v1), (u1, v1), 1)

    for i in range(n_u - 1):
        u0, u1 = i / (n_u - 1) * 1.4, (i + 1) / (n_u - 1) * 1.4
        add_quad(outer_g[-1][i], outer_g[-1][i + 1], inner_g[-1][i + 1], inner_g[-1][i], (u0, 0.30), (u1, 0.30), (u1, 0.33), (u0, 0.33), 0)
        add_quad(inner_g[0][i], inner_g[0][i + 1], outer_g[0][i + 1], outer_g[0][i], (u0, 0.0), (u1, 0.0), (u1, 0.03), (u0, 0.03), 0)

    for j in range(n_v - 1):
        v0, v1 = j / (n_v - 1) * 0.30, (j + 1) / (n_v - 1) * 0.30
        add_quad(inner_g[j][0], outer_g[j][0], outer_g[j + 1][0], inner_g[j + 1][0], (0.0, v0), (0.03, v0), (0.03, v1), (0.0, v1), 0)
        add_quad(outer_g[j][-1], inner_g[j][-1], inner_g[j + 1][-1], outer_g[j + 1][-1], (0.0, v0), (0.03, v0), (0.03, v1), (0.0, v1), 0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Shirt_Mandarin_Collar")
    bm.to_mesh(mesh)
    bm.free()
    collar = bpy.data.objects.new("Shirt_Mandarin_Collar", mesh)
    col.objects.link(collar)
    collar.data.materials.append(mats["ripstop_plain"])
    collar.data.materials.append(mats["ripstop_seam"])
    bev = collar.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0014
    bev.segments = 2
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(48.0)
    cu._activate_single(collar)
    bpy.ops.object.modifier_apply(modifier="Bevel")
    cu.apply_smooth_by_angle(collar, angle_deg=45.0, weighted_normal=False)
    objs.append(collar)

    for side in (-1.0, 1.0):
        pts, nrms = [], []
        for k in range(10):
            v = k / 9.0
            gap = edge_angle(v)
            p = collar_pt(0.0 if side < 0 else 1.0, v, COLLAR_WALL_THICK * 0.72)
            pts.append(p)
            nrms.append(Vector((math.sin(side * gap), -math.cos(side * gap), 0.12)).normalized())
        p_join = _sample_torso_point(bvh, 0.0, 1.519) + Vector((side * 0.0020, -0.0068, 0.0))
        pts.insert(0, p_join)
        nrms.insert(0, Vector((0.0, -1.0, 0.08)).normalized())
        # Slim folded ripstop edge piping matching collar fabric (zero flat plastic grey tape!)
        trim = cu.create_strap_along_points(
            f"Shirt_Collar_ZipTape_{'L' if side > 0 else 'R'}", pts, nrms,
            width=0.0038, thickness=0.0013, bevel_segments=1, col=col,
        )
        trim.data.materials.append(mats["ripstop_seam"])
        cu.unwrap_and_normalize_uv(trim, target_texel_density=1.0)
        cu.apply_smooth_by_angle(trim, angle_deg=42.0, weighted_normal=False)
        objs.append(trim)

    # Stitched knit placket backing panel flush on chest (11 mm wide, 1.2 mm thin)
    ppts, pnrms = [], []
    for k in range(8):
        z = 1.474 + (1.522 - 1.474) * (k / 7.0)
        p = _sample_torso_point(bvh, 0.0, z) + Vector((0.0, -0.0066, 0.0))
        ppts.append(p)
        pnrms.append(Vector((0.0, -1.0, 0.08)).normalized())
    placket = cu.create_strap_along_points("Shirt_QuarterZip_Placket", ppts, pnrms, width=0.0115, thickness=0.0012, bevel_segments=1, col=col)
    placket.data.materials.append(mats["knit"])
    cu.unwrap_and_normalize_uv(placket, target_texel_density=1.8)
    cu.apply_smooth_by_angle(placket, angle_deg=42.0, weighted_normal=False)
    objs.append(placket)

    # Fine recessed dark YKK zipper teeth line centered down placket
    zpts = [p + Vector((0.0, -0.0005, 0.0)) for p in ppts]
    ztrack = cu.create_strap_along_points("Shirt_QuarterZip_Track", zpts, pnrms, width=0.0028, thickness=0.0010, col=col)
    ztrack.data.materials.append(mats["zip_tape"])
    cu.unwrap_and_normalize_uv(ztrack, target_texel_density=1.0)
    cu.apply_smooth_by_angle(ztrack, angle_deg=40.0, weighted_normal=False)
    objs.append(ztrack)

    # Slim rounded brushed-gunmetal zipper slider + pull tab seated flush at V-apex
    p_apex = _sample_torso_point(bvh, 0.0, 1.517) + Vector((0.0, -0.0079, 0.0))
    slider = cu.create_buckle("Shirt_Zipper_Pull", width=0.0046, length=0.0115, thickness=0.0022, location=(p_apex.x, p_apex.y, p_apex.z - 0.003), rotation=(0.14, 0.0, 0.0), col=col)
    slider.data.materials.append(mats["zip_metal"])
    cu.unwrap_and_normalize_uv(slider, target_texel_density=2.0)
    cu.apply_smooth_by_angle(slider, angle_deg=35.0, weighted_normal=True)
    objs.append(slider)

    return objs


# ---------------------------------------------------------------------------
# 4. Raglan Steel-Blue Ripstop Sleeves + Rich Cloth Folds + Double-Rolled Cuffs
# ---------------------------------------------------------------------------

def _nyco_pinch_arm(phase: float, sharp: float = 0.52) -> float:
    """Broad ripstop cloth ridges separated by crisp pinched V-troughs in [-1, 1]."""
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _sleeve_fold_offset(x_norm: float, theta: float, side: float) -> tuple[float, float, float]:
    """Return (radial_off_m, trough_01, crest_01) for sweeping realistic Crye G3 sleeve folds (zero quilted diamonds!)."""
    phase_seed = 0.0 if side > 0 else 1.37
    under = max(0.0, -math.sin(theta))
    top = max(0.0, math.sin(theta))
    grav_sag = (0.0036 + 0.0074 * _smoothstep(0.08, 0.54, x_norm) * (1.0 - 0.58 * _smoothstep(0.78, 1.0, x_norm))) * (under ** 1.35)

    # Taper cleanly into flattened double-folded cuff (no balloon flare sticking out past cuff!)
    ease = 0.0062 + 0.0040 * _smoothstep(0.10, 0.44, x_norm) - 0.0034 * _smoothstep(0.72, 1.0, x_norm)

    # Predominantly circumferential gravity-draped folds with subtle diagonal spiral skew (like refs/front & back!)
    skew_ang = 0.95 * math.sin(theta + phase_seed) + 0.45 * math.cos(2.0 * theta - phase_seed * 0.6)
    p1 = x_norm * 24.0 + skew_ang
    p2 = x_norm * 42.0 + 0.65 * math.sin(theta + 0.8 + phase_seed)
    p3 = x_norm * 13.0 + 0.55 * math.cos(theta - phase_seed)

    # Softened pinched V-troughs (sharp=0.66) + gentle asymmetry (zero quilted pillow grid!)
    f1 = 0.68 * _nyco_pinch_arm(p1, 0.66) + 0.32 * math.sin(p1 + 0.40)
    f2 = _nyco_pinch_arm(p2, 0.72)
    f3 = math.sin(p3)

    env_mid = _smoothstep(0.08, 0.24, x_norm) * (1.0 - 0.28 * _smoothstep(0.88, 1.0, x_norm))
    bicep_folds = env_mid * (0.0040 * f1 + 0.0014 * f2 + 0.0016 * f3) * (0.72 + 0.42 * (1.0 - top * 0.35))

    env_cuff = _smoothstep(0.58, 0.89, x_norm) * (1.0 - 0.42 * _smoothstep(0.95, 1.0, x_norm))
    fc_b = 0.68 * _nyco_pinch_arm(x_norm * 52.0 + 0.55 * math.sin(theta + phase_seed), 0.60) + 0.32 * f2
    bunch = env_cuff * (0.0032 * fc_b)

    env_sh = _smoothstep(0.0, 0.14, x_norm) * (1.0 - _smoothstep(0.24, 0.45, x_norm))
    sh_pleats = env_sh * 0.0022 * math.sin(theta * 4.0 + x_norm * 16.0 + phase_seed) * (0.4 + 0.6 * under)

    d_ang = abs(_ang_diff(theta, POCKET_THETA_CENTER))
    pocket_calm = _smoothstep(0.10, 0.20, x_norm) * (1.0 - _smoothstep(0.46, 0.58, x_norm)) * (1.0 - _smoothstep(0.42, 0.85, d_ang))
    damp = 1.0 - 0.76 * pocket_calm

    fold_sig = (0.74 * f1 + 0.26 * f2) * env_mid + 0.48 * fc_b * env_cuff
    trough = max(0.0, min(1.0, -fold_sig * damp * 0.90))
    crest = max(0.0, min(1.0, fold_sig * damp * 0.85))
    return max(0.0038, ease + grav_sag + (bicep_folds + bunch + sh_pleats) * damp), trough, crest


def build_sleeve_and_cuff(bvh: BVHTree, side: float, mats: dict, col: bpy.types.Collection) -> tuple[list[bpy.types.Object], BVHTree]:
    tag = "L" if side > 0 else "R"
    n_theta = 64
    n_x = 60
    thetas = [2.0 * math.pi * i / n_theta for i in range(n_theta)]

    sample_xs = [0.09 + (0.60 - 0.09) * k / 60.0 for k in range(61)]
    axis_map = _sample_arm_axis(bvh, side, sample_xs)

    def get_axis(x: float) -> tuple[float, float]:
        if x <= sample_xs[0]:
            return axis_map[sample_xs[0]]
        if x >= sample_xs[-1]:
            return axis_map[sample_xs[-1]]
        for k in range(len(sample_xs) - 1):
            x0, x1 = sample_xs[k], sample_xs[k + 1]
            if x0 <= x <= x1:
                t = (x - x0) / (x1 - x0)
                c0, c1 = axis_map[x0], axis_map[x1]
                return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t)
        return (0.007, 1.518)

    outer_rings: list[list[Vector]] = []
    outer_cols: list[list[tuple[float, float, float, float]]] = []
    seam_pts: list[Vector] = []
    seam_nrms: list[Vector] = []
    v_vals: list[float] = []

    for j in range(n_x):
        xn = j / (n_x - 1)
        ring: list[Vector] = []
        rcol: list[tuple[float, float, float, float]] = []
        for i, th in enumerate(thetas):
            xs_th = _raglan_seam_x(th)
            x = xs_th + (SLEEVE_END_X - xs_th) * xn
            d = _arm_dir_yz(th)
            tr_v, cr_v = 0.0, 0.0

            if x < 0.235:
                cy, cz = get_axis(0.24)
                target_z = cz + d.z * (0.056 + 0.042 * (1.0 - _smoothstep(0.12, 0.235, x)))
                if d.z > 0.0:
                    target_z = min(1.574, max(1.48, cz + d.z * 0.064))
                est_pos = Vector((x, cy + d.y * 0.072, target_z))
                loc, nrm, _idx, _dist = bvh.find_nearest(est_pos)
                if loc is not None:
                    out_dir = Vector((0.25 * max(0.0, d.z), d.y, d.z * 0.90))
                    out_dir = nrm.normalized() if nrm.dot(out_dir) > 0.15 else out_dir.normalized()
                    t_blend = _smoothstep(0.14, 0.235, x)
                    t_flush = _smoothstep(0.0, 0.14, xn)
                    trap_clear = 0.0014 * _smoothstep(0.35, 0.85, d.z)
                    r_off = 0.0070 + trap_clear + 0.0020 * t_flush + 0.0022 * t_blend + 0.0018 * max(0.0, -d.z) * t_flush
                    pt_p = loc + out_dir * r_off
                    pt = Vector((side * pt_p.x, pt_p.y, pt_p.z))
                else:
                    pt = Vector((side * est_pos.x, est_pos.y, est_pos.z)) + d * 0.0075
                t_cyl = _smoothstep(0.195, 0.235, x)
                if t_cyl > 0.0:
                    cy_x, cz_x = get_axis(x)
                    rb = _sample_arm_radius(bvh, side, x, cy_x, cz_x, th)
                    f_off, tr_v, cr_v = _sleeve_fold_offset(xn, th, side)
                    tr_v *= t_cyl
                    cr_v *= t_cyl
                    pt_cyl = Vector((side * x, cy_x, cz_x)) + d * (rb + f_off)
                    pt = pt.lerp(pt_cyl, t_cyl)
            else:
                cy_x, cz_x = get_axis(x)
                rb = _sample_arm_radius(bvh, side, x, cy_x, cz_x, th)
                off, tr_v, cr_v = _sleeve_fold_offset(xn, th, side)
                # Tuck sleeve end cleanly underneath the sleek flattened folded cuff (zero poke-through!)
                cuff_tuck = -0.0016 * _smoothstep(0.92, 1.0, xn)
                pt = Vector((side * x, cy_x, cz_x)) + d * (rb + max(0.0038, off + cuff_tuck))

            # Harmonized gritty urban dust patina & restrained crease AO (zero dimpled bubble contrast!)
            m1 = 0.5 + 0.5 * math.sin(pt.x * 29.0 + pt.y * 23.0 + pt.z * 31.0)
            m2 = 0.5 + 0.5 * math.cos(th * 4.0 - xn * 17.0 + (0.0 if side > 0 else 1.2))
            dust = max(0.0, min(0.72, (0.14 + 0.28 * _smoothstep(0.38, 0.96, xn) + 0.16 * cr_v) * (0.60 + 0.40 * m1)))
            ao = max(0.62, min(1.03, 1.01 - 0.24 * tr_v - 0.14 * _smoothstep(0.92, 1.0, xn) + 0.04 * cr_v))
            ridge = max(0.0, min(0.85, cr_v * (0.65 + 0.35 * m2)))
            ring.append(pt)
            rcol.append((dust, ao, ridge, 1.0))
        outer_rings.append(ring)
        outer_cols.append(rcol)
        v_vals.append(xn * 1.45)

    for j in range(min(14, n_x)):
        for _pass in range(2):
            r_cur = outer_rings[j]
            outer_rings[j] = [
                r_cur[(i - 1) % n_theta] * 0.25 + r_cur[i] * 0.5 + r_cur[(i + 1) % n_theta] * 0.25
                for i in range(n_theta)
            ]

    for i, th in enumerate(thetas):
        d = _arm_dir_yz(th)
        n_out = Vector((side * -0.18, d.y, d.z)).normalized()
        seam_pts.append(outer_rings[0][i] + n_out * 0.0002)
        seam_nrms.append(n_out)

    in_start = [p + Vector((side * 0.010, 0, 0)) - _arm_dir_yz(thetas[i]) * 0.0045 for i, p in enumerate(outer_rings[0])]
    in_end = [p - _arm_dir_yz(thetas[i]) * 0.0048 + Vector((side * 0.004, 0, 0)) for i, p in enumerate(outer_rings[-1])]

    all_rings = [in_start] + outer_rings + [in_end]
    all_cols = [[(0.1, 0.72, 0.0, 1.0)] * n_theta] + outer_cols + [[(0.2, 0.58, 0.0, 1.0)] * n_theta]
    all_v = [-0.03] + v_vals + [v_vals[-1] + 0.03]
    u_vals = [i / n_theta * 1.35 for i in range(n_theta + 1)]

    sleeve = _build_closed_uv_shell(
        f"Shirt_Sleeve_{tag}", all_rings, u_vals, all_v, mats["ripstop"], col,
        cap_start=True, cap_end=True, smooth_angle_deg=None,
        attr_name="shirt_wear", ring_colors=all_cols,
    )
    sleeve_bvh = cu.build_bvh_from_object(sleeve, evaluated=False)

    seam_loop_pts = seam_pts + [seam_pts[0]]
    seam_loop_nrms = seam_nrms + [seam_nrms[0]]
    seam_rib = cu.create_strap_along_points(
        f"Shirt_Raglan_Seam_{tag}", seam_loop_pts, seam_loop_nrms,
        width=0.0036, thickness=0.0012, bevel_segments=1, col=col,
    )
    seam_rib.data.materials.append(mats["ripstop_seam"])
    cu.unwrap_and_normalize_uv(seam_rib, target_texel_density=1.0)
    cu.apply_smooth_by_angle(seam_rib, angle_deg=45.0, weighted_normal=False)

    # Crisp, Flattened, Creased Double-Folded Ripstop Cuff (replaces twin plump donuts!)
    # Exact X span preserved: |X|=[0.552..0.594] (4.2 cm). Asymmetric inner under-fold + overlapping outer cuff band.
    cuff_rings: list[list[Vector]] = []
    cuff_cols: list[list[tuple[float, float, float, float]]] = []
    cuff_v: list[float] = []
    phase_c = 0.25 if side > 0 else 1.85

    # (u_along [0=proximal..1=distal], r_base_over_forearm, ao_mult, ridge_01)
    profile = [
        # Inner sleeve-junction return tucked cleanly under proximal fold
        (0.015, 0.0036, 0.56, 0.00),
        (0.000, 0.0058, 0.68, 0.08),
        # Proximal folded edge (crisp flat-beveled ripstop fold, NOT round torus!)
        (0.018, 0.0088, 0.86, 0.50),
        (0.045, 0.0102, 0.96, 0.72),
        (0.110, 0.0104, 1.00, 0.30),
        (0.240, 0.0103, 1.00, 0.20),
        (0.365, 0.0099, 0.98, 0.26),
        (0.425, 0.0095, 0.88, 0.56),
        # Sharp recessed fold tuck valley between first and second folded layer
        (0.448, 0.0068, 0.52, 0.00),
        (0.468, 0.0060, 0.46, 0.00),
        (0.486, 0.0070, 0.56, 0.08),
        # Distal overlapping outer fold (flatter, slightly trimmer, crisp turned-under hem!)
        (0.515, 0.0088, 0.90, 0.68),
        (0.565, 0.0094, 1.00, 0.40),
        (0.680, 0.0092, 1.00, 0.22),
        (0.810, 0.0089, 1.00, 0.24),
        (0.925, 0.0086, 0.98, 0.60),
        (0.975, 0.0081, 0.90, 0.76),
        # Crisp dropped turned-under distal lip flush onto bare forearm
        (0.998, 0.0062, 0.68, 0.28),
        (0.996, 0.0038, 0.54, 0.00),
        (0.965, 0.0024, 0.48, 0.00),
        # Inner lining return facing forearm skin
        (0.820, 0.0020, 0.50, 0.00),
        (0.600, 0.0018, 0.52, 0.00),
        (0.360, 0.0018, 0.52, 0.00),
        (0.140, 0.0024, 0.52, 0.00),
        (0.040, 0.0030, 0.54, 0.00),
    ]
    for k, (ua, r_bulge, p_ao, p_ridge) in enumerate(profile):
        ring_c: list[Vector] = []
        col_c: list[tuple[float, float, float, float]] = []
        is_outer_face = (r_bulge >= 0.0064)
        # Smooth edge damping so proximal/distal folded hems read crisp & straight (no torn scalloping!)
        edge_calm = _smoothstep(0.00, 0.09, ua) * _smoothstep(1.00, 0.90, ua)
        for i, th in enumerate(thetas):
            skew = (0.0014 * math.sin(th + phase_c) + 0.0006 * math.cos(th * 2.0 - phase_c)) * (0.25 + 0.75 * math.sin(ua * math.pi))
            x = max(CUFF_X_START, min(CUFF_X_END, CUFF_X_START + (CUFF_X_END - CUFF_X_START) * ua + skew))
            cy_x, cz_x = get_axis(x)
            rb = _sample_arm_radius(bvh, side, x, cy_x, cz_x, th)
            if is_outer_face:
                p_cr1 = th * 4.0 + ua * 3.4 + phase_c
                p_cr2 = th * 7.0 - ua * 5.2 - phase_c * 0.7
                cr1 = _nyco_pinch_arm(p_cr1, 0.62)
                cr2 = math.sin(p_cr2)
                crinkle = (0.00058 * cr1 + 0.00030 * cr2) * (0.35 + 0.65 * edge_calm)
                under_c = 0.0010 * max(0.0, -math.sin(th))
                cr_tr = max(0.0, -cr1) * 0.45 * (0.4 + 0.6 * edge_calm)
                cr_hi = max(0.0, cr1) * 0.45
            else:
                crinkle = 0.00012 * math.sin(th * 4.0 + phase_c)
                under_c = 0.0
                cr_tr = 0.0
                cr_hi = 0.0
            d = _arm_dir_yz(th)
            ring_c.append(Vector((side * x, cy_x, cz_x)) + d * (rb + r_bulge + crinkle + under_c))

            m_g = 0.5 + 0.5 * math.sin(th * 6.0 + ua * 15.0 + phase_c)
            dust_c = max(0.0, min(0.75, (0.20 + 0.28 * p_ridge + 0.14 * cr_hi) * (0.65 + 0.35 * m_g)))
            ao_c = max(0.42, min(1.02, p_ao - 0.12 * cr_tr))
            ridge_c = max(0.0, min(0.85, p_ridge * (0.65 + 0.35 * m_g) + 0.18 * cr_hi))
            col_c.append((dust_c, ao_c, ridge_c, 1.0))
        cuff_rings.append(ring_c)
        cuff_cols.append(col_c)
        cuff_v.append(k / len(profile) * 0.45)
    cuff_rings.append(list(cuff_rings[0]))
    cuff_cols.append(list(cuff_cols[0]))
    cuff_v.append(0.45)

    cuff = _build_closed_uv_shell(
        f"Shirt_Cuff_Roll_{tag}", cuff_rings, u_vals, cuff_v, mats["cuff_lining"], col,
        cap_start=False, cap_end=False, smooth_angle_deg=42.0,
        attr_name="cuff_wear", ring_colors=cuff_cols,
    )
    cu.sanitize_mesh(cuff, merge_dist=1e-4, apply_scale=True, remove_unused_materials=True)

    return [sleeve, seam_rib, cuff], sleeve_bvh


# ---------------------------------------------------------------------------
# 5. Angled Crye G3 Upper-Sleeve Pockets, Velcro Panels & LEFT Fireteam Zero Patch
# ---------------------------------------------------------------------------

def _build_conformed_panel(
    name: str,
    target_bvh: BVHTree,
    side: float,
    x0: float,
    x1: float,
    th_center: float,
    half_th: float,
    skew_th_per_m: float,
    thick: float,
    base_off: float,
    nx: int,
    nt: int,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    dome: float = 0.0,
    shape_fn=None,
    uv_mode: str = "meter",
    flip_u_for_left: bool = False,
) -> bpy.types.Object:
    """Conform a closed beveled 3D curved fabric/patch slab flush onto the curved sleeve BVH surface."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def sample_pt(u: float, v: float) -> tuple[Vector, Vector]:
        # u in [-1, 1] along X (shoulder->elbow), v in [-1, 1] across circumference (front->back)
        if shape_fn is not None:
            u_s, v_s = shape_fn(u, v)
        else:
            u_s, v_s = u, v
        x = x0 + (x1 - x0) * (u_s * 0.5 + 0.5)
        th = th_center + v_s * half_th + (x - 0.5 * (x0 + x1)) * skew_th_per_m
        d = _arm_dir_yz(th)
        # Raycast onto actual sleeve outer surface!
        origin = Vector((side * x, 0.007, 1.519)) + d * 0.16
        loc, nrm, _idx, _dist = target_bvh.ray_cast(origin, -d, 0.15)
        if loc is None:
            loc = Vector((side * x, 0.007, 1.519)) + d * 0.062
            nrm = d
        else:
            nrm = nrm.normalized() if nrm.dot(d) > 0.2 else d
        return loc, nrm

    top_g = []
    bot_g = []
    for j in range(nt):
        v = -1.0 + 2.0 * j / (nt - 1)
        row_t, row_b = [], []
        for i in range(nx):
            u = -1.0 + 2.0 * i / (nx - 1)
            loc, nrm = sample_pt(u, v)
            # Soft rounded edge tuck & subtle pillow dome
            edge_r = max(abs(u), abs(v))
            pillow = dome * (1.0 - u * u * 0.72) * (1.0 - v * v * 0.72)
            t_cur = thick * (0.72 + 0.28 * (1.0 - edge_r ** 3)) + pillow
            row_b.append(bm.verts.new(loc + nrm * base_off))
            row_t.append(bm.verts.new(loc + nrm * (base_off + t_cur)))
        top_g.append(row_t)
        bot_g.append(row_b)

    def map_uv(i: int, j: int) -> tuple[float, float]:
        uu = i / (nx - 1)
        vv = j / (nt - 1)
        if uv_mode == "patch":
            # Map upright for left_profile.jpg!
            # In T-pose on LEFT (+X) arm: u=0 (shoulder, -X) -> patch TOP (V=1)! u=1 (elbow, +X) -> patch BOT (V=0)!
            # v=-1 (front -Y, viewer LEFT in left_profile.jpg!) -> patch U=0! v=+1 (back +Y) -> patch U=1!
            return (vv if flip_u_for_left else 1.0 - vv, 1.0 - uu)
        return (uu * 0.35, vv * 0.35)

    for j in range(nt - 1):
        for i in range(nx - 1):
            ft = bm.faces.new((top_g[j][i], top_g[j][i + 1], top_g[j + 1][i + 1], top_g[j + 1][i]))
            for lp, uv in zip(ft.loops, (map_uv(i, j), map_uv(i + 1, j), map_uv(i + 1, j + 1), map_uv(i, j + 1))):
                lp[uv_layer].uv = uv
            fb = bm.faces.new((bot_g[j][i + 1], bot_g[j][i], bot_g[j + 1][i], bot_g[j + 1][i + 1]))
            for lp, uv in zip(fb.loops, (map_uv(i + 1, j), map_uv(i, j), map_uv(i, j + 1), map_uv(i + 1, j + 1))):
                lp[uv_layer].uv = uv

    # Side walls (closed manifold!)
    for i in range(nx - 1):
        f0 = bm.faces.new((bot_g[0][i], bot_g[0][i + 1], top_g[0][i + 1], top_g[0][i]))
        f1 = bm.faces.new((bot_g[-1][i + 1], bot_g[-1][i], top_g[-1][i], top_g[-1][i + 1]))
        for f in (f0, f1):
            for lp in f.loops:
                lp[uv_layer].uv = (0.04, 0.04)
    for j in range(nt - 1):
        f0 = bm.faces.new((bot_g[j + 1][0], bot_g[j][0], top_g[j][0], top_g[j + 1][0]))
        f1 = bm.faces.new((bot_g[j][-1], bot_g[j + 1][-1], top_g[j + 1][-1], top_g[j][-1]))
        for f in (f0, f1):
            for lp in f.loops:
                lp[uv_layer].uv = (0.04, 0.04)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = min(0.0014, thick * 0.28)
    bev.segments = 2
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(52.0)
    cu._activate_single(obj)
    bpy.ops.object.modifier_apply(modifier="Bevel")
    cu.apply_smooth_by_angle(obj, angle_deg=44.0, weighted_normal=False)
    return obj


def _shield_shape_fn(u: float, v: float) -> tuple[float, float]:
    """Deform square [-1,1]^2 smoothly into tactical shield contour matching gen_patch_art.py!

    u=-1 is TOP (shoulder side), u=+1 is BOTTOM point (elbow side).
    """
    t = u * 0.5 + 0.5  # 0 top -> 1 bottom
    # Narrow cleanly toward the bottom tip (t > 0.55) matching patch_zero_albedo.png!
    width_scale = 1.0
    if t > 0.52:
        k = (t - 0.52) / 0.48
        width_scale = max(0.08, 1.0 - 0.90 * (k ** 1.35))
    elif t < 0.12:
        width_scale = 0.88 + 0.12 * (t / 0.12)
    return u, v * width_scale


def build_sleeve_pocket_and_patch(sleeve_bvh: BVHTree, side: float, mats: dict, col: bpy.types.Collection) -> list[bpy.types.Object]:
    tag = "L" if side > 0 else "R"
    objs: list[bpy.types.Object] = []
    # Note: on LEFT (+X) arm, front (-Y) is theta < pi/2; on RIGHT (-X) arm, front (-Y) is also theta < pi/2!
    # Forward tilt (elbow swings slightly back/front): skew ~ -2.2 rad/m
    skew = -1.6
    half_th = 0.72  # ~4.8 cm half-arc on ~6.6 cm upper arm radius -> ~9.5 cm wide pocket

    # 1. Pocket bag (beveled raised ripstop panel)
    bag = _build_conformed_panel(
        f"Shirt_Pocket_Bag_{tag}", sleeve_bvh, side,
        POCKET_X_START, POCKET_X_END, POCKET_THETA_CENTER, half_th, skew,
        thick=0.0072, base_off=-0.0010, nx=14, nt=12, mat=mats["ripstop_plain"], col=col, dome=0.0022,
    )
    objs.append(bag)
    bag_bvh = cu.build_bvh_from_object(bag, evaluated=False)

    # 2. Angled top pocket flap (shoulder edge, overhanging pocket bag cleanly!)
    flap = _build_conformed_panel(
        f"Shirt_Pocket_Flap_{tag}", bag_bvh, side,
        POCKET_X_START - 0.003, POCKET_X_START + 0.032, POCKET_THETA_CENTER, half_th + 0.04, skew,
        thick=0.0032, base_off=-0.0006, nx=8, nt=12, mat=mats["ripstop_plain"], col=col, dome=0.0010,
    )
    objs.append(flap)
    flap_bvh = cu.build_bvh_from_object(flap, evaluated=False)

    # 3. Upper horizontal matte charcoal loop Velcro bar (Crye G3 top Velcro strip visible in left_profile.jpg!)
    v_top = _build_conformed_panel(
        f"Shirt_Pocket_VelcroTop_{tag}", flap_bvh, side,
        POCKET_X_START + 0.004, POCKET_X_START + 0.027, POCKET_THETA_CENTER, half_th * 0.80, skew,
        thick=0.0018, base_off=-0.0003, nx=6, nt=10, mat=mats["velcro"], col=col,
    )
    objs.append(v_top)

    # 4. Main lower matte charcoal loop Velcro panel (bare on RIGHT -X, hosts morale patch on LEFT +X!)
    v_main = _build_conformed_panel(
        f"Shirt_Pocket_VelcroMain_{tag}", bag_bvh, side,
        POCKET_X_START + 0.042, POCKET_X_END - 0.006, POCKET_THETA_CENTER, half_th * 0.80, skew,
        thick=0.0019, base_off=-0.0003, nx=10, nt=10, mat=mats["velcro"], col=col,
    )
    objs.append(v_main)

    # 5. Subtle vertical zip piping welt along front angled pocket edge (-Y side!)
    th_zip = POCKET_THETA_CENTER - half_th - 0.02
    z_pts, z_nrms = [], []
    for k in range(10):
        x = POCKET_X_START + (POCKET_X_END - POCKET_X_START) * (k / 9.0)
        th = th_zip + (x - 0.5 * (POCKET_X_START + POCKET_X_END)) * skew
        d = _arm_dir_yz(th)
        loc, nrm, _idx, _dist = sleeve_bvh.ray_cast(Vector((side * x, 0.007, 1.519)) + d * 0.16, -d, 0.15)
        if loc is not None:
            z_pts.append(loc + d * 0.0018)
            z_nrms.append(d)
    if len(z_pts) >= 2:
        zip_w = cu.create_tube_along_points(f"Shirt_Pocket_ZipPiping_{tag}", z_pts, radius=0.0020, sides=8, col=col)
        zip_w.data.materials.append(mats["zip_tape"])
        cu.unwrap_and_normalize_uv(zip_w, target_texel_density=1.0)
        cu.apply_smooth_by_angle(zip_w, angle_deg=45.0, weighted_normal=False)
        objs.append(zip_w)

    # 6. CRITICAL ASYMMETRY — Fireteam Zero tactical shield morale patch on LEFT (+X) ONLY!
    if side > 0:
        vmain_bvh = cu.build_bvh_from_object(v_main, evaluated=False)
        patch = _build_conformed_panel(
            "Patch_FireteamZero_L", vmain_bvh, side,
            POCKET_X_START + 0.048, POCKET_X_END - 0.011, POCKET_THETA_CENTER, half_th * 0.68, skew,
            thick=0.0028, base_off=-0.0003, nx=14, nt=12,
            mat=mats["patch_zero"], col=col, dome=0.0012,
            shape_fn=_shield_shape_fn, uv_mode="patch", flip_u_for_left=True,
        )
        objs.append(patch)

    return objs


# ---------------------------------------------------------------------------
# 6. Anatomical Bare Forearms (BOTH) + 3D Spiral Bloodied Gauze Bandage (LEFT +X ONLY!)
# ---------------------------------------------------------------------------

def build_forearm_and_bandage(bvh: BVHTree, side: float, mats: dict, col: bpy.types.Collection) -> tuple[list[bpy.types.Object], dict]:
    tag = "L" if side > 0 else "R"
    objs: list[bpy.types.Object] = []
    n_theta = 40
    n_x = 30
    thetas = [2.0 * math.pi * i / n_theta for i in range(n_theta)]

    sample_xs = [FOREARM_X_START - 0.01 + (FOREARM_X_END + 0.01 - (FOREARM_X_START - 0.01)) * k / 32.0 for k in range(33)]
    axis_map = _sample_arm_axis(bvh, side, sample_xs)

    def get_axis(x: float) -> tuple[float, float]:
        if x <= sample_xs[0]:
            return axis_map[sample_xs[0]]
        if x >= sample_xs[-1]:
            return axis_map[sample_xs[-1]]
        for k in range(len(sample_xs) - 1):
            x0, x1 = sample_xs[k], sample_xs[k + 1]
            if x0 <= x <= x1:
                t = (x - x0) / (x1 - x0)
                c0, c1 = axis_map[x0], axis_map[x1]
                return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t)
        return (0.007, 1.521)

    rings: list[list[Vector]] = []
    v_vals: list[float] = []
    for j in range(n_x):
        xn = j / (n_x - 1)
        x = FOREARM_X_START + (FOREARM_X_END - FOREARM_X_START) * xn
        cy, cz = get_axis(x)
        ring: list[Vector] = []
        for i, th in enumerate(thetas):
            rb = _sample_arm_radius(bvh, side, x, cy, cz, th)
            # Subtle muscular definition: brachioradialis fullness near cuff, ulnar styloid knob near wrist, faint veins
            muscle = 0.0018 * (1.0 - _smoothstep(0.0, 0.55, xn)) * max(0.0, math.sin(th - 0.4))
            styloid = 0.0016 * math.exp(-((xn - 0.87) / 0.08) ** 2) * math.exp(-(_ang_diff(th, math.pi * 0.65) / 0.45) ** 2)
            vein = 0.00055 * (
                math.exp(-(_ang_diff(th, 1.38 + 0.14 * math.sin(xn * 6.0)) / 0.08) ** 2)
                + 0.7 * math.exp(-(_ang_diff(th, 4.55 - 0.12 * math.cos(xn * 5.0)) / 0.09) ** 2)
            )
            # Tuck cleanly inside glove cuff beyond X=0.748
            glove_tuck = -0.0018 * _smoothstep(0.744, 0.764, x)
            d = _arm_dir_yz(th)
            ring.append(Vector((side * x, cy, cz)) + d * (rb + 0.0004 + muscle + styloid + vein + glove_tuck))
        rings.append(ring)
        v_vals.append(xn)

    # Smooth slightly to eliminate ray noise from hm08 low-res forearm facets
    for j in range(n_x):
        r_cur = rings[j]
        rings[j] = [
            r_cur[(i - 1) % n_theta] * 0.20 + r_cur[i] * 0.60 + r_cur[(i + 1) % n_theta] * 0.20
            for i in range(n_theta)
        ]

    u_vals = [i / n_theta for i in range(n_theta + 1)]
    forearm = _build_closed_uv_shell(
        f"Forearm_Bare_{tag}", rings, u_vals, v_vals, mats["skin"], col,
        cap_start=True, cap_end=True, smooth_angle_deg=None,
    )
    objs.append(forearm)

    info = {
        "forearm_x_span_m": [round(side * FOREARM_X_START, 4), round(side * FOREARM_X_END, 4)],
        "exposed_skin_x_span_m": [round(side * CUFF_X_END, 4), round(side * (BANDAGE_X_START if side > 0 else 0.746), 4)],
    }

    # CRITICAL ASYMMETRY: 3D spiral-layered bloodied medical gauze bandage on LEFT (+X) ONLY!
    if side > 0:
        f_bvh = cu.build_bvh_from_object(forearm, evaluated=False)
        bandage = _build_spiral_bandage(f_bvh, get_axis, mats["gauze"], col)
        objs.append(bandage)
        info["bandage_x_span_m"] = [BANDAGE_X_START, BANDAGE_X_END]
        info["bandage_turns"] = BANDAGE_TURNS
        info["bare_gap_between_cuff_and_bandage_cm"] = round((BANDAGE_X_START - CUFF_X_END) * 100.0, 2)

    return objs, info


def _build_spiral_bandage(forearm_bvh: BVHTree, get_axis, mat: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    """Build real 3D solid closed-manifold helical overlapping cotton gauze ribbon on LEFT (+X) forearm."""
    steps_per_turn = 36
    total_steps = int(BANDAGE_TURNS * steps_per_turn) + 1
    # 6 cross-section vertices per ribbon station (front-edge chamfer, outer mid, back-edge chamfer, inner back, inner mid, inner front)
    hw = BANDAGE_WIDTH * 0.5
    ht = BANDAGE_THICK * 0.5

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    prof_rings: list[list[bmesh.types.BMVert]] = []
    prof_uvs: list[list[tuple[float, float]]] = []

    span = BANDAGE_X_END - BANDAGE_X_START
    # Pitch advances slightly more than half strip width -> ~52% authentic medical shingle overlap!
    for s in range(total_steps):
        t = s / (total_steps - 1)  # 0 (proximal x=0.630) -> 1 (distal wrist x=0.748)
        th = t * BANDAGE_TURNS * 2.0 * math.pi
        # Organic looseness wobble so turns look hand-wrapped, NOT CNC-threaded!
        pitch_wob = 0.0022 * math.sin(th * 0.63 + 0.4) + 0.0011 * math.cos(th * 1.42)
        x_center = BANDAGE_X_START + hw * 0.72 + (span - hw * 1.44) * t + pitch_wob
        x_center = max(BANDAGE_X_START + 0.002, min(BANDAGE_X_END - 0.002, x_center))

        # Slight progressive radial climb as overlapping turns shingle outward (+1.0..2.8 mm)
        looseness = 0.00055 * math.sin(th * 1.15 - 0.8) + 0.00045 * math.cos(th * 2.3 + 0.5)
        cy, cz = get_axis(x_center)
        d = _arm_dir_yz(th)

        # Sample forearm BVH surface
        loc, nrm, _idx, _dist = forearm_bvh.ray_cast(Vector((x_center, cy, cz)) + d * 0.14, -d, 0.13)
        if loc is None:
            r_arm = 0.029
        else:
            r_arm = (loc - Vector((x_center, cy, cz))).dot(d)

        # Slight edge fray tilt & shingle overlap: distal edge rides slightly OUTSIDE proximal edge of previous turn!
        w_eff = hw * (0.94 + 0.08 * math.sin(th * 0.85))
        ring_v = []
        ring_uv = []
        # Cross-section offsets: (dx_along_arm, r_offset_from_arm_skin)
        # Shingle ramp tilts proximal edge slightly down (+0.4 mm) and distal edge slightly proud (+1.55 mm)
        base_r = r_arm + 0.0009 + looseness + 0.0012 * math.sin(t * math.pi)
        cs = [
            (-w_eff, base_r + 0.0002),
            (-w_eff * 0.86, base_r + ht * 1.05),
            (0.0, base_r + ht * 1.45),
            (w_eff * 0.86, base_r + ht * 1.95),
            (w_eff, base_r + 0.0010),
            (w_eff * 0.85, base_r - 0.0001),
            (-w_eff * 0.85, base_r - 0.0003),
        ]
        # Note subtle bunch near proximal edge
        if s < 14:
            ramp_in = s / 14.0
            cs = [(dx, base_r + (rr - base_r) * (0.5 + 0.5 * ramp_in)) for dx, rr in cs]
        elif s > total_steps - 15:
            ramp_out = (total_steps - 1 - s) / 14.0
            cs = [(dx, base_r + (rr - base_r) * (0.5 + 0.5 * ramp_out)) for dx, rr in cs]

        for dx, rr in cs:
            xp = max(BANDAGE_X_START, min(BANDAGE_X_END, x_center + dx))
            ring_v.append(bm.verts.new(Vector((xp, cy, cz)) + d * rr))
            # Coherent wrap-space UVs so dried crimson bloodstains bleed across adjacent overlapping turns!
            # Avoid seam jump per face by tracking continuous wrapped u = (th / 2pi)
            uu = th / (2.0 * math.pi)
            vv = (xp - BANDAGE_X_START) / span
            ring_uv.append((uu, max(0.0, min(1.0, vv))))
        prof_rings.append(ring_v)
        prof_uvs.append(ring_uv)

    np_cs = len(prof_rings[0])
    for s in range(total_steps - 1):
        for k in range(np_cs):
            nk = (k + 1) % np_cs
            f = bm.faces.new((prof_rings[s][k], prof_rings[s][nk], prof_rings[s + 1][nk], prof_rings[s + 1][k]))
            uvs = (prof_uvs[s][k], prof_uvs[s][nk], prof_uvs[s + 1][nk], prof_uvs[s + 1][k])
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv

    # Close ribbon start & end caps (0 non-manifold edges!)
    f_start = bm.faces.new(list(reversed(prof_rings[0])))
    for lp, uv in zip(f_start.loops, reversed(prof_uvs[0])):
        lp[uv_layer].uv = uv
    f_end = bm.faces.new(prof_rings[-1])
    for lp, uv in zip(f_end.loops, prof_uvs[-1]):
        lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Bandage_Gauze_L")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Bandage_Gauze_L", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=55.0, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 7. Main Assembly, Hygiene Audit & Metadata Export
# ---------------------------------------------------------------------------

def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection("PART_COMBAT_SHIRT_ARMS")

    print("[build_combat_shirt_arms] Loading base_body BVH (read-only)...")
    bvh, _bb_meta = _load_base_body_bvh()
    mats = create_materials()

    all_objs: list[bpy.types.Object] = []
    torso = build_knit_torso(bvh, mats, col)
    all_objs.append(torso)
    all_objs.extend(build_mandarin_collar_and_zipper(bvh, mats, col))

    forearm_info = {}
    for side in (1.0, -1.0):
        tag = "L" if side > 0 else "R"
        s_objs, s_bvh = build_sleeve_and_cuff(bvh, side, mats, col)
        all_objs.extend(s_objs)
        all_objs.extend(build_sleeve_pocket_and_patch(s_bvh, side, mats, col))
        f_objs, f_info = build_forearm_and_bandage(bvh, side, mats, col)
        all_objs.extend(f_objs)
        forearm_info[tag] = f_info

    # Hygiene audit on every mesh object (0 loose, 0 zero-area, scale=(1,1,1), 0 unused mats)
    stats = {}
    total_verts = 0
    total_polys = 0
    for o in all_objs:
        # Triangulate any strap/cap n-gons (>4 verts) cleanly to 0 n-gons
        bm_t = bmesh.new()
        bm_t.from_mesh(o.data)
        big = [f for f in bm_t.faces if len(f.verts) > 4]
        if big:
            bmesh.ops.triangulate(bm_t, faces=big)
            bm_t.to_mesh(o.data)
            o.data.update()
        bm_t.free()
        st = cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True, purge_orphans=False)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        bm.free()
        st["non_manifold_edges"] = nm
        st["ngons_gt4"] = ngons
        stats[o.name] = st
        total_verts += st["verts"]
        total_polys += st["polys"]
        print(f"  [hygiene] {o.name:28s} verts={st['verts']:5d} polys={st['polys']:5d} nm={nm} ngons={ngons} unused_rm={st['unused_slots_removed']}")

    # Purge unused orphan datablocks cleanly
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    # Save .blend
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[build_combat_shirt_arms] Saved {OUT_BLEND} ({len(all_objs)} meshes, {total_verts} verts, {total_polys} polys)")

    meta_out = {
        "part": "03_combat_shirt_arms",
        "collection": "PART_COMBAT_SHIRT_ARMS",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "torso_z_span_m": [TORSO_Z_MIN, TORSO_Z_MAX_BACK],
        "collar_z_span_m": {
            "front_v_apex": TORSO_Z_V_APEX,
            "back_bot": COLLAR_Z_BOT_BACK,
            "back_top": COLLAR_Z_TOP_BACK,
            "side_top": COLLAR_Z_TOP_SIDE,
        },
        "sleeve_x_span_m": {
            "left": [0.095, SLEEVE_END_X],
            "right": [-SLEEVE_END_X, -0.095],
        },
        "cuff_roll_x_span_m": {
            "left": [CUFF_X_START, CUFF_X_END],
            "right": [-CUFF_X_END, -CUFF_X_START],
            "width_cm": round((CUFF_X_END - CUFF_X_START) * 100.0, 2),
        },
        "asymmetry": {
            "left_pos_x": {
                "fireteam_zero_patch": "Patch_FireteamZero_L",
                "bloodied_gauze_bandage": "Bandage_Gauze_L",
                "bandage_x_span_m": [BANDAGE_X_START, BANDAGE_X_END],
                "bare_gap_cuff_to_bandage_cm": round((BANDAGE_X_START - CUFF_X_END) * 100.0, 2),
            },
            "right_neg_x": {
                "fireteam_zero_patch": None,
                "bloodied_gauze_bandage": None,
                "bare_forearm_only": True,
            },
        },
        "forearms": forearm_info,
        "totals": {"objects": len(all_objs), "verts": total_verts, "polys": total_polys},
        "mesh_stats": stats,
    }
    OUT_META.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[build_combat_shirt_arms] Wrote {OUT_META}")


if __name__ == "__main__":
    main()
