"""Build Clara Reyes Wave 2A: PART_SCRUBS_LABCOAT_ARMS.

Includes:
  - Weathered teal V-neck surgical scrubs (Scrubs_Torso + Scrubs_Collar_Trim)
  - Blood-stained frayed open-front white lab coat with rear vent split,
    notched lapel collar, ragged bottom hem, 2 sagging hip patch pockets,
    RIGHT (-X) pocket pen ONLY, 4 placket buttons
  - Relaxed gravity-folded 3/4 white sleeves + crisp FLATTENED double-folded cuffs
    (Marcus Wave 4 #75 profile — zero plump donut rings)
  - Yellow 'REYES' identification armband on RIGHT (-X) upper sleeve ONLY (#98)
  - Symmetric bare forearms (|X| = 0.504..0.695 m) with RIGHT (-X) dark-inked
    forearm tattoos ONLY and LEFT (+X) lightly-weathered bare skin ONLY (#98)
  - Modeled matte-black tactical wristwatch on LEFT (+X) wrist ONLY (#98)

Run:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python build_scrubs_labcoat_arms.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_SCRUBS_LABCOAT_ARMS"
OUT_BLEND = PART_DIR / "scrubs_labcoat_arms.blend"
OUT_META = PART_DIR / "metadata.json"

# Canonical symmetric spans (verified against 00_base_body/base_body.blend)
SLEEVE_START_X = 0.105
SLEEVE_END_X = 0.494
CUFF_X_START = 0.484
CUFF_X_END = 0.526
ARMBAND_X_START = 0.272
ARMBAND_X_END = 0.338
FOREARM_X_START = 0.504
FOREARM_X_END = 0.695
WATCH_X_CENTER = 0.649
WATCH_STRAP_WIDTH = 0.021


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smoothstep(e0: float, e1: float, x: float) -> float:
    if e0 == e1:
        return 0.0 if x < e0 else 1.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _ang_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return d


def _pinch_wave(phase: float, sharp: float = 0.58) -> float:
    """Realistic fabric fold wave: broader rounded crests, pinched sharp troughs."""
    s = math.sin(phase)
    return s - sharp * 0.24 * (1.0 - math.cos(2.0 * phase)) * 0.5


def _arm_dir_yz(theta: float) -> Vector:
    """theta=0 -> +Y (back), pi/2 -> +Z (top/outer-when-lowered), pi -> -Y (front), 3pi/2 -> -Z (under)."""
    return Vector((0.0, math.cos(theta), math.sin(theta)))


def _torso_dir_xy(phi: float) -> Vector:
    """phi=0 -> +Y (back), pi/2 -> +X (LEFT), pi -> -Y (front), 3pi/2 -> -X (RIGHT)."""
    return Vector((math.sin(phi), math.cos(phi), 0.0))


def _load_img(name: str, non_color: bool = False) -> bpy.types.Image:
    p = TEX_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing texture {p}; run gen_graphic_art.py + generate_textures.py first")
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    return img


def _make_tex_mat(
    name: str,
    albedo: str,
    normal: str,
    roughness: str,
    normal_strength: float = 0.85,
    sss_weight: float = 0.0,
    sss_scale: float = 0.010,
    coat_weight: float = 0.0,
    coat_rough: float = 0.42,
    spec_ior: float = 0.34,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_img(albedo, non_color=False)
    t_alb.location = (-560, 260)
    nt.links.new(tc.outputs["UV"], t_alb.inputs["Vector"])
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_img(roughness, non_color=True)
    t_rgh.location = (-560, -20)
    nt.links.new(tc.outputs["UV"], t_rgh.inputs["Vector"])
    # Safety clamp so roughness never dips below 0.045
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-250, -20)
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.048
    mr.inputs["To Max"].default_value = 0.99
    nt.links.new(t_rgh.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_img(normal, non_color=True)
    t_nrm.location = (-560, -320)
    nt.links.new(tc.outputs["UV"], t_nrm.inputs["Vector"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-250, -320)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_rough)
    if sss_weight > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_weight
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    return cu.enforce_pbr_invariants(mat)


def create_materials(bp: dict) -> dict[str, bpy.types.Material]:
    mats = {
        "scrubs": _make_tex_mat(
            "Mat_Clara_Scrubs_Teal",
            "scrubs_teal_albedo.png", "scrubs_teal_normal.png", "scrubs_teal_roughness.png",
            normal_strength=0.90, spec_ior=0.30,
        ),
        "coat_body": _make_tex_mat(
            "Mat_Clara_LabCoat_Body",
            "labcoat_body_albedo.png", "labcoat_body_normal.png", "labcoat_body_roughness.png",
            normal_strength=0.95, spec_ior=0.32,
        ),
        "coat_pocket": _make_tex_mat(
            "Mat_Clara_LabCoat_Pocket",
            "labcoat_pocket_albedo.png", "labcoat_pocket_normal.png", "labcoat_pocket_roughness.png",
            normal_strength=0.90, spec_ior=0.32,
        ),
        "coat_sleeve": _make_tex_mat(
            "Mat_Clara_LabCoat_Sleeve",
            "labcoat_sleeve_albedo.png", "labcoat_sleeve_normal.png", "labcoat_sleeve_roughness.png",
            normal_strength=0.90, spec_ior=0.32,
        ),
        "coat_cuff": _make_tex_mat(
            "Mat_Clara_LabCoat_Cuff",
            "labcoat_cuff_albedo.png", "labcoat_cuff_normal.png", "labcoat_cuff_roughness.png",
            normal_strength=0.95, spec_ior=0.32,
        ),
        "armband": _make_tex_mat(
            "Mat_Clara_Armband_REYES",
            "armband_yellow_albedo.png", "armband_yellow_normal.png", "armband_yellow_roughness.png",
            normal_strength=0.95, spec_ior=0.34,
        ),
        "skin_tattoo_r": _make_tex_mat(
            "Mat_Clara_Forearm_Tattoo_R",
            "forearm_tattoo_right_albedo.png", "forearm_tattoo_right_normal.png", "forearm_tattoo_right_roughness.png",
            normal_strength=0.75, sss_weight=0.22, sss_scale=0.010, coat_weight=0.04, coat_rough=0.40, spec_ior=0.44,
        ),
        "skin_bare_l": _make_tex_mat(
            "Mat_Clara_Forearm_Skin_L",
            "forearm_skin_left_albedo.png", "forearm_skin_left_normal.png", "forearm_skin_left_roughness.png",
            normal_strength=0.75, sss_weight=0.22, sss_scale=0.010, coat_weight=0.04, coat_rough=0.40, spec_ior=0.44,
        ),
        "watch_black": cu.build_polymer_material(
            "Mat_Clara_Watch_Black",
            cu.get_swatch(bp, "watch_black")["linear_rgb"],
            roughness=0.42, metallic=0.10, coat=0.10, bump_strength=0.08,
        ),
        "watch_metal": cu.build_gunmetal_material(
            "Mat_Clara_Watch_Metal",
            (0.22, 0.23, 0.24), roughness=0.28, metallic=0.86,
        ),
        "pen_black": cu.build_polymer_material(
            "Mat_Clara_Pen_Black",
            (0.025, 0.026, 0.028), roughness=0.36, metallic=0.06, coat=0.14, bump_strength=0.04,
        ),
        "pen_silver": cu.build_gunmetal_material(
            "Mat_Clara_Pen_Silver",
            (0.68, 0.70, 0.72), roughness=0.24, metallic=0.92,
        ),
        "button_bone": cu.build_polymer_material(
            "Mat_Clara_Button_Matte",
            (0.56, 0.54, 0.49), roughness=0.52, metallic=0.0, coat=0.05, bump_strength=0.05,
        ),
    }

    # Clear glTF-native watch crystal (Alpha=0.12, Coat=1.0, Roughness=0.055, Transmission=0.0)
    # Prevents dark refractive absorption so dial ticks & 3D hands stay crisp!
    gmat, _gnt, gbsdf, _ = cu._new_material("Mat_Clara_Watch_Glass")
    gbsdf.inputs["Base Color"].default_value = (0.04, 0.05, 0.06, 1.0)
    gbsdf.inputs["Alpha"].default_value = 0.12
    gbsdf.inputs["Roughness"].default_value = 0.055
    gbsdf.inputs["Metallic"].default_value = 0.0
    gbsdf.inputs["Specular IOR Level"].default_value = 0.90
    gbsdf.inputs["Coat Weight"].default_value = 1.0
    gbsdf.inputs["Coat Roughness"].default_value = 0.050
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gmat.surface_render_method = "BLENDED"
    mats["watch_glass"] = cu.enforce_pbr_invariants(gmat)

    # Watch dial material (albedo + roughness, no normal map needed)
    wmat, wnt, wbsdf, _ = cu._new_material("Mat_Clara_Watch_Dial")
    tc = wnt.nodes.new("ShaderNodeTexCoord")
    t_wa = wnt.nodes.new("ShaderNodeTexImage")
    t_wa.image = _load_img("watch_dial_albedo.png", non_color=False)
    t_wr = wnt.nodes.new("ShaderNodeTexImage")
    t_wr.image = _load_img("watch_dial_roughness.png", non_color=True)
    wnt.links.new(tc.outputs["UV"], t_wa.inputs["Vector"])
    wnt.links.new(tc.outputs["UV"], t_wr.inputs["Vector"])
    wnt.links.new(t_wa.outputs["Color"], wbsdf.inputs["Base Color"])
    mr = wnt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.16
    mr.inputs["To Max"].default_value = 0.65
    wnt.links.new(t_wr.outputs["Color"], mr.inputs["Value"])
    wnt.links.new(mr.outputs["Result"], wbsdf.inputs["Roughness"])
    wbsdf.inputs["Metallic"].default_value = 0.18
    wbsdf.inputs["Sheen Weight"].default_value = 0.0
    mats["watch_dial"] = cu.enforce_pbr_invariants(wmat)
    return mats


# ---------------------------------------------------------------------------
# Base Body BVH Samplers (read-only!)
# ---------------------------------------------------------------------------

def load_base_body_bvhs() -> tuple[BVHTree, BVHTree, dict]:
    """Return (full_body_bvh, torso_core_bvh, bone_dict) without modifying base_body.blend."""
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (df, dt):
        dt.objects = ["Clara_BaseBody", "CLARA_RIG"]
    body = next(o for o in dt.objects if o and o.name == "Clara_BaseBody")
    rig = next(o for o in dt.objects if o and o.name == "CLARA_RIG")

    # Full BVH
    bm_full = bmesh.new()
    bm_full.from_mesh(body.data)
    bm_full.transform(body.matrix_world)
    bm_full.normal_update()
    full_bvh = BVHTree.FromBMesh(bm_full)
    bm_full.free()

    # Torso-core BVH (drop far arm vertices |x| > 0.215 and z > 1.26 so raycasts stay cleanly on torso)
    bm_t = bmesh.new()
    bm_t.from_mesh(body.data)
    bm_t.transform(body.matrix_world)
    del_verts = [v for v in bm_t.verts if abs(v.co.x) > 0.218 and v.co.z > 1.26]
    if del_verts:
        bmesh.ops.delete(bm_t, geom=del_verts, context="VERTS")
    bm_t.normal_update()
    torso_bvh = BVHTree.FromBMesh(bm_t)
    bm_t.free()

    bones = {}
    for b in rig.data.bones:
        bones[b.name] = {
            "head": rig.matrix_world @ b.head_local,
            "tail": rig.matrix_world @ b.tail_local,
        }

    # Cleanup temporary unlinked library datablocks
    bpy.data.objects.remove(body, do_unlink=True)
    bpy.data.objects.remove(rig, do_unlink=True)
    return full_bvh, torso_bvh, bones


def _sample_arm_axis(bvh: BVHTree, side: float, xs: list[float]) -> dict[float, tuple[float, float]]:
    axis: dict[float, tuple[float, float]] = {}
    ys_prev, zs_prev = 0.014, 1.380
    for x in xs:
        sx = side * x
        pts_y, pts_z = [], []
        for k in range(16):
            th = 2.0 * math.pi * k / 16.0
            d = _arm_dir_yz(th)
            loc, _, _, _ = bvh.ray_cast(Vector((sx, ys_prev, zs_prev)) + d * 0.28, -d, 0.28)
            if loc is not None:
                pts_y.append(loc.y)
                pts_z.append(loc.z)
        if pts_y:
            cy = 0.5 * (min(pts_y) + max(pts_y))
            cz = 0.5 * (min(pts_z) + max(pts_z))
            ys_prev, zs_prev = cy, cz
            axis[x] = (cy, cz)
        else:
            axis[x] = (ys_prev, zs_prev)
    # Light smoothing
    vals_y = [axis[x][0] for x in xs]
    vals_z = [axis[x][1] for x in xs]
    for _ in range(2):
        ny = list(vals_y)
        nz = list(vals_z)
        for i in range(1, len(xs) - 1):
            ny[i] = 0.25 * vals_y[i - 1] + 0.5 * vals_y[i] + 0.25 * vals_y[i + 1]
            nz[i] = 0.25 * vals_z[i - 1] + 0.5 * vals_z[i] + 0.25 * vals_z[i + 1]
        vals_y, vals_z = ny, nz
    return {x: (vals_y[i], vals_z[i]) for i, x in enumerate(xs)}


def _sample_arm_radius(bvh: BVHTree, side: float, x: float, cy: float, cz: float, theta: float) -> float:
    d = _arm_dir_yz(theta)
    origin = Vector((side * x, cy, cz)) + d * 0.26
    loc, _, _, _ = bvh.ray_cast(origin, -d, 0.26)
    if loc is not None:
        r = (loc - Vector((side * x, cy, cz))).dot(d)
        if 0.008 < r < 0.14:
            return r
    return 0.036


def _sample_torso_surface(torso_bvh: BVHTree, phi: float, z: float, cy: float = 0.012) -> Vector:
    d = _torso_dir_xy(phi)
    origin = Vector((0.0, cy, z)) + d * 0.45
    loc, _, _, _ = torso_bvh.ray_cast(origin, -d, 0.45)
    if loc is not None:
        return loc
    # Fallback via nearest point on torso
    loc2, _, _, _ = torso_bvh.find_nearest(Vector((d.x * 0.14, cy + d.y * 0.10, z)))
    return loc2 if loc2 is not None else Vector((d.x * 0.14, cy + d.y * 0.10, z))


# ---------------------------------------------------------------------------
# UV Closed/Solid Grid Mesh Builders
# ---------------------------------------------------------------------------

def _build_closed_tube_uv_shell(
    name: str,
    rings: list[list[Vector]],
    u_vals: list[float],
    v_vals: list[float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    cap_start: bool = False,
    cap_end: bool = False,
    smooth_angle_deg: float | None = None,
) -> bpy.types.Object:
    """Closed-U lofted quad tube with explicit wrap-safe UV seam (len(u_vals) == n_u + 1)."""
    n_v = len(rings)
    n_u = len(rings[0])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v_grid = [[bm.verts.new(p) for p in r] for r in rings]
    for j in range(n_v - 1):
        for i in range(n_u):
            ni = (i + 1) % n_u
            f = bm.faces.new((v_grid[j][i], v_grid[j][ni], v_grid[j + 1][ni], v_grid[j + 1][i]))
            f.smooth = True
            uvs = [
                (u_vals[i], v_vals[j]),
                (u_vals[i + 1], v_vals[j]),
                (u_vals[i + 1], v_vals[j + 1]),
                (u_vals[i], v_vals[j + 1]),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
    if cap_start:
        c = sum((v.co for v in v_grid[0]), Vector()) / n_u
        cv = bm.verts.new(c)
        for i in range(n_u):
            ni = (i + 1) % n_u
            f = bm.faces.new((v_grid[0][ni], v_grid[0][i], cv))
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 0.0)
    if cap_end:
        c = sum((v.co for v in v_grid[-1]), Vector()) / n_u
        cv = bm.verts.new(c)
        for i in range(n_u):
            ni = (i + 1) % n_u
            f = bm.faces.new((v_grid[-1][i], v_grid[-1][ni], cv))
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 1.0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    if smooth_angle_deg is not None:
        cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=False)
    else:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj


def _build_solid_panel_from_grids(
    name: str,
    outer_pts: list[list[Vector]],
    uv_grid: list[list[tuple[float, float]]],
    thickness: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    wrap_u: bool = False,
    smooth_angle_deg: float = 52.0,
) -> bpy.types.Object:
    """Build a watertight manifold solidified quad garment shell from an (n_v x n_u) outer surface grid."""
    nv = len(outer_pts)
    nu = len(outer_pts[0])
    # Compute smooth vertex normals on outer grid
    normals: list[list[Vector]] = [[Vector((0.0, 0.0, 0.0)) for _ in range(nu)] for _ in range(nv)]
    for j in range(nv - 1):
        imax = nu if wrap_u else nu - 1
        for i in range(imax):
            ni = (i + 1) % nu
            p00 = outer_pts[j][i]
            p10 = outer_pts[j][ni]
            p11 = outer_pts[j + 1][ni]
            p01 = outer_pts[j + 1][i]
            fn = (p10 - p00).cross(p01 - p00) + (p01 - p11).cross(p10 - p11)
            normals[j][i] += fn
            normals[j][ni] += fn
            normals[j + 1][ni] += fn
            normals[j + 1][i] += fn

    inner_pts: list[list[Vector]] = []
    for j in range(nv):
        row = []
        for i in range(nu):
            n = normals[j][i]
            if n.length > 1e-8:
                n = n.normalized()
            else:
                n = Vector((0.0, -1.0, 0.0))
            row.append(outer_pts[j][i] - n * thickness)
        inner_pts.append(row)

    # Verify outward orientation using average dot with radial XY from center
    avg_dot = 0.0
    for j in range(nv):
        for i in range(nu):
            p = outer_pts[j][i]
            rad = Vector((p.x, p.y - 0.01, 0.0))
            if rad.length > 1e-4 and normals[j][i].length > 1e-8:
                avg_dot += rad.normalized().dot(normals[j][i].normalized())
    if avg_dot < 0.0:
        inner_pts = []
        for j in range(nv):
            row = []
            for i in range(nu):
                n = normals[j][i].normalized() if normals[j][i].length > 1e-8 else Vector((0.0, 1.0, 0.0))
                row.append(outer_pts[j][i] + n * thickness)
            inner_pts.append(row)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ov = [[bm.verts.new(outer_pts[j][i]) for i in range(nu)] for j in range(nv)]
    iv = [[bm.verts.new(inner_pts[j][i]) for i in range(nu)] for j in range(nv)]

    imax = nu if wrap_u else nu - 1
    for j in range(nv - 1):
        for i in range(imax):
            ni = (i + 1) % nu
            u0 = uv_grid[j][i]
            u1 = uv_grid[j][ni] if (not wrap_u or ni != 0) else (uv_grid[j][i][0] + (1.0 - uv_grid[j][i][0] if uv_grid[j][i][0] > 0.5 else 1.0 / nu), uv_grid[j][i][1])
            u2 = uv_grid[j + 1][ni] if (not wrap_u or ni != 0) else (u1[0], uv_grid[j + 1][i][1])
            u3 = uv_grid[j + 1][i]
            # Outer face
            fo = bm.faces.new((ov[j][i], ov[j][ni], ov[j + 1][ni], ov[j + 1][i]))
            fo.smooth = True
            for lp, uv in zip(fo.loops, (u0, u1, u2, u3)):
                lp[uv_layer].uv = uv
            # Inner face (reversed winding)
            fi = bm.faces.new((iv[j][i], iv[j + 1][i], iv[j + 1][ni], iv[j][ni]))
            fi.smooth = True
            for lp, uv in zip(fi.loops, (u0, u3, u2, u1)):
                lp[uv_layer].uv = uv

    # Boundary caps (bottom j=0, top j=nv-1, and left/right if not wrapped)
    for i in range(imax):
        ni = (i + 1) % nu
        fb = bm.faces.new((iv[0][i], iv[0][ni], ov[0][ni], ov[0][i]))
        for lp in fb.loops:
            lp[uv_layer].uv = uv_grid[0][i]
        ft = bm.faces.new((ov[-1][i], ov[-1][ni], iv[-1][ni], iv[-1][i]))
        for lp in ft.loops:
            lp[uv_layer].uv = uv_grid[-1][i]
    if not wrap_u:
        for j in range(nv - 1):
            fl = bm.faces.new((iv[j][0], ov[j][0], ov[j + 1][0], iv[j + 1][0]))
            for lp in fl.loops:
                lp[uv_layer].uv = uv_grid[j][0]
            fr = bm.faces.new((ov[j][-1], iv[j][-1], iv[j + 1][-1], ov[j + 1][-1]))
            for lp in fr.loops:
                lp[uv_layer].uv = uv_grid[j][-1]

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 1. Weathered Teal V-Neck Surgical Scrubs
# ---------------------------------------------------------------------------

def _scrubs_top_z(phi: float) -> float:
    """Open front V-neck apex at Z=1.335 m, high collar/nape at Z=1.425 m."""
    df = abs(_ang_diff(phi, math.pi))  # 0 at front center (-Y)
    if df < 0.62:
        t = df / 0.62
        # Crisp gentle V shape flaring toward neck side
        return 1.335 + 0.092 * (t ** 0.92)
    # Shoulder / trapezius / back nape
    db = abs(_ang_diff(phi, 0.0))
    if db < 0.95:
        return 1.428 - 0.005 * (db / 0.95)
    # Shoulder drop slightly toward outer shoulder edge (phi ≈ pi/2, 3pi/2)
    return 1.422 - 0.014 * math.sin(phi) ** 2


def _scrubs_bot_z(phi: float) -> float:
    """Slightly uneven/frayed untucked scrub hem with subtle notch on front-left (+X)."""
    df = _ang_diff(phi, math.pi)
    wave = 0.0045 * math.sin(phi * 5.0 + 0.4) + 0.0025 * math.cos(phi * 9.0 - 0.8)
    # Small frayed notch at front-left (+X -> phi ≈ 2.65 rad)
    notch = 0.014 * math.exp(-((df + 0.44) / 0.09) ** 2)
    return 0.858 + wave + notch


def build_scrubs(torso_bvh: BVHTree, mats: dict, col: bpy.types.Collection) -> tuple[list[bpy.types.Object], BVHTree]:
    n_u = 64
    n_v = 34
    outer_pts: list[list[Vector]] = []
    uv_grid: list[list[tuple[float, float]]] = []
    collar_pts: list[Vector] = []
    collar_nrms: list[Vector] = []

    for j in range(n_v):
        vn = j / (n_v - 1)
        row: list[Vector] = []
        uv_row: list[tuple[float, float]] = []
        for i in range(n_u):
            # i=0 at back (+Y), i=32 at front (-Y) -> matches u=0.50 blood smudge!
            phi = (2.0 * math.pi * i) / n_u
            z0 = _scrubs_bot_z(phi)
            z1 = _scrubs_top_z(phi)
            z = z0 + (z1 - z0) * vn
            base_pt = _sample_torso_surface(torso_bvh, phi, z)

            # Clamp lateral armhole reach so scrub torso doesn't snag far down the T-pose arm
            d = _torso_dir_xy(phi)
            max_arm_x = 0.178 - 0.012 * _smoothstep(1.32, 1.43, z)
            if z > 1.24 and abs(base_pt.x) > max_arm_x:
                base_pt.x = math.copysign(max_arm_x, base_pt.x)

            # Radial clearance +5.5 mm over chest/back, easing +8..11 mm at untucked lower hem
            hem_ease = 0.0058 * (1.0 - _smoothstep(0.0, 0.35, vn))
            # Natural subtle waist/hem cloth folds
            fold = (
                0.0022 * _pinch_wave(phi * 6.0 + vn * 3.8, 0.52) * (1.0 - _smoothstep(0.0, 0.45, vn))
                + 0.0016 * _pinch_wave(vn * 22.0 + 0.6 * math.sin(phi * 3.0), 0.55) * _smoothstep(0.20, 0.45, vn) * (1.0 - _smoothstep(0.70, 0.96, vn))
            )
            r_off = 0.0058 + hem_ease + fold
            n_out = Vector((d.x, d.y, 0.0))
            if z > 1.32:
                # Lift slightly upward over clavicle/trapezius
                n_out = (n_out + Vector((0.0, 0.0, 0.42 * _smoothstep(1.32, 1.43, z)))).normalized()
            pt = base_pt + n_out * r_off
            row.append(pt)
            uv_row.append((i / float(n_u), vn))
            if j == n_v - 1:
                collar_pts.append(pt)
                collar_nrms.append(n_out)
        outer_pts.append(row)
        uv_grid.append(uv_row)

    # Light horizontal smoothing to remove hm08 ribcage facets
    for _pass in range(2):
        for j in range(n_v):
            r = outer_pts[j]
            outer_pts[j] = [
                r[(i - 1) % n_u] * 0.22 + r[i] * 0.56 + r[(i + 1) % n_u] * 0.22
                for i in range(n_u)
            ]

    # Hard BVH normal clearance guarantee: EVERY outer scrub vert >= +5.2 mm outside torso_bvh (zero bust/clavicle poke!)
    for j in range(n_v):
        for i in range(n_u):
            p = outer_pts[j][i]
            loc, nrm, _, _ = torso_bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                nn = nrm.normalized()
                sd = (p - loc).dot(nn)
                if sd < 0.0052:
                    outer_pts[j][i] = loc + nn * 0.0052
    collar_pts = [outer_pts[-1][i] for i in range(n_u)]

    scrubs = _build_solid_panel_from_grids(
        "Scrubs_Torso", outer_pts, uv_grid, thickness=0.0022,
        mat=mats["scrubs"], col=col, wrap_u=True, smooth_angle_deg=55.0,
    )
    scrubs_bvh = cu.build_bvh_from_object(scrubs, evaluated=False)

    # V-neck ribbed collar trim band hugging the neck opening
    loop_pts = [outer_pts[-1][i] for i in range(n_u)] + [outer_pts[-1][0]]
    loop_nrms = collar_nrms + [collar_nrms[0]]
    collar_band = cu.create_strap_along_points(
        "Scrubs_Collar_Trim", loop_pts, loop_nrms, width=0.017, thickness=0.0034, bevel_segments=1, col=col,
    )
    collar_band.data.materials.append(mats["scrubs"])
    cu.unwrap_and_normalize_uv(collar_band, target_texel_density=1.0)
    cu.apply_smooth_by_angle(collar_band, angle_deg=48.0, weighted_normal=False)

    return [scrubs, collar_band], scrubs_bvh


# ---------------------------------------------------------------------------
# 2. Blood-Stained Frayed Open-Front White Lab Coat
# ---------------------------------------------------------------------------

def _coat_gap_half_x(z: float) -> float:
    """Open center-front gap half-width (m): ~7.6 cm at chest/waist, flaring to ~10.8 cm at hem."""
    t_hem = 1.0 - _smoothstep(0.56, 1.02, z)
    t_neck = _smoothstep(1.22, 1.43, z)
    return 0.077 + 0.031 * t_hem + 0.010 * t_neck


def _coat_bot_z(u_norm: float) -> float:
    """Asymmetric ragged/frayed lab coat hem matching refs/back.jpg & front.jpg (no twin V-notches!)."""
    base = 0.565
    # Subtle natural cloth fray unevenness (aperiodic blend)
    ripple = (
        0.0018 * math.sin(u_norm * math.pi * 13.0 + 0.7)
        + 0.0014 * math.cos(u_norm * math.pi * 29.0 - 0.4)
        + 0.0010 * math.sin(u_norm * math.pi * 47.0 + 1.9)
    )
    # Rear-right (-X, u≈0.35..0.39): irregular ragged tear + adjacent chipped fray step
    tear_br_main = 0.042 * max(0.0, 1.0 - abs(u_norm - 0.362) / 0.017) ** 1.6
    tear_br_side = 0.018 * max(0.0, 1.0 - abs(u_norm - 0.382) / 0.016) ** 1.15
    # Rear-left (+X, u≈0.58..0.63): shallower worn scalloped chew/fray (different shape & depth!)
    tear_bl_main = 0.024 * max(0.0, 1.0 - abs(u_norm - 0.602) / 0.026) ** 2.1
    tear_bl_chip = 0.012 * max(0.0, 1.0 - abs(u_norm - 0.578) / 0.012) ** 1.2
    # Subtle front corner fray wear
    tear_fl = 0.011 * max(0.0, 1.0 - abs(u_norm - 0.895) / 0.019) ** 1.6
    tear_fr = 0.008 * max(0.0, 1.0 - abs(u_norm - 0.145) / 0.018) ** 1.8
    return base + ripple + max(tear_br_main, tear_br_side) + max(tear_bl_main, tear_bl_chip) + tear_fl + tear_fr


def _coat_sample_point(torso_bvh: BVHTree, full_bvh: BVHTree, u_norm: float, vn: float) -> Vector:
    """Compute outer world coordinate of the open-front lab coat shell at atlas (u_norm, vn)."""
    z_bot = _coat_bot_z(u_norm)
    # Higher collar/back shoulder line so teal scrubs collar NEVER pokes above coat back!
    z_top = 1.450 - 0.012 * (math.sin((u_norm - 0.50) * math.pi) ** 2)
    z = z_bot + (z_top - z_bot) * vn

    gap_half = _coat_gap_half_x(z)
    front_r = 0.148 + 0.088 * (1.0 - _smoothstep(0.56, 1.02, z))
    gap_ang = math.asin(max(0.25, min(0.82, gap_half / max(0.12, front_r))))
    span = 2.0 * math.pi - 2.0 * gap_ang
    phi = (math.pi + gap_ang + u_norm * span) % (2.0 * math.pi)

    d = _torso_dir_xy(phi)
    # Straighter, looser lab-coat drape over scrubs (less tight corset hourglass waist!)
    if z >= 0.87:
        bp = _sample_torso_surface(torso_bvh, phi, z)
        # Widen upper shoulders to cover both BaseBody clavicles AND swallow sleeve root seamlessly!
        max_x = 0.196 - 0.006 * _smoothstep(1.37, 1.44, z)
        if z > 1.24 and abs(bp.x) > max_x:
            bp.x = math.copysign(max_x, bp.x)
        # Relax waist inward curve significantly so coat hangs straight down from under harness
        waist_ease = 0.022 * math.exp(-((z - 1.06) / 0.14) ** 2)
        t_hip = 1.0 - _smoothstep(0.87, 1.06, z)
        r_off = 0.0145 + 0.0085 * t_hip + waist_ease * (0.55 + 0.45 * abs(d.x))
        pt = bp + Vector((d.x, d.y, 0.0)) * r_off
    else:
        t_dn = (0.87 - z) / (0.87 - 0.56)
        bp_hip = _sample_torso_surface(torso_bvh, phi, 0.87)
        pt_hip = bp_hip + Vector((d.x, d.y, 0.0)) * 0.024

        rx_hem = 0.256
        ry_front = 0.132
        ry_back = 0.156
        ry = ry_front if d.y < 0.0 else ry_back
        pt_hem = Vector((d.x * rx_hem, 0.010 + d.y * ry, z))
        flare_t = t_dn ** 0.85
        pt = Vector((
            pt_hip.x + (pt_hem.x - pt_hip.x) * flare_t,
            pt_hip.y + (pt_hem.y - pt_hip.y) * flare_t,
            z,
        ))
        loc, nrm, _, _ = full_bvh.find_nearest(pt)
        if loc is not None and abs(loc.x) < 0.24:
            rad_pt = Vector((pt.x, pt.y - 0.01, 0.0))
            rad_loc = Vector((loc.x, loc.y - 0.01, 0.0))
            if rad_pt.length < rad_loc.length + 0.026 and rad_pt.length > 1e-4:
                scale = (rad_loc.length + 0.026) / rad_pt.length
                pt.x *= scale
                pt.y = 0.01 + (pt.y - 0.01) * scale

    if d.y < -0.15:
        if u_norm < 0.08:
            w = 1.0 - _smoothstep(0.0, 0.08, u_norm)
            pt.x = pt.x * (1.0 - w) + (-gap_half) * w
        elif u_norm > 0.92:
            w = _smoothstep(0.92, 1.0, u_norm)
            pt.x = pt.x * (1.0 - w) + gap_half * w

    # Vertical hanging cloth pleats/drape folds (stronger toward skirt hem, restrained on upper chest)
    skirt_env = 1.0 - _smoothstep(0.84, 1.20, z)
    hem_env = 0.35 + 0.65 * (1.0 - _smoothstep(0.56, 0.96, z))
    pleats = (
        0.0072 * _pinch_wave(u_norm * math.pi * 10.0 + 0.5, 0.56) * skirt_env * hem_env
        + 0.0036 * math.sin(u_norm * math.pi * 18.0 - (z * 4.5)) * skirt_env
        + 0.0022 * math.sin(u_norm * math.pi * 6.0 + z * 7.0) * (1.0 - skirt_env) * 0.55
    )
    pt.x += d.x * pleats
    pt.y += d.y * pleats

    if z > 1.36:
        neck_t = _smoothstep(1.36, 1.44, z)
        pt.y += 0.004 * neck_t * max(0.0, -d.y)
    return pt


def build_labcoat_body(
    torso_bvh: BVHTree,
    full_bvh: BVHTree,
    scrubs_bvh: BVHTree,
    mats: dict,
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], BVHTree]:
    """Build solid open-front lab coat shell with genuine REAR CENTER VENT SPLIT (Z=0.56..0.88 m)."""
    nu_half = 36
    nu_total = nu_half * 2 + 1  # col 36 is exact back center (u=0.50)
    nv = 46

    outer_grid: list[list[Vector]] = []
    uv_grid: list[list[tuple[float, float]]] = []
    for j in range(nv):
        vn = j / (nv - 1)
        row: list[Vector] = []
        uv_row: list[tuple[float, float]] = []
        for i in range(nu_total):
            u_norm = i / float(nu_total - 1)
            row.append(_coat_sample_point(torso_bvh, full_bvh, u_norm, vn))
            uv_row.append((u_norm, vn))
        outer_grid.append(row)
        uv_grid.append(uv_row)

    # Smooth gently along U and V to remove torso raycast step artifacts
    for _pass in range(2):
        new_g = [list(r) for r in outer_grid]
        for j in range(1, nv - 1):
            for i in range(1, nu_total - 1):
                new_g[j][i] = (
                    outer_grid[j][i] * 0.44
                    + (outer_grid[j][i - 1] + outer_grid[j][i + 1]) * 0.16
                    + (outer_grid[j - 1][i] + outer_grid[j + 1][i]) * 0.12
                )
        outer_grid = new_g

    # Hard BVH normal clearance guarantee: EVERY coat vert clears Scrubs_Torso by >= +7.0 mm AND BaseBody by >= +12.5 mm!
    for j in range(nv):
        for i in range(nu_total):
            p = outer_grid[j][i]
            if p.z > 0.84:
                loc_s, nrm_s, _, _ = scrubs_bvh.find_nearest(p)
                if loc_s is not None and nrm_s is not None:
                    nn = nrm_s.normalized()
                    # Ensure outward push (don't pull front-gap edge backward into chest!)
                    if (p - loc_s).dot(nn) < 0.0072 and (p - loc_s).length < 0.06:
                        p = loc_s + nn * 0.0072
                loc_b, nrm_b, _, _ = torso_bvh.find_nearest(p)
                if loc_b is not None and nrm_b is not None:
                    nn = nrm_b.normalized()
                    if (p - loc_b).dot(nn) < 0.0125 and (p - loc_b).length < 0.06:
                        p = loc_b + nn * 0.0125
                outer_grid[j][i] = p

    # Find rear vent split row index (Z <= 0.88 m at center back col=nu_half)
    vent_top_j = 0
    for j in range(nv):
        if outer_grid[j][nu_half].z <= 0.885:
            vent_top_j = j

    thickness = 0.0028
    normals: list[list[Vector]] = [[Vector((0, 0, 0)) for _ in range(nu_total)] for _ in range(nv)]
    for j in range(nv - 1):
        for i in range(nu_total - 1):
            p00, p10 = outer_grid[j][i], outer_grid[j][i + 1]
            p11, p01 = outer_grid[j + 1][i + 1], outer_grid[j + 1][i]
            fn = (p10 - p00).cross(p01 - p00) + (p01 - p11).cross(p10 - p11)
            normals[j][i] += fn
            normals[j][i + 1] += fn
            normals[j + 1][i + 1] += fn
            normals[j + 1][i] += fn

    dot_sum = 0.0
    for j in range(nv):
        for i in range(nu_total):
            p = outer_grid[j][i]
            rad = Vector((p.x, p.y - 0.01, 0.0))
            if rad.length > 1e-4 and normals[j][i].length > 1e-8:
                dot_sum += rad.normalized().dot(normals[j][i].normalized())
    sgn = 1.0 if dot_sum >= 0.0 else -1.0

    def norm_at(j: int, i: int) -> Vector:
        n = normals[j][i] * sgn
        return n.normalized() if n.length > 1e-8 else Vector((0.0, 1.0, 0.0))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    ov_r = [[None] * (nu_half + 1) for _ in range(nv)]
    iv_r = [[None] * (nu_half + 1) for _ in range(nv)]
    ov_l = [[None] * (nu_half + 1) for _ in range(nv)]
    iv_l = [[None] * (nu_half + 1) for _ in range(nv)]

    for j in range(nv):
        is_vent = j < vent_top_j
        t_open = 1.0 - (j / max(1.0, float(vent_top_j)))
        gap_v = 0.0065 * t_open + 0.0012 if is_vent else 0.0
        for i in range(nu_half + 1):
            p = outer_grid[j][i]
            n = norm_at(j, i)
            if i == nu_half and is_vent:
                pr = Vector((p.x - gap_v, p.y, p.z))
                ov_r[j][i] = bm.verts.new(pr)
                iv_r[j][i] = bm.verts.new(pr - n * thickness)
            else:
                ov_r[j][i] = bm.verts.new(p)
                iv_r[j][i] = bm.verts.new(p - n * thickness)

        for k in range(nu_half + 1):
            i = nu_half + k
            p = outer_grid[j][i]
            n = norm_at(j, i)
            if k == 0:
                if is_vent:
                    pl = Vector((p.x + gap_v, p.y, p.z))
                    ov_l[j][k] = bm.verts.new(pl)
                    iv_l[j][k] = bm.verts.new(pl - n * thickness)
                else:
                    ov_l[j][k] = ov_r[j][nu_half]
                    iv_l[j][k] = iv_r[j][nu_half]
            else:
                ov_l[j][k] = bm.verts.new(p)
                iv_l[j][k] = bm.verts.new(p - n * thickness)

    def add_quad(v0, v1, v2, v3, uv0, uv1, uv2, uv3, smooth=True):
        f = bm.faces.new((v0, v1, v2, v3))
        f.smooth = smooth
        for lp, uv in zip(f.loops, (uv0, uv1, uv2, uv3)):
            lp[uv_layer].uv = uv

    for j in range(nv - 1):
        for i in range(nu_half):
            u0, u1, u2, u3 = uv_grid[j][i], uv_grid[j][i + 1], uv_grid[j + 1][i + 1], uv_grid[j + 1][i]
            add_quad(ov_r[j][i], ov_r[j][i + 1], ov_r[j + 1][i + 1], ov_r[j + 1][i], u0, u1, u2, u3)
            add_quad(iv_r[j][i], iv_r[j + 1][i], iv_r[j + 1][i + 1], iv_r[j][i + 1], u0, u3, u2, u1)
    for j in range(nv - 1):
        for k in range(nu_half):
            i = nu_half + k
            u0, u1, u2, u3 = uv_grid[j][i], uv_grid[j][i + 1], uv_grid[j + 1][i + 1], uv_grid[j + 1][i]
            add_quad(ov_l[j][k], ov_l[j][k + 1], ov_l[j + 1][k + 1], ov_l[j + 1][k], u0, u1, u2, u3)
            add_quad(iv_l[j][k], iv_l[j + 1][k], iv_l[j + 1][k + 1], iv_l[j][k + 1], u0, u3, u2, u1)

    for i in range(nu_half):
        add_quad(iv_r[0][i], iv_r[0][i + 1], ov_r[0][i + 1], ov_r[0][i], uv_grid[0][i], uv_grid[0][i + 1], uv_grid[0][i + 1], uv_grid[0][i], smooth=False)
        add_quad(ov_r[-1][i], ov_r[-1][i + 1], iv_r[-1][i + 1], iv_r[-1][i], uv_grid[-1][i], uv_grid[-1][i + 1], uv_grid[-1][i + 1], uv_grid[-1][i], smooth=False)
    for k in range(nu_half):
        i = nu_half + k
        add_quad(iv_l[0][k], iv_l[0][k + 1], ov_l[0][k + 1], ov_l[0][k], uv_grid[0][i], uv_grid[0][i + 1], uv_grid[0][i + 1], uv_grid[0][i], smooth=False)
        add_quad(ov_l[-1][k], ov_l[-1][k + 1], iv_l[-1][k + 1], iv_l[-1][k], uv_grid[-1][i], uv_grid[-1][i + 1], uv_grid[-1][i + 1], uv_grid[-1][i], smooth=False)

    for j in range(nv - 1):
        add_quad(iv_r[j][0], ov_r[j][0], ov_r[j + 1][0], iv_r[j + 1][0], uv_grid[j][0], uv_grid[j][0], uv_grid[j + 1][0], uv_grid[j + 1][0], smooth=False)
        add_quad(ov_l[j][nu_half], iv_l[j][nu_half], iv_l[j + 1][nu_half], ov_l[j + 1][nu_half], uv_grid[j][-1], uv_grid[j][-1], uv_grid[j + 1][-1], uv_grid[j + 1][-1], smooth=False)

    for j in range(vent_top_j):
        if j + 1 < nv:
            add_quad(ov_r[j][nu_half], iv_r[j][nu_half], iv_r[j + 1][nu_half], ov_r[j + 1][nu_half], uv_grid[j][nu_half], uv_grid[j][nu_half], uv_grid[j + 1][nu_half], uv_grid[j + 1][nu_half], smooth=False)
            add_quad(iv_l[j][0], ov_l[j][0], ov_l[j + 1][0], iv_l[j + 1][0], uv_grid[j][nu_half], uv_grid[j][nu_half], uv_grid[j + 1][nu_half], uv_grid[j + 1][nu_half], smooth=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("LabCoat_Body")
    bm.to_mesh(mesh)
    bm.free()
    coat_obj = bpy.data.objects.new("LabCoat_Body", mesh)
    col.objects.link(coat_obj)
    coat_obj.data.materials.append(mats["coat_body"])
    cu.apply_smooth_by_angle(coat_obj, angle_deg=50.0, weighted_normal=False)
    coat_bvh = cu.build_bvh_from_object(coat_obj, evaluated=False)

    # -----------------------------------------------------------------------
    # Notched Lapel Collar (rear rolled DOWN flush on nape + flared folded front lapels!)
    # -----------------------------------------------------------------------
    lapel_objs: list[bpy.types.Object] = [coat_obj]
    for side in (-1.0, 1.0):
        tag = "L" if side > 0 else "R"
        n_s = 30
        n_w = 7
        l_pts: list[list[Vector]] = []
        l_uvs: list[list[tuple[float, float]]] = []
        for j in range(n_s):
            t = j / (n_s - 1)
            if t < 0.36:
                u_l = t / 0.36
                ang = u_l * math.pi * 0.54
                # Sample actual neck/back coat rim so collar sits strictly flush (>= +2.5 mm off neck skin, zero wing!)
                probe_x = side * math.sin(ang) * 0.078
                loc_b, nrm_b, _, _ = coat_bvh.ray_cast(Vector((probe_x, 0.25, 1.434 - 0.014 * u_l)), Vector((0.0, -1.0, 0.0)), 0.30)
                if loc_b is not None:
                    inner_p = loc_b + Vector((0.0, 0.0020, 0.014))
                else:
                    inner_p = Vector((probe_x, 0.074 - (1.0 - math.cos(ang)) * 0.044, 1.448 - 0.016 * u_l))
                # Roll gently outward only 5 mm then drape DOWNWARD flush against upper back!
                out_dir = Vector((side * math.sin(ang) * 0.32, math.cos(ang) * 0.26, -0.91)).normalized()
                width = 0.036 + 0.012 * u_l
            else:
                u_l = (t - 0.36) / 0.64
                z = 1.432 - u_l * 0.352
                x_in = side * (_coat_gap_half_x(z) + 0.001)
                probe = Vector((x_in, -0.25, z))
                loc, nrm, _, _ = coat_bvh.ray_cast(probe, Vector((0.0, 1.0, 0.0)), 0.35)
                if loc is None:
                    loc = Vector((x_in, -0.140, z))
                    nrm = Vector((0.0, -1.0, 0.0))
                inner_p = loc + Vector((0.0, -0.0034, 0.001))
                # Wider proud notched cotton lapels matching refs/front.jpg!
                notch_cut = -0.019 * math.exp(-((u_l - 0.26) / 0.042) ** 2)
                width = max(0.016, (0.064 + 0.014 * math.sin(u_l * math.pi) + notch_cut) * (1.0 - 0.56 * (u_l ** 2.1)))
                out_dir = Vector((side * 0.94, -0.32, -0.08)).normalized()

            row_p = []
            row_u = []
            for k in range(n_w):
                wk = k / (n_w - 1)
                p_cur = inner_p + out_dir * (width * wk)
                if t < 0.36:
                    # Soft rolled fold crest at wk≈0.22 hugging flush down against LabCoat_Body back!
                    roll_out = 0.0052 * math.sin(min(1.0, wk * 1.4) * math.pi)
                    loc_bk, nrm_bk, _, _ = coat_bvh.ray_cast(Vector((p_cur.x, 0.28, p_cur.z)), Vector((0.0, -1.0, 0.0)), 0.35)
                    if loc_bk is not None:
                        nb = nrm_bk.normalized() if nrm_bk.y > 0 else Vector((0.0, 1.0, 0.0))
                        p_cur = loc_bk + nb * (0.0034 + roll_out)
                    else:
                        p_cur.y += roll_out
                else:
                    # Proud folded front lapel hugging chest smoothly (ramped near shoulder so zero forward beak!)
                    u_l = (t - 0.36) / 0.64
                    ramp_sh = _smoothstep(0.0, 0.18, u_l)
                    roll_lift = 0.0028 + (0.0040 * math.sin(wk * math.pi) * (1.0 - 0.35 * u_l)) * ramp_sh
                    loc_c, nrm_c, _, _ = coat_bvh.ray_cast(Vector((p_cur.x, -0.32, p_cur.z)), Vector((0.0, 1.0, 0.0)), 0.42)
                    if loc_c is None:
                        loc_c, nrm_c, _, _ = coat_bvh.find_nearest(p_cur)
                    if loc_c is not None:
                        nf = nrm_c.normalized() if (nrm_c is not None and nrm_c.y < -0.1) else Vector((0.0, -1.0, 0.0))
                        p_cur = loc_c + nf * roll_lift
                    else:
                        p_cur.y -= roll_lift
                row_p.append(p_cur)
                row_u.append((0.12 + 0.76 * wk, 0.90 - 0.75 * t))
            l_pts.append(row_p)
            l_uvs.append(row_u)

        lap = _build_solid_panel_from_grids(
            f"LabCoat_Lapel_{tag}", l_pts, l_uvs, thickness=0.0028,
            mat=mats["coat_pocket"], col=col, wrap_u=False, smooth_angle_deg=48.0,
        )
        lapel_objs.append(lap)

    # -----------------------------------------------------------------------
    # 2 Sagging Lower Hip Patch Pockets + RIGHT (-X) Pen ONLY (#98)
    # -----------------------------------------------------------------------
    for side in (-1.0, 1.0):
        tag = "L" if side > 0 else "R"
        n_pu, n_pv = 14, 16
        p_grid: list[list[Vector]] = []
        p_uvs: list[list[tuple[float, float]]] = []
        x_start = side * 0.116
        x_end = side * 0.228
        for j in range(n_pv):
            vv = j / (n_pv - 1)
            z = 0.708 + vv * 0.172
            row_p = []
            row_u = []
            for i in range(n_pu):
                uu = i / (n_pu - 1)
                x = x_start + (x_end - x_start) * uu
                ang = (0.35 + uu * 0.55) * side
                ray_dir = Vector((-math.sin(ang), math.cos(ang), 0.0)).normalized()
                probe = Vector((x, 0.0, z)) - ray_dir * 0.35
                loc, nrm, _, _ = coat_bvh.ray_cast(probe, ray_dir, 0.45)
                if loc is None:
                    loc, nrm, _, _ = coat_bvh.find_nearest(Vector((x, -0.11, z)))
                n_out = nrm.normalized() if (nrm is not None and nrm.length > 1e-5) else Vector((side * 0.4, -0.9, 0.0)).normalized()
                if n_out.dot(ray_dir) > 0:
                    n_out = -n_out
                belly = (0.0038 + 0.0044 * math.sin(uu * math.pi) * (1.0 - 0.35 * vv))
                top_welt = 0.0026 * _smoothstep(0.84, 0.94, vv)
                if vv < 0.08:
                    belly *= 0.65 + 0.35 * (vv / 0.08)
                row_p.append(loc + n_out * (belly + top_welt))
                row_u.append((uu, vv))
            p_grid.append(row_p)
            p_uvs.append(row_u)
        if side < 0:
            p_grid = [list(reversed(r)) for r in p_grid]
            p_uvs = [list(reversed(r)) for r in p_uvs]
        pocket = _build_solid_panel_from_grids(
            f"LabCoat_Pocket_{tag}", p_grid, p_uvs, thickness=0.0032,
            mat=mats["coat_pocket"], col=col, wrap_u=False, smooth_angle_deg=44.0,
        )
        lapel_objs.append(pocket)

        welt_nrm = Vector((side * 0.45, -0.89, 0.0)).normalized()
        st = cu.create_stitch_line(f"LabCoat_PocketStitch_{tag}", [p_grid[0][i] for i in range(n_pu)], welt_nrm, stitch_len=0.006, gap_len=0.003, thread_radius=0.0008, col=col)
        st.data.materials.append(mats["coat_cuff"])
        lapel_objs.append(st)

        # STRICT ASYMMETRY (#98): Single black/silver pen clipped in RIGHT (-X) pocket ONLY!
        if side < 0:
            rim_anchor = p_grid[-1][int(n_pu * 0.62)]
            pen_dir = Vector((-0.14, 0.05, 0.988)).normalized()
            pen_bot = rim_anchor - pen_dir * 0.098 + Vector((0.0, 0.002, 0.0))
            pen_top = rim_anchor + pen_dir * 0.036 + Vector((0.0, 0.002, 0.0))

            barrel = cu.create_tube_along_points("LabCoat_Pen_Barrel_R", [pen_bot, pen_top - pen_dir * 0.010], radius=0.0044, sides=12, col=col)
            barrel.data.materials.append(mats["pen_black"])
            cu.unwrap_and_normalize_uv(barrel, 1.0)
            cu.apply_smooth_by_angle(barrel, 40.0, weighted_normal=False)

            plunger = cu.create_tube_along_points(
                "LabCoat_Pen_Clicker_R",
                [pen_top - pen_dir * 0.011, pen_top + pen_dir * 0.004],
                radius=[0.0047, 0.0034], sides=12, col=col,
            )
            plunger.data.materials.append(mats["pen_silver"])
            cu.unwrap_and_normalize_uv(plunger, 1.0)
            cu.apply_smooth_by_angle(plunger, 40.0, weighted_normal=False)

            clip_out = Vector((-0.42, -0.90, 0.0)).normalized()
            c_pts = [
                pen_top - pen_dir * 0.008 + clip_out * 0.0035,
                pen_top - pen_dir * 0.012 + clip_out * 0.0085,
                pen_top - pen_dir * 0.064 + clip_out * 0.0082,
                pen_top - pen_dir * 0.072 + clip_out * 0.0062,
            ]
            clip = cu.create_strap_along_points("LabCoat_Pen_Clip_R", c_pts, [clip_out] * len(c_pts), width=0.0032, thickness=0.0014, col=col)
            clip.data.materials.append(mats["pen_silver"])
            cu.unwrap_and_normalize_uv(clip, 1.0)
            cu.apply_smooth_by_angle(clip, 40.0, weighted_normal=False)
            lapel_objs.extend([barrel, plunger, clip])

    # 4 Matte Bone Placket Buttons stitched on LEFT (+X) front edge ONLY (cap_tris=True -> 0 n-gons!)
    for bz in (0.945, 0.840, 0.735, 0.635):
        bx = _coat_gap_half_x(bz) + 0.018
        loc, nrm, _, _ = coat_bvh.ray_cast(Vector((bx, -0.30, bz)), Vector((0.0, 1.0, 0.0)), 0.38)
        if loc is not None:
            n_out = nrm.normalized() if nrm.y < 0 else Vector((0.0, -1.0, 0.0))
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=16, radius1=0.0074, radius2=0.0072, depth=0.0026)
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0005, segments=1, affect="EDGES", clamp_overlap=True)
            ngons = [f for f in bm.faces if len(f.verts) > 4]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm_mesh = bpy.data.meshes.new(f"LabCoat_Button_{int(bz * 1000)}")
            bm.to_mesh(bm_mesh)
            bm.free()
            btn = bpy.data.objects.new(bm_mesh.name, bm_mesh)
            btn.location = loc + n_out * 0.0016
            btn.rotation_euler = n_out.to_track_quat("Z", "Y").to_euler()
            col.objects.link(btn)
            btn.data.materials.append(mats["button_bone"])
            cu.unwrap_and_normalize_uv(btn, 1.0)
            cu.apply_smooth_by_angle(btn, 42.0, weighted_normal=False)
            lapel_objs.append(btn)

    return lapel_objs, coat_bvh


# ---------------------------------------------------------------------------
# 3. 3/4 White Sleeves + Flattened Double-Folded Cuffs (#75) + RIGHT Armband
# ---------------------------------------------------------------------------

def _sleeve_fold_offset(x_norm: float, theta: float, side: float) -> float:
    """Relaxed flat cotton sleeve folds with crisp diagonal creases (zero bubbly Michelin-man rings!)."""
    phase = 0.0 if side > 0 else 1.42
    under = max(0.0, -math.sin(theta))
    top = max(0.0, math.sin(theta))
    # Gentle natural gravity sag underneath, calm crisp top silhouette (+Z)
    grav_sag = (0.0028 + 0.0052 * _smoothstep(0.10, 0.58, x_norm) * (1.0 - 0.52 * _smoothstep(0.80, 1.0, x_norm))) * (under ** 1.45)
    ease = 0.0086 + 0.0030 * _smoothstep(0.12, 0.45, x_norm) - 0.0032 * _smoothstep(0.75, 1.0, x_norm)

    # Diagonal longitudinal/elbow shear folds rather than round circumferential sausages!
    skew = 1.65 * math.sin(theta + phase) + 0.55 * math.cos(2.0 * theta - phase * 0.6)
    f1 = 0.62 * _pinch_wave(x_norm * 20.0 + skew, 0.78) + 0.38 * math.sin(x_norm * 14.0 - skew * 0.6 + 0.4)
    f2 = _pinch_wave(x_norm * 36.0 + 0.90 * math.cos(theta + 0.6 + phase), 0.76)
    env = _smoothstep(0.08, 0.25, x_norm) * (1.0 - 0.30 * _smoothstep(0.86, 1.0, x_norm))
    folds = env * (0.0022 * f1 + 0.0010 * f2) * (0.60 + 0.50 * (1.0 - top * 0.52))

    # Calm folds slightly inside upper armband band on RIGHT (-X) so band sits crisp & taut
    x_abs = SLEEVE_START_X + (SLEEVE_END_X - SLEEVE_START_X) * x_norm
    armband_damp = 1.0
    if side < 0:
        ab_mid = 0.5 * (ARMBAND_X_START + ARMBAND_X_END)
        in_ab = 1.0 - _smoothstep(0.032, 0.056, abs(x_abs - ab_mid))
        armband_damp = 1.0 - 0.68 * in_ab

    # Tuck slightly beneath flattened cuff beyond x_norm=0.91
    cuff_tuck = -0.0022 * _smoothstep(0.91, 1.0, x_norm)
    return max(0.0046, ease + grav_sag + folds * armband_damp + cuff_tuck)


def build_sleeve_cuff_armband(
    full_bvh: BVHTree, side: float, mats: dict, col: bpy.types.Collection
) -> tuple[list[bpy.types.Object], dict]:
    tag = "L" if side > 0 else "R"
    n_theta = 64
    n_x = 64
    thetas = [2.0 * math.pi * i / n_theta for i in range(n_theta)]

    sample_xs = [0.22 + (0.70 - 0.22) * k / 50.0 for k in range(51)]
    axis_map = _sample_arm_axis(full_bvh, side, sample_xs)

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
        return (0.015, 1.380)

    outer_rings: list[list[Vector]] = []
    v_vals: list[float] = []
    cy_ref, cz_ref = get_axis(0.24)
    for j in range(n_x):
        xn = j / (n_x - 1)
        x = SLEEVE_START_X + (SLEEVE_END_X - SLEEVE_START_X) * xn
        ring = []
        for th in thetas:
            d = _arm_dir_yz(th)
            if x < 0.235:
                # True raglan shoulder dome hugging clavicle, trapezius, & deltoid seamlessly (zero open shoulder gap!)
                t_med = 1.0 - _smoothstep(SLEEVE_START_X, 0.235, x)
                est_r = 0.056 + 0.044 * t_med
                est_z = cz_ref + d.z * est_r
                if d.z > 0.0:
                    # Arch cleanly up over trapezius slope (|X|=0.105 -> Z≈1.430, |X|=0.20 -> Z≈1.425)
                    est_z = min(1.438, max(cz_ref + 0.02, est_z + 0.014 * t_med * d.z))
                est_pos = Vector((side * x, cy_ref + d.y * (0.064 + 0.036 * t_med), est_z))
                loc, nrm, _, _ = full_bvh.find_nearest(est_pos)
                if loc is not None and nrm is not None:
                    out_dir = Vector((side * 0.26 * max(0.0, d.z), d.y, d.z * 0.92)).normalized()
                    nd = nrm.normalized() if nrm.dot(out_dir) > 0.15 else out_dir
                    trap_clear = 0.0024 * _smoothstep(0.30, 0.85, d.z)
                    r_off = 0.0132 + trap_clear + 0.0020 * max(0.0, -d.z)
                    pt = loc + nd * r_off
                else:
                    pt = est_pos + d * 0.0135
                # Smoothly blend into relaxed arm cylinder over x ∈ [0.195, 0.235]
                t_cyl = _smoothstep(0.195, 0.235, x)
                if t_cyl > 0.0:
                    cy_x, cz_x = get_axis(x)
                    rb = _sample_arm_radius(full_bvh, side, x, cy_x, cz_x, th)
                    off = _sleeve_fold_offset(xn, th, side)
                    pt_cyl = Vector((side * x, cy_x, cz_x)) + d * (rb + off)
                    pt = pt.lerp(pt_cyl, t_cyl)
                ring.append(pt)
            else:
                cy_x, cz_x = get_axis(x)
                rb = _sample_arm_radius(full_bvh, side, x, cy_x, cz_x, th)
                off = _sleeve_fold_offset(xn, th, side)
                ring.append(Vector((side * x, cy_x, cz_x)) + d * (rb + off))
        outer_rings.append(ring)
        v_vals.append(xn)

    # Smooth shoulder dome transition + enforce >= +11.5 mm clearance over shoulder skin
    for j in range(min(22, n_x)):
        for _ in range(3):
            rc = outer_rings[j]
            outer_rings[j] = [
                rc[(i - 1) % n_theta] * 0.25 + rc[i] * 0.50 + rc[(i + 1) % n_theta] * 0.25
                for i in range(n_theta)
            ]
        for i in range(n_theta):
            p = outer_rings[j][i]
            loc, nrm, _, _ = full_bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                nn = nrm.normalized()
                if (p - loc).dot(nn) < 0.0115:
                    outer_rings[j][i] = loc + nn * 0.0115

    # Turned-under inner start/end return rings
    in_start = [outer_rings[0][i] + Vector((side * 0.008, 0.0, 0.0)) - _arm_dir_yz(thetas[i]) * 0.005 for i in range(n_theta)]
    in_end = [outer_rings[-1][i] - Vector((side * 0.005, 0.0, 0.0)) - _arm_dir_yz(thetas[i]) * 0.005 for i in range(n_theta)]
    u_vals = [i / float(n_theta) for i in range(n_theta + 1)]
    sleeve = _build_closed_tube_uv_shell(
        f"LabCoat_Sleeve_{tag}",
        [in_start] + outer_rings + [in_end],
        u_vals, [0.0] + v_vals + [1.0],
        mats["coat_sleeve"], col, cap_start=True, cap_end=True, smooth_angle_deg=None,
    )
    sleeve_bvh = cu.build_bvh_from_object(sleeve, evaluated=False)
    objs: list[bpy.types.Object] = [sleeve]

    # Crisp FLATTENED Asymmetric Double-Folded Cuff (exact Marcus Wave 4 #75 lesson!)
    cuff_rings: list[list[Vector]] = []
    cuff_v: list[float] = []
    phase_c = 0.25 if side > 0 else 1.85
    profile = [
        (0.015, 0.0040),
        (0.000, 0.0060),
        (0.018, 0.0090),
        (0.045, 0.0102),
        (0.115, 0.0104),
        (0.245, 0.0103),
        (0.365, 0.0099),
        (0.425, 0.0095),
        (0.448, 0.0068),
        (0.468, 0.0060),
        (0.486, 0.0070),
        (0.515, 0.0088),
        (0.565, 0.0094),
        (0.680, 0.0092),
        (0.810, 0.0089),
        (0.925, 0.0086),
        (0.975, 0.0080),
        (0.998, 0.0060),
        (0.996, 0.0038),
        (0.960, 0.0024),
        (0.800, 0.0020),
        (0.580, 0.0018),
        (0.340, 0.0018),
        (0.130, 0.0024),
        (0.040, 0.0032),
    ]
    for k, (ua, r_bulge) in enumerate(profile):
        is_outer = (r_bulge >= 0.0064)
        edge_calm = _smoothstep(0.00, 0.09, ua) * _smoothstep(1.00, 0.90, ua)
        ring_c = []
        for th in thetas:
            skew = (0.0014 * math.sin(th + phase_c) + 0.0006 * math.cos(th * 2.0 - phase_c)) * (0.25 + 0.75 * math.sin(ua * math.pi))
            x = max(CUFF_X_START, min(CUFF_X_END, CUFF_X_START + (CUFF_X_END - CUFF_X_START) * ua + skew))
            cy, cz = get_axis(x)
            rb = _sample_arm_radius(full_bvh, side, x, cy, cz, th)
            if is_outer:
                cr1 = _pinch_wave(th * 4.0 + ua * 3.2 + phase_c, 0.60)
                cr2 = math.sin(th * 7.0 - ua * 5.0 - phase_c)
                crinkle = (0.00055 * cr1 + 0.00028 * cr2) * (0.35 + 0.65 * edge_calm)
                under_c = 0.0009 * max(0.0, -math.sin(th))
            else:
                crinkle = 0.00010 * math.sin(th * 4.0 + phase_c)
                under_c = 0.0
            ring_c.append(Vector((side * x, cy, cz)) + _arm_dir_yz(th) * (rb + r_bulge + crinkle + under_c))
        cuff_rings.append(ring_c)
        cuff_v.append(k / float(len(profile)))
    cuff_rings.append(list(cuff_rings[0]))
    cuff_v.append(1.0)
    cuff = _build_closed_tube_uv_shell(
        f"LabCoat_Cuff_{tag}", cuff_rings, u_vals, cuff_v,
        mats["coat_cuff"], col, cap_start=False, cap_end=False, smooth_angle_deg=42.0,
    )
    cu.sanitize_mesh(cuff, merge_dist=1e-4, apply_scale=True, remove_unused_materials=True)
    objs.append(cuff)

    info = {
        "sleeve_x_span_m": [round(side * SLEEVE_START_X, 4), round(side * SLEEVE_END_X, 4)],
        "cuff_x_span_m": [round(side * CUFF_X_START, 4), round(side * CUFF_X_END, 4)],
        "cuff_outer_radius_mid_m": round(float(sum((p - Vector((side * 0.505, *get_axis(0.505)))).length for p in cuff_rings[12]) / n_theta), 4),
    }

    # STRICT ASYMMETRY (#98): Bright weathered yellow 'REYES' armband on RIGHT (-X) upper sleeve ONLY!
    # Closed toroidal cross-section loop -> 0 non-manifold edges!
    if side < 0:
        ab_rings: list[list[Vector]] = []
        ab_vs: list[float] = []
        ab_profile = [
            # Outer visible fabric band (v=0 distal -0.338 -> v=1 proximal -0.272)
            (0.00, 0.0006),
            (0.02, 0.0032),
            (0.07, 0.0036),
            (0.22, 0.0030),
            (0.50, 0.0029),
            (0.78, 0.0030),
            (0.93, 0.0036),
            (0.98, 0.0032),
            (1.00, 0.0006),
            # Inner sleeve-facing return closing the band watertight!
            (0.98, -0.0004),
            (0.50, -0.0004),
            (0.02, -0.0004),
        ]
        for va, r_add in ab_profile:
            x = ARMBAND_X_END + (ARMBAND_X_START - ARMBAND_X_END) * va
            cy, cz = get_axis(x)
            ring_a = []
            for th in thetas:
                d = _arm_dir_yz(th)
                loc, _, _, _ = sleeve_bvh.ray_cast(Vector((side * x, cy, cz)) + d * 0.20, -d, 0.20)
                if loc is not None:
                    rs = (loc - Vector((side * x, cy, cz))).dot(d)
                else:
                    rs = _sample_arm_radius(full_bvh, side, x, cy, cz, th) + 0.011
                velcro_bump = 0.0014 * _smoothstep(0.18, 0.06, abs(_ang_diff(th, 1.5 * math.pi))) if r_add > 0.002 else 0.0
                ring_a.append(Vector((side * x, cy, cz)) + d * (rs + r_add + velcro_bump))
            ab_rings.append(ring_a)
            ab_vs.append(va)
        ab_rings.append(list(ab_rings[0]))
        ab_vs.append(0.0)
        ab_u = [i / float(n_theta) for i in range(n_theta + 1)]
        armband = _build_closed_tube_uv_shell(
            "Armband_REYES_R", ab_rings, ab_u, ab_vs,
            mats["armband"], col, cap_start=False, cap_end=False, smooth_angle_deg=48.0,
        )
        cu.sanitize_mesh(armband, merge_dist=1e-4, apply_scale=True, remove_unused_materials=True)
        objs.append(armband)
        info["armband_reyes_x_span_m"] = [round(-ARMBAND_X_END, 4), round(-ARMBAND_X_START, 4)]
        info["armband_width_cm"] = round((ARMBAND_X_END - ARMBAND_X_START) * 100.0, 2)

    return objs, info


# ---------------------------------------------------------------------------
# 4. Bare Forearms (RIGHT Tattooed / LEFT Clean) + LEFT Wristwatch (#98)
# ---------------------------------------------------------------------------

def build_forearm_and_watch(
    full_bvh: BVHTree, side: float, mats: dict, col: bpy.types.Collection
) -> tuple[list[bpy.types.Object], dict]:
    tag = "L" if side > 0 else "R"
    n_theta = 48
    n_x = 34
    thetas = [2.0 * math.pi * i / n_theta for i in range(n_theta)]
    sample_xs = [FOREARM_X_START - 0.01 + (FOREARM_X_END + 0.01 - (FOREARM_X_START - 0.01)) * k / 36.0 for k in range(37)]
    axis_map = _sample_arm_axis(full_bvh, side, sample_xs)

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
        return (0.014, 1.380)

    rings: list[list[Vector]] = []
    v_vals: list[float] = []
    for j in range(n_x):
        xn = j / (n_x - 1)
        x = FOREARM_X_START + (FOREARM_X_END - FOREARM_X_START) * xn
        cy, cz = get_axis(x)
        ring = []
        for th in thetas:
            rb = _sample_arm_radius(full_bvh, side, x, cy, cz, th)
            # Subtle feminine lean forearm anatomy: brachioradialis fullness near cuff + ulnar styloid near wrist
            muscle = 0.0012 * (1.0 - _smoothstep(0.0, 0.55, xn)) * max(0.0, math.sin(th - 0.35))
            styloid = 0.0012 * math.exp(-((xn - 0.85) / 0.08) ** 2) * math.exp(-(_ang_diff(th, math.pi * 0.62) / 0.48) ** 2)
            tendon = 0.00035 * math.exp(-(_ang_diff(th, math.pi * 0.52) / 0.14) ** 2) * _smoothstep(0.55, 0.90, xn)
            # Gentle tuck inside fingerless glove cuff past |X| = 0.684
            glove_tuck = -0.0014 * _smoothstep(0.684, 0.695, x)
            ring.append(Vector((side * x, cy, cz)) + _arm_dir_yz(th) * (rb + 0.0014 + muscle + styloid + tendon + glove_tuck))
        rings.append(ring)
        v_vals.append(xn)

    for j in range(n_x):
        rc = rings[j]
        rings[j] = [rc[(i - 1) % n_theta] * 0.20 + rc[i] * 0.60 + rc[(i + 1) % n_theta] * 0.20 for i in range(n_theta)]

    u_vals = [i / float(n_theta) for i in range(n_theta + 1)]
    skin_mat = mats["skin_tattoo_r"] if side < 0 else mats["skin_bare_l"]
    forearm = _build_closed_tube_uv_shell(
        f"Forearm_Bare_{tag}", rings, u_vals, v_vals,
        skin_mat, col, cap_start=True, cap_end=True, smooth_angle_deg=None,
    )
    objs: list[bpy.types.Object] = [forearm]

    cy_w, cz_w = get_axis(WATCH_X_CENTER)
    r_w_pts = rings[-6]
    wrist_rad_avg = sum((p - Vector((side * WATCH_X_CENTER, cy_w, cz_w))).length for p in r_w_pts) / n_theta
    info = {
        "forearm_x_span_m": [round(side * FOREARM_X_START, 4), round(side * FOREARM_X_END, 4)],
        "exposed_skin_x_span_m": [round(side * CUFF_X_END, 4), round(side * 0.685, 4)],
        "has_tattoos": (side < 0),
        "wrist_center_m": [round(side * WATCH_X_CENTER, 4), round(cy_w, 4), round(cz_w, 4)],
        "wrist_radius_avg_m": round(wrist_rad_avg, 4),
    }

    if side > 0:
        f_bvh = cu.build_bvh_from_object(forearm, evaluated=False)
        watch_objs = _build_tactical_wristwatch(f_bvh, get_axis, mats, col)
        objs.extend(watch_objs)
        info["watch_x_span_m"] = [round(WATCH_X_CENTER - WATCH_STRAP_WIDTH * 0.5, 4), round(WATCH_X_CENTER + WATCH_STRAP_WIDTH * 0.5, 4)]

    return objs, info


def _build_tactical_wristwatch(
    forearm_bvh: BVHTree, get_axis, mats: dict, col: bpy.types.Collection
) -> list[bpy.types.Object]:
    """Detailed matte-black tactical chronograph wristwatch on LEFT (+X) wrist at X=0.660 m."""
    objs: list[bpy.types.Object] = []
    cx = WATCH_X_CENTER
    cy, cz = get_axis(cx)
    n_th = 56
    thetas = [2.0 * math.pi * i / n_th for i in range(n_th)]

    # 1. Closed watertight ribbed silicone/resin strap (0 non-manifold edges!)
    x0 = cx - WATCH_STRAP_WIDTH * 0.5
    x1 = cx + WATCH_STRAP_WIDTH * 0.5
    strap_prof = [
        (0.00, 0.0005),
        (0.06, 0.0032),
        (0.22, 0.0035),
        (0.50, 0.0034),
        (0.78, 0.0035),
        (0.94, 0.0032),
        (1.00, 0.0005),
        # Inner return loop closing strap manifold
        (0.94, 0.0001),
        (0.50, 0.0001),
        (0.06, 0.0001),
    ]
    s_rings: list[list[Vector]] = []
    s_vs: list[float] = []
    for va, r_off in strap_prof:
        x = x0 + (x1 - x0) * va
        cy_x, cz_x = get_axis(x)
        ring = []
        for th in thetas:
            d = _arm_dir_yz(th)
            loc, _, _, _ = forearm_bvh.ray_cast(Vector((x, cy_x, cz_x)) + d * 0.12, -d, 0.12)
            rf = (loc - Vector((x, cy_x, cz_x))).dot(d) if loc is not None else 0.021
            rib = 0.00065 * max(0.0, math.sin(th * 22.0)) if r_off > 0.002 else 0.0
            dorsal_pad = 0.0016 * math.exp(-(_ang_diff(th, math.pi * 0.5) / 0.45) ** 2) if r_off > 0.002 else 0.0
            ring.append(Vector((x, cy_x, cz_x)) + d * (rf + r_off + rib + dorsal_pad))
        s_rings.append(ring)
        s_vs.append(va)
    s_rings.append(list(s_rings[0]))
    s_vs.append(0.0)

    strap = _build_closed_tube_uv_shell(
        "Watch_Strap_L", s_rings, [i / float(n_th) for i in range(n_th + 1)], s_vs,
        mats["watch_black"], col, cap_start=False, cap_end=False, smooth_angle_deg=42.0,
    )
    cu.sanitize_mesh(strap, merge_dist=1e-4, apply_scale=True, remove_unused_materials=True)
    objs.append(strap)

    loc_top, _, _, _ = forearm_bvh.ray_cast(Vector((cx, cy, cz + 0.12)), Vector((0.0, 0.0, -1.0)), 0.14)
    z_top = loc_top.z if loc_top is not None else (cz + 0.020)
    case_center = Vector((cx, cy, z_top + 0.0056))

    # 2. Watch case (beveled round tactical resin housing, cap_tris=True -> 0 n-gons!)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=32,
        radius1=0.0176, radius2=0.0190, depth=0.0086,
        matrix=Matrix.Translation((0.0, 0.0, 0.0)),
    )
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=32,
        radius1=0.0188, radius2=0.0174, depth=0.0028,
        matrix=Matrix.Translation((0.0, 0.0, 0.0050)),
    )
    for sy in (-1.0, 1.0):
        for sx in (-1.0, 1.0):
            bmesh.ops.create_cube(
                bm, size=1.0,
                matrix=Matrix.Translation((sx * 0.0082, sy * 0.0168, -0.0024))
                @ Matrix.Rotation(math.radians(sy * 20.0), 4, "X")
                @ Matrix.Diagonal((0.0040, 0.0082, 0.0068, 1.0)),
            )
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0007, segments=1, affect="EDGES", clamp_overlap=True)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    c_mesh = bpy.data.meshes.new("Watch_Case_L")
    bm.to_mesh(c_mesh)
    bm.free()
    case = bpy.data.objects.new("Watch_Case_L", c_mesh)
    case.location = case_center
    col.objects.link(case)
    case.data.materials.append(mats["watch_black"])
    cu.unwrap_and_normalize_uv(case, 1.0)
    cu.apply_smooth_by_angle(case, 42.0, weighted_normal=False)
    objs.append(case)

    # 3. Recessed closed Watch Dial disk (thin closed cap_tris cylinder -> 0 non-manifold, 0 n-gons!)
    bm_d = bmesh.new()
    bmesh.ops.create_cone(
        bm_d, cap_ends=True, cap_tris=True, segments=32,
        radius1=0.0154, radius2=0.0154, depth=0.0006,
        matrix=Matrix.Translation((0.0, 0.0, -0.0003)),
    )
    uv_d = bm_d.loops.layers.uv.new("UVMap")
    for f in bm_d.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_d].uv = (0.5 + co.x / 0.031, 0.5 - co.y / 0.031)
    bmesh.ops.recalc_face_normals(bm_d, faces=bm_d.faces)
    dm = bpy.data.meshes.new("Watch_Dial_L")
    bm_d.to_mesh(dm)
    bm_d.free()
    dial = bpy.data.objects.new("Watch_Dial_L", dm)
    dial.location = case_center + Vector((0.0, 0.0, 0.00675))
    col.objects.link(dial)
    dial.data.materials.append(mats["watch_dial"])
    objs.append(dial)

    # 4. 3D Metallic Watch Hands + Crown + 2 Side Pushers + Underside Tang Buckle
    bm_m = bmesh.new()
    bmesh.ops.create_cube(
        bm_m, size=1.0,
        matrix=Matrix.Translation((0.0, 0.0, 0.0072)) @ Matrix.Rotation(math.radians(52.0), 4, "Z")
        @ Matrix.Translation((0.0, 0.0040, 0.0)) @ Matrix.Diagonal((0.0014, 0.0085, 0.0005, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_m, size=1.0,
        matrix=Matrix.Translation((0.0, 0.0, 0.0075)) @ Matrix.Rotation(math.radians(-58.0), 4, "Z")
        @ Matrix.Translation((0.0, 0.0055, 0.0)) @ Matrix.Diagonal((0.0010, 0.0122, 0.0004, 1.0)),
    )
    bmesh.ops.create_cone(bm_m, cap_ends=True, cap_tris=True, segments=12, radius1=0.0013, radius2=0.0011, depth=0.0012, matrix=Matrix.Translation((0.0, 0.0, 0.0075)))
    for py, pr, pd in [(0.0, 0.0026, 0.0038), (0.0082, 0.0016, 0.0028), (-0.0082, 0.0016, 0.0028)]:
        bmesh.ops.create_cone(
            bm_m, cap_ends=True, cap_tris=True, segments=12, radius1=pr, radius2=pr, depth=pd,
            matrix=Matrix.Translation((0.0195, py, 0.0005)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
        )
    bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
    mm = bpy.data.meshes.new("Watch_Hardware_L")
    bm_m.to_mesh(mm)
    bm_m.free()
    hw = bpy.data.objects.new("Watch_Hardware_L", mm)
    hw.location = case_center
    col.objects.link(hw)
    hw.data.materials.append(mats["watch_metal"])
    cu.unwrap_and_normalize_uv(hw, 1.0)
    cu.apply_smooth_by_angle(hw, 42.0, weighted_normal=False)
    objs.append(hw)

    loc_bot, _, _, _ = forearm_bvh.ray_cast(Vector((cx, cy, cz - 0.12)), Vector((0.0, 0.0, 1.0)), 0.14)
    z_bot = loc_bot.z if loc_bot is not None else (cz - 0.020)
    bkl = cu.create_buckle("Watch_Buckle_L", width=0.023, length=0.014, thickness=0.0042, location=(cx, cy, z_bot - 0.0040), rotation=(math.pi * 0.5, 0.0, math.pi * 0.5), col=col)
    bkl.data.materials.append(mats["watch_metal"])
    cu.unwrap_and_normalize_uv(bkl, 1.0)
    cu.apply_smooth_by_angle(bkl, 42.0, weighted_normal=False)
    objs.append(bkl)

    # 5. Subtle clear crystal lens (cap_tris=True -> 0 n-gons!)
    bm_g = bmesh.new()
    bmesh.ops.create_cone(
        bm_g, cap_ends=True, cap_tris=True, segments=32,
        radius1=0.0156, radius2=0.0154, depth=0.0008,
        matrix=Matrix.Translation((0.0, 0.0, 0.0080)),
    )
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    gm = bpy.data.meshes.new("Watch_Glass_L")
    bm_g.to_mesh(gm)
    bm_g.free()
    glass = bpy.data.objects.new("Watch_Glass_L", gm)
    glass.location = case_center
    col.objects.link(glass)
    glass.data.materials.append(mats["watch_glass"])
    cu.unwrap_and_normalize_uv(glass, 1.0)
    cu.apply_smooth_by_angle(glass, 42.0, weighted_normal=False)
    objs.append(glass)

    return objs


# ---------------------------------------------------------------------------
# Clearance Measurements for Downstream Wave 2/3 Metadata
# ---------------------------------------------------------------------------

def measure_coat_profile(coat_obj: bpy.types.Object) -> dict:
    """Export coat torso & skirt cross-section bounds for harness, backpack & pants fitting."""
    bvh = cu.build_bvh_from_object(coat_obj, evaluated=False)
    slices = {}
    for z in [0.58, 0.65, 0.72, 0.80, 0.88, 0.96, 1.04, 1.12, 1.20, 1.28, 1.36, 1.41]:
        pts = [coat_obj.matrix_world @ v.co for v in coat_obj.data.vertices if abs((coat_obj.matrix_world @ v.co).z - z) < 0.018]
        if pts:
            slices[f"z_{z:.2f}"] = {
                "x_min_m": round(min(p.x for p in pts), 4),
                "x_max_m": round(max(p.x for p in pts), 4),
                "y_front_m": round(min(p.y for p in pts), 4),
                "y_back_m": round(max(p.y for p in pts), 4),
            }
    del bvh
    return slices


def check_bvh_clearance(obj: bpy.types.Object, target_bvh: BVHTree, label: str, max_sample: int = 2000) -> dict:
    """Report signed radial/normal clearance of mesh vertices against reference BVH."""
    mw = obj.matrix_world
    verts = obj.data.vertices
    step = max(1, len(verts) // max_sample)
    dists = []
    neg = 0
    for i in range(0, len(verts), step):
        wp = mw @ verts[i].co
        loc, nrm, _, _ = target_bvh.find_nearest(wp)
        if loc is None or nrm is None:
            continue
        sd = (wp - loc).dot(nrm.normalized())
        dists.append(sd * 1000.0)
        if sd < -0.0005:
            neg += 1
    if not dists:
        return {"label": label, "sampled": 0}
    dists.sort()
    return {
        "label": label,
        "sampled": len(dists),
        "min_mm": round(dists[0], 2),
        "p05_mm": round(dists[int(0.05 * (len(dists) - 1))], 2),
        "median_mm": round(dists[len(dists) // 2], 2),
        "max_mm": round(dists[-1], 2),
        "neg_count": neg,
    }


def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    bp = cu.load_blueprint()
    col = cu.ensure_collection(COL_NAME)

    full_bvh, torso_bvh, _bones = load_base_body_bvhs()
    mats = create_materials(bp)

    scrubs_objs, scrubs_bvh = build_scrubs(torso_bvh, mats, col)
    coat_objs, coat_bvh = build_labcoat_body(torso_bvh, full_bvh, scrubs_bvh, mats, col)
    arm_l_objs, arm_l_info = build_sleeve_cuff_armband(full_bvh, +1.0, mats, col)
    arm_r_objs, arm_r_info = build_sleeve_cuff_armband(full_bvh, -1.0, mats, col)
    fore_l_objs, fore_l_info = build_forearm_and_watch(full_bvh, +1.0, mats, col)
    fore_r_objs, fore_r_info = build_forearm_and_watch(full_bvh, -1.0, mats, col)

    all_objs = scrubs_objs + coat_objs + arm_l_objs + arm_r_objs + fore_l_objs + fore_r_objs
    for o in all_objs:
        cu.sanitize_mesh(o, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)

    # Clearances
    clearances = {
        "scrubs_vs_body": check_bvh_clearance(scrubs_objs[0], torso_bvh, "Scrubs_Torso vs BaseBody torso"),
        "coat_vs_scrubs": check_bvh_clearance(coat_objs[0], scrubs_bvh, "LabCoat_Body vs Scrubs_Torso"),
        "coat_vs_body": check_bvh_clearance(coat_objs[0], full_bvh, "LabCoat_Body vs full BaseBody"),
        "arm_l_cuff_vs_body": check_bvh_clearance(arm_l_objs[1], full_bvh, "LabCoat_Cuff_L vs BaseBody"),
        "arm_r_cuff_vs_body": check_bvh_clearance(arm_r_objs[1], full_bvh, "LabCoat_Cuff_R vs BaseBody"),
    }

    # Pack all generated PBR textures into the .blend file so it is portable & self-contained
    bpy.ops.file.pack_all()
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    mesh_stats = {}
    tot_v = tot_p = 0
    for o in all_objs:
        v = len(o.data.vertices)
        p = len(o.data.polygons)
        tot_v += v
        tot_p += p
        mesh_stats[o.name] = {"verts": v, "polys": p, "materials": [m.name for m in o.data.materials if m]}

    meta = {
        "part": "02_scrubs_labcoat_arms",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "asymmetry_verified_rule_98": {
            "right_neg_x": {
                "armband_reyes": "Armband_REYES_R",
                "armband_x_span_m": [-ARMBAND_X_END, -ARMBAND_X_START],
                "forearm_tattoos": True,
                "pocket_pen": "LabCoat_Pen_Barrel_R",
                "wristwatch": None,
            },
            "left_pos_x": {
                "armband_reyes": None,
                "forearm_tattoos": False,
                "pocket_pen": None,
                "wristwatch": "Watch_Case_L",
                "watch_x_span_m": [round(WATCH_X_CENTER - WATCH_STRAP_WIDTH * 0.5, 4), round(WATCH_X_CENTER + WATCH_STRAP_WIDTH * 0.5, 4)],
            },
        },
        "coat_z_span_m": [0.565, 1.440],
        "coat_rear_vent_z_m": [0.565, 0.885],
        "coat_front_gap_half_x_m": {"hem_0.56": 0.108, "waist_1.02": 0.077, "chest_1.24": 0.079},
        "coat_profile_slices_m": measure_coat_profile(coat_objs[0]),
        "arms": {"L": arm_l_info, "R": arm_r_info},
        "forearms": {"L": fore_l_info, "R": fore_r_info},
        "clearances": clearances,
        "totals": {"objects": len(all_objs), "verts": tot_v, "polys": tot_p},
        "mesh_stats": mesh_stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_scrubs_labcoat_arms] Saved {OUT_BLEND} ({len(all_objs)} objs, {tot_v}v, {tot_p}p)")
    for k, v in clearances.items():
        print(f"  CLEARANCE {k}: {v}")


if __name__ == "__main__":
    main()
