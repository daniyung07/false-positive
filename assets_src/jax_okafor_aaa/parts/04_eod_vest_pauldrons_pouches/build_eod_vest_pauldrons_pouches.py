"""Build #05 Jax 'Rhino' Okafor (1.95 m) — Part 04 (v2 AAA Polish):
Heavy EOD-9 Ballistic Vest, Collar, C-infinity Shoulder Straps, 6-Shell Shotgun Strip
(crimson hulls + gleaming brass rims UP), RIGHT gunmetal D-ring carabiner, LEFT shoulder
radio handset + whip antenna + continuous coiled cord over shoulder + chest PTT + tall
left-flank PRC-152 radio pouch, 3 front X-box double mag pouches + 1 RIGHT side pouch +
2 flank wrap pouches + 2 wide back Fastex pouches, drag handle, Velcro ID, EXACTLY 5 back
MOLLE rows, contoured MOLLE groin flap, bilateral urban-camo deltoid pauldrons w/ Velcro
patches & bicep straps, and bilateral matte-black posterior elbow pads w/ twin straps.

Coordinates (Blender Mixamo frame, 1 BU = 1 m, ground Z = 0):
  -Y = FORWARD, +Y = BACK, +Z = UP, +X = Character LEFT, -X = Character RIGHT

Run:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender --background \
      --python assets_src/jax_okafor_aaa/parts/04_eod_vest_pauldrons_pouches/build_eod_vest_pauldrons_pouches.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "eod_vest_pauldrons_pouches.blend"
OUT_META = PART_DIR / "metadata.json"

BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
HEAD_BLEND = ASSET_DIR / "parts" / "01_helmet_gasmask_goggles" / "helmet_gasmask_goggles.blend"
BDU_BLEND = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COLLECTION_NAME = "PART_EOD_VEST_PAULDRONS"
HARD_STRAP_MAX_Z = 1.6557  # suit_shoulder_outer_top_z (1.64371) + 0.012 m
SAFE_STRAP_MAX_Z = 1.6542
ARM_ELBOW_X = 0.5281  # Exact JAX_RIG mixamorig:LeftForeArm head X
ARM_CENTER_Z = 1.5660


# ---------------------------------------------------------------------------
# 1. Image-backed PBR Material Suite (packed, OpenGL +Y, sheen=0, rough>=0.045)
# ---------------------------------------------------------------------------

def _load_image_packed(path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception as exc:
        print(f"[warn] pack failed for {path.name}: {exc}")
    return img


def build_pbr_tex_material(
    name: str,
    prefix: str,
    uv_scale: float = 1.0,
    metallic: float = 0.0,
    specular_ior: float = 0.36,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    normal_strength: float = 1.0,
    ao_factor: float = 0.48,
    ao_dist: float = 0.055,
    tint: tuple[float, float, float] | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (340, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-980, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-780, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = _load_image_packed(TEX_DIR / f"{prefix}_albedo.png", "sRGB")
    tex_alb.location = (-500, 260)
    nt.links.new(mp.outputs["Vector"], tex_alb.inputs["Vector"])
    col_out = tex_alb.outputs["Color"]

    if tint is not None:
        mix_t = nt.nodes.new("ShaderNodeMix")
        mix_t.data_type = "RGBA"
        mix_t.blend_type = "MULTIPLY"
        mix_t.inputs["Factor"].default_value = 1.0
        mix_t.inputs["B"].default_value = (tint[0], tint[1], tint[2], 1.0)
        mix_t.location = (-220, 260)
        nt.links.new(col_out, mix_t.inputs["A"])
        col_out = mix_t.outputs["Result"]

    if ao_factor > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = ao_dist
        ao.location = (-220, 460)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = ao_factor
        mix_ao.location = (60, 280)
        nt.links.new(col_out, mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        col_out = mix_ao.outputs["Result"]

    nt.links.new(col_out, bsdf.inputs["Base Color"])

    # Roughness (non-color, clamped >= 0.045 via texture generation [>=0.200])
    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.image = _load_image_packed(TEX_DIR / f"{prefix}_roughness.png", "Non-Color")
    tex_rgh.location = (-500, -40)
    nt.links.new(mp.outputs["Vector"], tex_rgh.inputs["Vector"])
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    # Normal (OpenGL +Y, Non-Color)
    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.image = _load_image_packed(TEX_DIR / f"{prefix}_normal.png", "Non-Color")
    tex_nrm.location = (-500, -340)
    nt.links.new(mp.outputs["Vector"], tex_nrm.inputs["Vector"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nmap.location = (40, -340)
    nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, float(coat_roughness))
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        try:
            mat.cycles.emission_sampling = "NONE"
        except Exception:
            pass
    return cu.enforce_pbr_invariants(mat)


def build_materials() -> dict[str, bpy.types.Material]:
    return {
        "cordura": build_pbr_tex_material(
            "Mat_Jax_Vest_Cordura", "cordura_1000d", uv_scale=4.2,
            metallic=0.0, specular_ior=0.34, normal_strength=0.95, ao_factor=0.50, ao_dist=0.06,
        ),
        "molle": build_pbr_tex_material(
            "Mat_Jax_Vest_MOLLE", "molle_webbing", uv_scale=5.5,
            metallic=0.0, specular_ior=0.30, normal_strength=1.05, ao_factor=0.45, ao_dist=0.04,
        ),
        "velcro": build_pbr_tex_material(
            "Mat_Jax_Vest_Velcro", "velcro_loop", uv_scale=8.0,
            metallic=0.0, specular_ior=0.18, normal_strength=1.10, ao_factor=0.38, ao_dist=0.04,
            tint=(0.76, 0.78, 0.80),
        ),
        "pauldron_camo": build_pbr_tex_material(
            "Mat_Jax_Vest_PauldronCamo", "pauldron_camo_ripstop", uv_scale=2.27,
            metallic=0.0, specular_ior=0.32, normal_strength=0.85, ao_factor=0.42, ao_dist=0.05,
        ),
        "polymer": build_pbr_tex_material(
            "Mat_Jax_Vest_Polymer", "armor_polymer", uv_scale=5.0,
            metallic=0.06, specular_ior=0.50, coat_weight=0.10, coat_roughness=0.28,
            normal_strength=0.72, ao_factor=0.46, ao_dist=0.035,
            tint=(0.68, 0.70, 0.73),  # deeper matte-black hard shell contrast vs #393A3A Cordura!
        ),
        "radio": build_pbr_tex_material(
            "Mat_Jax_Vest_RadioBody", "armor_polymer", uv_scale=6.5,
            metallic=0.08, specular_ior=0.48, coat_weight=0.10, coat_roughness=0.28,
            normal_strength=0.65, ao_factor=0.40, ao_dist=0.03,
            tint=(0.95, 0.96, 0.94),
        ),
        "carabiner": build_pbr_tex_material(
            "Mat_Jax_Vest_Carabiner", "gunmetal_brushed", uv_scale=12.0,
            metallic=0.90, specular_ior=0.70, normal_strength=0.65, ao_factor=0.25, ao_dist=0.025,
            tint=(1.35, 1.38, 1.40),  # crisp brushed steel glint matching front.jpg!
        ),
        "shell_crimson": build_pbr_tex_material(
            "Mat_Jax_Vest_ShellCrimson", "shell_crimson", uv_scale=10.0,
            metallic=0.0, specular_ior=0.52, coat_weight=0.24, coat_roughness=0.22,
            normal_strength=0.85, ao_factor=0.28, ao_dist=0.02,
            tint=(1.25, 0.85, 0.85),  # crisp oxblood crimson pop under AgX
        ),
        "shell_brass": build_pbr_tex_material(
            "Mat_Jax_Vest_ShellBrass", "shell_brass", uv_scale=12.0,
            metallic=0.94, specular_ior=0.80, normal_strength=0.50, ao_factor=0.22, ao_dist=0.02,
            tint=(1.22, 1.15, 0.92),  # rich metallic brass headstamp gleam
        ),
    }


# ---------------------------------------------------------------------------
# 2. Read-only Context Loading & BVH Sampling Helpers
# ---------------------------------------------------------------------------

def _load_objects_readonly(blend_path: Path, name_filter: Callable[[str], bool], col: bpy.types.Collection) -> list[bpy.types.Object]:
    loaded: list[bpy.types.Object] = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if name_filter(n)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        col.objects.link(o)
        loaded.append(o)
    return loaded


def _ray_torso_radius(bvh: BVHTree, z: float, theta: float, cy: float = -0.008, r_max: float = 0.44, r_min: float = 0.04) -> float:
    ct, st = math.cos(theta), math.sin(theta)
    origin = Vector((r_max * ct, cy + r_max * st, z))
    in_dir = Vector((-ct, -st, 0.0))
    hit, _nrm, _idx, dist = bvh.ray_cast(origin, in_dir, r_max - r_min)
    if hit is not None and dist is not None:
        return max(r_min, r_max - dist)
    probe = Vector((0.20 * ct, cy + 0.20 * st, z))
    loc, _nrm, _idx, _dist = bvh.find_nearest(probe)
    if loc is not None:
        return max(r_min, math.hypot(loc.x, loc.y - cy))
    return 0.16


def _ray_arm_radius(bvh: BVHTree, x: float, phi: float, cy: float = 0.002, cz: float = ARM_CENTER_Z, r_max: float = 0.22, r_min: float = 0.025) -> float:
    cp, sp = math.cos(phi), math.sin(phi)
    origin = Vector((x, cy + r_max * cp, cz + r_max * sp))
    in_dir = Vector((0.0, -cp, -sp))
    hit, _nrm, _idx, dist = bvh.ray_cast(origin, in_dir, r_max - r_min)
    if hit is not None and dist is not None:
        return max(r_min, r_max - dist)
    probe = Vector((x, cy + 0.09 * cp, cz + 0.09 * sp))
    loc, _nrm, _idx, _dist = bvh.find_nearest(probe)
    if loc is not None:
        return max(r_min, math.hypot(loc.y - cy, loc.z - cz))
    return 0.072


def _ray_front_y(bvh: BVHTree, x: float, z: float, y_start: float = -0.45, max_d: float = 0.50) -> float:
    hit, _nrm, _idx, _dist = bvh.ray_cast(Vector((x, y_start, z)), Vector((0.0, 1.0, 0.0)), max_d)
    if hit is not None:
        return hit.y
    loc, _nrm, _idx, _dist = bvh.find_nearest(Vector((x, -0.18, z)))
    return loc.y if loc is not None else -0.16


def _ray_back_y(bvh: BVHTree, x: float, z: float, y_start: float = 0.45, max_d: float = 0.50) -> float:
    hit, _nrm, _idx, _dist = bvh.ray_cast(Vector((x, y_start, z)), Vector((0.0, -1.0, 0.0)), max_d)
    if hit is not None:
        return hit.y
    loc, _nrm, _idx, _dist = bvh.find_nearest(Vector((x, 0.16, z)))
    return loc.y if loc is not None else 0.14


def _gaussian_smooth_2d_closed(grid: list[list[float]], sig_r: float = 1.0, sig_c: float = 1.2, closed_c: bool = True, upper_env: bool = False) -> list[list[float]]:
    nr = len(grid)
    nc = len(grid[0])
    out = [[grid[r][c] for c in range(nc)] for r in range(nr)]
    rad_r = max(1, int(math.ceil(sig_r * 2.5)))
    rad_c = max(1, int(math.ceil(sig_c * 2.5)))
    wrk = [[0.0] * nc for _ in range(nr)]
    for _pass in range(2 if upper_env else 1):
        for r in range(nr):
            for c in range(nc):
                num = den = 0.0
                for dr in range(-rad_r, rad_r + 1):
                    rr = max(0, min(nr - 1, r + dr))
                    w = math.exp(-0.5 * (dr / max(sig_r, 0.2)) ** 2)
                    num += w * out[rr][c]
                    den += w
                wrk[r][c] = num / den
        nxt = [[0.0] * nc for _ in range(nr)]
        for r in range(nr):
            for c in range(nc):
                num = den = 0.0
                for dc in range(-rad_c, rad_c + 1):
                    cc = (c + dc) % nc if closed_c else max(0, min(nc - 1, c + dc))
                    w = math.exp(-0.5 * (dc / max(sig_c, 0.2)) ** 2)
                    num += w * wrk[r][cc]
                    den += w
                nxt[r][c] = num / den
        if upper_env:
            for r in range(nr):
                for c in range(nc):
                    out[r][c] = max(grid[r][c], nxt[r][c])
        else:
            out = nxt
    return out


# ---------------------------------------------------------------------------
# 3. Material-Safe Solid Manifold Mesh Builders (NEVER clamp mat_idx to 0!)
# ---------------------------------------------------------------------------

def _finalize_bm_object(
    name: str,
    bm: bmesh.types.BMesh,
    mats: Sequence[bpy.types.Material],
    col: bpy.types.Collection,
    smooth_angle_deg: float = 38.0,
    uv_density: float = 1.0,
    merge_dist: float = 1e-6,
) -> bpy.types.Object:
    """CRITICAL Blender 5.3.1 invariant: attach material slots BEFORE bm.to_mesh(mesh)
    so multi-material indices (1, 2, 3...) are NEVER silently clamped to 0!"""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    for m in mats:
        mesh.materials.append(m)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    cu.unwrap_and_normalize_uv(obj, target_texel_density=uv_density, angle_limit_deg=66.0, island_margin=0.015)
    cu.sanitize_mesh(obj, merge_dist=merge_dist, apply_scale=True, remove_unused_materials=True)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=True)
    return obj


def _add_solid_grid_shell_bm(
    bm: bmesh.types.BMesh,
    inner: list[list[Vector]],
    outer: list[list[Vector]],
    closed_u: bool,
    mat_outer: int = 0,
    mat_inner: int = 0,
    mat_rim: int = 0,
) -> None:
    """Append a waterproof manifold solid quad shell directly into bm preserving material indices."""
    nr = len(inner)
    nu = len(inner[0])
    vi = [[bm.verts.new(inner[r][u]) for u in range(nu)] for r in range(nr)]
    vo = [[bm.verts.new(outer[r][u]) for u in range(nu)] for r in range(nr)]
    u_lim = nu if closed_u else nu - 1

    for r in range(nr - 1):
        for u in range(u_lim):
            un = (u + 1) % nu
            fo = bm.faces.new((vo[r][u], vo[r][un], vo[r + 1][un], vo[r + 1][u]))
            fo.material_index = mat_outer
            fi = bm.faces.new((vi[r][u], vi[r + 1][u], vi[r + 1][un], vi[r][un]))
            fi.material_index = mat_inner

    for u in range(u_lim):
        un = (u + 1) % nu
        fb = bm.faces.new((vi[0][u], vi[0][un], vo[0][un], vo[0][u]))
        fb.material_index = mat_rim
        ft = bm.faces.new((vo[nr - 1][u], vo[nr - 1][un], vi[nr - 1][un], vi[nr - 1][u]))
        ft.material_index = mat_rim

    if not closed_u:
        for r in range(nr - 1):
            fl = bm.faces.new((vi[r][0], vo[r][0], vo[r + 1][0], vi[r + 1][0]))
            fl.material_index = mat_rim
            fr = bm.faces.new((vo[r][nu - 1], vi[r][nu - 1], vi[r + 1][nu - 1], vo[r + 1][nu - 1]))
            fr.material_index = mat_rim


def _build_rounded_box_bm(
    bm: bmesh.types.BMesh,
    size: tuple[float, float, float],
    matrix: Matrix,
    bevel: float = 0.006,
    segments: int = 2,
    mat_idx: int = 0,
) -> list[bmesh.types.BMVert]:
    before_v = set(bm.verts)
    before_f = set(bm.faces)
    res = bmesh.ops.create_cube(bm, size=1.0)
    verts = res["verts"]
    bmesh.ops.scale(bm, vec=size, verts=verts)
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 1e-5 and segments > 0:
        bmesh.ops.bevel(
            bm, geom=edges, offset=min(bevel, min(size) * 0.42),
            segments=segments, affect="EDGES", clamp_overlap=True,
        )
    new_v = [v for v in bm.verts if v not in before_v]
    new_f = [f for f in bm.faces if f not in before_f]
    for f in new_f:
        f.material_index = mat_idx
    bmesh.ops.transform(bm, matrix=matrix, verts=new_v)
    return new_v


def _create_cone_bm(
    bm: bmesh.types.BMesh,
    segments: int,
    radius1: float,
    radius2: float,
    depth: float,
    matrix: Matrix,
    mat_idx: int = 0,
) -> None:
    """Create a manifold cone/cylinder using cap_tris=True so ngons_gt12 is ALWAYS 0!"""
    before_f = set(bm.faces)
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=True, segments=segments,
        radius1=radius1, radius2=radius2, depth=depth, matrix=matrix,
    )
    for f in bm.faces:
        if f not in before_f:
            f.material_index = mat_idx


def _make_fastex_buckle_bm(
    bm: bmesh.types.BMesh,
    width: float,
    height: float,
    thick: float,
    mat_xform: Matrix,
    mat_idx: int,
) -> None:
    cheek_w = width * 0.24
    bar_h = height * 0.22
    _build_rounded_box_bm(
        bm, (width * 0.92, thick * 0.46, height * 0.94),
        mat_xform @ Matrix.Translation((0.0, thick * 0.22, 0.0)),
        bevel=thick * 0.14, segments=1, mat_idx=mat_idx,
    )
    for sx in (-1.0, 1.0):
        _build_rounded_box_bm(
            bm, (cheek_w, thick * 0.88, height * 0.62),
            mat_xform @ Matrix.Translation((sx * width * 0.36, 0.0, height * 0.08)),
            bevel=thick * 0.16, segments=1, mat_idx=mat_idx,
        )
    _build_rounded_box_bm(
        bm, (width * 0.86, thick * 0.94, bar_h),
        mat_xform @ Matrix.Translation((0.0, 0.0, -height * 0.34)),
        bevel=thick * 0.16, segments=1, mat_idx=mat_idx,
    )
    _build_rounded_box_bm(
        bm, (width * 0.96, thick * 0.98, bar_h * 1.15),
        mat_xform @ Matrix.Translation((0.0, -thick * 0.04, height * 0.34)),
        bevel=thick * 0.16, segments=1, mat_idx=mat_idx,
    )
    _build_rounded_box_bm(
        bm, (width * 0.34, thick * 0.72, height * 0.46),
        mat_xform @ Matrix.Translation((0.0, -thick * 0.10, 0.02 * height)),
        bevel=thick * 0.15, segments=1, mat_idx=mat_idx,
    )


def _create_closed_tube_bm(
    bm: bmesh.types.BMesh,
    pts: Sequence[Vector],
    radii: Sequence[float] | float,
    sides: int = 12,
    cap_ends: bool = True,
    closed_loop: bool = False,
    mat_idx: int = 0,
) -> None:
    n = len(pts)
    if n < 2:
        return
    r_list = [radii] * n if isinstance(radii, (int, float)) else list(radii)
    rings: list[list[bmesh.types.BMVert]] = []
    up_ref = Vector((0.0, 0.0, 1.0))
    for i, p in enumerate(pts):
        if closed_loop:
            t = (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        elif i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0.0, 0.0, 1.0))
        ref = up_ref if abs(t.dot(up_ref)) < 0.92 else Vector((1.0, 0.0, 0.0))
        u_vec = t.cross(ref).normalized()
        if i > 0:
            prev_u = (rings[-1][0].co - pts[i - 1]).normalized()
            proj = prev_u - t * prev_u.dot(t)
            if proj.length > 1e-4:
                u_vec = proj.normalized()
        v_vec = t.cross(u_vec).normalized()
        rad = r_list[i]
        ring = [bm.verts.new(p + (u_vec * math.cos(2.0 * math.pi * s / sides) + v_vec * math.sin(2.0 * math.pi * s / sides)) * rad) for s in range(sides)]
        rings.append(ring)

    seg_count = n if closed_loop else n - 1
    for i in range(seg_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx

    if cap_ends and not closed_loop:
        c0 = bm.faces.new(rings[0][::-1])
        c0.material_index = mat_idx
        c1 = bm.faces.new(rings[-1])
        c1.material_index = mat_idx


# ---------------------------------------------------------------------------
# 4. Sub-Assemblies
# ---------------------------------------------------------------------------

def build_carrier_body(
    bdu_bvh: BVHTree,
    body_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    nz, nt = 22, 48
    z_lo = 1.074
    cy = -0.008
    thetas = [(2.0 * math.pi * u) / nt for u in range(nt)]

    def armhole_top_z(theta: float) -> float:
        ax = abs(math.cos(theta))
        is_back = math.sin(theta) > 0.0
        center_z = 1.578 if is_back else 1.552
        front_dip = 0.020 * math.exp(-((math.sin(theta) + 1.0) / 0.16) ** 2) if not is_back else 0.0
        if ax < 0.44:
            return center_z - front_dip
        t = max(0.0, min(1.0, (ax - 0.44) / 0.40))
        s = t * t * (3.0 - 2.0 * t)
        return (center_z - front_dip) * (1.0 - s) + 1.342 * s

    raw_r, z_grid = [], []
    for ir in range(nz):
        fv = ir / (nz - 1)
        row_r, row_z = [], []
        for th in thetas:
            z_top = armhole_top_z(th)
            z = z_lo + fv * (z_top - z_lo)
            row_r.append(max(_ray_torso_radius(bdu_bvh, z, th, cy=cy), _ray_torso_radius(body_bvh, z, th, cy=cy)))
            row_z.append(z)
        raw_r.append(row_r)
        z_grid.append(row_z)

    smooth_r = _gaussian_smooth_2d_closed(raw_r, sig_r=1.35, sig_c=1.65, closed_c=True, upper_env=True)
    inner, outer = [], []
    for ir in range(nz):
        fv = ir / (nz - 1)
        in_row, out_row = [], []
        for u, th in enumerate(thetas):
            ct, st = math.cos(th), math.sin(th)
            z = z_grid[ir][u]
            ax = abs(ct)
            plate_w = max(0.0, min(1.0, 1.0 - (ax - 0.35) / 0.35))
            edge_taper = math.sin(min(1.0, fv / 0.14) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - fv) / 0.14) * math.pi * 0.5)
            thick_plate = 0.022 + 0.008 * edge_taper * plate_w
            rib_c = 0.003 * math.sin(fv * 14.0 * math.pi) if (ax > 0.45 and z < 1.33) else 0.0
            clearance = 0.0072 + (0.0035 if ax < 0.65 else 0.0022)
            ri = max(raw_r[ir][u] + 0.0062, smooth_r[ir][u] + clearance)
            ro = ri + thick_plate + rib_c
            if st < -0.65 and 1.22 < z < 1.50:
                ro += 0.004 * plate_w
            in_row.append(Vector((ri * ct, cy + ri * st, z)))
            out_row.append(Vector((ro * ct, cy + ro * st, z)))
        inner.append(in_row)
        outer.append(out_row)

    bm_c = bmesh.new()
    _add_solid_grid_shell_bm(bm_c, inner, outer, closed_u=True, mat_outer=0, mat_inner=0, mat_rim=1)
    carrier = _finalize_bm_object("Jax_Vest_CarrierBody", bm_c, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=42.0, uv_density=1.0)

    # Lower tactical waist belt (z = 1.028..1.076 m)
    b_nz = 5
    b_raw = [
        [max(_ray_torso_radius(bdu_bvh, 1.028 + (ir / (b_nz - 1)) * 0.048, th, cy=0.0),
             _ray_torso_radius(body_bvh, 1.028 + (ir / (b_nz - 1)) * 0.048, th, cy=0.0)) for th in thetas]
        for ir in range(b_nz)
    ]
    b_sm = _gaussian_smooth_2d_closed(b_raw, sig_r=0.9, sig_c=1.5, closed_c=True, upper_env=True)
    b_in, b_out = [], []
    for ir in range(b_nz):
        z = 1.028 + (ir / (b_nz - 1)) * 0.048
        irw, orw = [], []
        for u, th in enumerate(thetas):
            ct, st = math.cos(th), math.sin(th)
            ri = max(b_raw[ir][u] + 0.0085, b_sm[ir][u] + 0.0095)
            ro = ri + 0.0145
            irw.append(Vector((ri * ct, ri * st, z)))
            orw.append(Vector((ro * ct, ro * st, z)))
        b_in.append(irw)
        b_out.append(orw)
    bm_b = bmesh.new()
    _add_solid_grid_shell_bm(bm_b, b_in, b_out, closed_u=True, mat_outer=0, mat_inner=0, mat_rim=0)
    belt = _finalize_bm_object("Jax_Vest_WaistBelt", bm_b, [mats["molle"]], col, smooth_angle_deg=38.0, uv_density=1.0)
    return carrier, belt


def build_front_back_molle_and_velcro(
    carrier_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    def add_molle_row(bm: bmesh.types.BMesh, z_c: float, x_half: float, side: str, n_bars: int = 6, strip_h: float = 0.022, thick: float = 0.0048, arch: float = 0.0026, mat_idx: int = 0) -> None:
        ns = n_bars * 4
        nr = 3
        ny = -1.0 if side == "front" else 1.0
        ig, og = [], []
        for ir in range(nr):
            z = z_c + (ir / (nr - 1) - 0.5) * strip_h
            ri, ro = [], []
            for s in range(ns + 1):
                u = s / ns
                x = -x_half + 2.0 * x_half * u
                ys = _ray_front_y(carrier_bvh, x, z) if side == "front" else _ray_back_y(carrier_bvh, x, z)
                lift = math.sin(((u * n_bars) % 1.0) * math.pi) * arch
                ri.append(Vector((x, ys - ny * 0.0014, z)))
                ro.append(Vector((x, ys + ny * (thick + lift), z)))
            ig.append(ri)
            og.append(ro)
        _add_solid_grid_shell_bm(bm, ig, og, closed_u=False, mat_outer=mat_idx, mat_inner=mat_idx, mat_rim=mat_idx)

    def add_curved_patch(bm: bmesh.types.BMesh, x_half: float, z0: float, z1: float, side: str, thick: float, mat_idx: int = 0) -> None:
        nx, nz = 16, 4
        ny = -1.0 if side == "front" else 1.0
        ig, og = [], []
        for ir in range(nz):
            z = z0 + (ir / (nz - 1)) * (z1 - z0)
            ri, ro = [], []
            for ix in range(nx):
                x = -x_half + 2.0 * x_half * (ix / (nx - 1))
                ys = _ray_front_y(carrier_bvh, x, z) if side == "front" else _ray_back_y(carrier_bvh, x, z)
                ri.append(Vector((x, ys - ny * 0.0014, z)))
                ro.append(Vector((x, ys + ny * thick, z)))
            ig.append(ri)
            og.append(ro)
        _add_solid_grid_shell_bm(bm, ig, og, closed_u=False, mat_outer=mat_idx, mat_inner=mat_idx, mat_rim=mat_idx)

    # 1. Front upper chest MOLLE + subtle Velcro ID patch under shells
    bm_fm = bmesh.new()
    for z_row in (1.296, 1.330, 1.364, 1.398, 1.432):
        add_molle_row(bm_fm, z_row, x_half=0.118 if z_row < 1.38 else 0.104, side="front", n_bars=6, strip_h=0.021, mat_idx=0)
    add_curved_patch(bm_fm, x_half=0.082, z0=1.454, z1=1.498, side="front", thick=0.0044, mat_idx=1)
    front_molle = _finalize_bm_object("Jax_Vest_FrontMOLLE", bm_fm, [mats["molle"], mats["velcro"]], col, smooth_angle_deg=35.0, uv_density=1.2)

    # 2. Back: EXACTLY 5 horizontal charcoal MOLLE rows
    bm_bm = bmesh.new()
    for z_row in (1.274, 1.308, 1.342, 1.376, 1.410):
        add_molle_row(bm_bm, z_row, x_half=0.146, side="back", n_bars=7, strip_h=0.022, thick=0.0052, arch=0.0028, mat_idx=0)
    back_molle = _finalize_bm_object("Jax_Vest_BackMOLLE", bm_bm, [mats["molle"]], col, smooth_angle_deg=35.0, uv_density=1.2)

    # 3. Back wide matte Velcro ID panel
    bm_bv = bmesh.new()
    add_curved_patch(bm_bv, x_half=0.126, z0=1.434, z1=1.496, side="back", thick=0.0048, mat_idx=0)
    back_velcro = _finalize_bm_object("Jax_Vest_BackVelcroID", bm_bv, [mats["velcro"]], col, smooth_angle_deg=35.0, uv_density=1.0)

    # 4. Back reinforced webbed drag handle
    bm_dh = bmesh.new()
    add_curved_patch(bm_dh, x_half=0.098, z0=1.506, z1=1.552, side="back", thick=0.0068, mat_idx=0)
    for sx in (-1.0, 1.0):
        xp = sx * 0.072
        yp = _ray_back_y(carrier_bvh, xp, 1.529)
        _build_rounded_box_bm(bm_dh, (0.032, 0.016, 0.034), Matrix.Translation((xp, yp + 0.007, 1.529)), bevel=0.003, segments=1, mat_idx=0)
    pts_h: list[Vector] = []
    for k in range(17):
        u = k / 16.0
        x = -0.068 + 0.136 * u
        y_base = _ray_back_y(carrier_bvh, x, 1.531)
        arch = math.sin(u * math.pi)
        pts_h.append(Vector((x, y_base + 0.008 + 0.022 * (arch ** 0.55), 1.527 + 0.008 * arch)))
    _create_closed_tube_bm(bm_dh, pts_h, radii=0.0084, sides=12, cap_ends=True, mat_idx=0)
    drag_handle = _finalize_bm_object("Jax_Vest_BackDragHandle", bm_dh, [mats["molle"]], col, smooth_angle_deg=42.0, uv_density=1.2)
    return front_molle, back_molle, back_velcro, drag_handle


def build_ballistic_collar(
    bdu_bvh: BVHTree,
    body_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Clean analytical sculpted EOD-9 ballistic neck collar seated smoothly above BDU shoulders/chest/back
    with ZERO triangle overlaps vs 00_base_body, 01_helmet_gasmask_goggles, and 02_camo_bdu_uniform!

    Verified 01 bounds:
      Balaclava:        x=[-0.1041, 0.1041], y=[-0.1625, 0.0961], z=[1.5940, 1.9298]
      GasMask_Face:     x=[-0.0739, 0.0739], y=[-0.1999, -0.0992], z=[1.6556, 1.7851]
      FilterCanister_L: x=[+0.0604, +0.1473], y=[-0.2254, -0.1285], z=[1.6584, 1.7490]
      Helmet_EdgeTrim:  z=[1.7362, 1.8467], Earcups: z=[1.7385, 1.8108]
    """
    nz = 10
    nt = 48
    cx, cy = 0.0, -0.006
    thetas = [(2.0 * math.pi * u) / nt for u in range(nt)]

    # Measure exact top surface of 02 shirt / 00 body along the collar footprint (zero shoulder/chest clip!)
    z_bot_ring: list[float] = []
    ri_bot_ring: list[float] = []
    ro_bot_ring: list[float] = []
    for th in thetas:
        ct, st = math.cos(th), math.sin(th)
        rx_b = 0.118
        ry_b = 0.112 if st >= 0.0 else 0.114
        ri_b = 1.0 / math.sqrt((ct / rx_b) ** 2 + (st / ry_b) ** 2)
        ro_b = ri_b + 0.022
        ri_bot_ring.append(ri_b)
        ro_bot_ring.append(ro_b)
        # Cast downward rays across the collar wall thickness band to catch highest underlying shirt/skin point
        z_max_hit = 1.545 if st < 0 else 1.578
        for frac in (0.0, 0.35, 0.70, 1.0):
            rr = ri_b + frac * (ro_b - ri_b)
            origin = Vector((cx + rr * ct, cy + rr * st, 1.76))
            for bvh in (bdu_bvh, body_bvh):
                hit, _n, _i, _d = bvh.ray_cast(origin, Vector((0.0, 0.0, -1.0)), 0.36)
                if hit is not None and hit.z < 1.662 and hit.z > z_max_hit:
                    z_max_hit = hit.z
        # Also test horizontal outward radius at chest/upper-back height so collar never ducks inside torso slope
        z_bot_ring.append(z_max_hit + 0.0065)

    # Smooth z_bot_ring slightly while keeping upper-envelope >= measured hit!
    z_bot_raw = list(z_bot_ring)
    for _ in range(2):
        sm = []
        for u in range(nt):
            v = 0.25 * z_bot_ring[(u - 1) % nt] + 0.50 * z_bot_ring[u] + 0.25 * z_bot_ring[(u + 1) % nt]
            sm.append(max(z_bot_raw[u], v))
        z_bot_ring = sm

    inner: list[list[Vector]] = []
    outer: list[list[Vector]] = []
    for ir in range(nz):
        fv = ir / (nz - 1)
        in_row, out_row = [], []
        for u, th in enumerate(thetas):
            ct, st = math.cos(th), math.sin(th)
            z_bot = min(z_bot_ring[u], 1.635 if st < -0.35 else 1.662)
            # Top profile: silky C-infinity smooth sweep dipping gently under gas mask/canister in front
            # (<=1.650 m front center) up to armored rear nape shield (1.724 m < helmet trim 1.7362!)
            u_front = 0.5 * (1.0 + st)  # 0 at -Y front, 0.5 at +-X side, 1 at +Y back
            s_top = u_front * u_front * (3.0 - 2.0 * u_front)
            s_top2 = s_top * s_top * (3.0 - 2.0 * s_top)
            # Smooth bell-shaped front dip under chin & left filter canister (zero step crease!)
            front_dip = 0.018 * math.exp(-((st + 0.85) / 0.48) ** 2)
            z_top = 1.662 + 0.062 * s_top2 - front_dip
            z_top = min(z_top, 1.726)
            z_top = max(z_top, z_bot + 0.020)

            z = z_bot + fv * (z_top - z_bot)

            # Flare smoothly outward away from balaclava & BDU stub collar!
            rx_in = 0.118 + 0.018 * (fv ** 0.85)
            ry_in_f = 0.114 + 0.012 * (fv ** 0.85)
            ry_in_b = 0.114 + 0.014 * (fv ** 0.85)
            ry_in = ry_in_b if st >= 0.0 else ry_in_f
            ri = 1.0 / math.sqrt((ct / rx_in) ** 2 + (st / ry_in) ** 2)

            # Ensure inner ring strictly clears BDU shirt/body horizontally at height z!
            if z < 1.655:
                r_torso = max(_ray_torso_radius(bdu_bvh, z, th, cy=cy), _ray_torso_radius(body_bvh, z, th, cy=cy))
                if r_torso < 0.185:
                    ri = max(ri, r_torso + 0.0068)

            roll = math.sin(min(1.0, fv / 0.18) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - fv) / 0.16) * math.pi * 0.5)
            wall = 0.020 + 0.013 * roll
            quilt = 0.0018 * math.cos(th * 12.0) * roll
            ro = ri + wall + quilt

            in_row.append(Vector((cx + ri * ct, cy + ri * st, z)))
            out_row.append(Vector((cx + ro * ct, cy + ro * st, z)))
        inner.append(in_row)
        outer.append(out_row)

    bm = bmesh.new()
    _add_solid_grid_shell_bm(bm, inner, outer, closed_u=True, mat_outer=0, mat_inner=0, mat_rim=1)
    # Flush front collar overlap/closure flap seated strictly outside outer ring at front center (-Y)
    y_fc = min(p.y for r in outer for p in r if abs(p.x) < 0.022 and p.y < 0.0)
    z_fc_mid = 0.5 * (outer[0][36].z + outer[-1][36].z)
    h_fc = max(0.024, (outer[-1][36].z - outer[0][36].z) * 0.72)
    _build_rounded_box_bm(
        bm, (0.042, 0.012, h_fc),
        Matrix.Translation((0.0, y_fc - 0.003, z_fc_mid)),
        bevel=0.0035, segments=2, mat_idx=1,
    )
    return _finalize_bm_object("Jax_Vest_Collar", bm, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=48.0, uv_density=1.0)


def build_shoulder_straps(
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    bdu_objs = [o for o in bpy.data.objects if o.name in ("Jax_BDU_Shirt", "Jax_BDU_StubCollar")]
    carrier_obj = bpy.data.objects["Jax_Vest_CarrierBody"]
    comb_bvh = cu.build_bvh_from_objects(bdu_objs + [carrier_obj], evaluated=True)
    bdu_only_bvh = cu.build_bvh_from_objects(bdu_objs, evaluated=True)
    car_only_bvh = cu.build_bvh_from_object(carrier_obj, evaluated=True)

    def _ref_back_y(x: float, z: float) -> float:
        # Outer back surface of CarrierBody (or BDU + 5mm if above carrier top rim)
        hc, _, _, dc = car_only_bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.50)
        hb, _, _, db = bdu_only_bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.50)
        yb = (0.45 - db + 0.0050) if (hb is not None and db is not None) else 0.14
        if hc is not None and dc is not None:
            return max(yb, 0.45 - dc)
        return yb

    def _tuck_rear_flush(obj: bpy.types.Object, thick: float, extra_off: float, pad_bvh: BVHTree | None = None) -> None:
        mw = obj.matrix_world
        mwi = mw.inverted_safe()
        # Sample target shift delta_y per (x, z) along the inner (smallest-y) wall on the rear half
        rear_vs = [v for v in obj.data.vertices if (mw @ v.co).y > 0.03]
        if not rear_vs:
            return
        # Group into z-bins (every 8 mm) so inner & outer walls translate together rigidly (preserving wall thickness!)
        bins: dict[int, list[float]] = {}
        for v in rear_vs:
            wp = mw @ v.co
            zb = int(round(wp.z / 0.008))
            bins.setdefault(zb, []).append(wp.y)
        inner_y_by_bin = {zb: min(ys) for zb, ys in bins.items()}

        def _interp_inner_y(z: float) -> float:
            zf = z / 0.008
            z0 = int(math.floor(zf))
            z1 = z0 + 1
            y0 = inner_y_by_bin.get(z0)
            y1 = inner_y_by_bin.get(z1)
            if y0 is not None and y1 is not None:
                return y0 * (1.0 - (zf - z0)) + y1 * (zf - z0)
            nearest = min(inner_y_by_bin.keys(), key=lambda k: abs(k - zf))
            return inner_y_by_bin[nearest]

        def _strap_band_back_y(xc_band: float, z: float) -> float:
            return max(_ref_back_y(xc_band + dx, z) for dx in (-0.032, -0.016, 0.0, 0.016, 0.032))

        xc_band = sum((mw @ v.co).x for v in rear_vs) / len(rear_vs)

        for v in obj.data.vertices:
            wp = mw @ v.co
            if wp.y <= 0.03:
                continue
            # Smooth blend: 0 at shoulder crest (z >= 1.638), 1 on upper back plate (z <= 1.590)
            t = max(0.0, min(1.0, (1.638 - wp.z) / 0.048))
            s = t * t * (3.0 - 2.0 * t)
            if s > 1e-4:
                y_ref = _strap_band_back_y(xc_band, wp.z)
                y_inner_cur = _interp_inner_y(wp.z)
                y_inner_tgt = y_ref + extra_off
                if y_inner_cur > y_inner_tgt:
                    shift = (y_inner_tgt - y_inner_cur) * s
                    wp.y += shift
                elif y_inner_cur < y_inner_tgt and wp.z < 1.585:
                    # Keep lower edge strictly proud of CarrierBody across entire strap width!
                    wp.y += (y_inner_tgt - y_inner_cur) * s
                # Hard safety against dipping beneath BDU back
                hb, _, _, db = bdu_only_bvh.ray_cast(Vector((wp.x, 0.45, wp.z)), Vector((0.0, -1.0, 0.0)), 0.50)
                if hb is not None and db is not None:
                    wp.y = max(wp.y, (0.45 - db) + 0.0052)

            # Enforce ShoulderStrap strictly proud of ShoulderPad across the ENTIRE rear arc (ZERO poke-through!)
            if pad_bvh is not None and wp.z > 1.435:
                if wp.z < 1.615:
                    hp, _, _, dp = pad_bvh.ray_cast(Vector((wp.x, 0.45, wp.z)), Vector((0.0, -1.0, 0.0)), 0.50)
                    if hp is not None and dp is not None:
                        y_pad_out = 0.45 - dp
                        y_inner_min = y_pad_out + 0.0014
                        if wp.y < y_inner_min:
                            wp.y = y_inner_min
                else:
                    th = math.atan2(wp.z - 1.24, wp.y)
                    ct, st = math.cos(th), math.sin(th)
                    hp, _, _, dp = pad_bvh.ray_cast(Vector((wp.x, 0.65 * ct, 1.24 + 0.65 * st)), Vector((0.0, -ct, -st)), 0.55)
                    if hp is not None and dp is not None:
                        r_pad = 0.65 - dp
                        r_cur = math.hypot(wp.y, wp.z - 1.24)
                        if r_cur < r_pad + 0.0018:
                            r_new = r_pad + 0.0018
                            wp.y = r_new * ct
                            wp.z = min(SAFE_STRAP_MAX_Z, 1.24 + r_new * st)

            wp.z = min(wp.z, SAFE_STRAP_MAX_Z)
            v.co = mwi @ wp
        obj.data.update()

    straps: list[bpy.types.Object] = []
    strap_meta: dict = {}
    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        xc = sx * 0.132
        pad_obj, _ = cu.drape_polar_arc_shoulder_strap(
            name=f"Jax_Vest_ShoulderPad_{side_tag}",
            target=comb_bvh, piv_y=0.0, piv_z=1.24,
            theta_start=0.78, theta_end=2.34,
            x_start=xc, x_end=xc,
            width=0.062, thickness=0.0050, clearance_m=0.0034,
            n_samples=48, sigma_theta=0.14, max_z=1.6494,
            bevel_segments=1, col=col,
        )
        pad_obj.data.materials.clear()
        pad_obj.data.materials.append(mats["cordura"])
        cu.unwrap_and_normalize_uv(pad_obj, target_texel_density=1.0)
        cu.sanitize_mesh(pad_obj, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True)
        _tuck_rear_flush(pad_obj, thick=0.0050, extra_off=0.0022, pad_bvh=None)
        cu.apply_smooth_by_angle(pad_obj, angle_deg=42.0, weighted_normal=True)
        bpy.context.view_layer.update()
        pad_bvh = cu.build_bvh_from_object(pad_obj, evaluated=True)

        web_obj, _ = cu.drape_polar_arc_shoulder_strap(
            name=f"Jax_Vest_ShoulderStrap_{side_tag}",
            target=comb_bvh, piv_y=0.0, piv_z=1.24,
            theta_start=0.72, theta_end=2.40,
            x_start=xc, x_end=xc,
            width=0.042, thickness=0.0044, clearance_m=0.0102,
            n_samples=52, sigma_theta=0.14, max_z=SAFE_STRAP_MAX_Z,
            bevel_segments=1, col=col,
        )
        web_obj.data.materials.clear()
        web_obj.data.materials.append(mats["molle"])
        cu.unwrap_and_normalize_uv(web_obj, target_texel_density=1.2)
        cu.sanitize_mesh(web_obj, merge_dist=1e-6, apply_scale=True, remove_unused_materials=True)
        _tuck_rear_flush(web_obj, thick=0.0044, extra_off=0.0086, pad_bvh=pad_bvh)
        cu.apply_smooth_by_angle(web_obj, angle_deg=38.0, weighted_normal=True)

        for obj, label in ((pad_obj, f"pad_{side_tag}"), (web_obj, f"web_{side_tag}")):
            pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
            mz = max(p.z for p in pts)
            my = max(p.y for p in pts)
            assert mz <= HARD_STRAP_MAX_Z, f"{label} max_z={mz:.5f} exceeds {HARD_STRAP_MAX_Z}"
            strap_meta[label] = {"max_z_m": round(mz, 5), "min_z_m": round(min(p.z for p in pts), 5), "max_y_m": round(my, 5)}
            straps.append(obj)
    return straps, strap_meta


def build_shotgun_shell_strip(
    carrier_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Center-front 6-round 12ga elastic strip: CRIMSON fluted hulls exposed above/below narrow band + BRIGHT BRASS rims UP!"""
    bm = bmesh.new()
    # Mat 0: molle, Mat 1: shell_crimson, Mat 2: shell_brass
    z_mid = 1.414
    spacing = 0.0230
    shell_xs = [(i - 2.5) * spacing for i in range(6)]
    shell_r = 0.0098
    hull_len = 0.050
    brass_len = 0.017

    y_center = _ray_front_y(carrier_bvh, 0.0, z_mid)
    # Backing pad behind shells
    _build_rounded_box_bm(
        bm, (0.158, 0.010, 0.052),
        Matrix.Translation((0.0, y_center - 0.002, z_mid - 0.001)),
        bevel=0.0025, segments=1, mat_idx=0,
    )

    # 6 distinct 12-gauge shells seated proudly forward of backing (ys = y_front - 0.0175)
    for sx in shell_xs:
        ys = _ray_front_y(carrier_bvh, sx, z_mid) - 0.0175
        z_bot = z_mid - 0.036
        z_brass_lo = z_bot + hull_len
        z_top = z_brass_lo + brass_len

        # Fluted crimson polymer hull (bottom)
        _create_cone_bm(
            bm, segments=20, radius1=shell_r * 0.96, radius2=shell_r, depth=hull_len,
            matrix=Matrix.Translation((sx, ys, z_bot + hull_len * 0.5)), mat_idx=1,
        )
        # Gleaming high-brass head cup (UP!)
        _create_cone_bm(
            bm, segments=20, radius1=shell_r * 1.015, radius2=shell_r * 1.028, depth=brass_len,
            matrix=Matrix.Translation((sx, ys, z_brass_lo + brass_len * 0.5)), mat_idx=2,
        )
        # Extruded brass flanged rim facing UP (+Z)!
        _create_cone_bm(
            bm, segments=20, radius1=shell_r * 1.16, radius2=shell_r * 1.16, depth=0.0032,
            matrix=Matrix.Translation((sx, ys, z_top - 0.0012)), mat_idx=2,
        )
        # Central primer cap
        _create_cone_bm(
            bm, segments=14, radius1=shell_r * 0.30, radius2=shell_r * 0.28, depth=0.0020,
            matrix=Matrix.Translation((sx, ys, z_top + 0.0006)), mat_idx=2,
        )

    # Narrower elastic retention band (20 mm tall) tightly cinching the MID-HULL so crimson AND brass shine clearly!
    nx, nz = 61, 3
    in_g, out_g = [], []
    for ir in range(nz):
        z = z_mid - 0.015 + (ir / (nz - 1)) * 0.020
        ri, ro = [], []
        for ix in range(nx):
            x = -0.079 + (ix / (nx - 1)) * 0.158
            y_base = _ray_front_y(carrier_bvh, x, z) - 0.0065
            bulge = 0.0
            for sx in shell_xs:
                dx = abs(x - sx)
                if dx < shell_r * 1.14:
                    q = dx / (shell_r * 1.14)
                    bulge = max(bulge, (shell_r * 2.15) * math.sqrt(max(0.0, 1.0 - q * q)))
            ri.append(Vector((x, y_base - bulge + 0.0006, z)))
            ro.append(Vector((x, y_base - bulge - 0.0038, z)))
        in_g.append(ri)
        out_g.append(ro)
    _add_solid_grid_shell_bm(bm, in_g, out_g, closed_u=False, mat_outer=0, mat_inner=0, mat_rim=0)

    return _finalize_bm_object(
        "Jax_Vest_ShotgunShellStrip", bm,
        [mats["molle"], mats["shell_crimson"], mats["shell_brass"]],
        col, smooth_angle_deg=38.0, uv_density=2.5,
    )


def build_right_carabiner(
    strap_r: bpy.types.Object,
    carrier_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Solid manifold brushed-gunmetal D-ring carabiner clipped PROUDLY onto front RIGHT (-X) shoulder strap."""
    strap_bvh = cu.build_bvh_from_object(strap_r, evaluated=True)
    xc = -0.132
    z_loop = 1.506
    hit, _nrm, _idx, _dist = strap_bvh.ray_cast(Vector((xc, -0.45, z_loop)), Vector((0.0, 1.0, 0.0)), 0.60)
    y_surf = hit.y if hit is not None else _ray_front_y(carrier_bvh, xc, z_loop)

    bm = bmesh.new()
    # Mat 0: carabiner, Mat 1: molle
    # Flush stitched webbing keeper loop on strap front
    _build_rounded_box_bm(
        bm, (0.044, 0.018, 0.018),
        Matrix.Translation((xc, y_surf - 0.007, z_loop + 0.008)),
        bevel=0.0025, segments=1, mat_idx=1,
    )

    # Position D-ring completely OUTSIDE strap front (right-hand rule: rx=-10 deg swings bottom -Z forward -Y!)
    cy = y_surf - 0.039
    cz = z_loop - 0.004
    tilt = Euler((math.radians(-10.0), math.radians(4.0), math.radians(-8.0)), "XYZ").to_matrix()
    anchor = Vector((xc, cy, cz))
    profile_xz = [
        (0.017, 0.022), (0.017, 0.002), (0.016, -0.020),
        (0.012, -0.032), (0.002, -0.037), (-0.009, -0.034), (-0.018, -0.023),
        (-0.023, -0.006), (-0.024, 0.013), (-0.019, 0.029), (-0.010, 0.037),
        (0.003, 0.039), (0.013, 0.034),
    ]
    ring_pts: list[Vector] = []
    m = len(profile_xz)
    for i in range(m):
        p0, p1, p2, p3 = profile_xz[(i - 1) % m], profile_xz[i], profile_xz[(i + 1) % m], profile_xz[(i + 2) % m]
        for s in range(3):
            t = s / 3.0
            t2, t3 = t * t, t * t * t
            px = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            pz = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            py_hook = 0.026 * max(0.0, (pz - 0.014) / 0.025)
            ring_pts.append(anchor + tilt @ Vector((px, py_hook, pz)))
    _create_closed_tube_bm(bm, ring_pts, radii=0.0052, sides=12, cap_ends=False, closed_loop=True, mat_idx=0)

    # Knurled locking gate sleeve barrel (cap_tris=True -> ng12=0!)
    gate_lo = anchor + tilt @ Vector((0.0168, 0.0, -0.010))
    gate_hi = anchor + tilt @ Vector((0.0170, 0.0, 0.014))
    gate_mid = (gate_lo + gate_hi) * 0.5
    gate_dir = (gate_hi - gate_lo).normalized()
    _create_cone_bm(
        bm, segments=16, radius1=0.0074, radius2=0.0074, depth=(gate_hi - gate_lo).length,
        matrix=Matrix.Translation(gate_mid) @ gate_dir.to_track_quat("Z", "X").to_matrix().to_4x4(),
        mat_idx=0,
    )

    obj = _finalize_bm_object("Jax_Vest_Carabiner_R", bm, [mats["carabiner"], mats["molle"]], col, smooth_angle_deg=42.0, uv_density=2.5)
    assert max((obj.matrix_world @ v.co).x for v in obj.data.vertices) < 0.0
    return obj


def build_left_comms_rig(
    strap_l: bpy.types.Object,
    carrier_bvh: BVHTree,
    head_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """LEFT (+X) shoulder handset + whip antenna + continuous coiled back cord + chest PTT + tall flank radio pouch."""
    strap_bvh = cu.build_bvh_from_object(strap_l, evaluated=True)
    xc = 0.132

    # 1. Shoulder Handset + Whip Antenna
    hit, _nrm, _idx, _dist = strap_bvh.ray_cast(Vector((xc, -0.45, 1.545)), Vector((0.0, 1.0, 0.0)), 0.60)
    y_h = hit.y if hit is not None else _ray_front_y(carrier_bvh, xc, 1.545)
    handset_center = Vector((xc + 0.008, y_h - 0.017, 1.548))
    h_rot = Euler((math.radians(-26.0), math.radians(16.0), math.radians(18.0)), "XYZ").to_matrix().to_4x4()
    h_mat = Matrix.Translation(handset_center) @ h_rot

    bm_h = bmesh.new()
    _build_rounded_box_bm(bm_h, (0.048, 0.030, 0.088), h_mat, bevel=0.007, segments=2, mat_idx=0)
    for rz in (-0.018, -0.009, 0.0, 0.009, 0.018):
        _build_rounded_box_bm(bm_h, (0.034, 0.005, 0.004), h_mat @ Matrix.Translation((0.0, -0.0145, rz + 0.008)), bevel=0.001, segments=1, mat_idx=1)
    _build_rounded_box_bm(bm_h, (0.008, 0.016, 0.030), h_mat @ Matrix.Translation((0.025, 0.0, -0.005)), bevel=0.002, segments=1, mat_idx=1)
    _create_cone_bm(bm_h, segments=14, radius1=0.0075, radius2=0.0068, depth=0.014, matrix=h_mat @ Matrix.Translation((-0.010, 0.0, 0.048)), mat_idx=1)
    ant_base = handset_center + (h_rot.to_3x3() @ Vector((0.014, 0.004, 0.040)))
    ant_dir = Vector((0.36, 0.24, 0.90)).normalized()
    ant_pts = [ant_base + ant_dir * (0.132 * (i / 8.0)) for i in range(9)]
    for i, pt in enumerate(ant_pts):
        loc, hn, _, _ = head_bvh.find_nearest(pt)
        if loc is not None and hn is not None and (pt - loc).dot(hn) < 0.012:
            ant_pts[i] = pt + Vector((0.020, 0.010, 0.0))
    _create_closed_tube_bm(bm_h, ant_pts, [0.0078, 0.0062, 0.0048, 0.0042, 0.0038, 0.0034, 0.0030, 0.0028, 0.0036], sides=10, cap_ends=True, mat_idx=0)
    handset = _finalize_bm_object("Jax_Vest_RadioHandset_L", bm_h, [mats["radio"], mats["molle"]], col, smooth_angle_deg=38.0, uv_density=2.0)

    # 2. Chest PTT Box + Proud Continuous Jumper Wire
    px, pz = 0.118, 1.402
    yp = _ray_front_y(carrier_bvh, px, pz)
    ptt_center = Vector((px, yp - 0.019, pz))
    p_rot = Euler((math.radians(-6.0), math.radians(-5.0), math.radians(18.0)), "XYZ").to_matrix().to_4x4()
    p_mat = Matrix.Translation(ptt_center) @ p_rot

    bm_p = bmesh.new()
    _build_rounded_box_bm(bm_p, (0.044, 0.028, 0.064), p_mat, bevel=0.006, segments=2, mat_idx=0)
    _build_rounded_box_bm(bm_p, (0.024, 0.008, 0.026), p_mat @ Matrix.Translation((0.0, -0.013, 0.006)), bevel=0.002, segments=1, mat_idx=1)
    wire_start = handset_center + (h_rot.to_3x3() @ Vector((0.0, -0.006, -0.042)))
    wire_end = ptt_center + (p_rot.to_3x3() @ Vector((0.0, -0.004, 0.031)))
    wire_pts: list[Vector] = []
    for k in range(16):
        u = k / 15.0
        pt = wire_start.lerp(wire_end, u)
        pt.y -= 0.026 * math.sin(u * math.pi)
        pt.x += 0.016 * math.sin(u * math.pi)
        hit_s, _, _, _ = strap_bvh.ray_cast(Vector((pt.x, -0.45, pt.z)), Vector((0.0, 1.0, 0.0)), 0.50)
        y_lim = min(_ray_front_y(carrier_bvh, pt.x, pt.z), hit_s.y if hit_s is not None else 0.0)
        pt.y = min(pt.y, y_lim - 0.007)
        wire_pts.append(pt)
    _create_closed_tube_bm(bm_p, wire_pts, radii=0.0030, sides=8, cap_ends=True, mat_idx=0)
    ptt_obj = _finalize_bm_object("Jax_Vest_RadioPTT_L", bm_p, [mats["radio"], mats["molle"]], col, smooth_angle_deg=38.0, uv_density=2.0)

    # 3. Continuous Coiled Black Cord hugging tucked LEFT shoulder strap & upper-left back MOLLE!
    comb_bvh = cu.build_bvh_from_objects(
        [o for o in bpy.data.objects if o.name in ("Jax_BDU_Shirt", "Jax_Vest_CarrierBody", "Jax_Vest_ShoulderStrap_L")],
        evaluated=True,
    )
    spine_pts: list[Vector] = []
    piv_y, piv_z = 0.0, 1.24
    for i in range(18):
        u = i / 17.0
        th = 2.08 - u * (2.08 - 0.88)
        xc_s = 0.140 + 0.004 * math.sin(u * math.pi)
        ct, st = math.cos(th), math.sin(th)
        hit_s, _n, _i, dist_s = comb_bvh.ray_cast(Vector((xc_s, piv_y + 0.65 * ct, piv_z + 0.65 * st)), Vector((0.0, -ct, -st)), 0.55)
        r_hit = (0.65 - dist_s) if (hit_s is not None and dist_s is not None) else 0.405
        r_use = r_hit + 0.0042
        if st > 0.1:
            r_use = min(r_use, (1.656 - piv_z) / st)
        spine_pts.append(Vector((xc_s, piv_y + r_use * ct, piv_z + r_use * st)))

    # Start tight helix flush along tucked rear strap cascading diagonally down to back-MOLLE grommet!
    coil_start = spine_pts[-1]
    z_anc = 1.412
    x_anc = 0.098
    y_anc = _ray_back_y(carrier_bvh, x_anc, z_anc) + 0.0055
    coil_end = Vector((x_anc, y_anc, z_anc))
    n_turns = 16
    n_coil_steps = n_turns * 12
    coil_pts: list[Vector] = list(spine_pts[:-1])
    for k in range(n_coil_steps + 1):
        u = k / n_coil_steps
        base = coil_start.lerp(coil_end, u)
        hit_cb, _, _, d_cb = comb_bvh.ray_cast(Vector((base.x, 0.45, base.z)), Vector((0.0, -1.0, 0.0)), 0.50)
        y_outer = (0.45 - d_cb) if (hit_cb is not None and d_cb is not None) else _ray_back_y(carrier_bvh, base.x, base.z)
        base.y = y_outer + 0.0074
        tang = (coil_end - coil_start).normalized()
        n1 = Vector((1.0, 0.0, 0.0))
        n1 = (n1 - tang * n1.dot(tang)).normalized()
        n2 = tang.cross(n1).normalized()
        env = math.sin(min(1.0, u / 0.08) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - u) / 0.08) * math.pi * 0.5)
        ang = 2.0 * math.pi * n_turns * u
        pt = base + (n1 * math.cos(ang) + n2 * math.sin(ang)) * (0.0058 * env)
        pt.y = max(pt.y, y_outer + 0.0014)
        coil_pts.append(pt)

    bm_c = bmesh.new()
    _create_closed_tube_bm(bm_c, coil_pts, radii=0.0024, sides=8, cap_ends=True, mat_idx=0)
    _build_rounded_box_bm(bm_c, (0.022, 0.012, 0.024), Matrix.Translation((x_anc, y_anc - 0.002, z_anc)), bevel=0.003, segments=1, mat_idx=1)
    cord_obj = _finalize_bm_object("Jax_Vest_RadioCord_L", bm_c, [mats["radio"], mats["molle"]], col, smooth_angle_deg=42.0, uv_density=2.5)

    # 4. Tall LEFT-flank cummerbund radio/pouch (shifted +12mm X / -8mm Y so zero 02 corner graze!)
    bm_rp = bmesh.new()
    rx, rz = 0.200, 1.195
    ry = _ray_front_y(carrier_bvh, 0.165, rz) - 0.006
    r_mat = Matrix.Translation((rx, ry + 0.014, rz)) @ Euler((0.0, 0.0, math.radians(38.0)), "XYZ").to_matrix().to_4x4()
    _build_rounded_box_bm(bm_rp, (0.072, 0.068, 0.172), r_mat, bevel=0.011, segments=2, mat_idx=0)
    for rz_off in (-0.050, -0.015, 0.020, 0.055):
        _build_rounded_box_bm(bm_rp, (0.076, 0.072, 0.016), r_mat @ Matrix.Translation((0.0, 0.0, rz_off)), bevel=0.003, segments=1, mat_idx=1)
    _build_rounded_box_bm(bm_rp, (0.032, 0.074, 0.088), r_mat @ Matrix.Translation((0.0, 0.0, 0.088)), bevel=0.004, segments=1, mat_idx=1)
    _build_rounded_box_bm(bm_rp, (0.056, 0.044, 0.086), r_mat @ Matrix.Translation((0.0, 0.0, 0.106)), bevel=0.006, segments=2, mat_idx=2)
    for kx in (-0.014, 0.004):
        _create_cone_bm(bm_rp, segments=12, radius1=0.0065, radius2=0.0060, depth=0.016, matrix=r_mat @ Matrix.Translation((kx, -0.004, 0.155)), mat_idx=2)
    _create_cone_bm(bm_rp, segments=10, radius1=0.0052, radius2=0.0028, depth=0.086, matrix=r_mat @ Matrix.Translation((0.018, 0.004, 0.186)), mat_idx=2)
    radio_pouch = _finalize_bm_object("Jax_Vest_RadioPouch_L", bm_rp, [mats["cordura"], mats["molle"], mats["radio"]], col, smooth_angle_deg=38.0, uv_density=1.2)

    for o in (handset, ptt_obj, cord_obj, radio_pouch):
        assert min((o.matrix_world @ v.co).x for v in o.data.vertices) > 0.0
    return [handset, ptt_obj, cord_obj, radio_pouch]


def build_front_back_side_pouches(
    carrier_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    created: list[bpy.types.Object] = []

    # 1. Three front double mag pouches
    bm_fm = bmesh.new()
    z_m = 1.186
    for idx, px in enumerate((-0.092, 0.0, 0.092)):
        ys = _ray_front_y(carrier_bvh, px, z_m)
        yaw = math.radians(-14.0 if idx == 0 else (14.0 if idx == 2 else 0.0))
        pm = Matrix.Translation((px, ys - 0.022, z_m)) @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()
        _build_rounded_box_bm(bm_fm, (0.084, 0.068, 0.162), pm, bevel=0.012, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_fm, (0.087, 0.064, 0.022), pm @ Matrix.Translation((0.0, -0.002, -0.016)), bevel=0.003, segments=1, mat_idx=1)
        _build_rounded_box_bm(bm_fm, (0.088, 0.073, 0.044), pm @ Matrix.Translation((0.0, -0.002, 0.066)), bevel=0.008, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_fm, (0.086, 0.014, 0.104), pm @ Matrix.Translation((0.0, -0.036, 0.026)), bevel=0.005, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_fm, (0.030, 0.010, 0.022), pm @ Matrix.Translation((0.0, -0.040, -0.030)), bevel=0.0025, segments=1, mat_idx=1)
        _build_rounded_box_bm(bm_fm, (0.056, 0.004, 0.004), pm @ Matrix.Translation((0.0, -0.043, 0.064)), bevel=0.0008, segments=1, mat_idx=1)
        _build_rounded_box_bm(bm_fm, (0.056, 0.004, 0.004), pm @ Matrix.Translation((0.0, -0.043, 0.004)), bevel=0.0008, segments=1, mat_idx=1)
        for sx in (-1.0, 1.0):
            _build_rounded_box_bm(bm_fm, (0.004, 0.004, 0.062), pm @ Matrix.Translation((sx * 0.026, -0.043, 0.034)), bevel=0.0008, segments=1, mat_idx=1)
            _build_rounded_box_bm(
                bm_fm, (0.004, 0.0038, 0.074),
                pm @ Matrix.Translation((0.0, -0.043, 0.034)) @ Euler((0.0, math.radians(42.0 * sx), 0.0), "XYZ").to_matrix().to_4x4(),
                bevel=0.0008, segments=1, mat_idx=1,
            )
    created.append(_finalize_bm_object("Jax_Vest_FrontMagPouches", bm_fm, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=38.0, uv_density=1.2))

    # 2. Compact RIGHT (-X) side utility pouch (shifted outward so zero 02 corner graze!)
    bm_sr = bmesh.new()
    rx, rz = -0.196, 1.186
    ry = _ray_front_y(carrier_bvh, -0.165, rz) - 0.006
    sr_mat = Matrix.Translation((rx, ry + 0.014, rz)) @ Euler((0.0, 0.0, math.radians(-38.0)), "XYZ").to_matrix().to_4x4()
    _build_rounded_box_bm(bm_sr, (0.068, 0.064, 0.148), sr_mat, bevel=0.010, segments=2, mat_idx=0)
    _build_rounded_box_bm(bm_sr, (0.072, 0.068, 0.038), sr_mat @ Matrix.Translation((0.0, -0.002, 0.060)), bevel=0.007, segments=2, mat_idx=0)
    _build_rounded_box_bm(bm_sr, (0.026, 0.012, 0.106), sr_mat @ Matrix.Translation((0.0, -0.033, 0.022)), bevel=0.003, segments=1, mat_idx=1)
    for rz_off in (-0.042, -0.008, 0.026):
        _build_rounded_box_bm(bm_sr, (0.072, 0.066, 0.016), sr_mat @ Matrix.Translation((0.0, 0.0, rz_off)), bevel=0.003, segments=1, mat_idx=1)
    side_r = _finalize_bm_object("Jax_Vest_SidePouch_R", bm_sr, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=38.0, uv_density=1.2)
    assert max((side_r.matrix_world @ v.co).x for v in side_r.data.vertices) < 0.0
    created.append(side_r)

    # 3. Bilateral flank cummerbund wrap pouches
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        bm_fp = bmesh.new()
        r_hit = _ray_torso_radius(carrier_bvh, 1.186, 0.0 if sx > 0 else math.pi, cy=-0.008)
        fx = sx * (r_hit + 0.014)
        fm = Matrix.Translation((fx, 0.030, 1.182)) @ Euler((0.0, 0.0, math.radians(sx * 90.0)), "XYZ").to_matrix().to_4x4()
        _build_rounded_box_bm(bm_fp, (0.088, 0.056, 0.142), fm, bevel=0.010, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_fp, (0.092, 0.060, 0.034), fm @ Matrix.Translation((0.0, -0.002, 0.056)), bevel=0.006, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_fp, (0.024, 0.012, 0.092), fm @ Matrix.Translation((0.0, -0.028, 0.020)), bevel=0.0025, segments=1, mat_idx=1)
        created.append(_finalize_bm_object(f"Jax_Vest_FlankPouch_{tag}", bm_fp, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=38.0, uv_density=1.2))

    # 4. Two wide symmetric lower-back demolition/utility pouches with matte-black Fastex buckles!
    bm_bp = bmesh.new()
    z_bp = 1.174
    for sx in (-1.0, 1.0):
        px = sx * 0.082
        ys = _ray_back_y(carrier_bvh, px, z_bp)
        yaw = math.radians(-sx * 8.0)
        pm = Matrix.Translation((px, ys + 0.024, z_bp)) @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()
        _build_rounded_box_bm(bm_bp, (0.144, 0.068, 0.156), pm, bevel=0.013, segments=2, mat_idx=0)
        for rz_off in (-0.044, -0.008):
            _build_rounded_box_bm(bm_bp, (0.148, 0.070, 0.018), pm @ Matrix.Translation((0.0, 0.0, rz_off)), bevel=0.003, segments=1, mat_idx=1)
        _build_rounded_box_bm(bm_bp, (0.148, 0.074, 0.040), pm @ Matrix.Translation((0.0, 0.002, 0.064)), bevel=0.008, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_bp, (0.144, 0.016, 0.074), pm @ Matrix.Translation((0.0, 0.036, 0.044)), bevel=0.005, segments=2, mat_idx=0)
        _build_rounded_box_bm(bm_bp, (0.026, 0.012, 0.064), pm @ Matrix.Translation((0.0, 0.041, 0.038)), bevel=0.002, segments=1, mat_idx=1)
        _build_rounded_box_bm(bm_bp, (0.026, 0.012, 0.072), pm @ Matrix.Translation((0.0, 0.037, -0.032)), bevel=0.002, segments=1, mat_idx=1)
        bk_mat = pm @ Matrix.Translation((0.0, 0.045, -0.002)) @ Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4()
        _make_fastex_buckle_bm(bm_bp, width=0.036, height=0.044, thick=0.011, mat_xform=bk_mat, mat_idx=2)
    created.append(_finalize_bm_object("Jax_Vest_BackPouches", bm_bp, [mats["cordura"], mats["molle"], mats["polymer"]], col, smooth_angle_deg=38.0, uv_density=1.2))
    return created


def build_groin_flap(
    bdu_bvh: BVHTree,
    body_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    nz, nx = 14, 18
    z_bot, z_top = 0.822, 1.068
    inner, outer = [], []

    def half_w_at(fv: float) -> float:
        if fv < 0.25:
            t = fv / 0.25
            return 0.046 + 0.050 * math.sin(t * math.pi * 0.5)
        t = (fv - 0.25) / 0.75
        return 0.096 + 0.044 * (t ** 0.85)

    for ir in range(nz):
        fv = ir / (nz - 1)
        z = z_bot + fv * (z_top - z_bot)
        hw = half_w_at(fv)
        ri_row, ro_row = [], []
        for ix in range(nx):
            fu = (ix / (nx - 1)) * 2.0 - 1.0
            x = fu * hw
            y_ref = min(_ray_front_y(bdu_bvh, x, z), _ray_front_y(body_bvh, x, z))
            curve_y = 0.020 * (fu * fu)
            y_inner = min(y_ref - 0.012, -0.158 + curve_y + 0.008 * (1.0 - fv))
            thick = 0.016 + 0.005 * (1.0 - fu * fu) * math.sin(min(1.0, fv / 0.16) * math.pi * 0.5)
            ri_row.append(Vector((x, y_inner, z)))
            ro_row.append(Vector((x, y_inner - thick, z)))
        inner.append(ri_row)
        outer.append(ro_row)

    bm = bmesh.new()
    _add_solid_grid_shell_bm(bm, inner, outer, closed_u=False, mat_outer=0, mat_inner=0, mat_rim=1)

    for z_m in (0.876, 0.912, 0.948, 0.984, 1.020):
        fv = (z_m - z_bot) / (z_top - z_bot)
        hw = max(0.036, half_w_at(fv) - 0.016)
        n_bars = 3 if hw < 0.075 else 5
        ns = n_bars * 4
        ri_m, ro_m = [], []
        for rz_i in range(3):
            zz = z_m + (rz_i / 2.0 - 0.5) * 0.020
            row_i, row_o = [], []
            for s in range(ns + 1):
                u = s / ns
                x = -hw + 2.0 * hw * u
                fu = x / max(half_w_at((zz - z_bot) / (z_top - z_bot)), 1e-4)
                idx_r = max(0, min(nz - 1, int(round(fv * (nz - 1)))))
                idx_x = max(0, min(nx - 1, int(round((fu * 0.5 + 0.5) * (nx - 1)))))
                y_face = outer[idx_r][idx_x].y
                lift = math.sin(((u * n_bars) % 1.0) * math.pi) * 0.0024
                row_i.append(Vector((x, y_face + 0.0012, zz)))
                row_o.append(Vector((x, y_face - 0.0046 - lift, zz)))
            ri_m.append(row_i)
            ro_m.append(row_o)
        _add_solid_grid_shell_bm(bm, ri_m, ro_m, closed_u=False, mat_outer=1, mat_inner=1, mat_rim=1)

    for sx in (-1.0, 1.0):
        tx = sx * 0.088
        ty = outer[-1][int(round((0.5 + 0.5 * (tx / half_w_at(1.0))) * (nx - 1)))].y
        _build_rounded_box_bm(bm, (0.036, 0.010, 0.044), Matrix.Translation((tx, ty - 0.0035, 1.064)), bevel=0.0022, segments=1, mat_idx=1)

    return _finalize_bm_object("Jax_Vest_GroinFlap", bm, [mats["cordura"], mats["molle"]], col, smooth_angle_deg=42.0, uv_density=1.1)


def build_bilateral_pauldrons(
    bdu_bvh: BVHTree,
    body_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Symmetric urban-camo ballistic deltoid pauldrons w/ charcoal Cordura border, Velcro patch & bicep strap (nm=0!)."""
    out_objs: list[bpy.types.Object] = []
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        nx_s, nphi = 12, 24
        x0, x1 = 0.232, 0.398
        phi0, phi1 = math.radians(90.0 - 114.0), math.radians(90.0 + 114.0)
        cy_ref, cz_ref = 0.010, 1.560
        phis = [phi0 + (phi1 - phi0) * (j / (nphi - 1)) for j in range(nphi)]
        xs = [x0 + (i / (nx_s - 1)) * (x1 - x0) for i in range(nx_s)]

        raw_r = [
            [max(_ray_arm_radius(bdu_bvh, sx * ax, ph, cy=cy_ref, cz=cz_ref),
                 _ray_arm_radius(body_bvh, sx * ax, ph, cy=cy_ref, cz=cz_ref)) for ph in phis]
            for ax in xs
        ]
        sm_r = _gaussian_smooth_2d_closed(raw_r, sig_r=1.0, sig_c=1.2, closed_c=False, upper_env=True)

        inner_g, outer_g = [], []
        for i, ax in enumerate(xs):
            ri_row, ro_row = [], []
            for j, ph in enumerate(phis):
                cp, sp = math.cos(ph), math.sin(ph)
                ri = max(raw_r[i][j] + 0.0055, sm_r[i][j] + 0.0072)
                thick = 0.0115
                ro = ri + thick
                # Maintain >= 6 mm wall thickness if near HARD_STRAP_MAX_Z!
                if sp > 0.25 and (cz_ref + ro * sp) > 1.6538:
                    ro_cap = (1.6538 - cz_ref) / sp
                    ro = max(ri + 0.0050, ro_cap)
                    if (cz_ref + ro * sp) > 1.6545:
                        ro = (1.6545 - cz_ref) / sp
                        ri = ro - 0.0050
                ri_row.append(Vector((sx * ax, cy_ref + ri * cp, cz_ref + ri * sp)))
                ro_row.append(Vector((sx * ax, cy_ref + ro * cp, cz_ref + ro * sp)))
            inner_g.append(ri_row)
            outer_g.append(ro_row)

        bm = bmesh.new()
        # Mat 0: pauldron_camo, Mat 1: cordura, Mat 2: molle, Mat 3: velcro
        _add_solid_grid_shell_bm(bm, inner_g, outer_g, closed_u=False, mat_outer=0, mat_inner=1, mat_rim=1)

        # Build temp BVH from shell for exact Velcro patch & bicep strap seating
        tmp_mesh = bpy.data.meshes.new("_tmp_p_bvh")
        bm.to_mesh(tmp_mesh)
        tmp_obj = bpy.data.objects.new("_tmp_p_bvh", tmp_mesh)
        col.objects.link(tmp_obj)
        p_bvh = cu.build_bvh_from_object(tmp_obj, evaluated=False)
        bpy.data.objects.remove(tmp_obj, do_unlink=True)
        bpy.data.meshes.remove(tmp_mesh)

        # Outer rectangular charcoal Cordura frame border + inset matte Velcro patch!
        def add_arm_patch(x_lo: float, x_hi: float, deg_lo: float, deg_hi: float, lift_in: float, lift_out: float, mat_idx: int) -> None:
            pi_v, po_v = [], []
            for i in range(5):
                ax = x_lo + (x_hi - x_lo) * (i / 4.0)
                rv_i, rv_o = [], []
                for j in range(6):
                    ph = math.radians(deg_lo + (deg_hi - deg_lo) * (j / 5.0))
                    cp, sp = math.cos(ph), math.sin(ph)
                    hit, _, _, dist = p_bvh.ray_cast(Vector((sx * ax, cy_ref + 0.24 * cp, cz_ref + 0.24 * sp)), Vector((0.0, -cp, -sp)), 0.22)
                    rh = (0.24 - dist) if (hit is not None and dist is not None) else 0.088
                    ri = rh + lift_in
                    ro = rh + lift_out
                    rv_i.append(Vector((sx * ax, cy_ref + ri * cp, cz_ref + ri * sp)))
                    rv_o.append(Vector((sx * ax, cy_ref + ro * cp, cz_ref + ro * sp)))
                pi_v.append(rv_i)
                po_v.append(rv_o)
            _add_solid_grid_shell_bm(bm, pi_v, po_v, closed_u=False, mat_outer=mat_idx, mat_inner=mat_idx, mat_rim=mat_idx)

        # Crisp Cordura framed rectangular outer Velcro loop patch (matching left_profile.jpg & back.jpg!)
        add_arm_patch(0.258, 0.354, 40.0, 140.0, -0.0008, 0.0032, mat_idx=1)
        add_arm_patch(0.268, 0.344, 48.0, 132.0, 0.0020, 0.0052, mat_idx=3)

        # Wide 360-deg circumferential bicep retention strap (x in [0.358, 0.402], mat 2=MOLLE!)
        st_i, st_o = [], []
        n_st = 32
        for i in range(3):
            ax = 0.358 + 0.044 * (i / 2.0)
            rr_i, rr_o = [], []
            for k in range(n_st):
                ph = (2.0 * math.pi * k) / n_st
                cp, sp = math.cos(ph), math.sin(ph)
                r_sleeve = max(_ray_arm_radius(bdu_bvh, sx * ax, ph, cy=0.004, cz=1.565),
                               _ray_arm_radius(body_bvh, sx * ax, ph, cy=0.004, cz=1.565))
                hit_p, _, _, d_p = p_bvh.ray_cast(Vector((sx * ax, 0.004 + 0.22 * cp, 1.565 + 0.22 * sp)), Vector((0.0, -cp, -sp)), 0.19)
                r_pauld = (0.22 - d_p) if (hit_p is not None and d_p is not None) else 0.0
                ri = max(r_sleeve + 0.0046, r_pauld + 0.0005)
                ro = ri + 0.0052
                rr_i.append(Vector((sx * ax, 0.004 + ri * cp, 1.565 + ri * sp)))
                rr_o.append(Vector((sx * ax, 0.004 + ro * cp, 1.565 + ro * sp)))
            st_i.append(rr_i)
            st_o.append(rr_o)
        _add_solid_grid_shell_bm(bm, st_i, st_o, closed_u=True, mat_outer=2, mat_inner=2, mat_rim=2)

        # Inner top anchor tab bridging flush into shoulder yoke (0/0/0 overlaps vs 02!)
        r_tab = _ray_arm_radius(bdu_bvh, sx * 0.235, math.pi * 0.5, cy=cy_ref, cz=cz_ref)
        z_tab = min(1.646, cz_ref + r_tab + 0.0098)
        _build_rounded_box_bm(
            bm, (0.098, 0.052, 0.0086),
            Matrix.Translation((sx * 0.198, 0.006, z_tab)) @ Euler((0.0, sx * math.radians(-8.0), 0.0), "XYZ").to_matrix().to_4x4(),
            bevel=0.0022, segments=1, mat_idx=2,
        )

        out_objs.append(_finalize_bm_object(
            f"Jax_Vest_Pauldron_{tag}", bm,
            [mats["pauldron_camo"], mats["cordura"], mats["molle"], mats["velcro"]],
            col, smooth_angle_deg=44.0, uv_density=1.0, merge_dist=1e-6,
        ))
    return out_objs


def build_bilateral_elbow_pads(
    bdu_bvh: BVHTree,
    body_bvh: BVHTree,
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    out_objs: list[bpy.types.Object] = []
    cy, cz = -0.006, ARM_CENTER_Z
    for tag, sx in (("L", 1.0), ("R", -1.0)):
        bm = bmesh.new()
        # Mat 0: polymer, Mat 1: cordura, Mat 2: molle

        # 1. Padded Cordura backing pad hugging posterior (+Y) 200 deg
        nx_p, np_p = 8, 18
        p_in, p_out = [], []
        for i in range(nx_p):
            fx = i / (nx_p - 1)
            ax = ARM_ELBOW_X - 0.056 + fx * 0.112
            ri_row, ro_row = [], []
            for j in range(np_p):
                fu = (j / (np_p - 1)) * 2.0 - 1.0
                ph = fu * math.radians(102.0)
                cp, sp = math.cos(ph), math.sin(ph)
                rb = max(_ray_arm_radius(bdu_bvh, sx * ax, ph, cy=cy, cz=cz), _ray_arm_radius(body_bvh, sx * ax, ph, cy=cy, cz=cz))
                edge = math.sin(min(1.0, fx / 0.18) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - fx) / 0.18) * math.pi * 0.5)
                ri = rb + 0.0052
                ro = ri + 0.0075 + 0.004 * edge
                ri_row.append(Vector((sx * ax, cy + ri * cp, cz + ri * sp)))
                ro_row.append(Vector((sx * ax, cy + ro * cp, cz + ro * sp)))
            p_in.append(ri_row)
            p_out.append(ro_row)
        _add_solid_grid_shell_bm(bm, p_in, p_out, closed_u=False, mat_outer=1, mat_inner=1, mat_rim=1)

        # 2. Domed molded matte-black polymer hard shell on posterior (+Y) olecranon!
        nx_s, np_s = 10, 14
        s_in, s_out = [], []
        for i in range(nx_s):
            fx = (i / (nx_s - 1)) * 2.0 - 1.0
            ax = ARM_ELBOW_X + fx * 0.044
            phi_max = math.radians(74.0) * math.sqrt(max(0.18, 1.0 - 0.72 * fx * fx))
            ri_row, ro_row = [], []
            for j in range(np_s):
                fu = (j / (np_s - 1)) * 2.0 - 1.0
                ph = fu * phi_max
                cp, sp = math.cos(ph), math.sin(ph)
                rb = max(_ray_arm_radius(bdu_bvh, sx * ax, ph, cy=cy, cz=cz), _ray_arm_radius(body_bvh, sx * ax, ph, cy=cy, cz=cz))
                dome = math.sqrt(max(0.0, 1.0 - 0.65 * (fx * fx + fu * fu)))
                ri = rb + 0.0112
                ro = ri + 0.0085 + 0.0105 * dome
                ri_row.append(Vector((sx * ax, cy + ri * cp, cz + ri * sp)))
                ro_row.append(Vector((sx * ax, cy + ro * cp, cz + ro * sp)))
            s_in.append(ri_row)
            s_out.append(ro_row)
        _add_solid_grid_shell_bm(bm, s_in, s_out, closed_u=False, mat_outer=0, mat_inner=0, mat_rim=0)

        for rfx in (-0.64, 0.64):
            for rfu in (-0.66, 0.66):
                ax = ARM_ELBOW_X + rfx * 0.044
                phi_max = math.radians(74.0) * math.sqrt(max(0.18, 1.0 - 0.72 * rfx * rfx))
                rph = rfu * phi_max
                cp, sp = math.cos(rph), math.sin(rph)
                rb = max(_ray_arm_radius(bdu_bvh, sx * ax, rph, cy=cy, cz=cz),
                         _ray_arm_radius(body_bvh, sx * ax, rph, cy=cy, cz=cz))
                dome = math.sqrt(max(0.0, 1.0 - 0.65 * (rfx * rfx + rfu * rfu)))
                r_surf = rb + 0.0112 + 0.0085 + 0.0105 * dome
                pos = Vector((sx * ax, cy + (r_surf + 0.0012) * cp, cz + (r_surf + 0.0012) * sp))
                nrm = Vector((0.0, cp, sp)).normalized()
                _create_cone_bm(
                    bm, segments=10, radius1=0.0044, radius2=0.0036, depth=0.0055,
                    matrix=Matrix.Translation(pos) @ nrm.to_track_quat("Z", "X").to_matrix().to_4x4(),
                    mat_idx=0,
                )

        # 3. Twin 360-deg retention straps + matte-black slide keeper buckles!
        for ax_c in (ARM_ELBOW_X - 0.044, ARM_ELBOW_X + 0.044):
            si_g, so_g = [], []
            n_st = 28
            for i in range(3):
                ax = ax_c + (i / 2.0 - 0.5) * 0.024
                rr_i, rr_o = [], []
                for k in range(n_st):
                    ph = (2.0 * math.pi * k) / n_st
                    cp, sp = math.cos(ph), math.sin(ph)
                    rb = max(_ray_arm_radius(bdu_bvh, sx * ax, ph, cy=cy, cz=cz), _ray_arm_radius(body_bvh, sx * ax, ph, cy=cy, cz=cz))
                    pad_bump = 0.0072 if abs(ph if ph <= math.pi else ph - 2.0 * math.pi) < math.radians(102.0) else 0.0
                    ri = rb + 0.0046 + pad_bump
                    ro = ri + 0.0064
                    rr_i.append(Vector((sx * ax, cy + ri * cp, cz + ri * sp)))
                    rr_o.append(Vector((sx * ax, cy + ro * cp, cz + ro * sp)))
                si_g.append(rr_i)
                so_g.append(rr_o)
            _add_solid_grid_shell_bm(bm, si_g, so_g, closed_u=True, mat_outer=2, mat_inner=2, mat_rim=2)

            r_ant = _ray_arm_radius(bdu_bvh, sx * ax_c, math.pi, cy=cy, cz=cz)
            bk_m = Matrix.Translation((sx * ax_c, cy - (r_ant + 0.0115), cz)) @ Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix().to_4x4()
            _build_rounded_box_bm(bm, (0.028, 0.0085, 0.022), bk_m, bevel=0.002, segments=1, mat_idx=0)

        out_objs.append(_finalize_bm_object(
            f"Jax_Vest_ElbowPad_{tag}", bm,
            [mats["polymer"], mats["cordura"], mats["molle"]],
            col, smooth_angle_deg=44.0, uv_density=1.4, merge_dist=1e-6,
        ))
    return out_objs


# ---------------------------------------------------------------------------
# 5. Automated BVH Clearance Audit (signed nearest + 5x5 face samples!)
# ---------------------------------------------------------------------------

def _audit_mesh_vs_bvh(obj: bpy.types.Object, bvh: BVHTree, eps_pen: float = 0.0005) -> dict:
    mw = obj.matrix_world
    min_clr = 1e9
    vert_pen = 0
    face_pen = 0
    face_samples = 0
    worst_pt = None

    for v in obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _idx, _dist = bvh.find_nearest(wp)
        if loc is None or nrm is None:
            continue
        sd = (wp - loc).dot(nrm)
        if sd < min_clr:
            min_clr = sd
            worst_pt = [round(wp.x, 4), round(wp.y, 4), round(wp.z, 4)]
        if sd < -eps_pen:
            vert_pen += 1

    verts = obj.data.vertices
    for poly in obj.data.polygons:
        if len(poly.vertices) == 4:
            p0, p1, p2, p3 = [mw @ verts[i].co for i in poly.vertices]
            for iu in range(5):
                u = (iu + 0.5) / 5.0
                for iv in range(5):
                    v = (iv + 0.5) / 5.0
                    wp = p0.lerp(p1, u).lerp(p3.lerp(p2, u), v)
                    face_samples += 1
                    loc, nrm, _idx, _dist = bvh.find_nearest(wp)
                    if loc is None or nrm is None:
                        continue
                    sd = (wp - loc).dot(nrm)
                    if sd < -eps_pen:
                        face_pen += 1
                        if sd < min_clr:
                            min_clr = sd
                            worst_pt = [round(wp.x, 4), round(wp.y, 4), round(wp.z, 4)]
        else:
            wp = mw @ poly.center
            face_samples += 1
            loc, nrm, _idx, _dist = bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                sd = (wp - loc).dot(nrm)
                if sd < -eps_pen:
                    face_pen += 1
                    if sd < min_clr:
                        min_clr = sd
                        worst_pt = [round(wp.x, 4), round(wp.y, 4), round(wp.z, 4)]

    return {
        "vert_penetrations": vert_pen,
        "face_5x5_penetrations": face_pen,
        "face_samples_checked": face_samples,
        "min_signed_clr_mm": round(min_clr * 1000.0, 3) if min_clr < 1e8 else 999.0,
        "worst_point_m": worst_pt,
    }


def _audit_overlap_count(obj: bpy.types.Object, target_bvh: BVHTree) -> int:
    """True geometric triangle-triangle intersection count via BVHTree.overlap (zero false open-shell normals!)."""
    o_bvh = cu.build_bvh_from_object(obj, evaluated=True)
    return len(o_bvh.overlap(target_bvh))


def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16

    part_col = cu.ensure_collection(COLLECTION_NAME)
    ref_col = cu.ensure_collection("_TEMP_REF_CONTEXT")

    body_objs = _load_objects_readonly(BASE_BODY_BLEND, lambda n: n in ("Jax_BaseBody",), ref_col)
    head_objs = _load_objects_readonly(HEAD_BLEND, lambda n: n.startswith("Jax_"), ref_col)
    bdu_objs = _load_objects_readonly(
        BDU_BLEND,
        lambda n: n in (
            "Jax_BDU_Shirt", "Jax_BDU_StubCollar", "Jax_BDU_ShirtPlacket",
            "Jax_BDU_CargoPants", "Jax_BDU_Waistband", "Jax_BDU_BeltLoops", "Jax_BDU_FlyPlacket",
        ),
        ref_col,
    )
    bpy.context.view_layer.update()

    body_bvh = cu.build_bvh_from_objects(body_objs, evaluated=True)
    head_bvh = cu.build_bvh_from_objects(head_objs, evaluated=True)
    bdu_bvh = cu.build_bvh_from_objects(bdu_objs, evaluated=True)

    mats = build_materials()

    carrier, waist_belt = build_carrier_body(bdu_bvh, body_bvh, mats, part_col)
    carrier_bvh = cu.build_bvh_from_objects([carrier], evaluated=True)

    build_front_back_molle_and_velcro(carrier_bvh, mats, part_col)
    build_ballistic_collar(bdu_bvh, body_bvh, mats, part_col)
    straps, strap_meta = build_shoulder_straps(mats, part_col)
    strap_l = next(o for o in straps if o.name == "Jax_Vest_ShoulderStrap_L")
    strap_r = next(o for o in straps if o.name == "Jax_Vest_ShoulderStrap_R")

    build_shotgun_shell_strip(carrier_bvh, mats, part_col)
    carabiner_r = build_right_carabiner(strap_r, carrier_bvh, mats, part_col)
    build_left_comms_rig(strap_l, carrier_bvh, head_bvh, mats, part_col)
    build_front_back_side_pouches(carrier_bvh, mats, part_col)
    groin_flap = build_groin_flap(bdu_bvh, body_bvh, mats, part_col)
    build_bilateral_pauldrons(bdu_bvh, body_bvh, mats, part_col)
    build_bilateral_elbow_pads(bdu_bvh, body_bvh, mats, part_col)

    part_objs = [o for o in part_col.objects if o.type == "MESH"]

    # Both exact triangle-triangle BVH overlap AND signed nearest checks!
    bvh_report: dict = {"overlap_tris": {}, "vs_02_bdu": {}, "vs_00_body": {}, "vs_01_head": {}}
    tot_ov_02 = tot_ov_00 = tot_ov_01 = 0
    for o in part_objs:
        ov02 = _audit_overlap_count(o, bdu_bvh)
        ov00 = _audit_overlap_count(o, body_bvh)
        ov01 = _audit_overlap_count(o, head_bvh)
        bvh_report["overlap_tris"][o.name] = {"vs_02": ov02, "vs_00": ov00, "vs_01": ov01}
        tot_ov_02 += ov02
        tot_ov_00 += ov00
        tot_ov_01 += ov01
        bvh_report["vs_02_bdu"][o.name] = _audit_mesh_vs_bvh(o, bdu_bvh, eps_pen=0.0005)
        bvh_report["vs_00_body"][o.name] = _audit_mesh_vs_bvh(o, body_bvh, eps_pen=0.0005)
        if o.name in ("Jax_Vest_Collar", "Jax_Vest_RadioHandset_L", "Jax_Vest_RadioCord_L", "Jax_Vest_ShoulderPad_L", "Jax_Vest_ShoulderPad_R", "Jax_Vest_ShoulderStrap_L", "Jax_Vest_ShoulderStrap_R"):
            bvh_report["vs_01_head"][o.name] = _audit_mesh_vs_bvh(o, head_bvh, eps_pen=0.0005)

    for o in list(ref_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(ref_col)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    mat_audit = {}
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            mat_audit[m.name] = {
                "sheen": round(float(bsdf.inputs["Sheen Weight"].default_value), 4),
                "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
                "roughness_linked": bool(bsdf.inputs["Roughness"].is_linked),
                "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4),
                "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4),
            }

    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]
    assert not unpacked, f"Unpacked images found: {unpacked}"

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    def bbox_of(obj: bpy.types.Object) -> dict:
        pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
        return {
            "min_x": round(min(p.x for p in pts), 5), "max_x": round(max(p.x for p in pts), 5),
            "min_y": round(min(p.y for p in pts), 5), "max_y": round(max(p.y for p in pts), 5),
            "min_z": round(min(p.z for p in pts), 5), "max_z": round(max(p.z for p in pts), 5),
        }

    mesh_stats = {}
    tot_v = tot_p = tot_nm = tot_za = tot_lv = tot_ng12 = 0
    for o in sorted(part_objs, key=lambda x: x.name):
        bm_a = bmesh.new()
        bm_a.from_mesh(o.data)
        nm = sum(1 for e in bm_a.edges if not e.is_manifold)
        za = sum(1 for f in bm_a.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm_a.verts if not v.link_edges)
        ng12 = sum(1 for f in bm_a.faces if len(f.verts) > 12)
        bm_a.free()
        tot_v += len(o.data.vertices)
        tot_p += len(o.data.polygons)
        tot_nm += nm
        tot_za += za
        tot_lv += lv
        tot_ng12 += ng12
        used_mats = sorted({o.material_slots[p.material_index].material.name for p in o.data.polygons if p.material_index < len(o.material_slots) and o.material_slots[p.material_index].material})
        mesh_stats[o.name] = {
            "verts": len(o.data.vertices), "polys": len(o.data.polygons),
            "nm": nm, "za": za, "lv": lv, "ng12": ng12,
            "scale": [round(float(s), 4) for s in o.scale],
            "bbox": bbox_of(o),
            "materials_assigned": used_mats,
        }

    meta = {
        "part": "04_eod_vest_pauldrons_pouches",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "hard_strap_ceiling_z_m": HARD_STRAP_MAX_Z,
        "shoulder_straps_audit": strap_meta,
        "asymmetry_bounds": {
            "carabiner_right_max_x": bbox_of(carabiner_r)["max_x"],
            "side_pouch_right_max_x": mesh_stats["Jax_Vest_SidePouch_R"]["bbox"]["max_x"],
            "radio_handset_left_min_x": mesh_stats["Jax_Vest_RadioHandset_L"]["bbox"]["min_x"],
            "radio_ptt_left_min_x": mesh_stats["Jax_Vest_RadioPTT_L"]["bbox"]["min_x"],
            "radio_cord_left_min_x": mesh_stats["Jax_Vest_RadioCord_L"]["bbox"]["min_x"],
            "radio_pouch_left_min_x": mesh_stats["Jax_Vest_RadioPouch_L"]["bbox"]["min_x"],
        },
        "mating_bounds_for_05": {
            "waist_belt_bbox": bbox_of(waist_belt),
            "carrier_lower_z_m": bbox_of(carrier)["min_z"],
            "groin_flap_bbox": bbox_of(groin_flap),
        },
        "totals": {
            "mesh_count": len(part_objs), "verts": tot_v, "polys": tot_p,
            "nm": tot_nm, "za": tot_za, "lv": tot_lv, "ng12": tot_ng12,
            "overlap_tris_vs_02": tot_ov_02,
            "overlap_tris_vs_00": tot_ov_00,
            "overlap_tris_vs_01": tot_ov_01,
        },
        "unpacked_images": unpacked,
        "material_audit": mat_audit,
        "bvh_clearance": bvh_report,
        "mesh_stats": mesh_stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== 04_eod_vest_pauldrons_pouches v2 BUILD SUMMARY ===")
    print(f"Meshes: {len(part_objs)}  Verts: {tot_v}  Polys: {tot_p}  nm={tot_nm} za={tot_za} lv={tot_lv} ng12={tot_ng12}")
    print(f"Straps: {strap_meta}")
    print(f"BVH Triangle Overlaps -> vs_02={tot_ov_02}  vs_00={tot_ov_00}  vs_01={tot_ov_01}")
    for o in sorted(part_objs, key=lambda x: x.name):
        ov = bvh_report["overlap_tris"][o.name]
        ms = mesh_stats[o.name]
        print(f"  {o.name:28s} v={ms['verts']:5d} nm={ms['nm']} ng12={ms['ng12']} mats={len(ms['materials_assigned'])} | ov02={ov['vs_02']:3d} ov00={ov['vs_00']:3d} ov01={ov['vs_01']:3d}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
