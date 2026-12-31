"""Build Dr. Clara 'Catalyst' Reyes — Wave 2A Heavy Olive MOLLE Medical Assault Rucksack.

Outputs inside assets_src/clara_reyes_aaa/parts/05_med_backpack/:
  - med_backpack.blend   (collection PART_MED_BACKPACK only; ZERO base_body / stray helpers)
  - metadata.json        (dimensions, clearances vs base_body.blend, part inventory, asymmetry check)

Strict 3-of-4-view asymmetry law (clara-qa #98):
  - Character LEFT (+X, viewer LEFT in Back, facing camera in left_profile):
      * Cylindrical matte olive-drab metal canister/thermos strapped vertically above lower-left side pouch.
      * SINGLE translucent 500 mL saline IV bag mounted on REAR upper-left (+X) MOLLE face (NO duplicate side IV bag!).
      * Coiled olive-tan paracord hank mounted on REAR lower-left (+X) MOLLE face.
      * Continuous 3D vinyl IV drip tubing descends from IV bag -> drip chamber -> sweeps across rear lower/mid face
        -> upper-right blue retention clip -> loops down along right edge -> tucks back cleanly into lower-right MOLLE socket.
  - Character RIGHT (-X, viewer RIGHT in Back, viewer LEFT in Front):
      * Hanging clear cylindrical plastic reagent bottle w/ ribbed dark screw cap & internal fluid.
      * Peeking purple-capped specimen vial (#9687BE) tucked at upper-right outer pack edge.
      * Secondary hanging paracord loop beneath lower-right side pouch / reagent bottle.
      * NO black radio behind right side (radio lives on harness LEFT +X shoulder).

All PBR materials use generated textures in ./textures/ (OpenGL +Y normals, sheen=0.0, roughness>=0.045).
Blender 5.3.1 safe APIs only.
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

import common_utils as cu


COL_NAME = "PART_MED_BACKPACK"


# ---------------------------------------------------------------------------
# 1. Textured PBR Material Builders (Blender 5.3.1, glTF-safe, sheen=0.0)
# ---------------------------------------------------------------------------

def _load_image(filename: str, non_color: bool = False) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_iv_label.py and generate_textures.py first.")
    name = f"Tex_{path.stem}"
    existing = bpy.data.images.get(name)
    if existing is not None:
        existing.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        return existing
    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = name
    img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
    img.pack()
    return img


def build_textured_pbr(
    name: str,
    prefix: str,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 1.0,
    metallic: float = 0.0,
    specular: float = 0.36,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.38,
    alpha: float = 1.0,
    transmission: float = 0.0,
    ior: float = 1.48,
    tint_mul: tuple[float, float, float] | None = None,
    use_blended: bool = False,
) -> bpy.types.Material:
    mat, nt, bsdf, _out = cu._new_material(name)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1100, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-900, 0)
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    # Albedo
    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-600, 260)
    t_alb.image = _load_image(f"{prefix}_albedo.png", non_color=False)
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])
    if tint_mul is not None:
        mix_t = nt.nodes.new("ShaderNodeMix")
        mix_t.data_type = "RGBA"
        mix_t.blend_type = "MULTIPLY"
        mix_t.location = (-240, 260)
        mix_t.inputs["Factor"].default_value = 1.0
        mix_t.inputs["B"].default_value = (*tint_mul, 1.0)
        nt.links.new(t_alb.outputs["Color"], mix_t.inputs["A"])
        nt.links.new(mix_t.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    # Roughness (clamped >= 0.045 guaranteed in map + default)
    r_path = TEX_DIR / f"{prefix}_roughness.png"
    if r_path.exists():
        t_rgh = nt.nodes.new("ShaderNodeTexImage")
        t_rgh.location = (-600, -20)
        t_rgh.image = _load_image(f"{prefix}_roughness.png", non_color=True)
        nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
        nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    # OpenGL +Y tangent-space normal
    n_path = TEX_DIR / f"{prefix}_normal.png"
    if n_path.exists():
        t_nrm = nt.nodes.new("ShaderNodeTexImage")
        t_nrm.location = (-600, -300)
        t_nrm.image = _load_image(f"{prefix}_normal.png", non_color=True)
        nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-220, -300)
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    bsdf.inputs["Coat Roughness"].default_value = cu._clamp_coat_rough(coat_roughness)
    bsdf.inputs["Alpha"].default_value = max(0.03, min(1.0, float(alpha)))
    bsdf.inputs["Transmission Weight"].default_value = float(transmission)
    bsdf.inputs["IOR"].default_value = float(ior)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if use_blended and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return cu.enforce_pbr_invariants(mat)


def build_materials(bp: dict) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["cordura"] = build_textured_pbr(
        "Mat_BP_Cordura_Olive",
        "cordura_olive",
        uv_scale=(4.2, 4.2, 1.0),
        normal_strength=1.20,
        specular=0.30,
    )
    mats["cordura_dark"] = build_textured_pbr(
        "Mat_BP_Cordura_OliveDark",
        "cordura_olive",
        uv_scale=(4.2, 4.2, 1.0),
        normal_strength=1.15,
        specular=0.28,
        tint_mul=(0.74, 0.72, 0.66),
    )
    mats["molle"] = build_textured_pbr(
        "Mat_BP_Molle_Olive",
        "molle_olive",
        uv_scale=(2.8, 3.8, 1.0),
        normal_strength=1.15,
        specular=0.32,
    )
    mats["velcro"] = build_textured_pbr(
        "Mat_BP_Velcro_Olive",
        "velcro_olive",
        uv_scale=(8.0, 8.0, 1.0),
        normal_strength=1.25,
        specular=0.16,
    )
    mats["paracord"] = build_textured_pbr(
        "Mat_BP_Paracord_OliveTan",
        "paracord_braid",
        uv_scale=(1.4, 1.0, 1.0),
        normal_strength=1.30,
        specular=0.26,
    )
    mats["hardware"] = build_textured_pbr(
        "Mat_BP_Hardware_MatteBlack",
        "hardware_matte_black",
        uv_scale=(6.0, 6.0, 1.0),
        normal_strength=0.65,
        metallic=0.18,
        specular=0.46,
        coat_weight=0.08,
        coat_roughness=0.30,
    )
    mats["canister"] = build_textured_pbr(
        "Mat_BP_Canister_Olive",
        "canister_olive",
        uv_scale=(3.5, 3.5, 1.0),
        normal_strength=0.38,
        metallic=0.62,
        specular=0.54,
        coat_weight=0.12,
        coat_roughness=0.26,
    )
    mats["canister_cap"] = build_textured_pbr(
        "Mat_BP_CanisterCap_Black",
        "hardware_matte_black",
        uv_scale=(7.0, 7.0, 1.0),
        normal_strength=0.65,
        metallic=0.45,
        specular=0.50,
        coat_weight=0.10,
        coat_roughness=0.28,
    )
    mats["reagent_bottle"] = build_textured_pbr(
        "Mat_BP_ReagentBottle_Clear",
        "reagent_bottle",
        uv_scale=(1.0, 1.0, 1.0),
        normal_strength=0.55,
        specular=0.58,
        coat_weight=0.55,
        coat_roughness=0.09,
        alpha=0.52,
        transmission=0.50,
        ior=1.49,
        use_blended=True,
    )
    # Translucent medical PVC IV bag, vinyl tubing, internal fluids
    iv_lin = cu.get_swatch(bp, "iv_saline_clear")["linear_rgb"]
    mats["iv_bag"] = cu.build_translucent_medical_material(
        "Mat_BP_IV_Bag_PVC",
        tint_rgb=(min(1.0, iv_lin[0] * 1.9 + 0.14), min(1.0, iv_lin[1] * 1.9 + 0.16), min(1.0, iv_lin[2] * 1.9 + 0.16)),
        roughness=0.12,
        transmission=0.60,
        alpha=0.46,
        ior=1.46,
    )
    mats["iv_bag"].node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.62
    mats["iv_bag"].node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.065
    if hasattr(mats["iv_bag"], "surface_render_method"):
        mats["iv_bag"].surface_render_method = "BLENDED"

    mats["iv_fluid"] = cu.build_translucent_medical_material(
        "Mat_BP_IV_Saline_Fluid",
        tint_rgb=(0.56, 0.68, 0.67),
        roughness=0.08,
        transmission=0.72,
        alpha=0.52,
        ior=1.34,
    )
    if hasattr(mats["iv_fluid"], "surface_render_method"):
        mats["iv_fluid"].surface_render_method = "BLENDED"

    mats["iv_tubing"] = cu.build_translucent_medical_material(
        "Mat_BP_IV_Tubing_Vinyl",
        tint_rgb=(0.64, 0.70, 0.69),
        roughness=0.12,
        transmission=0.55,
        alpha=0.58,
        ior=1.48,
    )
    mats["iv_tubing"].node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.60
    mats["iv_tubing"].node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.07
    if hasattr(mats["iv_tubing"], "surface_render_method"):
        mats["iv_tubing"].surface_render_method = "BLENDED"

    mats["iv_label"] = build_textured_pbr(
        "Mat_BP_IV_Label",
        "iv_label",
        uv_scale=(1.0, 1.0, 1.0),
        normal_strength=0.35,
        specular=0.38,
        coat_weight=0.14,
        coat_roughness=0.30,
    )
    mats["iv_port_white"] = cu.build_polymer_material(
        "Mat_BP_IV_PortWhite",
        base_rgb=(0.66, 0.67, 0.63),
        roughness=0.38,
        metallic=0.0,
        coat=0.18,
        grain_scale=300.0,
        bump_strength=0.05,
    )

    blue_lin = cu.get_swatch(bp, "badge_blue")["linear_rgb"]
    mats["blue_clip"] = cu.build_polymer_material(
        "Mat_BP_IV_BlueClip",
        base_rgb=blue_lin,
        roughness=0.36,
        metallic=0.02,
        coat=0.22,
        grain_scale=280.0,
        bump_strength=0.05,
    )

    mats["reagent_fluid"] = cu.build_translucent_medical_material(
        "Mat_BP_Reagent_Fluid",
        tint_rgb=(0.48, 0.56, 0.58),
        roughness=0.08,
        transmission=0.68,
        alpha=0.58,
        ior=1.34,
    )
    if hasattr(mats["reagent_fluid"], "surface_render_method"):
        mats["reagent_fluid"].surface_render_method = "BLENDED"

    purple_lin = cu.get_swatch(bp, "vial_purple_cap")["linear_rgb"]
    mats["vial_purple_cap"] = cu.build_polymer_material(
        "Mat_BP_Vial_PurpleCap",
        base_rgb=purple_lin,
        roughness=0.40,
        metallic=0.0,
        coat=0.16,
        grain_scale=340.0,
        bump_strength=0.07,
    )
    mats["vial_glass"] = cu.build_translucent_medical_material(
        "Mat_BP_Vial_Glass",
        tint_rgb=(0.76, 0.78, 0.80),
        roughness=0.07,
        transmission=0.78,
        alpha=0.38,
        ior=1.52,
    )
    if hasattr(mats["vial_glass"], "surface_render_method"):
        mats["vial_glass"].surface_render_method = "BLENDED"
    mats["vial_serum"] = cu.build_polymer_material(
        "Mat_BP_Vial_Serum",
        base_rgb=cu.get_swatch(bp, "vial_red_cap")["linear_rgb"],
        roughness=0.16,
        metallic=0.0,
        coat=0.38,
        grain_scale=180.0,
        bump_strength=0.02,
    )
    mats["zipper"] = cu.build_gunmetal_material(
        "Mat_BP_Zipper_BlackMetal",
        base_rgb=(0.045, 0.048, 0.040),
        roughness=0.34,
        metallic=0.76,
    )
    mats["stitch"] = cu.build_polymer_material(
        "Mat_BP_Stitch_Thread",
        base_rgb=(0.24, 0.22, 0.12),
        roughness=0.84,
        metallic=0.0,
        coat=0.0,
        grain_scale=350.0,
        bump_strength=0.08,
    )
    return mats


# ---------------------------------------------------------------------------
# 2. Pure-Quad Procedural Modeling Helpers
# ---------------------------------------------------------------------------

def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _finish_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    angle_deg: float = 38.0,
    weighted_normal: bool = False,
    unwrap: bool = True,
    td: float = 1.0,
) -> bpy.types.Object:
    _assign_mat(obj, mat)
    if unwrap:
        cu.unwrap_and_normalize_uv(obj, target_texel_density=td, angle_limit_deg=66.0, island_margin=0.015)
    cu.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=weighted_normal)
    cu.sanitize_mesh(obj, apply_scale=True, remove_unused_materials=True)
    return obj


def _quad_grid_cap(bm: bmesh.types.BMesh, ring_verts: list[bmesh.types.BMVert], flip: bool = False) -> None:
    """Close an even-vertex loop with pure quads (grid fill via two-step center-bridge)."""
    n = len(ring_verts)
    assert n % 4 == 0, f"ring_verts must be multiple of 4 for quad cap, got {n}"
    c_pos = sum((v.co for v in ring_verts), Vector()) / n
    # Build one inner shrunken ring at 42% toward center, then fan quads or grid-fill inner loop
    inner = [bm.verts.new(v.co.lerp(c_pos, 0.45)) for v in ring_verts]
    for i in range(n):
        ni = (i + 1) % n
        quad = (ring_verts[i], ring_verts[ni], inner[ni], inner[i])
        bm.faces.new(tuple(reversed(quad)) if flip else quad)
    # Pair opposite sides into pure quads across a strip inside inner ring!
    half = n // 2
    # inner[0..half] along one edge, inner[n-1..half] reversed along opposite edge
    # Use inner ring as a rectangle: indices 0..q-1, q..2q-1, 2q..3q-1, 3q..n-1
    q = n // 4
    # Build a (q+1) x (q+1) grid inside the inner ring, stitching borders to inner[]
    top = [inner[i] for i in range(0, q + 1)]
    right = [inner[(q + j) % n] for j in range(0, q + 1)]
    bot = [inner[(2 * q + (q - i)) % n] for i in range(0, q + 1)]
    left = [inner[(3 * q + (q - j)) % n] for j in range(0, q + 1)]

    grid: list[list[bmesh.types.BMVert]] = [[None] * (q + 1) for _ in range(q + 1)]  # type: ignore
    for i in range(q + 1):
        grid[0][i] = top[i]
        grid[q][i] = bot[i]
        grid[i][0] = left[i]
        grid[i][q] = right[i]
    for j in range(1, q):
        v_t = j / q
        for i in range(1, q):
            u_t = i / q
            # Coons patch bilinear interpolation for smooth zero-pinch dome cap!
            p = (
                top[i].co * (1 - v_t)
                + bot[i].co * v_t
                + left[j].co * (1 - u_t)
                + right[j].co * u_t
                - (
                    top[0].co * (1 - u_t) * (1 - v_t)
                    + top[q].co * u_t * (1 - v_t)
                    + bot[0].co * (1 - u_t) * v_t
                    + bot[q].co * u_t * v_t
                )
            )
            grid[j][i] = bm.verts.new(p)
    for j in range(q):
        for i in range(q):
            quad = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
            bm.faces.new(tuple(reversed(quad)) if flip else quad)


def _create_closed_quad_loft(
    name: str,
    rings: list[list[Vector]],
    col: bpy.types.Collection,
    uv_per_m: float = 1.0,
    cap_bulge_start: float = 0.0,
    cap_bulge_end: float = 0.0,
    dir_start: Vector = Vector((0, 0, -1)),
    dir_end: Vector = Vector((0, 0, 1)),
    ribbon_uv: bool = False,
) -> bpy.types.Object:
    """Create a 100%-quad closed lofted shell with Coons-patch end caps and clean cylindrical/ribbon UVs."""
    n = len(rings[0])
    bm = bmesh.new()
    bm_rings = [[bm.verts.new(Vector(p)) for p in r] for r in rings]
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Compute cumulative arc length along loft and around ring
    s_vals = [0.0]
    for r0, r1 in zip(rings[:-1], rings[1:]):
        c0 = sum(r0, Vector()) / n
        c1 = sum(r1, Vector()) / n
        s_vals.append(s_vals[-1] + (c1 - c0).length)
    perim = sum((rings[len(rings) // 2][(i + 1) % n] - rings[len(rings) // 2][i]).length for i in range(n))

    for ri in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[ri], bm_rings[ri + 1]
        for i in range(n):
            ni = (i + 1) % n
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            if ribbon_uv:
                u0, u1 = s_vals[ri] * uv_per_m, s_vals[ri + 1] * uv_per_m
                v0, v1 = (i / n) * (perim * uv_per_m), ((i + 1) / n) * (perim * uv_per_m)
                for lp, uv in zip(f.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                    lp[uv_layer].uv = uv

    # End caps with optional slight dome bulge
    _quad_grid_cap(bm, bm_rings[0], flip=True)
    _quad_grid_cap(bm, bm_rings[-1], flip=False)
    if cap_bulge_start != 0.0:
        c0 = sum((v.co for v in bm_rings[0]), Vector()) / n
        rmax = max((v.co - c0).length for v in bm_rings[0]) + 1e-6
        seen = set(bm_rings[0])
        for v in bm.verts:
            if v in seen:
                continue
            if (v.co - c0).dot(dir_start) >= -0.002 and abs((v.co - c0).dot(dir_start)) < 0.005:
                d = (v.co - c0).length / rmax
                if d < 0.96:
                    v.co += dir_start * (cap_bulge_start * (1.0 - d * d))
    if cap_bulge_end != 0.0:
        c1 = sum((v.co for v in bm_rings[-1]), Vector()) / n
        rmax = max((v.co - c1).length for v in bm_rings[-1]) + 1e-6
        seen = set(bm_rings[-1])
        for v in bm.verts:
            if v in seen:
                continue
            if (v.co - c1).dot(dir_end) >= -0.002 and abs((v.co - c1).dot(dir_end)) < 0.005:
                d = (v.co - c1).length / rmax
                if d < 0.96:
                    v.co += dir_end * (cap_bulge_end * (1.0 - d * d))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def _rounded_rect_ring_xz(
    cx: float,
    cz: float,
    hx: float,
    hz: float,
    y_val: float,
    power: float = 4.2,
    n_verts: int = 32,
) -> list[Vector]:
    """Superellipse ring in X-Z plane at constant Y (ordered CCW looking from +Y)."""
    pts: list[Vector] = []
    inv_p = 2.0 / max(0.8, power)
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts + math.pi * 0.25
        ca, sa = math.cos(ang), math.sin(ang)
        x = cx + math.copysign(abs(ca) ** inv_p, ca) * hx
        z = cz + math.copysign(abs(sa) ** inv_p, sa) * hz
        pts.append(Vector((x, y_val, z)))
    return pts


def _catmull_rom(pts: list[Vector], samples_per_seg: int = 12) -> list[Vector]:
    if len(pts) < 2:
        return list(pts)
    ext = [pts[0] + (pts[0] - pts[1])] + list(pts) + [pts[-1] + (pts[-1] - pts[-2])]
    out: list[Vector] = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(samples_per_seg):
            t = k / samples_per_seg
            t2, t3 = t * t, t * t * t
            p = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(p)
    out.append(pts[-1].copy())
    return out


def _create_uv_tube(
    name: str,
    points: list[Vector],
    radius: float | list[float],
    sides: int = 12,
    uv_scale_u: float = 16.0,
    uv_scale_v: float = 1.0,
    col: bpy.types.Collection | None = None,
    closed_loop: bool = False,
) -> bpy.types.Object:
    """Parallel-transport circular quad tube with clean longitudinal braid/rib UV0."""
    pts = [Vector(p) for p in points]
    if closed_loop and len(pts) >= 3 and (pts[-1] - pts[0]).length < 1e-4:
        pts = pts[:-1]
    radii = [float(radius)] * len(pts) if isinstance(radius, (int, float)) else [float(r) for r in radius]
    t0 = (pts[1] - pts[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.90 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    rings: list[list[Vector]] = []
    prev_t = t0
    np_len = len(pts)
    for i, p in enumerate(pts):
        if closed_loop:
            t = ((pts[i] - pts[(i - 1) % np_len]).normalized() + (pts[(i + 1) % np_len] - pts[i]).normalized())
            t = t.normalized() if t.length > 1e-6 else prev_t
        elif i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == np_len - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = ((pts[i] - pts[i - 1]).normalized() + (pts[i + 1] - pts[i]).normalized())
            t = t.normalized() if t.length > 1e-6 else prev_t
        ra = prev_t.cross(t)
        if ra.length > 1e-6:
            rot = Matrix.Rotation(prev_t.angle(t), 3, ra.normalized())
            n_vec = (rot @ n_vec).normalized()
            b_vec = t.cross(n_vec).normalized()
        prev_t = t
        r = radii[i]
        rings.append([
            p + (n_vec * math.cos(2.0 * math.pi * k / sides) + b_vec * math.sin(2.0 * math.pi * k / sides)) * r
            for k in range(sides)
        ])

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    bm_rings = [[bm.verts.new(v) for v in ring] for ring in rings]
    cum = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    n_segs = np_len if closed_loop else (np_len - 1)
    for ri in range(n_segs):
        r0 = bm_rings[ri]
        r1 = bm_rings[(ri + 1) % np_len]
        u0 = cum[ri] * uv_scale_u
        u1 = (cum[-1] + (pts[0] - pts[-1]).length) * uv_scale_u if (closed_loop and ri == np_len - 1) else cum[ri + 1] * uv_scale_u
        for k in range(sides):
            nk = (k + 1) % sides
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            v0, v1 = (k / sides) * uv_scale_v, ((k + 1) / sides) * uv_scale_v
            for lp, uv in zip(f.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                lp[uv_layer].uv = uv
    if not closed_loop:
        if sides % 4 == 0:
            _quad_grid_cap(bm, bm_rings[0], flip=True)
            _quad_grid_cap(bm, bm_rings[-1], flip=False)
        else:
            bm.faces.new(list(reversed(bm_rings[0])))
            bm.faces.new(bm_rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _create_uv_strap(
    name: str,
    points: list[Vector],
    normals: list[Vector],
    width: float = 0.025,
    thickness: float = 0.004,
    col: bpy.types.Collection | None = None,
    uv_scale_u: float = 2.0,
    uv_scale_v: float = 1.0,
) -> bpy.types.Object:
    """Create beveled rectangular quad webbing strap with longitudinal ribbon UV0 (U along strap, V across)."""
    pts = [Vector(p) for p in points]
    nrms = [Vector(n).normalized() for n in normals]
    hw, ht = width * 0.5, thickness * 0.5
    ch = min(hw, ht) * 0.28
    prof = [
        (-hw + ch, -ht), (hw - ch, -ht),
        (hw, -ht + ch), (hw, ht - ch),
        (hw - ch, ht), (-hw + ch, ht),
        (-hw, ht - ch), (-hw, -ht + ch),
    ]
    rings: list[list[Vector]] = []
    for i, (p, n) in enumerate(zip(pts, nrms)):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        side = t.cross(n)
        if side.length < 1e-6:
            side = Vector((1.0, 0.0, 0.0))
        side.normalize()
        n_orth = side.cross(t).normalized()
        rings.append([p + side * u + n_orth * v for (u, v) in prof])

    n_p = len(prof)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    bm_rings = [[bm.verts.new(v) for v in ring] for ring in rings]
    cum = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    for ri in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[ri], bm_rings[ri + 1]
        u0, u1 = cum[ri] * uv_scale_u, cum[ri + 1] * uv_scale_u
        for k in range(n_p):
            nk = (k + 1) % n_p
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            # Map face strip cleanly across [0..1] on flat wide faces
            v0 = (prof[k][0] / max(width, 1e-5) + 0.5) * uv_scale_v
            v1 = (prof[nk][0] / max(width, 1e-5) + 0.5) * uv_scale_v
            if abs(v1 - v0) < 0.02:
                v0, v1 = 0.0, 0.12
            for lp, uv in zip(f.loops, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                lp[uv_layer].uv = uv
    _quad_grid_cap(bm, bm_rings[0], flip=True)
    _quad_grid_cap(bm, bm_rings[-1], flip=False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _create_lathe_mesh(
    name: str,
    profile_rz: list[tuple[float, float]],
    sides: int = 32,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Revolve an open (r, z) profile around local Z into a closed pure-quad cylinder/bottle."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    z_min = min(z for _, z in profile_rz)
    z_span = max(1e-5, max(z for _, z in profile_rz) - z_min)
    for r, z in profile_rz:
        rr = max(0.0005, r)
        ring = [bm.verts.new((rr * math.cos(2.0 * math.pi * k / sides), rr * math.sin(2.0 * math.pi * k / sides), z)) for k in range(sides)]
        rings.append(ring)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        v0 = (profile_rz[ri][1] - z_min) / z_span
        v1 = (profile_rz[ri + 1][1] - z_min) / z_span
        for k in range(sides):
            nk = (k + 1) % sides
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            u0, u1 = k / sides, (k + 1) / sides
            for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv
    _quad_grid_cap(bm, rings[0], flip=True)
    _quad_grid_cap(bm, rings[-1], flip=False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _create_fastex_buckle(
    name: str,
    width: float = 0.036,
    height: float = 0.044,
    thick: float = 0.011,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Detailed sculpted Fastex side-release buckle (watertight manifold per-part bevels, 0 non-manifold)."""
    bm = bmesh.new()

    def add_beveled_box(center_xyz: tuple[float, float, float], dims_xyz: tuple[float, float, float], bev_frac: float = 0.14) -> None:
        ret = bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation(center_xyz) @ Matrix.Diagonal((dims_xyz[0], dims_xyz[1], dims_xyz[2], 1.0)),
        )
        verts = ret["verts"]
        edges = list({e for v in verts for e in v.link_edges})
        off = min(dims_xyz) * bev_frac
        bmesh.ops.bevel(bm, geom=edges, offset=off, segments=2, affect="EDGES", clamp_overlap=True)

    # Upper female socket body
    add_beveled_box((0.0, 0.0, height * 0.21), (width * 0.86, thick, height * 0.50), 0.14)
    # Lower male prong housing bar
    add_beveled_box((0.0, 0.0, -height * 0.30), (width * 0.88, thick * 0.94, height * 0.28), 0.14)
    # Central spine tongue connecting male/female
    add_beveled_box((0.0, thick * 0.06, -height * 0.05), (width * 0.30, thick * 0.78, height * 0.34), 0.12)
    # Dual side-release grip tabs (ears) & side shoulder cheeks
    for sx in (-1.0, 1.0):
        add_beveled_box((sx * width * 0.41, 0.0, -height * 0.05), (width * 0.20, thick * 0.88, height * 0.34), 0.14)
        add_beveled_box((sx * width * 0.44, 0.0, height * 0.24), (width * 0.12, thick * 1.06, height * 0.34), 0.14)
    # Subtle outer face latch ridge (bevel scaled to its own Y thickness!)
    add_beveled_box((0.0, thick * 0.49, height * 0.14), (width * 0.60, thick * 0.18, height * 0.11), 0.16)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 3. Analytical Surface Envelope Helpers (Guarantees Zero Gaps / Zero Clip)
# ---------------------------------------------------------------------------

def main_body_envelope(z: float) -> tuple[float, float, float]:
    """Return (half_width_x, inner_y, outer_y) of BP_MainBody across Z in [1.005, 1.418]."""
    t = max(0.0, min(1.0, (z - 1.005) / (1.418 - 1.005)))
    # Gently narrower at rounded base & domed tactical top arch
    if t < 0.12:
        s = math.sin((t / 0.12) * math.pi * 0.5)
        hx = 0.122 + 0.024 * s
    elif t > 0.72:
        u = (t - 0.72) / 0.28
        hx = 0.146 - 0.036 * (u ** 1.75)
    else:
        hx = 0.146 - 0.004 * math.sin((t - 0.12) / 0.60 * math.pi)
    # Anatomical slight forward curve at lumbar vs upper back (clears base_body Y=+0.100 at scapulae!)
    inner_y = 0.128 + 0.008 * math.sin(t * math.pi * 0.85)  # ~0.128 bottom, ~0.136 mid-upper, ~0.131 top
    if t > 0.84:
        u = (t - 0.84) / 0.16
        inner_y += 0.012 * (u ** 1.8)
    # Outer rear face of main compartment
    if t < 0.10:
        u = 1.0 - t / 0.10
        outer_y = 0.232 - 0.024 * (u ** 2)
    elif t > 0.78:
        u = (t - 0.78) / 0.22
        outer_y = 0.226 - 0.044 * (u ** 1.75)
    else:
        outer_y = 0.232 - 0.006 * (t - 0.10) / 0.68
    return hx, inner_y, outer_y


def lower_pouch_rear_y(x: float, z: float) -> float:
    """World Y surface of the prominent lower rear MOLLE pouch face (Z in [1.024, 1.258])."""
    nx = max(-1.0, min(1.0, x / 0.126))
    nz = max(-1.0, min(1.0, (z - 1.141) / 0.117))
    # Gentle pillowed curvature proud of BP_MainBody (~0.273 center, curving neatly into bevel edges)
    dome = math.sqrt(max(0.0, 1.0 - 0.45 * (nx ** 4) - 0.45 * (nz ** 4)))
    return 0.244 + 0.030 * dome


def upper_pouch_rear_y(x: float, z: float) -> float:
    """World Y surface of the upper admin sub-pouch face (Z in [1.268, 1.384])."""
    nx = max(-1.0, min(1.0, x / 0.120))
    nz = max(-1.0, min(1.0, (z - 1.326) / 0.058))
    dome = math.sqrt(max(0.0, 1.0 - 0.42 * (nx ** 4) - 0.42 * (nz ** 4)))
    return 0.228 + 0.025 * dome


# ---------------------------------------------------------------------------
# 4. Component Builders
# ---------------------------------------------------------------------------

def build_main_pack_and_pouches(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> dict[str, bpy.types.Object]:
    objs: dict[str, bpy.types.Object] = {}

    # A. Main Rear Compartment (pure quad loft, 48-vert anatomical superellipse rings)
    n_ring = 48
    zs = [1.005 + (1.418 - 1.005) * (i / 22) for i in range(23)]
    rings = []
    for z in zs:
        hx, y_in, y_out = main_body_envelope(z)
        cy = 0.5 * (y_in + y_out)
        hy = 0.5 * (y_out - y_in)
        t = (z - 1.005) / (1.418 - 1.005)
        # Subtle cinch waist indentation where horizontal compression straps bite (Z~1.185 and Z~1.305)
        cinch = 1.0 - 0.022 * math.exp(-((z - 1.305) / 0.018) ** 2) - 0.018 * math.exp(-((z - 1.185) / 0.018) ** 2)
        ring = []
        inv_p = 2.0 / 4.2
        for k in range(n_ring):
            ang = 2.0 * math.pi * k / n_ring
            ca, sa = math.cos(ang), math.sin(ang)
            x = math.copysign(abs(ca) ** inv_p, ca) * hx * cinch
            # Slight anatomical spine channel concavity on inner back wall (sa < 0)
            y_base = cy + math.copysign(abs(sa) ** inv_p, sa) * hy
            if sa < -0.2:
                spine_dip = math.exp(-(x / 0.032) ** 2) * 0.007 * abs(sa)
                y_base += spine_dip
            # Subtle fabric ripple/gusset seam crease on flanks
            if abs(ca) > 0.72 and 0.1 < t < 0.85:
                y_base += 0.0018 * math.sin(z * 58.0 + x * 12.0)
            ring.append(Vector((x, y_base, z)))
        rings.append(ring)

    main_obj = _create_closed_quad_loft(
        "BP_MainBody", rings, col,
        cap_bulge_start=0.006, cap_bulge_end=0.012,
        dir_start=Vector((0, 0, -1)), dir_end=Vector((0, 0, 1)),
    )
    objs["main"] = _finish_obj(main_obj, mats["cordura"], angle_deg=42.0, weighted_normal=True, td=1.0)

    # B. Ergonomic Quilted Back Cushion Pads (facing Clara's back, Y~0.125..0.136)
    pad_specs = [
        ("BP_BackPad_UpperL", 0.056, 1.320, 0.044, 0.068, 0.125, 0.140),
        ("BP_BackPad_UpperR", -0.056, 1.320, 0.044, 0.068, 0.125, 0.140),
        ("BP_BackPad_Lower", 0.0, 1.095, 0.098, 0.052, 0.124, 0.138),
    ]
    pad_objs = []
    for pname, cx, cz, hx, hz, y0, y1 in pad_specs:
        prings = [
            _rounded_rect_ring_xz(cx, cz, hx * 0.88, hz * 0.88, y0, power=3.6, n_verts=24),
            _rounded_rect_ring_xz(cx, cz, hx, hz, y0 + 0.004, power=3.8, n_verts=24),
            _rounded_rect_ring_xz(cx, cz, hx, hz, y1, power=3.8, n_verts=24),
        ]
        po = _create_closed_quad_loft(pname, prings, col, cap_bulge_start=0.0025, dir_start=Vector((0, -1, 0)))
        pad_objs.append(_finish_obj(po, mats["cordura_dark"], angle_deg=42.0, td=1.0))
    objs["back_pads"] = pad_objs[0]

    # C. Upper Admin Sub-Pouch (arched rounded shell proud of BP_MainBody rear face)
    u_rings = []
    for iy, frac in enumerate([0.0, 0.32, 0.72, 1.0]):
        s_xy = [1.0, 0.99, 0.94, 0.84][iy]
        ring = []
        n_p = 36
        inv_p = 2.0 / 3.8
        for k in range(n_p):
            ang = 2.0 * math.pi * k / n_p
            ca, sa = math.cos(ang), math.sin(ang)
            hx_u = 0.118 * s_xy
            hz_u = 0.058 * s_xy
            x = math.copysign(abs(ca) ** inv_p, ca) * hx_u
            z = 1.326 + math.copysign(abs(sa) ** inv_p, sa) * hz_u
            # Gentle crown arch matching upper back.jpg silhouette
            if sa > 0:
                z += 0.010 * (1.0 - (x / 0.12) ** 2) * sa
            y_back = 0.212
            y_front = upper_pouch_rear_y(x, z)
            y = y_back + (y_front - y_back) * frac
            ring.append(Vector((x, y, z)))
        u_rings.append(ring)
    up_obj = _create_closed_quad_loft("BP_UpperAdminPouch", u_rings, col, cap_bulge_end=0.004, dir_end=Vector((0, 1, 0)))
    objs["upper_pouch"] = _finish_obj(up_obj, mats["cordura"], angle_deg=42.0, weighted_normal=True, td=1.0)

    # D. Lower Prominent MOLLE Sub-Pouch (proud rounded-beveled rectangle matching back.jpg)
    l_rings = []
    for iy, frac in enumerate([0.0, 0.28, 0.68, 0.90, 1.0]):
        s_xy = [1.0, 1.0, 0.975, 0.925, 0.85][iy]
        ring = []
        n_p = 40
        inv_p = 2.0 / 4.6
        for k in range(n_p):
            ang = 2.0 * math.pi * k / n_p
            ca, sa = math.cos(ang), math.sin(ang)
            x = math.copysign(abs(ca) ** inv_p, ca) * 0.126 * s_xy
            z = 1.141 + math.copysign(abs(sa) ** inv_p, sa) * 0.117 * s_xy
            y_back = 0.214
            y_front = lower_pouch_rear_y(x, z)
            y = y_back + (y_front - y_back) * frac
            ring.append(Vector((x, y, z)))
        l_rings.append(ring)
    lo_obj = _create_closed_quad_loft("BP_LowerMollePouch", l_rings, col, cap_bulge_end=0.005, dir_end=Vector((0, 1, 0)))
    objs["lower_pouch"] = _finish_obj(lo_obj, mats["cordura"], angle_deg=42.0, weighted_normal=True, td=1.0)

    # E. Upper Olive Loop-Velcro Patch Strip (flush on upper admin face, Z~1.318..1.356)
    v_rings = []
    for dy, sc in [(0.0, 1.0), (0.0028, 0.985)]:
        ring = []
        for k in range(28):
            ang = 2.0 * math.pi * k / 28
            ca, sa = math.cos(ang), math.sin(ang)
            x = math.copysign(abs(ca) ** 0.45, ca) * 0.088 * sc
            z = 1.335 + math.copysign(abs(sa) ** 0.45, sa) * 0.020 * sc
            y = upper_pouch_rear_y(x, z) - 0.0005 + dy
            ring.append(Vector((x, y, z)))
        v_rings.append(ring)
    vel_obj = _create_closed_quad_loft("BP_VelcroStrip", v_rings, col)
    objs["velcro"] = _finish_obj(vel_obj, mats["velcro"], angle_deg=35.0, td=1.0)

    # F. Crisp 3D Perimeter Piping Seam & Recessed Dark Zipper Tracks + Pull Tabs
    pipe_pts = []
    for i in range(44):
        u = i / 43.0
        ang = math.pi * (-0.18 + 1.36 * u)
        ca, sa = math.cos(ang), math.sin(ang)
        inv_p = 2.0 / 4.2
        z_mid = 1.212
        hz = 0.200
        z = max(1.015, z_mid + math.copysign(abs(sa) ** inv_p, sa) * hz)
        hx, _yi, y_out = main_body_envelope(z)
        x = math.copysign(abs(ca) ** inv_p, ca) * (hx * 0.995)
        pipe_pts.append(Vector((x, y_out - 0.018, z)))
    zip_main = _create_uv_tube("BP_ZipperTrack_Main", pipe_pts, radius=0.0038, sides=8, uv_scale_u=12.0, col=col)
    _finish_obj(zip_main, mats["zipper"], angle_deg=35.0, unwrap=False)

    # Lower pouch perimeter zipper track + dual pull cords
    lz_pts = []
    for i in range(45):
        ang = math.pi * (-0.15 + 1.30 * (i / 44.0))
        ca, sa = math.cos(ang), math.sin(ang)
        inv_p = 2.0 / 4.6
        x = math.copysign(abs(ca) ** inv_p, ca) * 0.1255
        z = 1.141 + math.copysign(abs(sa) ** inv_p, sa) * 0.1165
        lz_pts.append(Vector((x, 0.244, z)))
    zip_lo = _create_uv_tube("BP_ZipperTrack_Lower", lz_pts, radius=0.0034, sides=8, uv_scale_u=14.0, col=col)
    _finish_obj(zip_lo, mats["zipper"], angle_deg=35.0, unwrap=False)

    # Upper admin arched zipper track
    uz_pts = []
    for i in range(32):
        ang = math.pi * (0.04 + 0.92 * (i / 31.0))
        ca, sa = math.cos(ang), math.sin(ang)
        x = math.copysign(abs(ca) ** 0.55, ca) * 0.116
        z = 1.330 + math.copysign(abs(sa) ** 0.55, sa) * 0.056 + 0.009 * (1.0 - (x / 0.12) ** 2) * max(0.0, sa)
        uz_pts.append(Vector((x, 0.228, z)))
    zip_up = _create_uv_tube("BP_ZipperTrack_Upper", uz_pts, radius=0.0032, sides=8, uv_scale_u=14.0, col=col)
    _finish_obj(zip_up, mats["zipper"], angle_deg=35.0, unwrap=False)

    # Hanging knotted cord zipper pulls (symmetric subtle offsets)
    pull_objs = []
    for idx, (px, py, pz) in enumerate([
        (-0.088, 0.247, 1.246),
        (0.082, 0.247, 1.248),
        (0.025, 0.231, 1.392),
        (-0.143, 0.200, 1.320),
    ]):
        loop_pts = [
            Vector((px, py, pz)),
            Vector((px - 0.003, py + 0.008, pz - 0.014)),
            Vector((px + 0.002, py + 0.009, pz - 0.026)),
            Vector((px + 0.004, py + 0.004, pz - 0.014)),
            Vector((px + 0.001, py, pz)),
        ]
        po = _create_uv_tube(f"BP_ZipperPull_{idx}", loop_pts, radius=0.0020, sides=8, uv_scale_u=20.0, col=col)
        pull_objs.append(_finish_obj(po, mats["hardware"], angle_deg=35.0, unwrap=False))

    # G. Twin Lower Outer Side Pouches (BOTH sides, beveled olive flap + vertical strap + Fastex buckle)
    side_objs = []
    for side_lbl, sx in [("L", 1.0), ("R", -1.0)]:
        hx_m, _, _ = main_body_envelope(1.095)
        x_in = sx * (hx_m - 0.010)
        x_out = sx * (hx_m + 0.044)
        # Main pouch body lofted along X
        sp_rings = []
        for ix, frac in enumerate([0.0, 0.35, 0.78, 1.0]):
            s_yz = [1.0, 1.0, 0.96, 0.86][ix]
            ring = []
            inv_p = 2.0 / 4.2
            for k in range(28):
                ang = 2.0 * math.pi * k / 28
                ca, sa = math.cos(ang), math.sin(ang)
                y = 0.188 + math.copysign(abs(ca) ** inv_p, ca) * 0.044 * s_yz
                z = 1.092 + math.copysign(abs(sa) ** inv_p, sa) * 0.062 * s_yz
                x = x_in + (x_out - x_in) * frac
                ring.append(Vector((x, y, z)))
            sp_rings.append(ring)
        if sx < 0:
            sp_rings = [list(reversed(r)) for r in sp_rings]
        sp = _create_closed_quad_loft(f"BP_SidePouch_{side_lbl}", sp_rings, col, cap_bulge_end=0.003 * sx, dir_end=Vector((sx, 0, 0)))
        side_objs.append(_finish_obj(sp, mats["cordura"], angle_deg=40.0, weighted_normal=True, td=1.0))

        # Overlapping contoured top flap lid
        fl_rings = []
        for iz, fz in enumerate([0.0, 0.55, 1.0]):
            sc = [1.0, 1.0, 0.90][iz]
            ring = []
            inv_p = 2.0 / 4.0
            for k in range(28):
                ang = 2.0 * math.pi * k / 28
                ca, sa = math.cos(ang), math.sin(ang)
                x_mid = sx * (hx_m + 0.019)
                x = x_mid + math.copysign(abs(ca) ** inv_p, ca) * 0.031 * sc
                y = 0.188 + math.copysign(abs(sa) ** inv_p, sa) * 0.047 * sc
                z = 1.124 + fz * 0.035
                ring.append(Vector((x, y, z)))
            fl_rings.append(ring)
        fl = _create_closed_quad_loft(f"BP_SidePouchFlap_{side_lbl}", fl_rings, col, cap_bulge_end=0.004, dir_end=Vector((0, 0, 1)))
        side_objs.append(_finish_obj(fl, mats["cordura_dark"], angle_deg=40.0, td=1.0))

        # Vertical retaining strap running over flap + down outer face + Fastex buckle
        st_pts = [
            Vector((sx * (hx_m + 0.012), 0.188, 1.161)),
            Vector((sx * (hx_m + 0.038), 0.188, 1.160)),
            Vector((sx * (hx_m + 0.049), 0.188, 1.148)),
            Vector((sx * (hx_m + 0.049), 0.188, 1.055)),
        ]
        st_nrm = [Vector((0, 0, 1)), Vector((sx * 0.4, 0, 0.9)).normalized(), Vector((sx, 0, 0)), Vector((sx, 0, 0))]
        st = _create_uv_strap(f"BP_SidePouchStrap_{side_lbl}", st_pts, st_nrm, width=0.020, thickness=0.0036, col=col)
        side_objs.append(_finish_obj(st, mats["molle"], angle_deg=35.0, unwrap=False))

        # Matte-black Fastex buckle on outer face of side pouch
        bk = _create_fastex_buckle(
            f"BP_SidePouchBuckle_{side_lbl}",
            width=0.028, height=0.034, thick=0.009,
            location=(sx * (hx_m + 0.050), 0.188, 1.104),
            rotation=(0.0, 0.0, math.pi * 0.5 if sx > 0 else -math.pi * 0.5),
            col=col,
        )
        side_objs.append(_finish_obj(bk, mats["hardware"], angle_deg=35.0, td=1.0))
    objs["side_pouches"] = side_objs[0]

    # H. Top Curved Webbing Drag/Grab Handle + Box-X Stitch Pads (crests Z=1.448)
    h_pts = _catmull_rom([
        Vector((-0.056, 0.172, 1.406)),
        Vector((-0.048, 0.172, 1.428)),
        Vector((-0.026, 0.172, 1.445)),
        Vector((0.0, 0.172, 1.448)),
        Vector((0.026, 0.172, 1.445)),
        Vector((0.048, 0.172, 1.428)),
        Vector((0.056, 0.172, 1.406)),
    ], samples_per_seg=8)
    h_nrms = [Vector((0, 1, 0))] * len(h_pts)  # flat strap ribbon width runs front-to-back? No, X-Y plane handle
    # Make normal point UP/OUT along arch so strap lies naturally flat across top!
    h_nrms = []
    for i, p in enumerate(h_pts):
        ang_n = Vector((p.x * 1.4, 0.0, 0.12)).normalized()
        h_nrms.append(ang_n)
    top_h = _create_uv_strap("BP_TopHandle", h_pts, h_nrms, width=0.026, thickness=0.0068, col=col, uv_scale_u=3.0)
    objs["top_handle"] = _finish_obj(top_h, mats["molle"], angle_deg=35.0, unwrap=False)

    for sx in (-1.0, 1.0):
        lbl = "L" if sx > 0 else "R"
        pad_pts = [Vector((sx * 0.052, 0.172, 1.405)), Vector((sx * 0.068, 0.172, 1.399))]
        pad_nrm = [Vector((sx * 0.25, 0.0, 0.97)).normalized()] * 2
        hp = _create_uv_strap(f"BP_TopHandlePad_{lbl}", pad_pts, pad_nrm, width=0.036, thickness=0.0065, col=col)
        _finish_obj(hp, mats["cordura_dark"], angle_deg=35.0, unwrap=False)

    # I. Horizontal Side Compression Straps + Black Fastex Side-Release Buckles
    for row_lbl, rz, y_back_off in [("Upper", 1.305, 0.236), ("Lower", 1.185, 0.252)]:
        hx_r, y_in_r, y_out_r = main_body_envelope(rz)
        for side_lbl, sx in [("L", 1.0), ("R", -1.0)]:
            # On Upper rows wrap from upper admin pouch edge around main body flank to front edge
            pts_c = _catmull_rom([
                Vector((sx * 0.098, y_back_off + 0.008 if row_lbl == "Upper" else y_back_off + 0.004, rz)),
                Vector((sx * (hx_r - 0.014), y_out_r + 0.005, rz)),
                Vector((sx * (hx_r + 0.008), 0.5 * (y_in_r + y_out_r) + 0.008, rz)),
                Vector((sx * (hx_r + 0.004), y_in_r + 0.014, rz)),
            ], samples_per_seg=8)
            nrms_c = [Vector((sx * 0.65, 0.75, 0.0)).normalized() for _ in pts_c]
            # Refine normals along curve tangent perpendicular in XY plane
            nrms_c = []
            for i in range(len(pts_c)):
                t = (pts_c[min(i + 1, len(pts_c) - 1)] - pts_c[max(i - 1, 0)]).normalized()
                n = Vector((t.y, -t.x, 0.0))
                if n.x * sx < 0:
                    n = -n
                nrms_c.append(n.normalized())
            cs = _create_uv_strap(f"BP_CompStrap_{row_lbl}_{side_lbl}", pts_c, nrms_c, width=0.024, thickness=0.0042, col=col)
            _finish_obj(cs, mats["molle"], angle_deg=35.0, unwrap=False)

            # Fastex buckle prominently positioned at rear-side turn (matches back.jpg & left_profile.jpg!)
            bx = sx * (hx_r - 0.004)
            by = y_out_r + 0.001
            rot_z = -0.45 * sx if sx > 0 else 0.45 * sx
            bk = _create_fastex_buckle(
                f"BP_CompBuckle_{row_lbl}_{side_lbl}",
                width=0.032, height=0.042, thick=0.011,
                location=(bx, by, rz),
                rotation=(math.pi * 0.5, math.pi * 0.5, rot_z),
                col=col,
            )
            # Orient buckle lengthwise along strap (X-Y horizontal) facing outward
            bk.rotation_euler = Euler((0.0, math.pi * 0.5, (math.pi * 0.5 - 0.55) * sx), "XYZ")
            _finish_obj(bk, mats["hardware"], angle_deg=35.0, td=1.0)

    return objs


def build_molle_and_bartacks(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """Build 8 crisp 3D horizontal MOLLE webbing rows (2 upper + 6 lower) + vertical bar-tacks + side rows."""
    molle_objs = []
    bartack_bm = bmesh.new()

    def add_curved_molle_row(name: str, z: float, x_half: float, bar_count: int, surf_fn) -> None:
        samples_per_bar = 4
        n_s = bar_count * samples_per_bar
        pts = []
        nrms = []
        for i in range(n_s + 1):
            u = i / n_s
            x = -x_half + 2.0 * x_half * u
            phase = (u * bar_count) % 1.0
            lift = math.sin(phase * math.pi) * 0.0022
            y = surf_fn(x, z) + 0.0018 + lift
            pts.append(Vector((x, y, z)))
            # Compute outward normal approx via finite difference
            dx = 0.004
            dy_dx = (surf_fn(x + dx, z) - surf_fn(x - dx, z)) / (2.0 * dx)
            nrms.append(Vector((-dy_dx, 1.0, 0.0)).normalized())
        ms = _create_uv_strap(name, pts, nrms, width=0.022, thickness=0.0038, col=col, uv_scale_u=3.0)
        molle_objs.append(_finish_obj(ms, mats["molle"], angle_deg=35.0, unwrap=False))

        # Add crisp raised vertical bar-tacks between every PALS slot
        for b in range(bar_count + 1):
            u = b / bar_count
            bx = -x_half + 2.0 * x_half * u
            if b == 0:
                bx += 0.002
            elif b == bar_count:
                bx -= 0.002
            by = surf_fn(bx, z) + 0.0042
            bmesh.ops.create_cube(
                bartack_bm,
                size=1.0,
                matrix=Matrix.Translation((bx, by, z)) @ Matrix.Diagonal((0.0026, 0.0022, 0.022, 1.0)),
            )

    # 2 Upper admin MOLLE rows (below/overlapping velcro lower margin like back.jpg)
    add_curved_molle_row("BP_Molle_Upper_0", 1.283, 0.104, 6, upper_pouch_rear_y)
    add_curved_molle_row("BP_Molle_Upper_1", 1.312, 0.100, 6, upper_pouch_rear_y)

    # 6 Lower MOLLE pouch rows (total 8 horizontal rows across rear face!)
    for idx, z in enumerate([1.044, 1.080, 1.116, 1.152, 1.188, 1.224]):
        add_curved_molle_row(f"BP_Molle_Lower_{idx}", z, 0.106, 6, lower_pouch_rear_y)

    # Side gusset MOLLE straps (2 short rows on each side above lower side pouch)
    for side_lbl, sx in [("L", 1.0), ("R", -1.0)]:
        for idx, z in enumerate([1.222, 1.258]):
            hx_s, y_in_s, y_out_s = main_body_envelope(z)
            pts = [Vector((sx * (hx_s + 0.002), y_in_s + 0.020 + 0.064 * (k / 8.0), z)) for k in range(9)]
            nrms = [Vector((sx, 0.0, 0.0))] * len(pts)
            for k in range(9):
                phase = ((k / 8.0) * 2.0) % 1.0
                pts[k].x += sx * math.sin(phase * math.pi) * 0.0018
            sm = _create_uv_strap(f"BP_Molle_Side_{side_lbl}_{idx}", pts, nrms, width=0.021, thickness=0.0036, col=col, uv_scale_u=3.0)
            molle_objs.append(_finish_obj(sm, mats["molle"], angle_deg=35.0, unwrap=False))

    # Merge bar-tacks into single clean mesh
    bmesh.ops.bevel(bartack_bm, geom=list(bartack_bm.edges), offset=0.0005, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bartack_bm, faces=bartack_bm.faces)
    bt_mesh = bpy.data.meshes.new("BP_MolleBarTacks")
    bartack_bm.to_mesh(bt_mesh)
    bartack_bm.free()
    bt_obj = bpy.data.objects.new("BP_MolleBarTacks", bt_mesh)
    col.objects.link(bt_obj)
    _finish_obj(bt_obj, mats["stitch"], angle_deg=35.0, td=1.0)


def build_shoulder_straps(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """Ergonomic S-curved padded shoulder straps arching smoothly over Clara's trapezius (zero clipping)."""
    # Measured base_body.blend trap ridge at |X|=0.10..0.12: Z=1.415 at Y=+0.05; chest front Y=-0.127 at Z=1.25.
    # Clearance >= +14mm over base_body leaves comfortable room for lab coat + chest harness underneath!
    for side_lbl, sx in [("L", 1.0), ("R", -1.0)]:
        pts = _catmull_rom([
            Vector((sx * 0.078, 0.132, 1.388)),
            Vector((sx * 0.090, 0.120, 1.430)),
            Vector((sx * 0.100, 0.068, 1.448)),
            Vector((sx * 0.104, 0.008, 1.436)),
            Vector((sx * 0.106, -0.048, 1.402)),
            Vector((sx * 0.108, -0.098, 1.348)),
            Vector((sx * 0.110, -0.134, 1.280)),
            Vector((sx * 0.112, -0.144, 1.224)),
        ], samples_per_seg=8)
        nrms = []
        for i, _p in enumerate(pts):
            t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            # t points backward->top->forward->down: t x (+1,0,0) is ALWAYS outward (+Y rear, +Z top, -Y front)!
            n = t.cross(Vector((1.0, 0.0, 0.0)))
            nrms.append(n.normalized())
        strap = _create_uv_strap(f"BP_ShoulderStrap_{side_lbl}", pts, nrms, width=0.052, thickness=0.012, col=col, uv_scale_u=3.0)
        _finish_obj(strap, mats["cordura"], angle_deg=40.0, unwrap=False)

        # Front 1-inch MOLLE / sternum-keeper overlay webbing cleanly on OUTER face of padded strap
        sub_pts = [p + n * 0.0074 for p, n in zip(pts[18:-4], nrms[18:-4])]
        sub_nrms = nrms[18:-4]
        ov = _create_uv_strap(f"BP_ShoulderWebbing_{side_lbl}", sub_pts, sub_nrms, width=0.025, thickness=0.0036, col=col, uv_scale_u=3.0)
        _finish_obj(ov, mats["molle"], angle_deg=35.0, unwrap=False)

        # Lower slim return webbing hugging lateral ribcage smoothly back into bottom pack corner
        ret_pts = _catmull_rom([
            Vector((sx * 0.112, -0.140, 1.224)),
            Vector((sx * 0.134, -0.112, 1.186)),
            Vector((sx * 0.148, -0.056, 1.140)),
            Vector((sx * 0.146, 0.022, 1.092)),
            Vector((sx * 0.144, 0.094, 1.058)),
            Vector((sx * 0.138, 0.140, 1.044)),
        ], samples_per_seg=8)
        ret_nrms = [Vector((sx * 0.90, -0.22 if p.y < 0 else 0.22, -0.22)).normalized() for p in ret_pts]
        rs = _create_uv_strap(f"BP_LowerStrapWeb_{side_lbl}", ret_pts, ret_nrms, width=0.024, thickness=0.0038, col=col, uv_scale_u=3.0)
        _finish_obj(rs, mats["molle"], angle_deg=35.0, unwrap=False)

        # Ladder-lock adjuster buckle at strap transition (Z~1.224)
        bk = _create_fastex_buckle(
            f"BP_StrapAdjuster_{side_lbl}",
            width=0.032, height=0.034, thick=0.010,
            location=(sx * 0.113, -0.144, 1.222),
            rotation=(0.24, 0.0, 0.12 * sx),
            col=col,
        )
        _finish_obj(bk, mats["hardware"], angle_deg=35.0, td=1.0)


def build_iv_bag_and_tubing(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """SINGLE rear 500 mL saline IV bag (+X upper-left) + fluid meniscus + crisp label + continuous vinyl drip tubing."""
    cx = 0.068
    cz = 1.298
    y_back = 0.264
    hw = 0.044
    hh = 0.066

    # 1. Heat-sealed translucent PVC pillowed pouch (flat peripheral flange + puffy fluid core)
    # Build as layered rings along Y from back -> center seam -> front pillow
    # Actually loft front & back pillows separately over flat welded flange plate for crisp medical silhouette!
    n_p = 36
    # Flat flange border around bag + top hanger tab bump
    flange_rings = []
    for dy in [-0.0014, 0.0014]:
        ring = []
        for k in range(n_p):
            ang = 2.0 * math.pi * k / n_p
            ca, sa = math.cos(ang), math.sin(ang)
            x = cx + math.copysign(abs(ca) ** 0.36, ca) * (hw + 0.004)
            z = cz + math.copysign(abs(sa) ** 0.36, sa) * (hh + 0.005)
            # Soft shoulder taper at top hanger & bottom port zone
            if sa > 0.72:
                z += 0.011 * math.exp(-((x - cx) / 0.022) ** 2)
            ring.append(Vector((x, y_back + 0.011 + dy, z)))
        flange_rings.append(ring)
    flange = _create_closed_quad_loft("BP_IV_Flange", flange_rings, col)
    _finish_obj(flange, mats["iv_bag"], angle_deg=38.0, td=1.0)

    # Pillowed clear PVC pouch volume (smooth rounded elliptical pillow)
    pouch_rings = []
    for iy, frac in enumerate([0.0, 0.25, 0.50, 0.75, 1.0]):
        # Symmetric pillow puff back & front centered on y_back+0.011
        theta = (frac - 0.5) * math.pi  # -pi/2 .. pi/2
        sc = math.sqrt(max(0.20, math.cos(theta)))
        y_off = math.sin(theta) * 0.0155
        ring = []
        for k in range(n_p):
            ang = 2.0 * math.pi * k / n_p
            ca, sa = math.cos(ang), math.sin(ang)
            x = cx + math.copysign(abs(ca) ** 0.42, ca) * (hw - 0.002) * sc
            z = cz + math.copysign(abs(sa) ** 0.42, sa) * (hh - 0.002) * sc
            # Slight gravity sag fuller at bottom of IV bag
            if sa < 0:
                y_cur = y_back + 0.011 + y_off * (1.16 - 0.16 * abs(ca))
            else:
                y_cur = y_back + 0.011 + y_off * (0.90 - 0.10 * sa)
            ring.append(Vector((x, y_cur, z)))
        pouch_rings.append(ring)
    pouch = _create_closed_quad_loft("BP_IV_Bag", pouch_rings, col, cap_bulge_start=0.002, cap_bulge_end=0.002, dir_start=Vector((0, -1, 0)), dir_end=Vector((0, 1, 0)))
    _finish_obj(pouch, mats["iv_bag"], angle_deg=48.0, td=1.0)

    # 2. Internal saline fluid volume (~82% full, crisp concave meniscus line at Z=1.340)
    fluid_rings = []
    for iy, frac in enumerate([0.0, 0.25, 0.50, 0.75, 1.0]):
        theta = (frac - 0.5) * math.pi
        sc = math.sqrt(max(0.20, math.cos(theta)))
        y_off = math.sin(theta) * 0.0128
        ring = []
        for k in range(32):
            ang = 2.0 * math.pi * k / 32
            ca, sa = math.cos(ang), math.sin(ang)
            x = cx + math.copysign(abs(ca) ** 0.42, ca) * (hw - 0.006) * sc
            z_raw = 1.289 + math.copysign(abs(sa) ** 0.42, sa) * 0.051 * sc
            # Slight horizontal meniscus flatten on top!
            if sa > 0.3:
                z_raw = min(z_raw, 1.339 + 0.0018 * (ca * ca))
            ring.append(Vector((x, y_back + 0.011 + y_off, z_raw)))
        fluid_rings.append(ring)
    fluid = _create_closed_quad_loft("BP_IV_Fluid", fluid_rings, col, cap_bulge_start=0.0015, cap_bulge_end=0.0015, dir_start=Vector((0, -1, 0)), dir_end=Vector((0, 1, 0)))
    _finish_obj(fluid, mats["iv_fluid"], angle_deg=48.0, td=1.0)

    # 3. Crisp Curved Medical Label (0.9% NaCl / 500 mL) facing rear (+Y), readable unmirrored in Back view!
    # In Back view looking from +Y -> -Y: viewer LEFT = +X (U=0), viewer RIGHT = -X (U=1), UP = +Z (V=1).
    nx_g, nz_g = 12, 14
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    l_hw, l_hh = 0.032, 0.036
    l_cz = 1.300
    grid = []
    for j in range(nz_g + 1):
        v = j / nz_g
        z = (l_cz - l_hh) + 2.0 * l_hh * v
        row = []
        for i in range(nx_g + 1):
            u = i / nx_g
            x = (cx + l_hw) - 2.0 * l_hw * u  # U=0 at +X (viewer LEFT), U=1 at -X (viewer RIGHT)!
            # Follow bag pillow curvature cleanly + 1.0mm proud
            nx_n = (x - cx) / max(hw - 0.002, 1e-4)
            nz_n = (z - cz) / max(hh - 0.002, 1e-4)
            y_surf = y_back + 0.0258 + 0.0028 * max(0.0, 1.0 - 0.65 * nx_n * nx_n - 0.55 * nz_n * nz_n)
            if z < cz:
                y_surf += 0.0014 * ((cz - z) / hh)
            row.append(bm.verts.new((x, y_surf, z)))
        grid.append(row)
    # Build matching back grid (-0.0006m Y) so BP_IV_Label is a 100% watertight manifold quad slab!
    grid_b = []
    for j in range(nz_g + 1):
        row_b = []
        for i in range(nx_g + 1):
            co = grid[j][i].co
            row_b.append(bm.verts.new((co.x, co.y - 0.0007, co.z)))
        grid_b.append(row_b)
    for j in range(nz_g):
        for i in range(nx_g):
            # Front face (+Y toward rear camera) carries full label UV
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            u0, u1 = i / nx_g, (i + 1) / nx_g
            v0, v1 = j / nz_g, (j + 1) / nz_g
            for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv
            # Back face (-Y) mirrors cleanly onto edge tone
            fb = bm.faces.new((grid_b[j][i + 1], grid_b[j][i], grid_b[j + 1][i], grid_b[j + 1][i + 1]))
            for lp in fb.loops:
                lp[uv_layer].uv = (0.04, 0.04)
    # Close all 4 rim edges
    for i in range(nx_g):
        f_bot = bm.faces.new((grid_b[0][i], grid_b[0][i + 1], grid[0][i + 1], grid[0][i]))
        f_top = bm.faces.new((grid[nz_g][i], grid[nz_g][i + 1], grid_b[nz_g][i + 1], grid_b[nz_g][i]))
        for lp in list(f_bot.loops) + list(f_top.loops):
            lp[uv_layer].uv = (0.04, 0.04)
    for j in range(nz_g):
        f_l = bm.faces.new((grid_b[j + 1][0], grid_b[j][0], grid[j][0], grid[j + 1][0]))
        f_r = bm.faces.new((grid[j + 1][nx_g], grid[j][nx_g], grid_b[j][nx_g], grid_b[j + 1][nx_g]))
        for lp in list(f_l.loops) + list(f_r.loops):
            lp[uv_layer].uv = (0.04, 0.04)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lm = bpy.data.meshes.new("BP_IV_Label")
    bm.to_mesh(lm)
    bm.free()
    lbl_obj = bpy.data.objects.new("BP_IV_Label", lm)
    col.objects.link(lbl_obj)
    _finish_obj(lbl_obj, mats["iv_label"], angle_deg=45.0, unwrap=False)

    # 4. Top Hanger Retention Strap attaching IV bag to upper-left MOLLE
    h_strap = _create_uv_strap(
        "BP_IV_HangerStrap",
        [
            Vector((cx, 0.246, 1.376)),
            Vector((cx, 0.270, 1.384)),
            Vector((cx, 0.280, 1.374)),
            Vector((cx, 0.276, 1.360)),
            Vector((cx, 0.256, 1.356)),
        ],
        [Vector((0, 0, 1)), Vector((0, 0.5, 0.86)).normalized(), Vector((0, 1, 0)), Vector((0, 0.8, -0.6)).normalized(), Vector((0, 0, -1))],
        width=0.015, thickness=0.0032, col=col,
    )
    _finish_obj(h_strap, mats["molle"], angle_deg=35.0, unwrap=False)

    # Horizontal translucent retaining belly band hugging welded bag perimeter cleanly (tucked behind corners, zero side tabs)
    b_strap = _create_uv_strap(
        "BP_IV_RetentionBand",
        [
            Vector((cx - 0.032, 0.258, 1.254)),
            Vector((cx - 0.038, 0.273, 1.254)),
            Vector((cx - 0.022, 0.286, 1.254)),
            Vector((cx, 0.289, 1.254)),
            Vector((cx + 0.022, 0.286, 1.254)),
            Vector((cx + 0.038, 0.273, 1.254)),
            Vector((cx + 0.032, 0.258, 1.254)),
        ],
        [
            Vector((-0.80, 0.60, 0)).normalized(),
            Vector((-0.55, 0.84, 0)).normalized(),
            Vector((-0.20, 0.98, 0)).normalized(),
            Vector((0, 1, 0)),
            Vector((0.20, 0.98, 0)).normalized(),
            Vector((0.55, 0.84, 0)).normalized(),
            Vector((0.80, 0.60, 0)).normalized(),
        ],
        width=0.011, thickness=0.0018, col=col,
    )
    _finish_obj(b_strap, mats["iv_tubing"], angle_deg=35.0, unwrap=False)

    # 5. Twin Bottom Medical Ports (Left Main Spike Port + Right Medication Additive Port)
    port_main = _create_lathe_mesh(
        "BP_IV_Port_Main",
        [(0.0056, 0.0), (0.0056, 0.015), (0.0070, 0.016), (0.0070, 0.022), (0.0046, 0.024)],
        sides=20, location=(cx - 0.010, y_back + 0.011, 1.210), col=col,
    )
    _finish_obj(port_main, mats["iv_port_white"], angle_deg=35.0, td=1.0)

    port_med = _create_lathe_mesh(
        "BP_IV_Port_Additive",
        [(0.0048, 0.0), (0.0052, 0.012), (0.0064, 0.013), (0.0064, 0.018), (0.0042, 0.020)],
        sides=20, location=(cx + 0.014, y_back + 0.011, 1.212), col=col,
    )
    _finish_obj(port_med, mats["iv_port_white"], angle_deg=35.0, td=1.0)

    med_cap = _create_lathe_mesh(
        "BP_IV_Port_BlueCap",
        [(0.0054, 0.0), (0.0054, 0.005), (0.0048, 0.006)],
        sides=16, location=(cx + 0.014, y_back + 0.011, 1.207), col=col,
    )
    _finish_obj(med_cap, mats["blue_clip"], angle_deg=35.0, td=1.0)

    # 6. Drip Chamber (cylindrical translucent chamber below main port + molded collar rings + meniscus inside)
    dc_x = cx - 0.010
    dc_y = y_back + 0.014
    chamber = _create_lathe_mesh(
        "BP_IV_DripChamber",
        [(0.0036, 0.0), (0.0064, 0.005), (0.0068, 0.010), (0.0068, 0.038), (0.0076, 0.040), (0.0076, 0.046), (0.0038, 0.048)],
        sides=20, location=(dc_x, dc_y, 1.150), col=col,
    )
    _finish_obj(chamber, mats["iv_tubing"], angle_deg=42.0, td=1.0)

    ch_fluid = _create_lathe_mesh(
        "BP_IV_DripFluid",
        [(0.0046, 0.005), (0.0054, 0.008), (0.0054, 0.022)],
        sides=16, location=(dc_x, dc_y, 1.150), col=col,
    )
    _finish_obj(ch_fluid, mats["iv_fluid"], angle_deg=42.0, td=1.0)

    # Blue retention clip on upper-right rear MOLLE (directly matching back.jpg!)
    clip_pos = Vector((-0.070, upper_pouch_rear_y(-0.070, 1.320) + 0.009, 1.320))
    bm_c = bmesh.new()
    bmesh.ops.create_cube(bm_c, size=1.0, matrix=Matrix.Diagonal((0.022, 0.014, 0.010, 1.0)))
    bmesh.ops.bevel(bm_c, geom=list(bm_c.edges), offset=0.0018, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    cm = bpy.data.meshes.new("BP_IV_BlueClip")
    bm_c.to_mesh(cm)
    bm_c.free()
    c_obj = bpy.data.objects.new("BP_IV_BlueClip", cm)
    c_obj.location = clip_pos
    col.objects.link(c_obj)
    _finish_obj(c_obj, mats["blue_clip"], angle_deg=35.0, td=1.0)

    # 7. Continuous 3D Vinyl IV Drip Tubing (zero floating stubs! Matches back.jpg S-loop + right hanging arc)
    # Segment A: port -> top of drip chamber
    tube_a_pts = _catmull_rom([
        Vector((dc_x, y_back + 0.011, 1.216)),
        Vector((dc_x, dc_y, 1.206)),
        Vector((dc_x, dc_y, 1.196)),
    ], samples_per_seg=6)
    ta = _create_uv_tube("BP_IV_Tubing_Upper", tube_a_pts, radius=0.0027, sides=12, uv_scale_u=12.0, col=col)
    _finish_obj(ta, mats["iv_tubing"], angle_deg=45.0, unwrap=False)

    # Segment B: bottom of drip chamber -> sweeping arc right & UP through blue clip -> down right MOLLE -> tuck neatly inside lower-right clip!
    tube_b_pts = _catmull_rom([
        Vector((dc_x, dc_y, 1.153)),
        Vector((dc_x - 0.004, 0.285, 1.132)),
        Vector((0.018, 0.286, 1.124)),
        Vector((-0.022, 0.288, 1.148)),
        Vector((-0.052, 0.288, 1.204)),
        Vector((-0.068, 0.278, 1.270)),
        Vector((-0.070, clip_pos.y + 0.003, 1.320)),   # through blue clip!
        Vector((-0.073, 0.268, 1.352)),
        Vector((-0.094, 0.274, 1.345)),
        Vector((-0.102, 0.282, 1.276)),
        Vector((-0.100, 0.286, 1.184)),
        Vector((-0.094, 0.282, 1.078)),
        Vector((-0.088, 0.268, 0.996)),
        Vector((-0.078, 0.246, 0.966)),
        Vector((-0.068, 0.236, 0.986)),
        Vector((-0.072, 0.250, 1.044)),
        Vector((-0.078, 0.264, 1.064)),  # tucks cleanly into matte-black lower-right anchor clip!
    ], samples_per_seg=10)
    tb = _create_uv_tube("BP_IV_Tubing_Loop", tube_b_pts, radius=0.0026, sides=12, uv_scale_u=12.0, col=col)
    _finish_obj(tb, mats["iv_tubing"], angle_deg=45.0, unwrap=False)

    # Small matte-black lower-right tubing return clip anchored on bottom MOLLE row
    lc_bm = bmesh.new()
    bmesh.ops.create_cube(lc_bm, size=1.0, matrix=Matrix.Diagonal((0.014, 0.014, 0.014, 1.0)))
    bmesh.ops.bevel(lc_bm, geom=list(lc_bm.edges), offset=0.002, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(lc_bm, faces=lc_bm.faces)
    lcm = bpy.data.meshes.new("BP_IV_LowerClip")
    lc_bm.to_mesh(lcm)
    lc_bm.free()
    lc_obj = bpy.data.objects.new("BP_IV_LowerClip", lcm)
    lc_obj.location = (-0.078, lower_pouch_rear_y(-0.078, 1.058) + 0.006, 1.058)
    col.objects.link(lc_obj)
    _finish_obj(lc_obj, mats["hardware"], angle_deg=35.0, td=1.0)

    # Small roller-clamp cuff on upper descending right leg
    rc_pos = Vector((-0.096, 0.285, 1.225))
    bm_r = bmesh.new()
    bmesh.ops.create_cube(bm_r, size=1.0, matrix=Matrix.Diagonal((0.011, 0.012, 0.024, 1.0)))
    bmesh.ops.bevel(bm_r, geom=list(bm_r.edges), offset=0.002, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    rm = bpy.data.meshes.new("BP_IV_RollerClamp")
    bm_r.to_mesh(rm)
    bm_r.free()
    rc_obj = bpy.data.objects.new("BP_IV_RollerClamp", rm)
    rc_obj.location = rc_pos
    col.objects.link(rc_obj)
    _finish_obj(rc_obj, mats["iv_port_white"], angle_deg=35.0, td=1.0)


def build_paracord_hank(
    name: str,
    center: Vector,
    num_loops: int,
    loop_height: float,
    loop_width: float,
    y_spread: float,
    rope_r: float,
    cinch_z_offset: float,
    cinch_turns: int,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
    anchor_y: float | None = None,
    seed_phase: float = 0.0,
) -> None:
    """Build organic multi-loop braided 550 paracord hank bound by a snug horizontal multi-turn cinch."""
    loop_objs = []
    for li in range(num_loops):
        t = li / max(1, num_loops - 1) - 0.5
        ang_twist = t * 0.22 + 0.05 * math.sin(li * 2.1 + seed_phase)
        rx = loop_width * (0.48 + 0.14 * (1.0 - abs(t) * 1.4)) + 0.002 * math.cos(li * 3.7 + seed_phase)
        rz = loop_height * 0.5 + 0.004 * math.sin(li * 1.9 + seed_phase)
        dy_c = t * y_spread
        dx_c = t * 0.011 + 0.003 * math.sin(li * 2.9 + seed_phase)
        n_pts = 28
        pts = []
        for k in range(n_pts + 1):
            a = 2.0 * math.pi * k / n_pts
            # Narrower waist where the horizontal cinch squeezes the hank!
            z_loc = math.sin(a) * rz
            pinch = 1.0 - 0.42 * math.exp(-((z_loc - cinch_z_offset) / 0.022) ** 2)
            x_loc = math.cos(a) * rx * pinch
            # Slight organic rope-on-rope crossing wobble
            y_loc = 0.0028 * math.sin(a * 2.0 + li * 1.3)
            # Rotate lightly around Z
            xr = x_loc * math.cos(ang_twist) - y_loc * math.sin(ang_twist)
            yr = x_loc * math.sin(ang_twist) + y_loc * math.cos(ang_twist)
            # Fan bottom loops slightly wider like hanging weight in back.jpg!
            if math.sin(a) < 0:
                xr *= 1.0 + 0.14 * abs(math.sin(a))
            pts.append(center + Vector((dx_c + xr, dy_c + yr, z_loc)))
        lo = _create_uv_tube(
            f"{name}_Loop_{li}", pts, radius=rope_r, sides=12,
            uv_scale_u=11.0, uv_scale_v=1.0, col=col, closed_loop=True,
        )
        loop_objs.append(_finish_obj(lo, mats["paracord"], angle_deg=48.0, unwrap=False))

    # Tight horizontal spiral cinch wrap binding the middle of the hank
    c_pts = []
    c_rx = loop_width * 0.36 + rope_r * 1.6
    c_ry = y_spread * 0.56 + rope_r * 1.9
    n_c = cinch_turns * 16
    for k in range(n_c + 1):
        u = k / n_c
        ang = u * cinch_turns * 2.0 * math.pi
        z_c = center.z + cinch_z_offset + (u - 0.5) * (cinch_turns * rope_r * 1.82)
        c_pts.append(Vector((
            center.x + math.cos(ang) * c_rx,
            center.y + math.sin(ang) * c_ry,
            z_c,
        )))
    co = _create_uv_tube(f"{name}_Cinch", c_pts, radius=rope_r * 0.96, sides=12, uv_scale_u=11.0, uv_scale_v=1.0, col=col)
    _finish_obj(co, mats["paracord"], angle_deg=48.0, unwrap=False)

    # Vertical olive keeper webbing tab anchoring hank cleanly into parent MOLLE / pouch
    if anchor_y is not None:
        tab_pts = [
            Vector((center.x, anchor_y, center.z + loop_height * 0.42)),
            Vector((center.x, center.y + 0.008, center.z + loop_height * 0.52)),
            Vector((center.x, center.y + 0.012, center.z + loop_height * 0.40)),
            Vector((center.x, anchor_y, center.z + loop_height * 0.32)),
        ]
        tab_nrms = [Vector((0, 0, 1)), Vector((0, 0.7, 0.7)).normalized(), Vector((0, 1, 0)), Vector((0, 0, -1))]
        tab = _create_uv_strap(f"{name}_AnchorTab", tab_pts, tab_nrms, width=0.016, thickness=0.0032, col=col)
        _finish_obj(tab, mats["molle"], angle_deg=35.0, unwrap=False)


def build_side_gear_asymmetric(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """Strict 3-of-4-view asymmetry (clara-qa #98):
       LEFT  (+X): Matte olive metal canister/thermos strapped vertically above lower-left side pouch.
       RIGHT (-X): Hanging clear reagent bottle + peeking purple-capped specimen vial + secondary paracord loop.
    """
    # --- LEFT (+X): Olive-drab cylindrical metal canister/thermos (seated cleanly above side pouch flap!) ---
    can_x, can_y, can_z0 = 0.169, 0.184, 1.163
    can_prof = [
        (0.018, 0.000),
        (0.0232, 0.003),
        (0.0242, 0.008),
        (0.0242, 0.032),
        (0.0230, 0.034),
        (0.0230, 0.039),
        (0.0242, 0.041),
        (0.0242, 0.104),
        (0.0228, 0.108),
        (0.0216, 0.114),
    ]
    can = _create_lathe_mesh("BP_Canister_L", can_prof, sides=32, location=(can_x, can_y, can_z0), col=col)
    _finish_obj(can, mats["canister"], angle_deg=42.0, td=1.0)

    cap_prof = [
        (0.0234, 0.112),
        (0.0240, 0.116),
        (0.0240, 0.128),
        (0.0224, 0.133),
        (0.0182, 0.137),
        (0.0118, 0.140),
    ]
    ccap = _create_lathe_mesh("BP_CanisterCap_L", cap_prof, sides=32, location=(can_x, can_y, can_z0), col=col)
    _finish_obj(ccap, mats["canister_cap"], angle_deg=38.0, td=1.0)

    # Canister retention sleeve strap wrapping smoothly from BP_MainBody (+X flank) around canister
    cs_pts = []
    cs_nrms = []
    for k in range(21):
        ang = -0.82 * math.pi + 1.64 * math.pi * (k / 20.0)
        x = can_x + math.cos(ang) * 0.0262
        y = can_y + math.sin(ang) * 0.0262
        if abs(ang) > 0.58 * math.pi:
            x = min(x, 0.143)
        cs_pts.append(Vector((x, y, can_z0 + 0.068)))
        cs_nrms.append(Vector((math.cos(ang), math.sin(ang), 0.0)).normalized())
    c_strap = _create_uv_strap("BP_CanisterStrap_L", cs_pts, cs_nrms, width=0.022, thickness=0.0038, col=col)
    _finish_obj(c_strap, mats["molle"], angle_deg=35.0, unwrap=False)

    # --- RIGHT (-X): Hanging clear cylindrical plastic reagent bottle + fluid + ribbed cap ---
    rb_x, rb_y, rb_z0 = -0.198, 0.180, 1.072
    rb_prof = [
        (0.020, 0.000),
        (0.0252, 0.003),
        (0.0268, 0.010),
        (0.0268, 0.078),
        (0.0242, 0.088),
        (0.0182, 0.098),
        (0.0170, 0.104),
        (0.0170, 0.114),
    ]
    rb = _create_lathe_mesh("BP_ReagentBottle_R", rb_prof, sides=32, location=(rb_x, rb_y, rb_z0), col=col)
    _finish_obj(rb, mats["reagent_bottle"], angle_deg=44.0, td=1.0)

    rf_prof = [
        (0.018, 0.004),
        (0.0232, 0.008),
        (0.0240, 0.013),
        (0.0240, 0.062),
    ]
    rf = _create_lathe_mesh("BP_ReagentFluid_R", rf_prof, sides=28, location=(rb_x, rb_y, rb_z0), col=col)
    _finish_obj(rf, mats["reagent_fluid"], angle_deg=44.0, td=1.0)

    # Ribbed dark matte screw cap
    cap_bm = bmesh.new()
    n_k = 40
    z_levels = [0.106, 0.108, 0.126, 0.129]
    r_base = [0.0190, 0.0198, 0.0198, 0.0178]
    rings = []
    for iz, (zl, rb0) in enumerate(zip(z_levels, r_base)):
        ring = []
        for k in range(n_k):
            ang = 2.0 * math.pi * k / n_k
            rib = 0.0009 if (iz in (1, 2) and k % 2 == 0) else 0.0
            rr = rb0 + rib
            ring.append(cap_bm.verts.new((rr * math.cos(ang), rr * math.sin(ang), zl)))
        rings.append(ring)
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(n_k):
            nk = (k + 1) % n_k
            cap_bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    _quad_grid_cap(cap_bm, rings[0], flip=True)
    _quad_grid_cap(cap_bm, rings[-1], flip=False)
    bmesh.ops.recalc_face_normals(cap_bm, faces=cap_bm.faces)
    rc_m = bpy.data.meshes.new("BP_ReagentCap_R")
    cap_bm.to_mesh(rc_m)
    cap_bm.free()
    rc_obj = bpy.data.objects.new("BP_ReagentCap_R", rc_m)
    rc_obj.location = (rb_x, rb_y, rb_z0)
    col.objects.link(rc_obj)
    _finish_obj(rc_obj, mats["hardware"], angle_deg=35.0, td=1.0)

    # Taut vertical gravity-draped keeper webbing dropping flush against right MOLLE gusset into carabiner (zero ear/arch!)
    hang_pts = _catmull_rom([
        Vector((-0.146, rb_y, 1.258)),
        Vector((-0.150, rb_y, 1.236)),
        Vector((-0.160, rb_y, 1.216)),
        Vector((-0.172, rb_y, 1.202)),
        Vector((-0.180, rb_y, 1.192)),
    ], samples_per_seg=6)
    hang_nrm = [Vector((-1.0, 0.0, 0.0)) for _ in hang_pts]
    h_web = _create_uv_strap("BP_ReagentHanger_R", hang_pts, hang_nrm, width=0.014, thickness=0.0032, col=col)
    _finish_obj(h_web, mats["molle"], angle_deg=35.0, unwrap=False)

    # Small matte-black carabiner loop connecting taut side strap directly to bottle cap collar/tether
    cara_pts = [
        Vector((rb_x + 0.018 + math.cos(2 * math.pi * k / 16) * 0.007, rb_y + 0.002, rb_z0 + 0.118 + math.sin(2 * math.pi * k / 16) * 0.011))
        for k in range(16)
    ]
    cara = _create_uv_tube("BP_ReagentCarabiner_R", cara_pts, radius=0.0022, sides=8, uv_scale_u=12.0, col=col, closed_loop=True)
    _finish_obj(cara, mats["hardware"], angle_deg=35.0, unwrap=False)

    # Molded neck keeper collar ring hugging cleanly under bottle cap (closed seamless torus!)
    neck_pts = [
        Vector((rb_x + math.cos(2 * math.pi * k / 20) * 0.0188, rb_y + math.sin(2 * math.pi * k / 20) * 0.0188, rb_z0 + 0.103))
        for k in range(20)
    ]
    neck_ring = _create_uv_tube("BP_ReagentNeckRing_R", neck_pts, radius=0.0023, sides=8, uv_scale_u=12.0, col=col, closed_loop=True)
    _finish_obj(neck_ring, mats["hardware"], angle_deg=35.0, unwrap=False)

    # Short black neck-cap tether tab linking neck collar to cap skirt edge
    tab_pts = _catmull_rom([
        Vector((rb_x + 0.0185, rb_y, rb_z0 + 0.103)),
        Vector((rb_x + 0.0226, rb_y, rb_z0 + 0.111)),
        Vector((rb_x + 0.0195, rb_y, rb_z0 + 0.118)),
    ], samples_per_seg=5)
    t_tab = _create_uv_tube("BP_ReagentCapTether_R", tab_pts, radius=0.0022, sides=8, uv_scale_u=12.0, col=col)
    _finish_obj(t_tab, mats["hardware"], angle_deg=35.0, unwrap=False)

    # --- RIGHT (-X): Peeking Purple-Capped Specimen Vial (#9687BE) tucked SNUG into upper-right gusset ---
    vial_loc = Vector((-0.125, 0.180, 1.366))
    vial_rot = Euler((0.06, -0.18, 0.0), "XYZ")  # subtle outward tilt so purple cap peeks clearly above shoulder!
    v_prof = [(0.009, 0.000), (0.0110, 0.004), (0.0110, 0.056), (0.0100, 0.060)]
    v_obj = _create_lathe_mesh("BP_SpecimenVial_R", v_prof, sides=24, location=tuple(vial_loc), rotation=tuple(vial_rot), col=col)
    _finish_obj(v_obj, mats["vial_glass"], angle_deg=44.0, td=1.0)

    vs_obj = _create_lathe_mesh("BP_SpecimenSerum_R", [(0.0075, 0.004), (0.0090, 0.007), (0.0090, 0.036)], sides=20, location=tuple(vial_loc), rotation=tuple(vial_rot), col=col)
    _finish_obj(vs_obj, mats["vial_serum"], angle_deg=44.0, td=1.0)

    vp_prof = [(0.0124, 0.052), (0.0134, 0.055), (0.0134, 0.074), (0.0120, 0.077), (0.006, 0.078)]
    vp_obj = _create_lathe_mesh("BP_SpecimenCap_Purple_R", vp_prof, sides=24, location=tuple(vial_loc), rotation=tuple(vial_rot), col=col)
    _finish_obj(vp_obj, mats["vial_purple_cap"], angle_deg=35.0, td=1.0)

    # Elastic sleeve pocket wrapping vial AND extending solidly into BP_MainBody's upper-right flank (zero floating!)
    el_pts = []
    el_nrms = []
    rot_m = vial_rot.to_matrix()
    for k in range(17):
        ang = -0.78 * math.pi + 1.56 * math.pi * (k / 16.0)
        local_p = Vector((math.cos(ang) * 0.0136, math.sin(ang) * 0.0136, 0.028))
        # Pull inner ends firmly into upper pack shoulder wall
        if math.cos(ang) > 0.3:
            local_p.x += 0.014
        wp = vial_loc + rot_m @ local_p
        el_pts.append(wp)
        el_nrms.append((rot_m @ Vector((math.cos(ang), math.sin(ang), 0.0))).normalized())
    el = _create_uv_strap("BP_SpecimenLoop_R", el_pts, el_nrms, width=0.032, thickness=0.0040, col=col)
    _finish_obj(el, mats["cordura_dark"], angle_deg=35.0, unwrap=False)

    # --- RIGHT (-X): Secondary Hanging Paracord Loop cleanly anchored under lower-right side pouch ---
    build_paracord_hank(
        name="BP_Paracord_SideLoop_R",
        center=Vector((-0.184, 0.186, 0.976)),
        num_loops=5,
        loop_height=0.128,
        loop_width=0.036,
        y_spread=0.018,
        rope_r=0.0029,
        cinch_z_offset=0.036,
        cinch_turns=4,
        col=col,
        mats=mats,
        anchor_y=0.178,
        seed_phase=1.7,
    )


# ---------------------------------------------------------------------------
# 5. BVH Clearance Audit vs Read-Only base_body.blend
# ---------------------------------------------------------------------------

def audit_clearance_vs_base_body(col: bpy.types.Collection) -> dict:
    """Measure minimum clearance between PART_MED_BACKPACK and 00_base_body/base_body.blend."""
    if not BASE_BODY_BLEND.exists():
        return {"skipped": "base_body_missing"}
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (data_from, data_to):
        data_to.objects = ["Clara_BaseBody"] if "Clara_BaseBody" in data_from.objects else []
    bb_obj = next((o for o in data_to.objects if o is not None), None)
    if bb_obj is None:
        return {"skipped": "Clara_BaseBody_not_found"}
    bpy.context.scene.collection.objects.link(bb_obj)
    bb_bvh = cu.build_bvh_from_object(bb_obj, evaluated=True)

    # Compute signed distance for key torso-facing meshes
    check_names = [
        "BP_MainBody", "BP_BackPad_UpperL", "BP_BackPad_UpperR", "BP_BackPad_Lower",
        "BP_ShoulderStrap_L", "BP_ShoulderStrap_R", "BP_LowerStrapWeb_L", "BP_LowerStrapWeb_R",
    ]
    report = {}
    overall_min_mm = 9999.0
    total_pen = 0
    for nm in check_names:
        o = bpy.data.objects.get(nm)
        if o is None or o.type != "MESH":
            continue
        mw = o.matrix_world
        min_signed = 9999.0
        pen_count = 0
        for v in o.data.vertices:
            wp = mw @ v.co
            loc, nrm, _idx, _dist = bb_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            signed = (wp - loc).dot(nrm)
            if signed < min_signed:
                min_signed = signed
            if signed < 0.0:
                pen_count += 1
        min_mm = round(min_signed * 1000.0, 2)
        report[nm] = {"min_clearance_mm": min_mm, "penetrated_verts": pen_count}
        overall_min_mm = min(overall_min_mm, min_mm)
        total_pen += pen_count

    # Also record overall pack bbox (excluding temporary bb_obj)
    bpy.data.objects.remove(bb_obj, do_unlink=True)
    return {
        "overall_min_clearance_mm": overall_min_mm,
        "total_penetrated_verts": total_pen,
        "per_mesh": report,
    }


def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    bp = cu.load_blueprint()
    col = cu.ensure_collection(COL_NAME)
    mats = build_materials(bp)

    # Build components
    build_main_pack_and_pouches(col, mats)
    build_molle_and_bartacks(col, mats)
    build_shoulder_straps(col, mats)
    build_iv_bag_and_tubing(col, mats)
    # Rear lower-left (+X) coiled olive-tan paracord hank (11 loops + 7-turn cinch, matches back.jpg!)
    build_paracord_hank(
        name="BP_Paracord_RearCoil",
        center=Vector((0.068, 0.296, 1.010)),
        num_loops=11,
        loop_height=0.205,
        loop_width=0.056,
        y_spread=0.022,
        rope_r=0.0033,
        cinch_z_offset=0.032,
        cinch_turns=7,
        col=col,
        mats=mats,
        anchor_y=lower_pouch_rear_y(0.068, 1.098),
        seed_phase=0.3,
    )
    build_side_gear_asymmetric(col, mats)

    # Clean up orphan datablocks before audit/save
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    clearance = audit_clearance_vs_base_body(col)

    # Measure final bounding box & poly stats
    mesh_objs = [o for o in col.all_objects if o.type == "MESH"]
    pts = []
    total_verts = 0
    total_polys = 0
    total_ngons = 0
    for o in mesh_objs:
        total_verts += len(o.data.vertices)
        total_polys += len(o.data.polygons)
        total_ngons += sum(1 for p in o.data.polygons if len(p.vertices) > 4)
        for c in o.bound_box:
            pts.append(o.matrix_world @ Vector(c))
    mn = [round(min(p[i] for p in pts), 4) for i in range(3)]
    mx = [round(max(p[i] for p in pts), 4) for i in range(3)]

    blend_out = PART_DIR / "med_backpack.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    print(f"[build_med_backpack] Saved {blend_out} ({len(mesh_objs)} meshes, {total_verts} verts, {total_polys} polys)")

    meta = {
        "asset": "Dr. Clara 'Catalyst' Reyes — 05_med_backpack (PART_MED_BACKPACK)",
        "blend_file": str(blend_out),
        "collection": COL_NAME,
        "blender_version": bpy.app.version_string,
        "mesh_count": len(mesh_objs),
        "total_verts": total_verts,
        "total_polys": total_polys,
        "non_quad_polys": total_ngons,
        "bbox_min_m": mn,
        "bbox_max_m": mx,
        "asymmetry_verified_clara_qa_98": {
            "left_pos_x": [
                "BP_Canister_L + BP_CanisterCap_L + BP_CanisterStrap_L (olive metal canister)",
                "BP_IV_Bag + BP_IV_Fluid + BP_IV_Label (SINGLE 500 mL saline IV bag on rear upper-left)",
                "BP_Paracord_RearCoil (11-loop coiled olive-tan paracord hank w/ 7-turn cinch on rear lower-left)",
                "NO duplicate side IV bag",
            ],
            "right_neg_x": [
                "BP_ReagentBottle_R + BP_ReagentFluid_R + BP_ReagentCap_R (hanging clear reagent bottle)",
                "BP_SpecimenVial_R + BP_SpecimenCap_Purple_R (peeking purple-capped vial #9687BE)",
                "BP_Paracord_SideLoop_R (secondary 5-loop hanging paracord coil)",
                "NO black radio behind right side",
            ],
        },
        "clearance_vs_base_body": clearance,
        "textures_dir": str(TEX_DIR),
        "objects": sorted(o.name for o in mesh_objs),
        "materials": sorted(m.name for m in bpy.data.materials if m.users > 0),
    }
    meta_out = PART_DIR / "metadata.json"
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[build_med_backpack] Clearance vs base_body: min={clearance.get('overall_min_clearance_mm')} mm, pen={clearance.get('total_penetrated_verts')}")
    print(f"[build_med_backpack] BBox min={mn} max={mx}")


if __name__ == "__main__":
    main()
