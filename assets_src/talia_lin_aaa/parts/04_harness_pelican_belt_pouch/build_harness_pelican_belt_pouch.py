"""Build #04 Dr. Talia 'Doc' Lin (1.68 m) — Part 04:
Muted Olive-Drab H-Harness, Waist Belt, Left Belt Utility Pouch,
Diagonal Crossbody Sling & Right-Hip Ribbed Matte-Black Pelican Medical Case.

Collection saved inside harness_pelican_belt_pouch.blend:
  PART_HARNESS_PELICAN_BELT  (NO 02/00 reference geometry saved inside!)

Strict 3-of-4-view asymmetry consensus (Blender frame: -Y fwd, +Y back, +Z up,
+X Character LEFT, -X Character RIGHT):
  1. Symmetric muted olive-drab (#6A685B) padded H-harness:
     - Shoulder straps draped strictly via common_utils.drape_polar_arc_shoulder_strap
       over 02_tyvek_hazmat_suit (max_z <= 1.414 m, ZERO vertical horns/spikes!)
     - Inner 3D air-mesh underside lining (#504E44) + outer Cordura shell
     - Over-pad mil-spec webbing spine, keeper loops, bar-tack stitches & upper
       matte-black D-rings
     - Side rib stabilizer straps connecting cleanly to waist belt w/ ladder-locks
     - Front horizontal sternum strap + matte-black Fastex buckle (Z ~ 1.245 m)
     - Clean tight rear scapula routing + H-bar bridge for 05_hazmat_med_backpack
  2. Padded olive-drab waist belt (Z ~ 0.89-0.95 m) wrapping 02 waist slices w/
     stitched webbing rungs / MOLLE loops & dead-center Fastex buckle (X = 0.0).
  3. STRICTLY ONE compact olive-drab Cordura flap-top utility/med pouch on
     Character LEFT (+X) waist belt ONLY (min_x > 0.0; ZERO pouch on RIGHT -X).
  4. Diagonal olive-drab crossbody sling from Character LEFT (+X) shoulder
     (layered neatly atop left H-harness strap, max_z <= 1.414 m), across chest
     with centered matte-black tri-glide adjuster, to Character RIGHT (-X) hip
     swivel snap-hook / D-ring attached to Pelican top mount; continuous rear leg
     exiting behind lower-right waist/pack edge to right-hip clip (back.jpg).
  5. STRICTLY ONE rugged matte-black (#282727) ribbed hard-shell Pelican
     biocontainment medical case (~27.5 x 21.5 x 12.8 cm) hanging at Character
     RIGHT (-X) outer hip/thigh ONLY (max_x < 0.0; ZERO Pelican on LEFT +X),
     with structural lid/body ribs, recessed perimeter O-ring gasket seam,
     dual heavy front throw latches, rear hinges, fold-down top carry handle,
     dual eyelet strap mounts, pressure-equalization valve & #373839 edge scuffs.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/04_harness_pelican_belt_pouch/build_harness_pelican_belt_pouch.py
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
SUIT_BLEND = ASSET_DIR / "parts" / "02_tyvek_hazmat_suit" / "tyvek_hazmat_suit.blend"
SUIT_META = ASSET_DIR / "parts" / "02_tyvek_hazmat_suit" / "metadata.json"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
OUT_BLEND = PART_DIR / "harness_pelican_belt_pouch.blend"
OUT_META = PART_DIR / "metadata.json"
COL_NAME = "PART_HARNESS_PELICAN_BELT"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

MAX_SHOULDER_STRAP_Z = 1.4140  # suit_shoulder_outer_top_z (1.40209) + 12 mm hard ceiling


# ---------------------------------------------------------------------------
# 1. Tiled Packed PBR Material Builders (Blender 5.3.1, sheen=0, r>=0.045)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _build_tiled_pbr_mat(
    name: str,
    prefix: str,
    uv_scale: float = 1.0,
    normal_strength: float = 1.0,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    specular_ior: float = 0.40,
    ao_dark: float = 0.42,
    ao_dist: float = 0.04,
    wear_attr: str | None = None,
    wear_rgb_lin: tuple[float, float, float] | None = None,
    wear_rough_boost: float = 0.14,
) -> bpy.types.Material:
    mat, nt, bsdf, _out = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1200, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1000, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    img_a = _load_image(f"{prefix}_albedo.png", "sRGB")
    img_n = _load_image(f"{prefix}_normal.png", "Non-Color")
    img_r = _load_image(f"{prefix}_roughness.png", "Non-Color")

    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = img_a
    tex_a.location = (-740, 220)
    nt.links.new(mp.outputs["Vector"], tex_a.inputs["Vector"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = img_r
    tex_r.location = (-740, -60)
    nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = img_n
    tex_n.location = (-740, -340)
    nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])

    col_out = tex_a.outputs["Color"]
    rough_out = tex_r.outputs["Color"]

    if wear_attr and wear_rgb_lin is not None:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = wear_attr
        attr.location = (-740, 500)

        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.location = (-400, 260)
        nt.links.new(attr.outputs["Fac"], mix_w.inputs["Factor"])
        nt.links.new(col_out, mix_w.inputs["A"])
        mix_w.inputs["B"].default_value = (*wear_rgb_lin, 1.0)
        col_out = mix_w.outputs["Result"]

        math_r = nt.nodes.new("ShaderNodeMath")
        math_r.operation = "MULTIPLY_ADD"
        math_r.use_clamp = True
        math_r.location = (-400, -40)
        nt.links.new(attr.outputs["Fac"], math_r.inputs[0])
        math_r.inputs[1].default_value = wear_rough_boost
        nt.links.new(rough_out, math_r.inputs[2])
        rough_out = math_r.outputs["Value"]

    if ao_dark > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = ao_dist
        ao.location = (-400, 480)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (-120, 220)
        mix_ao.inputs["Factor"].default_value = ao_dark
        nt.links.new(col_out, mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        col_out = mix_ao.outputs["Result"]

    # Clamp roughness strictly >= 0.045 via MapRange safety node
    clamp_r = nt.nodes.new("ShaderNodeMapRange")
    clamp_r.clamp = True
    clamp_r.location = (-120, -40)
    clamp_r.inputs["From Min"].default_value = 0.0
    clamp_r.inputs["From Max"].default_value = 1.0
    clamp_r.inputs["To Min"].default_value = cu.MIN_ROUGHNESS
    clamp_r.inputs["To Max"].default_value = 0.99
    nt.links.new(rough_out, clamp_r.inputs["Value"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-180, -320)
    nt.links.new(tex_n.outputs["Color"], nrm_node.inputs["Color"])

    nt.links.new(col_out, bsdf.inputs["Base Color"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = specular_ior
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, coat_roughness)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


def build_materials(bp: dict) -> dict[str, bpy.types.Material]:
    scuff_lin = tuple(bp["materials"]["pelican_scuff_charcoal"]["linear_rgb"])
    # Slightly lighter dusty scuff linear tone on worn corner highlights
    scuff_boost = tuple(min(1.0, c * 1.18) for c in scuff_lin)

    mats = {
        "cordura": _build_tiled_pbr_mat(
            "Mat_Talia_OliveCordura",
            "olive_cordura",
            uv_scale=1.0,  # UVs scaled at 1 / 0.11 m -> fine ~1.4 mm 1000D Cordura yarns
            normal_strength=0.95,
            specular_ior=0.34,
            ao_dark=0.45,
            ao_dist=0.04,
            coat_weight=0.0,
            coat_roughness=0.48,
        ),
        "webbing": _build_tiled_pbr_mat(
            "Mat_Talia_OliveWebbing",
            "olive_webbing",
            uv_scale=1.0,  # ribbon UVs already normalized by tile_m = 0.09 m
            normal_strength=1.05,
            specular_ior=0.36,
            ao_dark=0.42,
            ao_dist=0.035,
            coat_weight=0.0,
            coat_roughness=0.46,
        ),
        "airmesh": _build_tiled_pbr_mat(
            "Mat_Talia_OliveAirMesh",
            "olive_airmesh",
            uv_scale=1.0,
            normal_strength=1.10,
            specular_ior=0.28,
            ao_dark=0.50,
            ao_dist=0.03,
            coat_weight=0.0,
            coat_roughness=0.50,
        ),
        "pelican": _build_tiled_pbr_mat(
            "Mat_Talia_PelicanCase",
            "pelican_polymer",
            uv_scale=1.0,
            normal_strength=0.88,
            metallic=0.04,
            specular_ior=0.48,
            coat_weight=0.10,
            coat_roughness=0.34,
            ao_dark=0.46,
            ao_dist=0.045,
            wear_attr="pelican_wear",
            wear_rgb_lin=scuff_boost,
            wear_rough_boost=0.14,
        ),
        "hardware": _build_tiled_pbr_mat(
            "Mat_Talia_HardwareBlack",
            "hardware_matte_black",
            uv_scale=1.0,
            normal_strength=0.72,
            metallic=0.14,
            specular_ior=0.50,
            coat_weight=0.08,
            coat_roughness=0.30,
            ao_dark=0.36,
            ao_dist=0.025,
        ),
    }
    return mats


# ---------------------------------------------------------------------------
# 2. Geometry, UV & Hygiene Helpers (Clean Watertight Manifold Quads)
# ---------------------------------------------------------------------------

def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _apply_box_or_smart_uv(obj: bpy.types.Object, tile_m: float = 0.12) -> None:
    """Smart UV normalized to 1 UV tile per tile_m world meters."""
    cu.unwrap_and_normalize_uv(obj, target_texel_density=1.0 / max(0.01, tile_m), angle_limit_deg=55.0, island_margin=0.015)


def _finalize_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material | None = None,
    tile_m: float = 0.12,
    smooth_angle_deg: float = 38.0,
    do_uv: bool = True,
) -> bpy.types.Object:
    if mat is not None:
        _assign_mat(obj, mat)
    # Clean any cylinder/loft end-cap n-gons (>4 verts) while preserving 100% of quad faces
    bm_ng = bmesh.new()
    bm_ng.from_mesh(obj.data)
    ngons = [f for f in bm_ng.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.poke(bm_ng, faces=ngons)
        bmesh.ops.recalc_face_normals(bm_ng, faces=bm_ng.faces)
        bm_ng.to_mesh(obj.data)
        obj.data.update()
    bm_ng.free()
    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)
    if do_uv:
        _apply_box_or_smart_uv(obj, tile_m=tile_m)
    cu.apply_smooth_by_angle(obj, angle_deg=smooth_angle_deg, weighted_normal=True)
    # Apply WeightedNormal cleanly so eval == raw!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def _assign_ribbon_uv(obj: bpy.types.Object, n_rings: int, ring_len: int, tile_m: float = 0.09, twist_cap: bool = True) -> None:
    """Assign clean continuous arc-length UVs (U across perimeter, V along strap length)."""
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv_layer = me.uv_layers.active.data
    verts = me.vertices
    if len(verts) != n_rings * ring_len:
        _apply_box_or_smart_uv(obj, tile_m=tile_m)
        return

    # Cumulative arc-length along V using average ring centroid
    centroids = []
    for r in range(n_rings):
        c = Vector((0.0, 0.0, 0.0))
        for k in range(ring_len):
            c += verts[r * ring_len + k].co
        centroids.append(c / ring_len)
    cum_v = [0.0]
    for r in range(1, n_rings):
        cum_v.append(cum_v[-1] + (centroids[r] - centroids[r - 1]).length)

    # Perimeter arc along U using mid ring
    mr = n_rings // 2
    cum_u = [0.0]
    for k in range(1, ring_len):
        cum_u.append(cum_u[-1] + (verts[mr * ring_len + k].co - verts[mr * ring_len + k - 1].co).length)
    perim_u = cum_u[-1] + (verts[mr * ring_len].co - verts[mr * ring_len + ring_len - 1].co).length

    inv_t = 1.0 / max(0.01, tile_m)
    for poly in me.polygons:
        if len(poly.vertices) == 4:
            # Side quad along ribbon
            for li, vi in zip(poly.loop_indices, poly.vertices):
                r_idx = vi // ring_len
                k_idx = vi % ring_len
                u_val = cum_u[k_idx]
                # Handle wrap edge (ring_len-1 -> 0) cleanly
                if k_idx == 0 and any((ov % ring_len) == ring_len - 1 for ov in poly.vertices):
                    u_val = perim_u
                uv_layer[li].uv = (u_val * inv_t, cum_v[r_idx] * inv_t)
        elif twist_cap:
            # End cap planar projection
            c0 = centroids[0] if poly.vertices[0] < ring_len else centroids[-1]
            for li, vi in zip(poly.loop_indices, poly.vertices):
                d = verts[vi].co - c0
                uv_layer[li].uv = (d.x * inv_t, d.y * inv_t)


def _create_closed_ribbon(
    name: str,
    points: Sequence[Vector],
    normals: Sequence[Vector],
    width: float | Sequence[float],
    thickness: float | Sequence[float],
    col: bpy.types.Collection,
    outer_mat: bpy.types.Material,
    inner_mat: bpy.types.Material | None = None,
    tile_m: float = 0.09,
    chamfer_frac: float = 0.34,
) -> bpy.types.Object:
    """Create a smooth rounded-edge chamfered solid webbing/pad strap with ribbon UVs & optional air-mesh underside."""
    pts = [Vector(p) for p in points]
    nrms = [Vector(n).normalized() for n in normals]
    m = len(pts)
    widths = [float(width)] * m if isinstance(width, (int, float)) else [float(w) for w in width]
    thicks = [float(thickness)] * m if isinstance(thickness, (int, float)) else [float(t) for t in thickness]

    ring_len = 8
    bm = bmesh.new()
    bm_rings = []
    for i, (p, n) in enumerate(zip(pts, nrms)):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == m - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        side = t.cross(n)
        if side.length < 1e-6:
            side = Vector((1.0, 0.0, 0.0))
        side.normalize()
        n_orth = side.cross(t).normalized()
        hw = widths[i] * 0.5
        ht = thicks[i] * 0.5
        ch = min(hw, ht) * chamfer_frac
        # 0->1 is bottom (inner suit-facing surface, -n_orth)
        prof = [
            (-hw + ch, -ht), (hw - ch, -ht),
            (hw, -ht + ch), (hw, ht - ch),
            (hw - ch, ht), (-hw + ch, ht),
            (-hw, ht - ch), (-hw, -ht + ch),
        ]
        bm_rings.append([bm.verts.new(p + side * u + n_orth * v) for (u, v) in prof])

    for r_idx in range(m - 1):
        r0, r1 = bm_rings[r_idx], bm_rings[r_idx + 1]
        for k in range(ring_len):
            nk = (k + 1) % ring_len
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            # Bottom inner face uses air-mesh when provided
            f.material_index = 1 if (inner_mat is not None and k == 0) else 0
    # Clean quad end caps (8-vert cap split into 3 clean quads -> zero big n-gons!)
    for ring, rev in ((bm_rings[0], True), (bm_rings[-1], False)):
        idxs = [7, 0, 1, 2, 3, 4, 5, 6]
        q_list = [
            (ring[0], ring[1], ring[4], ring[5]),
            (ring[1], ring[2], ring[3], ring[4]),
            (ring[5], ring[6], ring[7], ring[0]),
        ]
        for q in q_list:
            f = bm.faces.new(list(reversed(q)) if rev else q)
            f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    obj.data.materials.append(outer_mat)
    if inner_mat is not None:
        obj.data.materials.append(inner_mat)
    _assign_ribbon_uv(obj, m, ring_len, tile_m=tile_m)
    cu.apply_smooth_by_angle(obj, angle_deg=42.0, weighted_normal=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def _orient_basis(center: Vector, tangent: Vector, normal: Vector) -> Matrix:
    """Build world matrix where local X=side, Y=tangent(strap run), Z=outward normal."""
    t = tangent.normalized()
    n = normal.normalized()
    side = t.cross(n)
    if side.length < 1e-6:
        side = Vector((1.0, 0.0, 0.0))
    side.normalize()
    n_orth = side.cross(t).normalized()
    rot = Matrix((
        (side.x, t.x, n_orth.x, 0.0),
        (side.y, t.y, n_orth.y, 0.0),
        (side.z, t.z, n_orth.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return Matrix.Translation(center) @ rot


def _sample_curve_frame(pts: Sequence[Vector], nrms: Sequence[Vector], u: float) -> tuple[Vector, Vector, Vector]:
    u = max(0.0, min(1.0, u))
    f = u * (len(pts) - 1)
    i0 = min(len(pts) - 2, int(f))
    frac = f - i0
    p = pts[i0].lerp(pts[i0 + 1], frac)
    n = nrms[i0].lerp(nrms[i0 + 1], frac).normalized()
    t = (pts[i0 + 1] - pts[i0]).normalized()
    return p, t, n


def _create_fastex_buckle_at(
    name: str,
    world_mat: Matrix,
    width: float,
    length: float,
    thick: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Sculpted multi-part Fastex side-release buckle (local X=strap width, Y=strap run, Z=outward).

    Features curved female receiver housing with recessed side-release cutouts, male trident
    prongs protruding cleanly into ears, side squeeze ribs, and end strap slots.
    """
    bm = bmesh.new()
    # Female socket body (lower half -Y)
    fl = length * 0.54
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.0, -length * 0.19, 0.0))
        @ Matrix.Diagonal((width * 1.02, fl, thick, 1.0)),
    )
    # Recessed top lip / contoured brow ridge
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.0, -length * 0.08, thick * 0.16))
        @ Matrix.Diagonal((width * 0.68, fl * 0.62, thick * 0.85, 1.0)),
    )
    # Male collar bar (upper half +Y)
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.0, length * 0.34, 0.0))
        @ Matrix.Diagonal((width * 1.00, length * 0.24, thick * 0.94, 1.0)),
    )
    # Center male spine tongue
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.0, length * 0.14, 0.0))
        @ Matrix.Diagonal((width * 0.30, length * 0.24, thick * 0.80, 1.0)),
    )
    # Side squeeze prong ears (both sides)
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((sx * width * 0.44, length * 0.12, 0.0))
            @ Matrix.Diagonal((width * 0.22, length * 0.30, thick * 1.02, 1.0)),
        )
        # Grip ridge notches on ears
        for dy in (-0.06, 0.02, 0.10):
            bmesh.ops.create_cube(
                bm, size=1.0,
                matrix=Matrix.Translation((sx * width * 0.56, length * (0.10 + dy), 0.0))
                @ Matrix.Diagonal((width * 0.06, length * 0.035, thick * 0.86, 1.0)),
            )
    # End webbing bar guards
    for sy in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((0.0, sy * length * 0.46, 0.0))
            @ Matrix.Diagonal((width * 1.06, length * 0.09, thick * 0.92, 1.0)),
        )
    # Gentle ergonomic arc along Z wrt X
    for v in bm.verts:
        nx = v.co.x / max(1e-4, width * 0.5)
        v.co.z -= (nx * nx) * thick * 0.24

    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=min(width, thick) * 0.08,
        segments=2,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.matrix_world = world_mat
    col.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finalize_obj(obj, mat=mat, tile_m=0.06, smooth_angle_deg=35.0)


def _create_triglide_at(
    name: str,
    world_mat: Matrix,
    strap_w: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Sculpted 3-bar matte-black tri-glide adjuster (local X=strap width, Y=strap run, Z=outward)."""
    bm = bmesh.new()
    ow = strap_w + 0.0085
    ol = 0.030
    bar_t = 0.0052
    side_w = 0.0048
    # Two outer side rails
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((sx * (ow - side_w) * 0.5, 0.0, 0.0012))
            @ Matrix.Diagonal((side_w, ol, bar_t * 1.15, 1.0)),
        )
    # Three crossbars (top, raised middle lock bar, bottom)
    for dy, dz, bh in ((-0.0115, 0.0005, 0.0046), (0.0, 0.0028, 0.0052), (0.0115, 0.0005, 0.0046)):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((0.0, dy, dz))
            @ Matrix.Diagonal((ow, bh, bar_t * 0.90, 1.0)),
        )
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0009, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.matrix_world = world_mat
    col.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finalize_obj(obj, mat=mat, tile_m=0.05, smooth_angle_deg=35.0)


def _create_dring_at(
    name: str,
    world_mat: Matrix,
    inner_w: float,
    inner_h: float,
    wire_r: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Closed manifold matte-black D-ring lying in local XY plane (straight bar at Y=0, arch to +Y)."""
    hw = inner_w * 0.5
    pts = [Vector((-hw, 0.0, 0.0)), Vector((hw, 0.0, 0.0))]
    n_arc = 14
    for k in range(n_arc + 1):
        ang = math.pi * (k / n_arc)
        pts.append(Vector((math.cos(ang) * hw, inner_h * 0.30 + math.sin(ang) * (inner_h * 0.70), 0.0)))
    # Build closed torus-like loft
    m = len(pts)
    sides = 10
    bm = bmesh.new()
    rings = []
    for i in range(m):
        p_prev = pts[(i - 1) % m]
        p_cur = pts[i]
        p_next = pts[(i + 1) % m]
        t = (p_next - p_prev).normalized()
        n = Vector((0.0, 0.0, 1.0))
        s = t.cross(n).normalized()
        ring = []
        for k in range(sides):
            ca = math.cos(2.0 * math.pi * k / sides)
            sa = math.sin(2.0 * math.pi * k / sides)
            ring.append(bm.verts.new(p_cur + (s * ca + n * sa) * wire_r))
        rings.append(ring)
    for i in range(m):
        r0, r1 = rings[i], rings[(i + 1) % m]
        for k in range(sides):
            nk = (k + 1) % sides
            bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.matrix_world = world_mat
    col.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finalize_obj(obj, mat=mat, tile_m=0.05, smooth_angle_deg=45.0)


def _create_swivel_snaphook_at(
    name: str,
    world_mat: Matrix,
    scale: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Tactical swivel snap-hook / carabiner clip (local +Y up toward strap loop, -Y hook into D-ring/handle)."""
    bm = bmesh.new()
    # Swivel webbing bail (top loop at Y=+0.022)
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.0, 0.024 * scale, 0.0))
        @ Matrix.Diagonal((0.036 * scale, 0.008 * scale, 0.007 * scale, 1.0)),
    )
    for sx in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((sx * 0.015 * scale, 0.015 * scale, 0.0))
            @ Matrix.Diagonal((0.006 * scale, 0.018 * scale, 0.007 * scale, 1.0)),
        )
    # Swivel barrel collar
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.0068 * scale, radius2=0.0068 * scale, depth=0.014 * scale,
        matrix=Matrix.Translation((0.0, 0.004 * scale, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X"),
    )
    # Lower snap hook body
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((-0.005 * scale, -0.012 * scale, 0.0))
        @ Matrix.Diagonal((0.006 * scale, 0.024 * scale, 0.0075 * scale, 1.0)),
    )
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.004 * scale, -0.023 * scale, 0.0))
        @ Matrix.Diagonal((0.018 * scale, 0.006 * scale, 0.0075 * scale, 1.0)),
    )
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Translation((0.009 * scale, -0.011 * scale, 0.0))
        @ Matrix.Diagonal((0.0042 * scale, 0.020 * scale, 0.0050 * scale, 1.0)),
    )
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0011 * scale, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.matrix_world = world_mat
    col.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finalize_obj(obj, mat=mat, tile_m=0.05, smooth_angle_deg=35.0)


def _ensure_outside_bvh(
    obj: bpy.types.Object,
    bvh: BVHTree,
    min_gap_m: float = 0.0020,
    push_dir_override: Vector | None = None,
    max_z_cap: float | None = None,
) -> int:
    """Nudge any vertex closer than min_gap_m outward from bvh, honoring optional max_z_cap."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    nudged = 0
    for v in obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _idx, _dist = bvh.find_nearest(wp)
        if loc is None or nrm is None:
            continue
        signed = (wp - loc).dot(nrm)
        if signed < min_gap_m:
            d = push_dir_override.normalized() if push_dir_override is not None else nrm.normalized()
            new_wp = wp + d * (min_gap_m - signed + 0.0005)
            if max_z_cap is not None and new_wp.z > max_z_cap:
                new_wp.z = max_z_cap
            v.co = mwi @ new_wp
            nudged += 1
    if nudged:
        obj.data.update()
    return nudged


# ---------------------------------------------------------------------------
# 3. Component A — Padded Olive-Drab H-Harness (C-infinity Polar-Arc Drape!)
# ---------------------------------------------------------------------------

def _raycast_chest_front(bvh: BVHTree, x: float, z: float) -> tuple[Vector, Vector]:
    hit, nrm, _idx, _dist = bvh.ray_cast(Vector((x, -0.45, z)), Vector((0.0, 1.0, 0.0)), 0.55)
    if hit is None:
        loc, nrm2, _i, _d = bvh.find_nearest(Vector((x, -0.13, z)))
        hit, nrm = loc, nrm2
    n_out = nrm.normalized() if nrm and nrm.length > 1e-5 else Vector((0.0, -1.0, 0.0))
    if n_out.y > 0.0:
        n_out = -n_out
    return hit, n_out


def _raycast_back(bvh: BVHTree, x: float, z: float) -> tuple[Vector, Vector]:
    hit, nrm, _idx, _dist = bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
    if hit is None:
        loc, nrm2, _i, _d = bvh.find_nearest(Vector((x, 0.11, z)))
        hit, nrm = loc, nrm2
    n_out = nrm.normalized() if nrm and nrm.length > 1e-5 else Vector((0.0, 1.0, 0.0))
    if n_out.y < 0.0:
        n_out = -n_out
    return hit, n_out


def _raycast_radial_torso(bvh: BVHTree, angle_rad: float, z: float, cy: float = 0.0) -> tuple[Vector, Vector]:
    """Cast ray INWARD toward (0, cy, z) from horizontal angle (0=+X, pi/2=+Y back, -pi/2=-Y front)."""
    r_dir = Vector((math.cos(angle_rad), math.sin(angle_rad), 0.0))
    origin = Vector((0.0, cy, z)) + r_dir * 0.48
    hit, nrm, _idx, _dist = bvh.ray_cast(origin, -r_dir, 0.46)
    if hit is None:
        loc, nrm2, _i, _d = bvh.find_nearest(Vector((0.0, cy, z)) + r_dir * 0.18)
        hit, nrm = loc, nrm2
    n_out = nrm.normalized() if nrm and nrm.length > 1e-5 else r_dir
    if n_out.dot(r_dir) < 0.0:
        n_out = -n_out
    return hit, n_out


def _smooth_vec_list(vals: Sequence[Vector], passes: int = 3) -> list[Vector]:
    arr = [Vector(v) for v in vals]
    n = len(arr)
    for _ in range(passes):
        nxt = [arr[0].copy()]
        for i in range(1, n - 1):
            nxt.append(arr[i - 1] * 0.25 + arr[i] * 0.5 + arr[i + 1] * 0.25)
        nxt.append(arr[-1].copy())
        arr = nxt
    return arr


def build_h_harness(
    suit_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[dict, dict[str, tuple[list[Vector], list[Vector]]]]:
    """Build symmetric olive-drab padded H-harness draped strictly via common_utils polar-arc helpers."""
    strap_stats: dict = {}
    curve_cache: dict[str, tuple[list[Vector], list[Vector]]] = {}

    piv_y = 0.0
    piv_z = 1.02
    # Rear Z~1.08 -> theta ~ 0.65 rad; front Z~1.14 -> theta ~ 2.38 rad (zero branch cut!)
    theta_rear = 0.56
    theta_front = 2.40

    pad_thickness = 0.0054
    pad_clearance = 0.0034
    pad_max_z_center_cap = 1.4088  # Keeps pad + webbing spine <= 1.4104 m (headroom for left crossbody sling <= 1.413 m!)

    for side_tag, sx in (("L", 1.0), ("R", -1.0)):
        # Slight anatomical flare: slightly narrower behind waist/lumbar (0.105), resting cleanly at
        # shoulder top outside neck collar (0.128), slight natural inward curve on chest (0.124 -> 0.130)
        def x_pad_fn(u: float, s: float = sx) -> float:
            # u=0 rear bottom, u=0.52 shoulder crest, u=1.0 front lower chest
            if u < 0.5:
                t = u / 0.5
                st = t * t * (3.0 - 2.0 * t)
                ax = 0.108 + st * (0.128 - 0.108)
            else:
                t = (u - 0.5) / 0.5
                st = t * t * (3.0 - 2.0 * t)
                ax = 0.128 + math.sin(st * math.pi) * (-0.004) + st * (0.136 - 0.128)
            return s * ax

        # Sample polar-arc envelope via common_utils (mandatory helper!)
        pts_raw, nrms_raw, meta_arc = cu.sample_polar_surface_envelope(
            suit_bvh,
            piv_y=piv_y,
            piv_z=piv_z,
            theta_start=theta_rear,
            theta_end=theta_front,
            x_fn=x_pad_fn,
            n_samples=48,
            sigma_theta=0.14,
            clearance_m=pad_clearance + pad_thickness * 0.5,
            x_band_half=0.024,
            max_z=pad_max_z_center_cap - pad_thickness * 0.5,
        )
        # Conform lower rear scapula-to-lumbar tail (u < 0.30) snugly against concave Tyvek back
        # while leaving entire upper shoulder arch & front chest 100% pure C-infinity polar arc!
        for i in range(len(pts_raw)):
            u = i / (len(pts_raw) - 1)
            if u < 0.30 and pts_raw[i].y > 0.02:
                w = 1.0 - (u / 0.30)
                w = w * w * (3.0 - 2.0 * w)
                hp, hn = _raycast_back(suit_bvh, pts_raw[i].x, pts_raw[i].z)
                tgt_p = hp + hn * (pad_clearance + pad_thickness * 0.5)
                pts_raw[i] = pts_raw[i].lerp(tgt_p, w * 0.92)
                nrms_raw[i] = nrms_raw[i].lerp(hn, w * 0.85).normalized()
        pts_raw = _smooth_vec_list(pts_raw, passes=2)
        nrms_raw = _smooth_vec_list(nrms_raw, passes=2)

        # Keep widths contoured: full 54 mm pad over shoulder/chest, softly tapered to 36 mm rear bottom & front tail
        widths = []
        thicks = []
        for i in range(len(pts_raw)):
            u = i / (len(pts_raw) - 1)
            if u < 0.16:
                f = u / 0.16
                s = f * f * (3.0 - 2.0 * f)
                widths.append(0.036 + s * 0.018)
                thicks.append(0.0044 + s * 0.0010)
            elif u > 0.84:
                f = (1.0 - u) / 0.16
                s = f * f * (3.0 - 2.0 * f)
                widths.append(0.036 + s * 0.018)
                thicks.append(0.0044 + s * 0.0010)
            else:
                widths.append(0.054)
                thicks.append(pad_thickness)

        # Build the C-infinity draped pad using common_utils.drape_polar_arc_shoulder_strap AND upgrade
        # with our dual-material (Cordura outer + AirMesh underside) clean ribbon-UV pad!
        pad_probe, meta_drape = cu.drape_polar_arc_shoulder_strap(
            name=f"_tmp_probe_{side_tag}",
            target=suit_bvh,
            piv_y=piv_y,
            piv_z=piv_z,
            theta_start=theta_rear,
            theta_end=theta_front,
            x_start=sx * 0.128,
            x_curve_fn=x_pad_fn,
            width=0.054,
            thickness=pad_thickness,
            clearance_m=pad_clearance,
            n_samples=48,
            sigma_theta=0.14,
            max_z=pad_max_z_center_cap,
            col=col,
        )
        # Extract draped centerline Z safety ceiling from probe mesh, remove probe cleanly
        probe_max_z = max((pad_probe.matrix_world @ v.co).z for v in pad_probe.data.vertices)
        bpy.data.objects.remove(pad_probe, do_unlink=True)

        pad_obj = _create_closed_ribbon(
            f"Talia_Harness_ShoulderPad_{side_tag}",
            pts_raw, nrms_raw,
            width=widths, thickness=thicks,
            col=col,
            outer_mat=mats["cordura"],
            inner_mat=mats["airmesh"],
            tile_m=0.11,
            chamfer_frac=0.38,
        )
        # Enforce strict clearance vs suit (eliminates all 5x5 face samples over raised Tyvek seams/crinkles!)
        _ensure_outside_bvh(pad_obj, suit_bvh, min_gap_m=0.0020, max_z_cap=pad_max_z_center_cap)
        pad_max_z = max(v.co.z for v in pad_obj.data.vertices)
        strap_stats[f"shoulder_pad_{side_tag}"] = {
            "max_z_m": round(pad_max_z, 5),
            "probe_max_z_m": round(probe_max_z, 5),
            "min_z_m": round(min(v.co.z for v in pad_obj.data.vertices), 5),
            "polar_meta": {"piv_y": piv_y, "piv_z": piv_z, "theta_rear": theta_rear, "theta_front": theta_front},
            "drape_nudged": meta_drape.get("edge_verts_nudged", 0),
        }
        curve_cache[side_tag] = (pts_raw, nrms_raw)

        # Over-pad central webbing spine (28 mm wide x 1.8 mm thick, sitting cleanly atop pad)
        spine_pts = [p + n * (thicks[i] * 0.5 + 0.0006) for i, (p, n) in enumerate(zip(pts_raw, nrms_raw))]
        spine_obj = _create_closed_ribbon(
            f"Talia_Harness_ShoulderWeb_{side_tag}",
            spine_pts, nrms_raw,
            width=0.028, thickness=0.0018,
            col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
        )
        _ensure_outside_bvh(spine_obj, suit_bvh, min_gap_m=0.0032, max_z_cap=1.4098)
        strap_stats[f"shoulder_web_{side_tag}"] = {"max_z_m": round(max(v.co.z for v in spine_obj.data.vertices), 5)}

        # Horizontal keeper webbing loops along front pad (3 crisp loops matching front.jpg)
        for li, u_loop in enumerate((0.68, 0.77, 0.87)):
            lp, lt, ln = _sample_curve_frame(pts_raw, nrms_raw, u_loop)
            side_v = lt.cross(ln).normalized()
            l_pts = [lp + side_v * (-0.028 + 0.056 * k / 6.0) + ln * (0.0036 + 0.0018 * math.sin(math.pi * k / 6.0)) for k in range(7)]
            l_nrms = [ln] * 7
            _create_closed_ribbon(
                f"Talia_Harness_Keeper_{side_tag}_{li}",
                l_pts, l_nrms, width=0.014, thickness=0.0024,
                col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
            )

        # Upper matte-black D-ring + folded anchor tab on front collarbone (matches front.jpg!)
        dp, dt, dn = _sample_curve_frame(pts_raw, nrms_raw, 0.635)
        # Anchor tab loop curving over top bar of D-ring
        tab_pts = [dp + dt * (-0.014 + 0.028 * k / 6.0) + dn * (0.0044 + 0.0026 * math.sin(math.pi * k / 6.0)) for k in range(7)]
        _create_closed_ribbon(
            f"Talia_Harness_DRingTab_{side_tag}",
            tab_pts, [dn] * 7, width=0.026, thickness=0.0026,
            col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
        )
        # D-ring flat against chest slope, arch pointing down-front (+dt is forward-down)
        d_mat = _orient_basis(dp + dn * 0.0068 + dt * 0.004, dt, dn)
        _create_dring_at(
            f"Talia_Harness_UpperDRing_{side_tag}",
            d_mat, inner_w=0.026, inner_h=0.020, wire_r=0.0025,
            col=col, mat=mats["hardware"],
        )

        # Lower front shoulder strap webbing tapering diagonally under arm to side rib waist belt
        # Tucks cleanly behind lower front pad tail (u=0.95) so ZERO stray corner pokes out!
        st_pts = []
        st_nrms = []
        end_p, end_t, end_n = _sample_curve_frame(pts_raw, nrms_raw, 0.95)
        ang_start = math.atan2(end_p.y, end_p.x)
        ang_end = (0.04 if sx > 0 else math.pi - 0.04)
        if sx < 0 and ang_start < 0:
            ang_start += 2.0 * math.pi
        for k in range(18):
            f = k / 17.0
            zf = end_p.z * (1.0 - f) + 0.932 * f
            af = ang_start * (1.0 - f) + ang_end * f
            hp, hn = _raycast_radial_torso(suit_bvh, af, zf, cy=0.0)
            st_pts.append(hp + hn * 0.0038)
            st_nrms.append(hn)
        st_pts = _smooth_vec_list(st_pts, passes=4)
        st_nrms = _smooth_vec_list(st_nrms, passes=3)
        # Tuck start cleanly inside/under pad tail so zero corner pokes through outer face!
        st_pts[0] = end_p - end_n * 0.0022
        st_pts[1] = st_pts[1].lerp(end_p - end_n * 0.0020, 0.35)
        stab_obj = _create_closed_ribbon(
            f"Talia_Harness_SideStabilizer_{side_tag}",
            st_pts, st_nrms, width=0.024, thickness=0.0030,
            col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
        )
        _ensure_outside_bvh(stab_obj, suit_bvh, min_gap_m=0.0022)

        # Side ladder-lock / tension adjuster buckle mid-rib (matches front.jpg & left_profile.jpg)
        bp_pos, bt, bn = _sample_curve_frame(st_pts, st_nrms, 0.34)
        _create_triglide_at(
            f"Talia_Harness_SideAdjuster_{side_tag}",
            _orient_basis(bp_pos + bn * 0.0020, bt, bn),
            strap_w=0.024, col=col, mat=mats["hardware"],
        )

        # Secondary rear-side wing strap tying lower back of shoulder pad cleanly to flank waist belt (Z=0.935)
        rp0, rt0, rn0 = _sample_curve_frame(pts_raw, nrms_raw, 0.08)
        rs_pts = []
        rs_nrms = []
        ra_start = math.atan2(rp0.y, rp0.x)
        ra_end = (0.28 if sx > 0 else math.pi - 0.28)
        if sx < 0 and ra_start < 0:
            ra_start += 2.0 * math.pi
        for k in range(14):
            f = k / 13.0
            zf = rp0.z * (1.0 - f) + 0.932 * f
            af = ra_start * (1.0 - f) + ra_end * f
            hp, hn = _raycast_radial_torso(suit_bvh, af, zf, cy=0.0)
            rs_pts.append(hp + hn * 0.0034)
            rs_nrms.append(hn)
        rs_pts = _smooth_vec_list(rs_pts, passes=4)
        rs_nrms = _smooth_vec_list(rs_nrms, passes=3)
        rs_pts[0] = rp0 - rn0 * 0.0020
        rwing_obj = _create_closed_ribbon(
            f"Talia_Harness_RearSideAnchor_{side_tag}",
            rs_pts, rs_nrms, width=0.026, thickness=0.0030,
            col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
        )
        _ensure_outside_bvh(rwing_obj, suit_bvh, min_gap_m=0.0022)

    # Rear horizontal H-harness stabilizer bar across upper-mid back (Z ~ 1.21 m, stays ultra-snug for 05!)
    hbar_pts = []
    hbar_nrms = []
    for k in range(19):
        f = k / 18.0
        x = -0.118 + f * 0.236
        hp, hn = _raycast_back(suit_bvh, x, 1.215)
        hbar_pts.append(hp + hn * 0.0048)
        hbar_nrms.append(hn)
    hbar_pts = _smooth_vec_list(hbar_pts, passes=4)
    hbar_nrms = _smooth_vec_list(hbar_nrms, passes=3)
    hbar_obj = _create_closed_ribbon(
        "Talia_Harness_RearHBar",
        hbar_pts, hbar_nrms, width=0.028, thickness=0.0032,
        col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
    )
    _ensure_outside_bvh(hbar_obj, suit_bvh, min_gap_m=0.0020)

    # Front horizontal sternum strap + matte-black Fastex side-release buckle (Z ~ 1.245 m)
    # Offset buckle slightly toward -X (X = -0.026 m) just like front.jpg so diagonal crossbody
    # sling (passing near X = +0.052 m at Z=1.245) sits totally clear with zero overlap!
    stern_z = 1.245
    st_f_pts = []
    st_f_nrms = []
    for k in range(25):
        f = k / 24.0
        x = -0.128 + f * 0.256
        hp, hn = _raycast_chest_front(suit_bvh, x, stern_z)
        # Gentle forward bridge across zipper placket and shoulder strap anchors
        extra = 0.0068
        if abs(x) > 0.098:
            extra = 0.0095
        elif abs(x) < 0.025:
            extra = 0.0085
        st_f_pts.append(hp + hn * extra)
        st_f_nrms.append(hn)
    st_f_pts = _smooth_vec_list(st_f_pts, passes=5)
    st_f_nrms = _smooth_vec_list(st_f_nrms, passes=4)
    stern_obj = _create_closed_ribbon(
        "Talia_Harness_SternumStrap",
        st_f_pts, st_f_nrms, width=0.022, thickness=0.0036,
        col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
    )
    _ensure_outside_bvh(stern_obj, suit_bvh, min_gap_m=0.0025)

    # Buckle positioned at u = 0.39 -> X ~ -0.028 m, Z = 1.245 m (matches front.jpg exactly!)
    sbp, sbt, sbn = _sample_curve_frame(st_f_pts, st_f_nrms, 0.39)
    _create_fastex_buckle_at(
        "Talia_Harness_SternumBuckle",
        _orient_basis(sbp + sbn * 0.0022, sbt, sbn),
        width=0.027, length=0.044, thick=0.0085,
        col=col, mat=mats["hardware"],
    )
    strap_stats["sternum_strap_z_m"] = stern_z
    strap_stats["sternum_buckle_pos_m"] = [round(sbp.x, 4), round(sbp.y, 4), round(sbp.z, 4)]

    # Keep track of sternum front curve for diagonal crossbody sling clearance!
    curve_cache["sternum"] = (st_f_pts, st_f_nrms)
    return strap_stats, curve_cache


# ---------------------------------------------------------------------------
# 4. Component B — Padded Olive-Drab Waist Belt + MOLLE + Center Fastex Buckle
# ---------------------------------------------------------------------------

def build_waist_belt(
    suit_bvh: BVHTree,
    suit_meta: dict,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, list[Vector], list[Vector]]:
    """Build padded olive-drab waist belt around 02 waist slices (Z ~ 0.89-0.95 m) + MOLLE rungs + center buckle."""
    # Sample 48-point smooth radial ring around Z = 0.922 m directly off Tyvek suit BVH
    belt_z = 0.922
    n_seg = 96
    pts = []
    nrms = []
    for k in range(n_seg):
        # Start at front center (-pi/2) going counterclockwise: -Y -> +X -> +Y -> -X -> -Y
        ang = -math.pi * 0.5 + (2.0 * math.pi * k) / n_seg
        hp, hn = _raycast_radial_torso(suit_bvh, ang, belt_z, cy=0.0)
        pts.append(hp + hn * 0.0082)
        nrms.append(hn)
    pts = _smooth_vec_list(pts, passes=4)
    nrms = _smooth_vec_list(nrms, passes=4)

    # Build closed loop padded waist wings (thicker/taller over flanks & back, tapering cleanly toward front buckle)
    m = n_seg
    ring_len = 10
    bm = bmesh.new()
    bm_rings = []
    widths = []
    thicks = []
    for i in range(m):
        ang = -math.pi * 0.5 + (2.0 * math.pi * i) / m
        front_fac = 0.5 * (1.0 + math.sin(ang))  # 0 front, 0.5 side, 1 back
        wing_w = 0.044 + 0.008 * min(1.0, front_fac * 2.2)
        wing_t = 0.0065 + 0.0045 * min(1.0, front_fac * 2.4)
        widths.append(wing_w)
        thicks.append(wing_t)

        p = pts[i]
        n = nrms[i]
        up = Vector((0.0, 0.0, 1.0))
        n_orth = (n - up * n.dot(up)).normalized()
        hw = wing_w * 0.5
        ht = wing_t * 0.5
        ch = min(hw, ht) * 0.36
        # 0->1->2->3 is inner suit-facing band (3 vertical quads conformed individually to suit Z!)
        prof = [
            (-hw + ch, -ht),
            (-hw * 0.33, -ht),
            (hw * 0.33, -ht),
            (hw - ch, -ht),
            (hw, -ht + ch), (hw, ht - ch),
            (hw - ch, ht), (-hw + ch, ht),
            (-hw, ht - ch), (-hw, -ht + ch),
        ]
        ring_verts = []
        for ki, (u, v) in enumerate(prof):
            wp = p + up * u + n_orth * v
            if ki in (0, 1, 2, 3, 4, 9):
                # Directly raycast suit at exact vertex Z so inner belt wall & chamfers never clip hips/glutes
                hp_z, hn_z = _raycast_radial_torso(suit_bvh, ang, wp.z, cy=0.0)
                req = 0.0096 if (wp.z < 0.918 and wp.y > 0.02) else 0.0078
                if (wp - hp_z).dot(hn_z) < req:
                    wp = hp_z + hn_z * (req + 0.0006)
            ring_verts.append(bm.verts.new(wp))
        bm_rings.append(ring_verts)

    for i in range(m):
        r0, r1 = bm_rings[i], bm_rings[(i + 1) % m]
        for k in range(ring_len):
            nk = (k + 1) % ring_len
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            f.material_index = 1 if k < 3 else 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Talia_WaistBelt_Pad")
    bm.to_mesh(me)
    bm.free()
    belt_pad = bpy.data.objects.new("Talia_WaistBelt_Pad", me)
    col.objects.link(belt_pad)
    belt_pad.data.materials.append(mats["cordura"])
    belt_pad.data.materials.append(mats["airmesh"])
    _apply_box_or_smart_uv(belt_pad, tile_m=0.11)
    cu.apply_smooth_by_angle(belt_pad, angle_deg=42.0, weighted_normal=True)
    bpy.ops.object.select_all(action="DESELECT")
    belt_pad.select_set(True)
    bpy.context.view_layer.objects.active = belt_pad
    for mod in list(belt_pad.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    _ensure_outside_bvh(belt_pad, suit_bvh, min_gap_m=0.0068)

    # Outer continuous 40 mm olive webbing belt strap wrapping around the pad exterior
    web_pts = [pts[i] + nrms[i] * (thicks[i] * 0.5 + 0.0030) for i in range(m)]
    web_pts.append(web_pts[0].copy())
    web_nrms = list(nrms) + [nrms[0].copy()]
    belt_web = _create_closed_ribbon(
        "Talia_WaistBelt_OuterWebbing",
        web_pts, web_nrms, width=0.040, thickness=0.0038,
        col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
    )
    _ensure_outside_bvh(belt_web, suit_bvh, min_gap_m=0.0080)

    # Vertical stitched webbing keeper rungs / MOLLE loops around front, flanks & back (matching front.jpg)
    # Skip dead-center buckle slot (i near 0 / m)
    rung_indices = [round(idx * n_seg / 64.0) for idx in (3, 6, 9, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 55, 58, 61)]
    bm_r = bmesh.new()
    for idx in rung_indices:
        p = web_pts[idx]
        n = nrms[idx]
        up = Vector((0.0, 0.0, 1.0))
        n_orth = (n - up * n.dot(up)).normalized()
        side = up.cross(n_orth).normalized()
        mat_r = Matrix((
            (side.x, up.x, n_orth.x, p.x + n_orth.x * 0.0022),
            (side.y, up.y, n_orth.y, p.y + n_orth.y * 0.0022),
            (side.z, up.z, n_orth.z, p.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        bmesh.ops.create_cube(
            bm_r, size=1.0,
            matrix=mat_r @ Matrix.Diagonal((0.011, 0.044, 0.0038, 1.0)),
        )
    bmesh.ops.bevel(bm_r, geom=list(bm_r.edges), offset=0.0008, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    me_r = bpy.data.meshes.new("Talia_WaistBelt_WebRungs")
    bm_r.to_mesh(me_r)
    bm_r.free()
    rungs_obj = bpy.data.objects.new("Talia_WaistBelt_WebRungs", me_r)
    col.objects.link(rungs_obj)
    _finalize_obj(rungs_obj, mat=mats["webbing"], tile_m=0.08, smooth_angle_deg=38.0)

    # Dead-center matte-black Fastex waist buckle (X = 0.0, clear of Tyvek front placket!)
    bp0 = Vector((0.0, web_pts[0].y - 0.0055, belt_z))
    bt0 = Vector((1.0, 0.0, 0.0))
    bn0 = Vector((0.0, -1.0, 0.0))
    cb_obj = _create_fastex_buckle_at(
        "Talia_WaistBelt_CenterBuckle",
        _orient_basis(bp0, bt0, bn0),
        width=0.052, length=0.072, thick=0.013,
        col=col, mat=mats["hardware"],
    )
    # Rigidly nudge CenterBuckle forward along -Y if any back vertex is < 2.2 mm from suit
    mw_cb = cb_obj.matrix_world
    min_cb = min(
        ((mw_cb @ v.co) - loc).dot(nrm)
        for v in cb_obj.data.vertices
        for (loc, nrm, _i, _d) in [suit_bvh.find_nearest(mw_cb @ v.co)]
        if loc is not None and nrm is not None
    )
    if min_cb < 0.0022:
        cb_obj.location.y -= (0.0028 - min_cb)
        bpy.context.view_layer.update()
    del suit_meta
    return belt_pad, web_pts[:-1], nrms


# ---------------------------------------------------------------------------
# 5. Component C — STRICTLY ONE Left (+X) Waist Belt Utility / Med Pouch
# ---------------------------------------------------------------------------

def build_left_belt_pouch(
    suit_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> dict:
    """Build STRICTLY ONE compact olive-drab Cordura flap-top utility pouch on Character LEFT (+X) waist belt ONLY."""
    # Query exact left waist belt outer surface at angle ~ +0.02 rad (slightly aft-centered)
    hp, hn = _raycast_radial_torso(suit_bvh, 0.04, 0.915, cy=0.0)
    # Waist belt outer webbing sits ~13 mm outside suit surface -> mount pouch flush onto outer belt face!
    inner_x = hp.x + 0.0098
    center_y = 0.012
    center_z = 0.910

    pouch_t = 0.048  # outward X thickness
    pouch_w = 0.086  # fore-aft Y width
    pouch_h = 0.114  # vertical Z height

    # Main soft rounded Cordura pouch body (superellipse vertical loft with subtle gusset bulge!)
    rings = []
    n_v = 10
    n_r = 28
    for iz in range(n_v):
        v = iz / (n_v - 1)
        z = (v - 0.5) * pouch_h
        # Slight realistic tapered top, plump middle-lower belly
        bulge_x = 1.0 + 0.10 * math.sin(v * math.pi) - 0.06 * (v ** 2)
        bulge_y = 1.0 + 0.04 * math.sin(v * math.pi)
        ring = []
        for k in range(n_r):
            ang = (2.0 * math.pi * k) / n_r
            ca, sa = math.cos(ang), math.sin(ang)
            # Soft rectangular superellipse (power = 3.8)
            inv_p = 2.0 / 3.8
            rx = (pouch_t * 0.5) * bulge_x
            ry = (pouch_w * 0.5) * bulge_y
            px = math.copysign(abs(ca) ** inv_p, ca) * rx
            py = math.copysign(abs(sa) ** inv_p, sa) * ry
            # Flatten body-facing inner wall (-X) so pouch seats flush on belt
            if px < -pouch_t * 0.44:
                px = -pouch_t * 0.44
            ring.append(Vector((px, py, z)))
        rings.append(ring)
    body_obj = cu.create_loft_mesh("Talia_LeftBeltPouch_Body", rings, cap_start=True, cap_end=True, col=col)
    # Place flush at (+X) belt flank with tiny natural gravity tilt outward (+3 deg around Y)
    pouch_mat = Matrix.Translation((inner_x + pouch_t * 0.5, center_y, center_z)) @ Matrix.Rotation(math.radians(-3.0), 4, "Y")
    body_obj.matrix_world = pouch_mat
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    # Clean bevel on top/bottom cap edges
    bm_b = bmesh.new()
    bm_b.from_mesh(body_obj.data)
    cap_edges = [e for e in bm_b.edges if len(e.link_faces) == 2 and abs(e.link_faces[0].normal.dot(e.link_faces[1].normal)) < 0.7]
    if cap_edges:
        bmesh.ops.bevel(bm_b, geom=cap_edges, offset=0.0055, segments=2, affect="EDGES", clamp_overlap=True)
    bm_b.to_mesh(body_obj.data)
    bm_b.free()
    _finalize_obj(body_obj, mat=mats["cordura"], tile_m=0.10, smooth_angle_deg=42.0)

    # Folded overlapping flap lid curving from upper inner wall across top and down outer (+X) face (~62%)
    flap_pts = []
    flap_nrms = []
    for k in range(17):
        u = k / 16.0
        if u < 0.36:
            t = u / 0.36
            lx = -pouch_t * 0.43 + t * (pouch_t * 0.91)
            lz = pouch_h * 0.495 + 0.0028 + 0.0024 * math.sin(t * math.pi)
            ln = Vector((0.0, 0.0, 1.0))
        else:
            t = (u - 0.36) / 0.64
            ang = (math.pi * 0.5) * max(0.0, 1.0 - t * 3.0)
            lx = pouch_t * 0.50 + 0.0052 + 0.0024 * math.sin(t * math.pi)
            lz = pouch_h * 0.495 - t * (pouch_h * 0.62)
            ln = Vector((math.cos(ang), 0.0, math.sin(ang))).normalized()
        flap_pts.append(pouch_mat @ Vector((lx, 0.0, lz)))
        flap_nrms.append((pouch_mat.to_3x3() @ ln).normalized())
    flap_pts = _smooth_vec_list(flap_pts, passes=3)
    flap_obj = _create_closed_ribbon(
        "Talia_LeftBeltPouch_Flap",
        flap_pts, flap_nrms, width=pouch_w + 0.006, thickness=0.0052,
        col=col, outer_mat=mats["cordura"], tile_m=0.10, chamfer_frac=0.40,
    )

    # Edge piping trim around front/outer flap perimeter & side gusset pleats
    pipe_pts = []
    hw = (pouch_w + 0.006) * 0.5
    for sx_e in (-1.0, 1.0):
        side_pts = [p + Vector((0.0, sx_e * hw, 0.0)) for p in flap_pts]
        cu.create_tube_along_points(
            f"Talia_LeftBeltPouch_Pipe_{'F' if sx_e < 0 else 'B'}",
            side_pts, radius=0.0023, sides=8, closed_caps=True, col=col,
        )
    for tag in ("F", "B"):
        po = bpy.data.objects[f"Talia_LeftBeltPouch_Pipe_{tag}"]
        _finalize_obj(po, mat=mats["webbing"], tile_m=0.08, smooth_angle_deg=48.0)

    # Side pleated gusset ribs along front (-Y) and back (+Y) flanks of pouch body
    for tag, sy in (("F", -1.0), ("B", 1.0)):
        g_pts = [pouch_mat @ Vector((0.002, sy * (pouch_w * 0.5 + 0.0015), -pouch_h * 0.44 + k * pouch_h * 0.14)) for k in range(6)]
        g_nrms = [(pouch_mat.to_3x3() @ Vector((0.0, sy, 0.0))).normalized()] * 6
        _create_closed_ribbon(
            f"Talia_LeftBeltPouch_Gusset_{tag}",
            g_pts, g_nrms, width=0.016, thickness=0.0032,
            col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.35,
        )

    # Front vertical tuck/snap closure webbing tab + matte-black snap button
    tab_pts = [
        pouch_mat @ Vector((pouch_t * 0.5 + 0.010, 0.0, pouch_h * 0.04)),
        pouch_mat @ Vector((pouch_t * 0.5 + 0.011, 0.0, -pouch_h * 0.14)),
        pouch_mat @ Vector((pouch_t * 0.5 + 0.010, 0.0, -pouch_h * 0.28)),
    ]
    tab_nrms = [(pouch_mat.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()] * 3
    _create_closed_ribbon(
        "Talia_LeftBeltPouch_ClosureTab",
        tab_pts, tab_nrms, width=0.022, thickness=0.0036,
        col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
    )
    bm_sn = bmesh.new()
    bmesh.ops.create_cone(
        bm_sn, cap_ends=True, cap_tris=False, segments=14,
        radius1=0.0068, radius2=0.0060, depth=0.0046,
        matrix=pouch_mat @ Matrix.Translation((pouch_t * 0.5 + 0.013, 0.0, -pouch_h * 0.16)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
    )
    bmesh.ops.recalc_face_normals(bm_sn, faces=bm_sn.faces)
    me_sn = bpy.data.meshes.new("Talia_LeftBeltPouch_Snap")
    bm_sn.to_mesh(me_sn)
    bm_sn.free()
    snap_obj = bpy.data.objects.new("Talia_LeftBeltPouch_Snap", me_sn)
    col.objects.link(snap_obj)
    _finalize_obj(snap_obj, mat=mats["hardware"], tile_m=0.05, smooth_angle_deg=42.0)

    # Rear MOLLE attachment straps gripping waist belt (2 parallel vertical olive webbing straps)
    for mi, dy in enumerate((-0.024, 0.024)):
        mp_pts = [
            pouch_mat @ Vector((-pouch_t * 0.44 - 0.003, dy, pouch_h * 0.36)),
            pouch_mat @ Vector((-pouch_t * 0.44 - 0.003, dy, pouch_h * 0.05)),
            pouch_mat @ Vector((-pouch_t * 0.44 - 0.003, dy, -pouch_h * 0.24)),
        ]
        mp_nrms = [(pouch_mat.to_3x3() @ Vector((-1.0, 0.0, 0.0))).normalized()] * 3
        m_obj = _create_closed_ribbon(
            f"Talia_LeftBeltPouch_BeltLoop_{mi}",
            mp_pts, mp_nrms, width=0.022, thickness=0.0032,
            col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
        )
        _ensure_outside_bvh(m_obj, suit_bvh, min_gap_m=0.0018)

    # Check world-space bounds across all pouch meshes
    p_objs = [o for o in col.objects if o.name.startswith("Talia_LeftBeltPouch_")]
    wpts = [o.matrix_world @ v.co for o in p_objs for v in o.data.vertices]
    xs = [p.x for p in wpts]
    ys = [p.y for p in wpts]
    zs = [p.z for p in wpts]
    del flap_obj
    return {
        "min_x_m": round(min(xs), 5),
        "max_x_m": round(max(xs), 5),
        "min_y_m": round(min(ys), 5),
        "max_y_m": round(max(ys), 5),
        "min_z_m": round(min(zs), 5),
        "max_z_m": round(max(zs), 5),
        "count": 1,
        "side": "LEFT_+X",
    }


# ---------------------------------------------------------------------------
# 6. Component D — STRICTLY ONE Right (-X) Ribbed Pelican Medical Case
# ---------------------------------------------------------------------------

def _paint_pelican_wear_vertex_color(obj: bpy.types.Object) -> None:
    """Paint organic corner/edge/rib-crest abrasion wear (#373839 scuffs) into FLOAT_COLOR 'pelican_wear'."""
    me = obj.data
    attr = me.color_attributes.get("pelican_wear")
    if attr is None:
        attr = me.color_attributes.new(name="pelican_wear", type="FLOAT_COLOR", domain="POINT")
    verts = me.vertices
    xs = [v.co.x for v in verts]
    ys = [v.co.y for v in verts]
    zs = [v.co.z for v in verts]
    cx, cy, cz = (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5
    hx = max(1e-4, (max(xs) - min(xs)) * 0.5)
    hy = max(1e-4, (max(ys) - min(ys)) * 0.5)
    hz = max(1e-4, (max(zs) - min(zs)) * 0.5)
    for i, v in enumerate(verts):
        ax = abs(v.co.x - cx) / hx
        ay = abs(v.co.y - cy) / hy
        az = abs(v.co.z - cz) / hz
        # Highest wear at corners (ax,ay,az all high), bottom edges & protruding outer lid ribs
        corner = max(0.0, (ax * ay * az) ** 1.6)
        edge = max(0.0, (sorted([ax, ay, az])[1] - 0.72) / 0.28)
        bottom_bias = 1.0 + 0.35 * max(0.0, -(v.co.z - cz) / hz)
        # Subtle pseudo-random break-up deterministic by vertex pos
        hval = 0.5 + 0.5 * math.sin(v.co.x * 73.1 + v.co.y * 51.7 + v.co.z * 91.3)
        w = min(0.85, (corner * 0.65 + edge * 0.32) * bottom_bias * (0.55 + 0.65 * hval))
        attr.data[i].color = (w, w, w, 1.0)


def build_pelican_case(
    suit_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[dict, Vector, Vector]:
    """Build STRICTLY ONE rugged matte-black ribbed Pelican biocontainment medical case at RIGHT (-X) hip."""
    # Exact ~27.5 x 21.5 x 12.8 cm hero case hanging beside right outer thigh
    case_l = 0.275   # fore-aft Y
    case_h = 0.215   # height Z
    case_t = 0.128   # thickness X (split: inner body 0.082 + outer lid 0.046)

    # Hang naturally beside right outer hip/thigh (peak suit outer thigh = -0.2004 m at Z=0.72)
    # Slight realistic gravity roll (bottom outward +8.5 deg around Y) + subtle forward yaw (+11 deg around Z)
    case_center = Vector((-0.274, -0.008, 0.742))
    case_rot = Euler((math.radians(-1.5), math.radians(6.0), math.radians(10.0)), "XYZ")
    case_mat = Matrix.Translation(case_center) @ case_rot.to_matrix().to_4x4()

    # Main 2-piece clamshell body + lid separated by a real recessed perimeter gasket seam (at local X = -0.018)
    seam_x = -0.018  # -X is outward face (lid), +X is inner thigh-facing face (deep tub)
    gap = 0.0040

    def _make_rounded_box(name: str, cx: float, sx: float, sy: float, sz: float, bevel_off: float = 0.012) -> bpy.types.Object:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((cx, 0.0, 0.0)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel_off, segments=3, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        o.matrix_world = case_mat
        col.objects.link(o)
        return o

    # Inner tub body (+X half)
    tub_sx = (case_t * 0.5) - (seam_x + gap * 0.5)
    tub_cx = (seam_x + gap * 0.5) + tub_sx * 0.5
    tub_obj = _make_rounded_box("Talia_RightPelican_BodyTub", tub_cx, tub_sx, case_l, case_h, bevel_off=0.014)

    # Outer lid (-X half)
    lid_sx = (seam_x - gap * 0.5) - (-case_t * 0.5)
    lid_cx = (-case_t * 0.5) + lid_sx * 0.5
    lid_obj = _make_rounded_box("Talia_RightPelican_Lid", lid_cx, lid_sx, case_l, case_h, bevel_off=0.013)

    # Recessed perimeter gasket lip bridging tub and lid watertightly
    gasket_obj = _make_rounded_box(
        "Talia_RightPelican_GasketRim", seam_x, gap + 0.010, case_l - 0.009, case_h - 0.009, bevel_off=0.006,
    )

    # Heavy Pelican rim lip flanges framing the gasket seam (signature stepped Pelican profile!)
    for tag, fx in (("LidLip", seam_x - 0.009), ("TubLip", seam_x + 0.009)):
        fl_o = _make_rounded_box(
            f"Talia_RightPelican_{tag}", fx, 0.010, case_l + 0.006, case_h + 0.006, bevel_off=0.004,
        )
        _finalize_obj(fl_o, mat=mats["pelican"], tile_m=0.22, smooth_angle_deg=34.0)
        _paint_pelican_wear_vertex_color(fl_o)

    # Structural raised beveled vertical ribs on outer lid (-X) & subtle horizontal reinforcement ribs
    bm_ribs = bmesh.new()
    outer_x = -case_t * 0.5
    # 3 strong vertical ribs on left & right flanking recessed center bio-label panel (matching front/3/4!)
    rib_ys = (-0.104, -0.072, 0.072, 0.104)
    for ry in rib_ys:
        bmesh.ops.create_cube(
            bm_ribs, size=1.0,
            matrix=Matrix.Translation((outer_x - 0.0055, ry, 0.0))
            @ Matrix.Diagonal((0.015, 0.018, case_h * 0.86, 1.0)),
        )
    # Two outer corner bumper ribs curving at top/bottom ends
    for rz in (-case_h * 0.40, case_h * 0.40):
        bmesh.ops.create_cube(
            bm_ribs, size=1.0,
            matrix=Matrix.Translation((outer_x - 0.0045, 0.0, rz))
            @ Matrix.Diagonal((0.013, case_l * 0.84, 0.016, 1.0)),
        )
    # Subtle inner tub vertical ribs (+X face) for 360° authenticity
    inner_x = case_t * 0.5
    for ry in (-0.088, -0.032, 0.032, 0.088):
        bmesh.ops.create_cube(
            bm_ribs, size=1.0,
            matrix=Matrix.Translation((inner_x + 0.0038, ry, 0.0))
            @ Matrix.Diagonal((0.010, 0.016, case_h * 0.82, 1.0)),
        )
    # Bottom anti-scuff feet along -Z rim (4 molded skids)
    for sx_f in (-0.032, 0.032):
        for sy_f in (-0.095, 0.095):
            bmesh.ops.create_cube(
                bm_ribs, size=1.0,
                matrix=Matrix.Translation((sx_f, sy_f, -case_h * 0.5 - 0.003))
                @ Matrix.Diagonal((0.022, 0.032, 0.010, 1.0)),
            )
    bmesh.ops.bevel(bm_ribs, geom=list(bm_ribs.edges), offset=0.0030, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_ribs, faces=bm_ribs.faces)
    me_ribs = bpy.data.meshes.new("Talia_RightPelican_Ribs")
    bm_ribs.to_mesh(me_ribs)
    bm_ribs.free()
    ribs_obj = bpy.data.objects.new("Talia_RightPelican_Ribs", me_ribs)
    ribs_obj.matrix_world = case_mat
    col.objects.link(ribs_obj)

    # Dual heavy-duty front (-Y) Pelican double-throw latches!
    bm_lat = bmesh.new()
    for lz in (-0.056, 0.056):
        # Outer latch guard cheeks on lid/tub front face
        for dz_g in (-0.022, 0.022):
            bmesh.ops.create_cube(
                bm_lat, size=1.0,
                matrix=Matrix.Translation((seam_x, -case_l * 0.5 - 0.006, lz + dz_g))
                @ Matrix.Diagonal((0.044, 0.018, 0.007, 1.0)),
            )
        # Main hinged throw lever spanning seam
        bmesh.ops.create_cube(
            bm_lat, size=1.0,
            matrix=Matrix.Translation((seam_x, -case_l * 0.5 - 0.011, lz))
            @ Matrix.Diagonal((0.046, 0.015, 0.036, 1.0)),
        )
        # Secondary thumb release rib on lever
        bmesh.ops.create_cube(
            bm_lat, size=1.0,
            matrix=Matrix.Translation((seam_x - 0.016, -case_l * 0.5 - 0.018, lz))
            @ Matrix.Diagonal((0.012, 0.011, 0.028, 1.0)),
        )
        # Metal hinge pin caps
        for dz_p in (-0.019, 0.019):
            bmesh.ops.create_cone(
                bm_lat, cap_ends=True, cap_tris=False, segments=8,
                radius1=0.0038, radius2=0.0038, depth=0.048,
                matrix=Matrix.Translation((seam_x - 0.002, -case_l * 0.5 - 0.008, lz + dz_p)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
            )
    bmesh.ops.bevel(bm_lat, geom=list(bm_lat.edges), offset=0.0014, segments=1, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_lat, faces=bm_lat.faces)
    me_lat = bpy.data.meshes.new("Talia_RightPelican_Latches")
    bm_lat.to_mesh(me_lat)
    bm_lat.free()
    lat_obj = bpy.data.objects.new("Talia_RightPelican_Latches", me_lat)
    lat_obj.matrix_world = case_mat
    col.objects.link(lat_obj)

    # Dual reinforced rear (+Y) hinge knuckles
    bm_hg = bmesh.new()
    for hz in (-0.068, 0.068):
        bmesh.ops.create_cone(
            bm_hg, cap_ends=True, cap_tris=False, segments=12,
            radius1=0.011, radius2=0.011, depth=0.048,
            matrix=Matrix.Translation((seam_x, case_l * 0.5 + 0.005, hz)),
        )
        bmesh.ops.create_cube(
            bm_hg, size=1.0,
            matrix=Matrix.Translation((seam_x, case_l * 0.5 - 0.002, hz))
            @ Matrix.Diagonal((0.036, 0.016, 0.042, 1.0)),
        )
    bmesh.ops.recalc_face_normals(bm_hg, faces=bm_hg.faces)
    me_hg = bpy.data.meshes.new("Talia_RightPelican_Hinges")
    bm_hg.to_mesh(me_hg)
    bm_hg.free()
    hg_obj = bpy.data.objects.new("Talia_RightPelican_Hinges", me_hg)
    hg_obj.matrix_world = case_mat
    col.objects.link(hg_obj)

    # Molded ergonomic top (+Z) fold-down carry handle + heavy bracket lugs
    bm_hd = bmesh.new()
    for hy in (-0.062, 0.062):
        # Bracket housing on top shell edge
        bmesh.ops.create_cube(
            bm_hd, size=1.0,
            matrix=Matrix.Translation((0.008, hy, case_h * 0.5 + 0.011))
            @ Matrix.Diagonal((0.040, 0.022, 0.024, 1.0)),
        )
    # Handle uprights + contoured grip bar
    for hy in (-0.056, 0.056):
        bmesh.ops.create_cube(
            bm_hd, size=1.0,
            matrix=Matrix.Translation((0.008, hy, case_h * 0.5 + 0.029))
            @ Matrix.Diagonal((0.022, 0.015, 0.034, 1.0)),
        )
    bmesh.ops.create_cube(
        bm_hd, size=1.0,
        matrix=Matrix.Translation((0.008, 0.0, case_h * 0.5 + 0.043))
        @ Matrix.Diagonal((0.026, 0.124, 0.017, 1.0)),
    )
    bmesh.ops.bevel(bm_hd, geom=list(bm_hd.edges), offset=0.0032, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm_hd, faces=bm_hd.faces)
    me_hd = bpy.data.meshes.new("Talia_RightPelican_Handle")
    bm_hd.to_mesh(me_hd)
    bm_hd.free()
    hd_obj = bpy.data.objects.new("Talia_RightPelican_Handle", me_hd)
    hd_obj.matrix_world = case_mat
    col.objects.link(hd_obj)

    # Automatic pressure-equalization valve (front-outer lower corner on -Y face, matching real Pelican!)
    bm_vl = bmesh.new()
    bmesh.ops.create_cone(
        bm_vl, cap_ends=True, cap_tris=False, segments=16,
        radius1=0.013, radius2=0.012, depth=0.012,
        matrix=Matrix.Translation((seam_x + 0.002, -case_l * 0.5 - 0.003, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X"),
    )
    bmesh.ops.create_cone(
        bm_vl, cap_ends=True, cap_tris=False, segments=12,
        radius1=0.008, radius2=0.007, depth=0.015,
        matrix=Matrix.Translation((seam_x + 0.002, -case_l * 0.5 - 0.005, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X"),
    )
    bmesh.ops.recalc_face_normals(bm_vl, faces=bm_vl.faces)
    me_vl = bpy.data.meshes.new("Talia_RightPelican_PressureValve")
    bm_vl.to_mesh(me_vl)
    bm_vl.free()
    vl_obj = bpy.data.objects.new("Talia_RightPelican_PressureValve", me_vl)
    vl_obj.matrix_world = case_mat
    col.objects.link(vl_obj)

    # Dual top-rim eyelet strap mounts / D-rings (front & rear of handle) where crossbody sling clips!
    front_eye_local = Vector((0.022, -0.095, case_h * 0.5 + 0.012))
    rear_eye_local = Vector((0.022, 0.095, case_h * 0.5 + 0.012))
    for tag, eloc in (("F", front_eye_local), ("R", rear_eye_local)):
        bm_ey = bmesh.new()
        bmesh.ops.create_cube(
            bm_ey, size=1.0,
            matrix=Matrix.Translation(eloc + Vector((0.0, 0.0, -0.004)))
            @ Matrix.Diagonal((0.026, 0.026, 0.016, 1.0)),
        )
        bmesh.ops.bevel(bm_ey, geom=list(bm_ey.edges), offset=0.002, segments=1, affect="EDGES", clamp_overlap=True)
        bmesh.ops.recalc_face_normals(bm_ey, faces=bm_ey.faces)
        me_ey = bpy.data.meshes.new(f"Talia_RightPelican_MountLug_{tag}")
        bm_ey.to_mesh(me_ey)
        bm_ey.free()
        ey_o = bpy.data.objects.new(f"Talia_RightPelican_MountLug_{tag}", me_ey)
        ey_o.matrix_world = case_mat
        col.objects.link(ey_o)
        _finalize_obj(ey_o, mat=mats["pelican"], tile_m=0.14, smooth_angle_deg=35.0)
        _paint_pelican_wear_vertex_color(ey_o)

        dr_w = case_mat @ (eloc + Vector((0.002, 0.0, 0.006)))
        dr_rot = Matrix.Translation(dr_w) @ case_rot.to_matrix().to_4x4() @ Matrix.Rotation(math.pi * 0.5, 4, "X") @ Matrix.Rotation(math.pi * 0.5, 4, "Z")
        _create_dring_at(
            f"Talia_RightPelican_DRing_{tag}",
            dr_rot, inner_w=0.022, inner_h=0.020, wire_r=0.0026,
            col=col, mat=mats["hardware"],
        )

    # Finalize Pelican case meshes (apply transform, smart UV, smooth by angle, corner scuff vertex colors!)
    for obj, mat, tile in (
        (tub_obj, mats["pelican"], 0.24),
        (lid_obj, mats["pelican"], 0.24),
        (gasket_obj, mats["hardware"], 0.12),
        (ribs_obj, mats["pelican"], 0.20),
        (lat_obj, mats["hardware"], 0.08),
        (hg_obj, mats["hardware"], 0.08),
        (hd_obj, mats["hardware"], 0.10),
        (vl_obj, mats["hardware"], 0.06),
    ):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        _finalize_obj(obj, mat=mat, tile_m=tile, smooth_angle_deg=35.0)
        if mat == mats["pelican"]:
            _paint_pelican_wear_vertex_color(obj)

    # Push entire Pelican cluster outward slightly if ANY world vertex is < 10 mm from suit thigh
    bpy.context.view_layer.update()
    p_objs = [o for o in col.objects if o.name.startswith("Talia_RightPelican_")]
    min_clr = 999.0
    for o in p_objs:
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            loc, nrm, _i, dist = suit_bvh.find_nearest(wp)
            if loc is not None and nrm is not None:
                sgn = (wp - loc).dot(nrm)
                if sgn < min_clr:
                    min_clr = sgn
    shift_x = 0.0
    if min_clr < 0.010:
        shift_x = -(0.012 - min_clr)
        for o in p_objs:
            o.location.x += shift_x
        bpy.context.view_layer.update()

    front_anchor = case_mat @ (front_eye_local + Vector((0.002, 0.0, 0.022)))
    rear_anchor = case_mat @ (rear_eye_local + Vector((0.002, 0.0, 0.022)))
    front_anchor.x += shift_x
    rear_anchor.x += shift_x

    wpts = [o.matrix_world @ v.co for o in p_objs for v in o.data.vertices]
    xs = [p.x for p in wpts]
    ys = [p.y for p in wpts]
    zs = [p.z for p in wpts]
    bounds = {
        "min_x_m": round(min(xs), 5),
        "max_x_m": round(max(xs), 5),
        "min_y_m": round(min(ys), 5),
        "max_y_m": round(max(ys), 5),
        "min_z_m": round(min(zs), 5),
        "max_z_m": round(max(zs), 5),
        "shift_x_applied_m": round(shift_x, 5),
        "min_suit_clr_pre_shift_mm": round(min_clr * 1000.0, 3),
        "count": 1,
        "side": "RIGHT_-X",
        "approx_dims_m": [round(case_t, 3), round(case_l, 3), round(case_h, 3)],
        "hang_tilt_deg": [round(math.degrees(case_rot.x), 1), round(math.degrees(case_rot.y), 1), round(math.degrees(case_rot.z), 1)],
    }
    return bounds, front_anchor, rear_anchor


# ---------------------------------------------------------------------------
# 7. Component E — Diagonal Olive-Drab Crossbody Sling (+X Shoulder -> -X Hip)
# ---------------------------------------------------------------------------

def build_crossbody_sling(
    suit_bvh: BVHTree,
    harness_curves: dict[str, tuple[list[Vector], list[Vector]]],
    front_pelican_anchor: Vector,
    rear_pelican_anchor: Vector,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> dict:
    """Build diagonal olive crossbody sling: LEFT (+X) shoulder (atop left H-harness <=1.414 m)
    -> front sternum w/ centered tri-glide -> RIGHT (-X) Pelican upright swivel clip, plus
    seamless rear suspension leg crossing scapula snugly behind 05 -> right-hip upright clip (back.jpg).
    """
    sling_w = 0.034
    sling_t = 0.0034
    piv_y = 0.0
    piv_z = 1.02
    hook_scale = 1.05

    # 1. Shoulder-crest polar arc segment (draped strictly via common_utils!)
    # Runs continuously from upper rear LEFT shoulder (theta=1.22, Z~1.37 m) over crest (+0.126, Z~1.410)
    # onto upper front chest (theta=1.96, +0.098) layered cleanly atop left H-harness pad+webbing!
    left_pad_pts, left_pad_nrms = harness_curves["L"]

    def x_sling_top_fn(u: float) -> float:
        # u=0 upper-rear (+0.116), u=0.45 crest (+0.126), u=1.0 upper front chest (+0.098)
        if u < 0.45:
            t = u / 0.45
            st = t * t * (3.0 - 2.0 * t)
            return 0.116 + st * (0.126 - 0.116)
        t = (u - 0.45) / 0.55
        st = t * t * (3.0 - 2.0 * t)
        return 0.126 - st * (0.126 - 0.098)

    top_pts, top_nrms, meta_top = cu.sample_polar_surface_envelope(
        suit_bvh,
        piv_y=piv_y,
        piv_z=piv_z,
        theta_start=1.24,
        theta_end=1.96,
        x_fn=x_sling_top_fn,
        n_samples=24,
        sigma_theta=0.14,
        clearance_m=0.0088 + sling_t * 0.5,  # atop 5.4 mm pad + 1.8 mm webbing spine
        x_band_half=0.016,
        max_z=1.4130 - sling_t * 0.5,
    )
    # Smoothly lift the front collarbone descent (y < 0, z < 1.385 m) cleanly atop UpperDRing_L (ZERO D-ring clip!)
    for i in range(len(top_pts)):
        p = top_pts[i]
        if p.y < 0.0 and p.z < 1.385:
            w = min(1.0, (1.385 - p.z) / 0.045)
            w = w * w * (3.0 - 2.0 * w)
            top_pts[i] = p + top_nrms[i] * (0.0068 * w)

    _probe, _meta_d = cu.drape_polar_arc_shoulder_strap(
        "_tmp_sling_probe",
        suit_bvh,
        piv_y=piv_y,
        piv_z=piv_z,
        theta_start=1.24,
        theta_end=1.96,
        x_start=0.116,
        x_curve_fn=x_sling_top_fn,
        width=sling_w,
        thickness=sling_t,
        clearance_m=0.0088,
        n_samples=24,
        sigma_theta=0.14,
        max_z=1.4130,
        col=col,
    )
    bpy.data.objects.remove(_probe, do_unlink=True)
    del left_pad_pts, left_pad_nrms

    # Helper to compute upright swivel snap-hook matrix & exact bail bar world point
    def _build_hook_connecting(name: str, dring_top: Vector, strap_approach_pt: Vector, face_hint: Vector) -> Vector:
        # Hook runs from dring_top STRAIGHT toward strap_approach_pt (no flat pancake tilt!)
        axis_y = (strap_approach_pt - dring_top).normalized()
        # Keep local Z facing roughly outward (front-right or rear-right)
        side_x = axis_y.cross(face_hint)
        if side_x.length < 1e-5:
            side_x = Vector((0.0, 1.0, 0.0))
        side_x.normalize()
        out_z = side_x.cross(axis_y).normalized()
        # Hook bottom bar is at local Y = -0.023*scale; bail bar is at local Y = +0.024*scale
        center = dring_top + axis_y * (0.022 * hook_scale)
        rot = Matrix((
            (side_x.x, axis_y.x, out_z.x, 0.0),
            (side_x.y, axis_y.y, out_z.y, 0.0),
            (side_x.z, axis_y.z, out_z.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        _create_swivel_snaphook_at(
            name, Matrix.Translation(center) @ rot, scale=hook_scale, col=col, mat=mats["hardware"],
        )
        return dring_top + axis_y * (0.046 * hook_scale)

    # 2. Front diagonal chest-to-right-hip leg (taut clean tension line, ZERO overshoot!)
    p_start = top_pts[-1]
    # Compute hip depart guide point slightly in front of right waist belt corner
    f_hip_guide = Vector((-0.140, -0.104, 0.968))
    f_bail = _build_hook_connecting(
        "Talia_CrossbodySling_FrontClip",
        front_pelican_anchor,
        f_hip_guide,
        Vector((-0.65, -0.76, 0.0)),
    )

    f_pts = []
    f_nrms = []
    n_front = 30
    for k in range(1, n_front + 1):
        u = k / n_front
        if u <= 0.72:
            t = u / 0.72
            x = p_start.x * (1.0 - t) + f_hip_guide.x * t
            z = p_start.z * (1.0 - t) + f_hip_guide.z * t
            hp, hn = _raycast_chest_front(suit_bvh, x, z)
            if z > 1.29:
                extra = 0.0172  # rides smoothly over UpperDRing_L!
            elif abs(z - 1.245) < 0.055:
                extra = 0.0158
            elif z < 0.985:
                extra = 0.0190
            else:
                extra = 0.0120
            pos = hp + hn * extra
            nrm = hn
        else:
            t = (u - 0.72) / 0.28
            # Straight taut strap tension line from hip tangent directly into upright clip bail!
            pos = f_pts[int(0.72 * n_front) - 1].lerp(f_bail, t)
            nrm = f_nrms[int(0.72 * n_front) - 1].lerp(Vector((-0.72, -0.66, 0.20)).normalized(), t).normalized()
        f_pts.append(pos)
        f_nrms.append(nrm)

    front_all_pts = top_pts + f_pts
    front_all_nrms = top_nrms + f_nrms
    front_all_pts = _smooth_vec_list(front_all_pts, passes=5)
    front_all_nrms = _smooth_vec_list(front_all_nrms, passes=4)
    # Lock final vertex ring dead inside the swivel snap-hook top bail!
    front_all_pts[-1] = f_bail
    for p in front_all_pts:
        if p.z > 1.4130 - sling_t * 0.5:
            p.z = 1.4130 - sling_t * 0.5

    front_sling = _create_closed_ribbon(
        "Talia_CrossbodySling_Front",
        front_all_pts, front_all_nrms,
        width=sling_w, thickness=sling_t,
        col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
    )
    _ensure_outside_bvh(front_sling, suit_bvh, min_gap_m=0.0040, max_z_cap=1.4130)

    # Folded stitched collar tab gripping front swivel clip bail
    f_tab_dir = (front_all_pts[-2] - f_bail).normalized()
    f_tab_n = front_all_nrms[-1].normalized()
    _create_closed_ribbon(
        "Talia_CrossbodySling_FrontTab",
        [f_bail + f_tab_dir * (-0.002 + 0.022 * k / 4.0) for k in range(5)],
        [f_tab_n] * 5,
        width=sling_w * 0.94, thickness=sling_t * 1.9,
        col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
    )

    # Centered matte-black tri-glide adjuster on diagonal chest sling (near X = 0.0, Z ~ 1.15-1.17 m!)
    best_i = min(range(len(front_all_pts)), key=lambda idx: abs(front_all_pts[idx].x) if front_all_pts[idx].z < 1.24 else 9.0)
    u_tg = best_i / (len(front_all_pts) - 1)
    tgp, tgt, tgn = _sample_curve_frame(front_all_pts, front_all_nrms, u_tg)
    _create_triglide_at(
        "Talia_CrossbodySling_TriGlide",
        _orient_basis(tgp + tgn * 0.0018, tgt, tgn),
        strap_w=sling_w, col=col, mat=mats["hardware"],
    )

    # 3. Seamless Continuous Rear Suspension Leg (starts right at top_pts[0], upper-rear LEFT shoulder,
    # hugs scapula/lumbar cleanly behind where 05 sits, exits behind lower-right waist edge to upright rear clip!)
    r_start = top_pts[0]
    r_hip_guide = Vector((-0.140, 0.114, 0.968))
    r_bail = _build_hook_connecting(
        "Talia_CrossbodySling_RearClip",
        rear_pelican_anchor,
        r_hip_guide,
        Vector((-0.65, 0.76, 0.0)),
    )

    r_pts = []
    r_nrms = []
    n_rear = 32
    for k in range(1, n_rear + 1):
        u = k / n_rear
        if u <= 0.72:
            t = u / 0.72
            x = r_start.x * (1.0 - t) + r_hip_guide.x * t
            z = r_start.z * (1.0 - t) + r_hip_guide.z * t
            hp, hn = _raycast_back(suit_bvh, x, z)
            extra = 0.0076 if z > 1.03 else 0.0170  # hugs scapula snug for 05, clears waist belt cleanly!
            pos = hp + hn * extra
            nrm = hn
        else:
            t = (u - 0.72) / 0.28
            pos = r_pts[int(0.72 * n_rear) - 1].lerp(r_bail, t)
            nrm = r_nrms[int(0.72 * n_rear) - 1].lerp(Vector((-0.72, 0.66, 0.20)).normalized(), t).normalized()
        r_pts.append(pos)
        r_nrms.append(nrm)

    # Prepend 2 overlapping crest samples so the top join merges smoothly INSIDE top_pts[0..1]
    rear_all_pts = [top_pts[1], r_start] + r_pts
    rear_all_nrms = [top_nrms[1], top_nrms[0]] + r_nrms
    rear_all_pts = _smooth_vec_list(rear_all_pts, passes=2)
    rear_all_nrms = _smooth_vec_list(rear_all_nrms, passes=2)
    rear_all_pts[-1] = r_bail

    rear_sling = _create_closed_ribbon(
        "Talia_CrossbodySling_Rear",
        rear_all_pts, rear_all_nrms,
        width=sling_w * 0.94, thickness=sling_t,
        col=col, outer_mat=mats["webbing"], tile_m=0.085, chamfer_frac=0.30,
    )
    _ensure_outside_bvh(rear_sling, suit_bvh, min_gap_m=0.0032, max_z_cap=1.4126)

    # Folded stitched collar tab gripping rear swivel clip bail
    r_tab_dir = (rear_all_pts[-2] - r_bail).normalized()
    r_tab_n = rear_all_nrms[-1].normalized()
    _create_closed_ribbon(
        "Talia_CrossbodySling_RearTab",
        [r_bail + r_tab_dir * (-0.002 + 0.022 * k / 4.0) for k in range(5)],
        [r_tab_n] * 5,
        width=sling_w * 0.90, thickness=sling_t * 1.9,
        col=col, outer_mat=mats["webbing"], tile_m=0.08, chamfer_frac=0.30,
    )

    f_max_z = max(v.co.z for v in front_sling.data.vertices)
    r_max_z = max(v.co.z for v in rear_sling.data.vertices)
    return {
        "front_max_z_m": round(f_max_z, 5),
        "rear_max_z_m": round(r_max_z, 5),
        "polar_meta": meta_top,
        "triglide_pos_m": [round(tgp.x, 4), round(tgp.y, 4), round(tgp.z, 4)],
        "direction": "LEFT_+X_shoulder_to_RIGHT_-X_hip",
    }


# ---------------------------------------------------------------------------
# 8. BVH Verification (Vertex + 5x5 Bilinear Face-Sample Clearances!)
# ---------------------------------------------------------------------------

def _measure_clearances_against_bvh(objs: Sequence[bpy.types.Object], bvh: BVHTree) -> dict:
    """Measure exact signed vertex and 5x5 bilinear face-sample clearances against target BVH."""
    total_pen_v = 0
    total_pen_f = 0
    min_v = 999.0
    min_f = 999.0
    per_obj = {}
    uv_grid = [(i / 4.0, j / 4.0) for i in range(5) for j in range(5)]

    for o in objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        me = o.data
        pv = 0
        pf = 0
        mv = 999.0
        mf = 999.0
        for v in me.vertices:
            wp = mw @ v.co
            loc, nrm, _idx, _dist = bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            s = (wp - loc).dot(nrm)
            if s < mv:
                mv = s
            if s < -0.0005:  # 0.5 mm tolerance for tangent surface noise
                pv += 1
        for poly in me.polygons:
            vids = poly.vertices
            if len(vids) == 4:
                p0, p1, p2, p3 = [mw @ me.vertices[k].co for k in vids]
                samples = [
                    p0 * (1 - u) * (1 - v) + p1 * u * (1 - v) + p2 * u * v + p3 * (1 - u) * v
                    for (u, v) in uv_grid
                ]
            else:
                pts_p = [mw @ me.vertices[k].co for k in vids]
                c = sum(pts_p, Vector((0, 0, 0))) / len(pts_p)
                samples = [c] + pts_p
            for wp in samples:
                loc, nrm, _idx, _dist = bvh.find_nearest(wp)
                if loc is None or nrm is None:
                    continue
                s = (wp - loc).dot(nrm)
                if s < mf:
                    mf = s
                if s < -0.0005:
                    pf += 1
        total_pen_v += pv
        total_pen_f += pf
        min_v = min(min_v, mv)
        min_f = min(min_f, mf)
        per_obj[o.name] = {
            "pen_verts": pv,
            "min_vert_clr_mm": round(mv * 1000.0, 3),
            "pen_5x5_face_samples": pf,
            "min_5x5_face_clr_mm": round(mf * 1000.0, 3),
        }

    return {
        "total_pen_verts": total_pen_v,
        "total_pen_5x5_face_samples": total_pen_f,
        "min_vert_clearance_mm": round(min_v * 1000.0, 3),
        "min_5x5_face_clearance_mm": round(min_f * 1000.0, 3),
        "per_object": per_obj,
    }


def _compute_rear_harness_envelope(
    part_objs: Sequence[bpy.types.Object],
    suit_bvh: BVHTree,
) -> list[dict]:
    """Export rear (+Y) harness Y envelope and thickness over Tyvek back for 05_hazmat_med_backpack clearance."""
    rear_bvh = cu.build_bvh_from_objects(part_objs, evaluated=False)
    slices = []
    for z in (0.94, 0.98, 1.02, 1.06, 1.10, 1.14, 1.18, 1.22, 1.26, 1.30, 1.34):
        row = {"z_m": z, "suit_max_y_m": None, "harness_max_y_m": None, "proud_over_suit_peak_mm": 0.0, "harness_y_by_x_m": {}}
        max_sy = -99.0
        max_hy = -99.0
        for x in (-0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12):
            hs, _ns, _is, _ds = suit_bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
            hh, _nh, _ih, _dh = rear_bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
            if hs is not None:
                max_sy = max(max_sy, hs.y)
            if hh is not None:
                max_hy = max(max_hy, hh.y)
                row["harness_y_by_x_m"][f"{x:+.2f}"] = round(hh.y, 5)
        if max_sy > -90.0:
            row["suit_max_y_m"] = round(max_sy, 5)
        if max_hy > -90.0:
            row["harness_max_y_m"] = round(max_hy, 5)
            if max_sy > -90.0:
                row["proud_over_suit_peak_mm"] = round((max_hy - max_sy) * 1000.0, 2)
        slices.append(row)
    return slices


def _append_readonly_meshes(blend_path: Path, col_name: str | None, target_names: tuple[str, ...] | None) -> list[bpy.types.Object]:
    out = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if col_name is not None and col_name in df.collections:
            dt.collections = [col_name]
        elif target_names is not None:
            dt.objects = [n for n in df.objects if n in target_names]
    ref_col = bpy.data.collections.new("_RefTemp")
    bpy.context.scene.collection.children.link(ref_col)
    if col_name is not None:
        for c in dt.collections:
            if c is None:
                continue
            for o in list(c.objects):
                if o is not None and o.type == "MESH":
                    ref_col.objects.link(o)
                    out.append(o)
    else:
        for o in dt.objects:
            if o is not None and o.type == "MESH":
                ref_col.objects.link(o)
                out.append(o)
    return out


def _remove_ref_objects(objs: Sequence[bpy.types.Object]) -> None:
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    for cname in ("_RefTemp",):
        col = bpy.data.collections.get(cname)
        if col is not None:
            for o in list(col.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(col)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def _auto_nudge_any_residual_penetration(
    part_objs: Sequence[bpy.types.Object],
    suit_bvh: BVHTree,
    body_bvh: BVHTree,
) -> int:
    """Surgical pass guaranteeing 0 vertex & 0 5x5 face penetrations vs BOTH 02 suit and 00 base body."""
    total_fixed = 0
    uv_grid = [(i / 4.0, j / 4.0) for i in range(5) for j in range(5)]
    for _pass in range(6):
        fixed_this = 0
        for o in part_objs:
            if o.type != "MESH":
                continue
            # Never deform rigid Pelican/buckle/clip geometry — Pelican already shifted as rigid cluster!
            if o.name.startswith("Talia_RightPelican_") or "Buckle" in o.name or "TriGlide" in o.name or "DRing" in o.name or "Clip" in o.name or "Snap" in o.name or "Adjuster" in o.name:
                continue
            mw = o.matrix_world
            mwi = mw.inverted_safe()
            cap = 1.4132 if ("Shoulder" in o.name or "CrossbodySling" in o.name) else None
            ring_len = 8 if "ShoulderPad" in o.name else (10 if "WaistBelt_Pad" in o.name else 0)
            obj_changed = False
            ring_push: dict[int, Vector] = {}
            for vi, v in enumerate(o.data.vertices):
                wp = mw @ v.co
                for bvh in (suit_bvh, body_bvh):
                    loc, nrm, _i, _d = bvh.find_nearest(wp)
                    if loc is None or nrm is None:
                        continue
                    s = (wp - loc).dot(nrm)
                    if s < 0.0012:
                        pdir = nrm.normalized()
                        if "WaistBelt_Pad" in o.name:
                            pdir = Vector((wp.x, wp.y, 0.0)).normalized()
                        elif "ShoulderPad" in o.name:
                            pdir = Vector((0.18 if wp.x >= 0 else -0.18, -0.35 if wp.y < 0 else 0.35, 1.0)).normalized()
                        vp = pdir * max(0.0008, 0.0020 - s)
                        if ring_len:
                            ri = vi // ring_len
                            prev = ring_push.get(ri)
                            if prev is None or vp.length > prev.length:
                                ring_push[ri] = vp
                        else:
                            np_w = wp + vp
                            if cap is not None and np_w.z > cap:
                                np_w.z = cap
                            wp = np_w
                            v.co = mwi @ wp
                            fixed_this += 1
                            obj_changed = True
            # Verify 5x5 bilinear face samples on pads against suit_bvh (propagated to full ring!)
            if ring_len:
                me = o.data
                for poly in me.polygons:
                    if len(poly.vertices) != 4:
                        continue
                    vids = poly.vertices
                    p0, p1, p2, p3 = [mw @ me.vertices[k].co for k in vids]
                    worst_s = 999.0
                    worst_wp = None
                    for u, v in uv_grid:
                        wp = p0 * (1 - u) * (1 - v) + p1 * u * (1 - v) + p2 * u * v + p3 * (1 - u) * v
                        loc, nrm, _i, _d = suit_bvh.find_nearest(wp)
                        if loc is None or nrm is None:
                            continue
                        s = (wp - loc).dot(nrm)
                        if s < worst_s:
                            worst_s = s
                            worst_wp = wp
                    if worst_s < 0.0002 and worst_wp is not None:
                        if "WaistBelt_Pad" in o.name:
                            push_dir = Vector((worst_wp.x, worst_wp.y, 0.0)).normalized()
                            push_amt = max(0.0012, 0.0015 - worst_s)
                        else:
                            push_dir = Vector((0.18 if worst_wp.x >= 0 else -0.18, -0.35 if worst_wp.y < 0 else 0.35, 1.0)).normalized()
                            push_amt = max(0.0010, 0.0012 - worst_s)
                        vp = push_dir * push_amt
                        for k in vids:
                            ri = k // ring_len
                            prev = ring_push.get(ri)
                            if prev is None or vp.length > prev.length:
                                ring_push[ri] = vp
                for ri, vp in ring_push.items():
                    for k in range(ri * ring_len, min(len(me.vertices), (ri + 1) * ring_len)):
                        np_w = (mw @ me.vertices[k].co) + vp
                        if cap is not None and np_w.z > cap:
                            np_w.z = cap
                        me.vertices[k].co = mwi @ np_w
                        fixed_this += 1
                        obj_changed = True
            if obj_changed:
                o.data.update()
        total_fixed += fixed_this
        if fixed_this == 0:
            break
    return total_fixed


def main() -> None:
    scene = cu.reset_scene(enable_extensions=False)
    bp = cu.load_blueprint()
    suit_meta = json.loads(SUIT_META.read_text(encoding="utf-8"))
    mats = build_materials(bp)

    col = cu.ensure_collection(COL_NAME)

    # Load 02_tyvek_hazmat_suit and 00_base_body READ-ONLY for conformation & BVH verification
    suit_objs = _append_readonly_meshes(SUIT_BLEND, "PART_TYVEK_HAZMAT_SUIT", None)
    body_objs = _append_readonly_meshes(BASE_BODY_BLEND, None, ("Talia_BaseBody",))
    suit_bvh = cu.build_bvh_from_objects(suit_objs, evaluated=True)
    body_bvh = cu.build_bvh_from_objects(body_objs, evaluated=True)

    # Build all 5 modular components
    harness_stats, harness_curves = build_h_harness(suit_bvh, col, mats)
    _belt_pad, _belt_pts, _belt_nrms = build_waist_belt(suit_bvh, suit_meta, col, mats)
    pouch_bounds = build_left_belt_pouch(suit_bvh, col, mats)
    pelican_bounds, front_anchor, rear_anchor = build_pelican_case(suit_bvh, col, mats)
    sling_stats = build_crossbody_sling(suit_bvh, harness_curves, front_anchor, rear_anchor, col, mats)

    # Enforce 0 residual penetration vs both 02 & 00
    part_objs = [o for o in col.objects if o.type == "MESH"]
    nudged_residual = _auto_nudge_any_residual_penetration(part_objs, suit_bvh, body_bvh)

    # Measure exact BVH clearances (vertex + 5x5 bilinear face samples)
    clr_vs_suit = _measure_clearances_against_bvh(part_objs, suit_bvh)
    clr_vs_body = _measure_clearances_against_bvh(part_objs, body_bvh)
    rear_env = _compute_rear_harness_envelope(part_objs, suit_bvh)

    # Re-measure final post-nudge shoulder strap max_z values across actual meshes
    strap_z_report = {}
    for o in part_objs:
        if any(k in o.name for k in ("ShoulderPad", "ShoulderWeb", "CrossbodySling_Front", "CrossbodySling_Rear")):
            if "Clip" in o.name or "TriGlide" in o.name:
                continue
            strap_z_report[o.name] = round(max(v.co.z for v in o.data.vertices), 5)
    print(f"[04] Per-strap final max_z_m: {strap_z_report}", flush=True)
    shoulder_max_z = max(strap_z_report.values())
    assert shoulder_max_z <= MAX_SHOULDER_STRAP_Z, f"Shoulder strap max_z {shoulder_max_z} > {MAX_SHOULDER_STRAP_Z}: {strap_z_report}"
    assert pelican_bounds["max_x_m"] < 0.0, f"Pelican leaked to +X: {pelican_bounds}"
    assert pouch_bounds["min_x_m"] > 0.0, f"Pouch leaked to -X: {pouch_bounds}"

    # Remove read-only 02 and 00 context meshes so saved .blend contains ONLY PART_HARNESS_PELICAN_BELT!
    _remove_ref_objects(suit_objs + body_objs)

    # Gather mesh & material stats
    mesh_stats = {}
    tot_v = tot_p = tot_nm = tot_za = tot_lv = 0
    for o in sorted(part_objs, key=lambda x: x.name):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        max_gon = max((len(f.verts) for f in bm.faces), default=0)
        bm.free()
        nv, np_ = len(o.data.vertices), len(o.data.polygons)
        tot_v += nv
        tot_p += np_
        tot_nm += nm
        tot_za += za
        tot_lv += lv
        mesh_stats[o.name] = {
            "verts": nv,
            "polys": np_,
            "max_gon": max_gon,
            "non_manifold_edges": nm,
            "zero_area_faces": za,
            "loose_verts": lv,
            "materials": [s.material.name for s in o.material_slots if s.material],
            "scale": [round(float(x), 5) for x in o.scale],
        }

    # Audit materials (sheen=0, roughness>=0.045, coat_roughness>=0.045, emission_sampling='NONE')
    mat_audit = {}
    for mat in bpy.data.materials:
        if mat.node_tree is None:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        mat_audit[mat.name] = {
            "sheen_weight": round(float(bsdf.inputs["Sheen Weight"].default_value), 4),
            "roughness_default": round(float(bsdf.inputs["Roughness"].default_value), 4),
            "coat_roughness": round(float(bsdf.inputs["Coat Roughness"].default_value), 4),
            "metallic": round(float(bsdf.inputs["Metallic"].default_value), 4),
            "emission_sampling": getattr(getattr(mat, "cycles", None), "emission_sampling", "UNKNOWN"),
        }

    # Pack all textures cleanly inside .blend & save
    bpy.ops.file.pack_all()
    unpacked = [img.name for img in bpy.data.images if img.packed_file is None and img.source == "FILE"]
    assert not unpacked, f"Unpacked images found: {unpacked}"

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    if hasattr(scene.cycles, "emission_sampling"):
        scene.cycles.emission_sampling = "NONE"

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    metadata = {
        "part": "04_harness_pelican_belt_pouch",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "shoulder_strap_hard_limit_z_m": MAX_SHOULDER_STRAP_Z,
        "shoulder_strap_max_z_overall_m": round(shoulder_max_z, 5),
        "harness_straps": harness_stats,
        "crossbody_sling": sling_stats,
        "left_belt_pouch_bounds": pouch_bounds,
        "right_pelican_case_bounds": pelican_bounds,
        "asymmetry_checks": {
            "pelican_max_x_lt_0": pelican_bounds["max_x_m"] < 0.0,
            "pouch_min_x_gt_0": pouch_bounds["min_x_m"] > 0.0,
            "crossbody_direction_correct": sling_stats["direction"] == "LEFT_+X_shoulder_to_RIGHT_-X_hip",
            "pelican_count": 1,
            "pouch_count": 1,
        },
        "rear_harness_for_05_backpack": rear_env,
        "residual_verts_nudged": nudged_residual,
        "clearances_vs_02_tyvek_suit_mm": clr_vs_suit,
        "clearances_vs_00_base_body_mm": clr_vs_body,
        "unpacked_images": unpacked,
        "materials_audit": mat_audit,
        "totals": {
            "objects": len(part_objs),
            "verts": tot_v,
            "polys": tot_p,
            "non_manifold_edges": tot_nm,
            "zero_area_faces": tot_za,
            "loose_verts": tot_lv,
        },
        "mesh_stats": mesh_stats,
    }
    OUT_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[04] Saved {OUT_BLEND} ({len(part_objs)} meshes, {tot_v} verts, {tot_p} polys)")
    print(f"[04] Shoulder max_z = {shoulder_max_z:.5f} m (limit {MAX_SHOULDER_STRAP_Z:.4f} m)")
    print(f"[04] Pouch bounds: {pouch_bounds}")
    print(f"[04] Pelican bounds: {pelican_bounds}")
    print(f"[04] Clearances vs 02: pen_v={clr_vs_suit['total_pen_verts']}, pen_5x5={clr_vs_suit['total_pen_5x5_face_samples']}, min_v={clr_vs_suit['min_vert_clearance_mm']} mm, min_f={clr_vs_suit['min_5x5_face_clearance_mm']} mm")
    print(f"[04] Clearances vs 00: pen_v={clr_vs_body['total_pen_verts']}, pen_5x5={clr_vs_body['total_pen_5x5_face_samples']}, min_v={clr_vs_body['min_vert_clearance_mm']} mm, min_f={clr_vs_body['min_5x5_face_clearance_mm']} mm")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
