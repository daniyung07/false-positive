"""Build Wave 2B Part 04 (04_harness_canisters) for Character #02 Elena 'Sentry' Vance
(1.740 m athletic female CBRN Tactical Engineer, Weaponless T-Pose).

Components in collection PART_HARNESS_CANISTERS:
  1. Olive-drab MOLLE padded shoulder harness (smooth C-infinity polar-arc BVH drape,
     max_z <= 1.5055 m, ZERO vertical horns or sawtooth spikes) + vertical webbing spine +
     arched PALS/MOLLE loops + rear anchor loops.
  2. Single horizontal sternum strap (Z = 1.380 m, cleanly below FrontZip_Pull Z=1.3963 m)
     with centered detailed matte-black Fastex side-release buckle (X = 0) + ladder-lock keepers.
  3. Twin parallel horizontal lateral underarm retention straps (Z = 1.292 m & 1.238 m)
     with 4 matte-black ladder-lock buckles (2 per flank, +X & -X). ZERO waist belt!
  4. Contoured olive-drab 1000D Cordura padded dorsal baseplate (Z = 1.202..1.452 m)
     with vertical EVA quilting, perimeter binding welt, lateral MOLLE tabs, and
     concave dual-canister cradle saddles + lower bulkhead manifold spine.
  5. TWO parallel vertical brushed-steel pressurized air canisters (X = ±0.049 m, Y = 0.150 m,
     R = 0.0425 m, Z = 1.232..1.473 m + top boss 1.477 m, >= 32 mm below ponytail min Z = 1.50983 m),
     smooth hemispherical domes, weld seams, weathered industrial-yellow hazard bands (#A88534)
     cleanly BELOW the lower retention strap, twin olive retention straps + twin midline
     matte-black Fastex/bridge buckles.
  6. Bottom machined dark-steel T-valves, 3D knurled handwheels + bottom caps, opposing
     inner DIN side outlets, and curved matte-black rubber supply hoses with crimped hex
     ferrules entering flush bulkhead ports in the lower dorsal baseplate.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/04_harness_canisters/build_harness_canisters.py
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

BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
HEAD_BLEND = ASSET_DIR / "parts" / "01_head_face_ponytail" / "head_face_ponytail.blend"
SUIT_BLEND = ASSET_DIR / "parts" / "02_cbrn_suit_jacket_pants" / "cbrn_suit_jacket_pants.blend"

OUT_BLEND = PART_DIR / "harness_canisters.blend"
OUT_META = PART_DIR / "metadata.json"
COL_NAME = "PART_HARNESS_CANISTERS"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

# Locked Wave 2A datums
SUIT_SHOULDER_OUTER_TOP_Z = 1.49347
STRAP_MAX_Z_CEILING = SUIT_SHOULDER_OUTER_TOP_Z + 0.012  # 1.50547 m hard ceiling
PONYTAIL_MIN_Z_M = 1.50983
PONYTAIL_MAX_Y_M = 0.12303

# Canister & harness master dimensions (meters, Blender: -Y front, +Y back, +X Left, -X Right, +Z Up)
CAN_X = 0.049
CAN_Y = 0.150
CAN_R = 0.0425
CAN_Z_BOT = 1.232
CAN_Z_TOP = 1.473  # upper tangent = 1.4305, lower tangent = 1.2745
CAN_Z_TAN_BOT = CAN_Z_BOT + CAN_R
CAN_Z_TAN_TOP = CAN_Z_TOP - CAN_R
CAN_YELLOW_Z0 = 1.2745
CAN_YELLOW_Z1 = 1.2935  # 19 mm weathered industrial yellow hazard band cleanly BELOW lower strap
CAN_STRAP_LO_Z = 1.319
CAN_STRAP_HI_Z = 1.400
CAN_STRAP_H = 0.024
CAN_STRAP_T = 0.0052
VALVE_Z = 1.201
STERNUM_Z = 1.380  # cleanly below FrontZip_Pull Z=[1.3963, 1.4179]
SIDE_UPPER_Z = 1.284
SIDE_LOWER_Z = 1.232

DORSAL_Z_BOT = 1.202
DORSAL_Z_TOP = 1.448


# ---------------------------------------------------------------------------
# PBR Material Builders (OpenGL +Y normals, sheen=0.0, roughness >= 0.045)
# ---------------------------------------------------------------------------

def _load_image(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing texture: {path}")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _make_pbr_mat(
    name: str,
    prefix: str,
    metallic: float,
    uv_scale: float = 1.0,
    normal_strength: float = 0.85,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    specular_ior: float = 0.5,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-580, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.location = (-320, 260)
    t_alb.image = _load_image(f"{prefix}_albedo.png", "sRGB")
    t_alb.extension = "REPEAT"
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.location = (-320, -20)
    t_rgh.image = _load_image(f"{prefix}_roughness.png", "Non-Color")
    t_rgh.extension = "REPEAT"
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.location = (-320, -320)
    t_nrm.image = _load_image(f"{prefix}_normal.png", "Non-Color")
    t_nrm.extension = "REPEAT"
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-40, -320)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(0.045, float(coat_roughness))
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        try:
            mat.cycles.emission_sampling = "NONE"
        except Exception:
            pass
    return cu.enforce_pbr_invariants(mat)


def build_materials() -> dict[str, bpy.types.Material]:
    return {
        "canister_steel": _make_pbr_mat(
            "Mat_Elena_Canister_Steel",
            "canister_steel",
            metallic=0.86,
            uv_scale=1.0,
            normal_strength=0.65,
            coat_weight=0.05,
            coat_roughness=0.28,
            specular_ior=0.58,
        ),
        "canister_yellow": _make_pbr_mat(
            "Mat_Elena_Canister_YellowBand",
            "canister_yellow_band",
            metallic=0.06,
            uv_scale=1.0,
            normal_strength=0.55,
            coat_weight=0.08,
            coat_roughness=0.42,
        ),
        "olive_cordura": _make_pbr_mat(
            "Mat_Elena_Harness_OliveCordura",
            "harness_olive_cordura",
            metallic=0.0,
            uv_scale=1.0,
            normal_strength=0.88,
            coat_weight=0.0,
            coat_roughness=0.55,
        ),
        "olive_trim": _make_pbr_mat(
            "Mat_Elena_Harness_OliveTrim",
            "harness_olive_trim",
            metallic=0.0,
            uv_scale=1.0,
            normal_strength=0.92,
            coat_weight=0.0,
            coat_roughness=0.55,
        ),
        "valve_steel": _make_pbr_mat(
            "Mat_Elena_Valve_DarkSteel",
            "valve_dark_steel",
            metallic=0.82,
            uv_scale=1.0,
            normal_strength=0.72,
            coat_weight=0.04,
            coat_roughness=0.30,
            specular_ior=0.55,
        ),
        "buckle_black": _make_pbr_mat(
            "Mat_Elena_Buckle_AcetalBlack",
            "buckle_acetal_black",
            metallic=0.04,
            uv_scale=1.0,
            normal_strength=0.55,
            coat_weight=0.04,
            coat_roughness=0.44,
        ),
        "hose_rubber": _make_pbr_mat(
            "Mat_Elena_Hose_RubberBlack",
            "hose_rubber_black",
            metallic=0.02,
            uv_scale=1.0,
            normal_strength=0.78,
            coat_weight=0.0,
            coat_roughness=0.58,
        ),
    }


# ---------------------------------------------------------------------------
# UV & Mesh Hygiene Helpers
# ---------------------------------------------------------------------------

def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _apply_box_uv(obj: bpy.types.Object, tile_m: float = 0.24) -> None:
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    inv = 1.0 / max(1e-4, tile_m)
    mw = obj.matrix_world
    rot = mw.to_3x3()
    for f in bm.faces:
        n = (rot @ f.normal)
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = mw @ loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (p.x * inv, p.y * inv)
            elif ax >= ay:
                loop[uv_layer].uv = (p.y * inv, p.z * inv)
            else:
                loop[uv_layer].uv = (p.x * inv, p.z * inv)
    bm.to_mesh(me)
    bm.free()
    me.update()


def _apply_cyl_uv(obj: bpy.types.Object, cx: float, cy: float, z0: float, u_scale: float = 1.0, v_scale: float = 1.0) -> None:
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    mw = obj.matrix_world
    for f in bm.faces:
        # Compute unwrapped angle around cylinder per face to avoid 0/2pi seam streak
        angs = []
        pts = []
        for loop in f.loops:
            p = mw @ loop.vert.co
            pts.append(p)
            angs.append(math.atan2(p.y - cy, p.x - cx))
        ref_a = angs[0]
        for loop, p, a in zip(f.loops, pts, angs):
            da = a - ref_a
            while da > math.pi:
                da -= 2.0 * math.pi
            while da < -math.pi:
                da += 2.0 * math.pi
            u = ((ref_a + da) / (2.0 * math.pi) + 0.5) * u_scale
            v = (p.z - z0) * v_scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(me)
    bm.free()
    me.update()


def _apply_strip_uv_from_grid(me: bpy.types.Mesh, n_pts: int, prof_len: int, cum_s: Sequence[float], perim_u: Sequence[float], tile_m: float = 0.14) -> None:
    """Assign continuous arc-length UVs along a lofted strap/tube strip mesh."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.verify()
    inv = 1.0 / max(1e-4, tile_m)
    # Build lookup by vertex index -> (ring_idx, prof_idx)
    n_grid = n_pts * prof_len
    for f in bm.faces:
        vs = [l.vert.index for l in f.loops]
        if all(vi < n_grid for vi in vs):
            # Check wrap around profile
            ps = [vi % prof_len for vi in vs]
            has_wrap = (max(ps) - min(ps)) > prof_len // 2
            for loop in f.loops:
                vi = loop.vert.index
                ri = vi // prof_len
                pi = vi % prof_len
                u = perim_u[pi] * inv
                if has_wrap and pi == 0:
                    u = (perim_u[-1] + (perim_u[1] - perim_u[0])) * inv
                v = cum_s[ri] * inv
                loop[uv_layer].uv = (u, v)
        else:
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.x * inv, co.y * inv)
    bm.to_mesh(me)
    bm.free()
    me.update()


def _mirror_object_lr(src: bpy.types.Object, new_name: str, col: bpy.types.Collection) -> bpy.types.Object:
    """Exact 0.000 mm L (+X) -> R (-X) mirror with reversed face winding so normals stay outward."""
    bm = bmesh.new()
    bm.from_mesh(src.data)
    mw = src.matrix_world
    bmesh.ops.transform(bm, matrix=mw, verts=bm.verts)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(new_name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(new_name, mesh)
    obj.matrix_world = Matrix.Identity(4)
    col.objects.link(obj)
    for m in src.data.materials:
        obj.data.materials.append(m)
    return obj


def _finalize_obj(obj: bpy.types.Object, angle_deg: float = 38.0) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.data.name = obj.name
    # Remove any loose verts / degenerate faces / recalc normals
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    zero_f = [f for f in bm.faces if f.calc_area() < 1e-10]
    if zero_f:
        bmesh.ops.delete(bm, geom=zero_f, context="FACES")
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.poke(bm, faces=ngons)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    # Smooth shading (all modern curved + beveled parts)
    for p in obj.data.polygons:
        p.use_smooth = True
    cu.apply_smooth_by_angle(obj, angle_deg=angle_deg)


# ---------------------------------------------------------------------------
# Read-only Context Loading & BVH Builders
# ---------------------------------------------------------------------------

def _load_collection_objs(blend_path: Path, prefixes: tuple[str, ...], col: bpy.types.Collection) -> list[bpy.types.Object]:
    loaded = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if n.startswith(prefixes)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        col.objects.link(o)
        loaded.append(o)
    return loaded


def _build_strap_with_uv(
    name: str,
    pts: Sequence[Vector],
    nrms: Sequence[Vector],
    width: float,
    thickness: float,
    col: bpy.types.Collection,
    tile_m: float = 0.14,
    chamfer_frac: float = 0.28,
    crown_bow: float = 0.0,
) -> bpy.types.Object:
    """Create a solid beveled quad webbing strap with arc-length UVs (zero twist)."""
    hw, ht = width * 0.5, thickness * 0.5
    ch = min(hw, ht) * chamfer_frac
    prof_2d = [
        (-hw + ch, -ht),
        (0.0, -ht),
        (hw - ch, -ht),
        (hw, -ht + ch),
        (hw, ht - ch),
        (hw - ch, ht + crown_bow),
        (0.0, ht + crown_bow * 1.35),
        (-hw + ch, ht + crown_bow),
        (-hw, ht - ch),
        (-hw, -ht + ch),
    ]
    perim_u = [0.0]
    for a, b in zip(prof_2d[:-1], prof_2d[1:]):
        perim_u.append(perim_u[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    cum_s = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum_s.append(cum_s[-1] + (b - a).length)

    rings: list[list[Vector]] = []
    n_len = len(pts)
    prev_side: Vector | None = None
    for i, (p, n) in enumerate(zip(pts, nrms)):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n_len - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        nn = n.normalized()
        side = t.cross(nn)
        if side.length < 1e-6:
            side = prev_side.copy() if prev_side is not None else Vector((1.0, 0.0, 0.0))
        else:
            side.normalize()
        if prev_side is not None and side.dot(prev_side) < 0.0:
            side = -side
        prev_side = side.copy()
        n_orth = side.cross(t).normalized()
        if n_orth.dot(nn) < 0.0:
            n_orth = -n_orth
        rings.append([p + side * u + n_orth * v for (u, v) in prof_2d])

    obj = cu.create_loft_mesh(name, rings, cap_start=True, cap_end=True, col=col)
    _apply_strip_uv_from_grid(obj.data, n_len, len(prof_2d), cum_s, perim_u, tile_m=tile_m)
    return obj


def _push_clear_of_bvh(
    obj: bpy.types.Object,
    bvh: BVHTree,
    min_clr: float = 0.0020,
    extra_push: float = 0.0005,
    max_iters: int = 3,
    up_z_cap: float | None = None,
) -> int:
    """Push any vertex closer than min_clr (or inside) strictly outward along BVH normal."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    total_nudged = 0
    for _ in range(max_iters):
        nudged = 0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _idx, _dist = bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            nn = nrm.normalized()
            signed = (wp - loc).dot(nn)
            if signed < min_clr:
                # Never push wildly inward; move strictly along outward normal
                delta = min_clr - signed + extra_push
                np_w = wp + nn * delta
                if up_z_cap is not None and np_w.z > up_z_cap:
                    np_w.z = up_z_cap
                v.co = mwi @ np_w
                nudged += 1
        total_nudged += nudged
        if nudged == 0:
            break
        obj.data.update()
    return total_nudged


def _ensure_5x5_clear_of_bvh(
    obj: bpy.types.Object,
    bvh: BVHTree,
    min_clr: float = 0.0012,
    passes: int = 3,
    up_z_cap: float | None = None,
) -> int:
    """Check 5x5 bilinear face interior points; nudge owning face verts outward on any hit < min_clr."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    total = 0
    ts = (0.1, 0.3, 0.5, 0.7, 0.9)
    for _ in range(passes):
        pushes: dict[int, tuple[Vector, float]] = {}
        me = obj.data
        verts = me.vertices
        for poly in me.polygons:
            vids = list(poly.vertices)
            if len(vids) < 3:
                continue
            p0 = mw @ verts[vids[0]].co
            p1 = mw @ verts[vids[1]].co
            p2 = mw @ verts[vids[2]].co
            p3 = mw @ verts[vids[3]].co if len(vids) == 4 else p2
            for u in ts:
                for w in ts:
                    sp = (
                        p0 * ((1 - u) * (1 - w))
                        + p1 * (u * (1 - w))
                        + p2 * (u * w)
                        + p3 * ((1 - u) * w)
                    )
                    loc, nrm, _idx, _dist = bvh.find_nearest(sp)
                    if loc is None or nrm is None:
                        continue
                    nn = nrm.normalized()
                    signed = (sp - loc).dot(nn)
                    if signed < min_clr:
                        need = min_clr - signed + 0.0005
                        for vi in vids:
                            prev = pushes.get(vi)
                            if prev is None or need > prev[1]:
                                pushes[vi] = (nn, need)
        if not pushes:
            break
        for vi, (nn, need) in pushes.items():
            wp = mw @ verts[vi].co + nn * need
            if up_z_cap is not None and wp.z > up_z_cap:
                wp.z = up_z_cap
            verts[vi].co = mwi @ wp
        me.update()
        total += len(pushes)
    return total


def _smooth_polyline(pts: Sequence[Vector], iters: int = 3, alpha: float = 0.45) -> list[Vector]:
    out = [p.copy() for p in pts]
    n = len(out)
    for _ in range(iters):
        nxt = [out[0].copy()]
        for i in range(1, n - 1):
            mid = (out[i - 1] + out[i + 1]) * 0.5
            nxt.append(out[i].lerp(mid, alpha))
        nxt.append(out[-1].copy())
        out = nxt
    return out


# ---------------------------------------------------------------------------
# Hard-Surface Buckle / Hardware Primitives (Solid Closed Manifold)
# ---------------------------------------------------------------------------

def _create_beveled_box_bm(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    bevel: float = 0.0012,
    segs: int = 2,
) -> None:
    mat = Matrix.Translation(center) @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    vset = set(verts)
    edges = [e for e in bm.edges if e.verts[0] in vset and e.verts[1] in vset]
    if bevel > 1e-5:
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=segs, affect="EDGES", clamp_overlap=True)


def _build_fastex_buckle(
    name: str,
    width: float,
    thickness: float,
    height: float,
    location: Vector,
    forward_nrm: Vector,
    up_dir: Vector,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
    dual_bridge: bool = False,
) -> bpy.types.Object:
    """Build a crisp solid-manifold beveled Fastex side-release / bridge buckle.
    Local axes: X = strap span width, Y = outward thickness (+Y outward), Z = strap height.
    """
    bm = bmesh.new()
    # Outer left & right webbing frame bars + top/bottom rails + twin side release prong ears
    hw = width * 0.5
    ht = thickness * 0.5
    hh = height * 0.5
    rail_h = height * 0.21
    # Top and bottom continuous frame rails
    for sz in (-1.0, 1.0):
        _create_beveled_box_bm(bm, (0.0, 0.0, sz * (hh - rail_h * 0.5)), (width * 0.96, thickness * 0.96, rail_h), bevel=min(rail_h, thickness) * 0.16, segs=1)
    # Recessed back plate linking both sides cleanly (solid manifold, offset strictly rearward!)
    _create_beveled_box_bm(bm, (0.0, -thickness * 0.36, 0.0), (width * 0.88, thickness * 0.28, height * 0.84), bevel=thickness * 0.06, segs=1)
    # Female outer housing sleeve (slightly thicker central band)
    if dual_bridge:
        for sx in (-1.0, 1.0):
            _create_beveled_box_bm(bm, (sx * (hw * 0.80), 0.0, 0.0), (width * 0.16, thickness * 0.98, height * 0.94), bevel=thickness * 0.10, segs=1)
            _create_beveled_box_bm(bm, (sx * (hw * 0.46), ht * 0.16, 0.0), (width * 0.14, thickness * 0.94, height * 0.56), bevel=thickness * 0.10, segs=1)
        _create_beveled_box_bm(bm, (0.0, ht * 0.12, 0.0), (width * 0.22, thickness * 1.06, height * 1.00), bevel=thickness * 0.12, segs=2)
    else:
        # Classic side-release sternum Fastex buckle (non-coplanar stepped planes for razor-clean AgX shading!)
        # Female left housing shell
        _create_beveled_box_bm(bm, (-hw * 0.26, ht * 0.20, 0.0), (width * 0.42, thickness * 0.92, height * 0.98), bevel=thickness * 0.14, segs=2)
        # Male right interlocking body
        _create_beveled_box_bm(bm, (hw * 0.36, ht * 0.08, 0.0), (width * 0.26, thickness * 0.78, height * 0.88), bevel=thickness * 0.12, segs=2)
        # Twin raised release prong ears peeking top/bottom (clearly recessed in Y from female lip!)
        for sz in (-1.0, 1.0):
            _create_beveled_box_bm(bm, (hw * 0.06, -ht * 0.02, sz * (hh * 0.86)), (width * 0.26, thickness * 0.72, height * 0.26), bevel=thickness * 0.09, segs=1)
        # End webbing keeper side bars
        for sx in (-1.0, 1.0):
            _create_beveled_box_bm(bm, (sx * (hw * 0.88), -ht * 0.04, 0.0), (width * 0.11, thickness * 0.76, height * 0.88), bevel=thickness * 0.08, segs=1)
        # Subtle recessed center thumb ridge proud on female front face
        _create_beveled_box_bm(bm, (-hw * 0.22, ht * 0.62, 0.0), (width * 0.12, thickness * 0.20, height * 0.68), bevel=thickness * 0.05, segs=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)

    # Build right-handed basis: Y_local -> forward_nrm, Z_local -> up_dir (orthogonalized), X_local -> Y x Z
    y_ax = forward_nrm.normalized()
    z_ax = (up_dir - y_ax * up_dir.dot(y_ax)).normalized()
    x_ax = y_ax.cross(z_ax).normalized()
    rot_m = Matrix((x_ax, y_ax, z_ax)).transposed().to_4x4()
    obj.matrix_world = Matrix.Translation(location) @ rot_m
    col.objects.link(obj)
    _assign_mat(obj, mat)
    _finalize_obj(obj, angle_deg=35.0)
    _apply_box_uv(obj, tile_m=0.07)
    return obj


def _build_ladderlock_buckle(
    name: str,
    width: float,
    thickness: float,
    height: float,
    location: Vector,
    forward_nrm: Vector,
    up_dir: Vector,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Crisp solid-manifold rectangular ladder-lock / tri-glide buckle (0 interior floating bars)."""
    bm = bmesh.new()
    hw = width * 0.5
    hh = height * 0.5
    bar_w = width * 0.18
    rail_h = height * 0.18
    # Top & bottom horizontal rails
    for sz in (-1.0, 1.0):
        _create_beveled_box_bm(bm, (0.0, 0.0, sz * (hh - rail_h * 0.5)), (width, thickness, rail_h), bevel=min(rail_h, thickness) * 0.18, segs=1)
    # Outer left/right vertical side bars + inner ladder grip bar
    for bx in (-hw + bar_w * 0.5, 0.0, hw - bar_w * 0.5):
        by = thickness * 0.12 if bx == 0.0 else 0.0
        _create_beveled_box_bm(bm, (bx, by, 0.0), (bar_w * (1.05 if bx == 0.0 else 1.0), thickness * 0.94, height * 0.96), bevel=min(bar_w, thickness) * 0.16, segs=1)
    # Subtle rear backing cross-rib (ensures sturdy visual depth against dark jacket)
    _create_beveled_box_bm(bm, (0.0, -thickness * 0.25, 0.0), (width * 0.88, thickness * 0.34, height * 0.78), bevel=thickness * 0.06, segs=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)

    y_ax = forward_nrm.normalized()
    z_ax = (up_dir - y_ax * up_dir.dot(y_ax)).normalized()
    x_ax = y_ax.cross(z_ax).normalized()
    rot_m = Matrix((x_ax, y_ax, z_ax)).transposed().to_4x4()
    obj.matrix_world = Matrix.Translation(location) @ rot_m
    col.objects.link(obj)
    _assign_mat(obj, mat)
    _finalize_obj(obj, angle_deg=35.0)
    _apply_box_uv(obj, tile_m=0.06)
    return obj


def _create_lathe_mesh(
    name: str,
    profile_rz: Sequence[tuple[float, float]],
    segs: int,
    center_xy: tuple[float, float],
    col: bpy.types.Collection,
    axis: str = "Z",
    rot_center: tuple[float, float, float] | None = None,
) -> bpy.types.Object:
    """Create a closed smooth quad revolution solid from (radius, axial_coord) profile."""
    bm = bmesh.new()
    rings = []
    cx, cy = center_xy
    for r, z in profile_rz:
        if r <= 1e-6:
            if axis == "Z":
                v = bm.verts.new((cx, cy, z))
            elif axis == "X":
                v = bm.verts.new((z, cy, cx))
            else:
                v = bm.verts.new((cx, z, cy))
            rings.append([v])
        else:
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                ca, sa = math.cos(a), math.sin(a)
                if axis == "Z":
                    ring.append(bm.verts.new((cx + r * ca, cy + r * sa, z)))
                elif axis == "X":
                    ring.append(bm.verts.new((z, cy + r * ca, cx + r * sa)))
                else:
                    ring.append(bm.verts.new((cx + r * ca, z, cy + r * sa)))
            rings.append(ring)

    for r0, r1 in zip(rings[:-1], rings[1:]):
        if len(r0) == 1 and len(r1) == segs:
            for k in range(segs):
                bm.faces.new((r0[0], r1[(k + 1) % segs], r1[k]))
        elif len(r0) == segs and len(r1) == 1:
            for k in range(segs):
                bm.faces.new((r0[k], r0[(k + 1) % segs], r1[0]))
        elif len(r0) == segs and len(r1) == segs:
            for k in range(segs):
                kn = (k + 1) % segs
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
    # Cap open ends if non-pole
    if len(rings[0]) == segs:
        bm.faces.new(list(reversed(rings[0])))
    if len(rings[-1]) == segs:
        bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if rot_center is not None:
        obj.location = rot_center
    col.objects.link(obj)
    return obj


def _create_knurled_cylinder(
    name: str,
    r_outer: float,
    r_inner: float,
    length: float,
    flutes: int,
    center: Vector,
    axis_vec: Vector,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a real 3D machined knurled handwheel/cap with beveled top/bottom rims."""
    bm = bmesh.new()
    segs = flutes * 2
    hl = length * 0.5
    chamf = min(length * 0.14, (r_outer - r_inner) * 1.4, 0.0014)
    z_slices = [
        (-hl, 0.80),
        (-hl + chamf, 1.0),
        (hl - chamf, 1.0),
        (hl, 0.80),
    ]
    rings = []
    for z, scale in z_slices:
        ring = []
        for k in range(segs):
            a = 2.0 * math.pi * k / segs
            rr = (r_outer if (k % 2 == 0) else r_inner) * scale
            ring.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        rings.append(ring)

    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(segs):
            kn = (k + 1) % segs
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
    # Pole caps for pure manifold triangles/quads (zero huge ngons!)
    c_bot = bm.verts.new((0.0, 0.0, -hl - 0.0004))
    c_top = bm.verts.new((0.0, 0.0, hl + 0.0004))
    for k in range(segs):
        kn = (k + 1) % segs
        bm.faces.new((c_bot, rings[0][kn], rings[0][k]))
        bm.faces.new((c_top, rings[-1][k], rings[-1][kn]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    quat = axis_vec.normalized().to_track_quat("Z", "X")
    obj.matrix_world = Matrix.Translation(center) @ quat.to_matrix().to_4x4()
    col.objects.link(obj)
    _assign_mat(obj, mat)
    _finalize_obj(obj, angle_deg=32.0)
    _apply_box_uv(obj, tile_m=0.05)
    return obj


# ---------------------------------------------------------------------------
# Component Builders
# ---------------------------------------------------------------------------

def _resolve_bvh_overlaps(
    obj: bpy.types.Object,
    ref_objs: Sequence[bpy.types.Object],
    step_mm: float = 1.2,
    max_iters: int = 8,
    up_z_cap: float | None = None,
    torso_center_y: float = -0.015,
) -> int:
    """Iteratively nudge only vertices of polygons overlapping ref_objs outward from torso centerline."""
    deps = bpy.context.evaluated_depsgraph_get()
    rbvhs = [(r, BVHTree.FromObject(r, deps)) for r in ref_objs]
    step = step_mm * 0.001
    total_nudged = 0
    for _ in range(max_iters):
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        obvh = BVHTree.FromObject(obj, deps)
        bad_verts: set[int] = set()
        me = obj.data
        for _r, rb in rbvhs:
            for pi, _ri in obvh.overlap(rb):
                if 0 <= pi < len(me.polygons):
                    bad_verts.update(me.polygons[pi].vertices)
        if not bad_verts:
            break
        mw = obj.matrix_world
        mwi = mw.inverted_safe()
        # Expand one ring of adjacent vertices for smooth non-pinched lift
        ring = set(bad_verts)
        for poly in me.polygons:
            if any(vi in bad_verts for vi in poly.vertices):
                ring.update(poly.vertices)
        for vi in ring:
            wp = mw @ me.vertices[vi].co
            # Outward vector from torso spine/shoulder core (keeps Z lift gentle & collar-safe!)
            if wp.z > 1.445:
                # Shoulder crest: gentle upward + radial-lateral away from neck/collar!
                out = Vector((math.copysign(0.35, wp.x) if abs(wp.x) > 0.02 else 0.0, wp.y * 0.4, 0.90)).normalized()
            else:
                out = Vector((wp.x, wp.y - torso_center_y, 0.12 if wp.z > 1.38 else 0.0))
                if out.length < 1e-5:
                    out = Vector((0.0, -1.0, 0.0))
                out.normalize()
            wt = step if vi in bad_verts else step * 0.55
            np_w = wp + out * wt
            if up_z_cap is not None and np_w.z > up_z_cap:
                np_w.z = up_z_cap
            me.vertices[vi].co = mwi @ np_w
        me.update()
        total_nudged += len(bad_verts)
    return total_nudged


def build_shoulder_harness(
    bvh_suit: BVHTree,
    bvh_body: BVHTree,
    bvh_hair: BVHTree,
    suit_ref_objs: Sequence[bpy.types.Object],
    body_ref_objs: Sequence[bpy.types.Object],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Build horn-free C-infinity padded olive shoulder straps, MOLLE spine/loops, and rear anchor loops."""
    created: list[bpy.types.Object] = []

    def x_curve_upper(u: float) -> float:
        # Shifted slightly outward (0.099 -> 0.104 -> 0.116) so inner pad edge completely clears MandarinCollar (max|x|=0.0741 m)!
        if u < 0.45:
            t = u / 0.45
            return 0.099 + 0.005 * math.sin(t * math.pi * 0.5)
        t = (u - 0.45) / 0.55
        s = t * t * (3.0 - 2.0 * t)
        return 0.104 * (1.0 - s) + 0.116 * s

    # Segment A: Horn-free C-infinity polar arc over the shoulder crest (rear dorsal -> front upper chest)
    pts_a, nrms_a, meta_a = cu.sample_polar_surface_envelope(
        bvh_suit,
        piv_y=0.0,
        piv_z=1.24,
        theta_start=1.07,
        theta_end=2.27,
        x_fn=x_curve_upper,
        n_samples=42,
        sigma_theta=0.16,
        clearance_m=0.0086,  # inner face ~suit + 4.6 mm, zero collar/jacket dips!
        x_band_half=0.021,
        max_z=1.4945,  # strictly below ceiling 1.50547 m even with pad half-thick + MOLLE!
    )

    # Segment B: Continuous curved front-outer-breast sweep wrapping around lateral ribcage to rear-side anchor
    seg_b_targets = [
        (1.362, 49.0),
        (1.345, 57.0),
        (1.326, 64.0),
        (1.307, 71.0),
        (1.288, 79.0),
        (1.270, 88.0),
        (1.252, 99.0),
        (1.236, 112.0),
    ]
    pts_b: list[Vector] = []
    nrms_b: list[Vector] = []
    for z, ang_deg in seg_b_targets:
        a = math.radians(ang_deg)
        orig = Vector((0.46 * math.sin(a), -0.025 - 0.46 * math.cos(a), z))
        in_dir = (Vector((0.0, -0.025, z)) - orig).normalized()
        hit, nrm, _idx, _dist = bvh_suit.ray_cast(orig, in_dir, 0.44)
        if hit is not None:
            nout = nrm.normalized()
            if nout.dot(-in_dir) < 0.0:
                nout = -nout
            pts_b.append(hit + nout * 0.0086)
            nrms_b.append(nout)
        else:
            loc, nrm, _idx, _dist = bvh_suit.find_nearest(Vector((0.128, -0.05, z)))
            nout = nrm.normalized() if nrm.length > 1e-5 else Vector((0.8, -0.6, 0.0))
            pts_b.append(loc + nout * 0.0086)
            nrms_b.append(nout)

    pts_all = pts_a + pts_b
    nrms_all = nrms_a + nrms_b
    j0 = max(2, len(pts_a) - 6)
    sub_p = _smooth_polyline(pts_all[j0:], iters=5, alpha=0.45)
    pts_all = pts_all[:j0] + sub_p
    sub_n = _smooth_polyline(nrms_all[j0:], iters=4, alpha=0.45)
    nrms_all = nrms_all[:j0] + [v.normalized() for v in sub_n]

    for i, p in enumerate(pts_all):
        loc, nrm, _idx, _dist = bvh_suit.find_nearest(p)
        if loc is not None and nrm is not None:
            nn = nrm.normalized()
            signed = (p - loc).dot(nn)
            if signed < 0.0082:
                p_new = p + nn * (0.0084 - signed)
                if p_new.z > 1.495:
                    p_new.z = 1.495
                pts_all[i] = p_new

    # Tapering strap width: wider padded shoulder cushion (52 mm) -> slightly trimmer lower flank (34 mm)
    n_tot = len(pts_all)
    # Build variable-width padded base mesh
    hw_list = []
    ht_list = []
    for i in range(n_tot):
        u = i / (n_tot - 1)
        if u < 0.68:
            hw = 0.0255  # 51 mm wide padded shoulder cushion
            ht = 0.0040  # 8.0 mm thick beveled pad
        else:
            t = (u - 0.68) / 0.32
            s = t * t * (3.0 - 2.0 * t)
            hw = 0.0255 * (1.0 - s) + 0.017 * s
            ht = 0.0040 * (1.0 - s) + 0.0030 * s
        hw_list.append(hw)
        ht_list.append(ht)

    def _build_var_strap(name: str, pts_s, nrms_s, hws, hts, bow=0.0009, tile_m=0.14):
        cum_s = [0.0]
        for a, b in zip(pts_s[:-1], pts_s[1:]):
            cum_s.append(cum_s[-1] + (b - a).length)
        rings = []
        prev_side = None
        for i, (p, n, hw, ht) in enumerate(zip(pts_s, nrms_s, hws, hts)):
            if i == 0:
                t = (pts_s[1] - pts_s[0]).normalized()
            elif i == len(pts_s) - 1:
                t = (pts_s[-1] - pts_s[-2]).normalized()
            else:
                t = (pts_s[i + 1] - pts_s[i - 1]).normalized()
            nn = n.normalized()
            side = t.cross(nn)
            if side.length < 1e-6:
                side = prev_side.copy() if prev_side else Vector((1.0, 0.0, 0.0))
            else:
                side.normalize()
            if prev_side is not None and side.dot(prev_side) < 0.0:
                side = -side
            prev_side = side.copy()
            n_orth = side.cross(t).normalized()
            if n_orth.dot(nn) < 0.0:
                n_orth = -n_orth
            ch = min(hw, ht) * 0.34
            prof = [
                (-hw + ch, -ht),
                (0.0, -ht),
                (hw - ch, -ht),
                (hw, -ht + ch),
                (hw, ht - ch),
                (hw - ch, ht + bow),
                (0.0, ht + bow * 1.4),
                (-hw + ch, ht + bow),
                (-hw, ht - ch),
                (-hw, -ht + ch),
            ]
            rings.append([p + side * u + n_orth * v for (u, v) in prof])
        perim_u = [0.0]
        for k in range(1, 10):
            perim_u.append(perim_u[-1] + 0.012)
        obj = cu.create_loft_mesh(name, rings, cap_start=True, cap_end=True, col=col)
        _apply_strip_uv_from_grid(obj.data, len(pts_s), 10, cum_s, perim_u, tile_m=tile_m)
        return obj

    pad_l = _build_var_strap("Elena_Harness_ShoulderPad_L", pts_all, nrms_all, hw_list, ht_list, bow=0.0010, tile_m=0.18)
    _assign_mat(pad_l, mats["olive_cordura"])
    _push_clear_of_bvh(pad_l, bvh_suit, min_clr=0.0028, up_z_cap=1.5000)
    _ensure_5x5_clear_of_bvh(pad_l, bvh_suit, min_clr=0.0022, up_z_cap=1.5000)
    _push_clear_of_bvh(pad_l, bvh_body, min_clr=0.0028, up_z_cap=1.5000)
    _resolve_bvh_overlaps(pad_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.2, max_iters=10, up_z_cap=1.5000)
    _finalize_obj(pad_l, angle_deg=42.0)

    # Centered raised olive webbing spine strip along the padded cushion (crop_front.png!)
    spine_pts = [p + n.normalized() * (ht + 0.0018) for p, n, ht in zip(pts_all, nrms_all, ht_list)]
    spine_hws = [min(hw * 0.62, 0.0155) for hw in hw_list]
    spine_hts = [0.0018] * len(pts_all)
    strap_l = _build_var_strap("Elena_Harness_ShoulderStrap_L", spine_pts, nrms_all, spine_hws, spine_hts, bow=0.0002, tile_m=0.11)
    _assign_mat(strap_l, mats["olive_trim"])
    _push_clear_of_bvh(strap_l, bvh_suit, min_clr=0.0045, up_z_cap=1.5025)
    _resolve_bvh_overlaps(strap_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.3, max_iters=10, up_z_cap=1.5025)
    _finalize_obj(strap_l, angle_deg=40.0)

    # Arched horizontal 1-inch PALS/MOLLE webbing bar-tacks seated across the front, crest, and rear of the strap
    molle_objs: list[bpy.types.Object] = []
    bar_indices = [3, 9, 16, 23, 30, 36, 43, 47]
    for bi in bar_indices:
        if bi < 1 or bi >= len(pts_all) - 1:
            continue
        p = pts_all[bi]
        if abs(p.z - STERNUM_Z) < 0.015 and p.y < 0.0:
            continue
        nn = nrms_all[bi].normalized()
        tang = (pts_all[bi + 1] - pts_all[bi - 1]).normalized()
        side = tang.cross(nn).normalized()
        hw = hw_list[bi] * 0.88
        base_out = p + nn * (ht_list[bi] + 0.0028)
        bar = cu.create_molle_strip(
            f"_tmp_molle_{bi}",
            base_out - side * hw,
            base_out + side * hw,
            nn,
            bar_count=2,
            strip_height=0.014,
            strip_thick=0.0034,
            arch_lift=0.0020,
            col=col,
        )
        _assign_mat(bar, mats["olive_trim"])
        molle_objs.append(bar)
    molle_l = cu.join_objects(molle_objs, "Elena_Harness_ShoulderMOLLE_L")
    _push_clear_of_bvh(molle_l, bvh_suit, min_clr=0.0045, up_z_cap=1.5042)
    _resolve_bvh_overlaps(molle_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.3, max_iters=10, up_z_cap=1.5042)
    _finalize_obj(molle_l, angle_deg=38.0)
    _apply_box_uv(molle_l, tile_m=0.09)

    # Rear top shoulder strap anchor loop (matte-black rectangular ring joining pad to dorsal plate wing)
    p_rear = pts_all[1]
    n_rear = nrms_all[1].normalized()
    t_rear = (pts_all[2] - pts_all[0]).normalized()
    anchor_l = _build_ladderlock_buckle(
        "Elena_Harness_ShoulderAnchorLoop_L",
        width=0.044,
        thickness=0.008,
        height=0.018,
        location=p_rear + n_rear * 0.004,
        forward_nrm=n_rear,
        up_dir=t_rear,
        col=col,
        mat=mats["buckle_black"],
    )

    # Exact 0.000 mm L (+X) -> R (-X) mirror with reversed winding!
    pad_r = _mirror_object_lr(pad_l, "Elena_Harness_ShoulderPad_R", col)
    strap_r = _mirror_object_lr(strap_l, "Elena_Harness_ShoulderStrap_R", col)
    molle_r = _mirror_object_lr(molle_l, "Elena_Harness_ShoulderMOLLE_R", col)
    anchor_r = _mirror_object_lr(anchor_l, "Elena_Harness_ShoulderAnchorLoop_R", col)
    for o in (pad_r, strap_r, molle_r, anchor_r):
        _finalize_obj(o, angle_deg=40.0)

    created.extend([pad_l, pad_r, strap_l, strap_r, molle_l, molle_r, anchor_l, anchor_r])

    # Find exact front shoulder strap coordinates at Z = STERNUM_Z for sternum keepers & strap attachment
    best_st_i = min(range(len(pts_all)), key=lambda i: abs(pts_all[i].z - STERNUM_Z) + (10.0 if pts_all[i].y > -0.02 else 0.0))
    st_pt_l = pts_all[best_st_i].copy()
    st_nrm_l = nrms_all[best_st_i].normalized()
    st_ht_l = ht_list[best_st_i]

    # Compute actual max_z of all shoulder parts
    max_z = max(
        (o.matrix_world @ v.co).z
        for o in created
        for v in o.data.vertices
    )
    meta = {
        "shoulder_polar_meta": meta_a,
        "shoulder_strap_max_z_m": round(max_z, 5),
        "ceiling_z_m": round(STRAP_MAX_Z_CEILING, 5),
        "sternum_anchor_left_m": [round(v, 5) for v in st_pt_l],
        "sternum_anchor_nrm_left": [round(v, 5) for v in st_nrm_l],
        "sternum_pad_half_thick_m": round(st_ht_l, 5),
        "lower_end_left_m": [round(v, 5) for v in pts_all[-1]],
        "rear_start_left_m": [round(v, 5) for v in pts_all[0]],
    }
    return created, meta


def build_sternum_strap(
    bvh_suit: BVHTree,
    bvh_pads: BVHTree,
    shoulder_meta: dict,
    suit_ref_objs: Sequence[bpy.types.Object],
    body_ref_objs: Sequence[bpy.types.Object],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """Build single horizontal sternum strap at Z=1.380 with center Fastex buckle + side keeper buckles."""
    created: list[bpy.types.Object] = []
    st_l = Vector(shoulder_meta["sternum_anchor_left_m"])
    x_span = st_l.x

    n_pts = 33
    pts: list[Vector] = []
    nrms: list[Vector] = []
    for i in range(n_pts):
        x = -x_span + (2.0 * x_span) * (i / (n_pts - 1))
        hit_s, nrm_s, _idx, _d = bvh_suit.ray_cast(Vector((x, -0.45, STERNUM_Z)), Vector((0.0, 1.0, 0.0)), 0.45)
        hit_p, nrm_p, _idx, _d = bvh_pads.ray_cast(Vector((x, -0.45, STERNUM_Z)), Vector((0.0, 1.0, 0.0)), 0.45)
        chosen_h = hit_s
        chosen_n = nrm_s
        if hit_p is not None and (chosen_h is None or hit_p.y < chosen_h.y):
            chosen_h = hit_p
            chosen_n = nrm_p
        if chosen_h is None:
            loc, nrm, _idx, _d = bvh_suit.find_nearest(Vector((x, -0.11, STERNUM_Z)))
            chosen_h, chosen_n = loc, nrm
        nout = chosen_n.normalized()
        if nout.y > 0.0:
            nout = -nout
        nout_h = Vector((nout.x * 0.72, nout.y, 0.0)).normalized()
        # Extra slight chest lift ensures clean clearance proud of FrontZip_Teeth & Tape!
        pts.append(Vector((x, chosen_h.y, STERNUM_Z)) + nout_h * 0.0062)
        nrms.append(nout_h)

    pts = _smooth_polyline(pts, iters=3, alpha=0.4)
    # Keep sternum strap razor-horizontal matching refs/front.jpg!
    pts = [Vector((p.x, p.y, STERNUM_Z)) for p in pts]
    strap = _build_strap_with_uv(
        "Elena_Harness_SternumStrap",
        pts,
        nrms,
        width=0.020,
        thickness=0.0044,
        col=col,
        tile_m=0.10,
        crown_bow=0.0003,
    )
    _assign_mat(strap, mats["olive_trim"])
    _push_clear_of_bvh(strap, bvh_suit, min_clr=0.0032)
    _resolve_bvh_overlaps(strap, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.2, max_iters=10)
    _finalize_obj(strap, angle_deg=38.0)
    created.append(strap)

    # Dead-center matte-black Fastex side-release buckle at X = 0, Z = STERNUM_Z (strictly clear of FrontZip_Teeth!)
    mid_pt = pts[n_pts // 2]
    mid_nrm = Vector((0.0, -1.0, 0.0))
    buckle = _build_fastex_buckle(
        "Elena_Harness_SternumBuckle",
        width=0.046,
        thickness=0.0115,
        height=0.027,
        location=mid_pt + mid_nrm * 0.0066,
        forward_nrm=mid_nrm,
        up_dir=Vector((0.0, 0.0, 1.0)),
        col=col,
        mat=mats["buckle_black"],
        dual_bridge=False,
    )
    _resolve_bvh_overlaps(buckle, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.0, max_iters=8)
    _finalize_obj(buckle, angle_deg=35.0)
    created.append(buckle)

    # Side ladder-lock keepers where sternum strap anchors to shoulder pads (+X Left & -X Right)
    k_pt_l = pts[-1]
    k_nrm_l = nrms[-1]
    keeper_l = _build_ladderlock_buckle(
        "Elena_Harness_SternumKeeper_L",
        width=0.022,
        thickness=0.0095,
        height=0.028,
        location=k_pt_l + k_nrm_l * 0.0032,
        forward_nrm=k_nrm_l,
        up_dir=Vector((0.0, 0.0, 1.0)),
        col=col,
        mat=mats["buckle_black"],
    )
    _resolve_bvh_overlaps(keeper_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.0, max_iters=8)
    _finalize_obj(keeper_l, angle_deg=35.0)
    keeper_r = _mirror_object_lr(keeper_l, "Elena_Harness_SternumKeeper_R", col)
    _finalize_obj(keeper_r, angle_deg=35.0)
    created.extend([keeper_l, keeper_r])
    return created


def build_lateral_underarm_straps(
    bvh_suit: BVHTree,
    bvh_pads: BVHTree,
    suit_ref_objs: Sequence[bpy.types.Object],
    body_ref_objs: Sequence[bpy.types.Object],
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """Build twin parallel horizontal lateral underarm retention straps + 4 matte-black ladder-lock buckles."""
    created: list[bpy.types.Object] = []
    # Front ends tucked cleanly INTO/BEHIND descending shoulder pads (82 deg upper, 96 deg lower — ZERO protruding front stubs!)
    configs = [
        ("Upper", SIDE_UPPER_Z, 0.021, 82.0, 152.0),
        ("Lower", SIDE_LOWER_Z, 0.021, 96.0, 150.0),
    ]
    for label, z_lvl, width, ang_front_deg, ang_back_deg in configs:
        n_pts = 36
        pts: list[Vector] = []
        nrms: list[Vector] = []
        for i in range(n_pts):
            t = i / (n_pts - 1)
            a = math.radians(ang_front_deg + (ang_back_deg - ang_front_deg) * t)
            cy = -0.020
            orig = Vector((0.46 * math.sin(a), cy - 0.46 * math.cos(a), z_lvl))
            in_dir = (Vector((0.0, cy, z_lvl)) - orig).normalized()
            hit_s, nrm_s, _idx, _d = bvh_suit.ray_cast(orig, in_dir, 0.44)
            if hit_s is None:
                hit_s, nrm_s, _idx, _d = bvh_suit.find_nearest(Vector((0.12, 0.0, z_lvl)))
            nout = nrm_s.normalized()
            if nout.dot(-in_dir) < 0.0:
                nout = -nout
            nout_h = Vector((nout.x, nout.y, 0.0)).normalized()
            clr = 0.0068
            if t < 0.30:
                clr = 0.0082 - (t / 0.30) * 0.0014
            pts.append(Vector((hit_s.x, hit_s.y, z_lvl)) + nout_h * clr)
            nrms.append(nout_h)

        pts = _smooth_polyline(pts, iters=4, alpha=0.45)
        strap_l = _build_strap_with_uv(
            f"Elena_Harness_SideStrap{label}_L",
            pts,
            nrms,
            width=width,
            thickness=0.0044,
            col=col,
            tile_m=0.10,
            crown_bow=0.0002,
        )
        _assign_mat(strap_l, mats["olive_trim"])
        _push_clear_of_bvh(strap_l, bvh_suit, min_clr=0.0032)
        _ensure_5x5_clear_of_bvh(strap_l, bvh_suit, min_clr=0.0024)
        _resolve_bvh_overlaps(strap_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.2, max_iters=10)
        _finalize_obj(strap_l, angle_deg=38.0)

        # Mount ladder-lock strictly outboard of DorsalPlate edge (never tucked inside dorsal border!)
        min_bx = _dorsal_half_width(z_lvl) + 0.012
        cand = [i for i, p in enumerate(pts) if abs(p.x) >= min_bx]
        if cand:
            bi = max(cand, key=lambda i: pts[i].y)
            # Pull slightly back along curve if strictly at front edge so buckle sits posterolaterally like refs/back.jpg
            bi = max(cand[0], min(bi, len(pts) - 2))
        else:
            bi = int(n_pts * 0.35)
        b_pt = pts[bi]
        b_nrm = nrms[bi]
        buckle_l = _build_ladderlock_buckle(
            f"Elena_Harness_SideBuckle{label}_L",
            width=0.022,
            thickness=0.0095,
            height=width + 0.007,
            location=b_pt + b_nrm * 0.0046,
            forward_nrm=b_nrm,
            up_dir=Vector((0.0, 0.0, 1.0)),
            col=col,
            mat=mats["buckle_black"],
        )
        _resolve_bvh_overlaps(buckle_l, list(suit_ref_objs) + list(body_ref_objs), step_mm=1.0, max_iters=8)
        _finalize_obj(buckle_l, angle_deg=35.0)

        strap_r = _mirror_object_lr(strap_l, f"Elena_Harness_SideStrap{label}_R", col)
        buckle_r = _mirror_object_lr(buckle_l, f"Elena_Harness_SideBuckle{label}_R", col)
        _finalize_obj(strap_r, angle_deg=38.0)
        _finalize_obj(buckle_r, angle_deg=35.0)
        created.extend([strap_l, strap_r, buckle_l, buckle_r])
    return created


def _dorsal_half_width(z: float) -> float:
    """Shield silhouette half-width matching refs/back.jpg (wider upper wings, gently tapered base)."""
    t = max(0.0, min(1.0, (z - DORSAL_Z_BOT) / (DORSAL_Z_TOP - DORSAL_Z_BOT)))
    base = 0.098 + 0.020 * math.sin(min(1.0, t * 1.15) * math.pi * 0.5)
    # Rounded bottom corners
    if z < DORSAL_Z_BOT + 0.028:
        dt = (DORSAL_Z_BOT + 0.028 - z) / 0.028
        base -= 0.024 * (1.0 - math.sqrt(max(0.0, 1.0 - dt * dt)))
    return base


def _dorsal_top_z(x_abs: float) -> float:
    """Slight center dip at X=0 (clears ponytail) + flared upper shoulder wings around |x|=0.095."""
    if x_abs < 0.055:
        return 1.430
    t = min(1.0, (x_abs - 0.055) / 0.045)
    s = t * t * (3.0 - 2.0 * t)
    return 1.430 + 0.022 * s


def build_dorsal_baseplate_and_cradle(
    bvh_suit: BVHTree,
    bvh_body: BVHTree,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], Callable[[float, float], float]]:
    """Build contoured padded olive-drab dorsal baseplate, binding welt, and dual-canister cradle."""
    created: list[bpy.types.Object] = []

    def back_suit_y(x: float, z: float) -> float:
        hit, _nrm, _idx, _d = bvh_suit.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
        if hit is not None:
            return hit.y
        loc, _nrm, _idx, _d = bvh_suit.find_nearest(Vector((x, 0.07, z)))
        return loc.y if loc is not None else 0.072

    # Build grid-lofted closed padded dorsal plate (nx=21 across X, nz=19 across Z)
    nx, nz = 21, 19
    us = [-1.0 + 2.0 * (i / (nx - 1)) for i in range(nx)]
    vs = [j / (nz - 1) for j in range(nz)]

    # Sample & lightly smooth back surface Y
    raw_y = [[0.0] * nx for _ in range(nz)]
    grid_x = [[0.0] * nx for _ in range(nz)]
    grid_z = [[0.0] * nx for _ in range(nz)]
    for j, v in enumerate(vs):
        z_base = DORSAL_Z_BOT + (DORSAL_Z_TOP - DORSAL_Z_BOT) * v
        hw = _dorsal_half_width(z_base)
        for i, u in enumerate(us):
            x = u * hw
            z_top = _dorsal_top_z(abs(x))
            z = DORSAL_Z_BOT + (z_top - DORSAL_Z_BOT) * v
            grid_x[j][i] = x
            grid_z[j][i] = z
            raw_y[j][i] = back_suit_y(x, z)

    # Guarantee smooth inner wall strictly >= +2.8 mm behind actual suit surface
    sm_y = [[raw_y[j][i] for i in range(nx)] for j in range(nz)]
    for _ in range(3):
        nxt = [[sm_y[j][i] for i in range(nx)] for j in range(nz)]
        for j in range(1, nz - 1):
            for i in range(1, nx - 1):
                avg = 0.25 * (sm_y[j - 1][i] + sm_y[j + 1][i] + sm_y[j][i - 1] + sm_y[j][i + 1])
                nxt[j][i] = max(raw_y[j][i], sm_y[j][i] * 0.5 + avg * 0.5)
        sm_y = nxt

    def outer_plate_y(x: float, z: float) -> float:
        by = back_suit_y(x, z)
        return max(by + 0.017, 0.072)

    bm = bmesh.new()
    v_in = [[None] * nx for _ in range(nz)]
    v_out = [[None] * nx for _ in range(nz)]
    for j in range(nz):
        for i in range(nx):
            x = grid_x[j][i]
            z = grid_z[j][i]
            u_norm = abs(us[i])
            v_norm = vs[j]
            # Slight pillowed quilt bevel near edges + subtle vertical EVA air channels
            edge_fade = min(1.0, (1.0 - u_norm) * 5.0, min(v_norm, 1.0 - v_norm) * 7.0)
            quilt = 0.0022 * math.cos(x * 78.0) * edge_fade
            thick = 0.009 + 0.0065 * math.sqrt(max(0.0, edge_fade)) + quilt
            yi = max(raw_y[j][i] + 0.0026, sm_y[j][i] + 0.0026)
            yo = yi + thick
            v_in[j][i] = bm.verts.new((x, yi, z))
            v_out[j][i] = bm.verts.new((x, yo, z))

    for j in range(nz - 1):
        for i in range(nx - 1):
            bm.faces.new((v_out[j][i], v_out[j][i + 1], v_out[j + 1][i + 1], v_out[j + 1][i]))
            bm.faces.new((v_in[j][i], v_in[j + 1][i], v_in[j + 1][i + 1], v_in[j][i + 1]))
    # Side walls connecting perimeter
    for i in range(nx - 1):
        bm.faces.new((v_in[0][i], v_in[0][i + 1], v_out[0][i + 1], v_out[0][i]))
        bm.faces.new((v_out[-1][i], v_out[-1][i + 1], v_in[-1][i + 1], v_in[-1][i]))
    for j in range(nz - 1):
        bm.faces.new((v_out[j][0], v_out[j + 1][0], v_in[j + 1][0], v_in[j][0]))
        bm.faces.new((v_in[j][-1], v_in[j + 1][-1], v_out[j + 1][-1], v_out[j][-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_Harness_DorsalPlate")
    bm.to_mesh(mesh)
    bm.free()
    plate = bpy.data.objects.new("Elena_Harness_DorsalPlate", mesh)
    col.objects.link(plate)
    _assign_mat(plate, mats["olive_cordura"])
    _push_clear_of_bvh(plate, bvh_suit, min_clr=0.0022)
    _ensure_5x5_clear_of_bvh(plate, bvh_suit, min_clr=0.0018)
    _push_clear_of_bvh(plate, bvh_body, min_clr=0.0025)
    _finalize_obj(plate, angle_deg=42.0)
    _apply_box_uv(plate, tile_m=0.22)
    created.append(plate)

    # Perimeter rolled Cordura binding welt loop around the outer edge of DorsalPlate
    loop_pts: list[Vector] = []
    for i in range(nx):
        co = v_out[0][i].co if False else Vector((grid_x[0][i], sm_y[0][i] + 0.0095, grid_z[0][i]))
        loop_pts.append(co)
    for j in range(1, nz):
        loop_pts.append(Vector((grid_x[j][-1], sm_y[j][-1] + 0.0095, grid_z[j][-1])))
    for i in range(nx - 2, -1, -1):
        loop_pts.append(Vector((grid_x[-1][i], sm_y[-1][i] + 0.0095, grid_z[-1][i])))
    for j in range(nz - 2, 0, -1):
        loop_pts.append(Vector((grid_x[j][0], sm_y[j][0] + 0.0095, grid_z[j][0])))
    loop_pts.append(loop_pts[0].copy())
    # Re-ensure perimeter stays outside suit by querying plate BVH nearest or suit BVH
    welt = cu.create_tube_along_points("Elena_Harness_DorsalBorder", loop_pts, radius=0.0050, sides=10, closed_caps=True, col=col)
    _assign_mat(welt, mats["olive_trim"])
    _push_clear_of_bvh(welt, bvh_suit, min_clr=0.0022)
    _finalize_obj(welt, angle_deg=45.0)
    _apply_box_uv(welt, tile_m=0.14)
    created.append(welt)

    # Lateral PALS/MOLLE anchor strips peeking slightly outside canisters on dorsal plate flanks
    side_molle_objs = []
    for side in (-1.0, 1.0):
        for zi in (1.265, 1.319, 1.360, 1.400):
            hw = _dorsal_half_width(zi)
            x0 = side * (hw - 0.028)
            x1 = side * (hw - 0.002)
            ym = back_suit_y(x0, zi) + 0.0195
            bar = cu.create_molle_strip(
                f"_tmp_dm_{side}_{zi}",
                Vector((x0, ym, zi)),
                Vector((x1, back_suit_y(x1, zi) + 0.0195, zi)),
                Vector((side * 0.25, 1.0, 0.0)).normalized(),
                bar_count=1,
                strip_height=0.018,
                strip_thick=0.0040,
                arch_lift=0.0024,
                col=col,
            )
            _assign_mat(bar, mats["olive_trim"])
            side_molle_objs.append(bar)
    dmolle = cu.join_objects(side_molle_objs, "Elena_Harness_DorsalSideMolle")
    _finalize_obj(dmolle, angle_deg=38.0)
    _apply_box_uv(dmolle, tile_m=0.10)
    created.append(dmolle)

    # Twin horizontal contoured dual-canister cradle saddles (solid bridge between curved dorsal plate & straight vertical cylinders!)
    cradle_objs: list[bpy.types.Object] = []
    for cname, zc, hh in [
        ("Elena_Harness_CradleUpper", CAN_STRAP_HI_Z, 0.018),
        ("Elena_Harness_CradleLower", CAN_STRAP_LO_Z, 0.018),
    ]:
        # Sweep X from -0.098 to +0.098; front face embeds neatly inside dorsal plate, back face conforms strictly to cylinder front arcs!
        nc = 37
        bm_c = bmesh.new()
        v_fb, v_ft, v_bb, v_bt = [], [], [], []
        for i in range(nc):
            x = -0.098 + 0.196 * (i / (nc - 1))
            y_front = back_suit_y(x, zc) + 0.008  # embedded inside dorsal plate outer wall
            # Rear contour hugs twin vertical cylinders snugly (R=CAN_R + 0.0005, leaving recessed cradle saddle)
            y_rear = CAN_Y - CAN_R * 0.72  # ~0.119 m bridging center spine cleanly
            for cx in (-CAN_X, CAN_X):
                dx = abs(x - cx)
                if dx <= CAN_R:
                    yc = CAN_Y - math.sqrt(max(0.0, CAN_R * CAN_R - dx * dx)) - 0.0004
                    y_rear = min(y_rear, yc)
            # Keep minimum solid thickness
            y_rear = max(y_rear, y_front + 0.010)
            v_fb.append(bm_c.verts.new((x, y_front, zc - hh)))
            v_ft.append(bm_c.verts.new((x, y_front, zc + hh)))
            v_bb.append(bm_c.verts.new((x, y_rear, zc - hh)))
            v_bt.append(bm_c.verts.new((x, y_rear, zc + hh)))
        for i in range(nc - 1):
            bm_c.faces.new((v_bb[i], v_bb[i + 1], v_bt[i + 1], v_bt[i]))
            bm_c.faces.new((v_fb[i], v_ft[i], v_ft[i + 1], v_fb[i + 1]))
            bm_c.faces.new((v_bt[i], v_bt[i + 1], v_ft[i + 1], v_ft[i]))
            bm_c.faces.new((v_fb[i], v_fb[i + 1], v_bb[i + 1], v_bb[i]))
        bm_c.faces.new((v_fb[0], v_bb[0], v_bt[0], v_ft[0]))
        bm_c.faces.new((v_fb[-1], v_ft[-1], v_bt[-1], v_bb[-1]))
        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        me_c = bpy.data.meshes.new(cname)
        bm_c.to_mesh(me_c)
        bm_c.free()
        oc = bpy.data.objects.new(cname, me_c)
        col.objects.link(oc)
        _assign_mat(oc, mats["olive_trim"])
        _push_clear_of_bvh(oc, bvh_suit, min_clr=0.0040)
        _finalize_obj(oc, angle_deg=35.0)
        _apply_box_uv(oc, tile_m=0.14)
        cradle_objs.append(oc)

    # Central vertical spine riser connecting upper cradle, lower cradle, and lower hose bulkhead block
    bm_sp = bmesh.new()
    _create_beveled_box_bm(bm_sp, (0.0, 0.095, 1.318), (0.022, 0.036, 0.195), bevel=0.003, segs=1)
    # Lower horizontal bulkhead manifold housing block (Z=1.224..1.248, X=[-0.072,+0.072], Y=[0.068,0.088])
    _create_beveled_box_bm(bm_sp, (0.0, 0.078, 1.236), (0.132, 0.020, 0.028), bevel=0.003, segs=2)
    bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
    me_sp = bpy.data.meshes.new("Elena_Harness_CradleSpine")
    bm_sp.to_mesh(me_sp)
    bm_sp.free()
    osp = bpy.data.objects.new("Elena_Harness_CradleSpine", me_sp)
    col.objects.link(osp)
    _assign_mat(osp, mats["olive_trim"])
    _push_clear_of_bvh(osp, bvh_suit, min_clr=0.0040)
    _finalize_obj(osp, angle_deg=35.0)
    _apply_box_uv(osp, tile_m=0.14)
    created.extend(cradle_objs)
    created.append(osp)

    return created, outer_plate_y


def build_canisters_and_retention(
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """Build dual brushed-steel domed pressurized canisters, lower yellow hazard bands,
    weld seams, top bosses, twin olive retention straps, and twin midline Fastex/bridge buckles."""
    created: list[bpy.types.Object] = []

    for side_name, sx in (("L", 1.0), ("R", -1.0)):
        cx = sx * CAN_X
        cy = CAN_Y

        # Smooth hemispherical dome + cylinder barrel profile (20 rings per dome + 18 barrel rings, 64 segs)
        prof: list[tuple[float, float]] = []
        n_dome = 20
        for k in range(n_dome + 1):
            phi = -math.pi * 0.5 + (math.pi * 0.5) * (k / n_dome)
            r = max(0.0, CAN_R * math.cos(phi))
            z = CAN_Z_TAN_BOT + CAN_R * math.sin(phi)
            prof.append((r, z))
        n_bar = 18
        for k in range(1, n_bar):
            z = CAN_Z_TAN_BOT + (CAN_Z_TAN_TOP - CAN_Z_TAN_BOT) * (k / n_bar)
            prof.append((CAN_R, z))
        for k in range(n_dome + 1):
            phi = (math.pi * 0.5) * (k / n_dome)
            r = max(0.0, CAN_R * math.cos(phi))
            z = CAN_Z_TAN_TOP + CAN_R * math.sin(phi)
            prof.append((r, z))

        can = _create_lathe_mesh(f"Elena_Canister_{side_name}", prof, segs=64, center_xy=(cx, cy), col=col)
        _assign_mat(can, mats["canister_steel"])
        _finalize_obj(can, angle_deg=60.0)
        _apply_cyl_uv(can, cx, cy, CAN_Z_BOT, u_scale=1.0, v_scale=4.2)
        created.append(can)

        seam_objs = []
        for zs in (CAN_Z_TAN_BOT, CAN_Z_TAN_TOP):
            ring_p = [
                (CAN_R - 0.0002, zs - 0.0014),
                (CAN_R + 0.00045, zs - 0.0006),
                (CAN_R + 0.00045, zs + 0.0006),
                (CAN_R - 0.0002, zs + 0.0014),
            ]
            seam_objs.append(_create_lathe_mesh(f"_tmp_ws_{side_name}_{zs}", ring_p, segs=64, center_xy=(cx, cy), col=col))
        boss_p = [
            (0.0, CAN_Z_TOP - 0.004),
            (0.0115, CAN_Z_TOP - 0.004),
            (0.0115, CAN_Z_TOP + 0.0022),
            (0.0098, CAN_Z_TOP + 0.0040),
            (0.0072, CAN_Z_TOP + 0.0040),
            (0.0072, CAN_Z_TOP + 0.0032),
            (0.0, CAN_Z_TOP + 0.0032),
        ]
        seam_objs.append(_create_lathe_mesh(f"_tmp_boss_{side_name}", boss_p, segs=32, center_xy=(cx, cy), col=col))
        weld = cu.join_objects(seam_objs, f"Elena_Canister_TopBossSeam_{side_name}")
        _assign_mat(weld, mats["canister_steel"])
        _finalize_obj(weld, angle_deg=38.0)
        _apply_cyl_uv(weld, cx, cy, CAN_Z_BOT, u_scale=1.0, v_scale=4.2)
        created.append(weld)

        r_in = CAN_R - 0.0002
        r_out = CAN_R + 0.00065
        band_p = [
            (r_in, CAN_YELLOW_Z0),
            (r_out - 0.0002, CAN_YELLOW_Z0),
            (r_out, CAN_YELLOW_Z0 + 0.0006),
            (r_out, CAN_YELLOW_Z1 - 0.0006),
            (r_out - 0.0002, CAN_YELLOW_Z1),
            (r_in, CAN_YELLOW_Z1),
        ]
        band = _create_lathe_mesh(f"Elena_Canister_YellowBand_{side_name}", band_p, segs=64, center_xy=(cx, cy), col=col)
        _assign_mat(band, mats["canister_yellow"])
        _finalize_obj(band, angle_deg=48.0)
        # Map v strictly 0..1 across yellow band height so edge-chipping matches rims!
        _apply_cyl_uv(band, cx, cy, CAN_YELLOW_Z0, u_scale=2.0, v_scale=1.0 / (CAN_YELLOW_Z1 - CAN_YELLOW_Z0))
        created.append(band)

    # Twin horizontal olive retention straps wrapping smoothly around BOTH canisters + anchored into dorsal cradle + midline bridge buckles
    for label, zc in (("Upper", CAN_STRAP_HI_Z), ("Lower", CAN_STRAP_LO_Z)):
        r_strap = CAN_R + 0.0009 + CAN_STRAP_T * 0.5  # ~0.0460 m -> +0.9 mm clear of steel barrel!
        # Left (+X) continuous wrap from dorsal cradle side anchor -> outer wall -> back face -> midline buckle!
        pts_l: list[Vector] = []
        nrms_l: list[Vector] = []
        # Lead-in from dorsal plate/cradle outer tab (x=0.095, y=0.106) straight back to cylinder side tangent
        lead_pts = [
            (Vector((0.095, 0.106, zc)), Vector((1.0, 0.0, 0.0))),
            (Vector((0.0955, 0.120, zc)), Vector((1.0, 0.0, 0.0))),
            (Vector((CAN_X + r_strap, 0.136, zc)), Vector((1.0, 0.0, 0.0))),
        ]
        for p, n in lead_pts:
            pts_l.append(p)
            nrms_l.append(n)
        # Wrap around Left cylinder outer-back arc: angle 0 (+X) -> 90 (+Y back)
        n_arc = 16
        for k in range(n_arc + 1):
            a = (math.pi * 0.5) * (k / n_arc)
            ca, sa = math.cos(a), math.sin(a)
            pts_l.append(Vector((CAN_X + r_strap * ca, CAN_Y + r_strap * sa, zc)))
            nrms_l.append(Vector((ca, sa, 0.0)))
        # Span flat across the rear face from Left canister back crest (X=0.049) cleanly into midline bridge buckle (X=0.011)
        for xs in (0.036, 0.023, 0.011):
            pts_l.append(Vector((xs, CAN_Y + r_strap, zc)))
            nrms_l.append(Vector((0.0, 1.0, 0.0)))

        strap_l = _build_strap_with_uv(
            f"Elena_Canister_Strap{label}_L",
            pts_l,
            nrms_l,
            width=CAN_STRAP_H,
            thickness=CAN_STRAP_T,
            col=col,
            tile_m=0.10,
            crown_bow=0.0002,
        )
        _assign_mat(strap_l, mats["olive_trim"])
        _finalize_obj(strap_l, angle_deg=38.0)

        strap_r = _mirror_object_lr(strap_l, f"Elena_Canister_Strap{label}_R", col)
        _finalize_obj(strap_r, angle_deg=38.0)
        created.extend([strap_l, strap_r])

        # Midline matte-black rectangular Fastex/bridge buckle centered at X = 0 between cylinders!
        buckle = _build_fastex_buckle(
            f"Elena_Canister_BridgeBuckle_{label}",
            width=0.029,
            thickness=0.0145,
            height=CAN_STRAP_H + 0.007,
            location=Vector((0.0, CAN_Y + r_strap + 0.0012, zc)),
            forward_nrm=Vector((0.0, 1.0, 0.0)),
            up_dir=Vector((0.0, 0.0, 1.0)),
            col=col,
            mat=mats["buckle_black"],
            dual_bridge=True,
        )
        created.append(buckle)

    return created


def build_valves_and_hoses(
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """Build machined dark-steel T-valves, 3D knurled handwheels & bottom caps, inner DIN outlets,
    curved matte-black rubber pressure hoses, crimped hex ferrules, and dorsal bulkhead ports."""
    created: list[bpy.types.Object] = []

    for side_name, sx in (("L", 1.0), ("R", -1.0)):
        cx = sx * CAN_X
        cy = CAN_Y
        parts_steel: list[bpy.types.Object] = []

        # 1. Closed manifold neck boss + hex collar embedded 4 mm inside canister bottom dome pole!
        neck_p = [
            (0.0, CAN_Z_BOT + 0.006),
            (0.0138, CAN_Z_BOT + 0.006),
            (0.0138, CAN_Z_BOT - 0.003),
            (0.0110, CAN_Z_BOT - 0.005),
            (0.0110, VALVE_Z + 0.012),
            (0.0142, VALVE_Z + 0.011),
            (0.0142, VALVE_Z + 0.004),
            (0.0, VALVE_Z + 0.004),
        ]
        parts_steel.append(_create_lathe_mesh(f"_tmp_neck_{side_name}", neck_p, segs=12, center_xy=(cx, cy), col=col))

        # 2. Vertical T-valve core cylinder + bottom stem
        core_p = [
            (0.0, VALVE_Z + 0.010),
            (0.0115, VALVE_Z + 0.010),
            (0.0125, VALVE_Z + 0.006),
            (0.0125, VALVE_Z - 0.006),
            (0.0098, VALVE_Z - 0.009),
            (0.0098, VALVE_Z - 0.015),
            (0.0, VALVE_Z - 0.015),
        ]
        parts_steel.append(_create_lathe_mesh(f"_tmp_core_{side_name}", core_p, segs=24, center_xy=(cx, cy), col=col))

        # 3. Horizontal T-valve cross-bar along X (connects outer handwheel stem <-> inner DIN outlet!)
        x_inner_tip = cx - sx * 0.039  # at ±0.010 m (leaves crisp 20 mm center gap matching crop_back.png!)
        x_outer_stem = cx + sx * 0.025  # at ±0.074 m (handwheel mounts right outside!)
        xa, xb = min(x_inner_tip, x_outer_stem), max(x_inner_tip, x_outer_stem)
        cross_p = [
            (0.0, xa),
            (0.0076, xa),
            (0.0086, xa + 0.0015),
            (0.0086, xa + 0.008),
            (0.0070, xa + 0.009),
            (0.0070, xb - 0.009),
            (0.0092, xb - 0.008),
            (0.0092, xb - 0.002),
            (0.0068, xb),
            (0.0, xb),
        ]
        cross = _create_lathe_mesh(f"_tmp_cross_{side_name}", cross_p, segs=24, center_xy=(VALVE_Z, cy), axis="X", col=col)
        parts_steel.append(cross)

        # 4. Inner DIN outlet threaded ring cap (facing X = 0 midline)
        x_din = cx - sx * 0.036
        din_p = [
            (0.0, x_din - 0.0045),
            (0.0098, x_din - 0.0045),
            (0.0106, x_din - 0.0032),
            (0.0106, x_din + 0.0032),
            (0.0098, x_din + 0.0045),
            (0.0, x_din + 0.0045),
        ]
        parts_steel.append(_create_lathe_mesh(f"_tmp_din_{side_name}", din_p, segs=12, center_xy=(VALVE_Z, cy), axis="X", col=col))

        # 5. Front valve port fitting + crimped hex ferrule (hose origin!)
        ferrule_t = _create_lathe_mesh(
            f"_tmp_fer_t_{side_name}",
            [
                (0.0, cy - 0.006),
                (0.0084, cy - 0.006),
                (0.0084, cy - 0.013),
                (0.0072, cy - 0.015),
                (0.0072, cy - 0.022),
                (0.0, cy - 0.022),
            ],
            segs=8,
            center_xy=(cx, VALVE_Z),
            axis="Y",
            col=col,
        )
        parts_steel.append(ferrule_t)

        # 6. Lower dorsal plate bulkhead port collar + crimped ferrule (hose destination — flush embedded into CradleSpine!)
        bulk_y = 0.078
        bulk_z = 1.236
        ferrule_p = _create_lathe_mesh(
            f"_tmp_fer_p_{side_name}",
            [
                (0.0, bulk_y - 0.010),
                (0.0105, bulk_y - 0.010),
                (0.0105, bulk_y + 0.008),
                (0.0078, bulk_y + 0.010),
                (0.0078, bulk_y + 0.018),
                (0.0, bulk_y + 0.018),
            ],
            segs=8,
            center_xy=(cx, bulk_z),
            axis="Y",
            col=col,
        )
        parts_steel.append(ferrule_p)

        # Join machined dark-steel valve body + ferrules
        valve = cu.join_objects(parts_steel, f"Elena_ValveBody_{side_name}")
        _assign_mat(valve, mats["valve_steel"])
        _finalize_obj(valve, angle_deg=35.0)
        _apply_box_uv(valve, tile_m=0.06)
        created.append(valve)

        # 7. Real 3D Knurled bottom regulator cap/knob (Z = 1.190 -> 1.170 m!)
        bot_knob = _create_knurled_cylinder(
            f"Elena_ValveBottomKnob_{side_name}",
            r_outer=0.0112,
            r_inner=0.0099,
            length=0.019,
            flutes=20,
            center=Vector((cx, cy, VALVE_Z - 0.020)),
            axis_vec=Vector((0.0, 0.0, 1.0)),
            col=col,
            mat=mats["valve_steel"],
        )
        created.append(bot_knob)

        # 8. Real 3D Knurled outer side handwheel (facing ±X outward!)
        handwheel = _create_knurled_cylinder(
            f"Elena_ValveHandwheel_{side_name}",
            r_outer=0.0122,
            r_inner=0.0108,
            length=0.012,
            flutes=18,
            center=Vector((cx + sx * 0.030, cy, VALVE_Z)),
            axis_vec=Vector((sx, 0.0, 0.0)),
            col=col,
            mat=mats["valve_steel"],
        )
        created.append(handwheel)

        # 9. Curved matte-black rubber pressure supply hose (cubic Bezier, 24 segs, 16 sides, closed ends INSIDE ferrules!)
        p0 = Vector((cx, cy - 0.015, VALVE_Z))       # inside tank ferrule
        p1 = Vector((cx, cy - 0.044, VALVE_Z - 0.009))  # sweeps forward & down
        p2 = Vector((cx, bulk_y + 0.024, bulk_z - 0.028))  # curves gracefully upward
        p3 = Vector((cx, bulk_y + 0.010, bulk_z))     # enters inside dorsal bulkhead ferrule!
        hose_pts = []
        n_seg = 24
        for i in range(n_seg + 1):
            t = i / n_seg
            mt = 1.0 - t
            pt = p0 * (mt**3) + p1 * (3 * mt * mt * t) + p2 * (3 * mt * t * t) + p3 * (t**3)
            hose_pts.append(pt)
        hose = cu.create_tube_along_points(
            f"Elena_SupplyHose_{side_name}",
            hose_pts,
            radius=0.0052,
            sides=16,
            closed_caps=True,
            col=col,
        )
        _assign_mat(hose, mats["hose_rubber"])
        _finalize_obj(hose, angle_deg=45.0)
        _apply_box_uv(hose, tile_m=0.05)
        created.append(hose)

    return created


# ---------------------------------------------------------------------------
# Weight Assignment (Rigid Spine2 on hardware, ZERO arm/head/neck/upleg weight!)
# ---------------------------------------------------------------------------

def assign_spine_weights(objs: Sequence[bpy.types.Object]) -> None:
    """Bind canisters/valves/hoses/plate/straps/buckles strictly to Spine2 / Spine1 (0.0 arm/head/upleg)."""
    for o in objs:
        o.vertex_groups.clear()
        is_side_strap = "SideStrap" in o.name
        is_lower_plate = "DorsalPlate" in o.name or "DorsalBorder" in o.name
        g2 = o.vertex_groups.new(name="mixamorig:Spine2")
        g1 = o.vertex_groups.new(name="mixamorig:Spine1") if (is_side_strap or is_lower_plate) else None
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            if is_side_strap:
                # Subtle natural Spine1 share only on the lowest lateral flank wrap, keeping rear anchor locked near Spine2
                t_z = max(0.0, min(1.0, (1.300 - wp.z) / 0.080))
                t_y = max(0.0, min(1.0, (0.045 - wp.y) / 0.095))
                w1 = 0.25 * t_z * t_y
                w2 = 1.0 - w1
                if w1 > 1e-4 and g1 is not None:
                    g1.add([v.index], w1, "REPLACE")
                g2.add([v.index], w2, "REPLACE")
            elif is_lower_plate:
                # Dorsal plate stays overwhelmingly rigid Spine2 (max 0.12 Spine1 at very bottom hem)
                w1 = max(0.0, min(0.12, (1.235 - wp.z) / 0.035 * 0.12))
                w2 = 1.0 - w1
                if w1 > 1e-4 and g1 is not None:
                    g1.add([v.index], w1, "REPLACE")
                g2.add([v.index], w2, "REPLACE")
            else:
                g2.add([v.index], 1.0, "REPLACE")


# ---------------------------------------------------------------------------
# Self-QA Audits (BVH vert + 5x5 face samples, Ponytail 3D dist, World-X, Topology)
# ---------------------------------------------------------------------------

def _audit_bvh_vs_ref(objs: Sequence[bpy.types.Object], bvh_ref: BVHTree, label: str) -> dict:
    total_pen_v = 0
    total_pen_5 = 0
    min_v = 999.0
    min_5 = 999.0
    per_obj: dict[str, dict] = {}
    ts = (0.1, 0.3, 0.5, 0.7, 0.9)
    for o in objs:
        mw = o.matrix_world
        me = o.data
        verts = me.vertices
        pv = 0
        p5 = 0
        mv = 999.0
        m5 = 999.0
        for v in verts:
            wp = mw @ v.co
            loc, nrm, _i, _d = bvh_ref.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            if sd < mv:
                mv = sd
            if sd < 0.0:
                pv += 1
        for poly in me.polygons:
            vids = list(poly.vertices)
            if len(vids) < 3:
                continue
            p0 = mw @ verts[vids[0]].co
            p1 = mw @ verts[vids[1]].co
            p2 = mw @ verts[vids[2]].co
            p3 = mw @ verts[vids[3]].co if len(vids) == 4 else p2
            for u in ts:
                for w in ts:
                    sp = p0 * ((1 - u) * (1 - w)) + p1 * (u * (1 - w)) + p2 * (u * w) + p3 * ((1 - u) * w)
                    loc, nrm, _i, _d = bvh_ref.find_nearest(sp)
                    if loc is None or nrm is None:
                        continue
                    sd = (sp - loc).dot(nrm.normalized()) * 1000.0
                    if sd < m5:
                        m5 = sd
                    if sd < 0.0:
                        p5 += 1
        total_pen_v += pv
        total_pen_5 += p5
        min_v = min(min_v, mv)
        min_5 = min(min_5, m5)
        if pv > 0 or p5 > 0 or mv < 1.5:
            per_obj[o.name] = {
                "pen_verts": pv,
                "min_vert_clr_mm": round(mv, 3),
                "pen_5x5": p5,
                "min_5x5_clr_mm": round(m5, 3),
            }
    return {
        "ref": label,
        "total_pen_verts": total_pen_v,
        "total_pen_5x5": total_pen_5,
        "min_vert_clr_mm": round(min_v, 3),
        "min_5x5_clr_mm": round(min_5, 3),
        "flagged_objects": per_obj,
    }


def _min_euclid_dist_mm(objs_a: Sequence[bpy.types.Object], bvh_b: BVHTree) -> tuple[float, str, list[float]]:
    best = 999999.0
    best_name = ""
    best_pt = [0.0, 0.0, 0.0]
    for o in objs_a:
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            loc, _nrm, _i, dist = bvh_b.find_nearest(wp)
            if loc is not None and dist * 1000.0 < best:
                best = dist * 1000.0
                best_name = o.name
                best_pt = [round(c, 5) for c in wp]
    return round(best, 3), best_name, best_pt


def _audit_overlaps(objs: Sequence[bpy.types.Object], ref_objs: Sequence[bpy.types.Object], label: str) -> dict:
    deps = bpy.context.evaluated_depsgraph_get()
    rbvhs = [(r.name, BVHTree.FromObject(r, deps)) for r in ref_objs]
    pairs = []
    for o in objs:
        ob = BVHTree.FromObject(o, deps)
        for rn, rb in rbvhs:
            ov = ob.overlap(rb)
            if ov:
                pairs.append([o.name, rn, len(ov)])
    return {"ref": label, "overlap_pair_count": len(pairs), "pairs": pairs}


def _run_audits(
    objs: Sequence[bpy.types.Object],
    body_objs: Sequence[bpy.types.Object],
    hair_objs: Sequence[bpy.types.Object],
    suit_objs: Sequence[bpy.types.Object],
    bvh_body: BVHTree,
    bvh_hair: BVHTree,
    bvh_suit_shell: BVHTree,
    bvh_ponytail: BVHTree,
    shoulder_meta: dict,
) -> dict:
    # Topology + naming + scale
    mesh_stats = {}
    tot_v = tot_p = tot_q = tot_t = tot_ng = tot_nm = tot_za = tot_lv = 0
    bad_names = []
    scale_bad = []
    for o in objs:
        if o.data.name != o.name:
            bad_names.append(o.name)
        if any(abs(s - 1.0) > 1e-5 for s in o.scale):
            scale_bad.append(o.name)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
        lv = sum(1 for v in bm.verts if not v.link_faces)
        q = sum(1 for f in bm.faces if len(f.verts) == 4)
        tr = sum(1 for f in bm.faces if len(f.verts) == 3)
        ng = sum(1 for f in bm.faces if len(f.verts) > 4)
        tot_v += len(bm.verts)
        tot_p += len(bm.faces)
        tot_q += q
        tot_t += tr
        tot_ng += ng
        tot_nm += nm
        tot_za += za
        tot_lv += lv
        mesh_stats[o.name] = {
            "verts": len(bm.verts),
            "polys": len(bm.faces),
            "quads": q,
            "tris": tr,
            "ngons": ng,
            "nm": nm,
            "za": za,
            "lv": lv,
            "mat": o.data.materials[0].name if o.data.materials else None,
        }
        bm.free()

    forbidden = ("Arm", "ForeArm", "Hand", "Shoulder", "Neck", "Head", "UpLeg", "Leg", "Foot", "Toe")
    world_bad_lr = []
    forbidden_hits = []
    over_4 = 0
    bad_sum = 0
    for o in objs:
        mw = o.matrix_world
        vg_names = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            wp = mw @ v.co
            ws = [(vg_names[ge.group], ge.weight) for ge in v.groups if ge.weight > 1e-6]
            if len(ws) > 4:
                over_4 += 1
            s = sum(w for _, w in ws)
            if not (0.99 <= s <= 1.01):
                bad_sum += 1
            for gn, w in ws:
                if any(f in gn for f in forbidden) and w > 1e-4:
                    forbidden_hits.append((o.name, v.index, gn, round(w, 4)))
                if "Left" in gn and wp.x < -0.025 and w > 0.05:
                    world_bad_lr.append((o.name, v.index, gn, round(wp.x, 4)))
                if "Right" in gn and wp.x > 0.025 and w > 0.05:
                    world_bad_lr.append((o.name, v.index, gn, round(wp.x, 4)))

    mat_audit = {}
    mat_issues = []
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        if not m.name.startswith("Mat_Elena_"):
            continue
        bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            mat_issues.append(f"{m.name}: no BSDF")
            continue
        sh = float(bsdf.inputs["Sheen Weight"].default_value) if "Sheen Weight" in bsdf.inputs else 0.0
        cr = float(bsdf.inputs["Coat Roughness"].default_value) if "Coat Roughness" in bsdf.inputs else 1.0
        r_in = bsdf.inputs["Roughness"]
        r_val = "LINKED" if r_in.is_linked else float(r_in.default_value)
        met = float(bsdf.inputs["Metallic"].default_value)
        if sh > 0.0 or cr < 0.045 or (isinstance(r_val, float) and r_val < 0.045):
            mat_issues.append(f"{m.name}: sh={sh} cr={cr} r={r_val}")
        mat_audit[m.name] = {"metallic": round(met, 3), "roughness": r_val, "coat_roughness": round(cr, 3), "sheen_weight": round(sh, 3)}

    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and img.packed_file is None]

    # Exact triangle-to-triangle BVHTree.overlap() checks vs ALL 3 Wave 2A parts!
    ov_body = _audit_overlaps(objs, body_objs, "00_base_body")
    ov_hair = _audit_overlaps(objs, hair_objs, "01_head_face_ponytail")
    ov_suit = _audit_overlaps(objs, suit_objs, "02_cbrn_suit_jacket_pants")

    # Signed-distance vert + 5x5 face-sample clearances vs closed body, closed jacket shell, and ponytail core
    bvh_audit_body = _audit_bvh_vs_ref(objs, bvh_body, "00_base_body")
    bvh_audit_suit = _audit_bvh_vs_ref(objs, bvh_suit_shell, "02_cbrn_jacket_shell")

    dorsal_and_cans = [o for o in objs if ("Canister" in o.name or "Dorsal" in o.name)]
    pony_dist_mm, pony_closest_obj, pony_closest_pt = _min_euclid_dist_mm(dorsal_and_cans, bvh_ponytail)
    all_dist_pony_mm, all_closest_obj, all_closest_pt = _min_euclid_dist_mm(objs, bvh_ponytail)
    can_top_z = max((o.matrix_world @ v.co).z for o in objs if o.name.startswith("Elena_Canister_") for v in o.data.vertices)
    all_min_z = min((o.matrix_world @ v.co).z for o in objs for v in o.data.vertices)
    all_max_z = max((o.matrix_world @ v.co).z for o in objs for v in o.data.vertices)

    waist_belt_top_z = 1.090
    clearance_above_belt_mm = round((all_min_z - waist_belt_top_z) * 1000.0, 2)

    all_passed = (
        tot_nm == 0
        and tot_za == 0
        and tot_lv == 0
        and tot_ng == 0
        and not bad_names
        and not scale_bad
        and not world_bad_lr
        and not forbidden_hits
        and over_4 == 0
        and bad_sum == 0
        and not mat_issues
        and not unpacked
        and shoulder_meta["shoulder_strap_max_z_m"] <= STRAP_MAX_Z_CEILING
        and ov_body["overlap_pair_count"] == 0
        and ov_hair["overlap_pair_count"] == 0
        and ov_suit["overlap_pair_count"] == 0
        and bvh_audit_body["total_pen_verts"] == 0
        and bvh_audit_body["total_pen_5x5"] == 0
        and bvh_audit_suit["total_pen_verts"] == 0
        and bvh_audit_suit["total_pen_5x5"] == 0
    )

    return {
        "totals": {
            "objects": len(objs),
            "verts": tot_v,
            "polys": tot_p,
            "quads": tot_q,
            "tris": tot_t,
            "ngons": tot_ng,
            "non_manifold_edges": tot_nm,
            "zero_area_faces": tot_za,
            "loose_verts": tot_lv,
            "bad_data_names": bad_names,
            "scale_bad": scale_bad,
        },
        "bounds_m": {
            "min_z": round(all_min_z, 5),
            "max_z": round(all_max_z, 5),
            "canister_max_z_m": round(can_top_z, 5),
            "clearance_above_part05_belt_mm": clearance_above_belt_mm,
        },
        "ponytail_clearance": {
            "ponytail_min_z_m": PONYTAIL_MIN_Z_M,
            "ponytail_max_y_m": PONYTAIL_MAX_Y_M,
            "canister_vertical_clearance_mm": round((PONYTAIL_MIN_Z_M - can_top_z) * 1000.0, 2),
            "dorsal_canister_min_3d_euclid_dist_mm": pony_dist_mm,
            "closest_part": pony_closest_obj,
            "closest_pt_m": pony_closest_pt,
            "all_p04_min_3d_euclid_dist_mm": all_dist_pony_mm,
            "all_p04_closest_part": all_closest_obj,
            "all_p04_closest_pt_m": all_closest_pt,
        },
        "shoulder_strap_check": shoulder_meta,
        "weight_audit": {
            "world_bad_lr": world_bad_lr,
            "world_bad_lr_count": len(world_bad_lr),
            "forbidden_bone_hits": len(forbidden_hits),
            "forbidden_samples": forbidden_hits[:10],
            "over_4_weights_count": over_4,
            "bad_sum_count": bad_sum,
        },
        "materials_audit": mat_audit,
        "material_issues": mat_issues,
        "unpacked_images": unpacked,
        "exact_bvh_overlaps": {
            "vs_00_base_body": ov_body,
            "vs_01_head_face_ponytail": ov_hair,
            "vs_02_cbrn_suit_jacket_pants": ov_suit,
        },
        "clearances_bvh": {
            "vs_00_base_body": bvh_audit_body,
            "vs_02_cbrn_jacket_shell": bvh_audit_suit,
        },
        "mesh_stats": mesh_stats,
        "self_qa_all_passed": all_passed,
    }


def main() -> None:
    cu.reset_scene()
    col = cu.ensure_collection(COL_NAME)
    ref_col = cu.ensure_collection("_RefContext")

    body_objs = _load_collection_objs(BASE_BODY_BLEND, ("Elena_BaseBody",), ref_col)
    hair_objs = _load_collection_objs(
        HEAD_BLEND,
        ("Elena_Head", "Elena_HairScalpCap", "Elena_HairTie", "Elena_PonytailCore", "Elena_HairCards"),
        ref_col,
    )
    suit_objs = _load_collection_objs(
        SUIT_BLEND,
        (
            "Elena_CBRN_Jacket",
            "Elena_CBRN_MandarinCollar",
            "Elena_CBRN_FrontZip_Teeth",
            "Elena_CBRN_FrontZip_Tape",
            "Elena_CBRN_FrontZip_Pull",
            "Elena_CBRN_Yellow",
        ),
        ref_col,
    )
    bpy.context.view_layer.update()

    bvh_body = cu.build_bvh_from_objects(body_objs, evaluated=True)
    bvh_hair = cu.build_bvh_from_objects(hair_objs, evaluated=True)
    ponytail_objs = [o for o in hair_objs if "Ponytail" in o.name or "HairCards" in o.name or "HairTie" in o.name]
    bvh_ponytail = cu.build_bvh_from_objects(ponytail_objs, evaluated=True)
    bvh_suit = cu.build_bvh_from_objects(suit_objs, evaluated=True)
    jacket_only = [o for o in suit_objs if o.name == "Elena_CBRN_Jacket"]
    bvh_suit_shell = cu.build_bvh_from_objects(jacket_only, evaluated=True)

    mats = build_materials()

    shoulder_objs, shoulder_meta = build_shoulder_harness(bvh_suit, bvh_body, bvh_hair, suit_objs, body_objs, col, mats)
    pad_objs = [o for o in shoulder_objs if "ShoulderPad" in o.name]
    bvh_pads = cu.build_bvh_from_objects(pad_objs, evaluated=True)

    sternum_objs = build_sternum_strap(bvh_suit, bvh_pads, shoulder_meta, suit_objs, body_objs, col, mats)
    side_objs = build_lateral_underarm_straps(bvh_suit, bvh_pads, suit_objs, body_objs, col, mats)
    dorsal_objs, _outer_y_fn = build_dorsal_baseplate_and_cradle(bvh_suit, bvh_body, col, mats)
    can_objs = build_canisters_and_retention(col, mats)
    valve_objs = build_valves_and_hoses(col, mats)

    all_objs = shoulder_objs + sternum_objs + side_objs + dorsal_objs + can_objs + valve_objs
    # Update max shoulder strap Z post-resolution
    shoulder_meta["shoulder_strap_max_z_m"] = round(
        max((o.matrix_world @ v.co).z for o in shoulder_objs for v in o.data.vertices), 5
    )

    assign_spine_weights(all_objs)

    bpy.ops.file.pack_all()
    bpy.context.view_layer.update()
    audit = _run_audits(all_objs, body_objs, hair_objs, suit_objs, bvh_body, bvh_hair, bvh_suit_shell, bvh_ponytail, shoulder_meta)

    for o in list(ref_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(ref_col)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    meta = {
        "part": "04_harness_canisters",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "dimensions_m": {
            "canister_center_x": CAN_X,
            "canister_center_y": CAN_Y,
            "canister_radius": CAN_R,
            "canister_z_bot_pole": CAN_Z_BOT,
            "canister_z_top_pole": CAN_Z_TOP,
            "canister_yellow_band_z": [CAN_YELLOW_Z0, CAN_YELLOW_Z1],
            "canister_retention_strap_z": [CAN_STRAP_LO_Z, CAN_STRAP_HI_Z],
            "valve_axis_z": VALVE_Z,
            "sternum_strap_z": STERNUM_Z,
            "side_strap_z": [SIDE_LOWER_Z, SIDE_UPPER_Z],
            "dorsal_plate_z": [DORSAL_Z_BOT, DORSAL_Z_TOP],
            "waist_belt_included": False,
        },
        **audit,
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    # Save clean part .blend
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    print(f"\n[04_harness_canisters] Saved {OUT_BLEND}")
    print(f"  totals: {audit['totals']}")
    print(f"  bounds: {audit['bounds_m']}")
    print(f"  ponytail_clearance: {audit['ponytail_clearance']}")
    print(f"  shoulder_max_z: {audit['shoulder_strap_check']['shoulder_strap_max_z_m']} <= {STRAP_MAX_Z_CEILING:.5f}")
    print(f"  weight_audit: {audit['weight_audit']}")
    print(f"  material_issues: {audit['material_issues']}")
    print(f"  unpacked_images: {audit['unpacked_images']}")
    for k, v in audit["exact_bvh_overlaps"].items():
        print(f"  OVERLAP {k}: pairs={v['overlap_pair_count']} details={v['pairs']}")
    for k, v in audit["clearances_bvh"].items():
        print(f"  BVH {k}: pen_v={v['total_pen_verts']} pen_5x5={v['total_pen_5x5']} min_v={v['min_vert_clr_mm']}mm min_5={v['min_5x5_clr_mm']}mm flagged={v['flagged_objects']}")
    print(f"  SELF_QA_ALL_PASSED: {audit['self_qa_all_passed']}\n", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
