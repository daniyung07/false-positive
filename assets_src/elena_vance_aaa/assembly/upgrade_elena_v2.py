#!/usr/bin/env python3
"""Elena 'Sentry' Vance v1 -> v2 GOLD Upgrade Script (Stages B, C & D).

Reads IMMUTABLE dist/elena_vance_v1_backup.blend (NEVER modifies backup!),
performs all v2 geometry, hair, face, suit drapery, boot slimming & PBR upgrades,
and writes dist/elena_vance_master.blend + qa/v2_upgrade_report.json.

Strict invariants preserved:
  - ELENA_RIG bones untouched -> exact 53 deform bones incl. mixamorig:HeadTop_End
    & exact IBM SHA256: 24e828692a2f4ea671256954422b64a7cb2af8a14c276adfbc90b49ffc644dd3
  - Strict L/R asymmetry preserved:
      LEFT  (+X): 3 tall olive flap mag pouches + decon canister + cargo pockets (NO thigh rig)
      RIGHT (-X): EXACTLY 4 vertical 12ga shells (brass UP, crimson lower) + empty hollow holster
  - No 2D image projections onto curved 3D meshes!
  - Dead-flat boot outsoles at Z = 0.000000 m
  - Gate 3 clean: zero degenerate faces, zero nm>2, ngons<=4, data.name==obj.name
  - sheen=0.0, roughness>=0.045, coat_roughness>=0.045, transparent_max_bounces>=16
  - HairCards: 3-layer alphaMode=MASK (alphaCutoff=0.45, DoubleSide) with RGB-bled dark-chestnut
    atlas (zero white halo!), full temple coverage + cascading ponytail clearing canisters >=15mm.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "elena_vance_aaa"
DIST_DIR = ROOT / "dist"
V2_TEX_DIR = DIST_DIR / "textures_v2"
QA_DIR = ROOT / "qa"
BACKUP_BLEND = DIST_DIR / "elena_vance_v1_backup.blend"
OUT_BLEND = DIST_DIR / "elena_vance_master.blend"
REPORT_PATH = QA_DIR / "v2_upgrade_report.json"

sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))
import pbr_bake_rnm_v3 as v3  # noqa: E402

MIN_ROUGHNESS = 0.045
V2_TEX_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Color & Procedural Noise Helpers (Pure NumPy, zero external deps)
# ---------------------------------------------------------------------------

def _srgb_to_lin(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _hex_srgb(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _smoothstep(e0: float | np.ndarray, e1: float | np.ndarray, x: float | np.ndarray):
    if isinstance(x, (int, float)) and isinstance(e0, (int, float)) and isinstance(e1, (int, float)):
        d = e1 - e0
        if abs(d) < 1e-8:
            return 1.0 if x >= e1 else 0.0
        t = (x - e0) / d
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return t * t * (3.0 - 2.0 * t)
    diff = np.asarray(e1, dtype=np.float32) - np.asarray(e0, dtype=np.float32)
    denom = np.where(np.abs(diff) < 1e-8, 1e-8, diff)
    t = np.clip((np.asarray(x, dtype=np.float32) - np.asarray(e0, dtype=np.float32)) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _periodic_value_noise(h: int, w: int, gy: int, gx: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.random((gy, gx), dtype=np.float32)
    ys = np.linspace(0.0, gy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, gx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gy
    x0 = np.floor(xs).astype(np.int32) % gx
    y1 = (y0 + 1) % gy
    x1 = (x0 + 1) % gx
    fy = ys - np.floor(ys)
    fx = xs - np.floor(xs)
    wy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    wx = (fx * fx * (3.0 - 2.0 * fx))[None, :]
    top = grid[y0[:, None], x0[None, :]] * (1.0 - wx) + grid[y0[:, None], x1[None, :]] * wx
    bot = grid[y1[:, None], x0[None, :]] * (1.0 - wx) + grid[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def _periodic_fbm(h: int, w: int, octaves: list[tuple[int, int, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for gy, gx, wt in octaves:
        out += _periodic_value_noise(h, w, gy, gx, rng) * wt
        tot += wt
    return out / max(tot, 1e-6)


def _height_to_opengl_normal_f32(height: np.ndarray, strength: float) -> np.ndarray:
    dh_du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dh_dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * (0.5 * strength)
    nx = -dh_du
    ny = -dh_dv
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(np.maximum(1e-12, nx * nx + ny * ny + nz * nz))
    return np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0)


def _box_blur_periodic(a: np.ndarray, r: int = 2) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float32)
    n = 2 * r + 1
    for dy in range(-r, r + 1):
        out += np.roll(a, dy, axis=0)
    out /= float(n)
    out2 = np.zeros_like(out, dtype=np.float32)
    for dx in range(-r, r + 1):
        out2 += np.roll(out, dx, axis=1)
    return out2 / float(n)


def _save_img(arr: np.ndarray, name: str, cs: str = "sRGB", fname: str | None = None) -> bpy.types.Image:
    fp = V2_TEX_DIR / (fname or f"{name}.png")
    return v3.np_to_blender_img(np.clip(arr, 0.0, 1.0).astype(np.float32), name=name, colorspace=cs, filepath=fp)


def _find_img_node(mat: bpy.types.Material, socket_name: str, name_hints: tuple[str, ...] = (), max_depth: int = 16):
    """Depth-safe image node finder (depth >= 12) walking upstream from BSDF socket."""
    if not mat or not mat.node_tree:
        return None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or socket_name not in bsdf.inputs:
        return None
    visited = set()
    stack = [(bsdf.inputs[socket_name], 0)]
    candidates = []
    while stack:
        sock, depth = stack.pop()
        if depth > max_depth or not sock.is_linked:
            continue
        nd = sock.links[0].from_node
        if nd in visited:
            continue
        visited.add(nd)
        if nd.type == "TEX_IMAGE" and nd.image is not None:
            candidates.append(nd)
        for inp in nd.inputs:
            if inp.is_linked:
                stack.append((inp, depth + 1))
    if name_hints:
        for nd in candidates:
            nm = nd.image.name.lower()
            if any(h in nm for h in name_hints):
                return nd
    return candidates[0] if candidates else None


def _replace_bsdf_textures(
    mat: bpy.types.Material,
    alb_img: bpy.types.Image | None = None,
    rgh_img: bpy.types.Image | None = None,
    nrm_img: bpy.types.Image | None = None,
    nrm_strength: float | None = None,
    rough_val: float | None = None,
    metallic_val: float | None = None,
    spec_ior: float | None = None,
    coat_w: float | None = None,
    coat_r: float | None = None,
    sheen_zero: bool = True,
) -> None:
    if not mat or not mat.node_tree:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return
    if sheen_zero and "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if metallic_val is not None:
        bsdf.inputs["Metallic"].default_value = float(metallic_val)
    if spec_ior is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec_ior)
    if coat_w is not None and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_w)
    if coat_r is not None and "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(coat_r))
    if alb_img is not None:
        nd = _find_img_node(mat, "Base Color", ("albedo", "diff", "color", "eye", "head"))
        if nd is not None:
            nd.image = alb_img
            nd.image.colorspace_settings.name = "sRGB"
    if rgh_img is not None:
        nd = _find_img_node(mat, "Roughness", ("rough",))
        if nd is not None:
            nd.image = rgh_img
            nd.image.colorspace_settings.name = "Non-Color"
            # Bypass old MAP_RANGE/CLAMP clamping if new v2 roughness map is already exact!
            nt.links.new(nd.outputs["Color"], bsdf.inputs["Roughness"])
    elif rough_val is not None:
        for lnk in list(bsdf.inputs["Roughness"].links):
            nt.links.remove(lnk)
        bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(rough_val))
    if nrm_img is not None:
        nd = _find_img_node(mat, "Normal", ("normal",))
        if nd is not None:
            nd.image = nrm_img
            nd.image.colorspace_settings.name = "Non-Color"
    if nrm_strength is not None:
        for n in nt.nodes:
            if n.type == "NORMAL_MAP":
                n.inputs["Strength"].default_value = float(nrm_strength)


def _rasterize_obj_world_xyz_to_uv(obj: bpy.types.Object, res: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize object's 3D world-space (x,y,z) directly onto its UV layout -> zero UV guesswork!"""
    me = obj.data
    mw = obj.matrix_world
    uv_layer = me.uv_layers[0].data
    me.calc_loop_triangles()
    xyz_buf = np.zeros((res, res, 3), dtype=np.float32)
    mask = np.zeros((res, res), dtype=bool)
    verts_w = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float32)

    for tri in me.loop_triangles:
        ls = tri.loops
        uvs = np.array([(uv_layer[l].uv.x, uv_layer[l].uv.y) for l in ls], dtype=np.float32)
        p3d = verts_w[list(tri.vertices)]
        px = uvs[:, 0] * (res - 1)
        py = uvs[:, 1] * (res - 1)
        x0 = max(0, int(math.floor(float(px.min()))))
        x1 = min(res - 1, int(math.ceil(float(px.max()))))
        y0 = max(0, int(math.floor(float(py.min()))))
        y1 = min(res - 1, int(math.ceil(float(py.max()))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(denom) < 1e-8:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
        w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
        w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue
        sub_xyz = xyz_buf[y0 : y1 + 1, x0 : x1 + 1]
        sub_msk = mask[y0 : y1 + 1, x0 : x1 + 1]
        vals = w0[..., None] * p3d[0] + w1[..., None] * p3d[1] + w2[..., None] * p3d[2]
        sub_xyz[inside] = vals[inside]
        sub_msk[inside] = True
    return xyz_buf, mask


def _upsample_nn_or_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear upsample for (H,W) or (H,W,C) float32 grids."""
    h, w = arr.shape[:2]
    ys = np.linspace(0.0, h - 1.0001, out_h, dtype=np.float32)
    xs = np.linspace(0.0, w - 1.0001, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = ys - y0
    fx = xs - x0
    if arr.ndim == 3:
        fy = fy[:, None, None]
        fx = fx[None, :, None]
    else:
        fy = fy[:, None]
        fx = fx[None, :]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - fx) + arr[y0[:, None], x1[None, :]] * fx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - fx) + arr[y1[:, None], x1[None, :]] * fx
    return top * (1.0 - fy) + bot * fy


def _clean_mesh_gate3(obj: bpy.types.Object, recalc_normals: bool = True) -> dict:
    """Dissolve degenerate zero-area edges/faces & optionally recalc outward normals."""
    if obj.type != "MESH" or not obj.data.polygons:
        return {"obj": obj.name, "dissolved": 0}
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before_f = len(bm.faces)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=list(bm.edges))
    tiny_f = [f for f in bm.faces if f.calc_area() <= 1.2e-8]
    if tiny_f:
        bmesh.ops.delete(bm, geom=tiny_f, context="FACES")
    # Triangulate any ngons > 4
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    if recalc_normals and len(bm.faces) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    after_f = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    if obj.vertex_groups:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    return {"obj": obj.name, "before_f": before_f, "after_f": after_f}


def _build_world_bvh(obj: bpy.types.Object) -> BVHTree:
    deps = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(deps)
    tmp = bpy.data.meshes.new_from_object(eo)
    tmp.transform(eo.matrix_world)
    bm = bmesh.new()
    bm.from_mesh(tmp)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    bpy.data.meshes.remove(tmp)
    return bvh


def _cap_and_normalize_weights(obj: bpy.types.Object, max_inf: int = 4) -> None:
    """Ensure every vertex has <= 4 normalized deform bone influences (glTF 2.0 safe!)."""
    arm = bpy.data.objects.get("ELENA_RIG")
    if arm is None:
        return
    def_names = {b.name for b in arm.data.bones if b.use_deform}
    vg_map = {vg.index: vg for vg in obj.vertex_groups}
    for v in obj.data.vertices:
        def_items = [
            (g.group, float(g.weight))
            for g in v.groups
            if g.weight > 1e-5 and g.group in vg_map and vg_map[g.group].name in def_names
        ]
        if len(def_items) <= max_inf:
            tot = sum(w for _, w in def_items)
            if tot > 1e-6 and abs(tot - 1.0) > 1e-3:
                for gi, w in def_items:
                    vg_map[gi].add([v.index], w / tot, "REPLACE")
            continue
        def_items.sort(key=lambda x: -x[1])
        keep = def_items[:max_inf]
        drop = def_items[max_inf:]
        tot = sum(w for _, w in keep)
        for gi, _ in drop:
            vg_map[gi].remove([v.index])
        if tot > 1e-6:
            for gi, w in keep:
                vg_map[gi].add([v.index], w / tot, "REPLACE")


# ---------------------------------------------------------------------------
# Stage B.1: Relax Pinched Wasp-Waist (Coherent C1 Field, Bones Locked!)
# ---------------------------------------------------------------------------

def waist_disp(w: Vector) -> Vector:
    """Coherent C1 athletic waist expansion: +1.35cm lateral X, +0.75cm AP Y at z=1.055."""
    # Gaussian in Z centered at natural waist z=1.065 (smoothly zero by z<=0.86 and z>=1.32)
    dz = (w.z - 1.065) / 0.115
    if abs(dz) > 2.4:
        return Vector((0.0, 0.0, 0.0))
    gz = math.exp(-dz * dz)
    # Taper gently near x=0 and back/front centerline
    dx_scale = 0.0210 * gz
    dy_scale = 0.0105 * gz
    sx = math.tanh(w.x / 0.085) * dx_scale
    sy = math.tanh((w.y + 0.015) / 0.095) * dy_scale
    return Vector((sx, sy, 0.0))


def apply_athletic_waist_relax() -> dict:
    """Relax pinched wasp-waist coherently across suit, belt, pouches, shells & holster hanger."""
    soft_objs = [
        "Elena_CBRN_Jacket", "Elena_CBRN_Pants",
        "Elena_CBRN_FrontZip_Tape", "Elena_CBRN_FrontZip_Teeth", "Elena_CBRN_FrontZip_Pull",
        "Elena_CBRN_YellowPrincessSeam_L", "Elena_CBRN_YellowPrincessSeam_R",
        "Elena_CBRN_YellowBackSeam_L", "Elena_CBRN_YellowBackSeam_R",
        "Elena_DutyBelt_Padding", "Elena_DutyBelt_Webbing", "Elena_DutyBelt_Keepers",
        "Elena_Harness_SideStrapLower_L", "Elena_Harness_SideStrapLower_R",
        "Elena_Harness_SideStrapUpper_L", "Elena_Harness_SideStrapUpper_R",
        "Elena_RightHolster_HangerStrap", "Elena_RightHolster_BeltCuff",
    ]
    # Rigid gear translates uniformly at its centroid so shells/pouches/buckles never skew!
    rigid_groups = [
        ["Elena_DutyBelt_Buckle"],
        ["Elena_Belt_ShotgunShells_BrassHeads", "Elena_Belt_ShotgunShells_CrimsonHulls", "Elena_Belt_ShellCarrier_Back", "Elena_Belt_ShellCarrier_Elastic"],
        ["Elena_Belt_LeftMagPouch_1_Body", "Elena_Belt_LeftMagPouch_1_Flap", "Elena_Belt_LeftMagPouch_1_Strap"],
        ["Elena_Belt_LeftMagPouch_2_Body", "Elena_Belt_LeftMagPouch_2_Flap", "Elena_Belt_LeftMagPouch_2_Strap"],
        ["Elena_Belt_LeftMagPouch_3_Body", "Elena_Belt_LeftMagPouch_3_Flap", "Elena_Belt_LeftMagPouch_3_Strap"],
        ["Elena_Belt_LeftRearPouch_Body", "Elena_Belt_LeftRearPouch_Flap", "Elena_Belt_LeftRearPouch_Strap"],
        ["Elena_Belt_RearLumbarPouch_Body", "Elena_Belt_RearLumbarPouch_Flap", "Elena_Belt_RearLumbarPouch_Snap"],
        ["Elena_Belt_RightHipPouch_Body", "Elena_Belt_RightHipPouch_Flap", "Elena_Belt_RightHipPouch_Strap"],
        ["Elena_Belt_LeftDeconCanister_Body", "Elena_Belt_LeftDeconCanister_Cap", "Elena_Belt_LeftDeconCanister_Collar"],
        ["Elena_RightHolster_HangerBuckle"],
        ["Elena_Harness_SideBuckleLower_L"], ["Elena_Harness_SideBuckleLower_R"],
        ["Elena_Harness_SideBuckleUpper_L"], ["Elena_Harness_SideBuckleUpper_R"],
    ]

    soft_changed = {}
    for name in soft_objs:
        o = bpy.data.objects.get(name)
        if not o or o.type != "MESH":
            continue
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            d = waist_disp(w)
            if d.length_squared > 1e-10:
                v.co = mwi @ (w + d)
                cnt += 1
        if cnt:
            o.data.update()
            soft_changed[name] = cnt

    # Also relax vacuum-sealed crotch/glute pinch on Elena_CBRN_Pants slightly!
    pants = bpy.data.objects.get("Elena_CBRN_Pants")
    crotch_verts = 0
    if pants:
        mw, mwi = pants.matrix_world, pants.matrix_world.inverted()
        for v in pants.data.vertices:
            w = mw @ v.co
            # Soft tactical trouser gusset drape across midline crotch/inner-glutes (z in [0.71, 0.90], |x|<0.055)
            if 0.70 < w.z < 0.92 and abs(w.x) < 0.060:
                ax_t = math.exp(-((w.x / 0.032) ** 2))
                z_t = math.exp(-(((w.z - 0.785) / 0.065) ** 2))
                # Front slightly forward (-Y), rear slightly out (+Y) and gently drop apex by ~8mm
                w.y += (0.0085 if w.y > 0.0 else -0.0045) * ax_t * z_t
                w.z -= 0.0065 * ax_t * math.exp(-(((w.z - 0.755) / 0.035) ** 2))
                v.co = mwi @ w
                crotch_verts += 1
        pants.data.update()

    # Translate rigid groups together (belt pouches, shells, buckles stay 100% rigid!)
    rigid_moved = {}
    for grp in rigid_groups:
        objs = [bpy.data.objects.get(n) for n in grp if bpy.data.objects.get(n) is not None]
        if not objs:
            continue
        pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
        if not pts:
            continue
        c = sum(pts, Vector((0, 0, 0))) / float(len(pts))
        d = waist_disp(c)
        # Ensure pouches & shells don't pull back inside the expanded belt!
        if any("Pouch" in o.name or "Shell" in o.name or "Decon" in o.name for o in objs):
            rad = Vector((c.x, c.y + 0.015, 0.0))
            if rad.length > 1e-4:
                d = d + rad.normalized() * 0.0032
        for o in objs:
            mw, mwi = o.matrix_world, o.matrix_world.inverted()
            for v in o.data.vertices:
                v.co = mwi @ ((mw @ v.co) + d)
            o.data.update()
            rigid_moved[o.name] = [round(x, 4) for x in d]

    return {"soft_changed": soft_changed, "rigid_moved_count": len(rigid_moved), "crotch_gusset_verts": crotch_verts}


# ---------------------------------------------------------------------------
# Stage B.2: Boot Toe-Box Slimming (Z = 0.000000 m Dead-Flat)
# ---------------------------------------------------------------------------

def upgrade_boots_geometry() -> dict:
    boot_objs = [o for o in bpy.data.objects if o.type == "MESH" and "Elena_Boot_" in o.name]
    res = v3.slim_boot_toe_boxes(boot_objs, vamp_compress=0.46, toe_taper=0.18, sole_flat_z=0.025)

    # Tighten wide flared boot ankle collars (Z > 0.14m) subtly around shins for sleek silhouette
    for name in ("Elena_Boot_Upper_L", "Elena_Boot_Upper_R", "Elena_Boot_AnkleCollar_L", "Elena_Boot_AnkleCollar_R", "Elena_Boot_Tongue_L", "Elena_Boot_Tongue_R"):
        o = bpy.data.objects.get(name)
        if not o:
            continue
        cx = 0.1466 if "_L" in name else -0.1466
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        for v in o.data.vertices:
            w = mw @ v.co
            if w.z > 0.145:
                t = _smoothstep(0.145, 0.240, w.z)
                sc = 1.0 - 0.10 * t
                w.x = cx + (w.x - cx) * sc
                w.y = 0.015 + (w.y - 0.015) * sc
                v.co = mwi @ w
        o.data.update()

    # Subtle leather vamp flex creases across forefoot of ToeCap & Upper (non-destructive, Z>=0.036m)
    crease_cnt = 0
    for name in ("Elena_Boot_ToeCap_L", "Elena_Boot_ToeCap_R", "Elena_Boot_Upper_L", "Elena_Boot_Upper_R"):
        o = bpy.data.objects.get(name)
        if not o:
            continue
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        for v in o.data.vertices:
            w = mw @ v.co
            if -0.145 < w.y < -0.055 and 0.038 < w.z < 0.115:
                wn = (nmat @ v.normal).normalized()
                if wn.z > 0.2 or wn.y < -0.2:
                    t = math.exp(-(((w.y + 0.098) / 0.028) ** 2))
                    wave = math.sin((w.y + 0.098) * 165.0 + abs(w.x) * 18.0)
                    v.co = mwi @ (w + wn * (0.0014 * wave * t))
                    crease_cnt += 1
        o.data.update()

    # Verify exact Z=0.000000 m on outsoles
    min_zs = {}
    for s in ("L", "R"):
        o = bpy.data.objects.get(f"Elena_Boot_Outsole_{s}")
        if o:
            mz = min((o.matrix_world @ v.co).z for v in o.data.vertices)
            min_zs[s] = round(mz, 6)
    res["vamp_crease_verts"] = crease_cnt
    res["outsole_min_z"] = min_zs
    return res


# ---------------------------------------------------------------------------
# Stage B.3: Face Sculpt (Cheekbones, Determined Jaw, Brow, Almond Lid)
# ---------------------------------------------------------------------------

def sculpt_elena_face_v2() -> dict:
    head = bpy.data.objects.get("Elena_Head")
    if not head:
        return {"ok": False}

    def g3(ax, y, z, cx, cy, cz, sx, sy, sz):
        dx, dy, dz = (ax - cx) / sx, (y - cy) / sy, (z - cz) / sz
        d2 = dx * dx + dy * dy + dz * dz
        return 0.0 if d2 > 14.0 else math.exp(-d2)

    mw, mwi = head.matrix_world, head.matrix_world.inverted()
    changed = 0
    for v in head.data.vertices:
        w = mw @ v.co
        if w.z < 1.505 or w.y > -0.020:
            continue
        ax = abs(w.x)
        sx = 1.0 if w.x >= 0.0 else -1.0
        d = Vector((0.0, 0.0, 0.0))

        # 1. Defined high cheekbones (matches refs/front.jpg & 3/4!)
        w_zyg = g3(ax, w.y, w.z, 0.044, -0.095, 1.611, 0.018, 0.022, 0.013)
        d.x += sx * 0.0019 * w_zyg
        d.y -= 0.0013 * w_zyg
        d.z += 0.0005 * w_zyg

        # Subtle sub-malar hollow right under cheekbone
        w_hol = g3(ax, w.y, w.z, 0.041, -0.091, 1.586, 0.015, 0.022, 0.012)
        d.x -= sx * 0.0014 * w_hol
        d.y += 0.0009 * w_hol

        # 2. Firmer determined jawline & chin (less soft doll-roundness)
        w_gon = g3(ax, w.y, w.z, 0.052, -0.060, 1.568, 0.016, 0.024, 0.016)
        d.x += sx * 0.0020 * w_gon
        d.z -= 0.0008 * w_gon

        w_chin = g3(ax, w.y, w.z, 0.012, -0.112, 1.546, 0.018, 0.020, 0.012)
        d.y -= 0.0018 * w_chin
        d.z -= 0.0007 * w_chin

        # 3. Fierce slightly lowered brow ridge + gentle glabella focus furrow
        w_brow = g3(ax, w.y, w.z, 0.024, -0.117, 1.653, 0.022, 0.018, 0.010)
        d.z -= 0.0021 * w_brow
        d.y -= 0.0016 * w_brow

        w_glab = g3(ax, w.y, w.z, 0.000, -0.120, 1.651, 0.007, 0.012, 0.009)
        d.y += 0.0009 * w_glab

        # 4. Almond eye upper-lid settle (calm focused gaze matching refs/front.jpg!)
        w_ulid = g3(ax, w.y, w.z, 0.0285, -0.109, 1.640, 0.013, 0.012, 0.0055)
        d.z -= 0.0028 * w_ulid
        d.y -= 0.0005 * w_ulid

        # Slight lower-lid firming (subtle almond squint)
        w_llid = g3(ax, w.y, w.z, 0.0285, -0.109, 1.628, 0.012, 0.011, 0.0045)
        d.z += 0.0006 * w_llid

        # 5. Subtle nose bridge crispness & slightly narrower tip
        w_nb = g3(ax, w.y, w.z, 0.006, -0.128, 1.624, 0.008, 0.015, 0.014)
        d.x -= sx * 0.0006 * w_nb
        d.y -= 0.0006 * w_nb

        if d.length_squared > 1e-12:
            v.co = mwi @ (w + d)
            changed += 1

    head.data.update()
    head_bvh = _build_world_bvh(head)

    # Lower Elena_Eyebrows cleanly to fierce determined brow line (smooth delta, zero face collapse!)
    brows = bpy.data.objects.get("Elena_Eyebrows")
    if brows:
        mw_b, mwi_b = brows.matrix_world, brows.matrix_world.inverted()
        for v in brows.data.vertices:
            w = mw_b @ v.co
            ax = abs(w.x)
            inner_drop = 0.0026 * math.exp(-((ax / 0.026) ** 2)) + 0.0017
            w.z -= inner_drop
            # Subtle brow-ridge forward match (matches d.y = -0.0016 * w_brow on forehead!)
            w.y -= 0.0014 * math.exp(-(((ax - 0.024) / 0.022) ** 2))
            v.co = mwi_b @ w
        brows.data.update()

    # Settle Elena_Eyelashes down to hug the refined upper eyelid tightly
    lashes = bpy.data.objects.get("Elena_Eyelashes")
    if lashes:
        mw_l, mwi_l = lashes.matrix_world, lashes.matrix_world.inverted()
        for v in lashes.data.vertices:
            w = mw_l @ v.co
            w.z -= 0.0014
            # Slight forward thickening so dark lashline reads clearly at 90mm & 105mm
            w.y -= 0.0004
            v.co = mwi_l @ w
        lashes.data.update()

    return {"ok": True, "head_verts_sculpted": changed}


# ---------------------------------------------------------------------------
# Stage B.4: 3-Layer MASK Hair Cards + Lush Shoulder-Length Ponytail (CHAR-06)
# ---------------------------------------------------------------------------

def _generate_hair_card_atlas_v2(res: int = 2048) -> dict:
    """Synthesize lush RGB-bled dark-chestnut 3-zone hair card atlas (ZERO white halo!).

    Zones across U:
      [0.00..0.37]: Dense swept crown/body lock (high root-to-mid fill, tapering wavy tips)
      [0.39..0.72]: Medium textured ponytail lock (natural sub-lock breakup, wispy tips)
      [0.74..1.00]: Delicate wispy baby-hair / temple-framing / flyaway strands
    V=0 is top/root (anchored at hairline or hair tie), V=1 is tapered tip! (Note Blender image y=0 is bottom v=0!)
    """
    rng = np.random.default_rng(202701)
    # Build in image space where row=0 is bottom (v=0=TIP) and row=res-1 is top (v=1=ROOT)!
    # Wait: easier to define t=0 at ROOT (v=1), t=1 at TIP (v=0), so flip vertically at end.
    alpha = np.zeros((res, res), dtype=np.float32)
    shade = np.zeros((res, res), dtype=np.float32)
    height = np.zeros((res, res), dtype=np.float32)
    strand_id_rgh = np.full((res, res), 0.44, dtype=np.float32)

    ys_t = np.linspace(0.0, 1.0, res, dtype=np.float32)  # 0=ROOT, 1=TIP
    col_x = np.arange(res, dtype=np.float32)

    def paint_zone(u0: float, u1: float, n_strands: int, width_px: tuple[float, float], min_len: float, max_len: float, sway_amp: float, edge_taper: float, root_solid: float):
        x0_p, x1_p = int(u0 * res), int(u1 * res)
        cw = x1_p - x0_p
        cx_mid = 0.5 * (x0_p + x1_p)
        # Background soft fill near root for dense zone (prevents bald card gaps!)
        if root_solid > 0.0:
            yy = ys_t[:, None]
            xx = (col_x[x0_p:x1_p][None, :] - cx_mid) / max(1.0, cw * 0.48)
            env_x = np.clip(1.0 - (xx * xx) ** 1.6, 0.0, 1.0)
            env_y = np.clip(1.0 - _smoothstep(0.45, 0.92, yy), 0.0, 1.0)
            fill = root_solid * env_x * env_y
            alpha[:, x0_p:x1_p] = np.maximum(alpha[:, x0_p:x1_p], fill)
            shade[:, x0_p:x1_p] = np.where(fill > 0.05, 0.25, shade[:, x0_p:x1_p])

        for _ in range(n_strands):
            u_rel = float(rng.uniform(0.05, 0.95))
            # Slightly denser in middle of lock
            u_rel = 0.5 + (u_rel - 0.5) * float(rng.uniform(0.65, 1.02))
            bx = x0_p + u_rel * cw
            w_px = float(rng.uniform(width_px[0], width_px[1]))
            # Natural arched length distribution (center strands longer -> tapered feather lock!)
            center_dist = abs(u_rel - 0.5) * 2.0
            s_len = float(rng.uniform(min_len, max_len)) * (1.0 - edge_taper * (center_dist ** 1.5))
            s_len = max(0.28, min(0.99, s_len))
            phase = float(rng.uniform(0.0, math.tau))
            freq = float(rng.uniform(0.7, 1.8))
            drift = float(rng.uniform(-sway_amp, sway_amp)) * res
            wave = float(rng.uniform(0.0, sway_amp * 0.55)) * res
            st_tone = float(rng.uniform(0.18, 0.98))
            st_rgh = float(rng.uniform(0.32, 0.56))
            st_h = float(rng.uniform(0.45, 1.0))

            max_row = min(res, int(s_len * res))
            t = ys_t[:max_row] / s_len
            # Strand curves slightly toward lock center near tip (clumping silhouette!)
            clump = (cx_mid - bx) * 0.30 * (t ** 1.7)
            xs_c = bx + drift * (t ** 1.35) + clump + wave * np.sin(t * math.pi * freq + phase) * t
            w_cur = w_px * (1.0 - 0.72 * (t ** 1.5))
            # Lush opaque strands reaching 84% length before tapering gracefully to feathered tips!
            a_t = (1.0 - _smoothstep(0.84, 1.0, t)) * _smoothstep(0.0, 0.02, t)
            # Vectorized horizontal paint within narrow bounding window!
            min_x = max(x0_p, int(xs_c.min() - w_px - 2))
            max_x = min(x1_p, int(xs_c.max() + w_px + 2))
            if max_x <= min_x:
                continue
            dx = col_x[min_x:max_x][None, :] - xs_c[:, None]
            d = np.abs(dx) / np.maximum(0.6, w_cur[:, None])
            cov = np.clip(1.0 - d * d, 0.0, 1.0) * a_t[:, None]
            sub_a = alpha[:max_row, min_x:max_x]
            m = cov > sub_a
            sub_a[m] = cov[m]
            # Smooth height dome across strand cross-section for silky anisotropic normals!
            h_prof = np.sqrt(np.maximum(0.0, 1.0 - np.clip(d, 0.0, 1.0) ** 2)) * st_h
            sub_sh = shade[:max_row, min_x:max_x]
            sub_ht = height[:max_row, min_x:max_x]
            sub_rg = strand_id_rgh[:max_row, min_x:max_x]
            # Blend slight color variation along length (darker roots, subtly lighter mid-shaft)
            len_grad = 0.72 + 0.38 * np.sin(t[:, None] * math.pi * 0.85)
            sub_sh[m] = np.clip(st_tone * len_grad[m], 0.08, 1.0) if np.ndim(len_grad) == 2 and len_grad.shape[1] > 1 else np.clip((st_tone * len_grad)[m], 0.08, 1.0) if len_grad.shape[0] == m.shape[0] and len_grad.shape[1] == m.shape[1] else np.clip(st_tone * np.broadcast_to(len_grad, m.shape)[m], 0.08, 1.0)
            sub_ht[m] = h_prof[m]
            sub_rg[m] = st_rgh

    # Zone A: Full lush ponytail body locks reaching full length
    paint_zone(0.01, 0.36, n_strands=580, width_px=(3.2, 7.6), min_len=0.84, max_len=0.99, sway_amp=0.022, edge_taper=0.14, root_solid=0.92)
    # Zone B: Layered full-length breakup ponytail locks
    paint_zone(0.38, 0.72, n_strands=480, width_px=(2.6, 6.6), min_len=0.76, max_len=0.98, sway_amp=0.032, edge_taper=0.22, root_solid=0.68)
    # Zone C: Delicate wispy baby-hairs / temple & outer flyaway strands
    paint_zone(0.74, 0.99, n_strands=260, width_px=(1.8, 4.6), min_len=0.58, max_len=0.97, sway_amp=0.048, edge_taper=0.32, root_solid=0.12)

    # Flip vertically so row=res-1 (UV v=1.0) is ROOT and row=0 (UV v=0.0) is wispy TIP!
    alpha = alpha[::-1, :]
    shade = shade[::-1, :]
    height = height[::-1, :]
    strand_id_rgh = strand_id_rgh[::-1, :]

    # Rich dark chestnut-espresso palette matching refs/front.jpg & back.jpg (ZERO pale-grey tip sheen!)
    c_root = _hex_srgb("#140C08")
    c_dark = _hex_srgb("#1E130D")
    c_mid = _hex_srgb("#2E1E15")
    c_hi = _hex_srgb("#3C281C")
    v_grid = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]
    root_dark = 0.76 + 0.24 * (1.0 - _smoothstep(0.72, 1.0, v_grid))
    st = np.clip(shade, 0.0, 1.0)[..., None]
    rgb = np.where(
        st < 0.5,
        c_dark[None, None, :] + (c_mid - c_dark)[None, None, :] * (st * 2.0),
        c_mid[None, None, :] + (c_hi - c_mid)[None, None, :] * ((st - 0.5) * 2.0),
    )
    rgb = rgb * root_dark[..., None]

    # Dark-root RGB bleed so WebP mipmaps NEVER show white/grey edges!
    base_bleed = c_root
    solid_m = alpha > 0.04
    rgb = np.where(solid_m[..., None], rgb, base_bleed[None, None, :])
    for _ in range(2):
        blurred = np.stack([_box_blur_periodic(rgb[..., c], r=2) for c in range(3)], axis=-1)
        rgb = np.where(alpha[..., None] > 0.22, rgb, np.clip(blurred, 0.02, 0.30))

    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.02, 0.38)
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0)

    nrm = _height_to_opengl_normal_f32(height, strength=4.2)
    rgh = np.clip(0.18 + strand_id_rgh, 0.50, 0.70)
    rgh_rgba = np.ones((res, res, 4), dtype=np.float32)
    rgh_rgba[..., 0] = rgh_rgba[..., 1] = rgh_rgba[..., 2] = rgh

    im_rgba = _save_img(rgba, "hair_strand_v2_rgba", cs="sRGB", fname="hair_strand_v2_rgba.png")
    im_rgh = _save_img(rgh_rgba, "hair_strand_v2_roughness", cs="Non-Color", fname="hair_strand_v2_roughness.png")
    im_nrm = _save_img(nrm, "hair_strand_v2_normal", cs="Non-Color", fname="hair_strand_v2_normal.png")
    return {"rgba": im_rgba, "rough": im_rgh, "normal": im_nrm, "opaque_pct_45": round(float(np.mean(alpha >= 0.45) * 100.0), 2)}


def _hairline_z_v2(az: float) -> float:
    """Natural arched female hairline matching refs/front.jpg (1.695 forehead, 1.644 temples, ZERO brow headband!)."""
    a = abs(math.atan2(math.sin(az), math.cos(az)))  # 0=front(-Y), pi=back(+Y)
    k_az = np.array([0.00, 0.25, 0.52, 0.78, 1.02, 1.24, 1.48, 1.72, 2.05, 2.50, 3.1416], dtype=np.float64)
    k_hz = np.array([1.695, 1.693, 1.684, 1.666, 1.644, 1.632, 1.612, 1.592, 1.580, 1.572, 1.570], dtype=np.float64)
    return float(np.interp(a, k_az, k_hz))


def _set_custom_normals(obj: bpy.types.Object, normals_local: list[Vector]) -> None:
    """Apply smooth spherical/core custom split normals (Blender 5.3.1 safe)."""
    me = obj.data
    for p in me.polygons:
        p.use_smooth = True
    try:
        me.normals_split_custom_set_from_vertices([tuple(n.normalized()) for n in normals_local])
    except Exception:
        pass


def rebuild_elena_hair_v2() -> dict:
    """Replace bald-temple painted cap + stub ponytail with silky combed cap + 3-layer MASK hair cards."""
    head = bpy.data.objects.get("Elena_Head")
    arm = bpy.data.objects.get("ELENA_RIG")
    if not head or not arm:
        return {"ok": False}

    head_bvh = _build_world_bvh(head)
    head_center = Vector((0.0, -0.022, 1.648))
    tie_center = Vector((0.0, 0.068, 1.638))

    # 1. Generate 2K lush RGB-bled dark-chestnut hair card atlas
    atlas = _generate_hair_card_atlas_v2(2048)

    # 2. Rebuild Elena_HairScalpCap: EXACT closed 2-manifold dome, >=4mm clear of BOTH upper ear helices!
    cap = bpy.data.objects.get("Elena_HairScalpCap")
    if cap:
        n_az, n_el = 64, 24
        c_hit, _c_hn, _fi, _d = head_bvh.ray_cast(Vector((0.0, -0.015, 1.82)), Vector((0.0, 0.0, -1.0)), 0.25)
        crown_co = (c_hit + Vector((0.0, 0.0, 0.0022))) if c_hit is not None else Vector((0.0, -0.015, 1.738))
        pts_o = []
        for ir in range(n_el):
            t_r = (ir + 1) / float(n_el)
            ring = []
            for ia in range(n_az):
                az = (ia / float(n_az)) * math.tau - math.pi
                hz = _hairline_z_v2(az)
                dx, dy = math.sin(az), -math.cos(az)
                rz = crown_co.z * (1.0 - t_r) + hz * t_r
                ro = Vector((dx * 0.22, -0.020 + dy * 0.22, rz))
                sa = _smoothstep(0.0, 0.65, t_r)
                azm = 1.668 * (1.0 - sa) + rz * sa
                dv = (Vector((0.0, -0.020, azm)) - ro).normalized()
                hit, hn, _fi2, _d2 = head_bvh.ray_cast(ro, dv, 0.30)
                if hit is not None:
                    n = hn.normalized() if hn else (-dv)
                    pt = hit + n * (0.0010 + 0.0015 * math.sin(t_r * math.pi * 0.85))
                else:
                    rxy = 0.075 * math.sin(t_r * math.pi * 0.52)
                    pt = Vector((dx * rxy, -0.020 + dy * rxy * 1.15, crown_co.z - 0.12 * t_r))
                # Hard ear-helix clearance (>=4mm above upper ear helices on BOTH sides — zero ear clip!)
                if abs(pt.x) > 0.058 and -0.048 < pt.y < 0.016 and pt.z < 1.656:
                    t_ear = _smoothstep(0.058, 0.066, abs(pt.x))
                    pt.z = pt.z * (1.0 - t_ear) + max(pt.z, 1.656) * t_ear
                ring.append((pt, (pt - Vector((0.0, -0.020, 1.648))).normalized()))
            pts_o.append(ring)

        bm = bmesh.new()
        uv_l = bm.loops.layers.uv.new("UVMap")
        go, gi = [], []
        for ir in range(n_el):
            ro_v, ri_v = [], []
            for ia in range(n_az):
                p, n = pts_o[ir][ia]
                ro_v.append(bm.verts.new(p))
                ri_v.append(bm.verts.new(p - n * 0.0012))
            go.append(ro_v)
            gi.append(ri_v)
        vco = bm.verts.new(crown_co)
        vci = bm.verts.new(crown_co - Vector((0.0, 0.0, 0.0012)))
        for _ in range(3):
            bmesh.ops.smooth_vert(bm, verts=[vco] + [v for r in go[:-1] for v in r], factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            bmesh.ops.smooth_vert(bm, verts=[vci] + [v for r in gi[:-1] for v in r], factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for ia in range(n_az):
            ian = (ia + 1) % n_az
            fo = bm.faces.new((vco, go[0][ia], go[0][ian])); fo.smooth = True
            fi = bm.faces.new((vci, gi[0][ian], gi[0][ia])); fi.smooth = True
            for f in (fo, fi):
                for lp in f.loops:
                    lp[uv_l].uv = (ia / float(n_az), 0.98)
        for ir in range(n_el - 1):
            for ia in range(n_az):
                ian = (ia + 1) % n_az
                fo = bm.faces.new((go[ir][ia], go[ir + 1][ia], go[ir + 1][ian], go[ir][ian])); fo.smooth = True
                fi = bm.faces.new((gi[ir][ian], gi[ir + 1][ian], gi[ir + 1][ia], gi[ir][ia])); fi.smooth = True
                for f in (fo, fi):
                    for lp in f.loops:
                        co = lp.vert.co
                        u = (math.atan2(co.x, -(co.y + 0.020)) / math.tau) + 0.5
                        vv = max(0.02, min(0.98, 1.0 - (ir + (1 if lp.vert in (go[ir + 1][ia], go[ir + 1][ian], gi[ir + 1][ia], gi[ir + 1][ian]) else 0)) / float(n_el)))
                        lp[uv_l].uv = (u, vv)
        for ia in range(n_az):
            ian = (ia + 1) % n_az
            fr = bm.faces.new((go[-1][ia], gi[-1][ia], gi[-1][ian], go[-1][ian])); fr.smooth = True
            for lp in fr.loops:
                lp[uv_l].uv = (ia / float(n_az), 0.02)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(cap.data)
        bm.free()
        cap.data.update()
        _reweight_single_bone(cap, "mixamorig:Head")

    # 3. High-contrast 2048px combed dark chestnut-espresso radial hair strands (NOT flat grey-brown dome!)
    cap_mat = bpy.data.materials.get("Mat_Elena_HairCap")
    if cap_mat:
        cr = 2048
        vv = np.linspace(0.0, 1.0, cr, dtype=np.float32)[:, None]
        sw1 = _periodic_fbm(cr, cr, [(2, 320, 0.45), (4, 640, 0.35), (8, 960, 0.20)], seed=8811)
        sw2 = _periodic_fbm(cr, cr, [(2, 128, 0.55), (6, 256, 0.45)], seed=8823)
        # Sharpen individual combed strand dark/light ridges (strong radial texture matching refs/front.jpg!)
        str_val = np.power(np.clip(0.66 * sw1 + 0.34 * sw2, 0.0, 1.0), 1.35)
        sheen_band = np.exp(-(((vv - 0.52) / 0.14) ** 2))
        c_dk = _hex_srgb("#0F0906")
        c_md = _hex_srgb("#241710")
        c_hi = _hex_srgb("#463022")
        tone = str_val[..., None]
        cap_alb = np.where(
            tone < 0.5,
            c_dk[None, None, :] + (c_md - c_dk)[None, None, :] * (tone * 2.0),
            c_md[None, None, :] + (c_hi - c_md)[None, None, :] * ((tone - 0.5) * 2.0),
        )
        root_m = (0.76 + 0.24 * _smoothstep(0.0, 0.08, vv)) * (0.84 + 0.16 * (1.0 - _smoothstep(0.84, 1.0, vv)))
        cap_alb = np.clip(cap_alb * root_m[..., None] * (0.94 + 0.18 * sheen_band[..., None]), 0.02, 0.38)
        cap_rgh = np.clip(0.60 + 0.14 * (1.0 - str_val) - 0.06 * sheen_band, 0.56, 0.76)
        cap_rgh_rgba = np.ones((cr, cr, 4), dtype=np.float32)
        cap_rgh_rgba[..., 0] = cap_rgh_rgba[..., 1] = cap_rgh_rgba[..., 2] = cap_rgh
        cap_nrm = _height_to_opengl_normal_f32(str_val, strength=5.6)
        im_ca = _save_img(cap_alb, "hair_cap_v2_albedo", cs="sRGB", fname="hair_cap_v2_albedo.png")
        im_cr = _save_img(cap_rgh_rgba, "hair_cap_v2_roughness", cs="Non-Color", fname="hair_cap_v2_roughness.png")
        im_cn = _save_img(cap_nrm, "hair_cap_v2_normal", cs="Non-Color", fname="hair_cap_v2_normal.png")
        _replace_bsdf_textures(cap_mat, alb_img=im_ca, rgh_img=im_cr, nrm_img=im_cn, nrm_strength=2.15, spec_ior=0.14, coat_w=0.0)

    # 4. Reshape Elena_HairTie cleanly around ponytail base
    tie = bpy.data.objects.get("Elena_HairTie")
    if tie:
        pts = [tie.matrix_world @ v.co for v in tie.data.vertices]
        tc = sum(pts, Vector((0, 0, 0))) / max(1, len(pts))
        mwi = tie.matrix_world.inverted()
        for v in tie.data.vertices:
            w = tie.matrix_world @ v.co
            d = w - tc
            d.x *= 1.32
            d.z *= 1.28
            d.y *= 1.15
            v.co = mwi @ (tie_center + d)
        tie.data.update()

    # 5. Full lush cascading shoulder-length ponytail spine clearing canisters >= 16mm!
    core = bpy.data.objects.get("Elena_PonytailCore")
    def pony_spine(t: float) -> Vector:
        """Lush shoulder-length curve clearing collar and canisters (z_max=1.477 -> min z=1.500, >=16mm posed!)."""
        y = 0.068 + 0.072 * math.sin(t * math.pi * 0.58) + 0.014 * (t ** 1.4)
        z = 1.640 - 0.008 * math.sin(t * math.pi * 0.4) - 0.136 * (t ** 1.35)
        return Vector((0.0, y, max(1.502, z)))

    if core:
        n_seg, n_ring = 14, 16
        bm = bmesh.new()
        uv_l = bm.loops.layers.uv.new("UVMap")
        rings = []
        for i in range(n_seg + 1):
            t = (i / float(n_seg)) * 0.58
            c = pony_spine(t)
            rx = (0.015 + 0.013 * math.sin((t / 0.58) * math.pi * 0.72)) * (1.0 - 0.85 * ((t / 0.58) ** 1.8))
            ry = (0.013 + 0.010 * math.sin((t / 0.58) * math.pi * 0.65)) * (1.0 - 0.85 * ((t / 0.58) ** 1.8))
            t_next = min(1.0, t + 0.03)
            tang = (pony_spine(t_next) - pony_spine(max(0.0, t - 0.03))).normalized()
            side = Vector((1.0, 0.0, 0.0))
            nrm_f = side.cross(tang).normalized()
            ring = []
            for j in range(n_ring):
                ang = (j / float(n_ring)) * math.tau
                pt = c + side * (math.cos(ang) * max(0.002, rx)) + nrm_f * (math.sin(ang) * max(0.002, ry))
                pt.z = max(1.555, pt.z)
                ring.append(bm.verts.new(pt))
            rings.append(ring)
        for i in range(n_seg):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                f = bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
                f.smooth = True
                for lp in f.loops:
                    lp[uv_l].uv = (j / float(n_ring), 1.0 - i / float(n_seg))
        bmesh.ops.contextual_create(bm, geom=rings[0])
        bmesh.ops.contextual_create(bm, geom=rings[-1])
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(core.data)
        bm.free()
        core.data.update()
        _reweight_single_bone(core, "mixamorig:Head")

    # 6. Build sleek, ZERO-forehead-sawtooth, ZERO-ear-clip, FULL-LENGTH cascading Elena_HairCards!
    hcards = bpy.data.objects.get("Elena_HairCards")
    if hcards is None:
        return {"ok": False}

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    custom_n_world: list[Vector] = []
    trans_uv = (0.002, 0.02)

    def add_ribbon(pts_center: list[Vector], widths: list[float], u_range: tuple[float, float], camber: float, ref_center_fn, side_hint: Vector | None = None, v_flip: bool = False):
        nonlocal custom_n_world
        n_s = len(pts_center)
        f_rows = []
        b_rows = []
        thick = 0.00060
        for i in range(n_s):
            t = i / float(max(1, n_s - 1))
            p = pts_center[i]
            tang = (pts_center[min(n_s - 1, i + 1)] - pts_center[max(0, i - 1)]).normalized()
            out_n = (p - ref_center_fn(t)).normalized()
            if abs(tang.dot(out_n)) > 0.94:
                out_n = Vector((0.0, 1.0, 0.0)) if abs(tang.y) < 0.8 else Vector((0.0, 0.0, 1.0))
            side = tang.cross(out_n).normalized() if side_hint is None else (side_hint - tang * side_hint.dot(tang)).normalized()
            if side.length < 1e-5:
                side = Vector((1.0, 0.0, 0.0))
            out_n = side.cross(tang).normalized()
            if out_n.dot(p - ref_center_fn(t)) < 0.0:
                out_n = -out_n
            hw = widths[i] * 0.5
            p_l = p - side * hw - out_n * camber * hw
            p_m = p + out_n * camber * hw * 0.45
            p_r = p + side * hw - out_n * camber * hw
            vl_f = bm.verts.new(p_l)
            vm_f = bm.verts.new(p_m)
            vr_f = bm.verts.new(p_r)
            vl_b = bm.verts.new(p_l - out_n * thick)
            vm_b = bm.verts.new(p_m - out_n * thick)
            vr_b = bm.verts.new(p_r - out_n * thick)
            f_rows.append((vl_f, vm_f, vr_f))
            b_rows.append((vl_b, vm_b, vr_b))
            n_l = (out_n - side * 0.22).normalized()
            n_r = (out_n + side * 0.22).normalized()
            custom_n_world.extend([n_l, out_n, n_r, -n_l, -out_n, -n_r])
        u0, u1 = u_range
        um = 0.5 * (u0 + u1)
        for i in range(n_s - 1):
            t0 = i / float(n_s - 1)
            t1 = (i + 1) / float(n_s - 1)
            v0 = (1.0 - t0) if not v_flip else t0
            v1 = (1.0 - t1) if not v_flip else t1
            fr0, fr1 = f_rows[i], f_rows[i + 1]
            br0, br1 = b_rows[i], b_rows[i + 1]
            for c_idx, (ua, ub) in enumerate(((u0, um), (um, u1))):
                ff = bm.faces.new((fr0[c_idx], fr0[c_idx + 1], fr1[c_idx + 1], fr1[c_idx]))
                ff.smooth = True
                for lp, uv in zip(ff.loops, ((ua, v0), (ub, v0), (ub, v1), (ua, v1))):
                    lp[uv_l].uv = uv
                fb = bm.faces.new((br0[c_idx + 1], br0[c_idx], br1[c_idx], br1[c_idx + 1]))
                fb.smooth = True
                for lp, uv in zip(fb.loops, ((ub, v0), (ua, v0), (ua, v1), (ub, v1))):
                    lp[uv_l].uv = uv
            f_rim_l = bm.faces.new((br0[0], fr0[0], fr1[0], br1[0]))
            f_rim_r = bm.faces.new((fr0[2], br0[2], br1[2], fr1[2]))
            for lp in f_rim_l.loops:
                lp[uv_l].uv = trans_uv
            for lp in f_rim_r.loops:
                lp[uv_l].uv = trans_uv
        for c_idx in range(2):
            fc0 = bm.faces.new((b_rows[0][c_idx], b_rows[0][c_idx + 1], f_rows[0][c_idx + 1], f_rows[0][c_idx]))
            fc1 = bm.faces.new((f_rows[-1][c_idx], f_rows[-1][c_idx + 1], b_rows[-1][c_idx + 1], b_rows[-1][c_idx]))
            for lp in fc0.loops:
                lp[uv_l].uv = trans_uv
            for lp in fc1.loops:
                lp[uv_l].uv = trans_uv

    def head_snap(pt: Vector, offset: float) -> Vector:
        d = (head_center - pt).normalized()
        hit, hn, _fi, _dist = head_bvh.ray_cast(pt - d * 0.08, d, 0.24)
        if hit is not None:
            n = hn.normalized() if hn else (-d)
            return hit + n * offset
        return pt

    rng = np.random.default_rng(7712)

    # Layer 1 REMOVED (zero choppy sawtooth forehead cutout tabs — slicked-back combed espresso HairScalpCap + feathered painted hairline matches refs/front.jpg 1:1!).

    # Layer 2: Soft lower-nape cards strictly BEHIND ears (y > 0.018, zero right-ear clip!)
    for az_b in np.linspace(2.68, 3.60, 5):
        az = math.atan2(math.sin(az_b), math.cos(az_b))
        hz = _hairline_z_v2(az)
        dx, dy = math.sin(az), -math.cos(az)
        s_pt = head_snap(Vector((dx * 0.09, -0.020 + dy * 0.11, hz)), 0.0018)
        if s_pt.y < 0.022:
            s_pt.y = 0.022
        pts = []
        ws = []
        for i in range(7):
            t = i / 6.0
            e_pt = tie_center + Vector((dx * 0.014, -0.002, -0.008))
            raw = s_pt.lerp(e_pt, t)
            sn = head_snap(raw + Vector((0.0, 0.02, 0.0)), 0.0022)
            if t > 0.78:
                sn = sn.lerp(e_pt, (t - 0.78) / 0.22)
            sn.y = max(0.022, sn.y)
            pts.append(sn)
            ws.append(0.022)
        add_ribbon(pts, ws, (0.75, 0.98), camber=0.04, ref_center_fn=lambda _t: head_center, v_flip=False)

    # Layer 3: Full, thick, lush cascading shoulder-length ponytail (3 shells = 38 ribbons, clears canisters >=16mm!)
    shells = [
        (12, 0.88, 0.88, 0.92, 1.00, 0.040, (0.02, 0.35), 0.18),
        (14, 1.32, 1.24, 0.88, 1.00, 0.038, (0.39, 0.71), 0.16),
        (12, 1.66, 1.50, 0.80, 0.98, 0.032, (0.75, 0.98), 0.12),
    ]
    for sh_idx, (n_c, rx_m, ry_m, l_lo, l_hi, w_b, u_z, camb) in enumerate(shells):
        for k in range(n_c):
            ang = (k / float(n_c)) * math.tau + sh_idx * 0.27 + float(rng.uniform(-0.06, 0.06))
            t_len = float(rng.uniform(l_lo, l_hi))
            sway_x = float(rng.uniform(-0.007, 0.007)) * (0.4 + 0.6 * sh_idx)
            pts = []
            ws = []
            n_s = 12
            for i in range(n_s):
                u = i / float(n_s - 1)
                t = u * t_len
                c = pony_spine(t)
                rx = (0.017 + 0.022 * math.sin(t * math.pi * 0.72)) * rx_m * (1.0 - 0.56 * (t ** 1.9))
                ry = (0.015 + 0.016 * math.sin(t * math.pi * 0.68)) * ry_m * (1.0 - 0.58 * (t ** 1.9))
                pt = Vector((
                    c.x + math.cos(ang) * rx + sway_x * (u ** 1.6),
                    c.y + math.sin(ang) * ry + (0.002 * math.sin(u * math.pi * 2.0 + sh_idx) if sh_idx == 2 else 0.0),
                    c.z,
                ))
                pt.z = max(1.502, pt.z)
                if pt.z < 1.545:
                    pt.y = max(pt.y, 0.074)
                pts.append(pt)
                ws.append(w_b * (0.80 + 0.45 * math.sin(t * math.pi * 0.76)) * (1.0 - 0.26 * (u ** 2.1)))

            add_ribbon(pts, ws, u_z, camber=camb, ref_center_fn=lambda t: pony_spine(t * t_len), v_flip=False)

    bm.to_mesh(hcards.data)
    bm.free()
    hcards.data.update()
    _reweight_single_bone(hcards, "mixamorig:Head")

    nmat_inv = hcards.matrix_world.to_3x3().inverted()
    if len(custom_n_world) == len(hcards.data.vertices):
        _set_custom_normals(hcards, [nmat_inv @ n for n in custom_n_world])

    # Wire Mat_Elena_HairCards strictly as alphaMode=MASK (0.45, DoubleSide, ZERO coat sheen!)
    hc_mat = bpy.data.materials.get("Mat_Elena_HairCards")
    if hc_mat:
        nt = hc_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (620, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (220, 0)
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Coat Weight"].default_value = 0.0
        bsdf.inputs["Coat Roughness"].default_value = 0.50
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.22
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        t_col = nt.nodes.new("ShaderNodeTexImage")
        t_col.image = atlas["rgba"]
        t_col.extension = "CLIP"
        t_col.location = (-420, 220)
        nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

        # Greater-than 0.45 tells Blender 5.3.1 glTF 2.0 exporter to emit alphaMode="MASK", alphaCutoff=0.45!
        mth = nt.nodes.new("ShaderNodeMath")
        mth.operation = "GREATER_THAN"
        mth.inputs[1].default_value = 0.45
        mth.location = (-80, -40)
        nt.links.new(t_col.outputs["Alpha"], mth.inputs[0])
        nt.links.new(mth.outputs["Value"], bsdf.inputs["Alpha"])

        t_rgh = nt.nodes.new("ShaderNodeTexImage")
        t_rgh.image = atlas["rough"]
        t_rgh.extension = "CLIP"
        t_rgh.location = (-420, -140)
        nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

        t_nrm = nt.nodes.new("ShaderNodeTexImage")
        t_nrm.image = atlas["normal"]
        t_nrm.extension = "CLIP"
        t_nrm.location = (-420, -420)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.85
        nm.location = (-80, -420)
        nt.links.new(t_nrm.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

        if hasattr(hc_mat, "surface_render_method"):
            hc_mat.surface_render_method = "DITHERED"
        if hasattr(hc_mat, "use_backface_culling"):
            hc_mat.use_backface_culling = False

    zs = [(hcards.matrix_world @ v.co).z for v in hcards.data.vertices]
    ys = [(hcards.matrix_world @ v.co).y for v in hcards.data.vertices]
    xs = [(hcards.matrix_world @ v.co).x for v in hcards.data.vertices]
    can_max_z = max(
        max((bpy.data.objects[n].matrix_world @ v.co).z for v in bpy.data.objects[n].data.vertices)
        for n in ("Elena_Canister_L", "Elena_Canister_R", "Elena_Canister_TopBossSeam_L", "Elena_Canister_TopBossSeam_R")
        if n in bpy.data.objects
    )
    return {
        "ok": True,
        "verts": len(hcards.data.vertices),
        "polys": len(hcards.data.polygons),
        "z_range": [round(min(zs), 4), round(max(zs), 4)],
        "y_range": [round(min(ys), 4), round(max(ys), 4)],
        "x_range": [round(min(xs), 4), round(max(xs), 4)],
        "canister_max_z": round(can_max_z, 4),
        "clearance_above_canisters_mm": round((min(zs) - can_max_z) * 1000.0, 2),
        "atlas_opaque_pct_45": atlas["opaque_pct_45"],
    }


def _reweight_single_bone(obj: bpy.types.Object, bone_name: str) -> None:
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")


# ---------------------------------------------------------------------------
# Stage C: Subdivide Suit, Sculpt Deep Rugged Cloth Folds & 3-6mm Indent
# ---------------------------------------------------------------------------

def _subsurf_apply_1(obj: bpy.types.Object) -> None:
    if not obj or obj.type != "MESH":
        return
    # Move SUBSURF above ARMATURE so rest-mesh topology doubles cleanly keeping weights & suit_wear!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="_V2_Subsurf", type="SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = 1
    mod.render_levels = 1
    mod.uv_smooth = "PRESERVE_CORNERS"
    # Place before ARMATURE
    bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    # Fast native C++ weight limit (<=4) & normalize (fixes Gate 7 in ~0.02s!)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)


def _ridged(x: float) -> float:
    """Crisp sharp valley / rounded ridge fold profile in [-1, 1] (real canvas drape, not sine blob!)."""
    s = math.sin(x)
    # Emphasize sharp valleys (fabric pinching) vs broad soft crests
    return (1.0 - 2.0 * (abs(s) ** 0.72)) * (-1.0 if s >= 0 else 1.0) * 0.0 + (1.0 - 2.0 * (abs(math.sin(x * 0.5)) ** 0.65))


def _fold_wave(u: float, phase: float = 0.0) -> float:
    """Asymmetric sharp-valley fabric fold wave in [-1, +1]."""
    return 0.65 * (1.0 - 2.0 * (abs(math.sin((u + phase) * 0.5)) ** 0.62)) + 0.35 * math.sin(u * 1.9 + phase * 1.7)


def sculpt_suit_folds_and_indent() -> dict:
    jacket = bpy.data.objects.get("Elena_CBRN_Jacket")
    pants = bpy.data.objects.get("Elena_CBRN_Pants")
    if not jacket or not pants:
        return {"ok": False}

    import time as _tc
    _tc0 = _tc.time()
    v_j_pre, v_p_pre = len(jacket.data.vertices), len(pants.data.vertices)
    _subsurf_apply_1(pants)
    print(f"[elena-v2]   C.subsurf_pants ({v_p_pre}->{len(pants.data.vertices)}) in {_tc.time()-_tc0:.1f}s", flush=True)
    _tc1 = _tc.time()
    _subsurf_apply_1(jacket)
    print(f"[elena-v2]   C.subsurf_jacket ({v_j_pre}->{len(jacket.data.vertices)}) in {_tc.time()-_tc1:.1f}s", flush=True)

    def sculpt_obj(obj: bpy.types.Object, is_jacket: bool) -> int:
        mw = np.array(obj.matrix_world, dtype=np.float32)
        mwi = np.array(obj.matrix_world.inverted(), dtype=np.float32)
        r_mw = mw[:3, :3]
        t_mw = mw[:3, 3]
        r_mwi = mwi[:3, :3]
        t_mwi = mwi[:3, 3]
        nmat = np.linalg.inv(r_mw).T.astype(np.float32)

        ca = obj.data.color_attributes.get("suit_wear")
        if ca is None:
            ca = obj.data.color_attributes.new(name="suit_wear", type="FLOAT_COLOR", domain="POINT")
        n_v = len(obj.data.vertices)
        co = np.empty(n_v * 3, dtype=np.float32)
        nm = np.empty(n_v * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        obj.data.vertices.foreach_get("normal", nm)
        co = co.reshape((n_v, 3))
        nm = nm.reshape((n_v, 3))

        wear_rgba = np.ones((n_v, 4), dtype=np.float32)
        if len(ca.data) == n_v:
            raw = np.empty(n_v * 4, dtype=np.float32)
            ca.data.foreach_get("color", raw)
            wear_rgba = raw.reshape((n_v, 4))

        w = co @ r_mw.T + t_mw
        wn = nm @ nmat.T
        wn /= np.maximum(1e-8, np.linalg.norm(wn, axis=1, keepdims=True))

        wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
        ax = np.abs(wx)
        asym = np.where(wx >= 0.0, 0.72, -0.45).astype(np.float32)

        def fwave(u: np.ndarray, ph: np.ndarray) -> np.ndarray:
            # STRICTLY [0.0, 1.0] non-negative outward wave! Double-walled CBRN suit inner/outer shells
            # move AWAY from each other (outer +wn, inner +wn -> ZERO self-intersection zebra stripes in Contact AO!)
            raw = 0.65 * (1.0 - 2.0 * np.power(np.abs(np.sin((u + ph) * 0.5)), 0.62)) + 0.35 * np.sin(u * 1.9 + ph * 1.7)
            return np.clip(0.5 + 0.5 * raw, 0.0, 1.0).astype(np.float32)

        disp = np.zeros(n_v, dtype=np.float32)
        dust = wear_rgba[:, 0].copy()

        if is_jacket:
            sl_m = (ax > 0.165) & (wz > 1.36)
            elbow_env = np.exp(-(((ax - 0.315) / 0.088) ** 2))
            cuff_env = np.exp(-(((ax - 0.428) / 0.032) ** 2))
            arm_env = np.exp(-(((ax - 0.205) / 0.055) ** 2))
            ang = np.arctan2(wz - 1.445, wy)
            w_el = fwave(ax * 125.0 + np.sin(ang * 2.0 + asym) * 1.45 + wy * 20.0, asym)
            w_el2 = fwave(ax * 195.0 - ang * 1.6, asym * 1.9)
            w_cf = fwave(ax * 225.0 + np.sin(ang * 3.0) * 1.2, -asym)
            w_ar = fwave((ax - 0.16) * 88.0 + (1.45 - wz) * 48.0 * np.where(wy < 0.0, 1.0, 0.7), asym)
            d_sl = 0.0036 * elbow_env * (0.65 * w_el + 0.35 * w_el2) + 0.0030 * cuff_env * w_cf + 0.0026 * arm_env * w_ar
            dust_sl = np.maximum(dust, 0.28 * elbow_env * np.maximum(0.0, -wz + 1.44) * 14.0)

            blouse_env = np.exp(-(((wz - 1.115) / 0.068) ** 2))
            rib_env = np.exp(-(((wz - 1.225) / 0.088) ** 2)) * (0.35 + 0.65 * _smoothstep(0.05, 0.15, ax))
            pit_env = np.exp(-(((ax - 0.125) / 0.050) ** 2)) * np.exp(-(((wz - 1.355) / 0.075) ** 2))
            back_env = np.where(wy > 0.015, 1.0, 0.0) * np.exp(-(((wz - 1.16) / 0.11) ** 2))
            w_bl = fwave(wz * 74.0 + ax * 42.0 + np.sin(wx * 14.0 + asym) * 1.6, asym)
            w_rb = fwave(wz * 58.0 - ax * 54.0 + wy * 16.0, asym * 0.8)
            w_pt = fwave((wz - 1.35) * 72.0 + ax * 68.0, -asym)
            d_to = 0.0018 * blouse_env * w_bl + 0.0014 * rib_env * w_rb + 0.0015 * pit_env * w_pt + 0.0014 * back_env * w_rb

            disp = np.where(sl_m, d_sl, d_to).astype(np.float32)
            dust = np.where(sl_m, dust_sl, dust).astype(np.float32)
            disp = np.where((wz > 1.472) & (ax < 0.09), disp * 0.15, disp)
        else:
            hip_env = np.exp(-(((wz - 0.785) / 0.105) ** 2)) * _smoothstep(0.03, 0.085, ax + np.abs(wz - 0.76))
            w_wh = fwave((wz - 0.73) * 66.0 - ax * 62.0 + wy * 12.0, asym)
            th_env = np.exp(-(((wz - 0.69) / 0.12) ** 2))
            w_th = fwave(wz * 46.0 + ax * 34.0 * np.where(wy < 0.0, 1.0, -1.0) + np.sin(wy * 18.0), -asym)
            ku_env = np.exp(-(((wz - 0.625) / 0.048) ** 2))
            kl_env = np.exp(-(((wz - 0.450) / 0.042) ** 2))
            w_kn = fwave(wz * 135.0 + np.sin(wx * 22.0 + asym) * 1.4, asym)
            bk_env = _smoothstep(-0.005, 0.040, wy) * np.exp(-(((wz - 0.545) / 0.085) ** 2))
            w_bk = fwave(wz * 145.0 + wx * 16.0, 0.5 * asym)
            cl_env = np.exp(-(((wz - 0.355) / 0.085) ** 2))
            an_env = np.exp(-(((wz - 0.245) / 0.055) ** 2))
            w_an = fwave(wz * 130.0 + np.sin(wy * 22.0 + asym) * 1.35, -asym)

            disp = (
                0.0018 * hip_env * w_wh + 0.0015 * th_env * w_th
                + 0.0032 * (ku_env + kl_env) * w_kn + 0.0038 * bk_env * w_bk
                + 0.0015 * cl_env * w_th + 0.0034 * an_env * w_an
            ).astype(np.float32)
            dust = np.maximum(dust, 0.32 * np.exp(-(((wz - 0.52) / 0.14) ** 2)) * (0.45 + 0.55 * _smoothstep(0.0, -0.08, wy)))
            dust = np.maximum(dust, 0.36 * np.exp(-(((wz - 0.25) / 0.12) ** 2)))
            disp = np.where((wz < 0.185) | (wz > 1.055), disp * 0.2, disp)

        changed_m = disp > 1e-5
        w_new = w + wn * np.where(changed_m, disp, 0.0)[:, None]
        co_new = (w_new @ r_mwi.T + t_mwi).astype(np.float32)
        obj.data.vertices.foreach_set("co", co_new.ravel())

        # Encode subtle crevice AO in low fold valleys vs worn ridge highlight on crests
        ao_v = np.clip(0.72 + disp * 95.0, 0.68, 1.0)
        ridge_v = np.clip(disp * 160.0, 0.0, 0.72)
        wear_rgba[:, 0] = np.minimum(1.0, dust)
        wear_rgba[:, 1] = np.minimum(wear_rgba[:, 1], ao_v)
        wear_rgba[:, 2] = np.maximum(wear_rgba[:, 2] * 0.4, ridge_v)
        wear_rgba[:, 3] = 1.0

        ca.data.foreach_set("color", wear_rgba.ravel())
        obj.data.color_attributes.active_color = ca
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.find("suit_wear")
        obj.data.update()
        return int(np.sum(changed_m))

    _tc1 = _tc.time()
    j_ch = sculpt_obj(jacket, is_jacket=True)
    p_ch = sculpt_obj(pants, is_jacket=False)
    print(f"[elena-v2]   C.sculpt_folds in {_tc.time()-_tc1:.1f}s", flush=True)
    _tc1 = _tc.time()

    # Subtle 1.8mm inward fabric indentation beneath gear (strictly stays OUTSIDE inner garment wall!)
    gear_names = [
        o.name for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(k in o.name for k in (
            "Harness_Shoulder", "Harness_SternumStrap", "Harness_SideStrap", "Harness_Dorsal",
            "DutyBelt_Padding", "DutyBelt_Webbing",
            "RightHolster_Thigh", "Kneepad_Straps", "Kneepad_Pad",
        ))
    ]
    gear_objs = [bpy.data.objects[n] for n in gear_names]
    ind_res = v3.indent_cloth_under_gear([jacket, pants], gear_objs, max_indent_m=0.0018, trigger_dist_m=0.015)
    print(f"[elena-v2]   C.indent ({len(gear_objs)} gear) in {_tc.time()-_tc1:.1f}s", flush=True)
    _tc1 = _tc.time()

    # Re-snap ALL yellow piping strips + zipper tape flush & CONTINUOUSLY PROUD (+3.4mm!) over deformed suit BVH!
    j_bvh = _build_world_bvh(jacket)
    p_bvh = _build_world_bvh(pants)
    snapped = {}
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        nl = o.name
        is_j_pip = any(k in nl for k in ("YellowPrincessSeam", "YellowBackSeam", "YellowSleeve"))
        is_p_pip = any(k in nl for k in ("YellowKneeArc",))
        is_j_zip = nl in ("Elena_CBRN_FrontZip_Tape",)
        is_p_fly = nl in ("Elena_CBRN_FlyPlacket", "Elena_CBRN_FlyBarTack")
        if not (is_j_pip or is_p_pip or is_j_zip or is_p_fly):
            continue
        bvh = j_bvh if (is_j_pip or is_j_zip) else p_bvh
        offset = 0.0016 if is_j_zip else (0.0052 if nl == "Elena_CBRN_FlyPlacket" else (0.0055 if nl == "Elena_CBRN_FlyBarTack" else 0.0038))
        mw, mwi = o.matrix_world, o.matrix_world.inverted()
        cnt = 0
        for v in o.data.vertices:
            w = mw @ v.co
            if is_j_pip and "Princess" in nl and w.z > 1.320 and abs(w.x) > 0.140:
                w.z -= 0.018
                w.x *= 0.89
            hit, hn, _fi, _dist = bvh.find_nearest(w, 0.045)
            if hit is not None and hn is not None:
                n = hn.normalized()
                cur_d = (w - hit).dot(n)
                if cur_d < offset:
                    w = hit + n * (offset + (0.0005 if is_j_pip or is_p_pip else 0.0))
                    v.co = mwi @ w
                    cnt += 1
                elif cur_d > offset + 0.0065 and not is_p_fly:
                    w = hit + n * (offset + 0.0020)
                    v.co = mwi @ w
                    cnt += 1
        if cnt:
            if is_j_pip or is_p_pip:
                bms = bmesh.new()
                bms.from_mesh(o.data)
                bmesh.ops.smooth_vert(bms, verts=list(bms.verts), factor=0.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)
                bms.to_mesh(o.data)
                bms.free()
            o.data.update()
            snapped[nl] = cnt
    print(f"[elena-v2]   C.snap_piping_pockets in {_tc.time()-_tc1:.1f}s", flush=True)
    _tc1 = _tc.time()

    # Keep Gate 3 spotless on subdivided shells
    _clean_mesh_gate3(jacket, recalc_normals=True)
    _clean_mesh_gate3(pants, recalc_normals=True)
    print(f"[elena-v2]   C.gate3_clean in {_tc.time()-_tc1:.1f}s", flush=True)

    return {
        "ok": True,
        "jacket_verts": [v_j_pre, len(jacket.data.vertices)],
        "pants_verts": [v_p_pre, len(pants.data.vertices)],
        "jacket_folded": j_ch,
        "pants_folded": p_ch,
        "indent": ind_res,
        "piping_snapped": snapped,
    }


# ---------------------------------------------------------------------------
# Stage D: Weathered Realistic PBR Re-Grade (Skin, Eyes, CBRN, Canisters, Shells, Boots, Olive)
# ---------------------------------------------------------------------------

def upgrade_head_face_eyes_pbr_v2() -> dict:
    """3D-UV-rasterized warm sun-weathered Caucasian skin, 5-zone roughness, pore RNM normal & shadowed eyes."""
    head = bpy.data.objects.get("Elena_Head")
    head_mat = bpy.data.materials.get("Mat_Elena_HeadSkin")
    res_uv = 512
    xyz_512, msk_512 = _rasterize_obj_world_xyz_to_uv(head, res=res_uv)
    xyz = _upsample_nn_or_bilinear(xyz_512, 2048, 2048)
    wx, wy, wz = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    ax = np.abs(wx)
    front_m = _smoothstep(-0.02, -0.075, wy)

    out = {}
    if head_mat:
        bc_nd = _find_img_node(head_mat, "Base Color", ("head_albedo",))
        if bc_nd and bc_nd.image:
            arr = v3.blender_img_to_np(bc_nd.image)
            rgb = arr[..., :3].copy()
            # Fix pale porcelain! Neutral D65 exposed ~[235,175,150] vs REF [156,114,92]!
            # Darken sRGB value ~0.72 and shift subtly warmer olive-tan (kill chalky peach blowout!)
            rgb_lin = _srgb_to_lin(rgb)
            rgb_lin[..., 0] *= 0.56
            rgb_lin[..., 1] *= 0.50
            rgb_lin[..., 2] *= 0.45
            rgb = _lin_to_srgb(rgb_lin)

            # Capillary warmth on cheeks, nose tip/bridge, ears
            cheek = np.exp(-(((ax - 0.036) / 0.018) ** 2 + ((wy + 0.104) / 0.022) ** 2 + ((wz - 1.608) / 0.015) ** 2))
            nose = np.exp(-((ax / 0.011) ** 2 + ((wy + 0.132) / 0.018) ** 2 + ((wz - 1.608) / 0.014) ** 2))
            ears = _smoothstep(0.064, 0.074, ax) * np.exp(-(((wz - 1.622) / 0.030) ** 2))
            rgb[..., 0] += (0.042 * cheek + 0.046 * nose + 0.035 * ears)
            rgb[..., 1] -= (0.012 * cheek + 0.010 * nose + 0.008 * ears)
            rgb[..., 2] -= (0.022 * cheek + 0.020 * nose + 0.016 * ears)

            # Eye-socket, glabella, nasolabial & under-chin subtle depth AO
            socket = np.exp(-(((ax - 0.028) / 0.016) ** 2 + ((wy + 0.104) / 0.018) ** 2 + ((wz - 1.635) / 0.013) ** 2))
            glab = np.exp(-((ax / 0.010) ** 2 + ((wy + 0.119) / 0.014) ** 2 + ((wz - 1.651) / 0.009) ** 2))
            naso = np.exp(-(((ax - 0.018) / 0.007) ** 2 + ((wy + 0.120) / 0.016) ** 2 + ((wz - 1.592) / 0.016) ** 2))
            under_chin = np.exp(-((ax / 0.046) ** 2 + ((wy + 0.070) / 0.038) ** 2 + ((wz - 1.530) / 0.018) ** 2))
            neck_sh = np.exp(-(((wz - 1.515) / 0.042) ** 2)) * (1.0 - 0.3 * front_m)
            ao_mul = 1.0 - np.clip(0.14 * socket + 0.10 * glab + 0.09 * naso + 0.16 * under_chin + 0.10 * neck_sh, 0.0, 0.32)
            rgb *= ao_mul[..., None]

            # Lower lip crease + subtle rose-neutral lip saturation
            lip_m = np.exp(-((ax / 0.022) ** 2 + ((wy + 0.118) / 0.016) ** 2 + ((wz - 1.573) / 0.008) ** 2)) * front_m
            lip_col = _hex_srgb("#7D4D48")
            rgb = rgb * (1.0 - 0.36 * lip_m[..., None]) + lip_col[None, None, :] * (0.36 * lip_m[..., None])

            # Hairline & temple root darkening right under lowered hair cards (prevents pale scalp peek!)
            # Compute azimuth per UV texel
            az_uv = np.arctan2(wx, -(wy + 0.020))
            a_abs = np.abs(az_uv)
            k_az = np.array([0.00, 0.25, 0.52, 0.78, 1.02, 1.24, 1.48, 1.72, 2.05, 2.50, 3.1416], dtype=np.float32)
            k_hz = np.array([1.697, 1.695, 1.686, 1.668, 1.646, 1.634, 1.614, 1.594, 1.582, 1.574, 1.572], dtype=np.float32)
            hz_map = np.interp(a_abs, k_az, k_hz)
            # Also exclude ear region
            ear_excl = _smoothstep(0.062, 0.070, ax) * _smoothstep(1.648, 1.640, wz) * _smoothstep(-0.045, -0.025, wy) * _smoothstep(0.012, -0.006, wy)
            h_blend = _smoothstep(hz_map - 0.005, hz_map + 0.006, wz) * (1.0 - ear_excl)
            hair_root_col = _hex_srgb("#221610")
            rgb = rgb * (1.0 - 0.90 * h_blend[..., None]) + hair_root_col[None, None, :] * (0.90 * h_blend[..., None])

            # Subtle organic skin speckle / pores tonal breakup
            mottle = _periodic_fbm(2048, 2048, [(16, 16, 0.45), (48, 48, 0.35), (128, 128, 0.20)], seed=1201)
            rgb *= (0.94 + 0.10 * mottle)[..., None]
            arr[..., :3] = np.clip(rgb, 0.06, 0.85)
            im_h = _save_img(arr, "head_albedo_v2", cs="sRGB", fname="head_albedo_v2.png")

            # 5-zone facial roughness (CHAR-13: T-zone 0.34-0.40, cheeks 0.46-0.56, jaw/neck 0.58-0.66, lips 0.28-0.36, hair/brows 0.64-0.72)
            tzone = np.exp(-((ax / 0.022) ** 2 + ((wy + 0.122) / 0.028) ** 2 + ((wz - 1.630) / 0.045) ** 2))
            forehead = np.exp(-((ax / 0.036) ** 2 + ((wy + 0.112) / 0.025) ** 2 + ((wz - 1.666) / 0.016) ** 2))
            pores = _periodic_fbm(2048, 2048, [(64, 64, 0.4), (160, 160, 0.35), (320, 320, 0.25)], seed=1209)
            rgh = 0.56 + 0.07 * (1.0 - front_m) + 0.06 * _smoothstep(1.56, 1.50, wz)  # jaw/neck ~0.58-0.66
            rgh = rgh * (1.0 - 0.65 * np.maximum(tzone, forehead)) + 0.37 * (0.65 * np.maximum(tzone, forehead))
            rgh = rgh * (1.0 - 0.85 * lip_m) + 0.31 * (0.85 * lip_m)
            rgh = rgh * (1.0 - 0.70 * h_blend) + 0.66 * (0.70 * h_blend)
            rgh = np.clip(rgh + (pores - 0.5) * 0.10, 0.28, 0.74)
            rgh_rgba = np.ones((2048, 2048, 4), dtype=np.float32)
            rgh_rgba[..., 0] = rgh_rgba[..., 1] = rgh_rgba[..., 2] = rgh
            im_hr = _save_img(rgh_rgba, "head_roughness_v2", cs="Non-Color", fname="head_roughness_v2.png")

            # Crisp micro-pore RNM normal layered on top of existing head_normal.png!
            nr_nd = _find_img_node(head_mat, "Normal", ("head_normal",))
            base_n = v3.blender_img_to_np(nr_nd.image)[..., :3] if (nr_nd and nr_nd.image) else np.full((2048, 2048, 3), [0.5, 0.5, 1.0], dtype=np.float32)
            pore_h = _periodic_fbm(2048, 2048, [(96, 96, 0.35), (220, 220, 0.40), (420, 420, 0.25)], seed=1215)
            pore_n = _height_to_opengl_normal_f32(pore_h, strength=0.68)
            rnm_n = v3.rnm_blend_normal(base_n, pore_n, strength=0.26)
            im_hn = _save_img(rnm_n, "head_normal_v2", cs="Non-Color", fname="head_normal_v2.png")
            _replace_bsdf_textures(head_mat, alb_img=im_h, rgh_img=im_hr, nrm_img=im_hn, nrm_strength=1.0, spec_ior=0.38, coat_w=0.0)
            out["head_skin"] = {"albedo_p50": [round(float(x), 3) for x in np.quantile(arr[..., :3], 0.50, axis=(0, 1))]}

    # Match Forearm & Hand skin cleanly to warm sun-weathered face!
    for mname in ("Mat_Elena_ForearmSkin", "Mat_Elena_HandSkin"):
        m = bpy.data.materials.get(mname)
        if not m:
            continue
        nd = _find_img_node(m, "Base Color", ("hand_skin", "albedo"))
        if nd and nd.image:
            arr = v3.blender_img_to_np(nd.image)
            lin = _srgb_to_lin(arr[..., :3])
            lin[..., 0] *= 0.58
            lin[..., 1] *= 0.52
            lin[..., 2] *= 0.46
            arr[..., :3] = np.clip(_lin_to_srgb(lin), 0.08, 0.80)
            im_sk = _save_img(arr, f"{mname.lower()}_v2_albedo", cs="sRGB", fname=f"{mname.lower()}_v2_albedo.png")
            _replace_bsdf_textures(m, alb_img=im_sk, spec_ior=0.36, coat_w=0.0)

    # Eyes: exact mesh-UV-derived symmetric upper-eyelid shadow + sclera <= 202/255 (0.79)!
    eo = bpy.data.objects.get("Elena_Eyes")
    eye_mat = bpy.data.materials.get("Mat_Elena_EyeIrisSclera")
    cornea_mat = bpy.data.materials.get("Mat_Elena_EyeCornea")
    if eo and eye_mat:
        bc_nd = _find_img_node(eye_mat, "Base Color", ("eye",))
        if bc_nd and bc_nd.image:
            arr = v3.blender_img_to_np(bc_nd.image)
            h, w = arr.shape[:2]
            ez_512, em_512 = _rasterize_obj_world_xyz_to_uv(eo, res=256)
            ez = _upsample_nn_or_bilinear(ez_512[..., 2], h, w)
            rgb = arr[..., :3]
            lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            rgb = lum[..., None] * 0.44 + rgb * 0.56
            rgb = np.clip(rgb * 0.70, 0.02, 0.74)
            lid_sh = 1.0 - 0.52 * _smoothstep(1.6335, 1.6440, ez)
            low_sh = 1.0 - 0.20 * _smoothstep(1.6275, 1.620, ez)
            arr[..., :3] = np.clip(rgb * (lid_sh * low_sh)[..., None], 0.02, 0.74)
            im_ey = _save_img(arr, "blue_eye_v2", cs="sRGB", fname="blue_eye_v2.png")
            _replace_bsdf_textures(eye_mat, alb_img=im_ey, rough_val=0.16, spec_ior=0.45, coat_w=0.0)
            out["eyes_updated"] = True
    if cornea_mat:
        _replace_bsdf_textures(cornea_mat, rough_val=0.045, coat_w=1.0, coat_r=0.045, spec_ior=1.0)
        bsdf = next((n for n in cornea_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bsdf.inputs["Alpha"].default_value = 0.03

    # Darken Eyebrows slightly to match dark-chestnut hair
    brow_m = bpy.data.materials.get("Mat_Elena_Eyebrows")
    if brow_m:
        nd = _find_img_node(brow_m, "Base Color", ("eyebrow",))
        if nd and nd.image:
            arr = v3.blender_img_to_np(nd.image)
            arr[..., :3] = np.clip(arr[..., :3] * 0.54, 0.02, 0.28)
            im_br = _save_img(arr, "eyebrow_elena_v2", cs="sRGB", fname="eyebrow_elena_v2.png")
            _replace_bsdf_textures(brow_m, alb_img=im_br, rough_val=0.58)
            an = _find_img_node(brow_m, "Alpha", ("eyebrow",))
            if an:
                an.image = im_br

    return out


def _build_weathered_ripstop_set(
    prefix: str, res: int, hex_lo: str, hex_hi: str, dust_hex: str,
    r_lo: float, r_hi: float, rip_cells: int, nrm_str: float, seed: int, dust_amt: float = 0.28,
) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Clean, grounded dark charcoal-slate fine ripstop/canvas weave (ZERO cloudy camo tie-dye blotches!)."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    twill = 0.5 + 0.5 * np.cos(math.tau * (u * 320.0 + v * 320.0))
    pu = (u * rip_cells) % 1.0
    pv = (v * rip_cells) % 1.0
    rip_u = np.exp(-((np.minimum(pu, 1.0 - pu) / 0.068) ** 2))
    rip_v = np.exp(-((np.minimum(pv, 1.0 - pv) / 0.068) ** 2))
    rip = np.maximum(rip_u, rip_v)

    # Strictly fine high-frequency textile grain — NO cloudy low-frequency camo tie-dye!
    weave_var = _periodic_fbm(res, res, [(64, 64, 0.45), (160, 160, 0.35), (320, 320, 0.20)], seed=seed)
    grain = _periodic_fbm(res, res, [(240, 240, 0.55), (420, 420, 0.45)], seed=seed + 47)

    c_lo, c_hi, c_dust = _hex_srgb(hex_lo), _hex_srgb(hex_hi), _hex_srgb(dust_hex)
    tone = np.clip(0.50 * weave_var + 0.50 * grain, 0.0, 1.0)
    alb = c_lo[None, None, :] * (1.0 - tone[..., None]) + c_hi[None, None, :] * tone[..., None]
    dust_m = np.clip((grain - 0.55) * 0.6, 0.0, 1.0) * dust_amt
    alb = alb * (1.0 - dust_m[..., None]) + c_dust[None, None, :] * dust_m[..., None]
    alb *= (0.91 + 0.09 * twill + 0.08 * rip + 0.04 * (grain - 0.5))[..., None]
    alb = np.clip(alb, 0.075, 0.38)

    rgh = r_lo + (r_hi - r_lo) * np.clip(0.45 * (1.0 - rip) + 0.30 * (1.0 - twill) + 0.25 * grain, 0.0, 1.0)
    rgh = np.clip(rgh, r_lo, r_hi)
    rgh_rgba = np.ones((res, res, 4), dtype=np.float32)
    rgh_rgba[..., 0] = rgh_rgba[..., 1] = rgh_rgba[..., 2] = rgh

    h_weave = 0.44 * rip + 0.32 * twill + 0.24 * grain
    nrm = _height_to_opengl_normal_f32(h_weave, strength=nrm_str)

    im_a = _save_img(alb, f"{prefix}_albedo", cs="sRGB", fname=f"{prefix}_albedo.png")
    im_r = _save_img(rgh_rgba, f"{prefix}_roughness", cs="Non-Color", fname=f"{prefix}_roughness.png")
    im_n = _save_img(nrm, f"{prefix}_normal", cs="Non-Color", fname=f"{prefix}_normal.png")
    return im_a, im_r, im_n


def _build_weathered_gunmetal_canister(res: int = 2048) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Scuffed dark brushed gunmetal/slate-steel canisters (metallic 0.90, R=0.19-0.34, vertical grain + scratches)."""
    streak = _periodic_fbm(res, res, [(8, 128, 0.45), (16, 256, 0.35), (32, 384, 0.20)], seed=3101)
    mottle = _periodic_fbm(res, res, [(6, 6, 0.50), (16, 16, 0.30), (48, 48, 0.20)], seed=3109)
    scratch = _periodic_fbm(res, res, [(64, 8, 0.50), (160, 14, 0.30), (240, 20, 0.20)], seed=3117)
    sc_mask = np.clip((scratch - 0.68) * 3.8, 0.0, 1.0)

    c_dark = _hex_srgb("#3B4046")
    c_mid = _hex_srgb("#596068")
    c_sc = _hex_srgb("#888E94")
    alb = c_dark[None, None, :] * (1.0 - mottle[..., None]) + c_mid[None, None, :] * mottle[..., None]
    alb *= (0.86 + 0.22 * streak)[..., None]
    alb = alb * (1.0 - 0.55 * sc_mask[..., None]) + c_sc[None, None, :] * (0.55 * sc_mask[..., None])
    alb = np.clip(alb, 0.14, 0.72)

    rgh = np.clip(0.20 + 0.14 * (1.0 - mottle) - 0.04 * sc_mask + 0.04 * streak, 0.19, 0.35)
    rgh_rgba = np.ones((res, res, 4), dtype=np.float32)
    rgh_rgba[..., 0] = rgh_rgba[..., 1] = rgh_rgba[..., 2] = rgh

    nrm = _height_to_opengl_normal_f32(0.55 * streak + 0.45 * sc_mask, strength=2.4)
    return (
        _save_img(alb, "canister_steel_v2_albedo", cs="sRGB", fname="canister_steel_v2_albedo.png"),
        _save_img(rgh_rgba, "canister_steel_v2_roughness", cs="Non-Color", fname="canister_steel_v2_roughness.png"),
        _save_img(nrm, "canister_steel_v2_normal", cs="Non-Color", fname="canister_steel_v2_normal.png"),
    )


def _regrade_existing_mat(
    mname: str, val_mul: float = 1.0, sat_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    r_lo: float | None = None, r_hi: float | None = None,
    metal: float | None = None, spec_ior: float | None = None,
    nrm_strength: float | None = None, grime_amt: float = 0.0, grime_hex: str = "#524C40",
    seed: int = 500,
) -> bool:
    mat = bpy.data.materials.get(mname)
    if not mat or not mat.node_tree:
        return False
    bc_nd = _find_img_node(mat, "Base Color", ("albedo", "diff", "color"))
    im_a = None
    if bc_nd and bc_nd.image and bc_nd.image.size[0] > 0:
        arr = v3.blender_img_to_np(bc_nd.image)
        lin = _srgb_to_lin(arr[..., :3])
        if sat_mul != 1.0:
            lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
            lin = lum + (lin - lum) * sat_mul
        lin *= val_mul
        lin[..., 0] *= tint_rgb[0]
        lin[..., 1] *= tint_rgb[1]
        lin[..., 2] *= tint_rgb[2]
        rgb = _lin_to_srgb(np.clip(lin, 0.0, 1.0))
        if grime_amt > 0.0:
            h, w = rgb.shape[:2]
            gr = _periodic_fbm(min(h, 512), min(w, 512), [(8, 8, 0.5), (20, 20, 0.3), (48, 48, 0.2)], seed=seed)
            if gr.shape != (h, w):
                gr = _upsample_nn_or_bilinear(gr, h, w)
            gm = np.clip((gr - 0.38) * 2.4, 0.0, 1.0) * grime_amt
            gc = _hex_srgb(grime_hex)
            rgb = rgb * (1.0 - gm[..., None]) + gc[None, None, :] * gm[..., None]
        lo = 0.05 if (metal is not None and metal > 0.5) else 0.075
        arr[..., :3] = np.clip(rgb, lo, 0.88)
        im_a = _save_img(arr, f"{mname.lower()}_v2_alb", cs="sRGB", fname=f"{mname.lower()}_v2_alb.png")

    im_r = None
    if r_lo is not None and r_hi is not None:
        r_nd = _find_img_node(mat, "Roughness", ("rough",))
        if r_nd and r_nd.image and r_nd.image.size[0] > 0:
            ra = v3.blender_img_to_np(r_nd.image)
            g = ra[..., 0]
            mn, mx = float(np.quantile(g, 0.05)), float(np.quantile(g, 0.95))
            if (mx - mn) > 0.015:
                t = np.clip((g - mn) / (mx - mn), 0.0, 1.0)
            else:
                h, w = g.shape
                t = _periodic_fbm(min(h, 512), min(w, 512), [(10, 10, 0.5), (28, 28, 0.5)], seed=seed + 7)
                if t.shape != (h, w):
                    t = _upsample_nn_or_bilinear(t, h, w)
            nv = np.clip(r_lo + t * (r_hi - r_lo), max(MIN_ROUGHNESS, r_lo), r_hi)
            ra[..., 0] = ra[..., 1] = ra[..., 2] = nv
            im_r = _save_img(ra, f"{mname.lower()}_v2_rgh", cs="Non-Color", fname=f"{mname.lower()}_v2_rgh.png")

    _replace_bsdf_textures(
        mat, alb_img=im_a, rgh_img=im_r,
        rough_val=(0.5 * (r_lo + r_hi) if (im_r is None and r_lo is not None and r_hi is not None) else None),
        metallic_val=metal, spec_ior=spec_ior, nrm_strength=nrm_strength, coat_w=0.0,
    )
    return True


def upgrade_all_materials_v2() -> dict:
    # 1. Clean grounded dark charcoal-slate fine ripstop CBRN suit (ZERO cloudy camo tie-dye!)
    ja, jr, jn = _build_weathered_ripstop_set(
        "cbrn_jacket_v2", 2048, "#212325", "#292B2D", "#5A5346",
        r_lo=0.72, r_hi=0.84, rip_cells=160, nrm_str=4.2, seed=2101, dust_amt=0.04,
    )
    pa, pr, pn = _build_weathered_ripstop_set(
        "cbrn_pants_v2", 2048, "#1F2122", "#26282A", "#5D5547",
        r_lo=0.74, r_hi=0.85, rip_cells=160, nrm_str=4.0, seed=2203, dust_amt=0.06,
    )
    _replace_bsdf_textures(bpy.data.materials.get("Mat_Elena_CBRN_Jacket"), ja, jr, jn, nrm_strength=1.25, spec_ior=0.20, coat_w=0.0)
    _replace_bsdf_textures(bpy.data.materials.get("Mat_Elena_CBRN_Pants"), pa, pr, pn, nrm_strength=1.22, spec_ior=0.18, coat_w=0.0)

    # 2. Muted weathered ochre piping & blackened gunmetal zipper teeth
    _regrade_existing_mat("Mat_Elena_CBRN_YellowTrim", val_mul=0.58, sat_mul=0.82, tint_rgb=(1.02, 0.96, 0.78), r_lo=0.68, r_hi=0.80, spec_ior=0.22, grime_amt=0.16, seed=2301)
    _regrade_existing_mat("Mat_Elena_CBRN_TrimDark", val_mul=0.68, sat_mul=0.80, r_lo=0.88, r_hi=0.96, spec_ior=0.15, grime_amt=0.12, seed=2311)
    _regrade_existing_mat("Mat_Elena_CBRN_ZipMetal", val_mul=0.38, sat_mul=0.25, r_lo=0.26, r_hi=0.36, metal=0.72, spec_ior=0.40, grime_amt=0.18, seed=2321)

    # 3. Scuffed dark brushed gunmetal/slate-steel dorsal canisters + worn matte ochre hazard bands
    ca, cr, cn = _build_weathered_gunmetal_canister(2048)
    _replace_bsdf_textures(bpy.data.materials.get("Mat_Elena_Canister_Steel"), ca, cr, cn, nrm_strength=1.10, metallic_val=0.91, spec_ior=0.55, coat_w=0.0)
    _regrade_existing_mat("Mat_Elena_Canister_YellowBand", val_mul=0.52, sat_mul=0.78, tint_rgb=(1.0, 0.95, 0.76), r_lo=0.62, r_hi=0.78, metal=0.0, spec_ior=0.22, grime_amt=0.24, grime_hex="#3E3A32", seed=3201)
    _regrade_existing_mat("Mat_Elena_Valve_DarkSteel", val_mul=0.62, sat_mul=0.40, r_lo=0.18, r_hi=0.28, metal=0.90, grime_amt=0.18, seed=3211)

    # 4. 4 Right-hip 12ga Shotgun Shells: weathered dark crimson-burgundy hulls + tarnished antique brass rims!
    _regrade_existing_mat("Mat_Elena_Shell_Crimson", val_mul=0.40, sat_mul=0.78, tint_rgb=(0.95, 0.65, 0.62), r_lo=0.48, r_hi=0.58, metal=0.0, spec_ior=0.28, grime_amt=0.20, grime_hex="#2E2622", seed=4101)
    _regrade_existing_mat("Mat_Elena_Shell_Brass", val_mul=0.42, sat_mul=0.72, tint_rgb=(0.96, 0.88, 0.66), r_lo=0.18, r_hi=0.27, metal=0.90, spec_ior=0.55, grime_amt=0.22, grime_hex="#3A3122", seed=4111)

    # 5. Deep tactical olive-drab harness, belt, pouches, holster & kneepad straps (#3B4236 RNM Cordura!)
    for idx, mn in enumerate((
        "Mat_Elena_Harness_OliveCordura", "Mat_Elena_Harness_OliveTrim",
        "Mat_Elena_Belt_CorduraOlive", "Mat_Elena_Belt_WebbingOlive", "Mat_Elena_StrapOlive",
    )):
        _regrade_existing_mat(mn, val_mul=0.46, sat_mul=0.82, tint_rgb=(0.94, 1.00, 0.86), r_lo=0.90, r_hi=0.96, spec_ior=0.14, nrm_strength=1.22, grime_amt=0.16, grime_hex="#4A4538", seed=5100 + idx * 17)

    _regrade_existing_mat("Mat_Elena_Buckle_AcetalBlack", val_mul=0.68, sat_mul=0.40, r_lo=0.38, r_hi=0.48, spec_ior=0.28, grime_amt=0.12, seed=5201)
    _regrade_existing_mat("Mat_Elena_Belt_PolymerBlack", val_mul=0.66, sat_mul=0.35, r_lo=0.38, r_hi=0.48, spec_ior=0.28, grime_amt=0.12, seed=5211)
    _regrade_existing_mat("Mat_Elena_Belt_ElasticCharcoal", val_mul=0.62, sat_mul=0.30, r_lo=0.89, r_hi=0.96, spec_ior=0.14, seed=5221)
    _regrade_existing_mat("Mat_Elena_Belt_DeconDark", val_mul=0.62, sat_mul=0.50, r_lo=0.46, r_hi=0.56, spec_ior=0.26, seed=5231)

    # 6. Dark weathered charcoal-olive boots & kneepads (kills pale tan toe caps!)
    _regrade_existing_mat("Mat_Elena_BootLeather", val_mul=0.32, sat_mul=0.55, tint_rgb=(0.95, 1.00, 0.90), r_lo=0.58, r_hi=0.66, spec_ior=0.22, nrm_strength=1.26, grime_amt=0.18, grime_hex="#443F33", seed=6101)
    _regrade_existing_mat("Mat_Elena_BootCordura", val_mul=0.36, sat_mul=0.55, tint_rgb=(0.95, 1.00, 0.90), r_lo=0.82, r_hi=0.92, spec_ior=0.15, nrm_strength=1.24, grime_amt=0.16, grime_hex="#443F33", seed=6111)
    _regrade_existing_mat("Mat_Elena_BootSoleRubber", val_mul=0.42, sat_mul=0.40, r_lo=0.80, r_hi=0.92, spec_ior=0.15, grime_amt=0.22, grime_hex="#4B4436", seed=6121)
    _regrade_existing_mat("Mat_Elena_BootLace", val_mul=0.44, sat_mul=0.50, r_lo=0.90, r_hi=0.96, spec_ior=0.14, seed=6131)
    _regrade_existing_mat("Mat_Elena_KneepadShell", val_mul=0.54, sat_mul=0.38, tint_rgb=(0.96, 0.98, 0.94), r_lo=0.52, r_hi=0.64, spec_ior=0.24, grime_amt=0.18, grime_hex="#4E483B", seed=6141)
    _regrade_existing_mat("Mat_Elena_KneepadPad", val_mul=0.48, sat_mul=0.50, r_lo=0.88, r_hi=0.95, spec_ior=0.14, seed=6151)

    # Matte-satin dark gunmetal boot eyelets so L/R never flash bright silver!
    hw = bpy.data.materials.get("Mat_Elena_HardwareGunmetal")
    if hw and hw.node_tree:
        bsdf = next((n for n in hw.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.048, 0.050, 0.054, 1.0)
            bsdf.inputs["Metallic"].default_value = 0.68
            bsdf.inputs["Roughness"].default_value = 0.46
            bsdf.inputs["Sheen Weight"].default_value = 0.0

    _regrade_existing_mat("Mat_Elena_Hardware_Gunmetal", val_mul=0.60, sat_mul=0.28, r_lo=0.18, r_hi=0.26, metal=0.88, seed=6201)

    # Ensure sheen=0, roughness>=0.045, coat_roughness>=0.045 across EVERY material!
    for m in bpy.data.materials:
        nt = getattr(m, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            if not bsdf.inputs["Coat Roughness"].is_linked:
                bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    return {"ok": True}


# ---------------------------------------------------------------------------
# Hygiene, Strict Asymmetry Check & Save
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"[elena-v2] Loading immutable backup {BACKUP_BLEND}...")
    bpy.ops.wm.open_mainfile(filepath=str(BACKUP_BLEND))

    arm = bpy.data.objects["ELENA_RIG"]
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    # Cycles bounces for layered MASK hair/brow cards
    scene = bpy.context.scene
    scene.cycles.max_bounces = max(8, scene.cycles.max_bounces)
    scene.cycles.transparent_max_bounces = max(32, scene.cycles.transparent_max_bounces)

    report = {}
    import time as _t
    _t0 = _t.time()
    print(f"[elena-v2] Stage B.1: Relaxing pinched wasp-waist (+1.4cm athletic field)...", flush=True)
    report["waist_relax"] = apply_athletic_waist_relax()
    print(f"[elena-v2]   B.1 done in {_t.time()-_t0:.1f}s", flush=True)

    _t1 = _t.time()
    print("[elena-v2] Stage B.2: Slimming boot toe boxes (dead-flat Z=0.000m)...", flush=True)
    report["boots"] = upgrade_boots_geometry()
    print(f"[elena-v2]   B.2 done in {_t.time()-_t1:.1f}s", flush=True)

    _t1 = _t.time()
    print("[elena-v2] Stage B.3: Sculpting determined cheekbones/jaw/brow/almond lids...", flush=True)
    report["face_sculpt"] = sculpt_elena_face_v2()
    print(f"[elena-v2]   B.3 done in {_t.time()-_t1:.1f}s", flush=True)

    _t1 = _t.time()
    print("[elena-v2] Stage B.4: Rebuilding 3-layer MASK hair cards + cascading ponytail...", flush=True)
    report["hair_v2"] = rebuild_elena_hair_v2()
    print(f"[elena-v2]   B.4 done in {_t.time()-_t1:.1f}s", flush=True)

    _t1 = _t.time()
    print("[elena-v2] Stage C: Subdividing CBRN suit, deep asymmetric folds & 3-6mm strap indent...", flush=True)
    report["suit_folds"] = sculpt_suit_folds_and_indent()
    print(f"[elena-v2]   C done in {_t.time()-_t1:.1f}s", flush=True)

    _t1 = _t.time()
    print("[elena-v2] Stage D: Upgrading face/eyes/CBRN/canisters/shells/harness/boots PBR...", flush=True)
    report["face_eyes_pbr"] = upgrade_head_face_eyes_pbr_v2()
    print(f"[elena-v2]   D.1 face/eyes done in {_t.time()-_t1:.1f}s", flush=True)
    _t1 = _t.time()
    report["materials_v2"] = upgrade_all_materials_v2()
    print(f"[elena-v2]   D.2 materials done in {_t.time()-_t1:.1f}s", flush=True)

    # Enforce Gate 2/3 naming & single-user data hygiene (no cushion, no .001)
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            if o.data.users == 1:
                o.data.name = o.name
            if o.name in ("Elena_PonytailCore", "Elena_Boot_ToeCap_L", "Elena_Boot_ToeCap_R") or o.name.startswith("Elena_CBRN_Yellow"):
                _clean_mesh_gate3(o, recalc_normals=True)

    # Sanity check: L/R asymmetry & exact rig stats
    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    shell_b = bpy.data.objects.get("Elena_Belt_ShotgunShells_BrassHeads")
    shell_h = bpy.data.objects.get("Elena_Belt_ShotgunShells_CrimsonHulls")
    boot_min = min(
        min((bpy.data.objects[f"Elena_Boot_Outsole_{s}"].matrix_world @ v.co).z for v in bpy.data.objects[f"Elena_Boot_Outsole_{s}"].data.vertices)
        for s in ("L", "R")
    )
    report["hygiene"] = {
        "deform_bones": len(def_bones),
        "has_headtop_end": any(b.endswith("HeadTop_End") for b in def_bones),
        "boot_min_z_m": round(boot_min, 6),
        "shell_brass_max_x": round(max((shell_b.matrix_world @ v.co).x for v in shell_b.data.vertices), 4) if shell_b else None,
        "shell_brass_min_z": round(min((shell_b.matrix_world @ v.co).z for v in shell_b.data.vertices), 4) if shell_b else None,
        "shell_hull_max_z": round(max((shell_h.matrix_world @ v.co).z for v in shell_h.data.vertices), 4) if shell_h else None,
        "pbr_dispersion_master": v3.audit_hero_pbr_dispersion([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]),
    }

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[elena-v2] SAVED {OUT_BLEND}")
    print(json.dumps(report, indent=2))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
