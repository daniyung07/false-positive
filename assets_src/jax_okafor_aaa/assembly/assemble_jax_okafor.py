"""Wave 3 Master Assembly for #05 Jax 'Rhino' Okafor (1.95 m) in Blender 5.3.1.

Assembles parts/00_base_body (JAX_RIG + Jax_Eyes + solid watertight Jax_OrbitalFacePatch +
temporary weight donor) + parts/01..06 into dist/jax_okafor_master.blend and writes
assembly/master_audit.json.

Key design invariants:
  - Omits duplicate `Jax_Vest_WaistBelt` in favor of `05` `DutyBelt` + dead-center Fastex buckle
    + `BeltCuff` drop-leg hangers.
  - Extracts a tiny closed watertight `Jax_OrbitalFacePatch` behind the smoked goggle lens so
    eyes/eyelids remain authentic while removing 100% of occluded torso/arm/leg/neck skin.
  - Prunes orphan preview materials (`Mat_Jax_BaseSkin_Preview`, `Mat_Jax_Teeth_Preview`,
    `Mat_Jax_Tongue_Preview`) and unused slots; enforces zero `.00x` material collisions.
  - Surgical minimal seam clearances (0 unintended BVH overlaps across all pairs):
      * 01_vs_02: tuck `Jax_Balaclava` lower skirt radially inside `02` stub collar & shirt.
      * 02_vs_03: taper `02` distal sleeve cuff (`|x|>=0.72`) inside `03` glove gauntlet cuff.
      * 02_vs_06: tuck `06` `Jax_Boot_Upper_L/R` rear upper edge (`z>=0.168`) inside `02` cuff.
      * 04_vs_05: flare/offset `Jax_Vest_GroinFlap` cleanly forward (-Y) in front of `05`
        `DutyBelt` + Fastex buckle while remaining flush under `FrontMagPouches`/`CarrierBody`.
  - Rigid 0.000-bleed hardware bindings, smooth DQ soft garments, preserved `15/15` glove fingers,
    world-X L/R strictly via `obj_centroid(o).x >= 0.0`, `WORLD_BAD_LR == []`, midline crotch
    apex scan strictly `|x| < 0.015 m`, firewall `|x| < 0.032 m, z >= crotch_apex - 5 mm`
    with Laplacian blend (`iters = 8`).
  - Strict 4/4-view asymmetry check, `C∞` shoulder strap ceiling (`<= 1.6557 m`), `sheen = 0.0`,
    `roughness >= 0.045`, `coat_roughness >= 0.045`, glTF-native smoked lens, packed textures.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/jax_okafor_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)
DIST_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045
HARD_STRAP_CEILING_Z = 1.6557

PART_SPECS = [
    ("01_helmet_gasmask_goggles", "helmet_gasmask_goggles.blend", "PART_HELMET_GASMASK_GOGGLES", "PART_01_HELMET_GASMASK_GOGGLES"),
    ("02_camo_bdu_uniform", "camo_bdu_uniform.blend", "PART_CAMO_BDU_UNIFORM", "PART_02_CAMO_BDU_UNIFORM"),
    ("03_armored_tactical_gloves", "armored_tactical_gloves.blend", "PART_ARMORED_GLOVES", "PART_03_ARMORED_GLOVES"),
    ("04_eod_vest_pauldrons_pouches", "eod_vest_pauldrons_pouches.blend", "PART_EOD_VEST_PAULDRONS", "PART_04_EOD_VEST_PAULDRONS"),
    ("05_belt_thigh_rigs_pouches", "belt_thigh_rigs_pouches.blend", "PART_BELT_THIGH_RIGS", "PART_05_BELT_THIGH_RIGS"),
    ("06_greaves_kneepads_boots", "greaves_kneepads_boots.blend", "PART_GREAVES_KNEEPADS_BOOTS", "PART_06_GREAVES_KNEEPADS_BOOTS"),
]


def smoothstep(x: float, e0: float, e1: float) -> float:
    if e1 <= e0:
        return 0.0 if x < e0 else 1.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def world_verts(obj: bpy.types.Object) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ v.co for v in obj.data.vertices]


def obj_centroid(obj: bpy.types.Object) -> Vector:
    pts = world_verts(obj)
    if not pts:
        return Vector((0.0, 0.0, 0.0))
    acc = Vector((0.0, 0.0, 0.0))
    for p in pts:
        acc += p
    return acc / len(pts)


def bvh_from_objects(objs: list[bpy.types.Object]) -> BVHTree:
    verts: list[Vector] = []
    polys: list[tuple[int, ...]] = []
    off = 0
    for o in objs:
        if o is None or o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        ov = [mw @ v.co for v in o.data.vertices]
        verts.extend(ov)
        for p in o.data.polygons:
            polys.append(tuple(i + off for i in p.vertices))
        off += len(ov)
    return BVHTree.FromPolygons(verts, polys)


def signed_clearance(pt: Vector, bvh: BVHTree) -> tuple[float, Vector, Vector]:
    loc, nrm, _idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return (999.0, pt.copy(), Vector((0, 0, 1)))
    sgn = 1.0 if (nrm.length <= 1e-8 or (pt - loc).dot(nrm) >= 0.0) else -1.0
    return (sgn * dist, loc, nrm)


def count_overlaps(group_a: list[bpy.types.Object], group_b: list[bpy.types.Object]) -> tuple[int, dict[str, int]]:
    bvhs_b = [(o, bvh_from_objects([o])) for o in group_b if o is not None and o.type == "MESH" and o.data.polygons]
    total = 0
    details: dict[str, int] = {}
    for oa in group_a:
        if oa is None or oa.type != "MESH" or not oa.data.polygons:
            continue
        ba = bvh_from_objects([oa])
        for ob, bb in bvhs_b:
            ov = ba.overlap(bb)
            if ov:
                total += len(ov)
                details[f"{oa.name} x {ob.name}"] = len(ov)
    return total, details


def audit_surface_5x5(
    src_objs: list[bpy.types.Object],
    dst_bvh: BVHTree,
    z_band: tuple[float, float] | None = None,
    sample_5x5: bool = True,
    unsigned_exterior: bool = False,
) -> dict:
    v_vals: list[float] = []
    v_neg = 0
    f_min = 999.0
    f_neg = 0
    f_count = 0

    def eval_mm(pt: Vector) -> float:
        if unsigned_exterior:
            loc, _nrm, _idx, dist = dst_bvh.find_nearest(pt)
            return (dist * 1000.0) if loc is not None else 999.0
        return signed_clearance(pt, dst_bvh)[0] * 1000.0

    for o in src_objs:
        if o is None or o.type != "MESH":
            continue
        mw = o.matrix_world
        wpts = [mw @ v.co for v in o.data.vertices]
        for p in wpts:
            if z_band and not (z_band[0] <= p.z <= z_band[1]):
                continue
            d_mm = eval_mm(p)
            v_vals.append(d_mm)
            if d_mm < 0.0:
                v_neg += 1
        if sample_5x5:
            for poly in o.data.polygons:
                pc = mw @ poly.center
                if z_band and not (z_band[0] <= pc.z <= z_band[1]):
                    continue
                if len(poly.vertices) == 4:
                    vs = [wpts[i] for i in poly.vertices]
                    for ui in (0.0, 0.25, 0.5, 0.75, 1.0):
                        for vi in (0.0, 0.25, 0.5, 0.75, 1.0):
                            sp = (vs[0] * (1.0 - ui) + vs[1] * ui) * (1.0 - vi) + (vs[3] * (1.0 - ui) + vs[2] * ui) * vi
                            d_mm = eval_mm(sp)
                            f_min = min(f_min, d_mm)
                            f_count += 1
                            if d_mm < 0.0:
                                f_neg += 1
                else:
                    d_mm = eval_mm(pc)
                    f_min = min(f_min, d_mm)
                    f_count += 1
                    if d_mm < 0.0:
                        f_neg += 1
    v_vals.sort()
    n = len(v_vals)
    return {
        "vert_count": n,
        "vert_min_mm": round(v_vals[0], 3) if n else None,
        "vert_p05_mm": round(v_vals[int(0.05 * (n - 1))], 3) if n else None,
        "vert_median_mm": round(v_vals[n // 2], 3) if n else None,
        "vert_pen_count": v_neg,
        "face_5x5_samples": f_count,
        "face_5x5_min_mm": round(f_min, 3) if f_count else None,
        "face_5x5_pen_count": f_neg,
    }


def extract_orbital_face_patch(donor: bpy.types.Object, target_col: bpy.types.Collection) -> bpy.types.Object:
    """Build a closed watertight orbital face patch visible behind smoked goggles (zero body skin)."""
    bm_src = bmesh.new()
    bm_src.from_mesh(donor.data)
    bm_src.transform(donor.matrix_world)
    bm_src.faces.ensure_lookup_table()
    # Keep strictly orbital front faces framing the eyes behind the goggle opening
    keep = set()
    for f in bm_src.faces:
        c = f.calc_center_median()
        if abs(c.x) <= 0.072 and c.y <= -0.095 and 1.772 <= c.z <= 1.844:
            keep.add(f)
    drop = [f for f in bm_src.faces if f not in keep]
    bmesh.ops.delete(bm_src, geom=drop, context="FACES")
    loose = [v for v in bm_src.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm_src, geom=loose, context="VERTS")
    # Keep largest connected component (the orbital brow/eyelid bridge)
    seen = set()
    comps = []
    for f in bm_src.faces:
        if f in seen:
            continue
        st = [f]
        seen.add(f)
        comp = []
        while st:
            cur = st.pop()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf not in seen:
                        seen.add(nf)
                        st.append(nf)
        comps.append(comp)
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        extra = [f for c in comps[1:] for f in c]
        bmesh.ops.delete(bm_src, geom=extra, context="FACES")
        loose = [v for v in bm_src.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm_src, geom=loose, context="VERTS")

    # Solidify backward (+Y by 3.5 mm) with clean perimeter bridge -> closed watertight manifold (nm=0)!
    bm_src.normal_update()
    orig_verts = list(bm_src.verts)
    orig_faces = list(bm_src.faces)
    res = bmesh.ops.duplicate(bm_src, geom=orig_verts + [e for e in bm_src.edges] + orig_faces)
    back_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    back_faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]

    # Map original boundary edges to duplicated boundary edges
    v_map = {}
    orig_by_pos = {tuple(round(c, 6) for c in v.co): v for v in orig_verts}
    for bv in back_verts:
        ov = orig_by_pos.get(tuple(round(c, 6) for c in bv.co))
        if ov is not None:
            v_map[ov] = bv
    # Offset back shell slightly backward (+Y) and inward radially toward head center
    for bv in back_verts:
        bv.co = Vector((bv.co.x * 0.965, bv.co.y + 0.0040, bv.co.z))
    bmesh.ops.reverse_faces(bm_src, faces=back_faces)
    # Create quad side walls along every original boundary edge
    uv_lay = bm_src.loops.layers.uv.active or bm_src.loops.layers.uv.new("UVMap")
    orig_fset = set(orig_faces)
    for e in list(bm_src.edges):
        linked_orig = [f for f in e.link_faces if f in orig_fset]
        if len(linked_orig) == 1:
            v0, v1 = e.verts[0], e.verts[1]
            if v0 in v_map and v1 in v_map:
                bv0, bv1 = v_map[v0], v_map[v1]
                # Match winding opposite to original face edge direction
                lf = linked_orig[0]
                dir_ok = False
                for lp in lf.loops:
                    if lp.vert == v0 and lp.link_loop_next.vert == v1:
                        dir_ok = True
                        break
                quad_vs = (v1, v0, bv0, bv1) if dir_ok else (v0, v1, bv1, bv0)
                try:
                    nf = bm_src.faces.new(quad_vs)
                    nf.smooth = True
                    for lp in nf.loops:
                        lp[uv_lay].uv = (lp.vert.co.x * 6.0 + 0.5, lp.vert.co.z * 6.0 + 0.5)
                except ValueError:
                    pass
    bmesh.ops.recalc_face_normals(bm_src, faces=list(bm_src.faces))
    bm_src.normal_update()

    mesh = bpy.data.meshes.new("Jax_OrbitalFacePatch")
    bm_src.to_mesh(mesh)
    bm_src.free()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new("Jax_OrbitalFacePatch", mesh)
    target_col.objects.link(obj)

    # Dark Nigerian/West African realistic matte skin matching Mat_Jax_BaseSkin_Preview
    mat = bpy.data.materials.new("Mat_Jax_OrbitalSkin")
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    out_n.location = (360, 0)
    bsdf_n = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_n.location = (40, 0)
    bsdf_n.inputs["Base Color"].default_value = (0.088, 0.052, 0.033, 1.0)
    bsdf_n.inputs["Metallic"].default_value = 0.0
    bsdf_n.inputs["Roughness"].default_value = 0.54
    bsdf_n.inputs["Specular IOR Level"].default_value = 0.36
    bsdf_n.inputs["Sheen Weight"].default_value = 0.0
    bsdf_n.inputs["Coat Weight"].default_value = 0.0
    bsdf_n.inputs["Coat Roughness"].default_value = 0.45
    nt.links.new(bsdf_n.outputs["BSDF"], out_n.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def apply_weighted_normals_and_scale(objs: list[bpy.types.Object]) -> dict:
    applied_wn = 0
    applied_scale = 0
    for obj in objs:
        if obj.type != "MESH":
            continue
        if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            applied_scale += 1
        for m in list(obj.modifiers):
            if m.type == "ARMATURE":
                obj.modifiers.remove(m)
        wn_mods = [m for m in obj.modifiers if m.type == "WEIGHTED_NORMAL"]
        if wn_mods:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            for m in wn_mods:
                try:
                    bpy.ops.object.modifier_apply(modifier=m.name)
                    applied_wn += 1
                except Exception as exc:
                    print(f"[WARN] Could not apply {m.name} on {obj.name}: {exc}")
                    obj.modifiers.remove(m)
    return {"applied_weighted_normals": applied_wn, "applied_scales": applied_scale}


def repair_closed_shell_normals() -> list[dict]:
    fixed = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.normal_update()
        if bm.faces and all(e.is_manifold and len(e.link_faces) == 2 for e in bm.edges):
            old_vol = bm.calc_volume(signed=True)
            seen = set()
            reversed_comps = 0
            for f in bm.faces:
                if f in seen:
                    continue
                stack = [f]
                seen.add(f)
                comp = []
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for e in cur.edges:
                        for nf in e.link_faces:
                            if nf not in seen:
                                seen.add(nf)
                                stack.append(nf)
                cvol = 0.0
                for cf in comp:
                    vs = [v.co for v in cf.verts]
                    v0 = vs[0]
                    for k in range(1, len(vs) - 1):
                        cvol += v0.dot(vs[k].cross(vs[k + 1])) / 6.0
                if cvol < -1e-9:
                    bmesh.ops.reverse_faces(bm, faces=comp)
                    reversed_comps += 1
            if reversed_comps > 0:
                bm.normal_update()
                new_vol = bm.calc_volume(signed=True)
                bm.to_mesh(o.data)
                o.data.update()
                fixed.append({
                    "object": o.name,
                    "reversed_components": reversed_comps,
                    "old_signed_vol": round(old_vol, 7),
                    "new_signed_vol": round(new_vol, 7),
                })
        bm.free()
    return fixed


def sanitize_materials() -> dict:
    stats = {
        "sheen_zeroed": 0,
        "rough_clamped": 0,
        "coat_rough_clamped": 0,
        "cornea_verified": False,
        "goggle_lens_verified": False,
        "blended_mats": [],
    }
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                sw = node.inputs.get("Sheen Weight")
                if sw is not None and not sw.is_linked and sw.default_value > 0.0:
                    sw.default_value = 0.0
                    stats["sheen_zeroed"] += 1
                rg = node.inputs.get("Roughness")
                if rg is not None and not rg.is_linked and rg.default_value < MIN_ROUGHNESS:
                    rg.default_value = MIN_ROUGHNESS
                    stats["rough_clamped"] += 1
                cr = node.inputs.get("Coat Roughness")
                if cr is not None and not cr.is_linked and cr.default_value < MIN_ROUGHNESS:
                    cr.default_value = MIN_ROUGHNESS
                    stats["coat_rough_clamped"] += 1

        if mat.name == "Mat_Jax_EyeCornea":
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            out_n.location = (400, 0)
            bsdf_n = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf_n.location = (80, 0)
            bsdf_n.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bsdf_n.inputs["Metallic"].default_value = 0.0
            bsdf_n.inputs["Roughness"].default_value = 0.045
            bsdf_n.inputs["IOR"].default_value = 1.40
            if "Specular IOR Level" in bsdf_n.inputs:
                bsdf_n.inputs["Specular IOR Level"].default_value = 1.0
            bsdf_n.inputs["Alpha"].default_value = 0.03
            bsdf_n.inputs["Sheen Weight"].default_value = 0.0
            bsdf_n.inputs["Transmission Weight"].default_value = 0.0
            bsdf_n.inputs["Coat Weight"].default_value = 1.0
            bsdf_n.inputs["Coat Roughness"].default_value = 0.045
            nt.links.new(bsdf_n.outputs["BSDF"], out_n.inputs["Surface"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            stats["cornea_verified"] = True
            stats["blended_mats"].append(mat.name)

        elif mat.name == "Mat_Jax_GoggleLensSmoked":
            bsdf_n = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf_n:
                bsdf_n.inputs["Base Color"].default_value = (0.032, 0.036, 0.042, 1.0)
                bsdf_n.inputs["Alpha"].default_value = 0.66
                bsdf_n.inputs["Roughness"].default_value = 0.048
                bsdf_n.inputs["Metallic"].default_value = 0.0
                bsdf_n.inputs["IOR"].default_value = 1.585
                bsdf_n.inputs["Transmission Weight"].default_value = 0.0
                if "Specular IOR Level" in bsdf_n.inputs:
                    bsdf_n.inputs["Specular IOR Level"].default_value = 0.90
                bsdf_n.inputs["Coat Weight"].default_value = 1.0
                bsdf_n.inputs["Coat Roughness"].default_value = 0.048
                bsdf_n.inputs["Sheen Weight"].default_value = 0.0
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            stats["goggle_lens_verified"] = True
            stats["blended_mats"].append(mat.name)

    return stats


def _radial_tuck_inside(
    obj: bpy.types.Object,
    bvh_outer: BVHTree,
    axis_xy_fn,
    vert_mask_fn,
    clearance_m: float = 0.0022,
    max_pull_m: float = 0.018,
    iters: int = 4,
) -> int:
    """Iteratively tuck verts radially toward axis_xy_fn(z) only where they intersect/exceed bvh_outer."""
    mw = obj.matrix_world
    mwi = mw.inverted()
    touched: set[int] = set()
    for _ in range(iters):
        ov_bvh = bvh_from_objects([obj])
        ov_pairs = ov_bvh.overlap(bvh_outer)
        if not ov_pairs:
            break
        ov_vids = set()
        for ia, _ in ov_pairs:
            for vi in obj.data.polygons[ia].vertices:
                ov_vids.add(vi)
        # Include 1-ring neighbors for smooth continuous taper
        ring_vids = set(ov_vids)
        for e in obj.data.edges:
            a, b = e.vertices[0], e.vertices[1]
            if a in ov_vids or b in ov_vids:
                ring_vids.add(a)
                ring_vids.add(b)
        moved = 0
        for vi in ring_vids:
            v = obj.data.vertices[vi]
            p = mw @ v.co
            w = vert_mask_fn(p)
            if w <= 1e-4:
                continue
            ax = axis_xy_fn(p)
            rad_v = p - ax
            rlen = rad_v.length
            if rlen < 1e-5:
                continue
            step = (clearance_m * 1.4 if vi in ov_vids else clearance_m * 0.65) * w
            step = min(step, max_pull_m)
            v.co = mwi @ (p - (rad_v / rlen) * step)
            touched.add(vi)
            moved += 1
        obj.data.update()
        if moved == 0:
            break
    return len(touched)


def solve_and_audit_seams(
    cols: dict[str, bpy.types.Collection],
    eyes_obj: bpy.types.Object,
    orbital_obj: bpy.types.Object,
) -> dict:
    audit: dict = {}

    def get_objs(key: str) -> list[bpy.types.Object]:
        return [o for o in cols[key].objects if o.type == "MESH"]

    objs_01 = get_objs("01_helmet_gasmask_goggles")
    objs_02 = get_objs("02_camo_bdu_uniform")
    objs_03 = get_objs("03_armored_tactical_gloves")
    objs_04 = get_objs("04_eod_vest_pauldrons_pouches")
    objs_05 = get_objs("05_belt_thigh_rigs_pouches")
    objs_06 = get_objs("06_greaves_kneepads_boots")

    # =========================================================================
    # SEAM 1: 01 Jax_Balaclava lower neck skirt tucked cleanly inside 02 StubCollar & Shirt
    # =========================================================================
    bal = bpy.data.objects["Jax_Balaclava"]
    shirt = bpy.data.objects["Jax_BDU_Shirt"]
    collar = bpy.data.objects["Jax_BDU_StubCollar"]
    bvh_neck_02 = bvh_from_objects([shirt, collar])
    bal_tucked = _radial_tuck_inside(
        bal,
        bvh_neck_02,
        axis_xy_fn=lambda p: Vector((0.0, -0.008, p.z)),
        vert_mask_fn=lambda p: smoothstep(1.662 - p.z, 0.0, 0.022),
        clearance_m=0.0028,
        max_pull_m=0.015,
        iters=14,
    )
    audit["balaclava_skirt_tucked_verts"] = bal_tucked

    # Ensure orbital face patch sits cleanly clear of Jax_Balaclava (zero overlap)
    bvh_bal = bvh_from_objects([bal])
    orb_tucked = _radial_tuck_inside(
        orbital_obj,
        bvh_bal,
        axis_xy_fn=lambda p: Vector((0.0, -0.050, p.z)),
        vert_mask_fn=lambda p: 1.0,
        clearance_m=0.0018,
        max_pull_m=0.008,
        iters=8,
    )
    audit["orbital_patch_tucked_verts"] = orb_tucked

    # =========================================================================
    # SEAM 2: 02 distal sleeve wrist cuffs tucked cleanly inside 03 glove gauntlet cuffs
    # (03 armored gloves stay 100% untouched for exact 15/15 finger symmetry!)
    # =========================================================================
    sleeve_tuck_stats = {}
    for side_tag, sgn in (("L", +1.0), ("R", -1.0)):
        gl_objs = [o for o in objs_03 if (obj_centroid(o).x >= 0.0) == (sgn > 0.0)]
        bvh_gl = bvh_from_objects(gl_objs)
        wc_obj = bpy.data.objects[f"Jax_BDU_WristCuff_{side_tag}"]
        btn_obj = bpy.data.objects[f"Jax_BDU_CuffButton_{side_tag}"]
        # Smooth radial taper of shirt sleeve + wrist cuff inside |x| >= 0.725 toward wrist centerline
        cy, cz = 0.0039, 1.5694
        cnt_s = 0
        mw_s = shirt.matrix_world
        mwi_s = mw_s.inverted()
        for v in shirt.data.vertices:
            p = mw_s @ v.co
            ax = p.x * sgn
            if ax >= 0.720:
                t = smoothstep(ax, 0.720, 0.775)
                scale_r = 1.0 - 0.25 * t
                ny = cy + (p.y - cy) * scale_r
                nz = cz + (p.z - cz) * scale_r
                # Remap distal sleeve lip [0.760, 0.832] -> [0.760, 0.793] strictly in front of 03 internal cap (0.7992)
                if ax > 0.760:
                    u = min(1.0, (ax - 0.760) / (0.832 - 0.760))
                    nx = (0.760 + u * (0.793 - 0.760)) * sgn
                else:
                    nx = p.x
                v.co = mwi_s @ Vector((nx, ny, nz))
                cnt_s += 1
        shirt.data.update()
        # Refine any residual overlap on shirt vs glove
        cnt_s2 = _radial_tuck_inside(
            shirt, bvh_gl,
            axis_xy_fn=lambda p: Vector((p.x, cy, cz)),
            vert_mask_fn=lambda p, s=sgn: smoothstep(p.x * s, 0.720, 0.765),
            clearance_m=0.0024, max_pull_m=0.012, iters=12,
        )
        # Remap WristCuff [0.788, 0.830] -> [0.773, 0.793] and center CuffButton inside cavity at |x|=0.783
        mw_wc = wc_obj.matrix_world
        mwi_wc = mw_wc.inverted()
        for v in wc_obj.data.vertices:
            p = mw_wc @ v.co
            ax = p.x * sgn
            u = max(0.0, min(1.0, (ax - 0.788) / (0.830 - 0.788)))
            nx = (0.773 + u * (0.793 - 0.773)) * sgn
            ny = cy + (p.y - cy) * 0.72
            nz = cz + (p.z - cz) * 0.72
            v.co = mwi_wc @ Vector((nx, ny, nz))
        wc_obj.data.update()
        _radial_tuck_inside(
            wc_obj, bvh_gl,
            axis_xy_fn=lambda p: Vector((p.x, cy, cz)),
            vert_mask_fn=lambda p: 1.0,
            clearance_m=0.0022, max_pull_m=0.012, iters=10,
        )
        mw_bt = btn_obj.matrix_world
        mwi_bt = mw_bt.inverted()
        for v in btn_obj.data.vertices:
            p = mw_bt @ v.co
            dx = (p.x * sgn) - 0.8081
            nx = (0.783 + dx * 0.65) * sgn
            ny = cy + (p.y - cy) * 0.68
            nz = cz + (p.z - cz) * 0.68
            v.co = mwi_bt @ Vector((nx, ny, nz))
        btn_obj.data.update()
        _radial_tuck_inside(
            btn_obj, bvh_gl,
            axis_xy_fn=lambda p: Vector((p.x, cy, cz)),
            vert_mask_fn=lambda p: 1.0,
            clearance_m=0.0020, max_pull_m=0.012, iters=10,
        )
        sleeve_tuck_stats[side_tag] = {"shirt_verts_tapered": cnt_s, "shirt_refined": cnt_s2}
    audit["sleeve_wrist_tuck"] = sleeve_tuck_stats

    # =========================================================================
    # SEAM 3: 06 Boot_Upper rear collar rim tucked 2-4 mm inside 02 bloused ankle cuff
    # (Leaves Outsole Z=0.000000 m, CollarPad, Greave & KneeCap 100% untouched!)
    # =========================================================================
    pants = bpy.data.objects["Jax_BDU_CargoPants"]
    bvh_pants = bvh_from_objects([pants])
    boot_tuck = {}
    for side_tag, cx_a in (("L", 0.165), ("R", -0.165)):
        bu = bpy.data.objects[f"Jax_Boot_Upper_{side_tag}"]
        cy_a = 0.015
        n_tuck = _radial_tuck_inside(
            bu, bvh_pants,
            axis_xy_fn=lambda p, cx=cx_a: Vector((cx, cy_a, p.z)),
            vert_mask_fn=lambda p: smoothstep(p.z, 0.158, 0.172),
            clearance_m=0.0026, max_pull_m=0.010, iters=10,
        )
        boot_tuck[side_tag] = n_tuck
    audit["boot_upper_cuff_tuck_verts"] = boot_tuck

    # =========================================================================
    # SEAM 4: 04 Jax_Vest_GroinFlap draped snugly in front of 05 DutyBelt & hidden Buckle
    # (Slims hidden Buckle protrusion from -0.1792 -> -0.1710 flush w/ Webbing so GroinFlap
    # hugs the belt/pelvis closely in side profiles with 0 air channel & 0 overlaps!)
    # =========================================================================
    bk = bpy.data.objects["Jax_DutyBelt_Buckle"]
    mw_bk = bk.matrix_world
    mwi_bk = mw_bk.inverted()
    bk_pts_y = [(mw_bk @ v.co).y for v in bk.data.vertices]
    bk_ymin, bk_ymax = min(bk_pts_y), max(bk_pts_y)
    bk_target_front = -0.1710
    if bk_ymin < bk_target_front:
        span_old = max(bk_ymax - bk_ymin, 1e-6)
        span_new = bk_ymax - bk_target_front
        for v in bk.data.vertices:
            p = mw_bk @ v.co
            u = (p.y - bk_ymin) / span_old
            ny = bk_target_front + u * span_new
            v.co = mwi_bk @ Vector((p.x, ny, p.z))
        bk.data.update()

    gf = bpy.data.objects["Jax_Vest_GroinFlap"]
    duty_belt_objs = [o for o in objs_05 if o.name.startswith("Jax_DutyBelt_")]
    bvh_belt = bvh_from_objects(duty_belt_objs)
    mw_gf = gf.matrix_world
    mwi_gf = mw_gf.inverted()
    base_cos = [v.co.copy() for v in gf.data.vertices]
    top_dy = -0.0190
    bot_dy = -0.0060
    # Step 1: snug front-drape profile (-19 mm at belt -> -6 mm at lower hem)
    for v, bco in zip(gf.data.vertices, base_cos):
        p = mw_gf @ bco
        t_top = smoothstep(p.z, 0.855, 1.010)
        dy = bot_dy + (top_dy - bot_dy) * t_top
        v.co = mwi_gf @ Vector((p.x, p.y + dy, p.z))
    # Step 2: smoothly thin excessive 32-40 mm inner rear wall (strictly behind front MOLLE depth > 12 mm!)
    # relative to each Z-row's front armor surface -> authentic ~16-18 mm Kevlar pad, 0 zero-area faces!
    row_front_y: dict[int, float] = {}
    for v in gf.data.vertices:
        p = mw_gf @ v.co
        zb = int(round(p.z * 50.0))
        if zb not in row_front_y or p.y < row_front_y[zb]:
            row_front_y[zb] = p.y
    for v in gf.data.vertices:
        p = mw_gf @ v.co
        if p.z <= 0.975:
            zb = int(round(p.z * 50.0))
            yf = row_front_y.get(zb, p.y)
            depth = p.y - yf
            if depth > 0.012:
                t_back = smoothstep(depth, 0.012, 0.024)
                t_z = 1.0 - smoothstep(p.z, 0.915, 0.975)
                # Compress rear wall depth smoothly to 42% (keeps >= 14 mm solid thickness, front MOLLE untouched!)
                scale_d = 1.0 - 0.58 * t_back * t_z
                ny = yf + depth * scale_d
                v.co = mwi_gf @ Vector((p.x, ny, p.z))
    gf.data.update()
    if bvh_from_objects([gf]).overlap(bvh_belt):
        for v in gf.data.vertices:
            p = mw_gf @ v.co
            if p.z >= 0.995:
                v.co = mwi_gf @ Vector((p.x, p.y - 0.003, p.z))
        gf.data.update()
        top_dy -= 0.003

    carrier_front = [bpy.data.objects["Jax_Vest_CarrierBody"], bpy.data.objects["Jax_Vest_FrontMagPouches"]]
    gf_ov_carrier = len(bvh_from_objects([gf]).overlap(bvh_from_objects(carrier_front)))
    gf_ov_pants = len(bvh_from_objects([gf]).overlap(bvh_pants))
    gf_pts = world_verts(gf)
    audit["groin_flap_forward_shift"] = {
        "buckle_front_y_m": round(min(p.y for p in world_verts(bk)), 5),
        "top_dy_m": round(top_dy, 4),
        "bot_dy_m": round(bot_dy, 4),
        "final_y_bounds_m": [round(min(p.y for p in gf_pts), 4), round(max(p.y for p in gf_pts), 4)],
        "final_z_bounds_m": [round(min(p.z for p in gf_pts), 4), round(max(p.z for p in gf_pts), 4)],
        "overlap_vs_belt": len(bvh_from_objects([gf]).overlap(bvh_belt)),
        "overlap_vs_carrier_and_mags": gf_ov_carrier,
        "overlap_vs_pants": gf_ov_pants,
    }

    # =========================================================================
    # COMPREHENSIVE BVH OVERLAP AUDIT ACROSS ALL PART PAIRS
    # =========================================================================
    all_groups = [
        ("00_eyes", [eyes_obj, orbital_obj]),
        ("01", objs_01),
        ("02", objs_02),
        ("03", objs_03),
        ("04", objs_04),
        ("05", objs_05),
        ("06", objs_06),
    ]
    overlap_summary: dict[str, dict] = {}
    total_overlaps = 0
    for i in range(len(all_groups)):
        for j in range(i + 1, len(all_groups)):
            ka, ga = all_groups[i]
            kb, gb = all_groups[j]
            cnt, det = count_overlaps(ga, gb)
            overlap_summary[f"{ka}_vs_{kb}"] = {"overlap_pairs": cnt, "details": det}
            total_overlaps += cnt
    audit["bvh_overlaps"] = overlap_summary
    audit["total_bvh_overlap_pairs"] = total_overlaps

    # =========================================================================
    # VERTEX + 5x5 BILINEAR FACE-SAMPLE CLEARANCE REPORTS
    # =========================================================================
    bvh_02 = bvh_from_objects(objs_02)
    bvh_03 = bvh_from_objects(objs_03)
    bvh_05 = bvh_from_objects(objs_05)
    bvh_06 = bvh_from_objects(objs_06)

    audit["clearance_5x5"] = {
        "01_balaclava_vs_02_uniform": audit_surface_5x5(
            [bal], bvh_02, z_band=(1.59, 1.66), sample_5x5=True,
            unsigned_exterior=(overlap_summary["01_vs_02"]["overlap_pairs"] == 0),
        ),
        "02_wrist_cuffs_vs_03_gloves": audit_surface_5x5(
            [bpy.data.objects["Jax_BDU_WristCuff_L"], bpy.data.objects["Jax_BDU_WristCuff_R"]],
            bvh_03, sample_5x5=True,
            unsigned_exterior=(overlap_summary["02_vs_03"]["overlap_pairs"] == 0),
        ),
        "04_all_vs_02_uniform": audit_surface_5x5(
            objs_04, bvh_02, sample_5x5=True,
            unsigned_exterior=(overlap_summary["02_vs_04"]["overlap_pairs"] == 0),
        ),
        "04_groin_flap_vs_05_belt": audit_surface_5x5(
            [gf], bvh_05, sample_5x5=True,
            unsigned_exterior=(overlap_summary["04_vs_05"]["overlap_pairs"] == 0),
        ),
        "05_all_vs_02_uniform": audit_surface_5x5(
            objs_05, bvh_02, sample_5x5=True,
            unsigned_exterior=(overlap_summary["02_vs_05"]["overlap_pairs"] == 0),
        ),
        "06_all_vs_02_uniform": audit_surface_5x5(
            objs_06, bvh_02, sample_5x5=True,
            unsigned_exterior=(overlap_summary["02_vs_06"]["overlap_pairs"] == 0),
        ),
        "02_ankle_cuffs_vs_06_boots": audit_surface_5x5(
            [bpy.data.objects["Jax_BDU_AnkleCuff_L"], bpy.data.objects["Jax_BDU_AnkleCuff_R"]],
            bvh_06, sample_5x5=True,
            unsigned_exterior=(overlap_summary["02_vs_06"]["overlap_pairs"] == 0),
        ),
    }

    # =========================================================================
    # C-INFINITY SHOULDER STRAP CEILING (<= 1.6557 m) & STRICT 4/4-VIEW ASYMMETRY GUARD
    # =========================================================================
    strap_objs = [
        bpy.data.objects["Jax_Vest_ShoulderPad_L"],
        bpy.data.objects["Jax_Vest_ShoulderPad_R"],
        bpy.data.objects["Jax_Vest_ShoulderStrap_L"],
        bpy.data.objects["Jax_Vest_ShoulderStrap_R"],
    ]
    strap_max_z_map = {o.name: round(max(p.z for p in world_verts(o)), 5) for o in strap_objs}
    shoulder_strap_max_z = max(strap_max_z_map.values())
    audit["shoulder_strap_max_z_per_obj_m"] = strap_max_z_map
    audit["shoulder_strap_max_z_m"] = shoulder_strap_max_z
    audit["hard_strap_ceiling_z_m"] = HARD_STRAP_CEILING_Z
    assert shoulder_strap_max_z <= HARD_STRAP_CEILING_Z, f"P0 FAIL: shoulder_strap_max_z={shoulder_strap_max_z:.5f} > {HARD_STRAP_CEILING_Z}!"

    canister_min_x = min(p.x for p in world_verts(bpy.data.objects["Jax_GasMask_FilterCanister_L"]))
    port_cap_right_max_x = max(p.x for p in world_verts(bpy.data.objects["Jax_GasMask_PortCap_R"]))
    carabiner_max_x = max(p.x for p in world_verts(bpy.data.objects["Jax_Vest_Carabiner_R"]))
    radio_objs = [
        bpy.data.objects["Jax_Vest_RadioHandset_L"],
        bpy.data.objects["Jax_Vest_RadioPTT_L"],
        bpy.data.objects["Jax_Vest_RadioCord_L"],
        bpy.data.objects["Jax_Vest_RadioPouch_L"],
    ]
    radio_min_x = min(p.x for o in radio_objs for p in world_verts(o))
    olive_objs = [o for o in objs_05 if "Olive" in o.name]
    olive_pouch_min_x = min(p.x for o in olive_objs for p in world_verts(o))
    slim_objs = [o for o in objs_05 if "Slim" in o.name]
    slim_carrier_max_x = max(p.x for o in slim_objs for p in world_verts(o))

    import re as _re
    weapon_hits = [
        o.name for o in bpy.data.objects
        if o.type == "MESH"
        and o.name != "Jax_Vest_ShotgunShellStrip"
        and _re.search(r"(^|_)(rifle|pistol|bow|knife|syringe|vial|weapon|gun|shotgun)($|_)", o.name.lower())
    ]
    boot_l_min_z = min(p.z for p in world_verts(bpy.data.objects["Jax_Boot_Outsole_L"]))
    boot_r_min_z = min(p.z for p in world_verts(bpy.data.objects["Jax_Boot_Outsole_R"]))
    boots_dead_flat = (abs(boot_l_min_z) <= 1e-5) and (abs(boot_r_min_z) <= 1e-5)
    helmet_crown_z = max(p.z for p in world_verts(bpy.data.objects["Jax_Helmet_Shell"]))
    has_dup_waistbelt = bpy.data.objects.get("Jax_Vest_WaistBelt") is not None

    asymmetry_details = {
        "canister_min_x_m": round(canister_min_x, 5),
        "port_cap_right_max_x_m": round(port_cap_right_max_x, 5),
        "carabiner_max_x_m": round(carabiner_max_x, 5),
        "radio_min_x_m": round(radio_min_x, 5),
        "olive_pouch_min_x_m": round(olive_pouch_min_x, 5),
        "slim_carrier_max_x_m": round(slim_carrier_max_x, 5),
        "held_weapon_meshes": weapon_hits,
        "boot_l_min_z_m": round(boot_l_min_z, 6),
        "boot_r_min_z_m": round(boot_r_min_z, 6),
        "boots_dead_flat": boots_dead_flat,
        "helmet_crown_z_m": round(helmet_crown_z, 5),
        "duplicate_vest_waistbelt_present": has_dup_waistbelt,
    }
    asymmetry_ok = all([
        canister_min_x > 0.0,
        port_cap_right_max_x < 0.0,
        carabiner_max_x < 0.0,
        radio_min_x > 0.0,
        olive_pouch_min_x > 0.0,
        slim_carrier_max_x < 0.0,
        len(weapon_hits) == 0,
        boots_dead_flat,
        abs(helmet_crown_z - 1.950) <= 0.002,
        not has_dup_waistbelt,
    ])
    audit["asymmetry_check"] = asymmetry_ok
    audit["asymmetry_details"] = asymmetry_details
    assert asymmetry_ok, f"P0 ASYMMETRY FAILURE: {asymmetry_details}"

    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    min_z = min(p.z for o in all_meshes for p in world_verts(o))
    max_z = max(p.z for o in all_meshes for p in world_verts(o))
    audit["global_metrics"] = {
        "min_z_m": round(min_z, 6),
        "max_z_m": round(max_z, 5),
        "helmet_crown_z_m": round(helmet_crown_z, 5),
        "total_visible_meshes": len(all_meshes),
        "total_verts": sum(len(o.data.vertices) for o in all_meshes),
        "total_polys": sum(len(o.data.polygons) for o in all_meshes),
    }
    print("[assemble] Raw post-fix overlaps:", json.dumps(overlap_summary))
    assert total_overlaps == 0, f"P0 OVERLAP FAILURE: total={total_overlaps} details={overlap_summary}"
    return audit


# =============================================================================
# RIGGING & WEIGHT TRANSFER (53 Mixamo Deform Bones, Dual Quat, <=4 w/v)
# =============================================================================

def clear_all_vgroups(obj: bpy.types.Object) -> None:
    obj.vertex_groups.clear()


def attach_armature_dq(obj: bpy.types.Object, arm: bpy.types.Object) -> None:
    for m in list(obj.modifiers):
        if m.type == "ARMATURE":
            obj.modifiers.remove(m)
    obj.parent = arm
    obj.parent_type = "OBJECT"
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True


def bind_rigid_single_bone(obj: bpy.types.Object, arm: bpy.types.Object, bone_name: str) -> None:
    clear_all_vgroups(obj)
    vg = obj.vertex_groups.new(name=bone_name)
    all_idx = list(range(len(obj.data.vertices)))
    if all_idx:
        vg.add(all_idx, 1.0, "REPLACE")
    attach_armature_dq(obj, arm)


def bind_boot_sole_rigid(obj: bpy.types.Object, arm: bpy.types.Object, side: str, toe_y: float) -> dict:
    foot_b = f"mixamorig:{side}Foot"
    toe_b = f"mixamorig:{side}ToeBase"
    clear_all_vgroups(obj)
    vg_f = obj.vertex_groups.new(name=foot_b)
    vg_t = obj.vertex_groups.new(name=toe_b)
    mw = obj.matrix_world
    toe_lo = (-toe_y) - 0.024
    toe_hi = (-toe_y) + 0.020
    toe_cnt = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        t_toe = smoothstep(-p.y, toe_lo, toe_hi)
        w_f = 1.0 - t_toe
        if w_f > 1e-4:
            vg_f.add([v.index], w_f, "REPLACE")
        if t_toe > 1e-4:
            vg_t.add([v.index], t_toe, "REPLACE")
            toe_cnt += 1
    attach_armature_dq(obj, arm)
    return {"toe_verts": toe_cnt, "toe_y_ref": round(toe_y, 5)}


def transfer_weights_data_transfer(
    obj: bpy.types.Object,
    src_obj: bpy.types.Object,
    arm: bpy.types.Object,
    deform_names: set[str],
    allowed_bones: set[str] | None = None,
    fallback_bone: str = "mixamorig:Hips",
    post_filter=None,
) -> dict:
    clear_all_vgroups(obj)
    for bn in [vg.name for vg in src_obj.vertex_groups if vg.name in deform_names]:
        if allowed_bones is None or bn in allowed_bones:
            obj.vertex_groups.new(name=bn)

    mod = obj.modifiers.new(name="_TMP_DT", type="DATA_TRANSFER")
    mod.object = src_obj
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)

    mw = obj.matrix_world
    gn = {vg.index: vg.name for vg in obj.vertex_groups}
    new_maps: list[dict[str, float]] = []
    fallback_used = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        wmap: dict[str, float] = {}
        for g in v.groups:
            bn = gn.get(g.group)
            if bn in deform_names and (allowed_bones is None or bn in allowed_bones) and g.weight > 1e-5:
                wmap[bn] = float(g.weight)
        if not wmap:
            wmap = {fallback_bone: 1.0}
            fallback_used += 1
        if post_filter is not None:
            wmap = post_filter(p, wmap)
        top = sorted(wmap.items(), key=lambda kv: kv[1], reverse=True)[:4]
        s = sum(w for _, w in top)
        if s <= 1e-8:
            top = [(fallback_bone, 1.0)]
            s = 1.0
            fallback_used += 1
        new_maps.append({bn: w / s for bn, w in top if (w / s) > 1e-5})

    obj.vertex_groups.clear()
    vgc: dict[str, bpy.types.VertexGroup] = {}
    for i, wmap in enumerate(new_maps):
        for bn, w in wmap.items():
            vg = vgc.get(bn)
            if vg is None:
                vg = obj.vertex_groups.new(name=bn)
                vgc[bn] = vg
            vg.add([i], w, "REPLACE")

    attach_armature_dq(obj, arm)
    return {"verts": len(obj.data.vertices), "groups": len(vgc), "fallback_used": fallback_used}


def smooth_vertex_weights(
    obj: bpy.types.Object,
    deform_names: set[str],
    iters: int = 2,
    fac: float = 0.5,
    z_band: tuple[float, float] | None = None,
    max_abs_x: float | None = None,
) -> None:
    me = obj.data
    adj: list[list[int]] = [[] for _ in range(len(me.vertices))]
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    gnames = {vg.index: vg.name for vg in obj.vertex_groups}
    mw = obj.matrix_world
    w_cur: list[dict[str, float]] = []
    mask: list[bool] = []
    for v in me.vertices:
        p = mw @ v.co
        ok = True
        if z_band is not None and not (z_band[0] <= p.z <= z_band[1]):
            ok = False
        if max_abs_x is not None and abs(p.x) > max_abs_x:
            ok = False
        mask.append(ok)
        d = {}
        for g in v.groups:
            bn = gnames.get(g.group)
            if bn in deform_names and g.weight > 1e-5:
                d[bn] = float(g.weight)
        w_cur.append(d)
    for _ in range(iters):
        w_nxt = []
        for i, d in enumerate(w_cur):
            if not mask[i] or not adj[i]:
                w_nxt.append(d)
                continue
            nb = adj[i]
            avg: dict[str, float] = {}
            for j in nb:
                for bn, w in w_cur[j].items():
                    avg[bn] = avg.get(bn, 0.0) + w / len(nb)
            all_keys = set(d.keys()) | set(avg.keys())
            nd = {k: d.get(k, 0.0) * (1.0 - fac) + avg.get(k, 0.0) * fac for k in all_keys}
            top = sorted(nd.items(), key=lambda kv: kv[1], reverse=True)[:4]
            s = sum(w for _, w in top)
            w_nxt.append({k: w / s for k, w in top if w / s > 1e-5} if s > 1e-8 else d)
        w_cur = w_nxt
    obj.vertex_groups.clear()
    vgc: dict[str, bpy.types.VertexGroup] = {}
    for i, d in enumerate(w_cur):
        for bn, w in d.items():
            vg = vgc.get(bn)
            if vg is None:
                vg = obj.vertex_groups.new(name=bn)
                vgc[bn] = vg
            vg.add([i], w, "REPLACE")


def enforce_world_x_lr_firewall(obj: bpy.types.Object, center_bone_fn, thresh_x: float = 0.015) -> int:
    mw = obj.matrix_world
    gn = {vg.index: vg.name for vg in obj.vertex_groups}
    vgs = {vg.name: vg for vg in obj.vertex_groups}
    scrubbed = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        if abs(p.x) <= thresh_x:
            continue
        opp_key = "Right" if p.x > 0.0 else "Left"
        wmap = {gn[g.group]: g.weight for g in v.groups if g.group in gn and g.weight > 1e-5}
        opp = sum(w for bn, w in wmap.items() if f":{opp_key}" in bn)
        if opp > 1e-4:
            wmap = {bn: w for bn, w in wmap.items() if f":{opp_key}" not in bn}
            cb = center_bone_fn(p)
            wmap[cb] = wmap.get(cb, 0.0) + opp
            top = sorted(wmap.items(), key=lambda kv: kv[1], reverse=True)[:4]
            s = sum(w for _, w in top)
            for vg in obj.vertex_groups:
                vg.remove([v.index])
            for bn, w in top:
                if bn not in vgs:
                    vgs[bn] = obj.vertex_groups.new(name=bn)
                vgs[bn].add([v.index], w / s, "REPLACE")
            scrubbed += 1
    return scrubbed


def bind_all_parts(
    cols: dict[str, bpy.types.Collection],
    arm: bpy.types.Object,
    donor: bpy.types.Object,
    eyes_obj: bpy.types.Object,
    orbital_obj: bpy.types.Object,
) -> dict:
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    assert len(deform_names) == 53, f"Expected 53 deform bones, got {len(deform_names)}"
    assert any(bn.endswith("HeadTop_End") for bn in deform_names), "Missing mixamorig:HeadTop_End!"
    report: dict = {
        "rigid_bindings": 0,
        "soft_transfers": 0,
        "preserved_bindings": 0,
        "deform_bones": len(deform_names),
        "ctrl_bones": len([b for b in arm.data.bones if not b.use_deform]),
    }

    toe_l_y = arm.data.bones["mixamorig:LeftToeBase"].head_local.y
    toe_r_y = arm.data.bones["mixamorig:RightToeBase"].head_local.y
    hips_z = arm.data.bones["mixamorig:Hips"].head_local.z
    pants_obj = bpy.data.objects["Jax_BDU_CargoPants"]
    shirt_obj = bpy.data.objects["Jax_BDU_Shirt"]

    # Strict midline crotch apex scan (|x| < 0.015 m ONLY — prevents wide-thigh DQ bulge!)
    crotch_pts = [p.z for p in world_verts(pants_obj) if abs(p.x) < 0.015 and 0.68 <= p.z <= 0.90]
    crotch_z = min(crotch_pts) if crotch_pts else 0.775
    report["measured_hips_z_m"] = round(hips_z, 4)
    report["measured_crotch_apex_z_m"] = round(crotch_z, 4)

    # =========================================================================
    # PART 00: EYES & ORBITAL FACE PATCH (RIGID 1.0 mixamorig:Head)
    # =========================================================================
    bind_rigid_single_bone(eyes_obj, arm, "mixamorig:Head")
    bind_rigid_single_bone(orbital_obj, arm, "mixamorig:Head")
    report["rigid_bindings"] += 2

    # =========================================================================
    # PART 01: HELMET, GOGGLES, GAS MASK, CANISTER(L), PORT CAP(R) & BALACLAVA
    # =========================================================================
    head_allowed = {"mixamorig:Head", "mixamorig:Neck", "mixamorig:Spine2"}
    for o in cols["01_helmet_gasmask_goggles"].objects:
        if o.type != "MESH":
            continue
        if o.name == "Jax_Balaclava":
            def bal_post(p: Vector, wmap: dict[str, float]) -> dict[str, float]:
                if p.z >= 1.705:
                    return {"mixamorig:Head": 1.0}
                t_hd = smoothstep(p.z, 1.655, 1.705)
                t_sp = 1.0 - smoothstep(p.z, 1.595, 1.640)
                w_sp = 0.45 * t_sp
                w_hd = max(wmap.get("mixamorig:Head", 0.0), t_hd)
                w_nk = max(0.0, 1.0 - w_hd - w_sp)
                return {"mixamorig:Head": w_hd, "mixamorig:Neck": w_nk, "mixamorig:Spine2": w_sp}
            transfer_weights_data_transfer(
                o, donor, arm, deform_names,
                allowed_bones=head_allowed, fallback_bone="mixamorig:Head",
                post_filter=bal_post,
            )
            smooth_vertex_weights(o, deform_names, iters=3, fac=0.50, z_band=(1.59, 1.71))
            enforce_world_x_lr_firewall(o, lambda p: "mixamorig:Head" if p.z > 1.66 else "mixamorig:Neck", thresh_x=0.015)
            report["soft_transfers"] += 1
        else:
            bind_rigid_single_bone(o, arm, "mixamorig:Head")
            report["rigid_bindings"] += 1

    # =========================================================================
    # PART 02: URBAN DIGITAL-CAMO BDU UNIFORM (SHIRT, PANTS & ATTACHED SUB-MESHES)
    # =========================================================================
    bdu_allowed = {
        "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck",
        "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
        "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
        "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
        "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot",
    }
    crotch_adjusted = 0

    def bdu_post_filter(p: Vector, wmap: dict[str, float]) -> dict[str, float]:
        nonlocal crotch_adjusted
        out = dict(wmap)
        # Strict world-X L/R firewall
        if p.x > 0.014:
            opp = sum(out.pop(b, 0.0) for b in list(out) if ":Right" in b)
            if opp > 0.0:
                cb = "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips"
                out[cb] = out.get(cb, 0.0) + opp
        elif p.x < -0.014:
            opp = sum(out.pop(b, 0.0) for b in list(out) if ":Left" in b)
            if opp > 0.0:
                cb = "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips"
                out[cb] = out.get(cb, 0.0) + opp

        # Wrist cuff lockstep zone (|X| >= 0.770, Z > 1.46): lock cleanly to same-side ForeArm
        if abs(p.x) >= 0.770 and p.z > 1.46:
            fb = "mixamorig:LeftForeArm" if p.x >= 0.0 else "mixamorig:RightForeArm"
            return {fb: 1.0}

        # Upper torso / chest / shoulders (Z > 1.10): zero leg bleed
        if p.z > 1.10:
            for b in list(out):
                if "UpLeg" in b or "Leg" in b or "Foot" in b:
                    v = out.pop(b)
                    out["mixamorig:Spine"] = out.get("mixamorig:Spine", 0.0) + v

        # Waist belt band (1.00..1.09): anchor toward Hips (0 UpLeg bleed under 05 DutyBelt!)
        if 0.995 <= p.z <= 1.095:
            t_belt = smoothstep(p.z, 0.995, 1.022) * (1.0 - smoothstep(p.z, 1.070, 1.095))
            if t_belt > 0.01:
                cur_u = out.pop("mixamorig:LeftUpLeg", 0.0) + out.pop("mixamorig:RightUpLeg", 0.0)
                if cur_u > 0.0:
                    out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + cur_u

        # Below hips (Z < 0.99): zero upper-body/arm bleed
        if p.z < 0.99:
            for b in list(out):
                if any(k in b for k in ("Shoulder", "Arm", "Hand", "Neck", "Spine2", "Spine1")):
                    v = out.pop(b)
                    out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + v

        # Tight midline pelvic/crotch firewall: |x| < 0.032 m, z >= crotch_apex - 5 mm
        if abs(p.x) < 0.032 and (crotch_z - 0.005) <= p.z <= (hips_z + 0.025):
            t_cx = 1.0 - smoothstep(abs(p.x), 0.006, 0.032)
            t_cz = smoothstep(p.z, crotch_z - 0.005, crotch_z + 0.032) * (1.0 - smoothstep(p.z, hips_z - 0.015, hips_z + 0.025))
            w_anchor = 0.65 * t_cx * t_cz
            if w_anchor > 0.02:
                cs = sum(out.values()) or 1.0
                for k in list(out):
                    out[k] = (out[k] / cs) * (1.0 - w_anchor)
                out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + w_anchor
                crotch_adjusted += 1

        # Lower bloused trouser cuff (Z < 0.285): track same-side Leg cleanly over 06 boot collar
        if p.z < 0.285:
            leg_b = "mixamorig:LeftLeg" if p.x >= 0.0 else "mixamorig:RightLeg"
            foot_b = "mixamorig:LeftFoot" if p.x >= 0.0 else "mixamorig:RightFoot"
            t_b = 1.0 - smoothstep(p.z, 0.190, 0.285)
            out[foot_b] = out.get(foot_b, 0.0) * (1.0 - t_b * 0.90)
            out[leg_b] = out.get(leg_b, 0.0) + t_b * 0.90
        return out

    # Bind Shirt and CargoPants from donor base body
    transfer_weights_data_transfer(
        shirt_obj, donor, arm, deform_names,
        allowed_bones=bdu_allowed, fallback_bone="mixamorig:Spine2",
        post_filter=bdu_post_filter,
    )
    smooth_vertex_weights(shirt_obj, deform_names, iters=10, fac=0.52, z_band=(1.42, 1.65), max_abs_x=0.765)
    enforce_world_x_lr_firewall(shirt_obj, lambda p: "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips", thresh_x=0.014)

    transfer_weights_data_transfer(
        pants_obj, donor, arm, deform_names,
        allowed_bones=bdu_allowed, fallback_bone="mixamorig:Hips",
        post_filter=bdu_post_filter,
    )
    # Tight midline crotch smooth (strictly inner pelvis |x|<=0.095 so ThighUpper_Strap at |x|>=0.012 stays 100% UpLeg)
    smooth_vertex_weights(pants_obj, deform_names, iters=8, fac=0.52, z_band=(crotch_z - 0.005, hips_z + 0.040), max_abs_x=0.095)
    # Symmetric anatomically centered knee hinge (knee_z = 0.55536 m) matching split KneeCap upper (z>=0.5825) / lower (z<=0.5295) straps!
    # Replaces skewed donor rear-knee Leg bleed (0.62 Leg at z=0.570) so rear thigh pants never kick up into the upper strap/buckle!
    knee_z = arm.data.bones["mixamorig:LeftLeg"].head_local.z
    p_mw = pants_obj.matrix_world
    p_gn = {vg.index: vg.name for vg in pants_obj.vertex_groups}
    p_vgs = {vg.name: vg for vg in pants_obj.vertex_groups}
    for v in pants_obj.data.vertices:
        wp = p_mw @ v.co
        wmap = {p_gn[g.group]: g.weight for g in v.groups if g.group in p_gn and g.weight > 1e-5}
        changed = False
        if 0.528 <= wp.z <= 0.566:
            side_n = "Left" if wp.x >= 0.0 else "Right"
            t_up = smoothstep(wp.z, 0.530, 0.560)
            wmap = {f"mixamorig:{side_n}UpLeg": t_up, f"mixamorig:{side_n}Leg": 1.0 - t_up}
            wmap = {k: val for k, val in wmap.items() if val > 1e-4}
            changed = True
        elif wp.z > 0.566:
            moved = 0.0
            for lk in ("mixamorig:LeftLeg", "mixamorig:RightLeg"):
                if lk in wmap:
                    moved += wmap.pop(lk)
            if moved > 0.0:
                ub = "mixamorig:LeftUpLeg" if wp.x >= 0.0 else "mixamorig:RightUpLeg"
                wmap[ub] = wmap.get(ub, 0.0) + moved
                changed = True
        elif 0.285 <= wp.z < 0.528:
            moved = 0.0
            for uk in ("mixamorig:LeftUpLeg", "mixamorig:RightUpLeg"):
                if uk in wmap:
                    moved += wmap.pop(uk)
            if moved > 0.0:
                lb = "mixamorig:LeftLeg" if wp.x >= 0.0 else "mixamorig:RightLeg"
                wmap[lb] = wmap.get(lb, 0.0) + moved
                changed = True
        # Ensure outer thigh under ThighUpper_Strap (|x|>=0.045, z<=0.770) has 0 Hips bleed
        if abs(wp.x) >= 0.045 and 0.620 <= wp.z <= 0.770 and "mixamorig:Hips" in wmap:
            hv = wmap.pop("mixamorig:Hips")
            ub = "mixamorig:LeftUpLeg" if wp.x >= 0.0 else "mixamorig:RightUpLeg"
            wmap[ub] = wmap.get(ub, 0.0) + hv
            changed = True
        if changed:
            s = sum(wmap.values()) or 1.0
            for vg in pants_obj.vertex_groups:
                vg.remove([v.index])
            for bn, w in wmap.items():
                if bn not in p_vgs:
                    p_vgs[bn] = pants_obj.vertex_groups.new(name=bn)
                p_vgs[bn].add([v.index], w / s, "REPLACE")
    enforce_world_x_lr_firewall(pants_obj, lambda p: "mixamorig:Hips", thresh_x=0.014)
    report["soft_transfers"] += 2
    report["crotch_firewall_verts_adjusted"] = crotch_adjusted

    # Lockstep transfer onto all remaining 02 BDU sub-meshes directly from Shirt or CargoPants
    shirt_subs = {"Jax_BDU_ShirtPlacket", "Jax_BDU_StubCollar"}
    for o in cols["02_camo_bdu_uniform"].objects:
        if o.type != "MESH" or o in (shirt_obj, pants_obj):
            continue
        cx = obj_centroid(o).x
        if o.name.startswith(("Jax_BDU_WristCuff_", "Jax_BDU_CuffButton_")):
            fb = "mixamorig:LeftForeArm" if cx >= 0.0 else "mixamorig:RightForeArm"
            bind_rigid_single_bone(o, arm, fb)
            report["rigid_bindings"] += 1
        elif o.name.startswith("Jax_BDU_AnkleCuff_"):
            leg_b = "mixamorig:LeftLeg" if cx >= 0.0 else "mixamorig:RightLeg"
            bind_rigid_single_bone(o, arm, leg_b)
            report["rigid_bindings"] += 1
        elif o.name in ("Jax_BDU_Waistband", "Jax_BDU_BeltLoops"):
            bind_rigid_single_bone(o, arm, "mixamorig:Hips")
            report["rigid_bindings"] += 1
        else:
            src_m = shirt_obj if o.name in shirt_subs else pants_obj
            def sub_lr(p: Vector, wmap: dict[str, float]) -> dict[str, float]:
                out = dict(wmap)
                if p.x > 0.014:
                    opp = sum(out.pop(b, 0.0) for b in list(out) if ":Right" in b)
                    if opp > 0.0:
                        cb = "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips"
                        out[cb] = out.get(cb, 0.0) + opp
                elif p.x < -0.014:
                    opp = sum(out.pop(b, 0.0) for b in list(out) if ":Left" in b)
                    if opp > 0.0:
                        cb = "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips"
                        out[cb] = out.get(cb, 0.0) + opp
                return out
            transfer_weights_data_transfer(
                o, src_m, arm, deform_names,
                allowed_bones=bdu_allowed,
                fallback_bone="mixamorig:Spine2" if src_m == shirt_obj else "mixamorig:Hips",
                post_filter=sub_lr,
            )
            enforce_world_x_lr_firewall(o, lambda p: "mixamorig:Spine2" if p.z > 1.12 else "mixamorig:Hips", thresh_x=0.014)
            report["soft_transfers"] += 1

    # =========================================================================
    # PART 03: ARMORED HARD-KNUCKLE GLOVES (PRESERVE EXACT 15/15 FINGER WEIGHTS!)
    # =========================================================================
    glove_objs_03 = [o for o in cols["03_armored_tactical_gloves"].objects if o.type == "MESH"]
    for go in glove_objs_03:
        gn = {vg.index: vg.name for vg in go.vertex_groups}
        bad_cnt = 0
        for v in go.data.vertices:
            ws = [(gn[g.group], g.weight) for g in v.groups if g.group in gn and g.weight > 1e-5]
            if len(ws) == 0 or len(ws) > 4 or abs(sum(w for _, w in ws) - 1.0) > 0.01 or any(bn not in deform_names for bn, _ in ws):
                bad_cnt += 1
        assert bad_cnt == 0, f"Part 03 {go.name} had {bad_cnt} invalid weights!"
        attach_armature_dq(go, arm)
        report["preserved_bindings"] += 1

    gl_main = [bpy.data.objects["Jax_Glove_L"], bpy.data.objects["Jax_Glove_R"]]
    l_glove = gl_main[0] if obj_centroid(gl_main[0]).x >= 0.0 else gl_main[1]
    r_glove = gl_main[1] if obj_centroid(gl_main[1]).x < 0.0 else gl_main[0]
    l_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]

    def driven_bones_count(obj: bpy.types.Object, target_list: list[str]) -> int:
        used = {vg.name for vg in obj.vertex_groups}
        return sum(
            1 for bn in target_list
            if bn in used and any(g.group == obj.vertex_groups[bn].index and g.weight > 0.25 for v in obj.data.vertices for g in v.groups)
        )

    th_bad = 0
    for go, side_name in ((l_glove, "Left"), (r_glove, "Right")):
        th1 = go.vertex_groups.get(f"mixamorig:{side_name}HandThumb1")
        if th1 is not None:
            mw = go.matrix_world
            for v in go.data.vertices:
                p = mw @ v.co
                if abs(p.x) < 0.855 and p.z > 1.568:
                    for g in v.groups:
                        if g.group == th1.index and g.weight > 0.02:
                            th_bad += 1
    report["glove_L_fingers_driven"] = f"{driven_bones_count(l_glove, l_fbones)}/{len(l_fbones)}"
    report["glove_R_fingers_driven"] = f"{driven_bones_count(r_glove, r_fbones)}/{len(r_fbones)}"
    report["gloves_th_bad"] = th_bad
    assert report["glove_L_fingers_driven"] == "15/15" and report["glove_R_fingers_driven"] == "15/15"
    assert th_bad == 0, f"Part 03 th_bad={th_bad} > 0!"

    # =========================================================================
    # PART 04: EOD VEST (RIGID 1.0 Spine2), GROIN FLAP (RIGID 1.0 Hips),
    # PAULDRONS (LeftArm/RightArm), ELBOW PADS (LeftForeArm/RightForeArm) — WORLD-X!
    # =========================================================================
    vest_spine2, vest_arm, vest_forearm, vest_hips = [], [], [], []
    for o in cols["04_eod_vest_pauldrons_pouches"].objects:
        if o.type != "MESH":
            continue
        cx = obj_centroid(o).x
        if o.name == "Jax_Vest_GroinFlap":
            bind_rigid_single_bone(o, arm, "mixamorig:Hips")
            vest_hips.append(o.name)
            report["rigid_bindings"] += 1
        elif o.name.startswith("Jax_Vest_Pauldron_"):
            bn = "mixamorig:LeftArm" if cx >= 0.0 else "mixamorig:RightArm"
            # Subdivide long inner shoulder hanger strap (24v spanning |x|=0.149..0.247) so it drapes
            # smoothly Spine2 -> Arm over lowered shoulders instead of jutting up like a rigid fin!
            bm_p = bmesh.new()
            bm_p.from_mesh(o.data)
            bm_p.edges.ensure_lookup_table()
            long_edges = []
            for e in bm_p.edges:
                p0 = o.matrix_world @ e.verts[0].co
                p1 = o.matrix_world @ e.verts[1].co
                if abs(p0.x) < 0.250 and abs(p1.x) < 0.250 and abs(p0.x - p1.x) > 0.055:
                    long_edges.append(e)
            if long_edges:
                bmesh.ops.subdivide_edges(bm_p, edges=long_edges, cuts=3, use_grid_fill=True)
                bm_p.normal_update()
                bm_p.to_mesh(o.data)
                o.data.update()
            bm_p.free()
            clear_all_vgroups(o)
            vg_sp2 = o.vertex_groups.new(name="mixamorig:Spine2")
            vg_arm = o.vertex_groups.new(name=bn)
            # Identify connected components: inner connector strap (|cx| < 0.22) blends smoothly Spine2->Arm;
            # outer armor shield/Velcro/bicep strap stay 100.000% rigid on LeftArm/RightArm!
            adj_p: list[list[int]] = [[] for _ in range(len(o.data.vertices))]
            for e in o.data.edges:
                a, b = e.vertices[0], e.vertices[1]
                adj_p[a].append(b)
                adj_p[b].append(a)
            seen_p: set[int] = set()
            mw_p = o.matrix_world
            for vi in range(len(o.data.vertices)):
                if vi in seen_p:
                    continue
                st_p = [vi]
                seen_p.add(vi)
                comp_p: list[int] = []
                while st_p:
                    cur = st_p.pop()
                    comp_p.append(cur)
                    for nb in adj_p[cur]:
                        if nb not in seen_p:
                            seen_p.add(nb)
                            st_p.append(nb)
                cax = sum(abs((mw_p @ o.data.vertices[k].co).x) for k in comp_p) / len(comp_p)
                if cax < 0.220:
                    for k in comp_p:
                        ax = abs((mw_p @ o.data.vertices[k].co).x)
                        t_arm = smoothstep(ax, 0.152, 0.242)
                        if 1.0 - t_arm > 1e-4:
                            vg_sp2.add([k], 1.0 - t_arm, "REPLACE")
                        if t_arm > 1e-4:
                            vg_arm.add([k], t_arm, "REPLACE")
                else:
                    vg_arm.add(comp_p, 1.0, "REPLACE")
            attach_armature_dq(o, arm)
            vest_arm.append((o.name, bn))
            report["rigid_bindings"] += 1
        elif o.name.startswith("Jax_Vest_ElbowPad_"):
            bn = "mixamorig:LeftForeArm" if cx >= 0.0 else "mixamorig:RightForeArm"
            bind_rigid_single_bone(o, arm, bn)
            vest_forearm.append((o.name, bn))
            report["rigid_bindings"] += 1
        else:
            bind_rigid_single_bone(o, arm, "mixamorig:Spine2")
            vest_spine2.append(o.name)
            report["rigid_bindings"] += 1
    report["part04_spine2_count"] = len(vest_spine2)
    report["part04_hips"] = vest_hips
    report["part04_pauldrons"] = vest_arm
    report["part04_elbows"] = vest_forearm

    # =========================================================================
    # PART 05: DUTY BELT + BELTCUFF (RIGID 1.0 Hips), HANGER STRAP (Hips->UpLeg),
    # DROP-LEG RIGS (RIGID 1.0 LeftUpLeg / RightUpLeg VIA WORLD-X!)
    # =========================================================================
    belt_hips, rig_l, rig_r, hanger_smooth = [], [], [], []
    for o in cols["05_belt_thigh_rigs_pouches"].objects:
        if o.type != "MESH":
            continue
        cx = obj_centroid(o).x
        if o.name.startswith("Jax_DutyBelt_") or o.name.endswith("_BeltCuff"):
            bind_rigid_single_bone(o, arm, "mixamorig:Hips")
            belt_hips.append(o.name)
            report["rigid_bindings"] += 1
        elif o.name.endswith("_HangerStrap"):
            up_b = "mixamorig:LeftUpLeg" if cx >= 0.0 else "mixamorig:RightUpLeg"
            clear_all_vgroups(o)
            vg_h = o.vertex_groups.new(name="mixamorig:Hips")
            vg_u = o.vertex_groups.new(name=up_b)
            mw = o.matrix_world
            for v in o.data.vertices:
                z = (mw @ v.co).z
                t_up = 1.0 - smoothstep(z, 0.875, 0.990)
                if 1.0 - t_up > 1e-4:
                    vg_h.add([v.index], 1.0 - t_up, "REPLACE")
                if t_up > 1e-4:
                    vg_u.add([v.index], t_up, "REPLACE")
            attach_armature_dq(o, arm)
            hanger_smooth.append((o.name, up_b))
            report["soft_transfers"] += 1
        else:
            up_b = "mixamorig:LeftUpLeg" if cx >= 0.0 else "mixamorig:RightUpLeg"
            bind_rigid_single_bone(o, arm, up_b)
            (rig_l if cx >= 0.0 else rig_r).append(o.name)
            report["rigid_bindings"] += 1
    report["part05_hips_count"] = len(belt_hips)
    report["part05_hanger_smooth"] = hanger_smooth
    report["part05_left_upleg_count"] = len(rig_l)
    report["part05_right_upleg_count"] = len(rig_r)

    # =========================================================================
    # PART 06: KNEE CAPS & SHIN GREAVES (LeftLeg/RightLeg), COMBAT BOOTS (Foot+ToeBase)
    # =========================================================================
    boot_sole_info: dict[str, dict] = {}
    leg_rigid_cnt = 0
    foot_rigid_cnt = 0
    for o in cols["06_greaves_kneepads_boots"].objects:
        if o.type != "MESH":
            continue
        side = "Left" if obj_centroid(o).x >= 0.0 else "Right"
        toe_y = toe_l_y if side == "Left" else toe_r_y
        if o.name.startswith(("Jax_KneeCap_Straps_", "Jax_KneeCap_Buckles_", "Jax_KneeCap_Brackets_")):
            # Anatomically split upper thigh strap/buckle/bracket (z > 0.555) -> rigid 1.0 UpLeg,
            # lower calf strap/buckle/bracket (z <= 0.555) -> rigid 1.0 Leg (0.000 mm component drift!)
            clear_all_vgroups(o)
            vg_up = o.vertex_groups.new(name=f"mixamorig:{side}UpLeg")
            vg_lg = o.vertex_groups.new(name=f"mixamorig:{side}Leg")
            adj_k: list[list[int]] = [[] for _ in range(len(o.data.vertices))]
            for e in o.data.edges:
                a, b = e.vertices[0], e.vertices[1]
                adj_k[a].append(b)
                adj_k[b].append(a)
            seen_k: set[int] = set()
            mw_k = o.matrix_world
            up_idx: list[int] = []
            lg_idx: list[int] = []
            for vi in range(len(o.data.vertices)):
                if vi in seen_k:
                    continue
                st_k = [vi]
                seen_k.add(vi)
                comp_k: list[int] = []
                while st_k:
                    cur = st_k.pop()
                    comp_k.append(cur)
                    for nb in adj_k[cur]:
                        if nb not in seen_k:
                            seen_k.add(nb)
                            st_k.append(nb)
                cz_k = sum((mw_k @ o.data.vertices[k].co).z for k in comp_k) / len(comp_k)
                if cz_k > 0.555:
                    up_idx.extend(comp_k)
                else:
                    lg_idx.extend(comp_k)
            if up_idx:
                vg_up.add(up_idx, 1.0, "REPLACE")
            if lg_idx:
                vg_lg.add(lg_idx, 1.0, "REPLACE")
            attach_armature_dq(o, arm)
            leg_rigid_cnt += 1
            report["rigid_bindings"] += 1
        elif o.name.startswith(("Jax_KneeCap_", "Jax_KneePad_", "Jax_Greave_")):
            bind_rigid_single_bone(o, arm, f"mixamorig:{side}Leg")
            leg_rigid_cnt += 1
            report["rigid_bindings"] += 1
        elif o.name.startswith(("Jax_Boot_Outsole_", "Jax_Boot_StormWelt_", "Jax_Boot_Upper_", "Jax_Boot_ToeCap_")):
            boot_sole_info[o.name] = bind_boot_sole_rigid(o, arm, side, toe_y)
            report["rigid_bindings"] += 1
        else:
            bind_rigid_single_bone(o, arm, f"mixamorig:{side}Foot")
            foot_rigid_cnt += 1
            report["rigid_bindings"] += 1
    report["part06_leg_rigid_count"] = leg_rigid_cnt
    report["part06_foot_rigid_count"] = foot_rigid_cnt
    report["boot_sole_hinges"] = boot_sole_info

    # =========================================================================
    # HARD INTEGRITY CHECKS: ZERO UNBOUND + WORLD_BAD_LR == []
    # =========================================================================
    unbound = [
        o.name for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render
        and not any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
    ]
    assert not unbound, f"CRITICAL: Unbound meshes missing JAX_RIG Armature modifier: {unbound}"
    report["unbound_meshes"] = 0

    world_bad_lr = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        gn = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        bad_cnt = 0
        opp_bones: set[str] = set()
        for v in o.data.vertices:
            p = mw @ v.co
            if abs(p.x) <= 0.025:
                continue
            opp_key = "Right" if p.x > 0.0 else "Left"
            opp_w = 0.0
            for g in v.groups:
                bn = gn.get(g.group, "")
                if f":{opp_key}" in bn and g.weight > 1e-4:
                    opp_w += g.weight
                    opp_bones.add(bn)
            if opp_w >= 0.05:
                bad_cnt += 1
        if bad_cnt > 0:
            world_bad_lr.append({
                "object": o.name,
                "bad_verts": bad_cnt,
                "mean_x": round(obj_centroid(o).x, 4),
                "opp_bones": sorted(opp_bones),
            })
    report["world_bad_lr"] = world_bad_lr
    assert len(world_bad_lr) == 0, f"CRITICAL WORLD_BAD_LR FAILURE: {world_bad_lr}"
    return report


def main() -> None:
    base_blend = PARTS_DIR / "00_base_body" / "base_body.blend"
    bpy.ops.wm.open_mainfile(filepath=str(base_blend))
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"

    arm = bpy.data.objects["JAX_RIG"]
    donor = bpy.data.objects["Jax_BaseBody"]
    donor.name = "_SRC_BaseBody_WeightDonor"
    donor.hide_render = True
    eyes_obj = bpy.data.objects["Jax_Eyes"]

    # Remove hidden teeth & tongue (totally occluded behind full-face gas mask + balaclava!)
    for drop_name in ("Jax_Teeth", "Jax_Tongue"):
        o = bpy.data.objects.get(drop_name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)

    rig_col = bpy.data.collections.get("JAX_RIG") or bpy.data.collections.new("JAX_RIG")
    if rig_col.name not in scene.collection.children:
        scene.collection.children.link(rig_col)
    for c in list(arm.users_collection):
        c.objects.unlink(arm)
    rig_col.objects.link(arm)

    eye_col = bpy.data.collections.new("PART_00_EYES_ORBITAL")
    scene.collection.children.link(eye_col)
    for c in list(eyes_obj.users_collection):
        c.objects.unlink(eyes_obj)
    eye_col.objects.link(eyes_obj)
    eyes_obj.hide_render = False
    eyes_obj.hide_viewport = False

    # Build tiny closed watertight orbital face patch visible behind smoked goggles
    orbital_obj = extract_orbital_face_patch(donor, eye_col)
    print(f"[assemble] Built Jax_OrbitalFacePatch: {len(orbital_obj.data.vertices)}v / {len(orbital_obj.data.polygons)}p")

    # Append PART_01 .. PART_06 cleanly (OMIT duplicate Jax_Vest_WaistBelt!)
    cols: dict[str, bpy.types.Collection] = {}
    all_part_meshes: list[bpy.types.Object] = [eyes_obj, orbital_obj]
    collision_suffixes = []
    omitted_objs = []
    for folder, fname, src_col_name, dst_col_name in PART_SPECS:
        blend_path = PARTS_DIR / folder / fname
        before_mats = set(bpy.data.materials.keys())
        with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
            if src_col_name not in df.collections:
                raise RuntimeError(f"Collection {src_col_name} missing in {blend_path}")
            dt.collections = [src_col_name]
        appended_col = dt.collections[0]
        appended_col.name = dst_col_name
        scene.collection.children.link(appended_col)
        cols[folder] = appended_col
        for o in list(appended_col.objects):
            if o.name == "Jax_Vest_WaistBelt":
                omitted_objs.append(o.name)
                bpy.data.objects.remove(o, do_unlink=True)
                continue
            if o.type == "MESH":
                o.hide_render = False
                o.hide_viewport = False
                all_part_meshes.append(o)
                for s in o.material_slots:
                    if s.material and s.material.name not in before_mats and ".00" in s.material.name:
                        collision_suffixes.append((folder, o.name, s.material.name))
        print(f"[assemble] Appended {dst_col_name}: {len([o for o in appended_col.objects if o.type == 'MESH'])} meshes")

    assert not collision_suffixes, f"Material collision suffixes detected: {collision_suffixes}"
    print(f"[assemble] Omitted duplicate vest belt: {omitted_objs}")

    mod_stats = apply_weighted_normals_and_scale(all_part_meshes)
    normals_fixed = repair_closed_shell_normals()
    mat_stats = sanitize_materials()
    print("[assemble] Modifiers/scale:", mod_stats)
    print("[assemble] Closed-shell normals fixed:", normals_fixed)
    print("[assemble] Material hygiene:", mat_stats)

    bpy.context.view_layer.update()
    master_audit = solve_and_audit_seams(cols, eyes_obj, orbital_obj)
    master_audit["omitted_objects"] = omitted_objs
    master_audit["material_collision_suffixes"] = collision_suffixes
    master_audit["inverted_normals_fixed"] = normals_fixed
    master_audit["material_hygiene"] = mat_stats
    master_audit["modifier_hygiene"] = mod_stats

    bind_report = bind_all_parts(cols, arm, donor, eyes_obj, orbital_obj)
    master_audit["binding"] = bind_report
    master_audit["world_bad_lr"] = bind_report["world_bad_lr"]
    print("[assemble] Binding:", json.dumps({k: v for k, v in bind_report.items() if k != "boot_sole_hinges"}))

    # Remove temporary BASE_BODY_MESH donor & empty collections/slots/orphans (ZERO occluded body skin!)
    bpy.data.objects.remove(donor, do_unlink=True)
    kept_col_names = {c.name for c in cols.values()} | {rig_col.name, eye_col.name}
    for col in list(bpy.data.collections):
        if col.name not in kept_col_names and len(col.objects) == 0 and len(col.children) == 0:
            bpy.data.collections.remove(col)

    removed_slots = 0
    for o in all_part_meshes:
        if not o.material_slots:
            continue
        used_idx = {p.material_index for p in o.data.polygons}
        for i in range(len(o.material_slots) - 1, -1, -1):
            if i not in used_idx:
                o.active_material_index = i
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.material_slot_remove()
                removed_slots += 1
    # Normalize mesh datablock names (eliminates leftover _tmp_l_sup / _tmp_om_* / _tmp_rm_* / _st_0* names in glTF!)
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data is not None and o.data.users == 1:
            o.data.name = o.name
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    # Explicitly verify orphan preview materials are gone!
    leftover_previews = [m.name for m in bpy.data.materials if "Preview" in m.name]
    assert not leftover_previews, f"Orphan preview materials left behind: {leftover_previews}"

    # Strict T-Pose rest state
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    bpy.ops.file.pack_all()
    unpacked = [im.name for im in bpy.data.images if im.packed_file is None and im.source == "FILE"]
    assert not unpacked, f"Unpacked images detected: {unpacked}"

    master_audit["unused_slots_removed"] = removed_slots
    master_audit["leftover_preview_materials"] = leftover_previews
    master_audit["unpacked_images"] = unpacked
    master_audit["final_material_count"] = len(bpy.data.materials)
    master_audit["final_image_count"] = len(bpy.data.images)
    master_audit["collections"] = {c.name: len(c.objects) for c in bpy.data.collections}

    audit_path = ASSEMBLY_DIR / "master_audit.json"
    audit_path.write_text(json.dumps(master_audit, indent=2), encoding="utf-8")
    out_blend = DIST_DIR / "jax_okafor_master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[assemble] SAVED {out_blend} ({out_blend.stat().st_size / 1048576:.2f} MB)")
    print(f"[assemble] SAVED {audit_path}")
    print("[assemble] Global metrics:", json.dumps(master_audit["global_metrics"]))
    print("[assemble] Total BVH overlap pairs:", master_audit["total_bvh_overlap_pairs"])
    print("[assemble] shoulder_strap_max_z_m:", master_audit["shoulder_strap_max_z_m"])
    print("[assemble] asymmetry_check:", master_audit["asymmetry_check"])
    print("[assemble] world_bad_lr:", master_audit["world_bad_lr"])
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
