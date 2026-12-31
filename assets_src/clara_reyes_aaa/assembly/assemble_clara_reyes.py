"""Wave 3 Master Assembly for Dr. Clara 'Catalyst' Reyes (1.70 m) in Blender 5.3.1.

Assembles parts/00_base_body (CLARA_RIG + temporary weight donor) + parts/01..08 into
dist/clara_reyes_master.blend with:
  - Zero cross-part material name collisions (base preview eyes/teeth/tongue purged first)
  - Outward normal verification & repair on every closed shell (e.g. Clara_Teeth)
  - Vertex + 5x5 bilinear face-sample + exact BVHTree.overlap() clearance solver across ALL
    Clara interfaces (coat/lapels under harness, respirator over collar/neck, backpack & straps
    over coat/harness, coat skirt over pants/cargo/thigh straps, pants cuffs tucked in boots,
    kneepads over pants, forearms tucked in gloves, covered lower-neck skin radial pull)
  - Automated 3-of-4-view asymmetry verification (qa/README.md #98)
  - Authoritative 53-bone Mixamo + 14-CTRL rig binding (Dual Quat, <=4 normalized weights/vert,
    rigid gear firewalls, L->R mirrored arms/gloves 15/15 fingers, DQ pelvic crotch firewall,
    smooth thigh/pelvis coat skirt weights, ball-of-foot ToeBase hinge)
  - Zero duplicate naked inner skin (weight donor removed after transfer)
  - Strict Blender 5.3.1 hygiene: scale=(1,1,1), sheen=0.0, roughness>=0.045,
    coat_roughness>=0.045, dark-alpha BLENDED cornea & glass, packed textures, zero orphans.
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
from mathutils.kdtree import KDTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/clara_reyes_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)
DIST_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045

PART_SPECS = [
    ("01_head_hair_neck", "head_hair_neck.blend", "PART_HEAD_HAIR_NECK", "PART_01_HEAD_HAIR_NECK"),
    ("02_scrubs_labcoat_arms", "scrubs_labcoat_arms.blend", "PART_SCRUBS_LABCOAT_ARMS", "PART_02_SCRUBS_LABCOAT_ARMS"),
    ("03_hands_gloves", "hands_gloves.blend", "PART_HANDS_GLOVES", "PART_03_HANDS_GLOVES"),
    ("04_respirator_harness", "respirator_harness.blend", "PART_RESPIRATOR_HARNESS", "PART_04_RESPIRATOR_HARNESS"),
    ("05_med_backpack", "med_backpack.blend", "PART_MED_BACKPACK", "PART_05_MED_BACKPACK"),
    ("06_tactical_pants", "tactical_pants.blend", "PART_TACTICAL_PANTS", "PART_06_TACTICAL_PANTS"),
    ("07_kneepads_straps", "kneepads_straps.blend", "PART_KNEEPADS_STRAPS", "PART_07_KNEEPADS_STRAPS"),
    ("08_combat_boots", "combat_boots.blend", "PART_COMBAT_BOOTS", "PART_08_COMBAT_BOOTS"),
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


def translate_obj_verts(obj: bpy.types.Object, delta: Vector) -> None:
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mw = obj.matrix_world
    mwi = mw.inverted()
    for v in obj.data.vertices:
        v.co = mwi @ ((mw @ v.co) + delta)
    obj.data.update()


def bvh_from_objects(objs: list[bpy.types.Object], outer_axis_xy: tuple[float, float] | None = None) -> BVHTree:
    """Build combined world-space BVHTree. If outer_axis_xy is set, keep only radially outward polygons."""
    verts = []
    polys = []
    off = 0
    for o in objs:
        if o is None or o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        m3 = mw.to_3x3()
        ov = [mw @ v.co for v in o.data.vertices]
        kept = []
        if outer_axis_xy is None:
            kept = [tuple(i + off for i in p.vertices) for p in o.data.polygons]
        else:
            ax, ay = outer_axis_xy
            for p in o.data.polygons:
                c = mw @ p.center
                n = (m3 @ p.normal)
                rad = Vector((c.x - ax, c.y - ay, 0.0))
                if rad.length < 1e-4 or n.dot(rad) >= -0.05 * n.length * rad.length:
                    kept.append(tuple(i + off for i in p.vertices))
        if kept:
            verts.extend(ov)
            polys.extend(kept)
            off += len(ov)
    return BVHTree.FromPolygons(verts, polys)


def signed_clearance(pt: Vector, bvh: BVHTree) -> tuple[float, Vector, Vector]:
    loc, nrm, _idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return (999.0, pt.copy(), Vector((0, 0, 1)))
    if nrm.length > 1e-8:
        sgn = 1.0 if (pt - loc).dot(nrm) >= 0.0 else -1.0
    else:
        sgn = 1.0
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
    """Audit vertex + 5x5 bilinear face-sample clearances against dst_bvh."""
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
        "vert_min_mm": round(v_vals[0], 2) if n else None,
        "vert_p05_mm": round(v_vals[int(0.05 * (n - 1))], 2) if n else None,
        "vert_median_mm": round(v_vals[n // 2], 2) if n else None,
        "vert_pen_count": v_neg,
        "face_5x5_samples": f_count,
        "face_5x5_min_mm": round(f_min, 2) if f_count else None,
        "face_5x5_pen_count": f_neg,
    }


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
        "glass_blended": [],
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

        if mat.name == "Mat_Clara_EyeCornea":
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

        # Ensure glass & translucent PVC/fluid materials are explicitly BLENDED
        if mat.name in (
            "Mat_Clara_VialGlass",
            "Mat_Clara_Watch_Glass",
            "Mat_BP_IV_Bag_PVC",
            "Mat_BP_IV_Saline_Fluid",
            "Mat_BP_IV_Tubing_Vinyl",
            "Mat_BP_ReagentBottle_Clear",
            "Mat_BP_Reagent_Fluid",
            "Mat_BP_Vial_Glass",
        ):
            if hasattr(mat, "surface_render_method") and mat.surface_render_method != "BLENDED":
                mat.surface_render_method = "BLENDED"
                stats["glass_blended"].append(mat.name)
    return stats


def torso_center_y(z: float) -> float:
    """Smooth centerline Y(z) of Clara's torso/pelvis from Z=0.56 to Z=1.44."""
    if z >= 1.32:
        return 0.018
    if z >= 1.15:
        t = smoothstep(z, 1.15, 1.32)
        return -0.010 * (1.0 - t) + 0.018 * t
    if z >= 0.95:
        t = smoothstep(z, 0.95, 1.15)
        return 0.012 * (1.0 - t) + (-0.010) * t
    return 0.016


def coat_smooth_displacement(p: Vector) -> Vector:
    """Continuous 3D radial displacement field for LabCoat_Body (cinches waist/chest under harness, sleek A-line skirt over pants)."""
    yc = torso_center_y(p.z)
    dx = p.x
    dy = p.y - yc
    r = math.hypot(dx, dy)
    if r < 1e-4:
        return Vector((0.0, 0.0, 0.0))
    ux, uy = dx / r, dy / r

    # 1. Harness mid-torso cinch (Z in [0.97, 1.41]) — pulls loose coat snugly toward scrubs under harness!
    t_cinch_lo = smoothstep(p.z, 0.960, 1.030)
    t_cinch_hi = 1.0 - smoothstep(p.z, 1.340, 1.425)
    t_cinch = t_cinch_lo * t_cinch_hi

    disp_x = 0.0
    disp_y = 0.0
    disp_z = 0.0

    if t_cinch > 1e-4:
        t_waist = smoothstep(p.z, 0.97, 1.04) * (1.0 - smoothstep(p.z, 1.21, 1.30))
        # Lateral X pull (~15mm at waist sides under harness panels)
        pull_x = (0.015 * t_waist + 0.005 * (1.0 - t_waist)) * t_cinch
        # Back +Y gentler pull (~11mm at lumbar so waist->hem stays a smooth gravity A-line!)
        pull_back = (0.011 * t_waist + 0.005 * (1.0 - t_waist)) * t_cinch if dy > 0.0 else 0.0
        # Front -Y gentle pull (~6mm under front MOLLE/vials)
        pull_front = (0.006 * t_waist + 0.004 * (1.0 - t_waist)) * t_cinch if dy < 0.0 else 0.0
        disp_x -= ux * pull_x * abs(ux)
        if dy > 0.0:
            disp_y -= uy * pull_back * abs(uy)
        else:
            disp_y -= uy * pull_front * abs(uy)

    # 2. Lower coat skirt sleek gravity-draped A-line (Z < 0.96 down to 0.56):
    # ZERO artificial rear hip bustle! Keep rear Y flat (~0.150..0.158m) while flaring ONLY lateral/front over cargo & thigh straps,
    # and gently flattening the inward X=0 gluteal center-vent pucker so rear drape reads clean & crisp!
    t_skirt = 1.0 - smoothstep(p.z, 0.875, 0.965)
    if t_skirt > 1e-4:
        t_mid_skirt = smoothstep(p.z, 0.56, 0.64) * (1.0 - smoothstep(p.z, 0.84, 0.93))
        # Lateral & front-thigh flare (clears Left cargo pocket & Right upper thigh buckle cleanly)
        t_not_rear = 1.0 - smoothstep(dy, 0.02, 0.09)
        flare_lat = (0.009 + 0.006 * t_mid_skirt) * t_skirt
        disp_x += ux * flare_lat
        disp_y += uy * flare_lat * t_not_rear
        # Flatten inward X=0 gluteal cleft pucker (Z=0.72..0.94, Y>0.06, |X|<0.065) cleanly into smooth A-line!
        t_cleft_x = 1.0 - smoothstep(abs(p.x), 0.014, 0.068)
        t_cleft_z = smoothstep(p.z, 0.66, 0.78) * (1.0 - smoothstep(p.z, 0.89, 0.96))
        t_rear_side = smoothstep(dy, 0.04, 0.10)
        disp_y += 0.020 * t_cleft_x * t_cleft_z * t_rear_side
        # Subtly relax original protruding rear glute bulge around Z=0.80..0.93 (|X|>0.04) inward -4mm for crisp A-line!
        t_bustle_relax = smoothstep(p.z, 0.76, 0.86) * (1.0 - smoothstep(p.z, 0.91, 0.97)) * smoothstep(abs(p.x), 0.04, 0.10) * t_rear_side
        disp_y -= 0.005 * t_bustle_relax

    # 3. Upper shoulder/clavicle tuck under Harness_ShoulderPad_L/R (Z=1.35..1.445, |X|=0.055..0.155)
    t_sh = smoothstep(p.z, 1.345, 1.405) * smoothstep(abs(p.x), 0.050, 0.080) * (1.0 - smoothstep(abs(p.x), 0.135, 0.165))
    if t_sh > 1e-4:
        disp_z -= 0.0095 * t_sh
        if dy > 0.02:
            disp_y -= 0.004 * t_sh

    # Rear nape collar fold (|X| < 0.08, Y > 0.02, Z > 1.40) tucked slightly down for Resp_NeckStrap
    t_nape = smoothstep(p.z, 1.405, 1.438) * (1.0 - smoothstep(abs(p.x), 0.060, 0.095)) * smoothstep(dy, 0.01, 0.05)
    if t_nape > 1e-4:
        disp_z -= 0.006 * t_nape
        disp_y -= 0.004 * t_nape

    return Vector((disp_x, disp_y, disp_z))


def solve_all_seams(cols: dict[str, bpy.types.Collection]) -> dict:
    """Solve ALL cross-part seams cleanly and verify 0 overlaps + positive 5x5 face clearances."""
    audit: dict = {}

    def get_objs(key: str) -> list[bpy.types.Object]:
        return [o for o in cols[key].objects if o.type == "MESH"]

    head_mesh = bpy.data.objects["Clara_HeadHairNeck"]
    scrubs_torso = bpy.data.objects["Scrubs_Torso"]
    scrubs_collar = bpy.data.objects["Scrubs_Collar_Trim"]
    coat_body = bpy.data.objects["LabCoat_Body"]
    lapel_l = bpy.data.objects["LabCoat_Lapel_L"]
    lapel_r = bpy.data.objects["LabCoat_Lapel_R"]
    sleeve_l = bpy.data.objects["LabCoat_Sleeve_L"]
    sleeve_r = bpy.data.objects["LabCoat_Sleeve_R"]
    pants_main = bpy.data.objects["Pants_MainShell"]
    pants_objs = get_objs("06_tactical_pants")
    knee_objs = get_objs("07_kneepads_straps")
    boot_objs = get_objs("08_combat_boots")
    harn_all = get_objs("04_respirator_harness")
    resp_objs = [o for o in harn_all if o.name.startswith("Resp_")]
    harn_objs = [o for o in harn_all if not o.name.startswith("Resp_")]
    bp_all = get_objs("05_med_backpack")

    # =========================================================================
    # SEAM 1: 01_head_hair_neck covered lower-neck/clavicle radial inward pull
    # =========================================================================
    mw_h = head_mesh.matrix_world
    mwi_h = mw_h.inverted()
    tucked_collar_indices: set[int] = set()
    for v in head_mesh.data.vertices:
        p = mw_h @ v.co
        in_vneck = (p.y < -0.008 and abs(p.x) < 0.062 and p.z > (1.348 + abs(p.x) * 1.15))
        if p.z < 1.430 and not in_vneck:
            t_in = smoothstep(1.430 - p.z, 0.0, 0.026)
            if abs(p.x) > 0.062 or p.y > 0.005:
                t_in = max(t_in, smoothstep(1.435 - p.z, 0.0, 0.020))
            dx = p.x
            dy = p.y - 0.018
            s = 1.0 - 0.34 * t_in
            if p.z < 1.410:
                s = min(s, 0.58)
            v.co = mwi_h @ Vector((dx * s, 0.018 + dy * s, p.z))
            tucked_collar_indices.add(v.index)
    head_mesh.data.update()
    audit["head_collar_inward_pull_verts"] = len(tucked_collar_indices)

    # =========================================================================
    # SEAM 2: 02_scrubs_labcoat_arms cinch under harness + sleek A-line skirt over pants
    # =========================================================================
    scrubs_outer_bvh = bvh_from_objects([scrubs_torso, scrubs_collar], outer_axis_xy=(0.0, 0.010))
    pants_outer_bvh = bvh_from_objects(pants_objs, outer_axis_xy=(0.0, 0.015))

    mw_c = coat_body.matrix_world
    mwi_c = mw_c.inverted()
    orig_coat_pts = [mw_c @ v.co for v in coat_body.data.vertices]
    new_coat_pts = [p + coat_smooth_displacement(p) for p in orig_coat_pts]

    adj_c: list[list[int]] = [[] for _ in range(len(coat_body.data.vertices))]
    for e in coat_body.data.edges:
        adj_c[e.vertices[0]].append(e.vertices[1])
        adj_c[e.vertices[1]].append(e.vertices[0])

    # Build a spatial pair map across solidified coat thickness (~4mm) so ANY clearance push moves
    # BOTH inner & outer coat faces together — ZERO inner-through-outer wall crease slits!
    kd_new_c = KDTree(len(new_coat_pts))
    for i, p in enumerate(new_coat_pts):
        kd_new_c.insert(p, i)
    kd_new_c.balance()

    def apply_coherent_push(pts_list: list[Vector], raw_pushes: list[Vector], smooth_iters: int = 3) -> None:
        # Propagate any push on inner wall to opposite wall within 7mm so 3mm cloth thickness stays 100% preserved!
        paired = list(raw_pushes)
        for i, pv in enumerate(raw_pushes):
            if pv.length < 1e-6:
                continue
            for _loc, j, dist in kd_new_c.find_range(pts_list[i], 0.0075):
                if pv.length > paired[j].length:
                    paired[j] = pv.copy()
        for _ in range(smooth_iters):
            nxt = []
            for i, pv in enumerate(paired):
                if not adj_c[i]:
                    nxt.append(pv)
                    continue
                avg = sum((paired[j] for j in adj_c[i]), Vector((0, 0, 0))) / len(adj_c[i])
                nxt.append(pv if pv.length >= avg.length else (pv * 0.4 + avg * 0.6))
            paired = nxt
        for i in range(len(pts_list)):
            pts_list[i] = pts_list[i] + paired[i]

    # 2a-i. Coherent Scrubs_Torso clearance push (Z in [0.87, 1.43], >= +2.2 mm, zero wall self-pinch!)
    scrubs_pushes = [Vector((0.0, 0.0, 0.0)) for _ in new_coat_pts]
    for i, np_w in enumerate(new_coat_pts):
        if 0.87 <= np_w.z <= 1.43:
            sd, loc, nrm = signed_clearance(np_w, scrubs_outer_bvh)
            if sd < 0.0022 and nrm.length > 1e-6:
                yc = torso_center_y(np_w.z)
                rad = Vector((np_w.x, np_w.y - yc, 0.0))
                if rad.length > 1e-4 and nrm.dot(rad.normalized()) > 0.1:
                    scrubs_pushes[i] = nrm.normalized() * (0.0024 - sd)
    apply_coherent_push(new_coat_pts, scrubs_pushes, smooth_iters=4)

    # 2a-ii. Coherent Pants clearance push on skirt (Z < 0.91, >= +5.8 mm over pants/cargo/buckles for 0 crouch poke!)
    for _pass in range(2):
        pants_pushes = [Vector((0.0, 0.0, 0.0)) for _ in new_coat_pts]
        for i, np_w in enumerate(new_coat_pts):
            if np_w.z > 0.91:
                continue
            sd, loc, nrm = signed_clearance(np_w, pants_outer_bvh)
            if sd < 0.0058 and nrm.length > 1e-6:
                yc = torso_center_y(np_w.z)
                rad = Vector((np_w.x, np_w.y - yc, 0.0))
                dir_out = rad.normalized() if rad.length > 1e-4 else nrm.normalized()
                if nrm.dot(dir_out) > 0.2:
                    dir_out = nrm.normalized()
                pants_pushes[i] = dir_out * (0.0062 - sd)
        apply_coherent_push(new_coat_pts, pants_pushes, smooth_iters=4)

    # 2a-iii. Symmetric upper-chest & rear-glute-pucker gentle Laplacian relaxation (eliminates sharp chest slits & rear cleft!)
    for _ in range(4):
        sm_pts = list(new_coat_pts)
        for i, p in enumerate(new_coat_pts):
            if not adj_c[i]:
                continue
            in_chest = (0.055 <= abs(p.x) <= 0.185 and -0.145 <= p.y <= 0.025 and 1.220 <= p.z <= 1.425)
            in_rear_drape = (abs(p.x) <= 0.13 and p.y > 0.06 and 0.70 <= p.z <= 0.98)
            if in_chest or in_rear_drape:
                avg = sum((new_coat_pts[j] for j in adj_c[i]), Vector((0, 0, 0))) / len(adj_c[i])
                sm_pts[i] = p * 0.72 + avg * 0.28
        new_coat_pts = sm_pts

    # Write LabCoat_Body back and build a displacement KDTree from orig -> delta so pockets/buttons/lapels track 1:1!
    coat_deltas = [new_coat_pts[i] - orig_coat_pts[i] for i in range(len(orig_coat_pts))]
    for i, v in enumerate(coat_body.data.vertices):
        v.co = mwi_c @ new_coat_pts[i]
    coat_body.data.update()

    kd_coat = KDTree(len(orig_coat_pts))
    for i, p in enumerate(orig_coat_pts):
        kd_coat.insert(p, i)
    kd_coat.balance()

    def sample_coat_delta(pt: Vector, k: int = 6) -> Vector:
        hits = kd_coat.find_n(pt, k)
        acc = Vector((0.0, 0.0, 0.0))
        wsum = 0.0
        for _loc, idx, dist in hits:
            w = 1.0 / max(dist * dist, 1e-8)
            acc += coat_deltas[idx] * w
            wsum += w
        return acc / max(wsum, 1e-8)

    # 2b. Move skirt attachments (pockets, stitches, buttons, right pen) coherently with LabCoat_Body!
    for aname in ("LabCoat_Pocket_L", "LabCoat_Pocket_R", "LabCoat_PocketStitch_L", "LabCoat_PocketStitch_R"):
        ao = bpy.data.objects.get(aname)
        if not ao:
            continue
        mw_a = ao.matrix_world
        mwi_a = mw_a.inverted()
        for v in ao.data.vertices:
            p = mw_a @ v.co
            np_w = p + sample_coat_delta(p, k=6)
            sd, loc, nrm = signed_clearance(np_w, pants_outer_bvh)
            if sd < 0.0032 and nrm.length > 1e-6:
                yc = torso_center_y(np_w.z)
                rad = Vector((np_w.x, np_w.y - yc, 0.0))
                dir_out = nrm.normalized() if (rad.length > 1e-4 and nrm.dot(rad.normalized()) > 0.2) else rad.normalized()
                np_w = loc + dir_out * 0.0034
            v.co = mwi_a @ np_w
        ao.data.update()

    for bname in ("LabCoat_Button_635", "LabCoat_Button_735", "LabCoat_Button_840", "LabCoat_Button_945"):
        bo = bpy.data.objects.get(bname)
        if bo:
            d = sample_coat_delta(obj_centroid(bo), k=8)
            translate_obj_verts(bo, d)

    pen_objs = [bpy.data.objects[nm] for nm in ("LabCoat_Pen_Barrel_R", "LabCoat_Pen_Clicker_R", "LabCoat_Pen_Clip_R") if nm in bpy.data.objects]
    if pen_objs:
        pen_c = obj_centroid(pen_objs[0])
        pen_d = sample_coat_delta(pen_c, k=8)
        for po in pen_objs:
            translate_obj_verts(po, pen_d)
        ov_pen, _ = count_overlaps(pen_objs, pants_objs)
        if ov_pen > 0:
            nudge = Vector((-0.010, -0.005, 0.0))
            for po in pen_objs:
                translate_obj_verts(po, nudge)

    # 2c. Move LabCoat_Lapel_L/R smoothly with cinched LabCoat_Body + tuck covered lateral lapel wings cleanly inside coat!
    for lp in (lapel_l, lapel_r):
        mw_l = lp.matrix_world
        mwi_l = mw_l.inverted()
        for v in lp.data.vertices:
            p = mw_l @ v.co
            dp = sample_coat_delta(p, k=6)
            np_w = p + dp
            # Pull lapel gently closer to cinched chest under harness/radio/vials (Z < 1.38)
            t_lap = (1.0 - smoothstep(np_w.z, 1.33, 1.40)) * smoothstep(abs(np_w.x), 0.055, 0.115)
            if t_lap > 1e-4 and np_w.y < 0.0:
                np_w.y += 0.007 * t_lap
            # Tuck outer lateral lapel wing (|X| > 0.088, Z < 1.38) cleanly behind LabCoat_Body so zero diagonal slits poke out!
            t_wing = smoothstep(abs(np_w.x), 0.085, 0.110) * (1.0 - smoothstep(np_w.z, 1.34, 1.40))
            if t_wing > 1e-4 and np_w.y < -0.02:
                np_w.y += 0.007 * t_wing
            if np_w.z > 1.405 and np_w.y > 0.02:
                t_rc = smoothstep(np_w.z, 1.405, 1.440)
                np_w.z -= 0.006 * t_rc
                np_w.y -= 0.004 * t_rc
            v.co = mwi_l @ np_w
        lp.data.update()

    # 2d. Gently press top of LabCoat_Sleeve_L/R raglan shoulder dome (-4mm Z) where Harness_ShoulderPad sits
    for sl in (sleeve_l, sleeve_r):
        mw_s = sl.matrix_world
        mwi_s = mw_s.inverted()
        for v in sl.data.vertices:
            p = mw_s @ v.co
            t_dom = (
                smoothstep(p.z, 1.385, 1.428)
                * smoothstep(abs(p.x), 0.095, 0.115)
                * (1.0 - smoothstep(abs(p.x), 0.138, 0.165))
                * (1.0 - smoothstep(abs(p.y - 0.015), 0.045, 0.085))
            )
            if t_dom > 1e-4:
                p = Vector((p.x, p.y, p.z - 0.0045 * t_dom))
                v.co = mwi_s @ p
        sl.data.update()

    # =========================================================================
    # SEAM 3: 04_respirator_harness conformal radial fit over cinched coat/lapels
    # =========================================================================
    # Group harness into rigid-attached sub-units so mounted props (radio, vials, shears, pouches,
    # badges, dosimeter, buckles) translate rigidly with zero shape distortion while harness fabric
    # panels conform radially outside cinched coat + lapels!
    coat_all_objs = [o for o in get_objs("02_scrubs_labcoat_arms") if o.name.startswith("LabCoat_")]
    coat_and_scrubs = coat_all_objs + [scrubs_torso, scrubs_collar]

    def harness_conformal_offset(pt: Vector) -> Vector:
        yc = torso_center_y(pt.z)
        dx = pt.x
        dy = pt.y - yc
        r = math.hypot(dx, dy)
        ux, uy = (dx / r, dy / r) if r > 1e-4 else (0.0, -1.0)
        # Uniform modest radial breathing room outside cinched lab coat:
        # +10 mm radial XY around chest/back/sides + +10 mm Z lift over shoulder tops (Z > 1.30)
        rad_xy = 0.0105
        # Minimal rear +Y (+1.5mm) so Harness_BackYoke and backpack hug Clara's back tightly!
        extra_y = 0.0015 if dy > 0.02 else (-0.0035 if dy < -0.04 else 0.0)
        # Sleek shoulder pad Z lift (+8.5mm at crest Z>=1.41 so shoulder profile matches refs/front.jpg!)
        dz = 0.0085 * smoothstep(pt.z, 1.28, 1.41)
        return Vector((ux * rad_xy, uy * rad_xy + extra_y, dz))

    # Rigid sub-assemblies on 04_respirator_harness (all meshes sharing a group move by ONE rigid vector!)
    rigid_prop_groups: dict[str, list[str]] = {
        "Left_TacticalRadio": ["Left_TacticalRadio", "Left_RadioScreen"],
        "Left_BadgeAssembly": ["Left_BadgeReel", "Left_BadgeReel_Cord", "Left_BadgeReel_SteelRing", "Left_LabIDCard", "Left_LabID_SnapTab", "Left_BiohazardCard", "Left_Biohazard_Clip", "Left_Biohazard_Cord", "Left_CarabinerClip"],
        "Left_Dosimeter": ["Left_WaistDosimeter", "Left_WaistDosimeter_Face", "Left_Dosimeter_Ring", "Left_Dosimeter_Tether"],
        "Left_UtilityPouch_1": ["Left_UtilityPouch_1_Body", "Left_UtilityPouch_1_Flap", "Left_UtilityPouch_1_Strap", "Left_UtilityPouch_1_Tab"],
        "Left_UtilityPouch_2": ["Left_UtilityPouch_2_Body", "Left_UtilityPouch_2_Flap", "Left_UtilityPouch_2_Strap", "Left_UtilityPouch_2_Tab"],
        "Right_UtilityPouch_1": ["Right_UtilityPouch_1_Body", "Right_UtilityPouch_1_Flap", "Right_UtilityPouch_1_Strap", "Right_UtilityPouch_1_Tab"],
        "Right_UtilityPouch_2": ["Right_UtilityPouch_2_Body", "Right_UtilityPouch_2_Flap", "Right_UtilityPouch_2_Strap", "Right_UtilityPouch_2_Tab"],
        "Right_BloodVial_1": ["Right_BloodVialGlass_1", "Right_BloodVialFluid_1", "Right_BloodVialLabel_1", "Right_BloodVialRedCap_1", "Right_VialElasticLoop_1"],
        "Right_BloodVial_2": ["Right_BloodVialGlass_2", "Right_BloodVialFluid_2", "Right_BloodVialLabel_2", "Right_BloodVialRedCap_2", "Right_VialElasticLoop_2"],
        "Right_Shears_Hemostats": ["Right_TraumaShears_Blades", "Right_TraumaShears_Handles", "Right_SurgicalHemostats", "Right_ToolElasticBand"],
        "Harness_FastexBuckles": ["Harness_FastexBuckles"],
        "Harness_DRing_L": ["Harness_DRing_L"],
        "Harness_DRing_R": ["Harness_DRing_R"],
    }
    rigid_grouped_names = {nm for grp in rigid_prop_groups.values() for nm in grp}

    # Apply conformal radial offset to soft harness webbing/panels first
    for ho in harn_objs:
        if ho.name in rigid_grouped_names:
            continue
        if ho.data.users > 1:
            ho.data = ho.data.copy()
        mw_ho = ho.matrix_world
        mwi_ho = mw_ho.inverted()
        for v in ho.data.vertices:
            p = mw_ho @ v.co
            v.co = mwi_ho @ (p + harness_conformal_offset(p))
        ho.data.update()

    # Translate each rigid prop group coherently by the exact offset at its mount centroid!
    for gname, names in rigid_prop_groups.items():
        gobjs = [bpy.data.objects[nm] for nm in names if nm in bpy.data.objects]
        if not gobjs:
            continue
        c = obj_centroid(gobjs[0])
        delta = harness_conformal_offset(c)
        if gname == "Left_Dosimeter":
            delta = Vector((delta.x - 0.004, delta.y - 0.006, delta.z))
        for go in gobjs:
            translate_obj_verts(go, delta)

    # Iterative surgical clearance pass for rigid prop groups
    coat_scrubs_outer_bvh = bvh_from_objects(coat_and_scrubs, outer_axis_xy=(0.0, 0.010))
    harn_extra_nudges = {}
    for gname, names in rigid_prop_groups.items():
        gobjs = [bpy.data.objects[nm] for nm in names if nm in bpy.data.objects]
        for _step in range(10):
            ov_cnt, _ = count_overlaps(gobjs, coat_and_scrubs)
            if ov_cnt == 0:
                break
            c = obj_centroid(gobjs[0])
            yc = torso_center_y(c.z)
            rad = Vector((c.x, c.y - yc, 0.0))
            dir_out = rad.normalized() if rad.length > 1e-4 else Vector((0.0, -1.0, 0.0))
            if gname == "Left_Dosimeter":
                dir_out = Vector((-0.25, -0.97, 0.0)).normalized()
            elif gname == "Left_TacticalRadio":
                dir_out = Vector((0.20, -0.85, 0.48)).normalized()
            elif gname in ("Harness_DRing_L", "Harness_DRing_R"):
                dir_out = Vector((0.15 if "_L" in gname else -0.15, -0.85, 0.50)).normalized()
            nudge = dir_out * 0.0025
            for go in gobjs:
                translate_obj_verts(go, nudge)
            harn_extra_nudges[gname] = harn_extra_nudges.get(gname, 0) + 1

    # Lift shoulder strap assembly (ShoulderPad + ShoulderWeb + ShoulderKeepers + DRing) sleekly (max 4 steps = +10mm),
    # and gently press any remaining grazing LabCoat_Body shoulder-top vertex down -2.5mm so both shoulders stay low & symmetric!
    harn_soft_pushed = 0
    for side in ("L", "R"):
        sh_grp = [
            bpy.data.objects.get(f"Harness_ShoulderPad_{side}"),
            bpy.data.objects.get(f"Harness_ShoulderWeb_{side}"),
            bpy.data.objects.get(f"Harness_ShoulderKeepers_{side}"),
            bpy.data.objects.get(f"Harness_DRing_{side}"),
        ]
        sh_grp = [o for o in sh_grp if o is not None]
        for _step in range(4):
            ov_cnt, _ = count_overlaps(sh_grp, coat_and_scrubs)
            if ov_cnt == 0:
                break
            for so in sh_grp:
                translate_obj_verts(so, Vector((0.0, 0.0, 0.0020)))
            harn_soft_pushed += 1
        # If any tiny coat collarbone lip still grazes shoulder pad, press those exact coat verts down smoothly!
        for _step in range(6):
            ov_cnt, _ = count_overlaps(sh_grp, [coat_body])
            if ov_cnt == 0:
                break
            sh_bvh_side = bvh_from_objects(sh_grp)
            mw_cb = coat_body.matrix_world
            mwi_cb = mw_cb.inverted()
            changed_cb = False
            for v in coat_body.data.vertices:
                p = mw_cb @ v.co
                if p.z < 1.32 or (p.x < 0 if side == "L" else p.x > 0):
                    continue
                loc, _nrm, _idx, dist = sh_bvh_side.find_nearest(p)
                if loc is not None and dist < 0.0045:
                    v.co = mwi_cb @ Vector((p.x, p.y, p.z - 0.0022))
                    changed_cb = True
            if changed_cb:
                coat_body.data.update()
            else:
                break
        # Final 2-step safety lift if lapel/sleeve still grazes
        for _step in range(4):
            ov_cnt, _ = count_overlaps(sh_grp, coat_and_scrubs)
            if ov_cnt == 0:
                break
            for so in sh_grp:
                translate_obj_verts(so, Vector((0.0, 0.0, 0.0018)))
            harn_soft_pushed += 1

    # Remaining non-shoulder soft harness panels/backstraps
    sh_done_names = {f"Harness_{k}_{s}" for k in ("ShoulderPad", "ShoulderWeb", "ShoulderKeepers", "DRing") for s in ("L", "R")}
    for ho in harn_objs:
        if ho.name in rigid_grouped_names or ho.name in sh_done_names:
            continue
        for _step in range(8):
            ov_cnt, _ = count_overlaps([ho], coat_and_scrubs)
            if ov_cnt == 0:
                break
            if "Back" in ho.name:
                translate_obj_verts(ho, Vector((0.0, 0.0025, 0.0)))
                harn_soft_pushed += 1
            elif "Front" in ho.name:
                translate_obj_verts(ho, Vector((0.0, -0.0025, 0.0)))
                harn_soft_pushed += 1
            else:
                mw_ho = ho.matrix_world
                mwi_ho = mw_ho.inverted()
                changed = False
                for v in ho.data.vertices:
                    p = mw_ho @ v.co
                    sd, _loc, _nrm = signed_clearance(p, coat_scrubs_outer_bvh)
                    if sd < 0.0022:
                        yc = torso_center_y(p.z)
                        rad = Vector((p.x, p.y - yc, 0.0))
                        dir_out = rad.normalized() if rad.length > 1e-4 else Vector((0.0, -1.0, 0.0))
                        v.co = mwi_ho @ (p + dir_out * max(0.0024 - sd, 0.0018))
                        changed = True
                        harn_soft_pushed += 1
                if changed:
                    ho.data.update()
                else:
                    break

    # 3b. Respirator (`Resp_*`): keep front facepiece/canisters clean >= +2mm clear, route Resp_NeckStrap tightly over collar!
    resp_front_objs = [o for o in resp_objs if o.name != "Resp_NeckStrap"]
    resp_neck = bpy.data.objects.get("Resp_NeckStrap")
    head_coat_scrubs = [head_mesh] + coat_and_scrubs
    resp_front_shift = Vector((0.0, 0.0, 0.0))
    for _step in range(6):
        ov_r, _ = count_overlaps(resp_front_objs, head_coat_scrubs)
        if ov_r == 0:
            break
        d = Vector((0.0, -0.0025, 0.0))
        for ro in resp_front_objs:
            translate_obj_verts(ro, d)
        resp_front_shift += d

    if resp_neck is not None:
        if resp_neck.data.users > 1:
            resp_neck.data = resp_neck.data.copy()
        # Keep Resp_NeckStrap tight around neck (|X| <= 0.080 so it NEVER hits shoulder straps!),
        # smoothly lifting ONLY +Z above coat collar rim (Z_max=1.445) from Y=-0.045 to rear nape!
        mw_rn = resp_neck.matrix_world
        mwi_rn = mw_rn.inverted()
        for v in resp_neck.data.vertices:
            p = mw_rn @ v.co
            t_collar = smoothstep(p.y, -0.072, -0.005)
            t_nape = smoothstep(p.y, 0.015, 0.080)
            np_w = Vector((
                p.x * (1.0 + 0.04 * t_collar),  # stays strictly within |X| <= 0.080!
                p.y + resp_front_shift.y * (1.0 - t_collar) + 0.008 * t_nape,
                p.z + 0.016 * t_collar,
            ))
            v.co = mwi_rn @ np_w
        resp_neck.data.update()
        # Lift purely in +Z (never expanding X into shoulder straps!) if any collar vert still grazes
        for _step in range(10):
            ov_rn, _ = count_overlaps([resp_neck], head_coat_scrubs)
            if ov_rn == 0:
                break
            mw_rn = resp_neck.matrix_world
            mwi_rn = mw_rn.inverted()
            for v in resp_neck.data.vertices:
                p = mw_rn @ v.co
                t_c = smoothstep(p.y, -0.075, -0.015)
                if t_c > 0.01:
                    v.co = mwi_rn @ Vector((p.x, p.y + 0.001 * smoothstep(p.y, 0.02, 0.08), p.z + 0.003 * t_c))
            resp_neck.data.update()

    # =========================================================================
    # SEAM 4: 05_med_backpack rear pack + conformal shoulder/lower strap routing (#117)
    # =========================================================================
    bp_strap_names = {
        "BP_ShoulderStrap_L", "BP_ShoulderStrap_R",
        "BP_ShoulderWebbing_L", "BP_ShoulderWebbing_R",
        "BP_LowerStrapWeb_L", "BP_LowerStrapWeb_R",
        "BP_StrapAdjuster_L", "BP_StrapAdjuster_R",
    }
    bp_rear_objs = [o for o in bp_all if o.name not in bp_strap_names]

    # Seat 05_med_backpack snugly against Clara's upper back & lumbar (-8.0 deg forward pitch around X at Z=1.36
    # pulls lower pack snugly against lumbar, eliminating side-profile daylight gap!)
    byoke = bpy.data.objects["Harness_BackYoke"]
    bpad_objs = [o for o in bp_rear_objs if o.name.startswith("BP_BackPad_")]
    bp_pivot = Vector((0.0, 0.135, 1.360))
    bp_tilt = Matrix.Rotation(math.radians(-8.0), 3, "X")
    for bo in bp_rear_objs:
        if bo.data.users > 1:
            bo.data = bo.data.copy()
        mw_b = bo.matrix_world
        mwi_b = mw_b.inverted()
        for v in bo.data.vertices:
            pw = mw_b @ v.co
            v.co = mwi_b @ (bp_pivot + bp_tilt @ (pw - bp_pivot))
        bo.data.update()

    # Solve exact minimal +Y shift directly via BVH overlap starting from 0 (snug +2.5..5mm behind Harness_BackYoke!)
    bp_dy = 0.0
    for _step in range(18):
        ov_bp_r, _ = count_overlaps(bp_rear_objs, coat_and_scrubs + harn_objs)
        if ov_bp_r == 0:
            break
        for bo in bp_rear_objs:
            translate_obj_verts(bo, Vector((0.0, 0.0020, 0.0)))
        bp_dy += 0.0020
    # Add +2.0 mm breathing margin so zero tangent grazing
    for bo in bp_rear_objs:
        translate_obj_verts(bo, Vector((0.0, 0.0020, 0.0)))
    bp_dy += 0.0020

    # C-infinity smooth polar-arc shoulder drape for BP_ShoulderStrap_L/R & BP_ShoulderWebbing_L/R!
    # Eliminates 100% of vertical chest-tail horns & discrete Y-bin sawtooth — smooth curved connector arch
    # hugging flush over rear shoulder crest of Harness_ShoulderPad_L/R with strict max_z <= 1.488 m!
    resp_max_x = max(abs(p.x) for p in world_verts(resp_neck)) if resp_neck else 0.080
    sh_piv_y, sh_piv_z = -0.015, 1.160  # strictly below BP_ShoulderStrap min_z=1.2222 -> ZERO atan2 branch cut!

    def sample_smooth_profile(thetas: list[float], vals: list[float], t_min: float, t_max: float, n_ctrl: int = 14):
        """Fit a smooth piecewise-linear control curve of median/mean values across polar angle theta."""
        ctrl_t = [t_min + (t_max - t_min) * (k / (n_ctrl - 1)) for k in range(n_ctrl)]
        ctrl_v = []
        hw = (t_max - t_min) / (n_ctrl - 1) * 1.1
        for tc in ctrl_t:
            near = [v for th, v in zip(thetas, vals) if abs(th - tc) <= hw]
            if not near:
                near = [v for th, v in zip(thetas, vals) if abs(th - tc) <= hw * 3.0]
            ctrl_v.append(sum(near) / len(near) if near else 0.29)
        # 2 Laplacian smoothing passes on control points so curve is strictly C1-smooth!
        for _ in range(2):
            sm = [ctrl_v[0]] + [0.25 * ctrl_v[k - 1] + 0.5 * ctrl_v[k] + 0.25 * ctrl_v[k + 1] for k in range(1, n_ctrl - 1)] + [ctrl_v[-1]]
            ctrl_v = sm

        def eval_fn(tq: float) -> float:
            if tq <= ctrl_t[0]:
                return ctrl_v[0]
            if tq >= ctrl_t[-1]:
                return ctrl_v[-1]
            u = (tq - t_min) / max(t_max - t_min, 1e-6) * (n_ctrl - 1)
            idx = min(n_ctrl - 2, max(0, int(u)))
            f = u - idx
            return ctrl_v[idx] * (1.0 - f) + ctrl_v[idx + 1] * f

        return eval_fn

    bp_strap_max_z_audit: dict[str, float] = {}
    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0
        h_pad = bpy.data.objects[f"Harness_ShoulderPad_{side}"]
        h_web = bpy.data.objects[f"Harness_ShoulderWeb_{side}"]
        h_kpr = bpy.data.objects[f"Harness_ShoulderKeepers_{side}"]
        h_pts = world_verts(h_pad) + world_verts(h_web) + world_verts(h_kpr)
        h_min_ax = min(abs(p.x) for p in world_verts(h_pad))
        h_max_ax = max(abs(p.x) for p in world_verts(h_pad))
        strap_ax_lo = max(h_min_ax + 0.002, resp_max_x + 0.005)
        strap_ax_hi = max(h_max_ax - 0.002, strap_ax_lo + 0.048)

        # Route cleanly along the rear-top trapezius slope from top of BP_MainBody (theta=0.94, Y=+0.155, Z=1.41)
        # forward into the rear-top crest of Harness_ShoulderPad (theta=1.25, Y=+0.075, Z=1.460) — ZERO front horns!
        theta_rear_tgt = 0.94
        theta_front_tgt = 1.25
        h_thetas = [math.atan2(p.z - sh_piv_z, p.y - sh_piv_y) for p in h_pts]
        h_radii = [math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) for p in h_pts]

        n_env = 16
        env_t = [theta_rear_tgt + (theta_front_tgt - theta_rear_tgt) * (k / (n_env - 1)) for k in range(n_env)]
        env_r = []
        hw_e = (theta_front_tgt - theta_rear_tgt) / (n_env - 1) * 1.8
        for tc in env_t:
            band = [r for th, r in zip(h_thetas, h_radii) if abs(th - tc) <= hw_e]
            if not band:
                band = [r for th, r in zip(h_thetas, h_radii) if abs(th - tc) <= hw_e * 3.5]
            if not band:
                band = [max(h_radii)]
            env_r.append(max(band))
        for _ in range(3):
            sm_r = list(env_r)
            for k in range(1, n_env - 1):
                avg = 0.25 * env_r[k - 1] + 0.5 * env_r[k] + 0.25 * env_r[k + 1]
                sm_r[k] = max(env_r[k], avg)
            env_r = sm_r

        def eval_harness_outer_r(tq: float) -> float:
            if tq <= env_t[0]:
                return env_r[0]
            if tq >= env_t[-1]:
                return env_r[-1]
            u = (tq - theta_rear_tgt) / (theta_front_tgt - theta_rear_tgt) * (n_env - 1)
            idx = min(n_env - 2, max(0, int(u)))
            f = u - idx
            return env_r[idx] * (1.0 - f) + env_r[idx + 1] * f

        strap_obj = bpy.data.objects.get(f"BP_ShoulderStrap_{side}")
        web_obj = bpy.data.objects.get(f"BP_ShoulderWebbing_{side}")
        strap_outer_r_fn = None

        if strap_obj is not None:
            if strap_obj.data.users > 1:
                strap_obj.data = strap_obj.data.copy()
            mw_s = strap_obj.matrix_world
            mwi_s = mw_s.inverted()
            pts = [mw_s @ v.co for v in strap_obj.data.vertices]
            orig_th = [math.atan2(p.z - sh_piv_z, p.y - sh_piv_y) for p in pts]
            orig_r = [math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) for p in pts]
            th_lo, th_hi = min(orig_th), max(orig_th)
            r_mid_fn = sample_smooth_profile(orig_th, orig_r, th_lo, th_hi, n_ctrl=16)
            ax_min_o = min(abs(p.x) for p in pts)
            ax_max_o = max(abs(p.x) for p in pts)
            ax_span = max(ax_max_o - ax_min_o, 1e-4)

            for v, p, th, r_o in zip(strap_obj.data.vertices, pts, orig_th, orig_r):
                u = (th - th_lo) / max(th_hi - th_lo, 1e-5)
                th_new = theta_rear_tgt + u * (theta_front_tgt - theta_rear_tgt)
                # Sleek 5.2 mm padded strap thickness dr in [-2.6mm, +2.6mm]
                dr = max(-0.0026, min(0.0026, (r_o - r_mid_fn(th)) * 0.45))
                r_center = eval_harness_outer_r(th_new) + 0.0064
                r_new = r_center + dr
                ny = sh_piv_y + r_new * math.cos(th_new)
                nz = sh_piv_z + r_new * math.sin(th_new)
                vx_norm = (abs(p.x) - ax_min_o) / ax_span
                nx = sgn * (strap_ax_lo + vx_norm * (strap_ax_hi - strap_ax_lo))
                v.co = mwi_s @ Vector((nx, ny, nz))
            strap_obj.data.update()

            # Check overlaps against coat + harness + respirator (nudge +1.2mm along outward radial if needed)
            for _step in range(8):
                ov_s, ov_det = count_overlaps([strap_obj], coat_and_scrubs + harn_objs + resp_objs)
                if ov_s == 0:
                    break
                print(f"[assemble] {strap_obj.name} step {_step} overlaps={ov_s} det={ov_det}")
                mw_s = strap_obj.matrix_world
                mwi_s = mw_s.inverted()
                for v in strap_obj.data.vertices:
                    p = mw_s @ v.co
                    th = math.atan2(p.z - sh_piv_z, p.y - sh_piv_y)
                    r = math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) + 0.0012
                    v.co = mwi_s @ Vector((p.x, sh_piv_y + r * math.cos(th), sh_piv_z + r * math.sin(th)))
                strap_obj.data.update()

            s_pts = world_verts(strap_obj)
            bp_strap_max_z_audit[strap_obj.name] = round(max(p.z for p in s_pts), 5)
            s_th = [math.atan2(p.z - sh_piv_z, p.y - sh_piv_y) for p in s_pts]
            s_r = [math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) for p in s_pts]
            s_env_r = []
            for tc in env_t:
                band = [r for th, r in zip(s_th, s_r) if abs(th - tc) <= hw_e]
                s_env_r.append(max(band) if band else 0.302)
            for _ in range(2):
                s_env_r = [s_env_r[0]] + [max(s_env_r[k], 0.25 * s_env_r[k - 1] + 0.5 * s_env_r[k] + 0.25 * s_env_r[k + 1]) for k in range(1, n_env - 1)] + [s_env_r[-1]]
            strap_outer_r_fn = lambda tq, er=s_env_r: (
                er[0] if tq <= env_t[0] else (
                    er[-1] if tq >= env_t[-1] else (
                        er[min(n_env - 2, max(0, int((tq - theta_rear_tgt) / (theta_front_tgt - theta_rear_tgt) * (n_env - 1))))] *
                        (1.0 - (((tq - theta_rear_tgt) / (theta_front_tgt - theta_rear_tgt) * (n_env - 1)) % 1.0)) +
                        er[min(n_env - 2, max(0, int((tq - theta_rear_tgt) / (theta_front_tgt - theta_rear_tgt) * (n_env - 1)))) + 1] *
                        (((tq - theta_rear_tgt) / (theta_front_tgt - theta_rear_tgt) * (n_env - 1)) % 1.0)
                    )
                )
            )

        if web_obj is not None and strap_outer_r_fn is not None:
            if web_obj.data.users > 1:
                web_obj.data = web_obj.data.copy()
            mw_w = web_obj.matrix_world
            mwi_w = mw_w.inverted()
            wpts = [mw_w @ v.co for v in web_obj.data.vertices]
            w_th = [math.atan2(p.z - sh_piv_z, p.y - sh_piv_y) for p in wpts]
            w_r = [math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) for p in wpts]
            w_lo, w_hi = min(w_th), max(w_th)
            wr_mid_fn = sample_smooth_profile(w_th, w_r, w_lo, w_hi, n_ctrl=14)
            web_th_a = theta_rear_tgt + 0.04
            web_th_b = theta_front_tgt - 0.03
            ax_mid_s = 0.5 * (strap_ax_lo + strap_ax_hi)
            wax_min_o = min(abs(p.x) for p in wpts)
            wax_max_o = max(abs(p.x) for p in wpts)
            wax_half = 0.015

            for v, p, th, r_o in zip(web_obj.data.vertices, wpts, w_th, w_r):
                u = (th - w_lo) / max(w_hi - w_lo, 1e-5)
                th_new = web_th_a + u * (web_th_b - web_th_a)
                dr = max(-0.0008, min(0.0008, (r_o - wr_mid_fn(th)) * 0.45))
                r_new = strap_outer_r_fn(th_new) + 0.0014 + dr
                ny = sh_piv_y + r_new * math.cos(th_new)
                nz = sh_piv_z + r_new * math.sin(th_new)
                vx_norm = (abs(p.x) - wax_min_o) / max(wax_max_o - wax_min_o, 1e-4)
                nx = sgn * (ax_mid_s + (vx_norm * 2.0 - 1.0) * wax_half)
                v.co = mwi_w @ Vector((nx, ny, nz))
            web_obj.data.update()
            for _step in range(8):
                ov_w, ov_wdet = count_overlaps([web_obj], coat_and_scrubs + harn_objs + resp_objs + [strap_obj])
                if ov_w == 0:
                    break
                print(f"[assemble] {web_obj.name} step {_step} overlaps={ov_w} det={ov_wdet}")
                mw_w = web_obj.matrix_world
                mwi_w = mw_w.inverted()
                for v in web_obj.data.vertices:
                    p = mw_w @ v.co
                    th = math.atan2(p.z - sh_piv_z, p.y - sh_piv_y)
                    r = math.hypot(p.y - sh_piv_y, p.z - sh_piv_z) + 0.0010
                    v.co = mwi_w @ Vector((p.x, sh_piv_y + r * math.cos(th), sh_piv_z + r * math.sin(th)))
                web_obj.data.update()
            bp_strap_max_z_audit[web_obj.name] = round(max(p.z for p in world_verts(web_obj)), 5)

    audit["bp_shoulder_max_z_m"] = bp_strap_max_z_audit
    print("[assemble] bp_shoulder_max_z_m:", bp_strap_max_z_audit)
    for bsn, bsz in bp_strap_max_z_audit.items():
        assert bsz <= 1.488, f"P0 FAIL: {bsn} max_z={bsz:.4f} m exceeds 1.488 m shoulder ceiling!"

    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0

        # Route BP_LowerStrapWeb_L/R cleanly from lower pack corner (Y_max + bp_dy, Z=1.03..1.08)
        # forward along outer lateral flank behind side UtilityPouch_2 into rear lateral side of Harness_Panel!
        lw_obj = bpy.data.objects.get(f"BP_LowerStrapWeb_{side}")
        adj_obj = bpy.data.objects.get(f"BP_StrapAdjuster_{side}")
        pouch2 = bpy.data.objects[f"{'Left' if side == 'L' else 'Right'}_UtilityPouch_2_Body"]
        pouch2_y_max = max(p.y for p in world_verts(pouch2))
        panel = bpy.data.objects[f"Harness_Panel_{side}"]
        panel_x_out = max(abs(p.x) for p in world_verts(panel))
        lw_front_y = max(pouch2_y_max + 0.012, 0.048)

        if lw_obj is not None:
            if lw_obj.data.users > 1:
                lw_obj.data = lw_obj.data.copy()
            mw_lw = lw_obj.matrix_world
            mwi_lw = mw_lw.inverted()
            lpts = [mw_lw @ v.co for v in lw_obj.data.vertices]
            ly_min = min(p.y for p in lpts)
            ly_max = max(p.y for p in lpts)
            ly_span = max(ly_max - ly_min, 1e-4)
            for v, p in zip(lw_obj.data.vertices, lpts):
                u = (p.y - ly_min) / ly_span
                ny = lw_front_y + u * ((ly_max + bp_dy) - lw_front_y)
                nz = 1.055 + (p.z - 1.032) * 0.45
                t_flank = 1.0 - smoothstep(u, 0.68, 1.0)
                target_ax = max(abs(p.x), panel_x_out + 0.008)
                nx = sgn * (abs(p.x) * (1.0 - t_flank) + target_ax * t_flank)
                v.co = mwi_lw @ Vector((nx, ny, nz))
            lw_obj.data.update()
            for _step in range(10):
                ov_lw, _ = count_overlaps([lw_obj], coat_and_scrubs + harn_objs + bp_rear_objs)
                if ov_lw == 0:
                    break
                mw_lw = lw_obj.matrix_world
                mwi_lw = mw_lw.inverted()
                lpts2 = [mw_lw @ v.co for v in lw_obj.data.vertices]
                ly_max2 = max(p.y for p in lpts2)
                for v, p in zip(lw_obj.data.vertices, lpts2):
                    t_f = 1.0 - smoothstep(p.y, ly_max2 - 0.035, ly_max2)
                    v.co = mwi_lw @ Vector((p.x + sgn * 0.003 * t_f, p.y + 0.0015 * t_f, p.z))
                lw_obj.data.update()

            if adj_obj is not None:
                lw_mid_pts = [p for p in world_verts(lw_obj) if lw_front_y <= p.y <= lw_front_y + 0.045]
                if lw_mid_pts:
                    target_c = Vector((
                        sgn * (max(abs(p.x) for p in lw_mid_pts) + 0.006),
                        sum(p.y for p in lw_mid_pts) / len(lw_mid_pts),
                        sum(p.z for p in lw_mid_pts) / len(lw_mid_pts),
                    ))
                    cur_c = obj_centroid(adj_obj)
                    if adj_obj.data.users > 1:
                        adj_obj.data = adj_obj.data.copy()
                    mw_a = adj_obj.matrix_world
                    mwi_a = mw_a.inverted()
                    rot90 = Matrix.Rotation(math.radians(90.0 * sgn), 3, "Z")
                    for v in adj_obj.data.vertices:
                        pw = mw_a @ v.co
                        v.co = mwi_a @ (target_c + rot90 @ (pw - cur_c))
                    adj_obj.data.update()
                    for _step in range(8):
                        ov_adj, _ = count_overlaps([adj_obj], coat_and_scrubs + harn_objs + bp_rear_objs + [lw_obj])
                        if ov_adj == 0:
                            break
                        translate_obj_verts(adj_obj, Vector((sgn * 0.0025, 0.0, 0.0)))

    # =========================================================================
    # SEAM 5: 06_tactical_pants cuff tuck into 08_combat_boots (#135)
    # =========================================================================
    boot_meta = json.loads((PARTS_DIR / "08_combat_boots" / "metadata.json").read_text())
    collar_cx_l = boot_meta["datums_m"]["collar_center_L"][0]
    collar_cy_l = boot_meta["datums_m"]["collar_center_L"][1]
    rx_in = boot_meta["datums_m"]["collar_inner_rx"] - 0.0024  # 2.4mm safe margin inside suede collar
    ry_in = boot_meta["datums_m"]["collar_inner_ry"] - 0.0030

    pants_cuff_tucked = 0
    for po in pants_objs:
        if po.name not in ("Pants_MainShell", "Pants_Inseam_L", "Pants_Inseam_R", "Pants_Outseam_L", "Pants_Outseam_R"):
            continue
        mw_p = po.matrix_world
        mwi_p = mw_p.inverted()
        changed = False
        for v in po.data.vertices:
            p = mw_p @ v.co
            if 0.178 <= p.z <= 0.252:
                side = "L" if p.x >= 0.0 else "R"
                cx = collar_cx_l if side == "L" else -collar_cx_l
                cy = collar_cy_l
                # Blend tuck from 1.0 at Z<=0.222 down to 0.0 at Z=0.252 (preserves stacked ankle blousing!)
                t_z = 1.0 - smoothstep(p.z, 0.220, 0.252)
                dx = p.x - cx
                dy = p.y - cy
                # Extra anterior tongue & posterior heel-pull-loop clearance!
                rx_lim = rx_in + (1.0 - t_z) * 0.024
                ry_lim = (ry_in - (0.0045 if dy < 0.0 else 0.0055)) + (1.0 - t_z) * 0.026
                norm_r = math.hypot(dx / max(rx_lim, 1e-4), dy / max(ry_lim, 1e-4))
                if norm_r > 1.0 and t_z > 0.01:
                    scale_target = (1.0 / norm_r) * 0.94
                    fac = t_z * 0.98
                    nx = cx + dx * (1.0 + (scale_target - 1.0) * fac)
                    ny = cy + dy * (1.0 + (scale_target - 1.0) * fac)
                    v.co = mwi_p @ Vector((nx, ny, p.z))
                    pants_cuff_tucked += 1
                    changed = True
                # Extra check specifically around rear HeelPullLoop (Y > 0.064, Z in [0.196, 0.236])
                p2 = mw_p @ v.co
                if 0.194 <= p2.z <= 0.238 and p2.y > 0.062 and abs(p2.x - cx) < 0.022:
                    t_hl = (1.0 - smoothstep(p2.z, 0.226, 0.238)) * (1.0 - smoothstep(abs(p2.x - cx), 0.012, 0.022))
                    if t_hl > 0.01:
                        ny2 = min(p2.y, 0.0635 + (1.0 - t_hl) * 0.018)
                        v.co = mwi_p @ Vector((p2.x, ny2, p2.z))
                        pants_cuff_tucked += 1
                        changed = True
        if changed:
            po.data.update()

    # Iterative micro-shrink for any single cuff vertex still overlapping Boot_Upper/Tongue/Collar/HeelPullLoop
    boot_shaft_objs = [o for o in boot_objs if any(k in o.name for k in ("Upper_Main", "Tongue", "AnkleCollar", "HeelPullLoop", "Achilles"))]
    for _step in range(8):
        ov_pb, ov_det = count_overlaps([pants_main], boot_objs)
        if ov_pb == 0:
            break
        boot_bvh_tmp = bvh_from_objects(boot_shaft_objs)
        mw_p = pants_main.matrix_world
        mwi_p = mw_p.inverted()
        for v in pants_main.data.vertices:
            p = mw_p @ v.co
            if p.z > 0.240:
                continue
            cx = collar_cx_l if p.x >= 0.0 else -collar_cx_l
            cy = collar_cy_l
            loc, _nrm, _idx, dist = boot_bvh_tmp.find_nearest(p)
            if loc is not None and dist < 0.0045:
                # Pull radially inward toward boot shaft center
                dx, dy = p.x - cx, p.y - cy
                v.co = mwi_p @ Vector((cx + dx * 0.94, cy + dy * 0.94, p.z))
                pants_cuff_tucked += 1
        pants_main.data.update()
    audit["pants_boot_cuff_tucked_verts"] = pants_cuff_tucked

    # =========================================================================
    # SEAM 6: 07_kneepads_straps vs 06_tactical_pants (#137 — clear medial keeper + boost strap_lower!)
    # =========================================================================
    pants_all_outer_bvh = bvh_from_objects(pants_objs, outer_axis_xy=(0.0, 0.015))
    knee_pushed = 0
    # 6a. Nudge Lower_Med keeper assemblies (Loop+Tab+BarTack) radially outward (+2.5mm) away from Pants_Inseam_L/R
    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0
        leg_cx = 0.132 * sgn
        for pos_tag in ("Upper_Lat", "Upper_Med", "Lower_Lat", "Lower_Med"):
            k_objs = [
                bpy.data.objects.get(f"Kneepad_Keeper_{pos_tag}_{side}_{sfx}")
                for sfx in ("Loop", "Tab", "BarTack")
            ]
            k_objs = [o for o in k_objs if o is not None]
            for _step in range(6):
                ov_k, _ = count_overlaps(k_objs, pants_objs)
                if ov_k == 0:
                    break
                c = obj_centroid(k_objs[0])
                rad = Vector((c.x - leg_cx, c.y - 0.015, 0.0))
                dir_out = rad.normalized() if rad.length > 1e-4 else Vector((-sgn, 0.0, 0.0))
                for ko in k_objs:
                    translate_obj_verts(ko, dir_out * 0.0018)
                knee_pushed += 1

        # 6b. Boost Kneepad_StrapLower_L/R minimum clearance from +1.04mm to >= +2.0mm for crouch/stride flexion safety!
        for snm in (f"Kneepad_StrapLower_{side}", f"Kneepad_StrapUpper_{side}"):
            so = bpy.data.objects.get(snm)
            if so is None:
                continue
            mw_s = so.matrix_world
            mwi_s = mw_s.inverted()
            # Measure current min clearance to Pants_MainShell
            pm_bvh = bvh_from_objects([pants_main])
            changed = False
            for v in so.data.vertices:
                p = mw_s @ v.co
                sd, loc, nrm = signed_clearance(p, pm_bvh)
                if sd < 0.0020 and nrm.length > 1e-6:
                    rad = Vector((p.x - leg_cx, p.y - 0.018, 0.0))
                    if rad.length > 1e-4 and nrm.dot(rad.normalized()) > 0.15:
                        v.co = mwi_s @ (loc + nrm * 0.0022)
                        knee_pushed += 1
                        changed = True
            if changed:
                so.data.update()
    audit["kneepads_adjusted_ops"] = knee_pushed

    # =========================================================================
    # SEAM 7: 02 Forearms & Watch vs 03 Hands & Gloves
    # =========================================================================
    forearm_tucked = 0
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        fa = bpy.data.objects.get(f"Forearm_Bare_{side}")
        gl = bpy.data.objects.get(f"Clara_Glove_Shell_{side}")
        hs = bpy.data.objects.get(f"Clara_Hand_Skin_{side}")
        if fa is None or gl is None:
            continue
        # Wrist axis at X=0.675..0.695 is centered at (x, 0.014, 1.3808)
        gl_cuff = [p for p in world_verts(gl) if 0.673 <= abs(p.x) <= 0.700]
        cy = sum(p.y for p in gl_cuff) / len(gl_cuff) if gl_cuff else 0.014
        cz = sum(p.z for p in gl_cuff) / len(gl_cuff) if gl_cuff else 1.381
        mw_f = fa.matrix_world
        mwi_f = mw_f.inverted()
        for v in fa.data.vertices:
            p = mw_f @ v.co
            ax = abs(p.x)
            # Smoothly taper distal forearm past wrist cuff rim (|X| > 0.673) cleanly INSIDE glove & hand skin
            if ax > 0.673:
                t = smoothstep(ax, 0.673, 0.693)
                s = 1.0 - 0.24 * t
                v.co = mwi_f @ Vector((p.x, cy + (p.y - cy) * s, cz + (p.z - cz) * s))
                forearm_tucked += 1
        fa.data.update()
    audit["forearm_cuff_tucked_verts"] = forearm_tucked

    bpy.context.view_layer.update()

    # =========================================================================
    # FINAL COMPREHENSIVE OVERLAP + 5x5 FACE-SAMPLE AUDIT
    # =========================================================================
    coat_outer_bvh = bvh_from_objects(coat_all_objs, outer_axis_xy=(0.0, 0.010))
    scrubs_outer_bvh2 = bvh_from_objects([scrubs_torso, scrubs_collar], outer_axis_xy=(0.0, 0.010))
    pants_main_bvh = bvh_from_objects([pants_main])
    head_bvh = bvh_from_objects([head_mesh])

    pairs = [
        ("04_harness_vs_02_coat_scrubs", harn_objs, coat_and_scrubs),
        ("04_respirator_vs_01_head_02_coat_scrubs", resp_objs, [head_mesh] + coat_and_scrubs),
        ("05_backpack_vs_02_coat_scrubs", bp_all, coat_and_scrubs),
        ("05_backpack_vs_04_harness_resp", bp_all, harn_all),
        ("02_coat_vs_06_pants", coat_all_objs, pants_objs),
        ("02_coat_vs_07_kneepads", coat_all_objs, knee_objs),
        ("06_pants_vs_08_boots", pants_objs, boot_objs),
        ("07_kneepads_vs_06_pants", knee_objs, pants_objs),
        ("01_head_vs_02_coat_scrubs", [head_mesh], coat_and_scrubs),
        ("02_watch_vs_03_gloves", [o for o in get_objs("02_scrubs_labcoat_arms") if o.name.startswith("Watch_")], get_objs("03_hands_gloves")),
    ]
    overlap_summary = {}
    total_overlaps = 0
    for key, ga, gb in pairs:
        cnt, det = count_overlaps(ga, gb)
        overlap_summary[key] = {"overlap_pairs": cnt, "details": det}
        total_overlaps += cnt
    audit["bvh_overlaps"] = overlap_summary
    audit["total_bvh_overlap_pairs"] = total_overlaps

    # Vertex + 5x5 bilinear face-sample surface clearance reports on critical seams
    coat_full_bvh = bvh_from_objects(coat_all_objs)
    byoke_full_bvh = bvh_from_objects([byoke])
    h_sh_bvh = bvh_from_objects([
        bpy.data.objects["Harness_ShoulderPad_L"], bpy.data.objects["Harness_ShoulderPad_R"],
        bpy.data.objects["Harness_ShoulderWeb_L"], bpy.data.objects["Harness_ShoulderWeb_R"],
    ])
    audit["clearance_5x5"] = {
        "harness_panels_vs_coat": audit_surface_5x5(
            [bpy.data.objects[nm] for nm in ("Harness_Panel_L", "Harness_Panel_R", "Harness_BackYoke", "Harness_BackStraps", "Harness_FrontStraps", "Harness_ShoulderPad_L", "Harness_ShoulderPad_R")],
            coat_full_bvh,
            sample_5x5=True,
            unsigned_exterior=(overlap_summary["04_harness_vs_02_coat_scrubs"]["overlap_pairs"] == 0),
        ),
        "resp_front_vs_head": audit_surface_5x5(
            [bpy.data.objects["Resp_FacepieceShell"], bpy.data.objects["Resp_FilterCanisters"]],
            head_bvh,
            sample_5x5=True,
            unsigned_exterior=(overlap_summary["04_respirator_vs_01_head_02_coat_scrubs"]["overlap_pairs"] == 0),
        ),
        "resp_neckstrap_vs_coat": audit_surface_5x5(
            [bpy.data.objects["Resp_NeckStrap"]],
            coat_full_bvh,
            sample_5x5=True,
            unsigned_exterior=(overlap_summary["04_respirator_vs_01_head_02_coat_scrubs"]["overlap_pairs"] == 0),
        ),
        "backpack_pads_vs_harness_back": audit_surface_5x5(
            bpad_objs,
            byoke_full_bvh,
            sample_5x5=True,
            unsigned_exterior=(overlap_summary["05_backpack_vs_04_harness_resp"]["overlap_pairs"] == 0),
        ),
        "backpack_straps_vs_harness_shoulders": audit_surface_5x5(
            [bpy.data.objects[nm] for nm in ("BP_ShoulderStrap_L", "BP_ShoulderStrap_R", "BP_ShoulderWebbing_L", "BP_ShoulderWebbing_R")],
            h_sh_bvh,
            sample_5x5=True,
            unsigned_exterior=(overlap_summary["05_backpack_vs_04_harness_resp"]["overlap_pairs"] == 0),
        ),
        "coat_skirt_vs_pants_main": audit_surface_5x5(
            [coat_body],
            pants_main_bvh,
            z_band=(0.56, 0.89),
            sample_5x5=True,
        ),
        "kneepads_vs_pants_main": audit_surface_5x5(
            [bpy.data.objects[nm] for nm in ("Kneepad_Gusset_L", "Kneepad_Gusset_R", "Kneepad_Shell_L", "Kneepad_Shell_R", "Kneepad_StrapUpper_L", "Kneepad_StrapUpper_R", "Kneepad_StrapLower_L", "Kneepad_StrapLower_R")],
            pants_main_bvh,
            sample_5x5=True,
        ),
        "kneepad_strap_lower_vs_pants": audit_surface_5x5(
            [bpy.data.objects["Kneepad_StrapLower_L"], bpy.data.objects["Kneepad_StrapLower_R"]],
            pants_main_bvh,
            sample_5x5=True,
        ),
    }

    # Watch-to-glove exact gap
    watch_objs = [o for o in get_objs("02_scrubs_labcoat_arms") if o.name.startswith("Watch_")]
    glove_l_objs = [o for o in get_objs("03_hands_gloves") if o.name.endswith("_L")]
    watch_max_x = max(p.x for o in watch_objs for p in world_verts(o))
    glove_l_min_x = min(p.x for o in glove_l_objs for p in world_verts(o))
    fa_l_max_x = max(p.x for p in world_verts(bpy.data.objects["Forearm_Bare_L"]))
    audit["watch_glove_wrist"] = {
        "watch_max_x_m": round(watch_max_x, 5),
        "glove_l_min_x_m": round(glove_l_min_x, 5),
        "watch_to_glove_gap_mm": round((glove_l_min_x - watch_max_x) * 1000.0, 2),
        "forearm_l_max_x_m": round(fa_l_max_x, 5),
        "forearm_overlap_inside_cuff_mm": round((fa_l_max_x - glove_l_min_x) * 1000.0, 2),
    }

    # 3-of-4-view Asymmetry Law Verification (qa/README.md #98)
    right_neg_x_checks = [
        "Armband_REYES_R", "Forearm_Bare_R", "LabCoat_Pen_Barrel_R",
        "Right_TraumaShears_Blades", "Right_SurgicalHemostats",
        "Right_BloodVialGlass_1", "Right_BloodVialGlass_2",
        "Pants_ThighStrap_R_Upper", "Pants_ThighStrap_R_Lower",
        "BP_ReagentBottle_R", "BP_SpecimenCap_Purple_R",
    ]
    left_pos_x_checks = [
        "Watch_Case_L", "Forearm_Bare_L",
        "Left_TacticalRadio", "Left_BadgeReel", "Left_LabIDCard", "Left_BiohazardCard", "Left_WaistDosimeter",
        "Pants_ThighCargo_L_Body",
        "BP_Canister_L", "BP_IV_Bag", "BP_Paracord_RearCoil_Cinch",
    ]
    asym_report = {"right_neg_x": {}, "left_pos_x": {}, "blood_vial_count": 0, "all_passed": True}
    for nm in right_neg_x_checks:
        o = bpy.data.objects.get(nm)
        cx = round(obj_centroid(o).x, 4) if o else None
        ok = (cx is not None and cx < 0.0)
        asym_report["right_neg_x"][nm] = {"centroid_x": cx, "passed": ok}
        if not ok:
            asym_report["all_passed"] = False
    for nm in left_pos_x_checks:
        o = bpy.data.objects.get(nm)
        cx = round(obj_centroid(o).x, 4) if o else None
        ok = (cx is not None and cx > 0.0)
        asym_report["left_pos_x"][nm] = {"centroid_x": cx, "passed": ok}
        if not ok:
            asym_report["all_passed"] = False
    vial_cnt = len([o for o in bpy.data.objects if o.name.startswith("Right_BloodVialGlass_")])
    asym_report["blood_vial_count"] = vial_cnt
    if vial_cnt != 2:
        asym_report["all_passed"] = False
    audit["asymmetry_rule_98"] = asym_report

    # Global bounds
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    min_z = min(p.z for o in all_meshes for p in world_verts(o))
    max_z = max(p.z for o in all_meshes for p in world_verts(o))
    bare_crown = max(p.z for p in world_verts(head_mesh))
    hair_crown = max(
        p.z for nm in ("Clara_HairBunCore", "Clara_HairCards", "Clara_HairScalpCap")
        for p in world_verts(bpy.data.objects[nm])
    )
    audit["global_metrics"] = {
        "min_z_m": round(min_z, 6),
        "max_z_m": round(max_z, 5),
        "bare_crown_z_m": round(bare_crown, 5),
        "hair_crown_z_m": round(hair_crown, 5),
        "total_visible_meshes": len(all_meshes),
        "total_verts": sum(len(o.data.vertices) for o in all_meshes),
        "total_polys": sum(len(o.data.polygons) for o in all_meshes),
        "bp_rear_dy_mm": round(bp_dy * 1000.0, 2),
        "harn_rigid_nudges": harn_extra_nudges,
        "harn_soft_pushed": harn_soft_pushed,
    }
    return audit, tucked_collar_indices


# =============================================================================
# RIGGING & WEIGHT TRANSFER (53 Mixamo Deform Bones, Dual Quat, <=4 w/v)
# =============================================================================

def clear_all_vgroups(obj: bpy.types.Object) -> None:
    obj.vertex_groups.clear()


def attach_armature_dq(obj: bpy.types.Object, arm: bpy.types.Object) -> None:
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


def bind_rigid_sampled_weights(
    obj: bpy.types.Object,
    arm: bpy.types.Object,
    records: list[tuple[Vector, dict[str, float]]],
    kd: KDTree,
    allowed_bones: set[str] | None = None,
    fallback_bone: str = "mixamorig:Hips",
) -> None:
    """Assign ONE uniform normalized weight tuple (<=4 bones) sampled at object centroid -> rigid movement with parent cloth!"""
    clear_all_vgroups(obj)
    c = obj_centroid(obj)
    hits = kd.find_n(c, 6)
    accum: dict[str, float] = {}
    for _loc, idx, dist in hits:
        inv = 1.0 / max(dist * dist, 1e-8)
        for bn, w in records[idx][1].items():
            if allowed_bones is not None and bn not in allowed_bones:
                continue
            accum[bn] = accum.get(bn, 0.0) + w * inv
    top = sorted(accum.items(), key=lambda kv: kv[1], reverse=True)[:4]
    s = sum(w for _, w in top)
    if s <= 1e-8:
        top = [(fallback_bone, 1.0)]
        s = 1.0
    all_idx = list(range(len(obj.data.vertices)))
    for bn, w in top:
        nw = w / s
        if nw > 1e-5:
            vg = obj.vertex_groups.new(name=bn)
            vg.add(all_idx, nw, "REPLACE")
    attach_armature_dq(obj, arm)


def bind_per_island_rigid(
    obj: bpy.types.Object,
    arm: bpy.types.Object,
    records: list[tuple[Vector, dict[str, float]]],
    kd: KDTree,
    allowed_bones: set[str] | None = None,
    fallback_bone: str = "mixamorig:LeftFoot",
) -> int:
    """Assign uniform weights per connected mesh island (e.g. individual boot eyelets or fingernails) so hardware never warps!"""
    clear_all_vgroups(obj)
    me = obj.data
    n = len(me.vertices)
    adj: list[list[int]] = [[] for _ in range(n)]
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    visited = [False] * n
    mw = obj.matrix_world
    vgc: dict[str, bpy.types.VertexGroup] = {}
    islands = 0
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp = []
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        islands += 1
        c = sum((mw @ me.vertices[idx].co for idx in comp), Vector((0, 0, 0))) / len(comp)
        hits = kd.find_n(c, 4)
        accum: dict[str, float] = {}
        for _loc, ridx, dist in hits:
            inv = 1.0 / max(dist * dist, 1e-8)
            for bn, w in records[ridx][1].items():
                if allowed_bones is not None and bn not in allowed_bones:
                    continue
                accum[bn] = accum.get(bn, 0.0) + w * inv
        top = sorted(accum.items(), key=lambda kv: kv[1], reverse=True)[:4]
        s = sum(w for _, w in top)
        if s <= 1e-8:
            top = [(fallback_bone, 1.0)]
            s = 1.0
        for bn, w in top:
            nw = w / s
            if nw > 1e-5:
                vg = vgc.get(bn)
                if vg is None:
                    vg = obj.vertex_groups.new(name=bn)
                    vgc[bn] = vg
                vg.add(comp, nw, "REPLACE")
    attach_armature_dq(obj, arm)
    return islands


def bind_boot_sole_rigid(obj: bpy.types.Object, arm: bpy.types.Object, side: str, toe_y: float) -> dict:
    foot_b = f"mixamorig:{side}Foot"
    toe_b = f"mixamorig:{side}ToeBase"
    clear_all_vgroups(obj)
    vg_f = obj.vertex_groups.new(name=foot_b)
    vg_t = obj.vertex_groups.new(name=toe_b)
    mw = obj.matrix_world
    toe_lo = (-toe_y) - 0.028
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


def build_donor_kdtree_and_weights(
    donor: bpy.types.Object,
    deform_names: set[str],
    x_filter: str | None = None,
) -> tuple[list[tuple[Vector, dict[str, float]]], KDTree]:
    gnames = {vg.index: vg.name for vg in donor.vertex_groups}
    mw = donor.matrix_world
    records = []
    for v in donor.data.vertices:
        p = mw @ v.co
        if x_filter == "left" and p.x < -0.005:
            continue
        if x_filter == "right" and p.x > 0.005:
            continue
        wmap = {}
        for g in v.groups:
            bn = gnames.get(g.group)
            if bn in deform_names and g.weight > 1e-5:
                wmap[bn] = float(g.weight)
        if not wmap:
            continue
        s = sum(wmap.values())
        for k in list(wmap):
            wmap[k] /= s
        records.append((p, wmap))
    kd = KDTree(len(records))
    for i, (p, _) in enumerate(records):
        kd.insert(p, i)
    kd.balance()
    return records, kd


def swap_lr_bone(name: str) -> str:
    if "Left" in name:
        return name.replace("Left", "Right")
    if "Right" in name:
        return name.replace("Right", "Left")
    return name


def transfer_weights_knn(
    obj: bpy.types.Object,
    arm: bpy.types.Object,
    records: list[tuple[Vector, dict[str, float]]],
    kd: KDTree,
    allowed_bones: set[str] | None = None,
    k: int = 4,
    mirror_from_left: bool = False,
    fallback_bone: str | None = None,
    post_filter=None,
) -> dict:
    clear_all_vgroups(obj)
    mw = obj.matrix_world
    vgc: dict[str, bpy.types.VertexGroup] = {}

    def get_vg(bn: str) -> bpy.types.VertexGroup:
        vg = vgc.get(bn)
        if vg is None:
            vg = obj.vertex_groups.new(name=bn)
            vgc[bn] = vg
        return vg

    fallback_used = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        q = Vector((-p.x, p.y, p.z)) if mirror_from_left else p
        hits = kd.find_n(q, k)
        accum: dict[str, float] = {}
        for _loc, idx, dist in hits:
            inv = 1.0 / max(dist * dist, 1e-8)
            for bn, w in records[idx][1].items():
                tgt_bn = swap_lr_bone(bn) if mirror_from_left else bn
                if allowed_bones is not None and tgt_bn not in allowed_bones:
                    continue
                accum[tgt_bn] = accum.get(tgt_bn, 0.0) + w * inv
        if not accum:
            fb = fallback_bone or (next(iter(allowed_bones)) if allowed_bones else "mixamorig:Hips")
            accum = {fb: 1.0}
            fallback_used += 1
        if post_filter is not None:
            accum = post_filter(p, accum)
        top = sorted(accum.items(), key=lambda kv: kv[1], reverse=True)[:4]
        s = sum(w for _, w in top)
        if s <= 1e-8:
            fb = fallback_bone or "mixamorig:Hips"
            top = [(fb, 1.0)]
            s = 1.0
        for bn, w in top:
            nw = w / s
            if nw > 1e-5:
                get_vg(bn).add([v.index], nw, "REPLACE")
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


def bind_all_parts(
    cols: dict[str, bpy.types.Collection],
    arm: bpy.types.Object,
    donor: bpy.types.Object,
    tucked_collar_indices: set[int],
) -> dict:
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    report: dict = {"rigid_bindings": 0, "soft_transfers": 0, "deform_bones": len(deform_names)}

    donor_all_rec, donor_all_kd = build_donor_kdtree_and_weights(donor, deform_names, x_filter=None)
    donor_l_rec, donor_l_kd = build_donor_kdtree_and_weights(donor, deform_names, x_filter="left")

    toe_l_y = arm.data.bones["mixamorig:LeftToeBase"].head_local.y
    toe_r_y = arm.data.bones["mixamorig:RightToeBase"].head_local.y

    # --- PART 01: HEAD / HAIR / NECK ---
    head_rigid = {
        "Clara_Eyes", "Clara_Eyebrows", "Clara_Eyelashes",
        "Clara_Teeth", "Clara_Tongue",
        "Clara_HairScalpCap", "Clara_HairTie", "Clara_HairBunCore", "Clara_HairCards",
    }
    head_allowed = {"mixamorig:Head", "mixamorig:Neck", "mixamorig:Spine2", "mixamorig:Spine1", "mixamorig:LeftShoulder", "mixamorig:RightShoulder"}
    head_mesh = bpy.data.objects["Clara_HeadHairNeck"]
    for o in cols["01_head_hair_neck"].objects:
        if o.type != "MESH":
            continue
        if o.name in head_rigid:
            bind_rigid_single_bone(o, arm, "mixamorig:Head")
            report["rigid_bindings"] += 1
        else:
            transfer_weights_knn(o, arm, donor_all_rec, donor_all_kd, allowed_bones=head_allowed, k=4, fallback_bone="mixamorig:Head")
            report["soft_transfers"] += 1

    # --- PART 02: SCRUBS, LAB COAT, SLEEVES, FOREARMS & WATCH ---
    torso_allowed = {
        "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck",
        "mixamorig:LeftShoulder", "mixamorig:RightShoulder", "mixamorig:LeftArm", "mixamorig:RightArm",
    }
    coat_allowed = torso_allowed | {"mixamorig:LeftUpLeg", "mixamorig:RightUpLeg"}
    sleeve_l_allowed = {
        "mixamorig:Spine2", "mixamorig:Spine1", "mixamorig:Neck",
        "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    }
    sleeve_r_allowed = {swap_lr_bone(b) for b in sleeve_l_allowed}

    # 2a. Scrubs first + weight-lock covered lower head/collar skin to Scrubs_Torso!
    scrubs_torso = bpy.data.objects["Scrubs_Torso"]
    transfer_weights_knn(scrubs_torso, arm, donor_all_rec, donor_all_kd, allowed_bones=torso_allowed, k=6, fallback_bone="mixamorig:Spine2")
    smooth_vertex_weights(scrubs_torso, deform_names, iters=2, fac=0.45)
    report["soft_transfers"] += 1
    transfer_weights_knn(bpy.data.objects["Scrubs_Collar_Trim"], arm, donor_all_rec, donor_all_kd, allowed_bones=torso_allowed, k=6, fallback_bone="mixamorig:Spine2")
    report["soft_transfers"] += 1

    if tucked_collar_indices:
        st_rec, st_kd = build_donor_kdtree_and_weights(scrubs_torso, deform_names, x_filter=None)
        mw_h = head_mesh.matrix_world
        h_vgroups = {vg.name: vg for vg in head_mesh.vertex_groups}
        for vi in tucked_collar_indices:
            p = mw_h @ head_mesh.data.vertices[vi].co
            t_lock = smoothstep(1.430 - p.z, 0.0, 0.020)
            if t_lock < 0.05:
                continue
            hits = st_kd.find_n(p, 4)
            st_w: dict[str, float] = {}
            for _loc, idx, dist in hits:
                inv = 1.0 / max(dist * dist, 1e-8)
                for bn, w in st_rec[idx][1].items():
                    st_w[bn] = st_w.get(bn, 0.0) + w * inv
            ss = sum(st_w.values())
            if ss <= 1e-8:
                continue
            st_w = {bn: w / ss for bn, w in st_w.items()}
            gn_map = {vg.index: vg.name for vg in head_mesh.vertex_groups}
            old_w = {gn_map[g.group]: g.weight for g in head_mesh.data.vertices[vi].groups if g.group in gn_map and g.weight > 1e-5}
            merged = {bn: old_w.get(bn, 0.0) * (1.0 - t_lock) + st_w.get(bn, 0.0) * t_lock for bn in set(old_w) | set(st_w)}
            top = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:4]
            ts = sum(w for _, w in top)
            for vg in head_mesh.vertex_groups:
                vg.remove([vi])
            for bn, w in top:
                if bn not in h_vgroups:
                    h_vgroups[bn] = head_mesh.vertex_groups.new(name=bn)
                h_vgroups[bn].add([vi], w / ts, "REPLACE")

    # 2b. LabCoat_Body with dedicated thigh/pelvis skirt firewall (zero thigh poke-through in Deep Crouch / Stride!)
    coat_body = bpy.data.objects["LabCoat_Body"]

    def coat_skirt_filter(p: Vector, accum: dict[str, float]) -> dict[str, float]:
        out = dict(accum)
        # Upper torso (Z >= 0.96): strictly zero leg bones!
        if p.z >= 0.96:
            out.pop("mixamorig:LeftUpLeg", None)
            out.pop("mixamorig:RightUpLeg", None)
            return out
        # Below Z=0.96: smooth Hips <-> same-side UpLeg blend so left/right coat skirt swings cleanly WITH thighs!
        # Enforce strict X=0 firewall (coat has rear vent split at X=0 up to Z=0.885!)
        t_leg = smoothstep(0.955 - p.z, 0.0, 0.20)  # 0 at Z=0.955 -> 1.0 at Z<=0.755
        # Soften near rear vent top (|X|<0.035, Z>0.84) toward Hips to prevent zipper seam stretching
        t_vent = 1.0 - smoothstep(abs(p.x), 0.008, 0.045) * (1.0 - smoothstep(p.z, 0.84, 0.93))
        if p.x >= 0.0:
            side_b = "mixamorig:LeftUpLeg"
            opp_b = "mixamorig:RightUpLeg"
        else:
            side_b = "mixamorig:RightUpLeg"
            opp_b = "mixamorig:LeftUpLeg"
        out.pop(opp_b, None)
        # Front/side thigh flaps get stronger UpLeg tracking (~0.86 at hem) so crouched thighs NEVER poke through!
        w_up = (0.86 if p.y < 0.04 else 0.72) * t_leg * (0.35 + 0.65 * (1.0 - t_vent * 0.5))
        if p.z < 0.885:
            # Below vent top, strict same-side UpLeg + Hips only
            w_hips = 1.0 - w_up
            return {side_b: w_up, "mixamorig:Hips": w_hips}
        # Transition zone Z in [0.885, 0.96]
        t_tr = smoothstep(p.z, 0.885, 0.96)
        torso_sum = sum(v for k, v in out.items() if k != side_b)
        res = {}
        if torso_sum > 1e-6:
            for k, v in out.items():
                if k != side_b:
                    res[k] = (v / torso_sum) * (1.0 - w_up)
        else:
            res["mixamorig:Hips"] = 1.0 - w_up
        res[side_b] = w_up
        return res

    transfer_weights_knn(coat_body, arm, donor_all_rec, donor_all_kd, allowed_bones=coat_allowed, k=6, fallback_bone="mixamorig:Spine2", post_filter=coat_skirt_filter)
    smooth_vertex_weights(coat_body, deform_names, iters=3, fac=0.50, z_band=(0.86, 1.02))
    report["soft_transfers"] += 1

    cb_rec, cb_kd = build_donor_kdtree_and_weights(coat_body, deform_names, x_filter=None)
    # Lapels, pockets, pocket stitches inherit cleanly from LabCoat_Body!
    for nm in ("LabCoat_Lapel_L", "LabCoat_Lapel_R"):
        o = bpy.data.objects[nm]
        transfer_weights_knn(o, arm, cb_rec, cb_kd, allowed_bones=torso_allowed, k=4, fallback_bone="mixamorig:Spine2")
        report["soft_transfers"] += 1
    for nm in ("LabCoat_Pocket_L", "LabCoat_PocketStitch_L"):
        o = bpy.data.objects[nm]
        transfer_weights_knn(o, arm, cb_rec, cb_kd, allowed_bones={"mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:Spine"}, k=4, fallback_bone="mixamorig:LeftUpLeg")
        report["soft_transfers"] += 1
    for nm in ("LabCoat_Pocket_R", "LabCoat_PocketStitch_R"):
        o = bpy.data.objects[nm]
        transfer_weights_knn(o, arm, cb_rec, cb_kd, allowed_bones={"mixamorig:Hips", "mixamorig:RightUpLeg", "mixamorig:Spine"}, k=4, fallback_bone="mixamorig:RightUpLeg")
        report["soft_transfers"] += 1
    # Buttons move rigidly with their attachment point on LabCoat_Body (zero warping!)
    for nm in ("LabCoat_Button_635", "LabCoat_Button_735", "LabCoat_Button_840", "LabCoat_Button_945"):
        o = bpy.data.objects[nm]
        bind_rigid_sampled_weights(o, arm, cb_rec, cb_kd, allowed_bones={"mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:Spine"}, fallback_bone="mixamorig:Hips")
        report["rigid_bindings"] += 1
    # Right hip pen moves rigidly with LabCoat_Pocket_R!
    pr_rec, pr_kd = build_donor_kdtree_and_weights(bpy.data.objects["LabCoat_Pocket_R"], deform_names, x_filter=None)
    for nm in ("LabCoat_Pen_Barrel_R", "LabCoat_Pen_Clicker_R", "LabCoat_Pen_Clip_R"):
        o = bpy.data.objects[nm]
        bind_rigid_sampled_weights(o, arm, pr_rec, pr_kd, allowed_bones={"mixamorig:Hips", "mixamorig:RightUpLeg"}, fallback_bone="mixamorig:RightUpLeg")
        report["rigid_bindings"] += 1

    # 2c. Sleeves, cuffs, armbands, forearms (exact L->R mirror!), and rigid LeftForeArm watch!
    for nm in ("LabCoat_Sleeve_L", "LabCoat_Cuff_L"):
        o = bpy.data.objects[nm]
        transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones=sleeve_l_allowed, k=12 if "Sleeve" in nm else 6, fallback_bone="mixamorig:LeftArm")
        smooth_vertex_weights(o, deform_names, iters=24 if "Sleeve" in nm else 4, fac=0.62, max_abs_x=None)
        report["soft_transfers"] += 1
    for nm in ("LabCoat_Sleeve_R", "LabCoat_Cuff_R"):
        o = bpy.data.objects[nm]
        transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones=sleeve_r_allowed, k=12 if "Sleeve" in nm else 6, mirror_from_left=True, fallback_bone="mixamorig:RightArm")
        smooth_vertex_weights(o, deform_names, iters=24 if "Sleeve" in nm else 4, fac=0.62, max_abs_x=None)
        report["soft_transfers"] += 1

    sr_rec, sr_kd = build_donor_kdtree_and_weights(bpy.data.objects["LabCoat_Sleeve_R"], deform_names, x_filter=None)
    transfer_weights_knn(bpy.data.objects["Armband_REYES_R"], arm, sr_rec, sr_kd, allowed_bones=sleeve_r_allowed, k=4, fallback_bone="mixamorig:RightArm")
    report["soft_transfers"] += 1

    transfer_weights_knn(bpy.data.objects["Forearm_Bare_L"], arm, donor_l_rec, donor_l_kd, allowed_bones={"mixamorig:LeftForeArm", "mixamorig:LeftHand"}, k=6, fallback_bone="mixamorig:LeftForeArm")
    report["soft_transfers"] += 1
    transfer_weights_knn(bpy.data.objects["Forearm_Bare_R"], arm, donor_l_rec, donor_l_kd, allowed_bones={"mixamorig:RightForeArm", "mixamorig:RightHand"}, k=6, mirror_from_left=True, fallback_bone="mixamorig:RightForeArm")
    report["soft_transfers"] += 1

    for o in cols["02_scrubs_labcoat_arms"].objects:
        if o.type == "MESH" and o.name.startswith("Watch_"):
            bind_rigid_single_bone(o, arm, "mixamorig:LeftForeArm")
            report["rigid_bindings"] += 1

    # --- PART 03: HANDS & FINGERLESS GLOVES (EXACT L->R mirror, 15/15 finger bones!) ---
    glove_l_allowed = {bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm"}
    glove_r_allowed = {bn for bn in deform_names if bn.startswith("mixamorig:RightHand") or bn == "mixamorig:RightForeArm"}

    hand_l = bpy.data.objects["Clara_Hand_Skin_L"]
    hand_r = bpy.data.objects["Clara_Hand_Skin_R"]
    nails_l = bpy.data.objects["Clara_Hand_Nails_L"]
    nails_r = bpy.data.objects["Clara_Hand_Nails_R"]
    glove_l = bpy.data.objects["Clara_Glove_Shell_L"]
    glove_r = bpy.data.objects["Clara_Glove_Shell_R"]

    transfer_weights_knn(hand_l, arm, donor_l_rec, donor_l_kd, allowed_bones=glove_l_allowed, k=4, fallback_bone="mixamorig:LeftHand")
    smooth_vertex_weights(hand_l, deform_names, iters=1, fac=0.35)
    report["soft_transfers"] += 1
    transfer_weights_knn(hand_r, arm, donor_l_rec, donor_l_kd, allowed_bones=glove_r_allowed, k=4, mirror_from_left=True, fallback_bone="mixamorig:RightHand")
    smooth_vertex_weights(hand_r, deform_names, iters=1, fac=0.35)
    report["soft_transfers"] += 1

    hl_rec, hl_kd = build_donor_kdtree_and_weights(hand_l, deform_names, x_filter=None)
    hr_rec, hr_kd = build_donor_kdtree_and_weights(hand_r, deform_names, x_filter=None)
    bind_per_island_rigid(nails_l, arm, hl_rec, hl_kd, allowed_bones=glove_l_allowed, fallback_bone="mixamorig:LeftHand")
    bind_per_island_rigid(nails_r, arm, hr_rec, hr_kd, allowed_bones=glove_r_allowed, fallback_bone="mixamorig:RightHand")
    report["rigid_bindings"] += 2

    transfer_weights_knn(glove_l, arm, donor_l_rec, donor_l_kd, allowed_bones=glove_l_allowed, k=4, fallback_bone="mixamorig:LeftHand")
    smooth_vertex_weights(glove_l, deform_names, iters=2, fac=0.40)
    report["soft_transfers"] += 1
    gl_l_rec, gl_l_kd = build_donor_kdtree_and_weights(glove_l, deform_names, x_filter=None)
    transfer_weights_knn(glove_r, arm, gl_l_rec, gl_l_kd, allowed_bones=glove_r_allowed, k=4, mirror_from_left=True, fallback_bone="mixamorig:RightHand")
    report["soft_transfers"] += 1

    glove_done = {hand_l, hand_r, nails_l, nails_r, glove_l, glove_r}
    for o in cols["03_hands_gloves"].objects:
        if o.type != "MESH" or o in glove_done:
            continue
        is_r = o.name.endswith("_R")
        side_str = "Right" if is_r else "Left"
        if "KnuckleGuard" in o.name or "KnuckleCollar" in o.name:
            bind_rigid_single_bone(o, arm, f"mixamorig:{side_str}Hand")
            report["rigid_bindings"] += 1
        else:
            transfer_weights_knn(
                o, arm, gl_l_rec, gl_l_kd,
                allowed_bones=glove_r_allowed if is_r else glove_l_allowed,
                k=4,
                mirror_from_left=is_r,
                fallback_bone=f"mixamorig:{side_str}Hand",
            )
            report["soft_transfers"] += 1

    l_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_fbones = [bn for bn in deform_names if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]

    def driven_bones_count(obj, target_list):
        used = {vg.name for vg in obj.vertex_groups}
        hit = 0
        for bn in target_list:
            if bn not in used:
                continue
            gi = obj.vertex_groups[bn].index
            if any(g.group == gi and g.weight > 0.25 for v in obj.data.vertices for g in v.groups):
                hit += 1
        return hit

    report["hand_L_fingers_driven"] = f"{driven_bones_count(hand_l, l_fbones)}/{len(l_fbones)}"
    report["hand_R_fingers_driven"] = f"{driven_bones_count(hand_r, r_fbones)}/{len(r_fbones)}"

    # --- PART 04: RESPIRATOR & HARNESS (100% rigid Spine2 — zero arm/shoulder bleed!) ---
    for o in cols["04_respirator_harness"].objects:
        if o.type != "MESH":
            continue
        bind_rigid_single_bone(o, arm, "mixamorig:Spine2")
        report["rigid_bindings"] += 1

    # --- PART 05: MEDICAL BACKPACK (100% rigid Spine2 — zero arm/shoulder bleed!) ---
    for o in cols["05_med_backpack"].objects:
        if o.type != "MESH":
            continue
        bind_rigid_single_bone(o, arm, "mixamorig:Spine2")
        report["rigid_bindings"] += 1

    # --- PART 06: TACTICAL PANTS (Clara-calibrated DQ pelvic crotch firewall!) ---
    pants_allowed = {
        "mixamorig:Hips", "mixamorig:Spine",
        "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
        "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot",
    }
    crotch_adjusted = 0

    def pants_crotch_firewall(p: Vector, accum: dict[str, float]) -> dict[str, float]:
        nonlocal crotch_adjusted
        out = dict(accum)
        # Strict world-X L/R isolation across ALL Z on pants (any opposite-leg bleed at |X|>0.016 transfers cleanly to Hips!)
        if p.x > 0.016:
            opp = out.pop("mixamorig:RightUpLeg", 0.0) + out.pop("mixamorig:RightLeg", 0.0) + out.pop("mixamorig:RightFoot", 0.0)
            if opp > 0.0:
                out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + opp
        elif p.x < -0.016:
            opp = out.pop("mixamorig:LeftUpLeg", 0.0) + out.pop("mixamorig:LeftLeg", 0.0) + out.pop("mixamorig:LeftFoot", 0.0)
            if opp > 0.0:
                out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + opp
        if p.z >= 0.895:
            t_w = smoothstep(p.z, 0.895, 0.935)
            out["mixamorig:LeftUpLeg"] = out.get("mixamorig:LeftUpLeg", 0.0) * (1.0 - t_w)
            out["mixamorig:RightUpLeg"] = out.get("mixamorig:RightUpLeg", 0.0) * (1.0 - t_w)
            out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + (1.0 - out.get("mixamorig:Hips", 0.0)) * t_w * 0.78
        if abs(p.x) < 0.068 and p.z > 0.68:
            w_l = out.get("mixamorig:LeftUpLeg", 0.0)
            w_r = out.get("mixamorig:RightUpLeg", 0.0)
            dual_ramp = smoothstep(min(w_l, w_r), 0.02, 0.14)
            if dual_ramp > 0.01:
                t_hip = smoothstep(p.z, 0.83, 0.93)
                w_crotch = dual_ramp * (1.0 - smoothstep(abs(p.x), 0.022, 0.068)) * (1.0 - t_hip) * 0.65
                if w_crotch > 0.01:
                    out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + w_crotch
                    sc = max(0.0, 1.0 - w_crotch * 0.6)
                    out["mixamorig:LeftUpLeg"] = w_l * sc
                    out["mixamorig:RightUpLeg"] = w_r * sc
                    crotch_adjusted += 1
        if p.z < 0.235:
            leg_b = "mixamorig:LeftLeg" if p.x >= 0 else "mixamorig:RightLeg"
            foot_b = "mixamorig:LeftFoot" if p.x >= 0 else "mixamorig:RightFoot"
            t_b = 1.0 - smoothstep(p.z, 0.185, 0.235)
            out[foot_b] = out.get(foot_b, 0.0) * (1.0 - t_b * 0.80)
            out[leg_b] = out.get(leg_b, 0.0) + t_b * 0.70
        return out

    pants_main = bpy.data.objects["Pants_MainShell"]
    transfer_weights_knn(pants_main, arm, donor_all_rec, donor_all_kd, allowed_bones=pants_allowed, k=6, fallback_bone="mixamorig:Hips", post_filter=pants_crotch_firewall)
    smooth_vertex_weights(pants_main, deform_names, iters=3, fac=0.52, z_band=(0.68, 0.93), max_abs_x=0.13)
    # Re-enforce strict world-X side firewall on Pants_MainShell after smoothing so smoothing across X=0 never leaks opposite leg!
    pm_mw = pants_main.matrix_world
    pm_gn = {vg.index: vg.name for vg in pants_main.vertex_groups}
    pm_vgs = {vg.name: vg for vg in pants_main.vertex_groups}
    for v in pants_main.data.vertices:
        p = pm_mw @ v.co
        if abs(p.x) <= 0.016:
            continue
        opp_key = "Right" if p.x > 0.0 else "Left"
        wmap = {pm_gn[g.group]: g.weight for g in v.groups if g.group in pm_gn and g.weight > 1e-5}
        opp = sum(w for bn, w in wmap.items() if f":{opp_key}" in bn)
        if opp > 0.01:
            wmap = {bn: w for bn, w in wmap.items() if f":{opp_key}" not in bn}
            wmap["mixamorig:Hips"] = wmap.get("mixamorig:Hips", 0.0) + opp
            s = sum(wmap.values())
            for vg in pants_main.vertex_groups:
                vg.remove([v.index])
            for bn, w in wmap.items():
                if bn not in pm_vgs:
                    pm_vgs[bn] = pants_main.vertex_groups.new(name=bn)
                pm_vgs[bn].add([v.index], w / s, "REPLACE")
    report["soft_transfers"] += 1
    report["crotch_firewall_verts_adjusted"] = crotch_adjusted

    pm_rec, pm_kd = build_donor_kdtree_and_weights(pants_main, deform_names, x_filter=None)

    # LOCKSTEP PASS: Sync LabCoat_Body skirt (Z < 0.90) + pockets/buttons/pen directly to Pants_MainShell
    # Hips/UpLeg/Leg weights (strictly same-side across X=0!) so thighs NEVER poke through coat skirt in Crouch/Stride!
    pm_l_rec, pm_l_kd = build_donor_kdtree_and_weights(pants_main, deform_names, x_filter="left")
    pm_r_rec, pm_r_kd = build_donor_kdtree_and_weights(pants_main, deform_names, x_filter="right")
    cb_mw = coat_body.matrix_world
    cb_vgs = {vg.name: vg for vg in coat_body.vertex_groups}
    cb_gn = {vg.index: vg.name for vg in coat_body.vertex_groups}
    for v in coat_body.data.vertices:
        p = cb_mw @ v.co
        if p.z >= 0.945:
            continue
        t_sk = 1.0 - smoothstep(p.z, 0.870, 0.945)
        is_l = p.x >= 0.0
        recs_s, kd_s = (pm_l_rec, pm_l_kd) if is_l else (pm_r_rec, pm_r_kd)
        side_up = "mixamorig:LeftUpLeg" if is_l else "mixamorig:RightUpLeg"
        side_lg = "mixamorig:LeftLeg" if is_l else "mixamorig:RightLeg"
        allowed_sk = {"mixamorig:Hips", "mixamorig:Spine", side_up, side_lg}
        hits = kd_s.find_n(p, 6)
        sk_w: dict[str, float] = {}
        for _loc, idx, dist in hits:
            inv = 1.0 / max(dist * dist, 1e-8)
            for bn, w in recs_s[idx][1].items():
                if bn in allowed_sk:
                    sk_w[bn] = sk_w.get(bn, 0.0) + w * inv
        ss = sum(sk_w.values())
        if ss <= 1e-8:
            sk_w = {side_up: 0.85, "mixamorig:Hips": 0.15}
        else:
            sk_w = {bn: w / ss for bn, w in sk_w.items()}
        if p.z < 0.80:
            w_leg = sk_w.get(side_up, 0.0) + sk_w.get(side_lg, 0.0)
            if w_leg < 0.92 and abs(p.x) > 0.035:
                boost = 0.94
                sk_w = {side_up: boost, "mixamorig:Hips": 1.0 - boost}
        old_w = {cb_gn[g.group]: g.weight for g in v.groups if g.group in cb_gn and g.weight > 1e-5}
        merged = {bn: old_w.get(bn, 0.0) * (1.0 - t_sk) + sk_w.get(bn, 0.0) * t_sk for bn in set(old_w) | set(sk_w)}
        top = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:4]
        ts = sum(w for _, w in top)
        for vg in coat_body.vertex_groups:
            vg.remove([v.index])
        for bn, w in top:
            if bn not in cb_vgs:
                cb_vgs[bn] = coat_body.vertex_groups.new(name=bn)
            cb_vgs[bn].add([v.index], w / ts, "REPLACE")
    smooth_vertex_weights(coat_body, deform_names, iters=3, fac=0.45, z_band=(0.82, 0.96))

    # Re-sync skirt attachments (pockets, stitches, buttons, pen) to updated LabCoat_Body weights!
    cb_rec2, cb_kd2 = build_donor_kdtree_and_weights(coat_body, deform_names, x_filter=None)
    for nm in ("LabCoat_Pocket_L", "LabCoat_PocketStitch_L"):
        o = bpy.data.objects[nm]
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        transfer_weights_knn(o, arm, cb_rec2, cb_kd2, allowed_bones={"mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:Spine"}, k=4, fallback_bone="mixamorig:LeftUpLeg")
    for nm in ("LabCoat_Pocket_R", "LabCoat_PocketStitch_R"):
        o = bpy.data.objects[nm]
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        transfer_weights_knn(o, arm, cb_rec2, cb_kd2, allowed_bones={"mixamorig:Hips", "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:Spine"}, k=4, fallback_bone="mixamorig:RightUpLeg")
    for nm in ("LabCoat_Button_635", "LabCoat_Button_735", "LabCoat_Button_840", "LabCoat_Button_945"):
        o = bpy.data.objects[nm]
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        bind_rigid_sampled_weights(o, arm, cb_rec2, cb_kd2, allowed_bones={"mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:Spine"}, fallback_bone="mixamorig:Hips")
    pr_rec2, pr_kd2 = build_donor_kdtree_and_weights(bpy.data.objects["LabCoat_Pocket_R"], deform_names, x_filter=None)
    for nm in ("LabCoat_Pen_Barrel_R", "LabCoat_Pen_Clicker_R", "LabCoat_Pen_Clip_R"):
        o = bpy.data.objects[nm]
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        bind_rigid_sampled_weights(o, arm, pr_rec2, pr_kd2, allowed_bones={"mixamorig:Hips", "mixamorig:RightUpLeg"}, fallback_bone="mixamorig:RightUpLeg")

    def pants_lr_post(p: Vector, accum: dict[str, float]) -> dict[str, float]:
        out = dict(accum)
        if p.x > 0.016:
            opp = out.pop("mixamorig:RightUpLeg", 0.0) + out.pop("mixamorig:RightLeg", 0.0) + out.pop("mixamorig:RightFoot", 0.0)
            if opp > 0.0:
                out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + opp
        elif p.x < -0.016:
            opp = out.pop("mixamorig:LeftUpLeg", 0.0) + out.pop("mixamorig:LeftLeg", 0.0) + out.pop("mixamorig:LeftFoot", 0.0)
            if opp > 0.0:
                out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + opp
        return out

    thigh_r_rigid_prefixes = (
        "Pants_ThighStrap_R_", "Pants_ThighBuckle_R_", "Pants_ThighKeeper_R_",
        "Pants_ThighTriGlide_R_", "Pants_ThighStrapStitch_R_",
    )
    for o in cols["06_tactical_pants"].objects:
        if o.type != "MESH" or o == pants_main:
            continue
        if o.name.startswith(("Pants_BeltLoop_", "Pants_Waistband", "Pants_Waist_Snap", "Pants_WaistStitch_", "Pants_Fly_")):
            bind_rigid_single_bone(o, arm, "mixamorig:Hips")
            report["rigid_bindings"] += 1
        elif o.name.startswith(thigh_r_rigid_prefixes):
            bind_rigid_single_bone(o, arm, "mixamorig:RightUpLeg")
            report["rigid_bindings"] += 1
        else:
            cx = obj_centroid(o).x
            side_allowed = pants_allowed
            if cx > 0.025:
                side_allowed = {"mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot"}
            elif cx < -0.025:
                side_allowed = {"mixamorig:Hips", "mixamorig:Spine", "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot"}
            transfer_weights_knn(o, arm, pm_rec, pm_kd, allowed_bones=side_allowed, k=4, fallback_bone="mixamorig:Hips", post_filter=pants_lr_post)
            report["soft_transfers"] += 1

    # --- PART 07: KNEEPADS & STRAPS (STRICT world-X side detection — fixes all 10 _Lower/_Lat substring bugs!) ---
    for o in cols["07_kneepads_straps"].objects:
        if o.type != "MESH":
            continue
        side = "Left" if obj_centroid(o).x >= 0.0 else "Right"
        leg_b = f"mixamorig:{side}Leg"
        upleg_b = f"mixamorig:{side}UpLeg"
        kp_allowed = {upleg_b, leg_b}
        # Lock Kneepad_Shell_, ShellCollar_, ShellRivets_, ShellVents_ rigidly to LeftLeg/RightLeg (zero knee-bend drift!)
        if any(k in o.name for k in ("Kneepad_Shell_", "Kneepad_ShellCollar_", "Kneepad_ShellRivets_", "Kneepad_ShellVents_")):
            bind_rigid_single_bone(o, arm, leg_b)
            report["rigid_bindings"] += 1
        elif "Kneepad_Keeper_" in o.name:
            # Rigid hardware tri-glides sampled uniformly at centroid from same-side Pants_MainShell!
            s_rec, s_kd = (pm_l_rec, pm_l_kd) if side == "Left" else (pm_r_rec, pm_r_kd)
            bind_rigid_sampled_weights(o, arm, s_rec, s_kd, allowed_bones=kp_allowed, fallback_bone=upleg_b if "Upper" in o.name else leg_b)
            report["rigid_bindings"] += 1
        elif "Kneepad_Strap" in o.name:
            s_rec, s_kd = (pm_l_rec, pm_l_kd) if side == "Left" else (pm_r_rec, pm_r_kd)
            transfer_weights_knn(o, arm, s_rec, s_kd, allowed_bones=kp_allowed, k=6, fallback_bone=upleg_b if "Upper" in o.name else leg_b)
            smooth_vertex_weights(o, deform_names, iters=2, fac=0.45)
            report["soft_transfers"] += 1
        else:
            def kp_gusset_filter(p: Vector, accum: dict[str, float], lb=leg_b, ub=upleg_b) -> dict[str, float]:
                t_up = smoothstep(p.z, 0.482, 0.562)
                return {lb: 1.0 - t_up, ub: t_up}
            s_rec, s_kd = (pm_l_rec, pm_l_kd) if side == "Left" else (pm_r_rec, pm_r_kd)
            transfer_weights_knn(o, arm, s_rec, s_kd, allowed_bones=kp_allowed, k=6, fallback_bone=leg_b, post_filter=kp_gusset_filter)
            smooth_vertex_weights(o, deform_names, iters=3, fac=0.50)
            report["soft_transfers"] += 1

    # --- PART 08: COMBAT BOOTS (STRICT world-X side detection!) ---
    boot_sole_info = {}
    for o in cols["08_combat_boots"].objects:
        if o.type != "MESH":
            continue
        side = "Left" if obj_centroid(o).x >= 0.0 else "Right"
        toe_y = toe_l_y if side == "Left" else toe_r_y
        if any(k in o.name for k in ("Outsole", "Midsole", "ToeCap", "HeelCounter")):
            boot_sole_info[o.name] = bind_boot_sole_rigid(o, arm, side, toe_y)
            report["rigid_bindings"] += 1
        elif "Boot_Hardware_" in o.name or "Boot_Aglets_" in o.name:
            continue
        else:
            allowed_bt = {f"mixamorig:{side}Leg", f"mixamorig:{side}Foot", f"mixamorig:{side}ToeBase"}
            def boot_filter(p: Vector, accum: dict[str, float], s=side, ty=toe_y) -> dict[str, float]:
                if p.z < 0.080:
                    t_toe = smoothstep(-p.y, (-ty) - 0.028, (-ty) + 0.020)
                    return {f"mixamorig:{s}Foot": 1.0 - t_toe, f"mixamorig:{s}ToeBase": t_toe}
                return accum
            transfer_weights_knn(o, arm, donor_all_rec, donor_all_kd, allowed_bones=allowed_bt, k=6, fallback_bone=f"mixamorig:{side}Foot", post_filter=boot_filter)
            report["soft_transfers"] += 1

    for side, sfx in (("Left", "L"), ("Right", "R")):
        bu = bpy.data.objects[f"Boot_Upper_Main_{sfx}"]
        bu_rec, bu_kd = build_donor_kdtree_and_weights(bu, deform_names, x_filter=None)
        allowed_bt = {f"mixamorig:{side}Leg", f"mixamorig:{side}Foot", f"mixamorig:{side}ToeBase"}
        for prefix in ("Boot_Hardware_", "Boot_Aglets_"):
            ho = bpy.data.objects.get(f"{prefix}{sfx}")
            if ho:
                isl = bind_per_island_rigid(ho, arm, bu_rec, bu_kd, allowed_bones=allowed_bt, fallback_bone=f"mixamorig:{side}Foot")
                report[f"{ho.name}_islands"] = isl
                report["rigid_bindings"] += 1
    report["boot_sole_hinges"] = boot_sole_info

    # HARD INTEGRITY ASSERTION 1: Every single visible mesh MUST be bound to CLARA_RIG!
    unbound = [
        o.name for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render
        and not any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
    ]
    assert not unbound, f"CRITICAL: Unbound meshes missing CLARA_RIG Armature modifier: {unbound}"
    report["unbound_meshes"] = 0

    # HARD INTEGRITY ASSERTION 2: WORLD_BAD_LR == [] across EVERY skinned mesh!
    # Any vertex strictly at world X > +0.020 MUST NOT carry Right-limb weights >= 0.08, and X < -0.020 MUST NOT carry Left-limb weights >= 0.08!
    world_bad_lr = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        gn = {vg.index: vg.name for vg in o.vertex_groups}
        mw = o.matrix_world
        bad_cnt = 0
        sample_bones: set[str] = set()
        for v in o.data.vertices:
            p = mw @ v.co
            if abs(p.x) <= 0.020:
                continue
            opp_key = "Right" if p.x > 0.0 else "Left"
            opp_w = 0.0
            for g in v.groups:
                bn = gn.get(g.group, "")
                if f":{opp_key}" in bn and g.weight > 1e-4:
                    opp_w += g.weight
                    sample_bones.add(bn)
            if opp_w >= 0.08:
                bad_cnt += 1
        if bad_cnt > 0:
            world_bad_lr.append({"object": o.name, "bad_verts": bad_cnt, "mean_x": round(obj_centroid(o).x, 4), "opp_bones": sorted(sample_bones)})
    report["world_bad_lr"] = world_bad_lr
    assert len(world_bad_lr) == 0, f"CRITICAL WORLD_BAD_LR FAILURE: {world_bad_lr}"
    return report


def main() -> None:
    # 1. Open canonical 00_base_body (CLARA_RIG + temporary weight donor)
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

    arm = bpy.data.objects["CLARA_RIG"]
    donor = bpy.data.objects["Clara_BaseBody"]
    donor.name = "_SRC_BaseBody_WeightDonor"
    donor.hide_render = True
    # Drop base-body preview eyes/teeth/tongue & purge orphans BEFORE appending 01_head_hair_neck (zero material collisions!)
    for drop_name in ("Clara_Eyes", "Clara_Teeth", "Clara_Tongue"):
        o = bpy.data.objects.get(drop_name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    rig_col = bpy.data.collections.get("CLARA_RIG_COL") or bpy.data.collections.new("CLARA_RIG_COL")
    if rig_col.name not in scene.collection.children:
        scene.collection.children.link(rig_col)
    for c in list(arm.users_collection):
        c.objects.unlink(arm)
    rig_col.objects.link(arm)

    # 2. Append PART_01 .. PART_08 cleanly & audit zero material collisions
    cols: dict[str, bpy.types.Collection] = {}
    all_part_meshes: list[bpy.types.Object] = []
    collision_suffixes = []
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
        for o in appended_col.objects:
            if o.type == "MESH":
                o.hide_render = False
                o.hide_viewport = False
                all_part_meshes.append(o)
                for s in o.material_slots:
                    if s.material and s.material.name not in before_mats and ".00" in s.material.name:
                        collision_suffixes.append((folder, o.name, s.material.name))
        print(f"[assemble] Appended {dst_col_name}: {len([o for o in appended_col.objects if o.type == 'MESH'])} meshes")

    if collision_suffixes:
        print("[WARN] Material collision suffixes detected:", collision_suffixes)

    # 3. Clean transforms & bake WeightedNormal modifiers
    mod_stats = apply_weighted_normals_and_scale(all_part_meshes)
    print("[assemble] Modifiers/scale:", mod_stats)

    # 4. Outward normal audit & repair on every closed shell (fixes Clara_Teeth!)
    normals_fixed = repair_closed_shell_normals()
    print("[assemble] Closed-shell normals fixed:", normals_fixed)

    # 5. Material hygiene (sheen=0, roughness>=0.045, coat_roughness>=0.045, dark-alpha cornea, blended glass)
    mat_stats = sanitize_materials()
    print("[assemble] Material hygiene:", mat_stats)

    # 6. Seam & clearance solver across ALL Clara interfaces
    bpy.context.view_layer.update()
    seam_audit, tucked_collar_indices = solve_all_seams(cols)
    seam_audit["material_collision_suffixes"] = collision_suffixes
    seam_audit["inverted_normals_fixed"] = normals_fixed
    seam_audit["material_hygiene"] = mat_stats
    seam_audit["modifier_hygiene"] = mod_stats

    # 7. Authoritative rig binding (53 deform bones, 14 CTRL_*, Dual Quat, <=4 w/v)
    bind_report = bind_all_parts(cols, arm, donor, tucked_collar_indices)
    seam_audit["binding"] = bind_report
    print("[assemble] Binding:", json.dumps({k: v for k, v in bind_report.items() if k != "boot_sole_hinges"}))

    # 8. Delete temporary weight donor & unused base collections/slots/orphans
    bpy.data.objects.remove(donor, do_unlink=True)
    kept_col_names = {c.name for c in cols.values()} | {rig_col.name}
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
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # 9. Strict T-Pose rest state on CLARA_RIG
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

    # Pack all textures into master blend
    bpy.ops.file.pack_all()

    seam_audit["unused_slots_removed"] = removed_slots
    seam_audit["final_material_count"] = len(bpy.data.materials)
    seam_audit["final_image_count"] = len(bpy.data.images)
    seam_audit["collections"] = {c.name: len(c.objects) for c in bpy.data.collections}

    audit_path = ASSEMBLY_DIR / "seam_audit.json"
    audit_path.write_text(json.dumps(seam_audit, indent=2), encoding="utf-8")
    out_blend = DIST_DIR / "clara_reyes_master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[assemble] SAVED {out_blend} ({out_blend.stat().st_size / 1048576:.2f} MB)")
    print(f"[assemble] SAVED {audit_path}")
    print("[assemble] Global metrics:", json.dumps(seam_audit["global_metrics"]))
    print("[assemble] Total BVH overlap pairs:", seam_audit["total_bvh_overlap_pairs"])
    for k, v in seam_audit["bvh_overlaps"].items():
        if v["overlap_pairs"] > 0:
            print(f"  [OVERLAP] {k}: {v['overlap_pairs']} -> {v['details']}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
