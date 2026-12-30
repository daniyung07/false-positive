"""Wave 3 Master Assembly for Sgt. Marcus 'Zero' Cole (1.85 m) in Blender 5.3.1.

Assembles parts/00_base_body (rig + temporary weight donor) + parts/01..09 into
dist/marcus_zero_master.blend with:
  - Zero duplicate naked inner skin (weight donor removed after transfer)
  - Seam/clearance verification & surgical tuck fixes (assembly/seam_audit.json)
  - Authoritative 53-bone Mixamo + 14-CTRL rig binding (Dual Quat, rigid gear
    firewalls, L->R mirrored arm/glove weights, DQ pelvic crotch firewall,
    ball-of-foot ToeBase hinge)
  - Strict Blender 5.3.1 hygiene: scale=(1,1,1), sheen=0.0, roughness>=0.045,
    coat_roughness>=0.045, packed textures, zero unused mats/slots/orphans.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)
DIST_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045

PART_SPECS = [
    ("01_head_face_neck", "head_face_neck.blend", "PART_HEAD_FACE_NECK", "PART_01_HEAD_FACE_NECK", "H_"),
    ("02_helmet_goggles_comms", "helmet_goggles_comms.blend", "PART_HELMET_GOGGLES_COMMS", "PART_02_HELMET_GOGGLES_COMMS", "HGC_"),
    ("03_combat_shirt_arms", "combat_shirt_arms.blend", "PART_COMBAT_SHIRT_ARMS", "PART_03_COMBAT_SHIRT_ARMS", "SH_"),
    ("04_hands_gloves", "hands_gloves.blend", "PART_HANDS_GLOVES", "PART_04_HANDS_GLOVES", "GL_"),
    ("05_plate_carrier_vest", "plate_carrier_vest.blend", "PART_PLATE_CARRIER_VEST", "PART_05_PLATE_CARRIER_VEST", "VC_"),
    ("06_belt_holster_pouches", "belt_holster_pouches.blend", "PART_BELT_HOLSTER_POUCHES", "PART_06_BELT_HOLSTER_POUCHES", "BH_"),
    ("07_combat_pants_legs", "combat_pants_legs.blend", "PART_COMBAT_PANTS_LEGS", "PART_07_COMBAT_PANTS_LEGS", "PT_"),
    ("08_kneepads_straps", "kneepads_straps.blend", "PART_KNEEPADS_STRAPS", "PART_08_KNEEPADS_STRAPS", "KP_"),
    ("09_combat_boots", "combat_boots.blend", "PART_COMBAT_BOOTS", "PART_09_COMBAT_BOOTS", "BT_"),
]

# Explicit rename of colliding material names per part before append
MAT_COLLISION_RENAMES = {
    "02_helmet_goggles_comms": {"Mat_Velcro_Loop": "Mat_Helmet_VelcroLoop"},
    "05_plate_carrier_vest": {"Mat_Velcro_Loop": "Mat_Vest_VelcroLoop"},
}


def smoothstep(x: float, e0: float, e1: float) -> float:
    if e1 <= e0:
        return 0.0 if x < e0 else 1.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def bvh_from_objects(objs: list[bpy.types.Object]) -> BVHTree:
    """Build combined world-space BVHTree from a list of mesh objects."""
    verts = []
    polys = []
    off = 0
    for o in objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        verts.extend([mw @ v.co for v in o.data.vertices])
        for p in o.data.polygons:
            polys.append(tuple(i + off for i in p.vertices))
        off += len(o.data.vertices)
    return BVHTree.FromPolygons(verts, polys)


def signed_clearance(pt: Vector, bvh: BVHTree) -> tuple[float, Vector, Vector]:
    """Return (signed_dist, nearest_loc, nearest_normal); + is outside."""
    loc, nrm, _idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return (999.0, pt.copy(), Vector((0, 0, 1)))
    if nrm.length > 1e-8:
        sgn = 1.0 if (pt - loc).dot(nrm) >= 0.0 else -1.0
    else:
        sgn = 1.0
    return (sgn * dist, loc, nrm)


def summarize_clearances(pts: list[Vector], bvh: BVHTree) -> dict:
    if not pts:
        return {"count": 0}
    vals = sorted(signed_clearance(p, bvh)[0] * 1000.0 for p in pts)
    n = len(vals)
    return {
        "count": n,
        "min_mm": round(vals[0], 2),
        "p05_mm": round(vals[int(0.05 * (n - 1))], 2),
        "median_mm": round(vals[n // 2], 2),
        "mean_mm": round(sum(vals) / n, 2),
        "p95_mm": round(vals[int(0.95 * (n - 1))], 2),
        "max_mm": round(vals[-1], 2),
    }


def sanitize_materials() -> dict:
    """Enforce sheen=0.0, roughness>=0.045, coat_roughness>=0.045 across all materials."""
    stats = {"sheen_zeroed": 0, "rough_clamped": 0, "coat_rough_clamped": 0, "elastic_darkened": False}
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

        # Optional Wave 3 lookdev note (#46, #58): subtly darken 06 elastic leg straps
        # so they harmonize with charcoal boots & kneepads while preserving rib detail.
        if mat.name == "Mat_Holster_ElasticStrap":
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and bsdf.inputs["Base Color"].is_linked:
                lnk = bsdf.inputs["Base Color"].links[0]
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.label = "Wave3_ElasticDarken"
                hsv.location = (bsdf.location.x - 180, bsdf.location.y + 180)
                hsv.inputs["Saturation"].default_value = 0.90
                hsv.inputs["Value"].default_value = 0.62
                src_sock = lnk.from_socket
                nt.links.remove(lnk)
                nt.links.new(src_sock, hsv.inputs["Color"])
                nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
                stats["elastic_darkened"] = True

        # Fix Wave 3 QA #64: Mat_Marcus_EyeCornea used Transparent+Glossy+Mix (no Principled BSDF),
        # causing glTF 2.0 to export an empty opaque white material! Replace with glTF-native alpha blend.
        if mat.name == "Mat_Marcus_EyeCornea":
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
            stats["cornea_fixed"] = True
    return stats


def apply_weighted_normals_and_scale(objs: list[bpy.types.Object]) -> dict:
    """Apply scale=(1,1,1) and bake WEIGHTED_NORMAL modifiers into split normals."""
    applied_wn = 0
    applied_scale = 0
    for obj in objs:
        if obj.type != "MESH":
            continue
        # Ensure clean transform
        if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            applied_scale += 1
        # Remove any pre-existing Armature modifiers (we bind cleanly to MARCUS_RIG)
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


def world_verts(obj: bpy.types.Object) -> list[Vector]:
    mw = obj.matrix_world
    return [mw @ v.co for v in obj.data.vertices]


def clear_all_vgroups(obj: bpy.types.Object) -> None:
    obj.vertex_groups.clear()


def bind_rigid_single_bone(obj: bpy.types.Object, arm: bpy.types.Object, bone_name: str) -> None:
    clear_all_vgroups(obj)
    vg = obj.vertex_groups.new(name=bone_name)
    all_idx = list(range(len(obj.data.vertices)))
    if all_idx:
        vg.add(all_idx, 1.0, "REPLACE")
    obj.parent = arm
    obj.parent_type = "OBJECT"
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True


def bind_boot_sole_rigid(obj: bpy.types.Object, arm: bpy.types.Object, side: str, toe_y: float) -> dict:
    """100% rigid Foot/ToeBase hinge for boot sole region (00_Master_Rig_Standards §6.1)."""
    foot_b = f"mixamorig:{side}Foot"
    toe_b = f"mixamorig:{side}ToeBase"
    clear_all_vgroups(obj)
    vg_f = obj.vertex_groups.new(name=foot_b)
    vg_t = obj.vertex_groups.new(name=toe_b)
    mw = obj.matrix_world
    # Ball-of-foot transition centered directly at Mixamo ToeBase.head.y (toe_y ≈ -0.1265 m)
    toe_lo = (-toe_y) - 0.030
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
    obj.parent = arm
    obj.parent_type = "OBJECT"
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True
    return {"toe_verts": toe_cnt, "toe_y_ref": round(toe_y, 5)}


def build_donor_kdtree_and_weights(
    donor: bpy.types.Object,
    deform_names: set[str],
    x_filter: str | None = None,
) -> tuple[list[tuple[Vector, dict[str, float]]], list[Vector]]:
    """Precompute donor vertex positions + normalized deform weights."""
    from mathutils.kdtree import KDTree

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
    kd,
    allowed_bones: set[str] | None = None,
    k: int = 4,
    mirror_from_left: bool = False,
    fallback_bone: str | None = None,
    post_filter=None,
) -> dict:
    """Inverse-distance weighted k-NN transfer from donor mesh, capped to 4 influences & normalized."""
    clear_all_vgroups(obj)
    mw = obj.matrix_world
    vgroups_cache: dict[str, bpy.types.VertexGroup] = {}

    def get_vg(bn: str) -> bpy.types.VertexGroup:
        vg = vgroups_cache.get(bn)
        if vg is None:
            vg = obj.vertex_groups.new(name=bn)
            vgroups_cache[bn] = vg
        return vg

    fallback_used = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        q = Vector((-p.x, p.y, p.z)) if mirror_from_left else p
        hits = kd.find_n(q, k)
        accum: dict[str, float] = {}
        total_inv = 0.0
        for _loc, idx, dist in hits:
            inv = 1.0 / max(dist * dist, 1e-8)
            total_inv += inv
            src_w = records[idx][1]
            for bn, w in src_w.items():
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

        # Cap strictly to top 4 weights & normalize to 1.0000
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

    obj.parent = arm
    obj.parent_type = "OBJECT"
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True
    return {"verts": len(obj.data.vertices), "groups": len(vgroups_cache), "fallback_used": fallback_used}


def enforce_boot_collar_and_seam_fixes(cols: dict[str, bpy.types.Collection], arm: bpy.types.Object) -> dict:
    """Audit all critical Wave 3 part interfaces and perform minimal surgical tuck fixes."""
    audit = {}

    def get_objs(col_key: str) -> list[bpy.types.Object]:
        return [o for o in cols[col_key].objects if o.type == "MESH"]

    # --- SEAM 1: 07_combat_pants_legs cuffs vs 09_combat_boots padded tongue/eyestay/collar ---
    pants_main = bpy.data.objects.get("Pants_MainShell")
    boots_objs = get_objs("09_combat_boots")
    boot_bvh = bvh_from_objects([o for o in boots_objs if "Outsole" not in o.name and "Lug" not in o.name])
    # Collect per-side boot collar envelopes at Z=[0.195, 0.240]
    boot_meta = json.loads((PARTS_DIR / "09_combat_boots" / "metadata.json").read_text())
    collar_cx_l = boot_meta["datums_m"]["collar_center_left_m"][0]
    collar_cy_l = boot_meta["datums_m"]["collar_center_left_m"][1]
    rx_in = boot_meta["datums_m"]["collar_inner_radius_x_m"] - 0.0020  # 2mm clear inside inner collar
    ry_in = boot_meta["datums_m"]["collar_inner_radius_y_m"] - 0.0025

    tucked_verts = 0
    before_cuff_front_y = {"L": 999.0, "R": 999.0}
    after_cuff_front_y = {"L": 999.0, "R": 999.0}
    if pants_main is not None:
        mw = pants_main.matrix_world
        mwi = mw.inverted()
        for v in pants_main.data.vertices:
            p = mw @ v.co
            if 0.190 <= p.z <= 0.268:
                side = "L" if p.x >= 0.0 else "R"
                cx = collar_cx_l if side == "L" else -collar_cx_l
                cy = collar_cy_l
                if p.z <= 0.236:
                    before_cuff_front_y[side] = min(before_cuff_front_y[side], p.y)
                # Blend tuck from 1.0 at Z<=0.232 down to 0.0 at Z=0.268 (smoothly preserving ankle blouse!)
                t_z = 1.0 - smoothstep(p.z, 0.228, 0.268)
                dx = p.x - cx
                dy = p.y - cy
                # Check ellipse normalized radius against inner boot opening (especially front tongue side dy < 0!)
                rx_lim = rx_in + (1.0 - t_z) * 0.024
                ry_lim = (ry_in - (0.004 if dy < 0 else 0.0)) + (1.0 - t_z) * 0.026
                norm_r = math.hypot(dx / max(rx_lim, 1e-4), dy / max(ry_lim, 1e-4))
                if norm_r > 1.0 and t_z > 0.01:
                    scale_target = (1.0 / norm_r) * 0.96
                    # Blend only when below collar crest or gently funnel toward opening
                    fac = t_z * 0.98
                    nx = cx + dx * (1.0 + (scale_target - 1.0) * fac)
                    ny = cy + dy * (1.0 + (scale_target - 1.0) * fac)
                    v.co = mwi @ Vector((nx, ny, p.z))
                    tucked_verts += 1
                    p = mw @ v.co
                if p.z <= 0.236:
                    after_cuff_front_y[side] = min(after_cuff_front_y[side], p.y)
        pants_main.data.update()

    # Also check Pants outseam/inseam/cuff trim strips near Z<0.268 and tuck them identically!
    seam_tucked = 0
    for o in get_objs("07_combat_pants_legs"):
        if o == pants_main:
            continue
        mw = o.matrix_world
        mwi = mw.inverted()
        changed = False
        for v in o.data.vertices:
            p = mw @ v.co
            if 0.190 <= p.z <= 0.268:
                side = "L" if p.x >= 0.0 else "R"
                cx = collar_cx_l if side == "L" else -collar_cx_l
                cy = collar_cy_l
                t_z = 1.0 - smoothstep(p.z, 0.228, 0.268)
                dx = p.x - cx
                dy = p.y - cy
                rx_lim = rx_in + (1.0 - t_z) * 0.024
                ry_lim = (ry_in - (0.004 if dy < 0 else 0.0)) + (1.0 - t_z) * 0.026
                norm_r = math.hypot(dx / max(rx_lim, 1e-4), dy / max(ry_lim, 1e-4))
                if norm_r > 1.0 and t_z > 0.01:
                    scale_target = (1.0 / norm_r) * 0.96
                    fac = t_z * 0.98
                    nx = cx + dx * (1.0 + (scale_target - 1.0) * fac)
                    ny = cy + dy * (1.0 + (scale_target - 1.0) * fac)
                    v.co = mwi @ Vector((nx, ny, p.z))
                    changed = True
                    seam_tucked += 1
        if changed:
            o.data.update()

    # Also gently tuck any Pants_MainShell vertex at Z=[0.190, 0.236] that still protrudes outside boot tongue/collar
    # Check inner distance relative to boot collar center vs boot tongue nearest surface
    boot_tongue_pts = []
    for side in ("L", "R"):
        tobj = bpy.data.objects.get(f"Boot_Tongue_{side}")
        if tobj:
            boot_tongue_pts.extend([p for p in world_verts(tobj) if p.z >= 0.190])
    audit["pants_boot_cuff_tuck"] = {
        "pants_main_tucked_verts": tucked_verts,
        "pants_trim_tucked_verts": seam_tucked,
        "before_cuff_front_min_y": {k: round(v, 5) for k, v in before_cuff_front_y.items()},
        "after_cuff_front_min_y": {k: round(v, 5) for k, v in after_cuff_front_y.items()},
        "boot_collar_center_L": [collar_cx_l, collar_cy_l, 0.23],
        "boot_inner_radii_m": [round(rx_in, 5), round(ry_in, 5)],
        "boot_tongue_front_y_range": [
            round(min(p.y for p in boot_tongue_pts), 5),
            round(max(p.y for p in boot_tongue_pts), 5),
        ] if boot_tongue_pts else [],
    }

    # --- SEAM 2: 03_combat_shirt_arms forearms/bandage vs 04_hands_gloves cuffs ---
    glove_l = bpy.data.objects.get("Marcus_Glove_L")
    glove_r = bpy.data.objects.get("Marcus_Glove_R")
    fa_l = bpy.data.objects.get("Forearm_Bare_L")
    fa_r = bpy.data.objects.get("Forearm_Bare_R")
    band_l = bpy.data.objects.get("Bandage_Gauze_L")

    def glove_wrist_bounds(obj):
        if obj is None:
            return {}
        pts = [p for p in world_verts(obj) if abs(p.x) <= 0.765]
        return {
            "abs_x_min": round(min(abs(p.x) for p in pts), 5),
            "abs_x_max": round(max(abs(p.x) for p in pts), 5),
            "y_range": [round(min(p.y for p in pts), 5), round(max(p.y for p in pts), 5)],
            "z_range": [round(min(p.z for p in pts), 5), round(max(p.z for p in pts), 5)],
        }

    # Ensure distal bandage (X > 0.720) & bare forearms (|X| > 0.722) stay tucked neatly inside glove inner cuff radius
    bandage_tucked = 0
    forearm_tucked = 0
    for fa_obj, gl_obj, side_sgn in [(fa_l, glove_l, 1.0), (fa_r, glove_r, -1.0)]:
        if fa_obj is None or gl_obj is None:
            continue
        gl_cuff_pts = [p for p in world_verts(gl_obj) if 0.718 <= abs(p.x) <= 0.758]
        if not gl_cuff_pts:
            continue
        cy = sum(p.y for p in gl_cuff_pts) / len(gl_cuff_pts)
        cz = sum(p.z for p in gl_cuff_pts) / len(gl_cuff_pts)
        # Measure inner opening (10th percentile radius in YZ around cuff centroid)
        ry_in_g = max(0.020, sorted(abs(p.y - cy) for p in gl_cuff_pts)[len(gl_cuff_pts) // 2] * 0.78)
        rz_in_g = max(0.018, sorted(abs(p.z - cz) for p in gl_cuff_pts)[len(gl_cuff_pts) // 2] * 0.78)
        mw = fa_obj.matrix_world
        mwi = mw.inverted()
        for v in fa_obj.data.vertices:
            p = mw @ v.co
            ax = abs(p.x)
            if ax > 0.718:
                t = smoothstep(ax, 0.718, 0.742)
                dy = p.y - cy
                dz = p.z - cz
                nr = math.hypot(dy / ry_in_g, dz / rz_in_g)
                if nr > 1.0 and t > 0.01:
                    s = 1.0 + ((0.95 / nr) - 1.0) * t
                    v.co = mwi @ Vector((p.x, cy + dy * s, cz + dz * s))
                    forearm_tucked += 1
        fa_obj.data.update()

    if band_l is not None and glove_l is not None:
        gl_cuff_pts = [p for p in world_verts(glove_l) if 0.720 <= p.x <= 0.758]
        if gl_cuff_pts:
            cy = sum(p.y for p in gl_cuff_pts) / len(gl_cuff_pts)
            cz = sum(p.z for p in gl_cuff_pts) / len(gl_cuff_pts)
            ry_in_g = max(0.024, sorted(abs(p.y - cy) for p in gl_cuff_pts)[len(gl_cuff_pts) // 2] * 0.88)
            rz_in_g = max(0.022, sorted(abs(p.z - cz) for p in gl_cuff_pts)[len(gl_cuff_pts) // 2] * 0.88)
            mw = band_l.matrix_world
            mwi = mw.inverted()
            # Measure max distal radius once so we scale uniformly without collapsing spiral layers!
            distal_nr = [
                math.hypot(((mw @ v.co).y - cy) / ry_in_g, ((mw @ v.co).z - cz) / rz_in_g)
                for v in band_l.data.vertices
                if (mw @ v.co).x > 0.720
            ]
            max_nr = max(distal_nr) if distal_nr else 1.0
            uni_scale = max(0.88, min(1.0, 0.96 / max(max_nr, 1e-4)))
            if uni_scale < 0.999:
                for v in band_l.data.vertices:
                    p = mw @ v.co
                    if p.x > 0.714:
                        t = smoothstep(p.x, 0.714, 0.742)
                        s = 1.0 + (uni_scale - 1.0) * t
                        v.co = mwi @ Vector((p.x, cy + (p.y - cy) * s, cz + (p.z - cz) * s))
                        bandage_tucked += 1
                band_l.data.update()
        # Verify zero degenerate faces on Bandage_Gauze_L
        bm = bmesh.new()
        bm.from_mesh(band_l.data)
        if any(f.calc_area() <= 1e-8 for f in bm.faces):
            bmesh.ops.dissolve_degenerate(bm, dist=2e-5, edges=bm.edges)
            bm.to_mesh(band_l.data)
            band_l.data.update()
        bm.free()

    audit["shirt_glove_wrist"] = {
        "glove_L_cuff": glove_wrist_bounds(glove_l),
        "glove_R_cuff": glove_wrist_bounds(glove_r),
        "forearm_L_max_x": round(max(p.x for p in world_verts(fa_l)), 5) if fa_l else None,
        "forearm_R_min_x": round(min(p.x for p in world_verts(fa_r)), 5) if fa_r else None,
        "bandage_L_max_x": round(max(p.x for p in world_verts(band_l)), 5) if band_l else None,
        "forearm_tucked_verts": forearm_tucked,
        "bandage_tucked_verts": bandage_tucked,
    }

    # --- NORMAL FIX: Recalculate inverted closed-shell normals (Shirt_Knit_Torso, Marcus_Teeth) ---
    normals_fixed = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.normal_update()
        if bm.faces and all(e.is_manifold and len(e.link_faces) == 2 for e in bm.edges):
            vol = bm.calc_volume(signed=True)
            if vol < -1e-9:
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                bm.to_mesh(o.data)
                o.data.update()
                normals_fixed.append({"object": o.name, "old_signed_vol": round(vol, 7)})
        bm.free()
    audit["inverted_normals_fixed"] = normals_fixed
    print("[assemble] Inverted normals fixed:", normals_fixed)

    # --- SEAM 3: 05_plate_carrier_vest vs 03_combat_shirt_arms ---
    # Wave 4 #80: Lower plate carrier vest cleanly by -0.024 m so bottom of triple PMAG shingle
    # sits ~4-5 cm above duty belt matching refs/front.jpg. Dial back slightly if shoulder pads clip.
    shirt_objs = [o for o in get_objs("03_combat_shirt_arms") if "Shirt_" in o.name]
    shirt_bvh = bvh_from_objects(shirt_objs)
    vest_objs = get_objs("05_plate_carrier_vest")
    vest_dz = -0.024
    # First probe how low Vest_ShoulderPad_L/R inner underside can go before pinching traps
    trap_z_max = max(
        (p.z for o in shirt_objs if o.name in ("Shirt_Knit_Torso", "Shirt_Sleeve_L", "Shirt_Sleeve_R")
         for p in world_verts(o) if 0.08 <= abs(p.x) <= 0.16 and abs(p.y) <= 0.05),
        default=1.55,
    )
    pad_l_obj = bpy.data.objects.get("Vest_ShoulderPad_L")
    pad_r_obj = bpy.data.objects.get("Vest_ShoulderPad_R")
    pad_under_z = None
    if pad_l_obj:
        mid_pts = [p.z for p in world_verts(pad_l_obj) if 0.08 <= abs(p.x) <= 0.15 and abs(p.y) <= 0.04]
        if mid_pts:
            # Estimate inner underside of pad (lower quartile of top strap band)
            s_pts = sorted(mid_pts)
            pad_under_z = s_pts[0]
    for vo in vest_objs:
        mw_v = vo.matrix_world
        mwi_v = mw_v.inverted()
        for v in vo.data.vertices:
            p = mw_v @ v.co
            v.co = mwi_v @ Vector((p.x, p.y, p.z + vest_dz))
        vo.data.update()
    bpy.context.view_layer.update()
    audit["vest_z_shift_m"] = vest_dz
    audit["shirt_trap_top_z_m"] = round(trap_z_max, 5)
    audit["vest_pad_under_z_before_m"] = round(pad_under_z, 5) if pad_under_z else None

    vest_check = {}
    for vn in ["Vest_Antenna_Whip_Left", "Vest_CommsCable_Coiled_Left", "Vest_ShoulderPad_L", "Vest_ShoulderPad_R", "Vest_FrontBag_Main", "Vest_RearBag_Main"]:
        vo = bpy.data.objects.get(vn)
        if vo:
            vest_check[vn] = summarize_clearances(world_verts(vo), shirt_bvh)
    # Check raglan crest sliver under shoulder pads
    rag_l = bpy.data.objects.get("Shirt_Raglan_Seam_L")
    pad_l = bpy.data.objects.get("Vest_ShoulderPad_L")
    if rag_l and pad_l:
        pad_bvh = bvh_from_objects([pad_l, bpy.data.objects.get("Vest_ShoulderStrap_L") or pad_l])
        top_rag = [p for p in world_verts(rag_l) if p.z > 1.54]
        vest_check["left_raglan_crest_vs_strap"] = summarize_clearances(top_rag, pad_bvh)
    # Log vest-to-belt vertical gap after shift
    belt_duty = bpy.data.objects.get("Belt_Duty_Main")
    if vest_objs and belt_duty:
        v_min_z = min(p.z for vo in vest_objs for p in world_verts(vo))
        b_max_z = max(p.z for p in world_verts(belt_duty))
        pmag_min_z = min(
            p.z for vo in vest_objs
            if any(k in vo.name for k in ("Mag", "Pouch", "Shingle", "FrontBag"))
            for p in world_verts(vo)
        )
        vest_check["vest_min_z_m"] = round(v_min_z, 5)
        vest_check["belt_max_z_m"] = round(b_max_z, 5)
        vest_check["vest_to_belt_gap_cm"] = round((v_min_z - b_max_z) * 100.0, 2)
        vest_check["front_pouch_to_belt_gap_cm"] = round((pmag_min_z - b_max_z) * 100.0, 2)
    audit["vest_vs_shirt"] = vest_check

    # --- SEAM 4: 06_belt_holster_pouches vs 07_combat_pants_legs ---
    # Gently dip the inner-thigh arc of Holster_LegStrap_Upper_R below pants crotch (Z=0.7923)
    strap_u = bpy.data.objects.get("Holster_LegStrap_Upper_R")
    strap_u_dipped = 0
    if strap_u is not None:
        mw = strap_u.matrix_world
        mwi = mw.inverted()
        for v in strap_u.data.vertices:
            p = mw @ v.co
            if p.x > -0.140:
                t_in = smoothstep(p.x, -0.140, -0.015)
                dz = -0.044 * t_in
                nx = p.x - 0.008 * smoothstep(p.x, -0.055, -0.005)
                v.co = mwi @ Vector((nx, p.y, p.z + dz))
                strap_u_dipped += 1
        strap_u.data.update()
    audit["holster_strap_upper_dipped_verts"] = strap_u_dipped

    pants_bvh = bvh_from_objects([o for o in get_objs("07_combat_pants_legs") if o.name in ("Pants_MainShell", "Pants_Waistband", "Pants_BeltLoops")])
    if pants_main:
        pm_bvh = bvh_from_objects([pants_main])
    else:
        pm_bvh = pants_bvh
    belt_check = {}
    for bn in ["Belt_Duty_Main", "Holster_LegShroud_R", "Holster_LegStrap_Upper_R", "Holster_LegStrap_Lower_R", "Pouch_OliveLeft_Cell2", "Pouch_NavyRightRear"]:
        bo = bpy.data.objects.get(bn)
        if bo:
            belt_check[bn] = summarize_clearances(world_verts(bo), pm_bvh)
    audit["belt_holster_vs_pants"] = belt_check

    # --- SEAM 5: 08_kneepads_straps vs 07_combat_pants_legs v6 ---
    knee_check = {}
    knee_pushed = 0
    for kn in ["Kneepad_Gusset_L", "Kneepad_Gusset_R", "Kneepad_Shell_L", "Kneepad_Shell_R", "Kneepad_StrapUpper_L", "Kneepad_StrapUpper_R", "Kneepad_StrapLower_L", "Kneepad_StrapLower_R"]:
        ko = bpy.data.objects.get(kn)
        if not ko:
            continue
        pts = world_verts(ko)
        knee_check[kn] = summarize_clearances(pts, pm_bvh)
        # If any outer strap vertex pokes inside pants v6 popliteal fold peak, push cleanly out +1.8 mm
        if "Strap" in kn:
            mw = ko.matrix_world
            mwi = mw.inverted()
            changed = False
            for v in ko.data.vertices:
                p = mw @ v.co
                sd, loc, nrm = signed_clearance(p, pm_bvh)
                if sd < 0.0008 and nrm.length > 1e-6:
                    # Only push outward if normal points broadly away from leg axis
                    leg_cx = 0.159 if p.x >= 0 else -0.159
                    rad = Vector((p.x - leg_cx, p.y - 0.02, 0.0))
                    if rad.length > 1e-4 and nrm.dot(rad.normalized()) > 0.15:
                        v.co = mwi @ (loc + nrm * 0.0020)
                        knee_pushed += 1
                        changed = True
            if changed:
                ko.data.update()
                knee_check[f"{kn}_after"] = summarize_clearances(world_verts(ko), pm_bvh)
    audit["kneepads_vs_pants"] = knee_check
    audit["kneepads_strap_verts_pushed_out"] = knee_pushed

    # --- SEAM 6: 02_helmet_goggles_comms vs 01_head_face_neck ---
    head_mesh = bpy.data.objects.get("Marcus_HeadFaceNeck")
    if head_mesh:
        head_bvh = bvh_from_objects([head_mesh])
        cup_obj = bpy.data.objects.get("Chinstrap_ChinCup")
        if cup_obj is not None:
            cup_before = summarize_clearances(world_verts(cup_obj), head_bvh)
            cup_orig_pts = world_verts(cup_obj)

            # v8 strengthened chin tip (+2-3 mm fwd); shifting cup -5.0 mm Y / -1.8 mm Z with 1.10x X-flare
            # hugs the 37.9 mm jaw cleanly and clears BOTH vertices (>= +2.2 mm) AND bilinear inner/outer faces (>= 0 mm).
            cup_dy = -0.0050
            cup_dz = -0.0018
            cup_fx = 0.10
            min_vert_target_m = 0.0022

            if cup_obj.data.users > 1:
                cup_obj.data = cup_obj.data.copy()
            mw_c = cup_obj.matrix_world
            mwi_c = mw_c.inverted()
            cup_pushed_extra = 0
            for v in cup_obj.data.vertices:
                p = mw_c @ v.co
                np_w = Vector((p.x * (1.0 + cup_fx), p.y + cup_dy, p.z + cup_dz))
                sd, loc, nrm = signed_clearance(np_w, head_bvh)
                if sd < min_vert_target_m and nrm.length > 1e-6:
                    np_w = loc + nrm * min_vert_target_m
                    cup_pushed_extra += 1
                v.co = mwi_c @ np_w
            cup_obj.data.update()

            # Smoothly blend adjacent Chinstrap_Lower_L/R strap tips (rigid within 5 mm, smoothstep taper to 0 at 35 mm)
            # so straps stay solidly seated inside the cup socket with zero gap or buckle drift.
            lower_blended = {}
            cup_new_pts = world_verts(cup_obj)
            for lnm in ("Chinstrap_Lower_L", "Chinstrap_Lower_R"):
                l_obj = bpy.data.objects.get(lnm)
                if l_obj is None:
                    continue
                if l_obj.data.users > 1:
                    l_obj.data = l_obj.data.copy()
                mw_l = l_obj.matrix_world
                mwi_l = mw_l.inverted()
                orig_gap_mm = min(min((p - cp).length for cp in cup_orig_pts) for p in world_verts(l_obj)) * 1000.0
                moved_cnt = 0
                max_buckle_disp_mm = 0.0
                for v in l_obj.data.vertices:
                    p = mw_l @ v.co
                    dc = min((p - cp).length for cp in cup_orig_pts)
                    t = 1.0 - smoothstep(dc, 0.005, 0.035)
                    if t > 1e-5:
                        disp = Vector((p.x * cup_fx, cup_dy, cup_dz)) * t
                        v.co = mwi_l @ (p + disp)
                        moved_cnt += 1
                        if dc > 0.032:
                            max_buckle_disp_mm = max(max_buckle_disp_mm, disp.length * 1000.0)
                l_obj.data.update()
                new_gap_mm = min(min((p - cp).length for cp in cup_new_pts) for p in world_verts(l_obj)) * 1000.0
                lower_blended[lnm] = {
                    "verts_blended": moved_cnt,
                    "min_dist_to_cup_before_mm": round(orig_gap_mm, 3),
                    "min_dist_to_cup_after_mm": round(new_gap_mm, 3),
                    "max_buckle_end_disp_mm": round(max_buckle_disp_mm, 3),
                }

            # Verify BOTH vertex clearances AND 5x5 bilinear face surface samples (catches bow-in between bevel verts!)
            cup_after = summarize_clearances(cup_new_pts, head_bvh)
            chincup_neg_verts = sum(1 for p in cup_new_pts if signed_clearance(p, head_bvh)[0] < 0.0)
            front_face_min_mm = 999.0
            all_face_min_mm = 999.0
            face_neg_samples = 0
            m3_c = mw_c.to_3x3()
            for poly in cup_obj.data.polygons:
                pn = (m3_c @ poly.normal).normalized()
                if len(poly.vertices) == 4:
                    vs = [mw_c @ cup_obj.data.vertices[i].co for i in poly.vertices]
                    for ui in (0.0, 0.25, 0.5, 0.75, 1.0):
                        for vi in (0.0, 0.25, 0.5, 0.75, 1.0):
                            sp = (vs[0] * (1.0 - ui) + vs[1] * ui) * (1.0 - vi) + (vs[3] * (1.0 - ui) + vs[2] * ui) * vi
                            d_mm = signed_clearance(sp, head_bvh)[0] * 1000.0
                            all_face_min_mm = min(all_face_min_mm, d_mm)
                            if pn.y < -0.5:
                                front_face_min_mm = min(front_face_min_mm, d_mm)
                            if d_mm < 0.0:
                                face_neg_samples += 1
                else:
                    sp = mw_c @ poly.center
                    d_mm = signed_clearance(sp, head_bvh)[0] * 1000.0
                    all_face_min_mm = min(all_face_min_mm, d_mm)
                    if pn.y < -0.5:
                        front_face_min_mm = min(front_face_min_mm, d_mm)
                    if d_mm < 0.0:
                        face_neg_samples += 1

            chincup_min_mm = cup_after["min_mm"]
            audit["chincup_clearance_fix"] = {
                "offset_m": [0.0, cup_dy, cup_dz],
                "x_flare_scale": round(1.0 + cup_fx, 3),
                "lower_strap_blend_range_m": [0.005, 0.035],
                "extra_verts_pushed_to_2_2mm": cup_pushed_extra,
                "before": cup_before,
                "after": cup_after,
                "chincup_min_clearance_mm": chincup_min_mm,
                "chincup_penetration_verts": chincup_neg_verts,
                "chincup_front_face_min_mm": round(front_face_min_mm, 2),
                "chincup_all_face_min_mm": round(all_face_min_mm, 2),
                "chincup_face_penetration_samples": face_neg_samples,
                "lower_straps_blended": lower_blended,
            }
            print("[assemble] Chinstrap_ChinCup fix:", json.dumps(audit["chincup_clearance_fix"]))
            assert chincup_min_mm >= 1.5, f"Chinstrap_ChinCup min clearance {chincup_min_mm} mm < +1.5 mm!"
            assert chincup_neg_verts == 0, f"Chinstrap_ChinCup still has {chincup_neg_verts} penetrating verts!"
            assert face_neg_samples == 0, f"Chinstrap_ChinCup still has {face_neg_samples} penetrating face samples!"

        helm_check = {}
        for hn in ["Helmet_Shell", "Goggles_Foam", "Goggles_Frame", "ComTac_EarPad_L", "ComTac_EarPad_R", "BoomMic_Windscreen_L", "Chinstrap_ChinCup", "Chinstrap_Lower_L", "Chinstrap_Lower_R", "Chinstrap_Rear_L", "Chinstrap_Rear_R", "Nape_Cradle"]:
            ho = bpy.data.objects.get(hn)
            if ho:
                helm_check[hn] = summarize_clearances(world_verts(ho), head_bvh)
        audit["helmet_vs_head"] = helm_check

    # --- Also audit exact global bounds & symmetry ---
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    min_z = 999.0
    max_z = -999.0
    for o in all_meshes:
        for p in world_verts(o):
            min_z = min(min_z, p.z)
            max_z = max(max_z, p.z)
    bare_crown = max(p.z for p in world_verts(head_mesh)) if head_mesh else None
    helm_crown = max(p.z for p in world_verts(bpy.data.objects["Helmet_Shell"])) if "Helmet_Shell" in bpy.data.objects else None
    velcro_crown = max(p.z for p in world_verts(bpy.data.objects["Helmet_Velcro_Panels"])) if "Helmet_Velcro_Panels" in bpy.data.objects else None
    audit["global_metrics"] = {
        "min_z_m": round(min_z, 6),
        "max_z_m": round(max_z, 6),
        "bare_crown_z_m": round(bare_crown, 5) if bare_crown else None,
        "helmet_shell_crown_z_m": round(helm_crown, 5) if helm_crown else None,
        "helmet_velcro_crown_z_m": round(velcro_crown, 5) if velcro_crown else None,
        "total_visible_meshes": len(all_meshes),
        "total_verts": sum(len(o.data.vertices) for o in all_meshes),
        "total_polys": sum(len(o.data.polygons) for o in all_meshes),
    }
    return audit


def bind_all_parts(cols: dict[str, bpy.types.Collection], arm: bpy.types.Object, donor: bpy.types.Object) -> dict:
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    report = {"rigid_bindings": 0, "soft_transfers": 0, "deform_bones": len(deform_names)}

    # Precompute full donor KDTree + Left-only donor KDTree (for exact L->R symmetry!)
    donor_all_rec, donor_all_kd = build_donor_kdtree_and_weights(donor, deform_names, x_filter=None)
    donor_l_rec, donor_l_kd = build_donor_kdtree_and_weights(donor, deform_names, x_filter="left")

    # Precompute toe reference Y
    toe_l_y = arm.data.bones["mixamorig:LeftToeBase"].head_local.y
    toe_r_y = arm.data.bones["mixamorig:RightToeBase"].head_local.y

    # --- PART 01: HEAD / FACE / NECK ---
    head_rigid = {"Marcus_Eyes", "Marcus_Eyebrows", "Marcus_Eyelashes", "Marcus_Teeth", "Marcus_Tongue"}
    head_allowed = {"mixamorig:Head", "mixamorig:Neck", "mixamorig:Spine2", "mixamorig:Spine1", "mixamorig:LeftShoulder", "mixamorig:RightShoulder"}

    # Wave 3 QA #68: Revert BVH-normal projection (which pushed collar triangles outward!).
    # Instead pull hidden lower chest/collar skin strictly INWARD toward neck/spine axis (0, 0.018, z)
    # keeping the mesh 100% manifold (Gate 3) AND lock weights to Shirt_Knit_Torso!
    head_mesh = bpy.data.objects.get("Marcus_HeadFaceNeck")
    shirt_torso = bpy.data.objects.get("Shirt_Knit_Torso")
    tucked_collar_verts = set()
    if head_mesh and shirt_torso:
        mw_h = head_mesh.matrix_world
        mwi_h = mw_h.inverted()
        for v in head_mesh.data.vertices:
            p = mw_h @ v.co
            in_vneck = (abs(p.x) < 0.055 and p.y < -0.020 and p.z > 1.515)
            if p.z < 1.564 and not in_vneck:
                # Radial shrink strictly toward vertical axis (0, 0.018, p.z) — NEVER flips outward!
                t_in = smoothstep(1.564 - p.z, 0.0, 0.026)
                dx = p.x
                dy = p.y - 0.018
                # Scale smoothly down to 0.72x radius deep inside shirt (Z<=1.538) -> clear behind BOTH knit torso & Mandarin collar!
                s = 1.0 - 0.28 * t_in
                if p.z < 1.532:
                    s = min(s, 0.65)
                v.co = mwi_h @ Vector((dx * s, 0.018 + dy * s, p.z))
                tucked_collar_verts.add(v.index)
        head_mesh.data.update()
    report["head_collar_tucked_verts"] = len(tucked_collar_verts)

    for o in cols["01_head_face_neck"].objects:
        if o.type != "MESH":
            continue
        if o.name in head_rigid:
            bind_rigid_single_bone(o, arm, "mixamorig:Head")
            report["rigid_bindings"] += 1
        else:
            transfer_weights_knn(o, arm, donor_all_rec, donor_all_kd, allowed_bones=head_allowed, k=4, fallback_bone="mixamorig:Head")
            report["soft_transfers"] += 1

    # --- PART 02: HELMET / GOGGLES / COMMS (100% rigid Head) ---
    for o in cols["02_helmet_goggles_comms"].objects:
        if o.type != "MESH":
            continue
        bind_rigid_single_bone(o, arm, "mixamorig:Head")
        report["rigid_bindings"] += 1

    # --- PART 03: COMBAT SHIRT & ARMS (L->R mirrored weights for R sleeve/forearm!) ---
    shirt_l_allowed = {
        "mixamorig:Spine2", "mixamorig:Spine1", "mixamorig:Neck",
        "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    }
    shirt_r_allowed = {swap_lr_bone(b) for b in shirt_l_allowed}
    torso_allowed = {
        "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck",
        "mixamorig:LeftShoulder", "mixamorig:RightShoulder", "mixamorig:LeftArm", "mixamorig:RightArm",
    }
    shirt_main_objs = []
    shirt_l_sleeve = bpy.data.objects.get("Shirt_Sleeve_L")

    # Gentle armpit rim clear (+1.0 mm strictly on near-zero z-fight band, zero ruffling!)
    armpit_nudged = 0
    if shirt_torso:
        st_bvh = bvh_from_objects([shirt_torso])
        for snm in ("Shirt_Sleeve_L", "Shirt_Sleeve_R"):
            so = bpy.data.objects.get(snm)
            if not so:
                continue
            mw_s = so.matrix_world
            mwi_s = mw_s.inverted()
            changed = False
            for v in so.data.vertices:
                p = mw_s @ v.co
                if 0.14 <= abs(p.x) <= 0.26 and 1.39 <= p.z <= 1.49:
                    sd, loc, nrm = signed_clearance(p, st_bvh)
                    if -0.0016 <= sd <= 0.0008 and nrm.length > 1e-6:
                        v.co = mwi_s @ (loc + nrm * 0.0012)
                        armpit_nudged += 1
                        changed = True
            if changed:
                so.data.update()
    report["shirt_armpit_rim_nudged_verts"] = armpit_nudged
    # Bind torso + L/R main sleeves & forearms first so pockets/patch/bandage inherit cleanly from sleeve!
    for o in cols["03_combat_shirt_arms"].objects:
        if o.type != "MESH":
            continue
        if o.name in ("Shirt_Knit_Torso", "Shirt_Mandarin_Collar", "Shirt_Collar_ZipTape_L", "Shirt_Collar_ZipTape_R",
                      "Shirt_QuarterZip_Placket", "Shirt_QuarterZip_Track"):
            transfer_weights_knn(o, arm, donor_all_rec, donor_all_kd, allowed_bones=torso_allowed, k=6, fallback_bone="mixamorig:Spine2")
            report["soft_transfers"] += 1
            if o.name == "Shirt_Knit_Torso" and head_mesh and tucked_collar_verts:
                st_rec, st_kd = build_donor_kdtree_and_weights(o, deform_names, x_filter=None)
                mw_h = head_mesh.matrix_world
                # Replace weights on tucked lower collar vertices ONLY
                h_vgroups = {vg.name: vg for vg in head_mesh.vertex_groups}
                for vi in tucked_collar_verts:
                    p = mw_h @ head_mesh.data.vertices[vi].co
                    # Only fully lock vertices well below open neckline (blend gently up toward Z=1.564)
                    t_lock = smoothstep(1.564 - p.z, 0.0, 0.020)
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
                    # Remove existing weights on vi and blend with Shirt_Knit_Torso weights
                    gn_map = {vg.index: vg.name for vg in head_mesh.vertex_groups}
                    old_w = {gn_map[g.group]: g.weight for g in head_mesh.data.vertices[vi].groups if g.group in gn_map and g.weight > 1e-5}
                    merged = {}
                    for bn in set(old_w) | set(st_w):
                        merged[bn] = old_w.get(bn, 0.0) * (1.0 - t_lock) + st_w.get(bn, 0.0) * t_lock
                    top = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:4]
                    ts = sum(w for _, w in top)
                    for vg in head_mesh.vertex_groups:
                        vg.remove([vi])
                    for bn, w in top:
                        if bn not in h_vgroups:
                            h_vgroups[bn] = head_mesh.vertex_groups.new(name=bn)
                        h_vgroups[bn].add([vi], w / ts, "REPLACE")
        elif o.name == "Shirt_Zipper_Pull":
            bind_rigid_single_bone(o, arm, "mixamorig:Spine2")
            report["rigid_bindings"] += 1
        elif o.name in ("Shirt_Sleeve_L", "Shirt_Raglan_Seam_L", "Shirt_Cuff_Roll_L"):
            transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones=shirt_l_allowed, k=6, fallback_bone="mixamorig:LeftArm")
            report["soft_transfers"] += 1
            shirt_main_objs.append(o)
        elif o.name in ("Shirt_Sleeve_R", "Shirt_Raglan_Seam_R", "Shirt_Cuff_Roll_R"):
            transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones=shirt_r_allowed, k=6, mirror_from_left=True, fallback_bone="mixamorig:RightArm")
            report["soft_transfers"] += 1
        elif o.name == "Forearm_Bare_L":
            transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones={"mixamorig:LeftForeArm", "mixamorig:LeftHand"}, k=6, fallback_bone="mixamorig:LeftForeArm")
            report["soft_transfers"] += 1
        elif o.name == "Forearm_Bare_R":
            transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones={"mixamorig:RightForeArm", "mixamorig:RightHand"}, k=6, mirror_from_left=True, fallback_bone="mixamorig:RightForeArm")
            report["soft_transfers"] += 1
        elif o.name == "Bandage_Gauze_L":
            transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones={"mixamorig:LeftForeArm", "mixamorig:LeftHand"}, k=6, fallback_bone="mixamorig:LeftForeArm")
            report["soft_transfers"] += 1

    # Pockets & Patch inherit directly from bound Shirt_Sleeve_L (and mirrored for R!)
    if shirt_l_sleeve:
        sl_rec, sl_kd = build_donor_kdtree_and_weights(shirt_l_sleeve, deform_names, x_filter=None)
        for o in cols["03_combat_shirt_arms"].objects:
            if o.type != "MESH" or o.vertex_groups:
                continue
            is_r = o.name.endswith("_R")
            transfer_weights_knn(
                o, arm, sl_rec, sl_kd,
                allowed_bones=shirt_r_allowed if is_r else shirt_l_allowed,
                k=4,
                mirror_from_left=is_r,
                fallback_bone="mixamorig:RightArm" if is_r else "mixamorig:LeftArm",
            )
            report["soft_transfers"] += 1

    # --- PART 04: HANDS & GLOVES (EXACT L->R mirror matching 15/15 finger bones!) ---
    glove_l_allowed = {bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") or bn == "mixamorig:LeftForeArm"}
    glove_r_allowed = {bn for bn in deform_names if bn.startswith("mixamorig:RightHand") or bn == "mixamorig:RightForeArm"}

    # Helper: Laplacian vertex-weight smoothing (keeps <=4 influences & normalized 1.0)
    def smooth_vertex_weights(obj: bpy.types.Object, iters: int = 2, fac: float = 0.5, z_band=None, max_abs_x=None) -> None:
        me = obj.data
        adj: list[list[int]] = [[] for _ in range(len(me.vertices))]
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)
        gnames = {vg.index: vg.name for vg in obj.vertex_groups}
        mw = obj.matrix_world
        # Snapshot dicts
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
        # Write back
        obj.vertex_groups.clear()
        vgc: dict[str, bpy.types.VertexGroup] = {}
        for i, d in enumerate(w_cur):
            for bn, w in d.items():
                vg = vgc.get(bn)
                if vg is None:
                    vg = obj.vertex_groups.new(name=bn)
                    vgc[bn] = vg
                vg.add([i], w, "REPLACE")

    # Smooth proximal shoulder weights on dense Wave 4 sleeves so Stride swing passes <=2.4!
    for snm in ("Shirt_Sleeve_L", "Shirt_Sleeve_R", "Shirt_Raglan_Seam_L", "Shirt_Raglan_Seam_R"):
        so = bpy.data.objects.get(snm)
        if so is not None:
            smooth_vertex_weights(so, iters=3, fac=0.55, max_abs_x=0.34)

    # First bind Marcus_Glove_L cleanly from donor left hand + smooth thumb webbing
    gl_l = bpy.data.objects.get("Marcus_Glove_L")
    if gl_l:
        transfer_weights_knn(gl_l, arm, donor_l_rec, donor_l_kd, allowed_bones=glove_l_allowed, k=4, fallback_bone="mixamorig:LeftHand")
        smooth_vertex_weights(gl_l, iters=2, fac=0.45)
        report["soft_transfers"] += 1
        # Verify 15/15 finger bones present & check bone weighting sanity
        gl_l_rec, gl_l_kd = build_donor_kdtree_and_weights(gl_l, deform_names, x_filter=None)
        # Bind remaining L glove parts (armor, TPR, leather, palm grip, strap, stitches) from Marcus_Glove_L
        for o in cols["04_hands_gloves"].objects:
            if o.type != "MESH" or o == gl_l or not o.name.endswith("_L"):
                continue
            # Hard knuckle armor stays rigid on Hand (zero finger fold warping!)
            if "KnuckleArmor" in o.name:
                bind_rigid_single_bone(o, arm, "mixamorig:LeftHand")
                report["rigid_bindings"] += 1
            else:
                transfer_weights_knn(o, arm, gl_l_rec, gl_l_kd, allowed_bones=glove_l_allowed, k=4, fallback_bone="mixamorig:LeftHand")
                report["soft_transfers"] += 1
        # Mirror EXACT weights to ALL R glove parts!
        for o in cols["04_hands_gloves"].objects:
            if o.type != "MESH" or not o.name.endswith("_R"):
                continue
            if "KnuckleArmor" in o.name:
                bind_rigid_single_bone(o, arm, "mixamorig:RightHand")
                report["rigid_bindings"] += 1
            else:
                transfer_weights_knn(o, arm, gl_l_rec, gl_l_kd, allowed_bones=glove_r_allowed, k=4, mirror_from_left=True, fallback_bone="mixamorig:RightHand")
                report["soft_transfers"] += 1
        # Catch any non-_L/_R glove objects just in case
        for o in cols["04_hands_gloves"].objects:
            if o.type == "MESH" and not o.vertex_groups:
                is_r = o.matrix_world.translation.x < 0
                transfer_weights_knn(o, arm, donor_l_rec, donor_l_kd, allowed_bones=glove_r_allowed if is_r else glove_l_allowed, k=4, mirror_from_left=is_r, fallback_bone="mixamorig:RightHand" if is_r else "mixamorig:LeftHand")
                report["soft_transfers"] += 1

    # Audit 15/15 finger bones on gloves
    l_finger_bones = [bn for bn in deform_names if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_finger_bones = [bn for bn in deform_names if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]
    gl_r = bpy.data.objects.get("Marcus_Glove_R")
    def driven_bones_count(obj, target_list):
        if not obj:
            return 0
        used = {vg.name for vg in obj.vertex_groups}
        hit = 0
        for bn in target_list:
            if bn not in used:
                continue
            gi = obj.vertex_groups[bn].index
            if any(g.group == gi and g.weight > 0.25 for v in obj.data.vertices for g in v.groups):
                hit += 1
        return hit
    report["glove_L_fingers_driven"] = f"{driven_bones_count(gl_l, l_finger_bones)}/{len(l_finger_bones)}"
    report["glove_R_fingers_driven"] = f"{driven_bones_count(gl_r, r_finger_bones)}/{len(r_finger_bones)}"

    # --- PART 05: PLATE CARRIER VEST (100% rigid Spine2 — zero arm/shoulder bleed!) ---
    for o in cols["05_plate_carrier_vest"].objects:
        if o.type != "MESH":
            continue
        bind_rigid_single_bone(o, arm, "mixamorig:Spine2")
        report["rigid_bindings"] += 1

    # --- PART 06: BELT / HOLSTER / POUCHES ---
    thigh_holster_prefixes = (
        "Holster_LegShroud_", "Holster_SwivelPlate_", "Holster_SwivelPivotBolt_",
        "Holster_Kydex_", "Holster_HexBolt_", "Holster_LegStrap_",
        "Holster_FastexBuckle_", "Holster_StrapKeeper_",
    )
    for o in cols["06_belt_holster_pouches"].objects:
        if o.type != "MESH":
            continue
        if o.name.startswith(thigh_holster_prefixes):
            bind_rigid_single_bone(o, arm, "mixamorig:RightUpLeg")
        else:
            bind_rigid_single_bone(o, arm, "mixamorig:Hips")
        report["rigid_bindings"] += 1

    # --- PART 07: COMBAT PANTS & LEGS (Smooth DQ pelvic crotch firewall!) ---
    pants_allowed = {
        "mixamorig:Hips", "mixamorig:Spine",
        "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
        "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot",
    }
    crotch_adjusted = 0

    def pants_crotch_firewall(p: Vector, accum: dict[str, float]) -> dict[str, float]:
        nonlocal crotch_adjusted
        out = dict(accum)
        # Keep waistband strictly on Hips/Spine (zero leg drag on belt zone!)
        if p.z >= 1.000:
            t_w = smoothstep(p.z, 1.000, 1.035)
            out["mixamorig:LeftUpLeg"] = out.get("mixamorig:LeftUpLeg", 0.0) * (1.0 - t_w)
            out["mixamorig:RightUpLeg"] = out.get("mixamorig:RightUpLeg", 0.0) * (1.0 - t_w)
            out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + (1.0 - out.get("mixamorig:Hips", 0.0)) * t_w * 0.75
        # 00_Master_Rig_Standards §6.2 DQ pelvic crotch weight firewall (smooth ramp, zero step cliff!)
        if abs(p.x) < 0.075 and p.z > 0.72:
            w_l = out.get("mixamorig:LeftUpLeg", 0.0)
            w_r = out.get("mixamorig:RightUpLeg", 0.0)
            dual_ramp = smoothstep(min(w_l, w_r), 0.02, 0.14)
            if dual_ramp > 0.01:
                t_hip = smoothstep(p.z, 0.90, 1.03)
                w_crotch = dual_ramp * (1.0 - smoothstep(abs(p.x), 0.025, 0.075)) * (1.0 - t_hip) * 0.65
                if w_crotch > 0.01:
                    out["mixamorig:Hips"] = out.get("mixamorig:Hips", 0.0) + w_crotch
                    scale_l = max(0.0, 1.0 - w_crotch * 0.6)
                    out["mixamorig:LeftUpLeg"] = w_l * scale_l
                    out["mixamorig:RightUpLeg"] = w_r * scale_l
                    crotch_adjusted += 1
        # Lower calf inside boot cuff: follow Leg strongly (minimal Foot bleed so cuff stays seated)
        if p.z < 0.25:
            leg_b = "mixamorig:LeftLeg" if p.x >= 0 else "mixamorig:RightLeg"
            foot_b = "mixamorig:LeftFoot" if p.x >= 0 else "mixamorig:RightFoot"
            t_b = 1.0 - smoothstep(p.z, 0.195, 0.25)
            out[foot_b] = out.get(foot_b, 0.0) * (1.0 - t_b * 0.75)
            out[leg_b] = out.get(leg_b, 0.0) + t_b * 0.65
        return out

    pants_main = bpy.data.objects.get("Pants_MainShell")
    if pants_main:
        transfer_weights_knn(pants_main, arm, donor_all_rec, donor_all_kd, allowed_bones=pants_allowed, k=6, fallback_bone="mixamorig:Hips", post_filter=pants_crotch_firewall)
        smooth_vertex_weights(pants_main, iters=3, fac=0.55, z_band=(0.74, 1.03), max_abs_x=0.14)
        report["soft_transfers"] += 1
        report["crotch_firewall_verts_adjusted"] = crotch_adjusted
        pm_rec, pm_kd = build_donor_kdtree_and_weights(pants_main, deform_names, x_filter=None)
        for o in cols["07_combat_pants_legs"].objects:
            if o.type != "MESH" or o == pants_main:
                continue
            if "BeltLoop" in o.name or o.name in ("Pants_Waistband", "Pants_Waist_Snap"):
                bind_rigid_single_bone(o, arm, "mixamorig:Hips")
                report["rigid_bindings"] += 1
            else:
                transfer_weights_knn(o, arm, pm_rec, pm_kd, allowed_bones=pants_allowed, k=4, fallback_bone="mixamorig:Hips")
                report["soft_transfers"] += 1

    # --- PART 08: KNEEPADS & STRAPS ---
    # Hard shell, lower keeper & lower strap -> LeftLeg/RightLeg 1.0
    # Upper keeper & upper strap (Z=0.583..0.607) -> LeftUpLeg/RightUpLeg 1.0
    # Gusset/stitches/piping -> smooth height-graduated UpLeg<->Leg blend (ZERO step cliff!)
    for o in cols["08_kneepads_straps"].objects:
        if o.type != "MESH":
            continue
        side = "Left" if o.name.endswith("_L") or "_L_" in o.name else "Right"
        if "Shell_" in o.name or "Lower" in o.name:
            bind_rigid_single_bone(o, arm, f"mixamorig:{side}Leg")
            report["rigid_bindings"] += 1
        elif "Upper" in o.name:
            bind_rigid_single_bone(o, arm, f"mixamorig:{side}UpLeg")
            report["rigid_bindings"] += 1
        else:
            allowed_kp = {f"mixamorig:{side}UpLeg", f"mixamorig:{side}Leg"}
            def kp_filter(p: Vector, accum: dict[str, float], s=side) -> dict[str, float]:
                t_up = smoothstep(p.z, 0.530, 0.625)
                return {f"mixamorig:{s}Leg": 1.0 - t_up, f"mixamorig:{s}UpLeg": t_up}
            transfer_weights_knn(
                o, arm, donor_l_rec, donor_l_kd,
                allowed_bones=allowed_kp, k=4,
                mirror_from_left=(side == "Right"),
                fallback_bone=f"mixamorig:{side}Leg",
                post_filter=kp_filter,
            )
            smooth_vertex_weights(o, iters=2, fac=0.5)
            report["soft_transfers"] += 1

    # --- PART 09: COMBAT BOOTS (Rigid Foot+ToeBase sole hinge, soft ankle/shaft upper) ---
    boot_sole_info = {}
    for o in cols["09_combat_boots"].objects:
        if o.type != "MESH":
            continue
        side = "Left" if o.name.endswith("_L") or "_L_" in o.name else "Right"
        toe_y = toe_l_y if side == "Left" else toe_r_y
        if any(k in o.name for k in ("Outsole", "Midsole", "Welt", "HeelBlock", "ToeCap", "Lug")):
            boot_sole_info[o.name] = bind_boot_sole_rigid(o, arm, side, toe_y)
            report["rigid_bindings"] += 1
        else:
            allowed_bt = {f"mixamorig:{side}Leg", f"mixamorig:{side}Foot", f"mixamorig:{side}ToeBase"}
            def boot_filter(p: Vector, accum: dict[str, float], s=side, ty=toe_y) -> dict[str, float]:
                if p.z < 0.082:
                    t_toe = smoothstep(-p.y, (-ty) - 0.030, (-ty) + 0.020)
                    return {f"mixamorig:{s}Foot": 1.0 - t_toe, f"mixamorig:{s}ToeBase": t_toe}
                return accum
            transfer_weights_knn(
                o, arm, donor_all_rec, donor_all_kd,
                allowed_bones=allowed_bt, k=6,
                fallback_bone=f"mixamorig:{side}Foot",
                post_filter=boot_filter,
            )
            report["soft_transfers"] += 1
    report["boot_sole_hinges"] = boot_sole_info
    return report


def main() -> None:
    # 1. Start from 00_base_body (canonical MARCUS_RIG + temporary weight donor)
    base_blend = PARTS_DIR / "00_base_body" / "base_body.blend"
    bpy.ops.wm.open_mainfile(filepath=str(base_blend))
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"

    arm = bpy.data.objects["MARCUS_RIG"]
    donor = bpy.data.objects["Marcus_BaseBody"]
    donor.name = "_SRC_BaseBody_WeightDonor"
    donor.hide_render = True
    # Remove duplicate base-body preview eyes/teeth/tongue (01_head_face_neck supplies final textured ones)
    for drop_name in ("Marcus_Eyes", "Marcus_Teeth", "Marcus_Tongue"):
        o = bpy.data.objects.get(drop_name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)

    # Clear base body skin material if unused later; keep clean scene collection structure
    rig_col = bpy.data.collections.get("RIG")
    if rig_col is None:
        rig_col = bpy.data.collections.new("MARCUS_RIG_COL")
        scene.collection.children.link(rig_col)
    if arm.name not in rig_col.objects:
        for c in list(arm.users_collection):
            c.objects.unlink(arm)
        rig_col.objects.link(arm)

    # 2. Append PART_01 .. PART_09 cleanly
    cols: dict[str, bpy.types.Collection] = {}
    all_part_meshes: list[bpy.types.Object] = []
    for folder, fname, src_col_name, dst_col_name, _pfx in PART_SPECS:
        blend_path = PARTS_DIR / folder / fname
        # Pre-check existing material names to avoid silent .001 duplicates
        existing_mats = set(bpy.data.materials.keys())
        with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
            if src_col_name not in data_from.collections:
                raise RuntimeError(f"Collection {src_col_name} missing in {blend_path}")
            data_to.collections = [src_col_name]
        appended_col = data_to.collections[0]
        appended_col.name = dst_col_name
        scene.collection.children.link(appended_col)
        cols[dst_col_name] = appended_col
        # Rename colliding materials explicitly
        renames = MAT_COLLISION_RENAMES.get(folder, {})
        for o in appended_col.objects:
            if o.type == "MESH":
                o.hide_render = False
                o.hide_viewport = False
                all_part_meshes.append(o)
                for slot in o.material_slots:
                    if slot.material is None:
                        continue
                    # If Blender suffixed .001 on collision, map back to explicit per-part name
                    base_nm = slot.material.name.split(".")[0]
                    if slot.material.name in renames:
                        slot.material.name = renames[slot.material.name]
                    elif base_nm in renames and slot.material.name not in existing_mats:
                        slot.material.name = renames[base_nm]
        cols[folder] = appended_col
        print(f"[assemble] Appended {dst_col_name}: {len([o for o in appended_col.objects if o.type=='MESH'])} meshes")

    # Also double-check 02_helmet Mat_Velcro_Loop vs 05_vest Mat_Velcro_Loop weren't merged
    velcro_mats = [m.name for m in bpy.data.materials if "Velcro" in m.name]
    print("[assemble] Velcro materials:", velcro_mats)

    # 3. Ensure transforms clean & bake WeightedNormal modifiers before seam & weight pass
    mod_stats = apply_weighted_normals_and_scale(all_part_meshes)
    print("[assemble] Modifiers/scale:", mod_stats)

    # 4. Enforce sheen=0.0, roughness>=0.045, coat_roughness>=0.045, darken 06 elastic straps
    mat_stats = sanitize_materials()
    print("[assemble] Material hygiene:", mat_stats)

    # 5. Seam & clearance audit + surgical tuck fixes (boot cuff, glove wrist, rear knee straps)
    bpy.context.view_layer.update()
    seam_audit = enforce_boot_collar_and_seam_fixes(cols, arm)
    seam_audit["material_hygiene"] = mat_stats
    seam_audit["modifier_hygiene"] = mod_stats

    # 6. Authoritative rig binding (53 deform bones, 14 CTRL_*, rigid firewalls, DQ crotch firewall, L->R mirror)
    bind_report = bind_all_parts(cols, arm, donor)
    seam_audit["binding"] = bind_report
    print("[assemble] Binding:", json.dumps({k: v for k, v in bind_report.items() if k != "boot_sole_hinges"}))

    # 7. Delete temporary weight donor & legacy base-body collection empties/unused mats
    bpy.data.objects.remove(donor, do_unlink=True)
    kept_col_names = {c.name for c in cols.values()} | {rig_col.name}
    for col in list(bpy.data.collections):
        if col.name not in kept_col_names and len(col.objects) == 0 and len(col.children) == 0:
            bpy.data.collections.remove(col)
    # Remove empty base collection if it has nothing
    for col in list(bpy.data.collections):
        if col.name in ("Collection", "BASE_BODY", "STAGE1_BASE") and len(col.objects) == 0:
            bpy.data.collections.remove(col)

    # Purge unused orphan materials/meshes/images
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    # Remove any unreferenced material slots on meshes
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

    # Ensure strict T-Pose rest state on MARCUS_RIG
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    # Ensure 0 stray pose actions on master T-pose
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    # Check unpacked images -> pack ALL into master blend!
    bpy.ops.file.pack_all()

    seam_audit["unused_slots_removed"] = removed_slots
    seam_audit["final_material_count"] = len(bpy.data.materials)
    seam_audit["final_image_count"] = len(bpy.data.images)
    seam_audit["collections"] = {c.name: len(c.objects) for c in bpy.data.collections}

    # Save audit & master blend
    audit_path = ASSEMBLY_DIR / "seam_audit.json"
    audit_path.write_text(json.dumps(seam_audit, indent=2), encoding="utf-8")
    out_blend = DIST_DIR / "marcus_zero_master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[assemble] SAVED {out_blend} ({out_blend.stat().st_size / 1048576:.2f} MB)")
    print(f"[assemble] SAVED {audit_path}")
    print("[assemble] Global metrics:", seam_audit["global_metrics"])


if __name__ == "__main__":
    main()
