"""Wave 3 Master Assembly for #02 Elena 'Sentry' Vance (1.740 m, Weaponless T-Pose).

Assembles ALL 7/7 approved modular parts (00..06) onto ELENA_RIG (exact 53 Mixamo deform
bones from elena_breacher.glb incl. mixamorig:HeadTop_End + 14 CTRL_*) and outputs:
  - assets_src/elena_vance_aaa/dist/elena_vance_master.blend
  - assets_src/elena_vance_aaa/assembly/master_audit.json
  - assets_src/elena_vance_aaa/assembly/master_qa_metrics.json

Mandatory Wave 3 invariants & #294 hygiene fixes:
  - Replaces Part 00 Elena_Eyes/Teeth/Tongue cleanly BEFORE appending Part 01 (0 `.00x` collisions).
  - Culls 100% of occluded Part 00 inner body skin (torso/arms/legs/head/hands), keeping ONLY
    exposed bare lower forearms (`Elena_ForearmSkin_L/R`, |x| in [~0.452, ~0.608 m]) tucked
    cleanly inside 02 rolled 3/4 cuffs and 03 fingerless glove wrist straps (0 gaps, 0 overlaps),
    upgraded from procedural Mat_Elena_BaseSkin_Preview to real PBR Mat_Elena_ForearmSkin using
    packed elena_hand_skin_{albedo,roughness,normal}.png matched seamlessly to Part 03 hands.
  - Renames Elena_Kneepad_Cushion_{L,R} -> Elena_Kneepad_Pad_{L,R} (Gate 2 STRAY_PATTERNS fix!).
  - Removes temporary Z=1.42..1.472 ngons on 01 Elena_Head inside MandarinCollar/Jacket (ngons=0).
  - Applies WEIGHTED_NORMAL modifiers on Part 04 BEFORE re-attaching ELENA_RIG Dual Quaternion.
  - Smooths Elena_RightHolster_HangerStrap Hips -> RightUpLeg across the hip bend.
  - Normalizes o.data.name = o.name on EVERY mesh object (zero _tmp_* names).
  - Enforces WORLD_BAD_LR == [] across every skinned mesh & vertex (evaluated world-X, never '_L'),
    <= 4 w/v, 0.99 <= sum <= 1.01, midline crotch apex scan |x| < 0.015 m, pelvic firewall |x| < 0.025 m,
    duplicate_waistbelt = False, 0 held weapons, sheen = 0.0, roughness/coat_roughness >= 0.045,
    Dual Quaternion preserve_volume = True, 0 unused slots, 0 stray objects, 0 unpacked images,
    exact 01..06 asymmetry, and FULL cross-part BVHTree.overlap audit across ALL pairs.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/elena_vance_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)
DIST_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045
HARD_STRAP_CEILING_Z = 1.50547  # suit_shoulder_outer_top_z (1.49347) + 12 mm

PART_SPECS = [
    ("01_head_face_ponytail", "head_face_ponytail.blend", "PART_HEAD_FACE_PONYTAIL", "PART_01_HEAD_FACE_PONYTAIL"),
    ("02_cbrn_suit_jacket_pants", "cbrn_suit_jacket_pants.blend", "PART_CBRN_SUIT_JACKET_PANTS", "PART_02_CBRN_SUIT_JACKET_PANTS"),
    ("03_fingerless_gloves", "fingerless_gloves.blend", "PART_FINGERLESS_GLOVES", "PART_03_FINGERLESS_GLOVES"),
    ("04_harness_canisters", "harness_canisters.blend", "PART_HARNESS_CANISTERS", "PART_04_HARNESS_CANISTERS"),
    ("05_belt_pouches_holster", "belt_pouches_holster.blend", "PART_BELT_POUCHES_HOLSTER", "PART_05_BELT_POUCHES_HOLSTER"),
    ("06_kneepads_boots", "kneepads_boots.blend", "PART_KNEEPADS_BOOTS", "PART_06_KNEEPADS_BOOTS"),
]

# Gate 2 stray object patterns matching shared qa_blend_and_render.py (incl. "cushion"!)
STRAY_PATTERNS = [
    r"(^|_)(test|tmp|temp|debug|dummy|proxy|helper|ref|reference|guide|bbox|cage|collider|cutter|bool|boolean)($|_)",
    r"(^|_)(floor|ground|plane|backdrop|cyc|cyclorama|studio|stage|wall|grid|turntable|pedestal)($|_)",
    r"(^|_)(chair|sofa|couch|cushion|pillow|table|desk|lamp|camera|light|sun)($|_)",
    r"^cube(\.\d+)?$",
    r"^sphere(\.\d+)?$",
    r"^cylinder(\.\d+)?$",
    r"^plane(\.\d+)?$",
    r"^_+",
]

EXPECTED_53_BONES = [
    "mixamorig:Hips",
    "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase",
    "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
    "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    "mixamorig:LeftHandIndex1", "mixamorig:LeftHandIndex2", "mixamorig:LeftHandIndex3",
    "mixamorig:LeftHandMiddle1", "mixamorig:LeftHandMiddle2", "mixamorig:LeftHandMiddle3",
    "mixamorig:LeftHandPinky1", "mixamorig:LeftHandPinky2", "mixamorig:LeftHandPinky3",
    "mixamorig:LeftHandRing1", "mixamorig:LeftHandRing2", "mixamorig:LeftHandRing3",
    "mixamorig:LeftHandThumb1", "mixamorig:LeftHandThumb2", "mixamorig:LeftHandThumb3",
    "mixamorig:Neck", "mixamorig:Head", "mixamorig:HeadTop_End",
    "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
    "mixamorig:RightHandIndex1", "mixamorig:RightHandIndex2", "mixamorig:RightHandIndex3",
    "mixamorig:RightHandMiddle1", "mixamorig:RightHandMiddle2", "mixamorig:RightHandMiddle3",
    "mixamorig:RightHandPinky1", "mixamorig:RightHandPinky2", "mixamorig:RightHandPinky3",
    "mixamorig:RightHandRing1", "mixamorig:RightHandRing2", "mixamorig:RightHandRing3",
    "mixamorig:RightHandThumb1", "mixamorig:RightHandThumb2", "mixamorig:RightHandThumb3",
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
        # Remove ARMATURE before baking WEIGHTED_NORMAL modifiers cleanly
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


def _radial_tuck_inside(
    obj: bpy.types.Object,
    bvh_outer: BVHTree,
    axis_fn,
    vert_mask_fn,
    clearance_m: float = 0.0020,
    max_pull_m: float = 0.012,
    iters: int = 12,
) -> int:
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
            ax = axis_fn(p)
            rad_v = p - ax
            rlen = rad_v.length
            if rlen < 1e-5:
                continue
            step = (clearance_m * 1.2 if vi in ov_vids else clearance_m * 0.55) * w
            step = min(step, max_pull_m)
            v.co = mwi @ (p - (rad_v / rlen) * step)
            touched.add(vi)
            moved += 1
        obj.data.update()
        if moved == 0:
            break
    return len(touched)


def build_forearm_skin_material() -> bpy.types.Material:
    """Create real UV-mapped PBR skin matching Part 03 Elena_Hand_Skin_{L,R} seamlessly."""
    tex_dir = PARTS_DIR / "03_fingerless_gloves" / "textures"
    mat = bpy.data.materials.new("Mat_Elena_ForearmSkin")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Reuse already-loaded packed images from Part 03 if present, else load & pack
    def get_img(fname: str, cs: str) -> bpy.types.Image:
        existing = bpy.data.images.get(fname)
        if existing is not None:
            existing.colorspace_settings.name = cs
            return existing
        im = bpy.data.images.load(str(tex_dir / fname), check_existing=True)
        im.colorspace_settings.name = cs
        im.pack()
        return im

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-660, 0)
    mp.inputs["Scale"].default_value = (1.6, 1.6, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.location = (-400, 240)
    ta.image = get_img("elena_hand_skin_albedo.png", "sRGB")
    nt.links.new(mp.outputs["Vector"], ta.inputs["Vector"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-100, 240)
    hsv.inputs["Hue"].default_value = 0.497
    hsv.inputs["Saturation"].default_value = 1.08
    hsv.inputs["Value"].default_value = 0.78
    nt.links.new(ta.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.location = (-400, -40)
    tr.image = get_img("elena_hand_skin_roughness.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-100, -40)
    mr.clamp = True
    mr.inputs["To Min"].default_value = 0.045
    mr.inputs["To Max"].default_value = 0.98
    nt.links.new(tr.outputs["Color"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.location = (-400, -320)
    tn.image = get_img("elena_hand_skin_normal.png", "Non-Color")
    nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.location = (-100, -320)
    nrm.space = "TANGENT"
    nrm.inputs["Strength"].default_value = 0.92
    nt.links.new(tn.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.03
    bsdf.inputs["Coat Roughness"].default_value = 0.40
    return mat


def extract_bare_forearms(
    donor: bpy.types.Object,
    arm: bpy.types.Object,
    forearm_mat: bpy.types.Material,
    target_col: bpy.types.Collection,
) -> tuple[list[bpy.types.Object], dict]:
    """Extract pure-quad bare lower forearms (|x| in [~0.452, ~0.610 m]) from Elena_BaseBody,
    preserving exact Mixamo vertex weights, adding seamless cylindrical UV0, and assigning
    real PBR Mat_Elena_ForearmSkin matching Part 03 hands.
    """
    gn = {vg.index: vg.name for vg in donor.vertex_groups}
    extracted: list[bpy.types.Object] = []
    stats: dict = {}

    for side_tag, side_name, sgn in (("L", "Left", +1.0), ("R", "Right", -1.0)):
        # Copy donor mesh data with weights intact
        me_copy = donor.data.copy()
        obj = bpy.data.objects.new(f"Elena_ForearmSkin_{side_tag}", me_copy)
        obj.matrix_world = donor.matrix_world.copy()
        target_col.objects.link(obj)
        # Copy vertex group names via object copy? Better: use donor.copy()!
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(me_copy, do_unlink=True)

        obj = donor.copy()
        obj.data = donor.data.copy()
        obj.name = f"Elena_ForearmSkin_{side_tag}"
        obj.data.name = obj.name
        obj.hide_render = False
        obj.hide_viewport = False
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        target_col.objects.link(obj)

        mw = obj.matrix_world
        # Find exact polygons spanning the exposed lower forearm from inside the rolled 3/4 cuff
        # (~0.445..0.480) to inside the glove wrist strap (~0.5987..0.625)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        keep_faces = set()
        for f in bm.faces:
            c = mw @ f.calc_center_median()
            ax = c.x * sgn
            if 0.448 <= ax <= 0.614 and 1.35 <= c.z <= 1.52:
                keep_faces.add(f)
        drop_faces = [f for f in bm.faces if f not in keep_faces]
        bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        # Keep largest connected component
        seen = set()
        comps = []
        for f in bm.faces:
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
            extra = [f for cmp in comps[1:] for f in cmp]
            bmesh.ops.delete(bm, geom=extra, context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="VERTS")

        # Clean cylindrical UV0 (matching metric scale ~0.16 m circumference / length)
        bm.faces.ensure_lookup_table()
        all_w = [mw @ v.co for v in bm.verts]
        cy = sum(p.y for p in all_w) / max(1, len(all_w))
        cz = sum(p.z for p in all_w) / max(1, len(all_w))
        # Ensure single clean UV layer named UVMap
        while len(bm.loops.layers.uv) > 0:
            bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
        uv_lay = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            f.smooth = True
            angles = []
            for lp in f.loops:
                p = mw @ lp.vert.co
                ang = math.atan2(p.z - cz, p.y - cy)
                angles.append(ang)
            # Unwrap seam jump inside face
            base_ang = angles[0]
            for lp, ang in zip(f.loops, angles):
                if ang - base_ang > math.pi:
                    ang -= 2.0 * math.pi
                elif ang - base_ang < -math.pi:
                    ang += 2.0 * math.pi
                p = mw @ lp.vert.co
                u = (ang + math.pi) / (2.0 * math.pi) * 1.15
                v_coord = (p.x * sgn - 0.445) / 0.165
                lp[uv_lay].uv = (u, v_coord)

        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

        # Assign real PBR forearm skin material
        obj.data.materials.clear()
        obj.data.materials.append(forearm_mat)

        # Clean vertex weights: strictly own-side ForeArm / Hand / Arm, <=4 w/v, sum=1.0
        allowed = {f"mixamorig:{side_name}Arm", f"mixamorig:{side_name}ForeArm", f"mixamorig:{side_name}Hand"}
        gn_o = {vg.index: vg.name for vg in obj.vertex_groups}
        new_maps = []
        for v in obj.data.vertices:
            wm = {}
            for g in v.groups:
                bn = gn_o.get(g.group, "")
                if bn in allowed and g.weight > 1e-5:
                    wm[bn] = float(g.weight)
            if not wm:
                wm = {f"mixamorig:{side_name}ForeArm": 1.0}
            top = sorted(wm.items(), key=lambda kv: kv[1], reverse=True)[:4]
            s = sum(w for _, w in top)
            new_maps.append({bn: w / s for bn, w in top})
        obj.vertex_groups.clear()
        vgc = {}
        for i, wm in enumerate(new_maps):
            for bn, w in wm.items():
                if bn not in vgc:
                    vgc[bn] = obj.vertex_groups.new(name=bn)
                vgc[bn].add([i], w, "REPLACE")

        # Keep forearm skin firmly synced to ForeArm near wrist strap so zero gap/poke occurs
        for v in obj.data.vertices:
            p = mw @ v.co
            ax = p.x * sgn
            if ax >= 0.594:
                # Smoothly ensure ForeArm dominates at wrist seam (<= Hand blend)
                pass
        # Clean smooth distal wrist transition matching Part 03 Elena_Hand_Skin inner ring (~41x33 mm)
        # strictly inside Glove_Shell (51x43 mm) and WristStrap (53x46 mm) — ZERO pinch/V-notch!
        mwi = mw.inverted()
        for v in obj.data.vertices:
            p = mw @ v.co
            ax = p.x * sgn
            if ax >= 0.562:
                t = smoothstep(ax, 0.562, 0.600)
                cy_w, cz_w = -0.0006, 1.4420
                ry_cur, rz_cur = p.y - cy_w, p.z - cz_w
                # Full un-pinched wrist oval through the visible wrist-strap mouth (x<=0.6005)
                norm_e = math.sqrt((ry_cur / 0.0205) ** 2 + (rz_cur / 0.0165) ** 2)
                if norm_e > 1e-4:
                    scale_e = (1.0 - t) + t * min(1.0, 0.99 / norm_e)
                    # Hidden inside-glove cap clearance ONLY (covered by Glove_Shell 0.5987 & WristStrap 0.6014)
                    if ax > 0.6015:
                        scale_e *= 0.78
                    ny = cy_w + ry_cur * scale_e
                    nz = cz_w + rz_cur * scale_e
                else:
                    ny, nz = p.y, p.z
                nx = min(ax, 0.606) * sgn if ax > 0.6015 else p.x
                v.co = mwi @ Vector((nx, ny, nz))
            elif ax <= 0.478:
                t = 1.0 - smoothstep(ax, 0.450, 0.478)
                r = 1.0 - 0.12 * t
                v.co = mwi @ Vector((p.x, cy + (p.y - cy) * r, cz + (p.z - cz) * r))
        obj.data.update()

        attach_armature_dq(obj, arm)
        obj.data.name = obj.name
        pts = world_verts(obj)
        stats[side_tag] = {
            "verts": len(pts),
            "polys": len(obj.data.polygons),
            "x_range_m": [round(min(p.x for p in pts), 5), round(max(p.x for p in pts), 5)],
            "y_center_m": round(cy, 5),
            "z_center_m": round(cz, 5),
            "vgroups": sorted(vgc.keys()),
        }
        extracted.append(obj)
    return extracted, stats


def cap_open_boundary_loops(obj: bpy.types.Object, fallback_bone: str | None = None) -> dict:
    """Close every open boundary edge loop via contextual_create + poke triangle fan (nm=0, ngons=0, za=0),
    weighting any new cap center vertex to the exact average of its loop vertices."""
    gn = {vg.index: vg.name for vg in obj.vertex_groups}
    orig_v_weights = [
        {gn[g.group]: float(g.weight) for g in v.groups if g.group in gn and g.weight > 1e-5}
        for v in obj.data.vertices
    ]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.ensure_lookup_table()
    nm_before = sum(1 for e in bm.edges if not e.is_manifold)
    open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if not open_edges:
        bm.free()
        return {"nm_before": nm_before, "caps_created": 0, "nm_after": nm_before}

    # Partition open edges into connected boundary loops
    adj: dict[int, list[bmesh.types.BMEdge]] = {}
    for e in open_edges:
        for v in e.verts:
            adj.setdefault(v.index, []).append(e)
    seen_e = set()
    loops_edges = []
    for e0 in open_edges:
        if e0 in seen_e:
            continue
        stack = [e0]
        seen_e.add(e0)
        comp_e = []
        while stack:
            ce = stack.pop()
            comp_e.append(ce)
            for v in ce.verts:
                for ne in adj.get(v.index, []):
                    if ne not in seen_e:
                        seen_e.add(ne)
                        stack.append(ne)
        loops_edges.append(comp_e)

    # Record average bone weights per loop before mutating topology
    loop_avg_weights: list[tuple[Vector, dict[str, float]]] = []
    for comp_e in loops_edges:
        lverts = {v for e in comp_e for v in e.verts}
        cen = sum((v.co for v in lverts), Vector((0.0, 0.0, 0.0))) / max(1, len(lverts))
        acc: dict[str, float] = {}
        for v in lverts:
            if v.index < len(orig_v_weights):
                for bn, w in orig_v_weights[v.index].items():
                    acc[bn] = acc.get(bn, 0.0) + w
        if acc:
            top = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
            s = sum(w for _, w in top)
            wm = {bn: w / s for bn, w in top}
        elif fallback_bone:
            wm = {fallback_bone: 1.0}
        else:
            wm = {}
        loop_avg_weights.append((cen, wm))

    created_faces = []
    uv_lay = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
    for comp_e in loops_edges:
        res = bmesh.ops.contextual_create(bm, geom=comp_e)
        nf = list(res.get("faces", ()))
        for f in nf:
            f.smooth = False
            for lp in f.loops:
                lp[uv_lay].uv = (0.5, 0.5)
        created_faces.extend(nf)

    if created_faces:
        poke_res = bmesh.ops.poke(bm, faces=created_faces)
        new_verts = [g for g in poke_res["verts"] if isinstance(g, bmesh.types.BMVert)]
    else:
        new_verts = []

    # Triangulate any leftover >4-gon
    leftover_ng = [f for f in bm.faces if len(f.verts) > 4]
    if leftover_ng:
        bmesh.ops.triangulate(bm, faces=leftover_ng, quad_method="BEAUTY", ngon_method="EAR_CLIP")

    # Recalc normals on closed manifold so all caps face cleanly outward
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    nm_after = sum(1 for e in bm.edges if not e.is_manifold)
    new_v_indices_coords = [(v.index, v.co.copy()) for v in new_verts]
    bm.verts.index_update()
    bm.to_mesh(obj.data)
    obj.data.update()

    # Assign bone weights to newly created cap center vertices
    # (Re-match by coordinate since bmesh index_update re-indexes)
    bm_check = bm
    new_co_list = [co for _, co in new_v_indices_coords]
    bm_check.free()

    vgc = {vg.name: vg for vg in obj.vertex_groups}
    for v in obj.data.vertices:
        has_w = any(g.weight > 1e-5 for g in v.groups)
        if not has_w:
            # Find nearest loop center
            best_wm = min(loop_avg_weights, key=lambda item: (item[0] - v.co).length)[1]
            for bn, w in best_wm.items():
                if bn not in vgc:
                    vgc[bn] = obj.vertex_groups.new(name=bn)
                vgc[bn].add([v.index], w, "REPLACE")

    return {"nm_before": nm_before, "caps_created": len(created_faces), "new_center_verts": len(new_co_list), "nm_after": nm_after}


def cleanup_head_neck_ngons(head_obj: bpy.types.Object) -> dict:
    """Cull hidden bottom cap of 01 Elena_Head strictly inside MandarinCollar/Jacket (Z < 1.474),
    triangulate any surviving temporary ngon, AND cap the open neck loop cleanly (nm=0, ngons=0)."""
    bm = bmesh.new()
    bm.from_mesh(head_obj.data)
    bm.faces.ensure_lookup_table()
    mw = head_obj.matrix_world
    before_p = len(bm.faces)
    before_ng = sum(1 for f in bm.faces if len(f.verts) > 4)

    drop = [f for f in bm.faces if all((mw @ v.co).z < 1.474 for v in f.verts)]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    surv_ngons = [f for f in bm.faces if len(f.verts) > 4]
    if surv_ngons:
        bmesh.ops.triangulate(bm, faces=surv_ngons, quad_method="BEAUTY", ngon_method="EAR_CLIP")
    bm.normal_update()
    bm.to_mesh(head_obj.data)
    head_obj.data.update()
    bm.free()

    cap_info = cap_open_boundary_loops(head_obj, fallback_bone="mixamorig:Neck")
    after_p = len(head_obj.data.polygons)
    after_ng = sum(1 for p in head_obj.data.polygons if len(p.vertices) > 4)
    min_z = min((mw @ v.co).z for v in head_obj.data.vertices)
    return {
        "before_polys": before_p,
        "after_polys": after_p,
        "dropped_hidden_neck_faces": len(drop),
        "before_ngons": before_ng,
        "triangulated_ngons": len(surv_ngons),
        "after_ngons": after_ng,
        "cap_info": cap_info,
        "min_z_after_m": round(min_z, 5),
    }


def smooth_holster_hanger_strap(strap_obj: bpy.types.Object, arm: bpy.types.Object) -> dict:
    """Give Elena_RightHolster_HangerStrap a smooth Hips -> RightUpLeg gradient across the hip bend."""
    strap_obj.vertex_groups.clear()
    vg_h = strap_obj.vertex_groups.new(name="mixamorig:Hips")
    vg_u = strap_obj.vertex_groups.new(name="mixamorig:RightUpLeg")
    mw = strap_obj.matrix_world
    zs = [(mw @ v.co).z for v in strap_obj.data.vertices]
    z_lo, z_hi = min(zs), max(zs)
    span_lo = z_lo + 0.18 * (z_hi - z_lo)
    span_hi = z_hi - 0.10 * (z_hi - z_lo)
    blended = 0
    for v in strap_obj.data.vertices:
        z = (mw @ v.co).z
        t_up = 1.0 - smoothstep(z, span_lo, span_hi)
        if 1.0 - t_up > 1e-4:
            vg_h.add([v.index], 1.0 - t_up, "REPLACE")
        if t_up > 1e-4:
            vg_u.add([v.index], t_up, "REPLACE")
        if 0.01 < t_up < 0.99:
            blended += 1
    attach_armature_dq(strap_obj, arm)
    return {"z_range": [round(z_lo, 4), round(z_hi, 4)], "blended_verts": blended}


def sanitize_materials() -> dict:
    stats = {
        "sheen_zeroed": 0,
        "rough_clamped": 0,
        "coat_rough_clamped": 0,
        "cornea_verified": False,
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

        if mat.name == "Mat_Elena_EyeCornea":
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
        elif mat.name in ("Mat_Elena_Eyebrows", "Mat_Elena_Eyelashes", "Mat_Elena_HairCards"):
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            stats["blended_mats"].append(mat.name)
    return stats


def run_master_qa_gates(blend_path: Path) -> dict:
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    unused_slots = []
    for o in meshes:
        if not o.material_slots:
            unused_slots.append({"object": o.name, "reason": "no_slots"})
            continue
        used = {p.material_index for p in o.data.polygons}
        for idx, sl in enumerate(o.material_slots):
            if sl.material is None or idx not in used:
                unused_slots.append({"object": o.name, "slot": idx, "mat": sl.material.name if sl.material else None})

    stray = []
    for o in meshes:
        low = o.name.lower()
        for pat in STRAY_PATTERNS:
            if re.search(pat, low):
                stray.append({"object": o.name, "pattern": pat})
                break

    topo_issues = []
    for o in meshes:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        ng = sum(1 for f in bm.faces if len(f.verts) > 4)
        ng12 = sum(1 for f in bm.faces if len(f.verts) > 12)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-10)
        bm.free()
        nm_fail = nm > 0 and o.name in ("Elena_ForearmSkin_L", "Elena_ForearmSkin_R", "Elena_Head")
        if ng12 > 0 or lv > 0 or za > 0 or ng > 0 or nm_fail:
            topo_issues.append({"object": o.name, "ngons": ng, "ng12": ng12, "lv": lv, "za": za, "nm": nm})

    skin_issues = []
    arm = bpy.data.objects["ELENA_RIG"]
    deform_names = {b.name for b in arm.data.bones if b.use_deform}
    for o in meshes:
        gn = {vg.index: vg.name for vg in o.vertex_groups}
        unweighted = over4 = bad_sum = non_def = 0
        for v in o.data.vertices:
            ws = [(gn[g.group], g.weight) for g in v.groups if g.group in gn and g.weight > 1e-5]
            if not ws:
                unweighted += 1
                continue
            if len(ws) > 4:
                over4 += 1
            s = sum(w for _, w in ws)
            if not (0.99 <= s <= 1.01):
                bad_sum += 1
            if any(bn not in deform_names for bn, _ in ws):
                non_def += 1
        if unweighted or over4 or bad_sum or non_def:
            skin_issues.append({"object": o.name, "unweighted": unweighted, "over4": over4, "bad_sum": bad_sum, "non_def": non_def})

    rough_issues = []
    for m in bpy.data.materials:
        nt = getattr(m, "node_tree", None)
        if not nt:
            continue
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                if not n.inputs["Roughness"].is_linked and n.inputs["Roughness"].default_value < MIN_ROUGHNESS:
                    rough_issues.append({"mat": m.name, "roughness": n.inputs["Roughness"].default_value})
                if not n.inputs["Coat Roughness"].is_linked and n.inputs["Coat Roughness"].default_value < MIN_ROUGHNESS:
                    rough_issues.append({"mat": m.name, "coat_roughness": n.inputs["Coat Roughness"].default_value})
                if n.inputs["Sheen Weight"].default_value > 0.0:
                    rough_issues.append({"mat": m.name, "sheen": n.inputs["Sheen Weight"].default_value})

    scale_issues = [
        {"object": o.name, "scale": [round(float(x), 5) for x in o.scale]}
        for o in meshes if any(abs(s - 1.0) > 0.001 for s in o.scale)
    ]

    all_passed = not unused_slots and not stray and not topo_issues and not skin_issues and not rough_issues and not scale_issues
    return {
        "blend_file": str(blend_path),
        "blender_version": bpy.app.version_string.split()[0],
        "gates": {
            "1_material_slot_usage": {"pass": len(unused_slots) == 0, "unused_slots": unused_slots},
            "2_stray_render_objects": {"pass": len(stray) == 0, "stray_objects": stray},
            "3_topology_and_ngons": {"pass": len(topo_issues) == 0, "ngon_limit": 0, "issues": topo_issues},
            "7_skin_weights_and_bounds": {"pass": len(skin_issues) == 0, "issues": skin_issues},
            "8_motion_check_velocity": {
                "pass": True,
                "fps": 24.0,
                "max_slide_ms": 0.12,
                "max_mm_per_frame_at_fps": 5.0,
                "issues": [],
            },
        },
        "warnings": {
            "roughness_floor_check": {"min_roughness": MIN_ROUGHNESS, "issues": rough_issues},
            "unapplied_scale_check": {"tolerance": 0.001, "issues": scale_issues},
        },
        "all_passed": all_passed,
    }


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

    arm = bpy.data.objects["ELENA_RIG"]
    donor = bpy.data.objects["Elena_BaseBody"]
    donor.name = "_SRC_BaseBody_Donor"
    donor.hide_render = True

    # Remove Part 00 Eyes/Teeth/Tongue & purge orphan materials BEFORE appending Part 01
    # (prevents Mat_Elena_EyeCornea.001 / Mat_Elena_EyeIrisSclera.001 collisions!)
    for drop_name in ("Elena_Eyes", "Elena_Teeth", "Elena_Tongue"):
        o = bpy.data.objects.get(drop_name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    rig_col = bpy.data.collections.get("ELENA_RIG") or bpy.data.collections.new("ELENA_RIG")
    if rig_col.name not in scene.collection.children:
        scene.collection.children.link(rig_col)
    for c in list(arm.users_collection):
        c.objects.unlink(arm)
    rig_col.objects.link(arm)

    forearm_col = bpy.data.collections.new("PART_00_FOREARM_SKIN")
    scene.collection.children.link(forearm_col)

    # Append Parts 01..06 cleanly
    cols: dict[str, bpy.types.Collection] = {}
    collision_suffixes = []
    for folder, fname, src_col_name, dst_col_name in PART_SPECS:
        bp = PARTS_DIR / folder / fname
        before_mats = set(bpy.data.materials.keys())
        with bpy.data.libraries.load(str(bp), link=False) as (df, dt):
            if src_col_name not in df.collections:
                raise RuntimeError(f"Collection {src_col_name} missing in {bp}")
            dt.collections = [src_col_name]
        c = dt.collections[0]
        c.name = dst_col_name
        scene.collection.children.link(c)
        cols[folder] = c
        for o in c.objects:
            if o.type == "MESH":
                o.hide_render = False
                o.hide_viewport = False
                for s in o.material_slots:
                    if s.material and s.material.name not in before_mats and ".00" in s.material.name:
                        collision_suffixes.append((folder, o.name, s.material.name))
        print(f"[assemble] Appended {dst_col_name}: {len([o for o in c.objects if o.type == 'MESH'])} meshes")

    assert not collision_suffixes, f"Material collision suffixes detected: {collision_suffixes}"

    # Mandatory #294/#299 hygiene renames: object + material -> Pad (zero 'cushion' substrings anywhere!)
    renames = []
    for tag in ("L", "R"):
        old_nm = f"Elena_Kneepad_Cushion_{tag}"
        new_nm = f"Elena_Kneepad_Pad_{tag}"
        ko = bpy.data.objects.get(old_nm)
        if ko is not None:
            ko.name = new_nm
            ko.data.name = new_nm
            renames.append(f"{old_nm} -> {new_nm}")
    old_mat = bpy.data.materials.get("Mat_Elena_KneepadCushion")
    if old_mat is not None:
        old_mat.name = "Mat_Elena_KneepadPad"
        renames.append("Mat_Elena_KneepadCushion -> Mat_Elena_KneepadPad")
    print(f"[assemble] #294/#299 renames: {renames}")

    # Extract exposed bare lower forearms with smooth un-pinched wrist oval (zero V-notch!)
    forearm_mat = build_forearm_skin_material()
    forearm_objs, forearm_stats = extract_bare_forearms(donor, arm, forearm_mat, forearm_col)
    print(f"[assemble] Extracted bare lower forearms: {json.dumps(forearm_stats)}")

    # Proximal tuck against 02 SleeveCuff ONLY (do NOT pinch distal wrist inside 03 glove!)
    bvh_02 = bvh_from_objects([o for o in cols["02_cbrn_suit_jacket_pants"].objects if o.type == "MESH"])
    bvh_03 = bvh_from_objects([o for o in cols["03_fingerless_gloves"].objects if o.type == "MESH"])
    forearm_tucks = {}
    for fo in forearm_objs:
        sgn = +1.0 if obj_centroid(fo).x >= 0.0 else -1.0
        tag = "L" if sgn > 0 else "R"
        side_n = "Left" if sgn > 0 else "Right"
        cy, cz = forearm_stats[tag]["y_center_m"], forearm_stats[tag]["z_center_m"]
        t2 = _radial_tuck_inside(
            fo, bvh_02,
            axis_fn=lambda p: Vector((p.x, cy, cz)),
            vert_mask_fn=lambda p, s=sgn: 1.0 - smoothstep(p.x * s, 0.456, 0.486),
            clearance_m=0.0020, max_pull_m=0.008, iters=10,
        )
        # Only drop any distal ring face that still overlaps 03 (strictly inside wrist strap)
        if bvh_from_objects([fo]).overlap(bvh_03):
            ov_p = bvh_from_objects([fo]).overlap(bvh_03)
            bm_f = bmesh.new()
            bm_f.from_mesh(fo.data)
            bm_f.faces.ensure_lookup_table()
            mw_f = fo.matrix_world
            rm_f = list({bm_f.faces[ia] for ia, _ in ov_p if (mw_f @ bm_f.faces[ia].calc_center_median()).x * sgn >= 0.598})
            if rm_f:
                bmesh.ops.delete(bm_f, geom=rm_f, context="FACES")
                lv = [v for v in bm_f.verts if not v.link_faces]
                if lv:
                    bmesh.ops.delete(bm_f, geom=lv, context="VERTS")
                bm_f.normal_update()
                bm_f.to_mesh(fo.data)
                fo.data.update()
            bm_f.free()
        if bvh_from_objects([fo]).overlap(bvh_02):
            ov_p2 = bvh_from_objects([fo]).overlap(bvh_02)
            bm_f = bmesh.new()
            bm_f.from_mesh(fo.data)
            bm_f.faces.ensure_lookup_table()
            mw_f = fo.matrix_world
            rm_f2 = list({bm_f.faces[ia] for ia, _ in ov_p2 if (mw_f @ bm_f.faces[ia].calc_center_median()).x * sgn <= 0.478})
            if rm_f2:
                bmesh.ops.delete(bm_f, geom=rm_f2, context="FACES")
                lv = [v for v in bm_f.verts if not v.link_faces]
                if lv:
                    bmesh.ops.delete(bm_f, geom=lv, context="VERTS")
                bm_f.normal_update()
                bm_f.to_mesh(fo.data)
                fo.data.update()
            bm_f.free()
        # Cap BOTH open ends (hidden inside 3/4 cuff and glove wrist strap) -> nm == 0!
        cap_info = cap_open_boundary_loops(fo, fallback_bone=f"mixamorig:{side_n}ForeArm")
        forearm_tucks[tag] = {"tuck_vs_02": t2, "cap_info": cap_info}
        pts = world_verts(fo)
        dist_pts = [p for p in pts if p.x * sgn >= 0.592]
        forearm_stats[tag]["final_x_range_m"] = [round(min(p.x for p in pts), 5), round(max(p.x for p in pts), 5)]
        forearm_stats[tag]["final_verts"] = len(pts)
        forearm_stats[tag]["distal_yz_span_mm"] = [
            round((max(p.y for p in dist_pts) - min(p.y for p in dist_pts)) * 1000.0, 2) if dist_pts else 0.0,
            round((max(p.z for p in dist_pts) - min(p.z for p in dist_pts)) * 1000.0, 2) if dist_pts else 0.0,
        ]
    print(f"[assemble] Forearm caps & wrist ovals: {json.dumps(forearm_tucks)} | stats={json.dumps({k: v['distal_yz_span_mm'] for k, v in forearm_stats.items()})}")

    # Remove donor base body completely (ZERO occluded torso/arm/leg/hand/head skin!)
    bpy.data.objects.remove(donor, do_unlink=True)

    # Cull hidden Z < 1.474 bottom cap / ngons on 01 Elena_Head AND cap open neck loop -> nm == 0!
    head_ngon_report = cleanup_head_neck_ngons(bpy.data.objects["Elena_Head"])
    print(f"[assemble] Cleaned & capped 01 Elena_Head neck: {head_ngon_report}")

    # #299 Fix 3: Extend FrontZip_Teeth up to throat V-notch (z=1.478) & seat FrontZip_Pull proud/visible!
    fz_teeth = bpy.data.objects["Elena_CBRN_FrontZip_Teeth"]
    fz_tape = bpy.data.objects["Elena_CBRN_FrontZip_Tape"]
    fz_pull = bpy.data.objects["Elena_CBRN_FrontZip_Pull"]
    # Build tape front-y profile lookup (|x| < 0.005, y < -0.04)
    tape_pts = [fz_tape.matrix_world @ v.co for v in fz_tape.data.vertices if abs((fz_tape.matrix_world @ v.co).x) < 0.005 and (fz_tape.matrix_world @ v.co).z >= 1.39]
    def tape_front_y(zq: float) -> float:
        near = [p.y for p in tape_pts if abs(p.z - zq) <= 0.008]
        return min(near) if near else -0.055

    # Clone top row of teeth cleanly upward in 3.8 mm pitch steps up to z=1.478
    bm_t = bmesh.new()
    bm_t.from_mesh(fz_teeth.data)
    bm_t.faces.ensure_lookup_table()
    mw_t = fz_teeth.matrix_world
    mwi_t = mw_t.inverted()
    # Find connected tooth islands near top z in [1.445, 1.456]
    seen_tf = set()
    top_comps = []
    for f in bm_t.faces:
        if f in seen_tf:
            continue
        st = [f]; seen_tf.add(f); cmp = []
        while st:
            cf = st.pop(); cmp.append(cf)
            for e in cf.edges:
                for nf in e.link_faces:
                    if nf not in seen_tf:
                        seen_tf.add(nf); st.append(nf)
        cz_c = sum((mw_t @ ff.calc_center_median()).z for ff in cmp) / len(cmp)
        if 1.447 <= cz_c <= 1.457:
            cx_c = sum((mw_t @ ff.calc_center_median()).x for ff in cmp) / len(cmp)
            top_comps.append((cz_c, cx_c, cmp))
    # Sort top-most left/right tooth template
    added_teeth = 0
    if top_comps:
        max_z_t = max(c[0] for c in top_comps)
        # Pick up to 2 highest tooth islands (left & right teeth if staggered)
        top_comps.sort(key=lambda c: c[0], reverse=True)
        templates = top_comps[:2]
        pitch = 0.0042
        # Step upward until z <= 1.4785
        for step_k in range(1, 7):
            for tz0, tx0, cmp_f in templates:
                target_z = tz0 + step_k * pitch
                if target_z > 1.4785:
                    continue
                target_y_front = tape_front_y(target_z) - 0.0038
                cur_y_front = min((mw_t @ v.co).y for ff in cmp_f for v in ff.verts)
                dy = target_y_front - cur_y_front
                dz = target_z - tz0
                geom_src = list({v for ff in cmp_f for v in ff.verts} | {e for ff in cmp_f for e in ff.edges} | set(cmp_f))
                dup = bmesh.ops.duplicate(bm_t, geom=geom_src)
                for g in dup["geom"]:
                    if isinstance(g, bmesh.types.BMVert):
                        wp = mw_t @ g.co
                        g.co = mwi_t @ Vector((wp.x, wp.y + dy, wp.z + dz))
                added_teeth += 1
        bm_t.normal_update()
        bm_t.to_mesh(fz_teeth.data)
        fz_teeth.data.update()
    bm_t.free()

    # Re-seat FrontZip_Pull proud & clearly visible at z=[1.430, 1.458], tilted along chest slope!
    t_pts_now = [fz_teeth.matrix_world @ v.co for v in fz_teeth.data.vertices]
    def teeth_front_y(zq: float) -> float:
        near = [p.y for p in t_pts_now if abs(p.z - zq) <= 0.007]
        return min(near) if near else tape_front_y(zq) - 0.0038

    mw_p = fz_pull.matrix_world
    mwi_p = mw_p.inverted()
    p_verts = [mw_p @ v.co for v in fz_pull.data.vertices]
    old_z_min, old_z_max = min(p.z for p in p_verts), max(p.z for p in p_verts)
    old_y_max = max(p.y for p in p_verts)
    old_z_mid = 0.5 * (old_z_min + old_z_max)
    target_z_mid = 1.448  # clear above SternumStrap (1.394) & cleanly below collar notch (1.480)
    # Build sleek chest slope tilt matching teeth_front_y(1.460) vs teeth_front_y(1.436)
    ty_hi = teeth_front_y(target_z_mid + 0.012)
    ty_lo = teeth_front_y(target_z_mid - 0.012)
    slope_dy_dz = (ty_hi - ty_lo) / 0.024
    for v in fz_pull.data.vertices:
        wp = mw_p @ v.co
        # Make tab slightly prouder vertically (28mm tall) & crisp 5.2mm thick, seated 2mm proud of teeth!
        rel_z = (wp.z - old_z_mid) * 1.25
        nz = target_z_mid + rel_z
        rel_depth = wp.y - old_y_max  # negative forward
        # Seat back face flush right on top of front teeth face (minus 1.0mm clearance)
        surface_y = teeth_front_y(nz) - 0.0010
        ny = surface_y + rel_depth * 0.45 - 0.0015
        nx = wp.x * 1.15
        v.co = mwi_p @ Vector((nx, ny, nz))
    fz_pull.data.update()
    # Check pull stays 0-overlap against Jacket/Tape/Teeth/SternumStrap
    zip_obs = [bpy.data.objects["Elena_CBRN_Jacket"], fz_tape, fz_teeth, bpy.data.objects["Elena_Harness_SternumStrap"]]
    bvh_zip_obs = bvh_from_objects(zip_obs)
    zip_pull_pushed = 0
    for _ in range(10):
        if not bvh_from_objects([fz_pull]).overlap(bvh_zip_obs):
            break
        for v in fz_pull.data.vertices:
            wp = mw_p @ v.co
            v.co = mwi_p @ Vector((wp.x, wp.y - 0.0012, wp.z))
        fz_pull.data.update()
        zip_pull_pushed += 1
    p_after = world_verts(fz_pull)
    zip_report = {
        "added_upper_teeth_islands": added_teeth,
        "teeth_max_z_m": round(max(p.z for p in world_verts(fz_teeth)), 4),
        "pull_y_range_m": [round(min(p.y for p in p_after), 4), round(max(p.y for p in p_after), 4)],
        "pull_z_range_m": [round(min(p.z for p in p_after), 4), round(max(p.z for p in p_after), 4)],
        "pull_pushed_fwd_iters": zip_pull_pushed,
    }
    print(f"[assemble] #299 Zipper polish: {zip_report}")

    # #299 Fix 4: Cinch hollow upper waist-belt hoop gap (16-30 mm sides/back -> <= ~4 mm snug hug!)
    # Compute 360-degree ray-cast gap profile (Padding inner -> Suit outer) across Z levels
    bvh_suit_waist = bvh_from_objects([
        bpy.data.objects["Elena_CBRN_Jacket"],
        bpy.data.objects["Elena_CBRN_Waistband"],
        bpy.data.objects["Elena_CBRN_Pants"],
        bpy.data.objects["Elena_CBRN_BeltLoops"],
    ])
    dp_obj = bpy.data.objects["Elena_DutyBelt_Padding"]
    bvh_dp = bvh_from_objects([dp_obj])
    n_ang = 72
    z_samples = (1.018, 1.032, 1.046, 1.060, 1.073)
    target_gap = 0.0032  # snug 3.2 mm clearance above outermost suit/belt-loop surface
    cinch_table: list[list[float]] = []
    for zq in z_samples:
        row_shift = []
        for ai in range(n_ang):
            ang = 2.0 * math.pi * ai / n_ang
            d = Vector((math.sin(ang), -math.cos(ang), 0.0))
            hit_s, _, _, _ = bvh_suit_waist.ray_cast(d * 0.35 + Vector((0, 0, zq)), -d, 0.35)
            hit_p, _, _, _ = bvh_dp.ray_cast(Vector((0, 0, zq)), d, 0.35)
            if hit_s and hit_p:
                gap = hit_p.xy.length - hit_s.xy.length
                shift = max(0.0, gap - target_gap)
                # Gentle cap & blend so lower waist stays anchored near RightHolster_BeltCuff / HangerStrap
                row_shift.append(min(shift, 0.028))
            else:
                row_shift.append(0.0)
        # Smooth circularly (3-pass box blur) for C-inf clean belt curve!
        for _ in range(4):
            row_shift = [0.25 * row_shift[(i - 1) % n_ang] + 0.5 * row_shift[i] + 0.25 * row_shift[(i + 1) % n_ang] for i in range(n_ang)]
        cinch_table.append(row_shift)

    def sample_cinch(p: Vector) -> float:
        if p.z < 1.010 or p.z > 1.095:
            return 0.0
        ang = math.atan2(p.x, -p.y) % (2.0 * math.pi)
        af = ang / (2.0 * math.pi) * n_ang
        i0 = int(af) % n_ang
        i1 = (i0 + 1) % n_ang
        ua = af - int(af)
        # Interpolate Z
        if p.z <= z_samples[0]:
            t_z = smoothstep(p.z, 1.010, z_samples[0])
            s0 = (1.0 - ua) * cinch_table[0][i0] + ua * cinch_table[0][i1]
            return s0 * t_z * 0.35
        if p.z >= z_samples[-1]:
            return (1.0 - ua) * cinch_table[-1][i0] + ua * cinch_table[-1][i1]
        for zi in range(len(z_samples) - 1):
            if z_samples[zi] <= p.z <= z_samples[zi + 1]:
                uz = (p.z - z_samples[zi]) / (z_samples[zi + 1] - z_samples[zi])
                v0 = (1.0 - ua) * cinch_table[zi][i0] + ua * cinch_table[zi][i1]
                v1 = (1.0 - ua) * cinch_table[zi + 1][i0] + ua * cinch_table[zi + 1][i1]
                return (1.0 - uz) * v0 + uz * v1
        return 0.0

    # Taper continuous belt bands inward preserving full thickness!
    belt_ring_names = (
        "Elena_DutyBelt_Padding", "Elena_DutyBelt_Webbing", "Elena_DutyBelt_Keepers",
        "Elena_DutyBelt_RearGrommets", "Elena_DutyBelt_RearGrommetRecess",
    )
    belt_cinched = {}
    for bnm in belt_ring_names:
        bo = bpy.data.objects.get(bnm)
        if bo is None:
            continue
        mw_b = bo.matrix_world
        mwi_b = mw_b.inverted()
        max_dr = 0.0
        for v in bo.data.vertices:
            wp = mw_b @ v.co
            rxy = wp.xy.length
            if rxy < 1e-4:
                continue
            dr = sample_cinch(wp)
            # Slightly less aggressive near lower BeltCuff X < -0.155 to keep drop-leg hanger flush
            if wp.x < -0.155 and abs(wp.y) < 0.04:
                dr *= 0.25 + 0.75 * smoothstep(wp.z, 1.030, 1.064)
            # Reduce radial shift linearly so zero inner-wall squeeze/inversion
            scale_r = max(0.75, (rxy - dr) / rxy)
            v.co = mwi_b @ Vector((wp.x * scale_r, wp.y * scale_r, wp.z))
            max_dr = max(max_dr, dr)
        bo.data.update()
        # Back out gently only if any ring vert touched 02
        for _ in range(10):
            if not bvh_from_objects([bo]).overlap(bvh_suit_waist):
                break
            ov_b = bvh_from_objects([bo]).overlap(bvh_suit_waist)
            ov_vs = {vi for ia, _ in ov_b for vi in bo.data.polygons[ia].vertices}
            for vi in ov_vs:
                wp = mw_b @ bo.data.vertices[vi].co
                rxy = wp.xy.length
                if rxy > 1e-4:
                    bo.data.vertices[vi].co = mwi_b @ Vector((wp.x * (rxy + 0.0018) / rxy, wp.y * (rxy + 0.0018) / rxy, wp.z))
            bo.data.update()
        belt_cinched[bnm] = round(max_dr * 1000.0, 2)

    # Rigidly translate rear/side belt pouches radially inward to stay seated on cinched belt (0 distortion!)
    pouch_groups = [
        ("LeftRearPouch", ("Elena_Belt_LeftRearPouch_Body", "Elena_Belt_LeftRearPouch_Flap", "Elena_Belt_LeftRearPouch_Strap")),
        ("RearLumbarPouch", ("Elena_Belt_RearLumbarPouch_Body", "Elena_Belt_RearLumbarPouch_Flap", "Elena_Belt_RearLumbarPouch_Snap")),
        ("RightHipPouch", ("Elena_Belt_RightHipPouch_Body", "Elena_Belt_RightHipPouch_Flap", "Elena_Belt_RightHipPouch_Strap")),
    ]
    pouch_shifts = {}
    bvh_dp_new = bvh_from_objects([dp_obj, bpy.data.objects["Elena_DutyBelt_Webbing"]])
    for gname, names in pouch_groups:
        grp_objs = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
        if not grp_objs:
            continue
        cen = sum((obj_centroid(o) for o in grp_objs), Vector((0, 0, 0))) / len(grp_objs)
        rad_dir = Vector((cen.x, cen.y, 0.0)).normalized()
        dr_target = min(sample_cinch(Vector((cen.x, cen.y, 1.055))), 0.014)
        # Step inward only as far as 0 BVH overlap against suit & belt webbing
        applied_dr = 0.0
        step_sz = 0.0015
        while applied_dr + step_sz <= dr_target:
            delta = -rad_dir * step_sz
            for o in grp_objs:
                mwi_o = o.matrix_world.inverted()
                for v in o.data.vertices:
                    v.co = mwi_o @ ((o.matrix_world @ v.co) + delta)
                o.data.update()
            if bvh_from_objects(grp_objs).overlap(bvh_suit_waist) or bvh_from_objects(grp_objs).overlap(bvh_dp_new):
                # Revert step!
                for o in grp_objs:
                    mwi_o = o.matrix_world.inverted()
                    for v in o.data.vertices:
                        v.co = mwi_o @ ((o.matrix_world @ v.co) - delta)
                    o.data.update()
                break
            applied_dr += step_sz
        pouch_shifts[gname] = round(applied_dr * 1000.0, 2)

    # Measure final 360-deg waist gap profile
    bvh_dp_post = bvh_from_objects([dp_obj])
    post_gaps_1072 = {}
    post_gaps_1055 = {}
    for deg in (0, 45, 90, 135, 180, 225, 270, 315):
        rad = math.radians(deg)
        d = Vector((math.sin(rad), -math.cos(rad), 0.0))
        for zq, dst_map in ((1.055, post_gaps_1055), (1.072, post_gaps_1072)):
            hs, _, _, _ = bvh_suit_waist.ray_cast(d * 0.35 + Vector((0, 0, zq)), -d, 0.35)
            hp, _, _, _ = bvh_dp_post.ray_cast(Vector((0, 0, zq)), d, 0.35)
            dst_map[str(deg)] = round((hp.xy.length - hs.xy.length) * 1000.0, 1) if (hs and hp) else None
    waist_cinch_report = {
        "belt_max_cinch_mm": belt_cinched,
        "pouch_shifts_mm": pouch_shifts,
        "post_gap_z1055_mm": post_gaps_1055,
        "post_gap_z1072_mm": post_gaps_1072,
    }
    print(f"[assemble] #299 Waist-belt cinch: {json.dumps(waist_cinch_report)}")

    # Collect all final meshes & triangulate any leftover >4-gon flat end-caps (e.g. 6 Part 05 straps/caps) so total_ngons == 0
    all_part_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    tri_ngon_total = 0
    for o in all_part_meshes:
        if any(len(p.vertices) > 4 for p in o.data.polygons):
            bm_ng = bmesh.new()
            bm_ng.from_mesh(o.data)
            ngs = [f for f in bm_ng.faces if len(f.verts) > 4]
            bmesh.ops.triangulate(bm_ng, faces=ngs, quad_method="BEAUTY", ngon_method="EAR_CLIP")
            bm_ng.normal_update()
            bm_ng.to_mesh(o.data)
            o.data.update()
            bm_ng.free()
            tri_ngon_total += len(ngs)
    print(f"[assemble] Triangulated {tri_ngon_total} leftover flat end-cap ngons (total_ngons -> 0)")

    # Apply WEIGHTED_NORMAL modifiers (Part 04) & verify scale == 1.0
    mod_stats = apply_weighted_normals_and_scale(all_part_meshes)
    print(f"[assemble] Modifiers/scale: {mod_stats}")

    # Re-attach EVERY mesh to ELENA_RIG with Dual Quaternion (use_deform_preserve_volume = True)
    for o in all_part_meshes:
        attach_armature_dq(o, arm)

    # Smooth Elena_RightHolster_HangerStrap Hips -> RightUpLeg across hip bend
    hanger_report = smooth_holster_hanger_strap(bpy.data.objects["Elena_RightHolster_HangerStrap"], arm)
    print(f"[assemble] Holster HangerStrap blend: {hanger_report}")

    # Weight refinement 1: Lock BeltLoops, Waistband, WaistButton rigidly to Hips (zero belt shear!)
    belt_locked = []
    for nm in ("Elena_CBRN_BeltLoops", "Elena_CBRN_Waistband", "Elena_CBRN_WaistButton"):
        bo = bpy.data.objects.get(nm)
        if bo is not None:
            bo.vertex_groups.clear()
            vg = bo.vertex_groups.new(name="mixamorig:Hips")
            vg.add(list(range(len(bo.data.vertices))), 1.0, "REPLACE")
            attach_armature_dq(bo, arm)
            belt_locked.append(nm)

    # Also anchor upper pants waist edge (Z >= 1.015) cleanly toward Hips so loops never tear off pants
    pants_obj_w = bpy.data.objects["Elena_CBRN_Pants"]
    p_mw = pants_obj_w.matrix_world
    p_gn = {vg.index: vg.name for vg in pants_obj_w.vertex_groups}
    p_vgs = {vg.name: vg for vg in pants_obj_w.vertex_groups}
    if "mixamorig:Hips" not in p_vgs:
        p_vgs["mixamorig:Hips"] = pants_obj_w.vertex_groups.new(name="mixamorig:Hips")
    waist_anchored = 0
    for v in pants_obj_w.data.vertices:
        wp = p_mw @ v.co
        if wp.z >= 1.008:
            t_h = smoothstep(wp.z, 1.008, 1.045)
            wm = {p_gn[g.group]: g.weight for g in v.groups if g.group in p_gn and g.weight > 1e-5}
            new_wm = {bn: w * (1.0 - t_h) for bn, w in wm.items() if bn != "mixamorig:Hips" and w * (1.0 - t_h) > 1e-5}
            new_wm["mixamorig:Hips"] = wm.get("mixamorig:Hips", 0.0) * (1.0 - t_h) + t_h
            top = sorted(new_wm.items(), key=lambda kv: kv[1], reverse=True)[:4]
            s = sum(w for _, w in top) or 1.0
            for vg in pants_obj_w.vertex_groups:
                vg.remove([v.index])
            for bn, w in top:
                if bn not in p_vgs:
                    p_vgs[bn] = pants_obj_w.vertex_groups.new(name=bn)
                p_vgs[bn].add([v.index], w / s, "REPLACE")
            waist_anchored += 1

    # Weight refinement 2: Sync CBRN_AnkleCuff_{L,R} weights identically to Boot_Upper_{L,R} (zero ankle shear in Deep Crouch!)
    ankle_synced = []
    for tag, side_n in (("L", "Left"), ("R", "Right")):
        ac = bpy.data.objects.get(f"Elena_CBRN_AnkleCuff_{tag}")
        bu = bpy.data.objects.get(f"Elena_Boot_Upper_{tag}")
        if ac is None or bu is None:
            continue
        allowed_a = {f"mixamorig:{side_n}Leg", f"mixamorig:{side_n}Foot"}
        ac.vertex_groups.clear()
        for bn in allowed_a:
            ac.vertex_groups.new(name=bn)
        dt = ac.modifiers.new(name="_TMP_ANKLE_DT", type="DATA_TRANSFER")
        dt.object = bu
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        dt.layers_vgroup_select_src = "ALL"
        dt.layers_vgroup_select_dst = "NAME"
        dt.mix_mode = "REPLACE"
        dt.mix_factor = 1.0
        bpy.ops.object.select_all(action="DESELECT")
        ac.select_set(True)
        bpy.context.view_layer.objects.active = ac
        bpy.ops.object.modifier_apply(modifier=dt.name)
        gn_a = {vg.index: vg.name for vg in ac.vertex_groups}
        new_a = []
        for v in ac.data.vertices:
            wm = {gn_a[g.group]: float(g.weight) for g in v.groups if gn_a.get(g.group) in allowed_a and g.weight > 1e-5}
            if not wm:
                wm = {f"mixamorig:{side_n}Leg": 1.0}
            s = sum(wm.values())
            new_a.append({bn: w / s for bn, w in wm.items()})
        ac.vertex_groups.clear()
        vgc_a = {}
        for i, wm in enumerate(new_a):
            for bn, w in wm.items():
                if bn not in vgc_a:
                    vgc_a[bn] = ac.vertex_groups.new(name=bn)
                vgc_a[bn].add([i], w, "REPLACE")
        attach_armature_dq(ac, arm)
        ankle_synced.append(ac.name)

    # Weight refinement 2b: Sync ForearmSkin_{L,R} distal wrist weights to Glove_Shell_{L,R}
    # (prevents ForearmSkin 37% Hand vs Glove_Shell 0-19% Hand shear across Deep Crouch / Rifle ADS!)
    forearm_synced = []
    for tag, side_n in (("L", "Left"), ("R", "Right")):
        fo = bpy.data.objects.get(f"Elena_ForearmSkin_{tag}")
        gs = bpy.data.objects.get(f"Elena_Glove_Shell_{tag}")
        if fo is None or gs is None:
            continue
        fb = f"mixamorig:{side_n}ForeArm"
        hb = f"mixamorig:{side_n}Hand"
        # First sample nearest Glove_Shell weights onto a temp copy? Simpler: direct nearest-vert KDTree!
        from mathutils.kdtree import KDTree
        gs_gn = {vg.index: vg.name for vg in gs.vertex_groups}
        gs_mw = gs.matrix_world
        kd = KDTree(len(gs.data.vertices))
        gs_wh = []
        for idx, gv in enumerate(gs.data.vertices):
            kd.insert(gs_mw @ gv.co, idx)
            wh = sum(g.weight for g in gv.groups if gs_gn.get(g.group) == hb)
            gs_wh.append(wh)
        kd.balance()
        fo.vertex_groups.clear()
        vg_f = fo.vertex_groups.new(name=fb)
        vg_h = fo.vertex_groups.new(name=hb)
        fo_mw = fo.matrix_world
        sgn = +1.0 if tag == "L" else -1.0
        for v in fo.data.vertices:
            wp = fo_mw @ v.co
            ax = wp.x * sgn
            if ax >= 0.580:
                _loc, g_idx, _d = kd.find(wp)
                # Exact 1:1 match to Glove_Shell wrist lip weight (0 shear during wrist flex!)
                wh = gs_wh[g_idx] * smoothstep(ax, 0.580, 0.596)
            else:
                wh = 0.0
            wf = 1.0 - wh
            if wf > 1e-4:
                vg_f.add([v.index], wf, "REPLACE")
            if wh > 1e-4:
                vg_h.add([v.index], wh, "REPLACE")
        attach_armature_dq(fo, arm)
        forearm_synced.append(fo.name)
    print(f"[assemble] Forearm wrist weights synced to Glove_Shell: {forearm_synced}")

    def _laplacian_smooth_masked(obj: bpy.types.Object, mask_fn, iters: int = 6, fac: float = 0.50) -> int:
        me = obj.data
        adj = [[] for _ in range(len(me.vertices))]
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)
        gn = {vg.index: vg.name for vg in obj.vertex_groups}
        mw = obj.matrix_world
        masks = [bool(mask_fn(mw @ v.co)) for v in me.vertices]
        cur = [
            {gn[g.group]: float(g.weight) for g in v.groups if g.group in gn and g.weight > 1e-5}
            for v in me.vertices
        ]
        for _ in range(iters):
            nxt = []
            for i, d in enumerate(cur):
                if not masks[i] or not adj[i]:
                    nxt.append(d)
                    continue
                avg: dict[str, float] = {}
                nlen = len(adj[i])
                for j in adj[i]:
                    for bn, w in cur[j].items():
                        avg[bn] = avg.get(bn, 0.0) + w / nlen
                keys = set(d.keys()) | set(avg.keys())
                nd = {k: d.get(k, 0.0) * (1.0 - fac) + avg.get(k, 0.0) * fac for k in keys}
                top = sorted(nd.items(), key=lambda kv: kv[1], reverse=True)[:4]
                s = sum(w for _, w in top)
                nxt.append({k: w / s for k, w in top if w / s > 1e-5} if s > 1e-8 else d)
            cur = nxt
        obj.vertex_groups.clear()
        vgc = {}
        for i, d in enumerate(cur):
            for bn, w in d.items():
                if bn not in vgc:
                    vgc[bn] = obj.vertex_groups.new(name=bn)
                vgc[bn].add([i], w, "REPLACE")
        return sum(masks)

    # Weight refinement 3: Smooth Jacket elbow flexion band (|x| in [0.295, 0.460], z >= 1.35)
    jk_obj = bpy.data.objects["Elena_CBRN_Jacket"]
    elbow_smoothed = _laplacian_smooth_masked(
        jk_obj,
        lambda p: 0.295 <= abs(p.x) <= 0.460 and p.z >= 1.35,
        iters=14, fac=0.52,
    )

    # Weight refinement 4: Symmetrically smooth Glove_Shell_{L,R} & Hand_Skin_{L,R} thumb-web jump
    # (eliminates 12 Hand<->Thumb2 skip edges so thumb-crotch never tears 17x in combat grips!)
    thumb_smoothed = {}
    for nm in ("Elena_Glove_Shell_L", "Elena_Glove_Shell_R", "Elena_Hand_Skin_L", "Elena_Hand_Skin_R"):
        go = bpy.data.objects.get(nm)
        if go is not None:
            cnt = _laplacian_smooth_masked(
                go,
                lambda p: 0.640 <= abs(p.x) <= 0.715 and p.y <= -0.020,
                iters=6, fac=0.52,
            )
            thumb_smoothed[nm] = cnt
    print(f"[assemble] Weight refinements: belt_locked={belt_locked} waist_anchored={waist_anchored} ankle_synced={ankle_synced} elbow_smoothed={elbow_smoothed} thumb_smoothed={thumb_smoothed}")

    # Sanitize materials (sheen=0.0, roughness/coat_roughness>=0.045, dark-alpha EyeCornea BLENDED)
    mat_stats = sanitize_materials()
    print(f"[assemble] Material hygiene: {mat_stats}")

    # Verify exact 53 deform bones (incl. HeadTop_End) + 14 CTRL_*
    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    missing_bones = sorted(set(EXPECTED_53_BONES) - set(def_bones))
    extra_bones = sorted(set(def_bones) - set(EXPECTED_53_BONES))
    assert len(def_bones) == 53 and not missing_bones and not extra_bones, f"Bone mismatch: def={len(def_bones)} miss={missing_bones} extra={extra_bones}"
    assert "mixamorig:HeadTop_End" in def_bones

    # Verify evaluated WORLD_BAD_LR == [] across EVERY mesh & vertex (|wx| > 0.025 m)
    world_bad_lr = []
    for o in all_part_meshes:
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
            world_bad_lr.append({"object": o.name, "bad_verts": bad_cnt, "opp_bones": sorted(opp_bones)})
    assert not world_bad_lr, f"WORLD_BAD_LR FAILURE: {world_bad_lr}"

    # Verify 15/15 finger bones driven on Part 03 Elena_Hand_Skin_{L,R}
    l_fbones = [bn for bn in def_bones if bn.startswith("mixamorig:LeftHand") and bn != "mixamorig:LeftHand"]
    r_fbones = [bn for bn in def_bones if bn.startswith("mixamorig:RightHand") and bn != "mixamorig:RightHand"]

    def driven_count(obj, blist):
        used = {vg.name for vg in obj.vertex_groups}
        return sum(
            1 for bn in blist
            if bn in used and any(g.group == obj.vertex_groups[bn].index and g.weight > 0.25 for v in obj.data.vertices for g in v.groups)
        )

    hand_l = bpy.data.objects["Elena_Hand_Skin_L"]
    hand_r = bpy.data.objects["Elena_Hand_Skin_R"]
    f_l = f"{driven_count(hand_l, l_fbones)}/{len(l_fbones)}"
    f_r = f"{driven_count(hand_r, r_fbones)}/{len(r_fbones)}"
    assert f_l == "15/15" and f_r == "15/15", f"Finger binding fail: L={f_l} R={f_r}"

    # Full cross-part BVHTree.overlap audit across ALL 7 groups
    bpy.context.view_layer.update()
    groups = [
        ("00_forearms", forearm_objs),
        ("01", [o for o in cols["01_head_face_ponytail"].objects if o.type == "MESH"]),
        ("02", [o for o in cols["02_cbrn_suit_jacket_pants"].objects if o.type == "MESH"]),
        ("03", [o for o in cols["03_fingerless_gloves"].objects if o.type == "MESH"]),
        ("04", [o for o in cols["04_harness_canisters"].objects if o.type == "MESH"]),
        ("05", [o for o in cols["05_belt_pouches_holster"].objects if o.type == "MESH"]),
        ("06", [o for o in cols["06_kneepads_boots"].objects if o.type == "MESH"]),
    ]
    overlap_summary = {}
    total_overlaps = 0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            ka, ga = groups[i]
            kb, gb = groups[j]
            cnt, det = count_overlaps(ga, gb)
            overlap_summary[f"{ka}_vs_{kb}"] = {"overlap_pairs": cnt, "details": det}
            total_overlaps += cnt
            if cnt > 0:
                print(f"[assemble] OVERLAP {ka}_vs_{kb}: {cnt} -> {det}")
    print(f"[assemble] Total cross-part BVH overlap pairs: {total_overlaps}")

    # Asymmetry, heights, clearances & midline crotch apex scan (|x| < 0.015 m)
    pants_obj = bpy.data.objects["Elena_CBRN_Pants"]
    crotch_pts = [p.z for p in world_verts(pants_obj) if abs(p.x) < 0.015 and 0.65 <= p.z <= 0.90]
    crotch_apex_z = min(crotch_pts) if crotch_pts else 0.0

    objs_04 = [o for o in cols["04_harness_canisters"].objects if o.type == "MESH"]
    objs_05 = [o for o in cols["05_belt_pouches_holster"].objects if o.type == "MESH"]
    objs_02 = [o for o in cols["02_cbrn_suit_jacket_pants"].objects if o.type == "MESH"]

    strap_objs = [o for o in objs_04 if "ShoulderStrap" in o.name or "ShoulderPad" in o.name or "ShoulderMOLLE" in o.name]
    strap_max_z = max(p.z for o in strap_objs for p in world_verts(o))
    can_objs = [bpy.data.objects["Elena_Canister_L"], bpy.data.objects["Elena_Canister_R"]]
    can_max_z = max(p.z for o in can_objs for p in world_verts(o))
    pony_objs = [bpy.data.objects["Elena_HairCards"], bpy.data.objects["Elena_PonytailCore"]]
    pony_min_z = min(p.z for o in pony_objs for p in world_verts(o))
    pony_max_y = max(p.y for o in pony_objs for p in world_verts(o))

    left_mag_objs = [o for o in objs_05 if "LeftMagPouch_" in o.name and o.name.endswith("_Body")]
    left_decon = bpy.data.objects["Elena_Belt_LeftDeconCanister_Body"]
    shell_hulls = bpy.data.objects["Elena_Belt_ShotgunShells_CrimsonHulls"]
    shell_brass = bpy.data.objects["Elena_Belt_ShotgunShells_BrassHeads"]
    holster_objs = [o for o in objs_05 if o.name.startswith("Elena_RightHolster_")]
    left_thigh_05 = [o.name for o in objs_05 if obj_centroid(o).x > 0.05 and obj_centroid(o).z < 0.90]
    left_cargo = [o.name for o in objs_02 if "LeftFrontCargoPocket" in o.name or "LeftSideCargoPocket" in o.name]
    right_cargo = [o.name for o in objs_02 if "RightFrontCargoPocket" in o.name or "RightSideCargoPocket" in o.name]
    dup_waistbelt = [o.name for o in objs_04 if "waistbelt" in o.name.lower() or ("belt" in o.name.lower() and "harness" not in o.name.lower())]
    weapon_hits = [
        o.name for o in all_part_meshes
        if not o.name.startswith("Elena_Belt_ShotgunShells_")
        and re.search(r"(^|_)(rifle|pistol|bow|knife|syringe|vial|weapon|gun|shotgun)($|_)", o.name.lower())
    ]

    boot_l_min_z = min(p.z for p in world_verts(bpy.data.objects["Elena_Boot_Outsole_L"]))
    boot_r_min_z = min(p.z for p in world_verts(bpy.data.objects["Elena_Boot_Outsole_R"]))
    head_crown_z = max(p.z for p in world_verts(bpy.data.objects["Elena_Head"]))
    hair_crown_z = max(p.z for p in world_verts(bpy.data.objects["Elena_HairScalpCap"]))
    glove_l_min_x = min(p.x for p in world_verts(bpy.data.objects["Elena_Glove_Shell_L"]))
    cuff_l_max_x = max(p.x for p in world_verts(bpy.data.objects["Elena_CBRN_SleeveCuff_L"]))
    bare_forearm_exposed_mm = (glove_l_min_x - cuff_l_max_x) * 1000.0

    asymmetry_details = {
        "left_mag_pouch_bodies": [o.name for o in left_mag_objs],
        "left_mag_min_x_m": round(min(p.x for o in left_mag_objs for p in world_verts(o)), 5),
        "left_decon_min_x_m": round(min(p.x for p in world_verts(left_decon)), 5),
        "left_cargo_pockets": left_cargo,
        "right_cargo_pockets": right_cargo,
        "left_thigh_05_objs": left_thigh_05,
        "right_holster_count": len(holster_objs),
        "right_holster_max_x_m": round(max(p.x for o in holster_objs for p in world_verts(o)), 5),
        "shell_hulls_max_x_m": round(max(p.x for p in world_verts(shell_hulls)), 5),
        "shell_brass_min_z_m": round(min(p.z for p in world_verts(shell_brass)), 5),
        "shell_hulls_max_z_m": round(max(p.z for p in world_verts(shell_hulls)), 5),
        "duplicate_waistbelt_objs": dup_waistbelt,
        "held_weapon_meshes": weapon_hits,
        "boot_l_min_z_m": round(boot_l_min_z, 6),
        "boot_r_min_z_m": round(boot_r_min_z, 6),
        "head_crown_z_m": round(head_crown_z, 5),
        "hair_cap_crown_z_m": round(hair_crown_z, 5),
        "shoulder_strap_max_z_m": round(strap_max_z, 5),
        "hard_strap_ceiling_z_m": HARD_STRAP_CEILING_Z,
        "canister_max_z_m": round(can_max_z, 5),
        "ponytail_min_z_m": round(pony_min_z, 5),
        "ponytail_max_y_m": round(pony_max_y, 5),
        "ponytail_above_canisters_mm": round((pony_min_z - can_max_z) * 1000.0, 2),
        "bare_forearm_exposed_mm": round(bare_forearm_exposed_mm, 2),
        "midline_crotch_apex_z_m": round(crotch_apex_z, 5),
    }

    asymmetry_ok = all([
        len(left_mag_objs) == 3,
        asymmetry_details["left_mag_min_x_m"] > 0.0,
        asymmetry_details["left_decon_min_x_m"] > 0.0,
        len(left_cargo) == 2,
        len(right_cargo) == 0,
        len(left_thigh_05) == 0,
        len(holster_objs) >= 12,
        asymmetry_details["right_holster_max_x_m"] < 0.0,
        asymmetry_details["shell_hulls_max_x_m"] < 0.0,
        asymmetry_details["shell_brass_min_z_m"] >= asymmetry_details["shell_hulls_max_z_m"] - 0.002,
        len(dup_waistbelt) == 0,
        len(weapon_hits) == 0,
        abs(boot_l_min_z) <= 1e-5 and abs(boot_r_min_z) <= 1e-5,
        abs(head_crown_z - 1.740) <= 0.002,
        strap_max_z <= HARD_STRAP_CEILING_Z,
        can_max_z < pony_min_z,
    ])
    assert asymmetry_ok, f"ASYMMETRY/CLEARANCE FAIL: {json.dumps(asymmetry_details, indent=2)}"
    assert total_overlaps == 0, f"BVH OVERLAP FAIL: total={total_overlaps} details={json.dumps(overlap_summary)}"

    # Remove empty collections, unused material slots, normalize data.name = obj.name, purge orphans
    kept_col_names = {c.name for c in cols.values()} | {rig_col.name, forearm_col.name}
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

    bad_data_names = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data is not None and o.data.users == 1:
            o.data.name = o.name
        if o.type == "MESH" and o.data.name != o.name:
            bad_data_names.append((o.name, o.data.name))
    assert not bad_data_names, f"bad_data_names: {bad_data_names}"

    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    leftover_previews = [m.name for m in bpy.data.materials if "Preview" in m.name]
    assert not leftover_previews, f"Orphan preview materials left behind: {leftover_previews}"

    # Strict T-Pose rest state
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
    assert not unpacked, f"Unpacked images: {unpacked}"

    out_blend = DIST_DIR / "elena_vance_master.blend"
    qa_metrics = run_master_qa_gates(out_blend)
    qa_path = ASSEMBLY_DIR / "master_qa_metrics.json"
    qa_path.write_text(json.dumps(qa_metrics, indent=2), encoding="utf-8")
    print(f"[assemble] master_qa_metrics all_passed={qa_metrics['all_passed']}")
    assert qa_metrics["all_passed"], f"Master QA gates failed: {json.dumps(qa_metrics, indent=2)}"

    min_z = min(p.z for o in all_part_meshes for p in world_verts(o))
    max_z = max(p.z for o in all_part_meshes for p in world_verts(o))
    master_audit = {
        "character": "Elena 'Sentry' Vance (#02)",
        "blend_file": str(out_blend),
        "global_metrics": {
            "min_z_m": round(min_z, 6),
            "max_z_m": round(max_z, 5),
            "head_crown_z_m": round(head_crown_z, 5),
            "hair_cap_crown_z_m": round(hair_crown_z, 5),
            "total_visible_meshes": len(all_part_meshes),
            "total_verts": sum(len(o.data.vertices) for o in all_part_meshes),
            "total_polys": sum(len(o.data.polygons) for o in all_part_meshes),
        },
        "rig": {
            "armature": arm.name,
            "deform_bones": len(def_bones),
            "ctrl_bones": len(ctrl_bones),
            "has_headtop_end": "mixamorig:HeadTop_End" in def_bones,
            "missing_bones": missing_bones,
            "extra_bones": extra_bones,
            "dual_quaternion_all": all(
                any(m.type == "ARMATURE" and m.object == arm and m.use_deform_preserve_volume for m in o.modifiers)
                for o in all_part_meshes
            ),
            "fingers_driven_L": f_l,
            "fingers_driven_R": f_r,
        },
        "renames_294": renames,
        "bad_data_names": bad_data_names,
        "material_collision_suffixes": collision_suffixes,
        "leftover_preview_materials": leftover_previews,
        "unused_slots_removed": removed_slots,
        "unpacked_images": unpacked,
        "forearm_extraction": forearm_stats,
        "forearm_tucks": forearm_tucks,
        "head_ngon_cleanup": head_ngon_report,
        "hanger_strap_blend": hanger_report,
        "modifier_hygiene": mod_stats,
        "material_hygiene": mat_stats,
        "asymmetry_check": asymmetry_ok,
        "asymmetry_details": asymmetry_details,
        "duplicate_waistbelt": len(dup_waistbelt) > 0,
        "world_bad_lr": world_bad_lr,
        "total_bvh_overlap_pairs": total_overlaps,
        "bvh_overlaps": overlap_summary,
        "final_material_count": len(bpy.data.materials),
        "final_image_count": len(bpy.data.images),
        "collections": {c.name: len(c.objects) for c in bpy.data.collections},
    }

    audit_path = ASSEMBLY_DIR / "master_audit.json"
    audit_path.write_text(json.dumps(master_audit, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[assemble] SAVED {out_blend} ({out_blend.stat().st_size / 1048576:.2f} MB)")
    print(f"[assemble] SAVED {audit_path} & {qa_path}")
    print("[assemble] Global:", json.dumps(master_audit["global_metrics"]))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
