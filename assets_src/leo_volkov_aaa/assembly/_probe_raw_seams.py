"""Probe raw cross-part BVH overlaps and seam clearances across Leo parts 01..06 before writing assemble_leo_volkov.py."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/leo_volkov_aaa")
PARTS_DIR = ROOT / "parts"

SPECS = [
    ("01", "01_head_face_sunglasses", "head_face_sunglasses.blend", "PART_HEAD_FACE_SUNGLASSES"),
    ("02", "02_turtleneck_sweater_sleeves", "turtleneck_sweater_sleeves.blend", "PART_TURTLENECK_SWEATER"),
    ("03", "03_bare_hands_nails", "bare_hands_nails.blend", "PART_BARE_HANDS_NAILS"),
    ("04", "04_harness_quiver_strap_armguard", "harness_quiver_strap_armguard.blend", "PART_HARNESS_QUIVER_ARMGUARD"),
    ("05", "05_tactical_belt_cargo_pants", "tactical_belt_cargo_pants.blend", "PART_BELT_CARGO_PANTS"),
    ("06", "06_combat_boots", "combat_boots.blend", "PART_COMBAT_BOOTS"),
]


def bvh_of(objs):
    vs, ps, off = [], [], 0
    for o in objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        ov = [mw @ v.co for v in o.data.vertices]
        vs.extend(ov)
        for p in o.data.polygons:
            ps.append(tuple(i + off for i in p.vertices))
        off += len(ov)
    return BVHTree.FromPolygons(vs, ps)


def overlaps(ga, gb):
    tot = 0
    det = {}
    bb_list = [(o, bvh_of([o])) for o in gb if o.type == "MESH" and o.data.polygons]
    for oa in ga:
        if oa.type != "MESH" or not oa.data.polygons:
            continue
        ba = bvh_of([oa])
        for ob, bb in bb_list:
            ov = ba.overlap(bb)
            if ov:
                tot += len(ov)
                det[f"{oa.name} x {ob.name}"] = len(ov)
    return tot, det


def main():
    bpy.ops.wm.open_mainfile(filepath=str(PARTS_DIR / "00_base_body" / "base_body.blend"))
    for nm in ("Leo_Eyes", "Leo_Teeth", "Leo_Tongue"):
        o = bpy.data.objects.get(nm)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    cols = {}
    for k, folder, fname, cname in SPECS:
        with bpy.data.libraries.load(str(PARTS_DIR / folder / fname), link=False) as (df, dt):
            dt.collections = [cname]
        c = dt.collections[0]
        bpy.context.scene.collection.children.link(c)
        cols[k] = [o for o in c.objects if o.type == "MESH"]

    pairs = [
        ("01_vs_02", cols["01"], cols["02"]),
        ("02_vs_03", cols["02"], cols["03"]),
        ("04_vs_02", cols["04"], cols["02"]),
        ("04_vs_01", cols["04"], cols["01"]),
        ("04_vs_03", cols["04"], cols["03"]),
        ("04_vs_05", cols["04"], cols["05"]),
        ("05_vs_02", cols["05"], cols["02"]),
        ("05_vs_06", cols["05"], cols["06"]),
    ]
    for label, ga, gb in pairs:
        tot, det = overlaps(ga, gb)
        print(f"[RAW] {label}: total={tot} det={det}")

    # Check 01 Leo_HeadFaceNeck vs 02 collar Z and radial distance
    head = bpy.data.objects["Leo_HeadFaceNeck"]
    collar = bpy.data.objects["Sweater_Turtleneck_Collar"]
    sweat = bpy.data.objects["Sweater_Body_Sleeves"]
    hmw = head.matrix_world
    hpts = [hmw @ v.co for v in head.data.vertices]
    cpts = [collar.matrix_world @ v.co for v in collar.data.vertices]
    print(f"[INFO] Head Z: {min(p.z for p in hpts):.5f}..{max(p.z for p in hpts):.5f}")
    print(f"[INFO] Collar Z: {min(p.z for p in cpts):.5f}..{max(p.z for p in cpts):.5f}")
    # Inspect Head weights near neck
    gn = {vg.index: vg.name for vg in head.vertex_groups}
    neck_bones = set()
    for v in head.data.vertices:
        p = hmw @ v.co
        if p.z < 1.60:
            for g in v.groups:
                if g.weight > 0.01:
                    neck_bones.add(gn[g.group])
    print(f"[INFO] Head bones below Z=1.60: {sorted(neck_bones)}")

    # Check 03 wrist vs 02 wrist cuff
    hand_l = bpy.data.objects["Leo_Hand_L"]
    cuff_l = bpy.data.objects["Sweater_WristCuff_L"]
    hl_pts = [hand_l.matrix_world @ v.co for v in hand_l.data.vertices]
    cl_pts = [cuff_l.matrix_world @ v.co for v in cuff_l.data.vertices]
    print(f"[INFO] Hand_L X: {min(p.x for p in hl_pts):.5f}..{max(p.x for p in hl_pts):.5f}")
    print(f"[INFO] Cuff_L X: {min(p.x for p in cl_pts):.5f}..{max(p.x for p in cl_pts):.5f}")

    # Check 04 arrows vs 01 head Euclidean distance
    arr = bpy.data.objects["Quiver_Arrows_7x"]
    h_bvh = bvh_of(cols["01"])
    min_arr_h = min(h_bvh.find_nearest(arr.matrix_world @ v.co)[3] for v in arr.data.vertices)
    print(f"[INFO] Quiver_Arrows_7x min dist to 01_head: {min_arr_h*1000:.2f} mm")

    # Check 04 armguard vs 03 hand_L Euclidean distance
    ag_objs = [o for o in cols["04"] if "Armguard" in o.name]
    hl_bvh = bvh_of([hand_l])
    min_ag_h = min(hl_bvh.find_nearest(o.matrix_world @ v.co)[3] for o in ag_objs for v in o.data.vertices)
    print(f"[INFO] Armguard_Left min dist to Hand_L: {min_ag_h*1000:.2f} mm")

    # Check 04 quiver/harness vs 05 pants/belt Euclidean distance
    p05_bvh = bvh_of(cols["05"])
    for o in cols["04"]:
        if "Armguard" in o.name:
            continue
        md = min(p05_bvh.find_nearest(o.matrix_world @ v.co)[3] for v in o.data.vertices)
        if md < 0.05:
            print(f"[INFO] 04 {o.name} min dist to 05_pants_belt: {md*1000:.2f} mm")

    # Check LEO_RIG bone coordinates for Deep Crouch / ToeBase calibration
    arm = bpy.data.objects["LEO_RIG"]
    for bnm in ("mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head", "mixamorig:HeadTop_End"):
        b = arm.data.bones.get(bnm)
        if b:
            print(f"[BONE] {bnm}: head={[round(x,4) for x in b.head_local]} tail={[round(x,4) for x in b.tail_local]}")

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
