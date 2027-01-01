"""Probe all cross-part seams, overlaps, neck/wrist joins, and cull boundaries for Elena Vance."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/elena_vance_aaa")
PARTS_DIR = ROOT / "parts"

PART_SPECS = [
    ("01_head_face_ponytail", "head_face_ponytail.blend", "PART_HEAD_FACE_PONYTAIL"),
    ("02_cbrn_suit_jacket_pants", "cbrn_suit_jacket_pants.blend", "PART_CBRN_SUIT_JACKET_PANTS"),
    ("03_fingerless_gloves", "fingerless_gloves.blend", "PART_FINGERLESS_GLOVES"),
    ("04_harness_canisters", "harness_canisters.blend", "PART_HARNESS_CANISTERS"),
    ("05_belt_pouches_holster", "belt_pouches_holster.blend", "PART_BELT_POUCHES_HOLSTER"),
    ("06_kneepads_boots", "kneepads_boots.blend", "PART_KNEEPADS_BOOTS"),
]


def bvh_of(objs: list[bpy.types.Object]) -> BVHTree:
    verts, polys, off = [], [], 0
    for o in objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        ov = [mw @ v.co for v in o.data.vertices]
        verts.extend(ov)
        for p in o.data.polygons:
            polys.append(tuple(i + off for i in p.vertices))
        off += len(ov)
    return BVHTree.FromPolygons(verts, polys)


def count_ov(ga, gb):
    bb_list = [(ob, bvh_of([ob])) for ob in gb if ob.type == "MESH" and ob.data.polygons]
    tot = 0
    det = {}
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


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(PARTS_DIR / "00_base_body" / "base_body.blend"))
    scene = bpy.context.scene
    base_body = bpy.data.objects["Elena_BaseBody"]
    # Drop 00 eyes/teeth/tongue before appending 01
    for nm in ("Elena_Eyes", "Elena_Teeth", "Elena_Tongue"):
        o = bpy.data.objects.get(nm)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    cols = {}
    for folder, fname, colname in PART_SPECS:
        bp = PARTS_DIR / folder / fname
        before_mats = set(bpy.data.materials.keys())
        with bpy.data.libraries.load(str(bp), link=False) as (df, dt):
            dt.collections = [colname]
        c = dt.collections[0]
        scene.collection.children.link(c)
        cols[folder] = [o for o in c.objects if o.type == "MESH"]
        col_mats = [m for m in bpy.data.materials if m.name not in before_mats and ".00" in m.name]
        if col_mats:
            print(f"[probe] MAT COLLISION {folder}: {[m.name for m in col_mats]}")

    # Check neck & wrist seams
    head01 = bpy.data.objects["Elena_Head"]
    collar02 = bpy.data.objects["Elena_CBRN_MandarinCollar"]
    jacket02 = bpy.data.objects["Elena_CBRN_Jacket"]
    cuff_l = bpy.data.objects["Elena_CBRN_SleeveCuff_L"]
    hand_l = bpy.data.objects["Elena_Hand_Skin_L"]
    hand_r = bpy.data.objects["Elena_Hand_Skin_R"]
    glove_shell_l = bpy.data.objects["Elena_Glove_Shell_L"]
    wrist_strap_l = bpy.data.objects["Elena_Glove_WristStrap_L"]
    boot_u_l = bpy.data.objects["Elena_Boot_Upper_L"]
    pants02 = bpy.data.objects["Elena_CBRN_Pants"]
    ankle_cuff_l = bpy.data.objects["Elena_CBRN_AnkleCuff_L"]

    def z_rng(o):
        zs = [(o.matrix_world @ v.co).z for v in o.data.vertices]
        return (round(min(zs), 5), round(max(zs), 5))

    def x_rng(o):
        xs = [(o.matrix_world @ v.co).x for v in o.data.vertices]
        return (round(min(xs), 5), round(max(xs), 5))

    print("\n=== SEAM COORDINATES ===")
    print("01 Elena_Head Z:", z_rng(head01))
    print("01 Head faces with ngons:", [(p.index, len(p.vertices), round((head01.matrix_world @ p.center).z, 4)) for p in head01.data.polygons if len(p.vertices) > 4])
    print("02 MandarinCollar Z:", z_rng(collar02))
    print("02 Jacket Z:", z_rng(jacket02))
    print("02 SleeveCuff_L X:", x_rng(cuff_l))
    print("03 Hand_Skin_L X:", x_rng(hand_l), "R X:", x_rng(hand_r))
    print("03 Glove_Shell_L X:", x_rng(glove_shell_l), "WristStrap_L X:", x_rng(wrist_strap_l))
    print("02 Pants Z:", z_rng(pants02), "AnkleCuff_L Z:", z_rng(ankle_cuff_l))
    print("06 Boot_Upper_L Z:", z_rng(boot_u_l))

    # Check if 00 Elena_BaseBody neck vertices match 01 Elena_Head
    h_zs = sorted(set(round((head01.matrix_world @ v.co).z, 4) for v in head01.data.vertices if 1.42 <= (head01.matrix_world @ v.co).z <= 1.50))
    print("01 Head lowest Z rings (sample):", h_zs[:10], "count:", len(h_zs))
    b_fore_l = [(base_body.matrix_world @ v.co) for v in base_body.data.vertices if 0.45 <= (base_body.matrix_world @ v.co).x <= 0.65]
    print("00 BaseBody forearm L X range in [0.45,0.65]:", round(min(p.x for p in b_fore_l), 5), round(max(p.x for p in b_fore_l), 5), "count:", len(b_fore_l))
    h_l_min = min((hand_l.matrix_world @ v.co).x for v in hand_l.data.vertices)
    print("03 Hand_Skin_L min_x:", round(h_l_min, 5))
    # Check ring of 00 BaseBody near x=0.600..0.610
    b_wrist_xs = sorted(set(round((base_body.matrix_world @ v.co).x, 4) for v in base_body.data.vertices if 0.58 <= (base_body.matrix_world @ v.co).x <= 0.63))
    print("00 BaseBody wrist X vals:", b_wrist_xs)

    # Check 00 BaseBody material & UV range on bare forearm
    b_uv = base_body.data.uv_layers.active
    print("00 BaseBody UV layers:", [u.name for u in base_body.data.uv_layers])
    print("00 BaseBody poly mats:", {i: base_body.material_slots[i].material.name for i in range(len(base_body.material_slots))})

    # Check pairwise BVH overlaps across 01..06
    print("\n=== RAW CROSS-PART BVH OVERLAPS (01..06) ===")
    keys = [k for k, _, _ in PART_SPECS]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            tot, det = count_ov(cols[ka], cols[kb])
            if tot > 0:
                print(f"  OVERLAP {ka} x {kb}: {tot} pairs -> {det}")
            else:
                print(f"  CLEAN   {ka} x {kb}: 0")

    # Also check 00 bare forearm/neck region vs 01/02/03/06
    neck_pts = [(base_body.matrix_world @ p.center).z for p in base_body.data.polygons if 1.44 <= (base_body.matrix_world @ p.center).z <= 1.56]
    print("\n00 BaseBody neck polys [1.44..1.56]:", len(neck_pts))
    # Check min Z of 01 Elena_Head vs max Z of MandarinCollar V-notch front
    col_front_z = sorted((collar02.matrix_world @ v.co).z for v in collar02.data.vertices if (collar02.matrix_world @ v.co).y < -0.05)
    print("02 MandarinCollar front Y<-0.05 Z min/max:", round(col_front_z[0], 5), round(col_front_z[-1], 5))
    col_back_z = sorted((collar02.matrix_world @ v.co).z for v in collar02.data.vertices if (collar02.matrix_world @ v.co).y > 0.03)
    print("02 MandarinCollar back Y>0.03 Z min/max:", round(col_back_z[0], 5), round(col_back_z[-1], 5))
    # Check if 01 Elena_Head vertices at Z in [1.46..1.50] overlap 02 MandarinCollar
    ov_hc = bvh_of([head01]).overlap(bvh_of([collar02, jacket02]))
    print("01 Elena_Head x 02 (collar+jacket) raw overlap pairs:", len(ov_hc))
    if ov_hc:
        hit_zs = sorted(round((head01.matrix_world @ head01.data.polygons[ia].center).z, 4) for ia, _ in ov_hc)
        print("  hit Z range on head01:", hit_zs[0], "..", hit_zs[-1])

    # Check 00 BaseBody x 03 Hand_Skin / Glove
    b_fore_polys = [p for p in base_body.data.polygons if abs((base_body.matrix_world @ p.center).x) >= 0.44 and (base_body.matrix_world @ p.center).z > 1.35]
    print("00 BaseBody arm polys |x|>=0.44:", len(b_fore_polys))
    # Check where 03 Hand_Skin_L sits relative to BaseBody forearm
    hl_xs = sorted((hand_l.matrix_world @ v.co).x for v in hand_l.data.vertices)
    print("03 Hand_Skin_L min 5 X:", [round(x, 5) for x in hl_xs[:5]])
    ws_l_xs = sorted((wrist_strap_l.matrix_world @ v.co).x for v in wrist_strap_l.data.vertices)
    print("03 WristStrap_L min/max X:", round(ws_l_xs[0], 5), round(ws_l_xs[-1], 5))
    gl_l_xs = sorted((glove_shell_l.matrix_world @ v.co).x for v in glove_shell_l.data.vertices)
    print("03 Glove_Shell_L min/max X:", round(gl_l_xs[0], 5), round(gl_l_xs[-1], 5))

    # Check 06 Kneepad Cushion name
    print("\nKneepad Cushion objects:", [o.name for o in bpy.data.objects if "cushion" in o.name.lower()])
    # Check 05 duty belt vs 02 belt loops / waistband
    print("All objects count:", len([o for o in bpy.data.objects if o.type == "MESH"]))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
