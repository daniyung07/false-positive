"""Probe exact rest-pose cross-part seam clearances and detailed node graphs for Clara Wave 3 assembly."""
from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/clara_reyes_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"

PART_SPECS = [
    ("01_head_hair_neck", "head_hair_neck.blend", "PART_HEAD_HAIR_NECK"),
    ("02_scrubs_labcoat_arms", "scrubs_labcoat_arms.blend", "PART_SCRUBS_LABCOAT_ARMS"),
    ("03_hands_gloves", "hands_gloves.blend", "PART_HANDS_GLOVES"),
    ("04_respirator_harness", "respirator_harness.blend", "PART_RESPIRATOR_HARNESS"),
    ("05_med_backpack", "med_backpack.blend", "PART_MED_BACKPACK"),
    ("06_tactical_pants", "tactical_pants.blend", "PART_TACTICAL_PANTS"),
    ("07_kneepads_straps", "kneepads_straps.blend", "PART_KNEEPADS_STRAPS"),
    ("08_combat_boots", "combat_boots.blend", "PART_COMBAT_BOOTS"),
]


def bvh_from_objects(objs):
    verts, polys, off = [], [], 0
    for o in objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mw = o.matrix_world
        verts.extend([mw @ v.co for v in o.data.vertices])
        for p in o.data.polygons:
            polys.append(tuple(i + off for i in p.vertices))
        off += len(o.data.vertices)
    return BVHTree.FromPolygons(verts, polys)


def signed_clr(pt: Vector, bvh: BVHTree):
    loc, nrm, _idx, dist = bvh.find_nearest(pt)
    if loc is None:
        return 999.0, pt, Vector((0, 0, 1))
    sgn = 1.0 if (nrm.length > 1e-8 and (pt - loc).dot(nrm) >= 0.0) else -1.0
    return sgn * dist, loc, nrm


def audit_pair(src_objs, dst_bvh, label: str, z_filter=None):
    neg = 0
    min_mm = 999.0
    worst_obj = None
    worst_pt = None
    per_obj = {}
    for o in src_objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        o_neg = 0
        o_min = 999.0
        for v in o.data.vertices:
            p = mw @ v.co
            if z_filter and not (z_filter[0] <= p.z <= z_filter[1]):
                continue
            sd, _, _ = signed_clr(p, dst_bvh)
            mm = sd * 1000.0
            if mm < 0.0:
                o_neg += 1
                neg += 1
            if mm < o_min:
                o_min = mm
            if mm < min_mm:
                min_mm = mm
                worst_obj = o.name
                worst_pt = [round(p.x, 4), round(p.y, 4), round(p.z, 4)]
        if o_neg > 0 or o_min < 2.0:
            per_obj[o.name] = {"min_mm": round(o_min, 2), "neg_verts": o_neg}
    return {
        "label": label,
        "min_mm": round(min_mm, 2),
        "neg_verts": neg,
        "worst_obj": worst_obj,
        "worst_pt": worst_pt,
        "flagged_objs": per_obj,
    }


def dump_node_tree(mat):
    nt = getattr(mat, "node_tree", None)
    if not nt:
        return None
    nodes = []
    for n in nt.nodes:
        nd = {"name": n.name, "type": n.type}
        if n.type == "TEX_IMAGE" and n.image:
            nd["image"] = n.image.name
            nd["cs"] = n.image.colorspace_settings.name
        if n.type == "ATTRIBUTE":
            nd["attribute_name"] = n.attribute_name
        if n.type == "VERTEX_COLOR":
            nd["layer_name"] = n.layer_name
        if n.type == "MIX":
            nd["data_type"] = n.data_type
            nd["blend_type"] = n.blend_type
        if n.type == "MAP_RANGE":
            nd["vals"] = [round(float(n.inputs[k].default_value), 4) for k in ("From Min", "From Max", "To Min", "To Max")]
        if n.type == "HUE_SAT":
            nd["hsv"] = [round(float(n.inputs[k].default_value), 4) for k in ("Hue", "Saturation", "Value")]
        nodes.append(nd)
    links = [f"{l.from_node.name}.{l.from_socket.name} -> {l.to_node.name}.{l.to_socket.name}" for l in nt.links]
    return {"nodes": nodes, "links": links}


def main():
    bpy.ops.wm.open_mainfile(filepath=str(PARTS_DIR / "00_base_body" / "base_body.blend"))
    for drop in ("Clara_Eyes", "Clara_Teeth", "Clara_Tongue"):
        o = bpy.data.objects.get(drop)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    cols = {}
    for folder, fname, col_name in PART_SPECS:
        with bpy.data.libraries.load(str(PARTS_DIR / folder / fname), link=False) as (df, dt):
            dt.collections = [col_name]
        c = dt.collections[0]
        bpy.context.scene.collection.children.link(c)
        cols[folder] = c
    bpy.context.view_layer.update()

    def meshes(k):
        return [o for o in cols[k].objects if o.type == "MESH"]

    # Check key BVH interfaces BEFORE any Wave 3 solver!
    coat_objs = [o for o in meshes("02_scrubs_labcoat_arms") if o.name.startswith("LabCoat_")]
    scrubs_objs = [o for o in meshes("02_scrubs_labcoat_arms") if o.name.startswith("Scrubs_")]
    coat_and_scrubs = coat_objs + scrubs_objs
    harness_objs = [o for o in meshes("04_respirator_harness") if not o.name.startswith("Resp_")]
    resp_objs = [o for o in meshes("04_respirator_harness") if o.name.startswith("Resp_")]
    bp_objs = meshes("05_med_backpack")
    pants_objs = meshes("06_tactical_pants")
    pants_main = [bpy.data.objects["Pants_MainShell"]]
    knee_objs = meshes("07_kneepads_straps")
    boot_objs = meshes("08_combat_boots")
    head_mesh = [bpy.data.objects["Clara_HeadHairNeck"]]

    seams = {}
    seams["04_harness_vs_02_coat_body"] = audit_pair(harness_objs, bvh_from_objects([bpy.data.objects["LabCoat_Body"]]), "04_harness vs LabCoat_Body")
    seams["04_harness_vs_02_coat_all"] = audit_pair(harness_objs, bvh_from_objects(coat_objs), "04_harness vs all LabCoat_*")
    seams["04_harness_vs_02_scrubs"] = audit_pair(harness_objs, bvh_from_objects(scrubs_objs), "04_harness vs Scrubs_*")
    seams["04_resp_vs_01_head_neck"] = audit_pair(resp_objs, bvh_from_objects(head_mesh), "04_resp vs HeadHairNeck")
    seams["04_resp_vs_02_coat_scrubs"] = audit_pair(resp_objs, bvh_from_objects(coat_and_scrubs), "04_resp vs Coat+Scrubs")
    seams["05_bp_vs_02_coat_all"] = audit_pair(bp_objs, bvh_from_objects(coat_objs), "05_backpack vs all LabCoat_*")
    seams["05_bp_straps_vs_04_harness"] = audit_pair(
        [o for o in bp_objs if "Strap" in o.name or "Shoulder" in o.name],
        bvh_from_objects([o for o in harness_objs if "Harness_" in o.name]),
        "05_bp_straps vs 04_harness_body",
    )
    seams["02_coat_vs_06_pants"] = audit_pair(coat_objs, bvh_from_objects(pants_objs), "02_coat vs 06_pants", z_filter=(0.55, 0.96))
    seams["02_coat_vs_07_kneepads"] = audit_pair(coat_objs, bvh_from_objects(knee_objs), "02_coat vs 07_kneepads", z_filter=(0.50, 0.65))
    seams["06_pants_vs_08_boots_cuff"] = audit_pair(pants_main, bvh_from_objects([o for o in boot_objs if "AnkleCollar" in o.name or "Tongue" in o.name or "Upper_Main" in o.name]), "06_pants vs 08_boots", z_filter=(0.18, 0.25))
    seams["07_kneepads_vs_06_pants"] = audit_pair(knee_objs, bvh_from_objects(pants_main), "07_kneepads vs Pants_MainShell")
    seams["01_head_vs_02_scrubs_collar"] = audit_pair(head_mesh, bvh_from_objects(scrubs_objs), "01_head vs 02_scrubs", z_filter=(1.34, 1.46))

    # Check Watch vs Glove cuff gap
    watch_objs = [o for o in meshes("02_scrubs_labcoat_arms") if o.name.startswith("Watch_")]
    glove_l = [o for o in meshes("03_hands_gloves") if o.name.endswith("_L")]
    watch_max_x = max((o.matrix_world @ v.co).x for o in watch_objs for v in o.data.vertices)
    glove_l_min_x = min((o.matrix_world @ v.co).x for o in glove_l for v in o.data.vertices)
    fa_l = bpy.data.objects["Forearm_Bare_L"]
    fa_l_max_x = max((fa_l.matrix_world @ v.co).x for v in fa_l.data.vertices)
    hand_l = bpy.data.objects["Clara_Hand_Skin_L"]
    hand_l_min_x = min((hand_l.matrix_world @ v.co).x for v in hand_l.data.vertices)
    seams["02_watch_vs_03_glove"] = {
        "watch_max_x": round(watch_max_x, 5),
        "glove_l_min_x": round(glove_l_min_x, 5),
        "watch_to_glove_gap_mm": round((glove_l_min_x - watch_max_x) * 1000.0, 2),
        "forearm_l_max_x": round(fa_l_max_x, 5),
        "hand_skin_l_min_x": round(hand_l_min_x, 5),
        "forearm_overlap_into_glove_mm": round((fa_l_max_x - glove_l_min_x) * 1000.0, 2),
    }

    # Check LabCoat_Body vs Scrubs_Torso & Coat vertices inside Harness region
    coat_body = bpy.data.objects["LabCoat_Body"]
    harness_panel_bvh = bvh_from_objects([o for o in harness_objs if any(k in o.name for k in ("Harness_Panel", "Harness_FrontStraps", "Harness_BackStraps", "Harness_BackYoke", "Harness_ShoulderPad", "Harness_Bind", "Harness_Molle", "Harness_Fastex"))])
    seams["02_coat_body_vs_04_harness_panels"] = audit_pair([coat_body], harness_panel_bvh, "LabCoat_Body vs Harness_Panels/Straps")

    # Dump key shader node graphs for bake planning
    key_mats = [
        "Mat_Pants_Ripstop_OliveCharcoal",
        "Mat_Clara_GloveShell",
        "Mat_Clara_HandSkin",
        "Mat_Knee_Shell",
        "Mat_Knee_Strap",
        "Mat_BP_ReagentBottle_Clear",
        "Mat_BP_Cordura_OliveDark",
        "Mat_Clara_HairCards",
        "Mat_Clara_Eyebrows",
        "Mat_Clara_Eyelashes",
        "Mat_Clara_EyeCornea",
        "Mat_Clara_VialGlass",
        "Mat_Boot_Suede",
        "Mat_Boot_Metal",
        "Mat_Clara_CorduraBinding",
        "Mat_Clara_Button_Matte",
    ]
    shaders = {}
    for km in key_mats:
        m = bpy.data.materials.get(km)
        if m:
            shaders[km] = dump_node_tree(m)

    # Also check Blender 5.3.1 glTF export operator properties
    gltf_props = sorted([p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties])

    out = {"seams_raw": seams, "key_shaders": shaders, "gltf_export_props": gltf_props}
    out_path = ASSEMBLY_DIR / "probe_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[probe] Wrote {out_path}")
    for k, v in seams.items():
        if isinstance(v, dict) and "min_mm" in v:
            print(f"  {k:36s} min={v['min_mm']:7.2f}mm neg={v['neg_verts']:5d} worst={v['worst_obj']}@{v['worst_pt']}")
        else:
            print(f"  {k:36s} {v}")
    os._exit(0)


if __name__ == "__main__":
    main()
