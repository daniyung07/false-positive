"""Read-only inventory of all 10 approved Marcus Zero AAA part .blend files."""
import json
from pathlib import Path
import bpy
from mathutils import Vector

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa")
PARTS = [
    ("00_base_body", "base_body.blend"),
    ("01_head_face_neck", "head_face_neck.blend"),
    ("02_helmet_goggles_comms", "helmet_goggles_comms.blend"),
    ("03_combat_shirt_arms", "combat_shirt_arms.blend"),
    ("04_hands_gloves", "hands_gloves.blend"),
    ("05_plate_carrier_vest", "plate_carrier_vest.blend"),
    ("06_belt_holster_pouches", "belt_holster_pouches.blend"),
    ("07_combat_pants_legs", "combat_pants_legs.blend"),
    ("08_kneepads_straps", "kneepads_straps.blend"),
    ("09_combat_boots", "combat_boots.blend"),
]


def mat_summary(mat):
    if mat is None:
        return None
    info = {
        "name": mat.name,
        "use_nodes": bool(mat.use_nodes),
        "images": [],
        "procedural_nodes": [],
        "vcolor_attrs": [],
        "ao_nodes": 0,
        "roughness_val": None,
        "sheen_val": None,
        "coat_roughness_val": None,
        "transmission_val": None,
        "alpha_val": None,
        "metallic_val": None,
        "base_color_linked": False,
        "roughness_linked": False,
        "normal_linked": False,
        "metallic_linked": False,
        "alpha_linked": False,
    }
    nt = mat.node_tree
    if nt is None:
        return info
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        for k, key in [
            ("Roughness", "roughness_val"),
            ("Sheen Weight", "sheen_val"),
            ("Coat Roughness", "coat_roughness_val"),
            ("Transmission Weight", "transmission_val"),
            ("Alpha", "alpha_val"),
            ("Metallic", "metallic_val"),
        ]:
            if k in bsdf.inputs:
                info[key] = round(float(bsdf.inputs[k].default_value), 4)
        for k, key in [
            ("Base Color", "base_color_linked"),
            ("Roughness", "roughness_linked"),
            ("Normal", "normal_linked"),
            ("Metallic", "metallic_linked"),
            ("Alpha", "alpha_linked"),
        ]:
            if k in bsdf.inputs:
                info[key] = bool(bsdf.inputs[k].is_linked)
        if "Base Color" in bsdf.inputs and not bsdf.inputs["Base Color"].is_linked:
            info["base_color_rgba"] = [round(float(x), 4) for x in bsdf.inputs["Base Color"].default_value]

    proc_types = {
        "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_CHECKER",
        "TEX_BRICK", "TEX_GRADIENT", "TEX_MAGIC", "TEX_WHITE_NOISE", "TEX_GABOR",
        "BUMP", "AMBIENT_OCCLUSION", "ATTRIBUTE", "VERTEX_COLOR", "NEW_GEOMETRY",
        "MIX", "VALTORGB", "MAP_RANGE", "MATH",
    }
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image:
            img = n.image
            info["images"].append({
                "name": img.name,
                "size": list(img.size),
                "colorspace": img.colorspace_settings.name,
                "packed": img.packed_file is not None,
                "filepath": img.filepath,
                "node_label": n.label or n.name,
            })
        elif n.type == "AMBIENT_OCCLUSION":
            info["ao_nodes"] += 1
            info["procedural_nodes"].append(n.type)
        elif n.type in {"ATTRIBUTE", "VERTEX_COLOR"}:
            attr_name = getattr(n, "attribute_name", getattr(n, "layer_name", ""))
            info["vcolor_attrs"].append(f"{n.type}:{attr_name}")
        elif n.type in proc_types:
            info["procedural_nodes"].append(n.type)
    info["procedural_nodes"] = sorted(set(info["procedural_nodes"]))
    return info


out = {}
for folder, fname in PARTS:
    p = ROOT / "parts" / folder / fname
    bpy.ops.wm.open_mainfile(filepath=str(p))
    col_info = {}
    for col in bpy.data.collections:
        col_info[col.name] = [o.name for o in col.objects]
    objs = []
    for o in bpy.data.objects:
        if o.type != "MESH" and o.type != "ARMATURE":
            objs.append({"name": o.name, "type": o.type, "hide_render": o.hide_render})
            continue
        if o.type == "ARMATURE":
            def_bones = [b.name for b in o.data.bones if b.use_deform]
            ctrl_bones = [b.name for b in o.data.bones if not b.use_deform]
            objs.append({
                "name": o.name, "type": "ARMATURE",
                "deform_count": len(def_bones), "ctrl_count": len(ctrl_bones),
                "ctrl_names": ctrl_bones,
            })
            continue
        me = o.data
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        mn = [round(min(v[i] for v in bb), 5) for i in range(3)]
        mx = [round(max(v[i] for v in bb), 5) for i in range(3)]
        objs.append({
            "name": o.name,
            "type": "MESH",
            "cols": [c.name for c in o.users_collection],
            "hide_render": bool(o.hide_render),
            "verts": len(me.vertices),
            "polys": len(me.polygons),
            "uvs": [u.name for u in me.uv_layers],
            "color_attrs": [a.name for a in me.color_attributes],
            "vgroups": len(o.vertex_groups),
            "mods": [f"{m.type}:{m.name}" for m in o.modifiers],
            "parent": o.parent.name if o.parent else None,
            "mats": [s.material.name if s.material else None for s in o.material_slots],
            "bbox_min": mn,
            "bbox_max": mx,
            "scale": [round(float(x), 4) for x in o.scale],
        })
    mats = [mat_summary(m) for m in bpy.data.materials]
    out[folder] = {
        "blend": str(p),
        "collections": col_info,
        "objects": objs,
        "materials": mats,
    }

dst = ROOT / "assembly" / "parts_inventory.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"Wrote {dst} ({dst.stat().st_size} bytes)")
for folder, data in out.items():
    meshes = [o for o in data["objects"] if o["type"] == "MESH"]
    tv = sum(o["verts"] for o in meshes)
    tp = sum(o["polys"] for o in meshes)
    arms = [o["name"] for o in data["objects"] if o["type"] == "ARMATURE"]
    print(f"  {folder:26s} meshes={len(meshes):3d} verts={tv:7d} polys={tp:7d} mats={len(data['materials']):2d} arms={arms}")
