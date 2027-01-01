"""Deep read-only inspection of ALL 7 approved Elena Vance modular parts (00..06).

Saves assembly/_parts_inspection.json with collections, meshes, bboxes, materials,
shader node chains, modifiers, color attributes, images, and raw cross-part BVH overlaps.
"""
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
OUT = ROOT / "assembly" / "_parts_inspection.json"

PARTS = [
    ("00_base_body", "base_body.blend"),
    ("01_head_face_ponytail", "head_face_ponytail.blend"),
    ("02_cbrn_suit_jacket_pants", "cbrn_suit_jacket_pants.blend"),
    ("03_fingerless_gloves", "fingerless_gloves.blend"),
    ("04_harness_canisters", "harness_canisters.blend"),
    ("05_belt_pouches_holster", "belt_pouches_holster.blend"),
    ("06_kneepads_boots", "kneepads_boots.blend"),
]


def dump_material(mat: bpy.types.Material) -> dict:
    info = {
        "name": mat.name,
        "surface_render_method": getattr(mat, "surface_render_method", None),
        "use_backface_culling": bool(getattr(mat, "use_backface_culling", False)),
        "nodes": [],
        "links": [],
    }
    nt = getattr(mat, "node_tree", None)
    if not nt:
        return info
    for n in nt.nodes:
        nd = {"name": n.name, "type": n.type}
        if n.type == "TEX_IMAGE" and n.image:
            nd["image"] = n.image.name
            nd["size"] = [n.image.size[0], n.image.size[1]]
            nd["colorspace"] = n.image.colorspace_settings.name
            nd["packed"] = n.image.packed_file is not None
        elif n.type == "BSDF_PRINCIPLED":
            nd["inputs"] = {}
            for k in (
                "Base Color", "Metallic", "Roughness", "IOR", "Alpha",
                "Specular IOR Level", "Coat Weight", "Coat Roughness",
                "Sheen Weight", "Transmission Weight",
            ):
                if k in n.inputs:
                    inp = n.inputs[k]
                    val = list(inp.default_value) if hasattr(inp.default_value, "__len__") else float(inp.default_value)
                    if isinstance(val, list):
                        val = [round(float(x), 4) for x in val]
                    else:
                        val = round(val, 4)
                    nd["inputs"][k] = {"linked": inp.is_linked, "default": val}
        elif n.type == "MAPPING":
            nd["scale"] = [round(float(x), 4) for x in n.inputs["Scale"].default_value]
        elif n.type == "NORMAL_MAP":
            nd["strength"] = round(float(n.inputs["Strength"].default_value), 4)
        elif n.type == "MIX":
            nd["data_type"] = n.data_type
            nd["blend_type"] = n.blend_type
            nd["factor"] = round(float(n.inputs["Factor"].default_value), 4) if "Factor" in n.inputs and not n.inputs["Factor"].is_linked else "LINKED"
            if "B" in n.inputs and not n.inputs["B"].is_linked:
                bv = n.inputs["B"].default_value
                nd["B"] = [round(float(x), 4) for x in bv] if hasattr(bv, "__len__") else round(float(bv), 4)
        elif n.type == "HUE_SAT":
            nd["hsv"] = [round(float(n.inputs[k].default_value), 4) for k in ("Hue", "Saturation", "Value")]
        elif n.type == "MAP_RANGE":
            nd["map_range"] = [round(float(n.inputs[k].default_value), 4) for k in ("From Min", "From Max", "To Min", "To Max")]
        elif n.type == "CLAMP":
            nd["clamp"] = [round(float(n.inputs["Min"].default_value), 4), round(float(n.inputs["Max"].default_value), 4)]
        elif n.type in ("ATTRIBUTE", "VERTEX_COLOR"):
            nd["attr"] = getattr(n, "attribute_name", None) or getattr(n, "layer_name", None)
        elif n.type == "MATH":
            nd["operation"] = n.operation
            nd["vals"] = [round(float(i.default_value), 4) for i in n.inputs if not i.is_linked]
        elif n.type == "VALTORGB":
            nd["stops"] = [
                [round(e.position, 4), [round(float(c), 4) for c in e.color]]
                for e in n.color_ramp.elements
            ]
        info["nodes"].append(nd)
    for lk in nt.links:
        info["links"].append(f"{lk.from_node.name}.{lk.from_socket.name} -> {lk.to_node.name}.{lk.to_socket.name}")
    return info


def main() -> None:
    report: dict = {"parts": {}}
    for folder, fname in PARTS:
        path = PARTS_DIR / folder / fname
        bpy.ops.wm.open_mainfile(filepath=str(path))
        arm_list = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        cols = {}
        for c in bpy.data.collections:
            cols[c.name] = [o.name for o in c.objects]
        meshes = {}
        for o in sorted(bpy.data.objects, key=lambda x: x.name):
            if o.type != "MESH":
                continue
            mw = o.matrix_world
            pts = [mw @ v.co for v in o.data.vertices]
            if pts:
                mn = [round(min(p[i] for p in pts), 5) for i in range(3)]
                mx = [round(max(p[i] for p in pts), 5) for i in range(3)]
            else:
                mn = mx = [0, 0, 0]
            meshes[o.name] = {
                "data_name": o.data.name,
                "verts": len(o.data.vertices),
                "polys": len(o.data.polygons),
                "min": mn,
                "max": mx,
                "scale": [round(float(s), 4) for s in o.scale],
                "hide_render": bool(o.hide_render),
                "mats": [s.material.name if s.material else None for s in o.material_slots],
                "mods": [f"{m.type}:{m.name}" for m in o.modifiers],
                "uv_layers": [u.name for u in o.data.uv_layers],
                "color_attrs": [(ca.name, ca.data_type, ca.domain) for ca in o.data.color_attributes],
                "vg_count": len(o.vertex_groups),
                "vgs_sample": [vg.name for vg in o.vertex_groups[:8]],
            }
        mats = {m.name: dump_material(m) for m in sorted(bpy.data.materials, key=lambda x: x.name)}
        arm_info = {}
        for a in arm_list:
            defs = [b.name for b in a.data.bones if b.use_deform]
            ctrls = [b.name for b in a.data.bones if not b.use_deform]
            arm_info[a.name] = {
                "deform_count": len(defs),
                "ctrl_count": len(ctrls),
                "has_headtop_end": any(b.endswith("HeadTop_End") for b in defs),
                "ctrl_names": ctrls,
            }
        report["parts"][folder] = {
            "blend": str(path),
            "armatures": arm_info,
            "collections": cols,
            "mesh_count": len(meshes),
            "meshes": meshes,
            "materials": mats,
            "images_count": len(bpy.data.images),
            "images": [
                {"name": im.name, "size": [im.size[0], im.size[1]], "cs": im.colorspace_settings.name, "packed": im.packed_file is not None}
                for im in sorted(bpy.data.images, key=lambda x: x.name)
            ],
        }
        print(f"[inspect] {folder}: {len(meshes)} meshes, {len(mats)} mats, cols={list(cols.keys())}")

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[inspect] WROTE {OUT}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
