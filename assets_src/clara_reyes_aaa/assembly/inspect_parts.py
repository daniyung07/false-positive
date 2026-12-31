"""Inspect all 9 approved Clara .blend files (read-only) and dump assembly/parts_inspection.json."""
from __future__ import annotations

import json
import os
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/clara_reyes_aaa")
PARTS_DIR = ROOT / "parts"
ASSEMBLY_DIR = ROOT / "assembly"
ASSEMBLY_DIR.mkdir(parents=True, exist_ok=True)

PARTS = [
    ("00_base_body", "base_body.blend"),
    ("01_head_hair_neck", "head_hair_neck.blend"),
    ("02_scrubs_labcoat_arms", "scrubs_labcoat_arms.blend"),
    ("03_hands_gloves", "hands_gloves.blend"),
    ("04_respirator_harness", "respirator_harness.blend"),
    ("05_med_backpack", "med_backpack.blend"),
    ("06_tactical_pants", "tactical_pants.blend"),
    ("07_kneepads_straps", "kneepads_straps.blend"),
    ("08_combat_boots", "combat_boots.blend"),
]


def inspect_material(mat: bpy.types.Material) -> dict:
    info = {
        "name": mat.name,
        "users": mat.users,
        "surface_render_method": getattr(mat, "surface_render_method", None),
        "use_backface_culling": getattr(mat, "use_backface_culling", None),
        "nodes": [],
        "images": [],
        "has_vcolor_or_attr": False,
        "has_procedural": False,
        "has_mix_shader": False,
        "has_ao": False,
        "mapping_scales": [],
        "bsdf": None,
    }
    nt = getattr(mat, "node_tree", None)
    if not nt:
        return info
    for n in nt.nodes:
        info["nodes"].append(n.type)
        if n.type == "TEX_IMAGE" and n.image:
            info["images"].append({
                "name": n.image.name,
                "size": list(n.image.size),
                "colorspace": n.image.colorspace_settings.name,
                "packed": n.image.packed_file is not None,
                "filepath": n.image.filepath,
            })
        if n.type in ("VERTEX_COLOR", "ATTRIBUTE"):
            info["has_vcolor_or_attr"] = True
        if n.type in ("TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_MAGIC", "TEX_BRICK", "TEX_CHECKER", "TEX_GRADIENT", "BUMP"):
            info["has_procedural"] = True
        if n.type in ("MIX_SHADER", "BSDF_TRANSPARENT", "BSDF_GLASS", "BSDF_GLOSSY", "BSDF_REFRACTION"):
            info["has_mix_shader"] = True
        if n.type == "AMBIENT_OCCLUSION":
            info["has_ao"] = True
        if n.type == "MAPPING":
            sc = list(n.inputs["Scale"].default_value)
            info["mapping_scales"].append([round(x, 4) for x in sc])
        if n.type == "BSDF_PRINCIPLED":
            b = {}
            for k in ("Base Color", "Metallic", "Roughness", "Alpha", "IOR", "Specular IOR Level", "Coat Weight", "Coat Roughness", "Sheen Weight", "Transmission Weight", "Emission Strength", "Normal"):
                sock = n.inputs.get(k)
                if sock is None:
                    continue
                if sock.is_linked:
                    src = sock.links[0].from_node
                    b[k] = f"LINKED:{src.type}:{sock.links[0].from_socket.name}"
                else:
                    val = sock.default_value
                    if hasattr(val, "__len__"):
                        b[k] = [round(float(x), 4) for x in val]
                    else:
                        b[k] = round(float(val), 4)
            info["bsdf"] = b
    info["nodes"] = sorted(set(info["nodes"]))
    return info


def main() -> None:
    report = {"parts": {}, "material_collisions": {}}
    mat_owners: dict[str, list[str]] = {}

    for folder, fname in PARTS:
        bpath = PARTS_DIR / folder / fname
        bpy.ops.wm.open_mainfile(filepath=str(bpath))
        part_data = {
            "collections": {c.name: [o.name for o in c.objects] for c in bpy.data.collections},
            "armatures": [],
            "meshes": [],
            "materials": [],
        }
        for obj in bpy.data.objects:
            if obj.type == "ARMATURE":
                def_b = [b.name for b in obj.data.bones if b.use_deform]
                non_def = [b.name for b in obj.data.bones if not b.use_deform]
                part_data["armatures"].append({
                    "name": obj.name,
                    "deform_count": len(def_b),
                    "non_deform_count": len(non_def),
                    "non_deform_bones": non_def,
                    "has_headtop_end": any(b.endswith("HeadTop_End") for b in def_b),
                    "toe_l_head": [round(x, 5) for x in obj.data.bones["mixamorig:LeftToeBase"].head_local] if "mixamorig:LeftToeBase" in obj.data.bones else None,
                    "toe_r_head": [round(x, 5) for x in obj.data.bones["mixamorig:RightToeBase"].head_local] if "mixamorig:RightToeBase" in obj.data.bones else None,
                    "hips_head": [round(x, 5) for x in obj.data.bones["mixamorig:Hips"].head_local] if "mixamorig:Hips" in obj.data.bones else None,
                    "neck_head": [round(x, 5) for x in obj.data.bones["mixamorig:Neck"].head_local] if "mixamorig:Neck" in obj.data.bones else None,
                    "head_head": [round(x, 5) for x in obj.data.bones["mixamorig:Head"].head_local] if "mixamorig:Head" in obj.data.bones else None,
                    "spine2_head": [round(x, 5) for x in obj.data.bones["mixamorig:Spine2"].head_local] if "mixamorig:Spine2" in obj.data.bones else None,
                    "spine2_tail": [round(x, 5) for x in obj.data.bones["mixamorig:Spine2"].tail_local] if "mixamorig:Spine2" in obj.data.bones else None,
                    "l_knee_head": [round(x, 5) for x in obj.data.bones["mixamorig:LeftLeg"].head_local] if "mixamorig:LeftLeg" in obj.data.bones else None,
                    "l_ankle_head": [round(x, 5) for x in obj.data.bones["mixamorig:LeftFoot"].head_local] if "mixamorig:LeftFoot" in obj.data.bones else None,
                    "l_hand_head": [round(x, 5) for x in obj.data.bones["mixamorig:LeftHand"].head_local] if "mixamorig:LeftHand" in obj.data.bones else None,
                })
            elif obj.type == "MESH":
                mw = obj.matrix_world
                pts = [mw @ v.co for v in obj.data.vertices]
                if pts:
                    xs = [p.x for p in pts]
                    ys = [p.y for p in pts]
                    zs = [p.z for p in pts]
                    bbox = {
                        "x": [round(min(xs), 4), round(max(xs), 4)],
                        "y": [round(min(ys), 4), round(max(ys), 4)],
                        "z": [round(min(zs), 4), round(max(zs), 4)],
                    }
                else:
                    bbox = None
                # Closed shell signed volume check
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bm.normal_update()
                closed = bool(bm.faces) and all(e.is_manifold and len(e.link_faces) == 2 for e in bm.edges)
                signed_vol = round(bm.calc_volume(signed=True), 7) if closed else None
                bm.free()

                mats = [s.material.name if s.material else None for s in obj.material_slots]
                part_data["meshes"].append({
                    "name": obj.name,
                    "collections": [c.name for c in obj.users_collection],
                    "hide_render": obj.hide_render,
                    "verts": len(obj.data.vertices),
                    "polys": len(obj.data.polygons),
                    "scale": [round(x, 4) for x in obj.scale],
                    "bbox": bbox,
                    "closed": closed,
                    "signed_vol": signed_vol,
                    "materials": mats,
                    "uv_layers": [u.name for u in obj.data.uv_layers],
                    "color_attrs": [(ca.name, ca.data_type, ca.domain) for ca in obj.data.color_attributes],
                    "modifiers": [(m.name, m.type) for m in obj.modifiers],
                    "vgroups_count": len(obj.vertex_groups),
                })

        for mat in bpy.data.materials:
            if mat.users == 0:
                continue
            minfo = inspect_material(mat)
            part_data["materials"].append(minfo)
            mat_owners.setdefault(mat.name, []).append(folder)

        report["parts"][folder] = part_data
        print(f"[inspect] {folder}: {len(part_data['meshes'])} meshes, {len(part_data['materials'])} materials, cols={list(part_data['collections'].keys())}")

    for mname, owners in mat_owners.items():
        if len(owners) > 1:
            report["material_collisions"][mname] = owners

    out_path = ASSEMBLY_DIR / "parts_inspection.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[inspect] Collisions: {json.dumps(report['material_collisions'])}")
    print(f"[inspect] Wrote {out_path}")
    os._exit(0)


if __name__ == "__main__":
    main()
