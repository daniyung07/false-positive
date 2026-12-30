"""Inspect exact node setups for procedural/vcolor/transparent materials + key seam overlaps."""
import json
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa/parts")

# 1. Dump key materials from 01, 02, 03, 04, 05, 06, 07, 08, 09
mat_dump = {}
for folder, fname in [
    ("01_head_face_neck", "head_face_neck.blend"),
    ("02_helmet_goggles_comms", "helmet_goggles_comms.blend"),
    ("03_combat_shirt_arms", "combat_shirt_arms.blend"),
    ("04_hands_gloves", "hands_gloves.blend"),
    ("05_plate_carrier_vest", "plate_carrier_vest.blend"),
    ("06_belt_holster_pouches", "belt_holster_pouches.blend"),
    ("07_combat_pants_legs", "combat_pants_legs.blend"),
    ("08_kneepads_straps", "kneepads_straps.blend"),
    ("09_combat_boots", "combat_boots.blend"),
]:
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / folder / fname))
    part_mats = {}
    for m in bpy.data.materials:
        nt = m.node_tree
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        nodes_brief = []
        for n in nt.nodes:
            if n.type in ("TEX_IMAGE", "AMBIENT_OCCLUSION", "ATTRIBUTE", "VERTEX_COLOR", "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "BUMP", "NORMAL_MAP"):
                extra = ""
                if n.type == "TEX_IMAGE" and n.image:
                    extra = f"{n.image.name}"
                elif n.type == "ATTRIBUTE":
                    extra = n.attribute_name
                nodes_brief.append(f"{n.type}({extra})")
        inputs_info = {}
        for k in ("Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Normal", "Sheen Weight", "Coat Weight", "Coat Roughness", "Transmission Weight", "Subsurface Weight"):
            if k in bsdf.inputs:
                inp = bsdf.inputs[k]
                if inp.is_linked:
                    src = inp.links[0].from_node
                    inputs_info[k] = f"LINK:{src.type}:{inp.links[0].from_socket.name}"
                elif k == "Base Color":
                    inputs_info[k] = [round(float(x), 4) for x in inp.default_value]
                elif k != "Normal":
                    inputs_info[k] = round(float(inp.default_value), 4)
        # Check blend method / shadow / surface_render_method in Blender 5.3
        part_mats[m.name] = {
            "nodes": nodes_brief,
            "inputs": inputs_info,
            "blend": getattr(m, "surface_render_method", None),
        }
    mat_dump[folder] = part_mats

out_p = ROOT.parent / "assembly" / "mat_details.json"
out_p.write_text(json.dumps(mat_dump, indent=2), encoding="utf-8")

# Print concise summary of non-trivial materials
for folder, mats in mat_dump.items():
    print(f"\n=== {folder} ===")
    for mn, info in mats.items():
        inp = info["inputs"]
        print(f"  {mn:30s} BC={inp.get('Base Color')} M={inp.get('Metallic')} R={inp.get('Roughness')} N={inp.get('Normal','-')[:18]} A={inp.get('Alpha')} T={inp.get('Transmission Weight')} Sh={inp.get('Sheen Weight')} CR={inp.get('Coat Roughness')}")
