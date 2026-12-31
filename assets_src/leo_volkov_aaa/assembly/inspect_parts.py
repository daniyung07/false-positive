"""Inspect all 7 Leo Volkov part .blend files for objects, collections, materials, shaders, UVs, vcolors, weights, and collisions."""
from __future__ import annotations

import json
import os
from pathlib import Path

import bmesh
import bpy

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/leo_volkov_aaa")
PARTS_DIR = ROOT / "parts"
OUT_JSON = ROOT / "assembly" / "_parts_inspection.json"

FILES = [
    ("00_base_body", "base_body.blend"),
    ("01_head_face_sunglasses", "head_face_sunglasses.blend"),
    ("02_turtleneck_sweater_sleeves", "turtleneck_sweater_sleeves.blend"),
    ("03_bare_hands_nails", "bare_hands_nails.blend"),
    ("04_harness_quiver_strap_armguard", "harness_quiver_strap_armguard.blend"),
    ("05_tactical_belt_cargo_pants", "tactical_belt_cargo_pants.blend"),
    ("06_combat_boots", "combat_boots.blend"),
]


def describe_mat(mat: bpy.types.Material) -> dict:
    info = {
        "name": mat.name,
        "surface_render_method": getattr(mat, "surface_render_method", None),
        "nodes": [],
        "images": [],
        "vcolors": [],
        "mappings": [],
        "bsdf": {},
        "links": [],
    }
    nt = getattr(mat, "node_tree", None)
    if not nt:
        return info
    for n in nt.nodes:
        info["nodes"].append(n.type)
        if n.type == "TEX_IMAGE":
            im = n.image
            info["images"].append({
                "node": n.name,
                "image": im.name if im else None,
                "size": list(im.size) if im else None,
                "cs": im.colorspace_settings.name if im else None,
                "packed": bool(im.packed_file) if im else False,
                "filepath": im.filepath if im else None,
            })
        elif n.type in ("VERTEX_COLOR", "ATTRIBUTE"):
            info["vcolors"].append({
                "node": n.type,
                "layer": getattr(n, "layer_name", None) or getattr(n, "attribute_name", None),
            })
        elif n.type == "MAPPING":
            info["mappings"].append({
                "scale": [round(float(x), 4) for x in n.inputs["Scale"].default_value],
                "loc": [round(float(x), 4) for x in n.inputs["Location"].default_value],
            })
        elif n.type == "BSDF_PRINCIPLED":
            for k in (
                "Base Color", "Metallic", "Roughness", "IOR", "Alpha",
                "Specular IOR Level", "Coat Weight", "Coat Roughness",
                "Sheen Weight", "Transmission Weight", "Subsurface Weight",
            ):
                if k in n.inputs:
                    inp = n.inputs[k]
                    if inp.is_linked:
                        info["bsdf"][k] = f"LINKED:{inp.links[0].from_node.type}.{inp.links[0].from_socket.name}"
                    else:
                        dv = inp.default_value
                        if hasattr(dv, "__len__"):
                            info["bsdf"][k] = [round(float(x), 4) for x in dv]
                        else:
                            info["bsdf"][k] = round(float(dv), 4)
            if "Normal" in n.inputs and n.inputs["Normal"].is_linked:
                nf = n.inputs["Normal"].links[0].from_node
                s = round(float(nf.inputs["Strength"].default_value), 4) if "Strength" in nf.inputs else None
                info["bsdf"]["Normal"] = f"LINKED:{nf.type}(str={s})"
    for lk in nt.links:
        info["links"].append(f"{lk.from_node.name}({lk.from_node.type}).{lk.from_socket.name} -> {lk.to_node.name}({lk.to_node.type}).{lk.to_socket.name}")
    return info


def main() -> None:
    report = {"parts": {}, "material_owners": {}, "object_owners": {}}
    for folder, fname in FILES:
        fpath = PARTS_DIR / folder / fname
        bpy.ops.wm.open_mainfile(filepath=str(fpath))
        pinfo = {
            "collections": {c.name: [o.name for o in c.objects] for c in bpy.data.collections},
            "armatures": [],
            "meshes": {},
            "materials": {},
        }
        for o in bpy.data.objects:
            if o.type == "ARMATURE":
                deform = [b.name for b in o.data.bones if b.use_deform]
                ctrl = [b.name for b in o.data.bones if not b.use_deform]
                pinfo["armatures"].append({
                    "name": o.name,
                    "deform_count": len(deform),
                    "ctrl_count": len(ctrl),
                    "has_headtop_end": any(b.endswith("HeadTop_End") for b in deform),
                })
            elif o.type == "MESH":
                report["object_owners"].setdefault(o.name, []).append(folder)
                bm = bmesh.new()
                bm.from_mesh(o.data)
                bm.normal_update()
                closed = bool(bm.faces and all(e.is_manifold and len(e.link_faces) == 2 for e in bm.edges))
                svol = round(bm.calc_volume(signed=True), 7) if closed else None
                neg_comps = 0
                if closed:
                    seen = set()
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
                        cvol = 0.0
                        for cf in comp:
                            vs = [v.co for v in cf.verts]
                            v0 = vs[0]
                            for k in range(1, len(vs) - 1):
                                cvol += v0.dot(vs[k].cross(vs[k + 1])) / 6.0
                        if cvol < -1e-9:
                            neg_comps += 1
                bm.free()
                mw = o.matrix_world
                pts = [mw @ v.co for v in o.data.vertices]
                bmin = [round(min(p[i] for p in pts), 5) for i in range(3)] if pts else None
                bmax = [round(max(p[i] for p in pts), 5) for i in range(3)] if pts else None
                pinfo["meshes"][o.name] = {
                    "verts": len(o.data.vertices),
                    "polys": len(o.data.polygons),
                    "hide_render": o.hide_render,
                    "scale": [round(float(x), 4) for x in o.scale],
                    "modifiers": [(m.name, m.type) for m in o.modifiers],
                    "uv_layers": [u.name for u in o.data.uv_layers],
                    "color_attrs": [(c.name, c.data_type, c.domain) for c in o.data.color_attributes],
                    "vgroup_count": len(o.vertex_groups),
                    "materials": [s.material.name if s.material else None for s in o.material_slots],
                    "closed": closed,
                    "signed_vol": svol,
                    "neg_vol_comps": neg_comps,
                    "bbox_min": bmin,
                    "bbox_max": bmax,
                }
        for mat in bpy.data.materials:
            if mat.users == 0:
                continue
            pinfo["materials"][mat.name] = describe_mat(mat)
            report["material_owners"].setdefault(mat.name, []).append(folder)
        report["parts"][folder] = pinfo

    report["material_collisions"] = {k: v for k, v in report["material_owners"].items() if len(v) > 1}
    report["object_collisions"] = {k: v for k, v in report["object_owners"].items() if len(v) > 1}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[inspect] Wrote {OUT_JSON}")
    print("[inspect] Material collisions:", report["material_collisions"])
    print("[inspect] Object collisions:", report["object_collisions"])
    for folder, pinfo in report["parts"].items():
        neg = [(m, d["neg_vol_comps"], d["signed_vol"]) for m, d in pinfo["meshes"].items() if d["neg_vol_comps"] > 0]
        print(f"  {folder}: {len(pinfo['meshes'])} meshes, {len(pinfo['materials'])} mats, neg_vol={neg}")
    os._exit(0)


if __name__ == "__main__":
    main()
