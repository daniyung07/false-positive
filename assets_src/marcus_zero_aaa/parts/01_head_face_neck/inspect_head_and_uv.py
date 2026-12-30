"""Read-only inspection of base_body.blend head/neck/eyes/teeth/tongue + UV stats."""
import json
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector

BASE_BLEND = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa/parts/00_base_body/base_body.blend")
OUT_JSON = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa/parts/01_head_face_neck/_inspect.json")

bpy.ops.wm.open_mainfile(filepath=str(BASE_BLEND))

info = {"objects": {}, "bones_head_neck": {}}

arm = bpy.data.objects.get("MARCUS_RIG") or next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if arm:
    for bname in ("mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head", "mixamorig:HeadTop_End",
                  "mixamorig:LeftShoulder", "mixamorig:RightShoulder"):
        b = arm.data.bones.get(bname)
        if b:
            info["bones_head_neck"][bname] = {
                "head": [round(c, 5) for c in (arm.matrix_world @ b.head_local)],
                "tail": [round(c, 5) for c in (arm.matrix_world @ b.tail_local)],
            }

for name in ("Marcus_BaseBody", "Marcus_Eyes", "Marcus_Teeth", "Marcus_Tongue"):
    o = bpy.data.objects.get(name)
    if not o:
        continue
    mw = o.matrix_world
    verts = [mw @ v.co for v in o.data.vertices]
    mn = [round(min(v[i] for v in verts), 5) for i in range(3)]
    mx = [round(max(v[i] for v in verts), 5) for i in range(3)]
    mats = []
    for s in o.material_slots:
        m = s.material
        if m:
            nt_info = {}
            if m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        nt_info["roughness"] = round(float(n.inputs["Roughness"].default_value), 4)
                        nt_info["coat_roughness"] = round(float(n.inputs["Coat Roughness"].default_value), 4)
                        nt_info["coat_weight"] = round(float(n.inputs["Coat Weight"].default_value), 4)
                        nt_info["alpha_linked"] = n.inputs["Alpha"].is_linked
                    elif n.type == "TEX_IMAGE" and n.image:
                        nt_info.setdefault("images", []).append({"name": n.image.name, "size": list(n.image.size), "packed": bool(n.image.packed_file)})
            mats.append({"name": m.name, "bsdf": nt_info})
    entry = {
        "verts": len(o.data.vertices),
        "polys": len(o.data.polygons),
        "uv_layers": [u.name for u in o.data.uv_layers],
        "vgroups_count": len(o.vertex_groups),
        "modifiers": [(m.name, m.type) for m in o.modifiers],
        "bbox_min": mn,
        "bbox_max": mx,
        "materials": mats,
    }
    info["objects"][name] = entry

# Detailed facial slice measurements on Marcus_BaseBody
body = bpy.data.objects["Marcus_BaseBody"]
mw = body.matrix_world
vs = [mw @ v.co for v in body.data.vertices]
head_vs = [(i, v) for i, v in enumerate(vs) if v.z >= 1.48]

# Slices every 2 cm from 1.50 to 1.85
slices = {}
for z_cm in range(150, 186, 2):
    z0 = z_cm / 100.0
    band = [v for _, v in head_vs if abs(v.z - z0) <= 0.011 and abs(v.x) < 0.16]
    if band:
        slices[f"{z0:.2f}"] = {
            "count": len(band),
            "x_min": round(min(v.x for v in band), 4),
            "x_max": round(max(v.x for v in band), 4),
            "y_front": round(min(v.y for v in band), 4),
            "y_back": round(max(v.y for v in band), 4),
        }
info["head_slices_m"] = slices

# Key feature guesses (front = -Y)
mid_face = [v for _, v in head_vs if abs(v.x) < 0.012 and v.y < -0.05]
mid_sorted_z = sorted([(round(v.z, 4), round(v.y, 4), round(v.x, 4)) for v in mid_face])
info["midline_profile_pts"] = mid_sorted_z

# Eye & Ear inspection
eyes = bpy.data.objects["Marcus_Eyes"]
emw = eyes.matrix_world
evs = [emw @ v.co for v in eyes.data.vertices]
l_eye = [v for v in evs if v.x > 0]
r_eye = [v for v in evs if v.x < 0]
def eye_stats(pts):
    if not pts:
        return {}
    return {
        "n": len(pts),
        "min": [round(min(v[i] for v in pts), 5) for i in range(3)],
        "max": [round(max(v[i] for v in pts), 5) for i in range(3)],
        "center": [round(sum(v[i] for v in pts)/len(pts), 5) for i in range(3)],
    }
info["eyes_LR"] = {"L": eye_stats(l_eye), "R": eye_stats(r_eye)}

# Check UV bounds of head/neck faces (z >= 1.49, |x| < 0.145)
uv_layer = body.data.uv_layers.active.data
uvs_head = []
for p in body.data.polygons:
    cz = sum((mw @ body.data.vertices[vi].co).z for vi in p.vertices) / len(p.vertices)
    cx = sum((mw @ body.data.vertices[vi].co).x for vi in p.vertices) / len(p.vertices)
    if cz >= 1.50 and abs(cx) < 0.165:
        for li in p.loop_indices:
            uv = uv_layer[li].uv
            uvs_head.append((uv.x, uv.y))
if uvs_head:
    us = [u for u, v in uvs_head]
    vs_uv = [v for u, v in uvs_head]
    info["head_uv_bounds"] = {
        "u_min": round(min(us), 4),
        "u_max": round(max(us), 4),
        "v_min": round(min(vs_uv), 4),
        "v_max": round(max(vs_uv), 4),
        "n_loops": len(uvs_head),
    }

# Check connected components in Marcus_Eyes to see eyeball vs cornea shells
import bmesh
bm = bmesh.new()
bm.from_mesh(eyes.data)
bm.verts.ensure_lookup_table()
visited = set()
comps = []
for v in bm.verts:
    if v.index in visited:
        continue
    stack = [v]
    comp = []
    visited.add(v.index)
    while stack:
        cur = stack.pop()
        comp.append(cur)
        for e in cur.link_edges:
            ov = e.other_vert(cur)
            if ov.index not in visited:
                visited.add(ov.index)
                stack.append(ov)
    cpts = [emw @ c.co for c in comp]
    comps.append({
        "verts": len(comp),
        "x_rng": [round(min(p.x for p in cpts), 5), round(max(p.x for p in cpts), 5)],
        "y_rng": [round(min(p.y for p in cpts), 5), round(max(p.y for p in cpts), 5)],
        "z_rng": [round(min(p.z for p in cpts), 5), round(max(p.z for p in cpts), 5)],
    })
bm.free()
info["eyes_components"] = comps

# Check eye UV range on Marcus_Eyes
euv = eyes.data.uv_layers.active.data
e_us = [d.uv.x for d in euv]
e_vs = [d.uv.y for d in euv]
info["eyes_uv_range"] = {"u": [round(min(e_us), 4), round(max(e_us), 4)], "v": [round(min(e_vs), 4), round(max(e_vs), 4)]}

# Ears: points |x| > 0.080 and z in [1.62, 1.78]
ear_l = [v for _, v in head_vs if v.x > 0.080 and 1.63 <= v.z <= 1.78]
info["ear_left_bounds"] = eye_stats(ear_l)

# Head vertex weight check (what bones deform Z >= 1.50?)
vg_map = {vg.index: vg.name for vg in body.vertex_groups}
vg_counts = {}
for i, v in head_vs:
    if abs(v.x) < 0.165 and v.z >= 1.50:
        for g in body.data.vertices[i].groups:
            if g.weight > 0.01:
                nm = vg_map[g.group]
                vg_counts[nm] = vg_counts.get(nm, 0) + 1
info["head_neck_vgroups"] = vg_counts

OUT_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
print("WROTE", OUT_JSON)
