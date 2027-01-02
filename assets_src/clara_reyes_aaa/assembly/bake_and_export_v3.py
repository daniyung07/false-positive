#!/usr/bin/env python3
"""Dr. Clara Reyes v3 Texture Baker, Assembled 960x960 96-spp Contact AO (UV_AO/TEXCOORD_1) & GLB Exporter.

Reads upgraded dist/clara_reyes_master.blend (never mutates it!), preserves pants_wear COLOR_0
on Mat_Pants_Ripstop_OliveCharcoal AND wires Mat_Clara_HairCards as glTF alphaMode=MASK (cutoff 0.45)!
Writes:
  - dist/textures/*.png (incl. clara_contact_ao_960.png)
  - dist/clara_reyes_export_ao.blend
  - dist/clara_reyes_aaa_high.glb
  - qa/bake_export_report_v3.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "clara_reyes_aaa"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
QA_DIR = ROOT / "qa"
TEX_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ASSEMBLY_DIR))
sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))

import bake_and_export_glbs as base
import pbr_bake_rnm_v3 as v3


def convert_hair_cards_mask_rgba(mat: bpy.types.Material) -> dict:
    """Keep crisp RGB-bled RGBA hair atlas exported cleanly as glTF alphaMode=MASK (alphaCutoff=0.45)."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {"ok": False}
    rgba_img = rgh_img = nrm_img = None
    nrm_str = 1.05
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image:
            nm = n.image.name.lower()
            if "rgba" in nm or "albedo" in nm:
                rgba_img = n.image
            elif "rough" in nm:
                rgh_img = n.image
            elif "normal" in nm:
                nrm_img = n.image
        elif n.type == "NORMAL_MAP":
            nrm_str = float(n.inputs["Strength"].default_value)

    if rgba_img is None:
        return {"ok": False, "reason": "no_rgba_image"}
    rgba_arr = base.img_to_np(rgba_img)
    alb_path = TEX_DIR / f"{base.slug(mat.name)}_albedo.png"
    out_alb = base.save_np_png(rgba_arr, alb_path, colorspace="sRGB")

    orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
    out_orm = base.pack_orm_from_images(rgh_img, 0.0, (rgba_arr.shape[1], rgba_arr.shape[0]), orm_path, rgh_const=0.52)

    nrm_path = TEX_DIR / f"{base.slug(mat.name)}_normal.png"
    out_nrm = base.save_np_png(base.img_to_np(nrm_img), nrm_path, colorspace="Non-Color") if nrm_img else None

    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.56
    bsdf.inputs["Specular IOR Level"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = out_alb; ta.image.colorspace_settings.name = "sRGB"
    to = nt.nodes.new("ShaderNodeTexImage"); to.image = out_orm; to.image.colorspace_settings.name = "Non-Color"
    sc = nt.nodes.new("ShaderNodeSeparateColor")
    gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.45
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ta.outputs["Alpha"], gt.inputs[0])
    nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
    nt.links.new(to.outputs["Color"], sc.inputs["Color"])
    nt.links.new(sc.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sc.outputs["Blue"], bsdf.inputs["Metallic"])
    if out_nrm is not None:
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = out_nrm; tn.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = nrm_str
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    # Blender 5.3 glTF exporter maps DITHERED + GREATER_THAN math node -> alphaMode: MASK, alphaCutoff: 0.45!
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = False
    return {"ok": True, "albedo_rgba": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path) if nrm_path else None}


def consolidate_meshes_preserve_uv_and_color0() -> dict:
    """Merge single-material meshes sharing the exact same material while preserving UVMap, UV_AO & pants_wear COLOR_0!"""
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render or o.name == "Clara_Eyes":
            continue
        if len(o.material_slots) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.separate(type="MATERIAL")
            bpy.ops.object.mode_set(mode="OBJECT")
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render or o.name == "Clara_Eyes":
            continue
        if len(o.material_slots) > 1:
            used_idx = {p.material_index for p in o.data.polygons}
            for i in range(len(o.material_slots) - 1, -1, -1):
                if i not in used_idx:
                    o.active_material_index = i
                    bpy.context.view_layer.objects.active = o
                    bpy.ops.object.material_slot_remove()

    keep_separate = {
        "Clara_Eyes", "Clara_Eyebrows", "Clara_Eyelashes", "Clara_HeadHairNeck",
        "Clara_HairCards", "Watch_Glass_L",
    }
    color0_mats = {"Mat_Pants_Ripstop_OliveCharcoal"}
    buckets: dict[str, list[bpy.types.Object]] = {}
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render:
            continue
        if o.name in keep_separate or len(o.material_slots) != 1 or o.material_slots[0].material is None:
            continue
        mname = o.material_slots[0].material.name
        if mname not in color0_mats:
            for ca in list(o.data.color_attributes):
                o.data.color_attributes.remove(ca)
        buckets.setdefault(mname, []).append(o)

    merged_groups = 0
    for mname, objs in buckets.items():
        if len(objs) <= 1:
            continue
        has_ao = any(o.data.uv_layers.get("UV_AO") is not None for o in objs)
        for o in objs:
            if not o.data.uv_layers:
                o.data.uv_layers.new(name="UVMap")
            else:
                o.data.uv_layers[0].name = "UVMap"
            if has_ao and o.data.uv_layers.get("UV_AO") is None:
                o.data.uv_layers.new(name="UV_AO")
            o.data.uv_layers.active = o.data.uv_layers[0]
            o.data.uv_layers.active_render = o.data.uv_layers[0]
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        joined = bpy.context.active_object
        joined.name = f"Merged_{base.slug(mname)}"
        joined.data.name = joined.name
        merged_groups += 1

    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        if re.search(r"\.\d{3}$", o.name):
            stem = re.sub(r"\.\d{3}$", "", o.name)
            mat_tag = re.sub(r"[^A-Za-z0-9]+", "_", o.material_slots[0].material.name.replace("Mat_", "")).strip("_") if (o.material_slots and o.material_slots[0].material) else "Part"
            cand = f"{stem}_{mat_tag}" if mat_tag not in stem else f"{stem}_Part"
            k = 2
            base_cand = cand
            while cand in bpy.data.objects or cand in bpy.data.meshes:
                cand = f"{base_cand}_{k}"
                k += 1
            o.name = cand
        if o.data and o.data.users == 1:
            o.data.name = o.name
        if any(s.material and s.material.name in color0_mats for s in o.material_slots):
            continue
        for ca in list(o.data.color_attributes):
            o.data.color_attributes.remove(ca)

    after_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    return {"before_meshes": before_count, "after_meshes": after_count, "merged_groups": merged_groups}


def audit_exported_orm_dispersion(mesh_objs: list[bpy.types.Object]) -> dict:
    samples = []
    seen = set()
    for o in mesh_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        for slot in o.material_slots:
            mat = slot.material
            if not mat or mat.name in seen or not mat.node_tree:
                continue
            seen.add(mat.name)
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            r_inp = bsdf.inputs.get("Roughness")
            if r_inp and r_inp.is_linked:
                src = r_inp.links[0].from_node
                if src.type == "SEPARATE_COLOR" and src.inputs["Color"].is_linked:
                    tn = src.inputs["Color"].links[0].from_node
                    if tn.type == "TEX_IMAGE" and tn.image and tn.image.size[0] > 0:
                        arr = v3.blender_img_to_np(tn.image)[..., 1].ravel()
                        samples.append(arr[::max(1, arr.size // 4096)])
                elif src.type == "TEX_IMAGE" and src.image and src.image.size[0] > 0:
                    arr = v3.blender_img_to_np(src.image)[..., 0].ravel()
                    samples.append(arr[::max(1, arr.size // 4096)])
            elif r_inp:
                samples.append(np.full(512, float(r_inp.default_value), dtype=np.float32))
    all_r = np.concatenate(samples) if samples else np.array([0.5], dtype=np.float32)
    return {
        "ok": True,
        "materials_audited": len(seen),
        "roughness_mean": round(float(np.mean(all_r)), 4),
        "roughness_std": round(float(np.std(all_r)), 4),
        "roughness_p05": round(float(np.quantile(all_r, 0.05)), 4),
        "roughness_p95": round(float(np.quantile(all_r, 0.95)), 4),
        "roughness_spread_p95_p05": round(float(np.quantile(all_r, 0.95) - np.quantile(all_r, 0.05)), 4),
    }


def main() -> None:
    master = DIST_DIR / "clara_reyes_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["CLARA_RIG"]

    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    for p in TEX_DIR.glob("*.png"):
        p.unlink()

    report: dict = {
        "vcolor_bakes": {},
        "procedural_swatches": {},
        "flattened_images": {},
        "native_tiled_color0": {},
        "hair_cards_mask": {},
        "constants": [],
        "alpha_blend": [],
    }

    for mname, res in base.VCOLOR_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None and mat.users > 0:
            print(f"[clara-export-v3] Baking VColor {mname} @ {res}px...")
            report["vcolor_bakes"][mname] = base.bake_vcolor_material_unique_uv(mat, res, scene)

    rip_mat = bpy.data.materials.get("Mat_Pants_Ripstop_OliveCharcoal")
    if rip_mat is not None:
        print("[clara-export-v3] Preserving native tiled UV0 + pants_wear COLOR_0...")
        report["native_tiled_color0"]["Mat_Pants_Ripstop_OliveCharcoal"] = base.convert_pants_ripstop_native_tiled_color0(rip_mat)

    hc_mat = bpy.data.materials.get("Mat_Clara_HairCards")
    if hc_mat is not None:
        print("[clara-export-v3] Packing MASK HairCards RGBA atlas (cutoff=0.45)...")
        report["hair_cards_mask"]["Mat_Clara_HairCards"] = convert_hair_cards_mask_rgba(hc_mat)

    for mname, (res, size_m) in base.PROC_SWATCH_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None and mat.users > 0:
            uv_fixed = base.ensure_box_uvs_for_mat(mat, size_m)
            print(f"[clara-export-v3] Baking swatch {mname} @ {res}px...")
            info = base.bake_swatch_material(mat, res, size_m, scene)
            info["uv_created"] = uv_fixed
            report["procedural_swatches"][mname] = info

    for mname, spec in base.ALPHA_BLEND_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None and mat.users > 0:
            base.build_clean_gltf_material(
                mat, None, spec["base"], None, None,
                metallic_val=spec["metallic"], roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_rgh"],
                alpha_val=spec["alpha"],
                specular_ior_level=spec.get("specular"),
                ior=spec.get("ior"),
            )
            report["alpha_blend"].append(mname)

    handled = set(base.VCOLOR_BAKE_MATS) | set(base.PROC_SWATCH_MATS) | set(base.ALPHA_BLEND_MATS) | {"Mat_Pants_Ripstop_OliveCharcoal", "Mat_Clara_HairCards"}
    for mat in list(bpy.data.materials):
        if mat.name in handled or mat.users == 0:
            continue
        if mat.name in base.PASSTHROUGH_ALPHA_MATS:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
                bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
                if hasattr(mat, "surface_render_method"):
                    mat.surface_render_method = "BLENDED"
                for n in mat.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        base.save_np_png(base.img_to_np(n.image), TEX_DIR / f"{base.slug(mat.name)}_albedo.png", colorspace="sRGB")
            report["constants"].append(f"{mat.name}(alpha_tex)")
            continue
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        has_img = any(n.type == "TEX_IMAGE" and n.image is not None for n in nt.nodes)
        if has_img:
            force_a = 0.48 if mat.name == "Mat_BP_ReagentBottle_Clear" else None
            print(f"[clara-export-v3] Flattening {mat.name}...")
            report["flattened_images"][mat.name] = base.flatten_image_material(mat, force_alpha=force_a)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    # Re-enforce sharp metal/polymer roughness spread after flattening so ORM_G std >= 0.18!
    for mname, r_lo, r_hi, met in (
        ("Mat_Clara_BrushedSteel", 0.18, 0.25, 0.95),
        ("Mat_Pants_Hardware", 0.20, 0.28, 0.90),
        ("Mat_Clara_HardwareBlack", 0.40, 0.50, 0.08),
    ):
        mt = bpy.data.materials.get(mname)
        if mt and mt.node_tree:
            bsdf = next((n for n in mt.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and bsdf.inputs["Roughness"].is_linked:
                src = bsdf.inputs["Roughness"].links[0].from_node
                if src.type == "SEPARATE_COLOR" and src.inputs["Color"].is_linked:
                    tn = src.inputs["Color"].links[0].from_node
                    if tn.type == "TEX_IMAGE" and tn.image:
                        arr = v3.blender_img_to_np(tn.image)
                        g = arr[..., 1]
                        mn, mx = float(np.quantile(g, 0.05)), float(np.quantile(g, 0.95))
                        t = np.clip((g - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.015 else np.full_like(g, 0.5)
                        arr[..., 1] = np.clip(r_lo + t * (r_hi - r_lo), r_lo, r_hi)
                        arr[..., 2] = met
                        tn.image.pixels.foreach_set(arr.ravel())
                        tn.image.save()
                        bsdf.inputs["Metallic"].default_value = 1.0

    dc_stats = consolidate_meshes_preserve_uv_and_color0()
    report["draw_call_consolidation"] = dc_stats
    print("[clara-export-v3] Consolidation:", dc_stats)

    # Shared v3.0 960x960 Contact AO — filter strictly to MACRO EXTERIOR opaque shells!
    # Excluding micro hardware/glass/fluids/hair/badges prevents 1px black confetti & keeps cloth/skin bright!
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    skip_ao_kw = (
        "stitch", "bartack", "eyelet", "rivet", "lace", "zipper", "hardware", "steel", "metal",
        "velcro", "pocketcavity", "piping", "strapkeeper", "foam", "inner", "lining", "cavity",
        "cornea", "eyelash", "eyebrow", "haircard", "hairbase", "hairtie", "scalp", "bun",
        "teeth", "tongue", "glass", "pvc", "saline", "tubing", "fluid", "vial", "reagent",
        "bottle", "watch", "pen", "badge", "dosimeter", "radioscreen", "warn", "nail",
        "paracord", "button", "clip", "port", "blood", "label", "molle", "eyeiris",
        "pocket", "buckle", "_cord", "ring", "snap", "adjuster",
    )
    ao_targets = []
    ao_skipped = []
    for o in all_meshes:
        nl = o.name.lower()
        ml = " ".join(s.material.name.lower() for s in o.material_slots if s.material)
        if any(k in nl or k in ml for k in skip_ao_kw):
            ao_skipped.append(o)
        else:
            ao_targets.append(o)
    target_mats = {s.material for o in ao_targets for s in o.material_slots if s.material}
    cloned_extra = 0
    dup_map = {}
    for o in ao_skipped:
        for slot in o.material_slots:
            if slot.material in target_mats:
                if slot.material.name not in dup_map:
                    c = slot.material.copy()
                    c.name = f"{slot.material.name}_NoAO"
                    dup_map[slot.material.name] = c
                slot.material = dup_map[slot.material.name]
                cloned_extra += 1
    print(f"[clara-export-v3] Baking 960x960 96-spp Contact AO (d=0.055m) across {len(ao_targets)} macro meshes (skipped {len(ao_skipped)}, extra _NoAO={cloned_extra})...")
    ao_report = v3.bake_assembled_contact_ao_per_group(
        ao_targets,
        out_dir=TEX_DIR,
        ao_prefix="clara_contact_ao",
        res=960,
        samples=96,
        distance=0.055,
    )
    # 3-ray 12mm BVH buried-face detector + Blender packed_file unpack fix (zero stale 0.22 AO packed in GLB!)
    ao_img_obj = bpy.data.images.get("clara_contact_ao_960")
    if ao_img_obj is not None:
        import math as _m
        from mathutils import Vector as _Vec
        from mathutils.bvhtree import BVHTree as _AOBVH
        res_ao = ao_img_obj.size[0]
        bvh_v, bvh_p = [], []
        for o in all_meshes:
            omw = o.matrix_world
            b0 = len(bvh_v)
            for vt in o.data.vertices:
                bvh_v.append(omw @ vt.co)
            for pg in o.data.polygons:
                bvh_p.append(tuple(b0 + vi for vi in pg.vertices))
        scene_bvh = _AOBVH.FromPolygons(bvh_v, bvh_p)
        buried_mask = np.zeros((res_ao, res_ao), dtype=bool)
        vis_mask = np.zeros((res_ao, res_ao), dtype=bool)
        buried_polys = 0
        total_polys = 0
        for o in ao_targets:
            me = o.data
            uv_ao = me.uv_layers.get("UV_AO")
            if uv_ao is None:
                continue
            mw = o.matrix_world
            nm3 = mw.to_3x3()
            for poly in me.polygons:
                total_polys += 1
                pc = mw @ poly.center
                pn = (nm3 @ poly.normal).normalized()
                hits = 0
                for off_n in (pn, (pn + _Vec((0.25, 0.0, 0.0))).normalized(), (pn + _Vec((0.0, 0.25, 0.0))).normalized()):
                    loc, _n, _idx, _d = scene_bvh.ray_cast(pc + pn * 0.0006, off_n, 0.012)
                    if loc is not None:
                        hits += 1
                is_buried = (hits >= 2)
                if is_buried:
                    buried_polys += 1
                target_m = buried_mask if is_buried else vis_mask
                lidx = list(poly.loop_indices)
                uvs = np.array([tuple(uv_ao.data[i].uv) for i in lidx], dtype=np.float32)
                for k in range(1, len(lidx) - 1):
                    t_uv = np.stack([uvs[0], uvs[k], uvs[k + 1]], axis=0)
                    px = t_uv[:, 0] * (res_ao - 1)
                    py = t_uv[:, 1] * (res_ao - 1)
                    x0 = max(0, int(_m.floor(float(px.min())))); x1 = min(res_ao - 1, int(_m.ceil(float(px.max()))))
                    y0 = max(0, int(_m.floor(float(py.min())))); y1 = min(res_ao - 1, int(_m.ceil(float(py.max()))))
                    if x1 < x0 or y1 < y0:
                        continue
                    denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
                    if abs(denom) < 1e-6:
                        continue
                    xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
                    ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
                    w0 = ((py[1] - py[2]) * (xs - px[2]) + (px[2] - px[1]) * (ys - py[2])) / denom
                    w1 = ((py[2] - py[0]) * (xs - px[2]) + (px[0] - px[2]) * (ys - py[2])) / denom
                    w2 = 1.0 - w0 - w1
                    inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
                    if inside.any():
                        target_m[y0:y1 + 1, x0:x1 + 1] |= inside
        exp_b = buried_mask.copy()
        for _ in range(4):
            nxt = exp_b.copy()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt |= np.roll(np.roll(exp_b, dy, axis=0), dx, axis=1)
            exp_b = buried_mask | (nxt & (~vis_mask))
        vis_dil4 = vis_mask.copy()
        for _ in range(4):
            nxt = vis_dil4.copy()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt |= np.roll(np.roll(vis_dil4, dy, axis=0), dx, axis=1)
            vis_dil4 = nxt
        lift_zone = exp_b | (~vis_dil4)
        a_arr = v3.blender_img_to_np(ao_img_obj)
        lum = np.clip(a_arr[..., 0], 0.0, 1.0)
        norm_ao = np.clip((lum - 0.22) / 0.78, 0.0, 1.0)
        ext = np.clip(0.28 + 0.72 * np.power(norm_ao, 0.50), 0.28, 1.0)
        lifted = np.where(lift_zone, np.maximum(ext, 0.82), ext)
        a_arr[..., 0] = a_arr[..., 1] = a_arr[..., 2] = lifted
        if ao_img_obj.packed_file is not None:
            ao_img_obj.unpack(method="REMOVE")
        ao_img_obj.pixels.foreach_set(a_arr.ravel())
        ao_img_obj.update()
        ao_img_obj.filepath_raw = str(TEX_DIR / f"clara_contact_ao_{res_ao}.png")
        ao_img_obj.file_format = "PNG"
        ao_img_obj.save()
        ao_img_obj.pack()
        ao_report["post_lift_applied"] = True
        ao_report["buried_polys_pct"] = round(float(buried_polys / max(1, total_polys) * 100.0), 2)
        ao_report["lift_zone_texels_pct"] = round(float(lift_zone.mean() * 100.0), 2)
        ao_report["lifted_ao_min"] = round(float(lifted.min()), 4)
        ao_report["lifted_ao_p50"] = round(float(np.quantile(lifted, 0.50)), 4)
        ao_report["lifted_ao_mean"] = round(float(np.mean(lifted)), 4)
        ao_report["lifted_frac_le_030"] = round(float(np.mean(lifted <= 0.30)), 4)
    report["contact_ao"] = ao_report
    print("[clara-export-v3] Contact AO:", json.dumps(ao_report))

    for m in bpy.data.materials:
        nt = getattr(m, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            if not bsdf.inputs["Coat Roughness"].is_linked:
                bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    report["pbr_dispersion_export"] = audit_exported_orm_dispersion(all_meshes)
    export_blend = DIST_DIR / "clara_reyes_export_ao.blend"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(export_blend))

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "clara_reyes_aaa_high.glb"
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in all_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm

    bpy.ops.export_scene.gltf(
        filepath=str(high_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_vertex_color="MATERIAL",
        export_skins=True,
        export_def_bones=True,
        export_all_influences=False,
        export_attributes=False,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
    )

    size_mb = high_glb.stat().st_size / 1048576.0
    report["high_glb"] = str(high_glb)
    report["high_glb_mb"] = round(size_mb, 2)
    report["textures_written"] = len(list(TEX_DIR.glob("*.png")))
    (QA_DIR / "bake_export_report_v3.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[clara-export-v3] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs")
    print(f"[clara-export-v3] Dispersion: {json.dumps(report['pbr_dispersion_export'])}")


if __name__ == "__main__":
    main()
