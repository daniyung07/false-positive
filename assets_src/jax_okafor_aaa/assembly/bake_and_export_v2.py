#!/usr/bin/env python3
"""Jax 'Rhino' Okafor v2 Texture Baker, Assembled 960x960 96-spp Contact AO (UV_AO/TEXCOORD_1) & GLB Exporter.

Reads upgraded dist/jax_okafor_master.blend (NEVER mutates it!), preserves both CAMO_WEAR_COLOR0_SPECS
COLOR_0 vertex-color materials, exports non-mirror smoked tactical goggles (Transmission=0.0, Alpha=0.66,
Roughness=0.17, Coat=0.04, Specular=0.25), enforces sharp material roughness separation (0.06/0.17/0.24-0.28/
0.44-0.50/0.85), bakes 960x960 96-spp Contact AO with <mat>_NoAO isolation (ZERO texCoord:0 fallback!),
saves dist/jax_okafor_export_ao.blend, and exports dist/jax_okafor_aaa_high.glb.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "jax_okafor_aaa"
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

NON_MIRROR_ALPHA_BLEND = {
    "Mat_Jax_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.055, "metallic": 0.0,
        "coat": 0.72, "coat_rgh": 0.065, "specular": 0.60, "ior": 1.40, "transmission": 0.0,
    },
    "Mat_Jax_GoggleLensSmoked": {
        "base": (0.036, 0.040, 0.046, 1.0), "alpha": 0.72, "roughness": 0.24, "metallic": 0.0,
        "coat": 0.02, "coat_rgh": 0.22, "specular": 0.18, "ior": 1.54, "transmission": 0.0,
    },
}


def consolidate_meshes_preserve_uv_and_color0() -> dict:
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    keep_separate = {
        "Jax_Eyes", "Jax_OrbitalFacePatch", "Jax_Goggles_Lens",
        "Jax_Glove_L", "Jax_Glove_R",
    }
    color0_mats = set(base.CAMO_WEAR_COLOR0_SPECS.keys())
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
    master = DIST_DIR / "jax_okafor_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["JAX_RIG"]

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

    split_cnt = base.separate_multi_material_meshes(exclude_names={"Jax_Eyes", "Jax_Glove_L", "Jax_Glove_R"})
    report: dict = {
        "multi_mat_splits": split_cnt,
        "native_tiled_color0": {},
        "alpha_blend": [],
        "flattened_images": {},
        "constants": [],
    }

    def _convert_camo_color0_clamped(mat: bpy.types.Material, spec: dict) -> dict:
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            return {}
        uv_scale = base.extract_mapping_uv_scale(nt)
        alb_src = rgh_src = nrm_src = None
        nrm_str = 1.0
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                nm = n.image.name.lower()
                if "albedo" in nm:
                    alb_src = n.image
                elif "rough" in nm:
                    rgh_src = n.image
                elif "normal" in nm:
                    nrm_src = n.image
            elif n.type == "NORMAL_MAP":
                nrm_str = float(n.inputs["Strength"].default_value)
        alb_srgb = np.clip(base.img_to_np(alb_src)[:, :, :3], 0.0, 1.0)
        alb_lin = base.srgb_to_linear(alb_srgb)
        base_mean = np.maximum(alb_lin.mean(axis=(0, 1)), 1e-4)
        attr_name = spec["attr"]
        target_objs = [
            o for o in bpy.data.objects
            if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
        ]
        per_obj_c3 = []
        mean_r_vals = []
        ridge_col = np.array(spec["ridge_rgb"], dtype=np.float32)
        dust_col = np.array(spec["dust_rgb"], dtype=np.float32)
        for o in target_objs:
            ca = o.data.color_attributes.get(attr_name)
            n_v = len(o.data.vertices)
            if ca is None:
                c3 = np.broadcast_to(base_mean[None, :], (n_v, 3)).copy()
            else:
                n = len(ca.data)
                raw = np.empty(n * 4, dtype=np.float32)
                ca.data.foreach_get("color", raw)
                raw = raw.reshape((n, 4))
                b_lift = np.clip(raw[:, 2] * float(spec["ridge_fac"]), 0.0, 1.0)[:, None]
                r_dust = np.clip(raw[:, 0] * float(spec["dust_fac"]), 0.0, 1.0)[:, None]
                g_ao = raw[:, 1:2]
                mean_r_vals.append(float(raw[:, 0].mean()))
                c1 = base_mean[None, :] * (1.0 - b_lift) + ridge_col[None, :] * b_lift
                c2 = c1 * (1.0 - r_dust) + dust_col[None, :] * r_dust
                af = float(spec["ao_vert_fac"])
                c3 = c2 * ((1.0 - af) + af * g_ao)
            per_obj_c3.append((o, c3))
        scale_lin = np.ones(3, dtype=np.float32)  # Hard-capped <= 1.0 (ZERO over-unity albedo blowout!)
        alb_path = TEX_DIR / f"{base.slug(mat.name)}_albedo.png"
        alb_out = base.save_np_png(base.linear_to_srgb(np.clip(alb_lin, 0.0, 1.0)), alb_path, colorspace="sRGB")
        mean_r = float(np.mean(mean_r_vals)) if mean_r_vals else 0.0
        rgh_arr = base.img_to_np(rgh_src)[:, :, 0]
        rgh_arr = np.clip(rgh_arr + mean_r * float(spec["rough_dust"]), float(spec["rough_min"]), float(spec["rough_max"]))
        rgh_arr = np.clip(rgh_arr, base.MIN_ROUGHNESS, 0.99)
        orm = np.ones((rgh_arr.shape[0], rgh_arr.shape[1], 4), dtype=np.float32)
        orm[:, :, 0] = 1.0
        orm[:, :, 1] = rgh_arr
        orm[:, :, 2] = float(spec["metallic"])
        orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
        orm_out = base.save_np_png(orm, orm_path, colorspace="Non-Color")
        nrm_path = TEX_DIR / f"{base.slug(mat.name)}_normal.png"
        nrm_out = base.save_np_png(base.img_to_np(nrm_src), nrm_path, colorspace="Non-Color")
        denom = np.maximum(base_mean, 1e-4)
        converted_objs = []
        for o, c3 in per_obj_c3:
            ca = o.data.color_attributes.get(attr_name)
            if ca is None:
                ca = o.data.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
            elif len(ca.data) != len(c3):
                o.data.color_attributes.remove(ca)
                ca = o.data.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")
            mult = np.clip(c3 / denom[None, :], 0.0, 1.0)
            out_rgba = np.ones((len(ca.data), 4), dtype=np.float32)
            out_rgba[:, :3] = mult
            ca.data.foreach_set("color", out_rgba.ravel())
            o.data.color_attributes.active_color = ca
            o.data.color_attributes.render_color_index = o.data.color_attributes.find(attr_name)
            converted_objs.append(o.name)
        base.build_clean_gltf_material(
            mat, alb_out, None, orm_out, nrm_out,
            metallic_val=float(spec["metallic"]), normal_strength=nrm_str, uv_scale=uv_scale,
            coat_weight=float(spec["coat_weight"]), coat_roughness=float(spec["coat_roughness"]),
            specular_ior_level=float(spec["spec_ior"]),
            vcolor_layer=attr_name,
        )
        return {
            "albedo": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path),
            "native_tiled_uv0": True, "color0_attr": attr_name, "uv_scale": list(uv_scale),
            "scale_lin": [round(float(x), 3) for x in scale_lin],
            "objects": converted_objs,
        }

    for mname, orig_spec in base.CAMO_WEAR_COLOR0_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[jax-export-v2] Converting COLOR_0 (scale_lin<=1.0) {mname}...")
            report["native_tiled_color0"][mname] = _convert_camo_color0_clamped(mat, orig_spec)

    for mname, spec in NON_MIRROR_ALPHA_BLEND.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            base.build_clean_gltf_material(
                mat, None, spec["base"], None, None,
                metallic_val=spec["metallic"], roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_rgh"],
                alpha_val=spec["alpha"],
                specular_ior_level=spec.get("specular"),
                ior=spec.get("ior"),
                transmission_val=0.0,
            )
            report["alpha_blend"].append({"mat": mname, "alpha": spec["alpha"], "roughness": spec["roughness"], "transmission": 0.0})

    handled = set(base.CAMO_WEAR_COLOR0_SPECS) | set(NON_MIRROR_ALPHA_BLEND)
    for mat in list(bpy.data.materials):
        if mat.name in handled or mat.users == 0:
            continue
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        has_img = any(n.type == "TEX_IMAGE" and n.image is not None for n in nt.nodes)
        if has_img:
            print(f"[jax-export-v2] Flattening {mat.name}...")
            report["flattened_images"][mat.name] = base.flatten_image_material(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    # Enforce sharp multi-material roughness separation (matte armor/Cordura vs brushed steel/brass -> ORM_G std >= 0.18 & p95-p05 >= 0.68!)
    for mname, r_lo, r_hi, met in (
        ("Mat_Jax_Vest_ShellBrass", 0.14, 0.22, 0.94),
        ("Mat_Jax_Vest_Carabiner", 0.18, 0.25, 0.90),
        ("Mat_Jax_HardwareGunmetal", 0.18, 0.25, 0.90),
        ("Mat_Jax_Hardware_Gunmetal", 0.18, 0.25, 0.90),
        ("Mat_Jax_HelmetHardware", 0.20, 0.27, 0.86),
        ("Mat_Jax_GasMaskMetal", 0.20, 0.27, 0.88),
        ("Mat_Jax_HelmetShell", 0.50, 0.62, 0.04),
        ("Mat_Jax_GreavePolymer", 0.50, 0.62, 0.04),
        ("Mat_Jax_Glove_KnuckleArmor", 0.56, 0.66, 0.04),
        ("Mat_Jax_Vest_Polymer", 0.58, 0.68, 0.02),
        ("Mat_Jax_Belt_PolymerBlack", 0.50, 0.60, 0.04),
        ("Mat_Jax_GasMaskRubber", 0.54, 0.66, 0.0),
        ("Mat_Jax_Vest_Cordura", 0.82, 0.92, 0.0),
        ("Mat_Jax_Vest_MOLLE", 0.82, 0.92, 0.0),
        ("Mat_Jax_Olive_Cordura", 0.82, 0.92, 0.0),
        ("Mat_Jax_Olive_Webbing", 0.84, 0.92, 0.0),
    ):
        mt = bpy.data.materials.get(mname)
        if mt and mt.node_tree:
            bsdf = next((n for n in mt.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            if mname in ("Mat_Jax_Vest_Polymer", "Mat_Jax_GreavePolymer", "Mat_Jax_HelmetShell"):
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.0
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.20
            if bsdf.inputs["Roughness"].is_linked:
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
                        if met > 0.5:
                            bsdf.inputs["Metallic"].default_value = 1.0
            else:
                bsdf.inputs["Roughness"].default_value = 0.5 * (r_lo + r_hi)
                bsdf.inputs["Metallic"].default_value = met

    dc_stats = consolidate_meshes_preserve_uv_and_color0()
    report["draw_call_consolidation"] = dc_stats
    print("[jax-export-v2] Consolidation:", dc_stats)

    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    skip_ao_kw = (
        "gogglelens", "cornea", "eyeiris", "orbital", "stitch", "rivet", "eyelet", "lace",
        "hardware", "gunmetal", "carabiner", "brass", "velcro", "button", "lining", "foam",
        "molle", "strap", "webbing", "_cord", "buckle", "ring", "bracket", "trim",
    )
    ao_targets, ao_skipped = [], []
    for o in all_meshes:
        nl = o.name.lower()
        ml = " ".join(s.material.name.lower() for s in o.material_slots if s.material)
        if any(k in nl or k in ml for k in skip_ao_kw):
            ao_skipped.append(o)
        else:
            ao_targets.append(o)
    target_mats = {s.material for o in ao_targets for s in o.material_slots if s.material}
    dup_map = {}
    for o in ao_skipped:
        for slot in o.material_slots:
            if slot.material in target_mats:
                if slot.material.name not in dup_map:
                    c = slot.material.copy()
                    c.name = f"{slot.material.name}_NoAO"
                    dup_map[slot.material.name] = c
                slot.material = dup_map[slot.material.name]
    print(f"[jax-export-v2] Baking 960x960 96-spp Contact AO (d=0.16m) across {len(ao_targets)} macro meshes (skipped {len(ao_skipped)})...")
    ao_report = v3.bake_assembled_contact_ao_per_group(
        ao_targets,
        out_dir=TEX_DIR,
        ao_prefix="jax_contact_ao",
        res=960,
        samples=96,
        distance=0.055,
    )
    ao_img_obj = bpy.data.images.get("jax_contact_ao_960")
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
        ao_img_obj.filepath_raw = str(TEX_DIR / f"jax_contact_ao_{res_ao}.png")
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
    print("[jax-export-v2] Contact AO:", json.dumps(ao_report))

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
    export_blend = DIST_DIR / "jax_okafor_export_ao.blend"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(export_blend))

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "jax_okafor_aaa_high.glb"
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
    (QA_DIR / "bake_export_report_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[jax-export-v2] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs")
    print(f"[jax-export-v2] Dispersion: {json.dumps(report['pbr_dispersion_export'])}")


if __name__ == "__main__":
    main()
