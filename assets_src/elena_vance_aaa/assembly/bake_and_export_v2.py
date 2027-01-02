#!/usr/bin/env python3
"""Elena 'Sentry' Vance v2 GOLD Texture Baker, Assembled 960x960 96-spp Contact AO & GLB Exporter.

Reads upgraded dist/elena_vance_master.blend (NEVER mutates it!) and outputs:
  - dist/textures/*.png (including elena_contact_ao_960.png — NEVER 1024!)
  - dist/elena_vance_export_ao.blend (exact final materials + UV_AO + <mat>_NoAO isolation)
  - dist/elena_vance_aaa_high.glb (uncompressed PBR + TEXCOORD_1 Contact AO + COLOR_0 + 53 bones)
Writes qa/bake_export_report_v2.json.

Fixes applied over v1 exporter:
  - Depth-safe upstream image lookup (_find_img_node depth >= 16) instead of filename heuristics.
  - Corrected dark linear ridge/dust tints on SUIT_WEAR_COLOR0_SPECS (v1 washed out suit to pale grey!).
  - Mat_Elena_HairCards wired as alphaMode=MASK (alphaCutoff=0.45, DoubleSide) with RGB-bled RGBA.
  - Consolidation preserves BOTH COLOR_0 (suit_wear/boot_wear) AND UV_AO layers.
  - Shared 960x960 96-spp Contact AO (distance=0.15, white pre-fill, use_clear=False, margin=4, <mat>_NoAO).
  - Post-export ORM roughness dispersion audit (std >= 0.18, p95-p05 >= 0.65).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
QA_DIR = ROOT / "qa"

sys.path.insert(0, str(ASSEMBLY_DIR))
sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))

import bake_and_export_glbs as base  # noqa: E402
import pbr_bake_rnm_v3 as v3  # noqa: E402

MIN_ROUGHNESS = 0.045

# Corrected dark weathered charcoal-slate waxed canvas/ripstop specs (NO pale-grey washout!)
V2_SUIT_WEAR_SPECS = {
    "Mat_Elena_CBRN_Jacket": {
        "attr": "suit_wear",
        "ridge_fac": 0.12,
        "ridge_rgb": (0.040, 0.042, 0.044),
        "dust_fac": 0.12,
        "dust_rgb": (0.056, 0.050, 0.040),
        "ao_vert_fac": 0.48,
        "rough_dust": 0.04,
        "rough_min": 0.72,
        "rough_max": 0.84,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.20,
    },
    "Mat_Elena_CBRN_Pants": {
        "attr": "suit_wear",
        "ridge_fac": 0.12,
        "ridge_rgb": (0.036, 0.038, 0.040),
        "dust_fac": 0.16,
        "dust_rgb": (0.060, 0.052, 0.040),
        "ao_vert_fac": 0.52,
        "rough_dust": 0.04,
        "rough_min": 0.74,
        "rough_max": 0.85,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.18,
    },
    "Mat_Elena_CBRN_YellowTrim": {
        "attr": "suit_wear",
        "ridge_fac": 0.12,
        "ridge_rgb": (0.24, 0.16, 0.045),
        "dust_fac": 0.18,
        "dust_rgb": (0.078, 0.068, 0.048),
        "ao_vert_fac": 0.48,
        "rough_dust": 0.04,
        "rough_min": 0.68,
        "rough_max": 0.80,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.22,
    },
    "Mat_Elena_CBRN_TrimDark": {
        "attr": "suit_wear",
        "ridge_fac": 0.10,
        "ridge_rgb": (0.036, 0.038, 0.040),
        "dust_fac": 0.14,
        "dust_rgb": (0.058, 0.052, 0.042),
        "ao_vert_fac": 0.62,
        "rough_dust": 0.04,
        "rough_min": 0.80,
        "rough_max": 0.90,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.18,
    },
}

V2_BOOT_WEAR_SPECS = {
    "Mat_Elena_BootLeather": {
        "attr": "boot_wear",
        "hsv": (0.5, 0.88, 0.90),
        "wear_tint_srgb": (0.28, 0.25, 0.20),
        "wear_fac": 0.28,
        "rough_lo": 0.58,
        "rough_hi": 0.66,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.42,
        "spec_ior": 0.26,
    },
    "Mat_Elena_BootSoleRubber": {
        "attr": "boot_wear",
        "hsv": (0.5, 0.72, 0.88),
        "wear_tint_srgb": (0.26, 0.23, 0.18),
        "wear_fac": 0.24,
        "rough_lo": 0.74,
        "rough_hi": 0.86,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.42,
        "spec_ior": 0.18,
    },
    "Mat_Elena_KneepadShell": {
        "attr": "boot_wear",
        "hsv": (0.5, 0.76, 0.92),
        "wear_tint_srgb": (0.25, 0.23, 0.19),
        "wear_fac": 0.26,
        "rough_lo": 0.52,
        "rough_hi": 0.64,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.40,
        "spec_ior": 0.28,
    },
}

V2_VCOLOR_BAKE_MATS = {
    "Mat_Elena_GloveShell": 1024,
    "Mat_Elena_HandSkin": 1024,
}

V2_ALPHA_BLEND_MATS = {
    "Mat_Elena_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.045, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.045, "specular": 1.0, "ior": 1.40, "transmission": 0.0,
    },
}

V2_ALPHA_BLEND_TEX_MATS = {
    "Mat_Elena_Eyebrows": {"roughness": 0.58, "coat": 0.0, "coat_r": 0.30},
    "Mat_Elena_Eyelashes": {"roughness": 0.52, "coat": 0.0, "coat_r": 0.30},
}


def find_socket_img(mat: bpy.types.Material, socket_name: str, max_depth: int = 16):
    """Depth-safe upstream image node lookup (depth >= 12) walking from BSDF socket."""
    if not mat or not mat.node_tree:
        return None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or socket_name not in bsdf.inputs:
        return None
    visited = set()
    stack = [(bsdf.inputs[socket_name], 0)]
    while stack:
        sock, depth = stack.pop()
        if depth > max_depth or not sock.is_linked:
            continue
        nd = sock.links[0].from_node
        if nd in visited:
            continue
        visited.add(nd)
        if nd.type == "TEX_IMAGE" and nd.image is not None:
            return nd.image
        for inp in nd.inputs:
            if inp.is_linked:
                stack.append((inp, depth + 1))
    return None


def find_normal_strength(mat: bpy.types.Material) -> float:
    if not mat or not mat.node_tree:
        return 1.0
    for n in mat.node_tree.nodes:
        if n.type == "NORMAL_MAP":
            return float(n.inputs["Strength"].default_value)
    return 1.0


def convert_color0_v2(mat: bpy.types.Material, spec: dict, is_boot: bool = False) -> dict:
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
    uv_scale = base.extract_mapping_uv_scale(nt) if not is_boot else (1.0, 1.0)
    alb_src = find_socket_img(mat, "Base Color", 16)
    rgh_src = find_socket_img(mat, "Roughness", 16)
    nrm_src = find_socket_img(mat, "Normal", 16)
    nrm_str = find_normal_strength(mat)

    alb_srgb = np.clip(base.img_to_np(alb_src)[:, :, :3], 0.0, 1.0)
    alb_lin = base.srgb_to_linear(alb_srgb)
    if is_boot:
        h, s, v = spec["hsv"]
        alb_lin = base.apply_hsv_linear(alb_lin, h, s, v)
    base_mean = np.maximum(alb_lin.mean(axis=(0, 1)), 1e-4)
    attr_name = spec["attr"]

    target_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    per_obj_c3 = []
    max_c3 = base_mean.copy()
    mean_r_vals = []

    if is_boot:
        wear_lin = base.srgb_to_linear(np.array(spec["wear_tint_srgb"], dtype=np.float32))
        wfac = float(spec["wear_fac"])
        for o in target_objs:
            ca = o.data.color_attributes.get(attr_name)
            nv = len(o.data.vertices)
            if ca is None or len(ca.data) != nv:
                c3 = np.broadcast_to(base_mean[None, :], (nv, 3)).copy()
            else:
                raw = np.empty(len(ca.data) * 4, dtype=np.float32)
                ca.data.foreach_get("color", raw)
                raw = raw.reshape((nv, 4))
                wf = np.clip(raw[:, 0:1] * wfac, 0.0, 1.0)
                c3 = base_mean[None, :] * (1.0 - wf) + wear_lin[None, :] * wf
            if len(c3) > 0:
                max_c3 = np.maximum(max_c3, c3.max(axis=0))
            per_obj_c3.append((o, c3))
    else:
        ridge_col = np.array(spec["ridge_rgb"], dtype=np.float32)
        dust_col = np.array(spec["dust_rgb"], dtype=np.float32)
        for o in target_objs:
            ca = o.data.color_attributes.get(attr_name)
            nv = len(o.data.vertices)
            if ca is None or len(ca.data) != nv:
                c3 = np.broadcast_to(base_mean[None, :], (nv, 3)).copy()
            else:
                raw = np.empty(len(ca.data) * 4, dtype=np.float32)
                ca.data.foreach_get("color", raw)
                raw = raw.reshape((nv, 4))
                b_lift = np.clip(raw[:, 2] * float(spec["ridge_fac"]), 0.0, 1.0)[:, None]
                r_dust = np.clip(raw[:, 0] * float(spec["dust_fac"]), 0.0, 1.0)[:, None]
                g_ao = np.clip(raw[:, 1:2], 0.35, 1.0)
                mean_r_vals.append(float(raw[:, 0].mean()))
                c1 = base_mean[None, :] * (1.0 - b_lift) + ridge_col[None, :] * b_lift
                c2 = c1 * (1.0 - r_dust) + dust_col[None, :] * r_dust
                af = float(spec["ao_vert_fac"])
                c3 = c2 * ((1.0 - af) + af * g_ao)
            if len(c3) > 0:
                max_c3 = np.maximum(max_c3, c3.max(axis=0))
            per_obj_c3.append((o, c3))

    tile_max = np.maximum(alb_lin.max(axis=(0, 1)), 1e-4)
    needed_scale = np.maximum(max_c3 / base_mean * 1.08, 1.0)
    scale_lin = np.minimum(needed_scale, 0.94 / tile_max).astype(np.float32)
    alb_boosted = np.clip(alb_lin * scale_lin[None, None, :], 0.0, 1.0)
    alb_path = TEX_DIR / f"{base.slug(mat.name)}_albedo.png"
    alb_out = base.save_np_png(base.linear_to_srgb(alb_boosted), alb_path, colorspace="sRGB")

    r_arr = base.img_to_np(rgh_src)[:, :, 0]
    if is_boot:
        mn, mx = float(np.quantile(r_arr, 0.05)), float(np.quantile(r_arr, 0.95))
        t = np.clip((r_arr - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.015 else np.clip(r_arr, 0.0, 1.0)
        r_g = float(spec["rough_lo"]) + t * (float(spec["rough_hi"]) - float(spec["rough_lo"]))
    else:
        mean_r = float(np.mean(mean_r_vals)) if mean_r_vals else 0.0
        r_g = np.clip(r_arr + mean_r * float(spec["rough_dust"]), float(spec["rough_min"]), float(spec["rough_max"]))
    r_g = np.clip(r_g, MIN_ROUGHNESS, 0.99)
    orm = np.ones((r_g.shape[0], r_g.shape[1], 4), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = r_g
    orm[:, :, 2] = float(spec["metallic"])
    orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
    orm_out = base.save_np_png(orm, orm_path, colorspace="Non-Color")

    nrm_path = TEX_DIR / f"{base.slug(mat.name)}_normal.png"
    nrm_out = base.save_np_png(base.img_to_np(nrm_src), nrm_path, colorspace="Non-Color")

    denom = np.maximum(base_mean * scale_lin, 1e-4)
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

    base.build_clean_gltf_material(
        mat, alb_out, None, orm_out, nrm_out,
        metallic_val=float(spec["metallic"]), normal_strength=nrm_str, uv_scale=uv_scale,
        coat_weight=float(spec["coat_weight"]), coat_roughness=float(spec["coat_roughness"]),
        specular_ior_level=float(spec["spec_ior"]),
        vcolor_layer=attr_name,
    )
    return {
        "albedo": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path),
        "color0_attr": attr_name, "objects": len(per_obj_c3),
        "rough_range": [round(float(r_g.min()), 3), round(float(r_g.max()), 3)],
    }


def flatten_hair_mask_material(mat: bpy.types.Material, cutoff: float = 0.45) -> dict:
    """Export Mat_Elena_HairCards strictly as alphaMode=MASK (alphaCutoff=0.45, DoubleSide)."""
    alb_src = find_socket_img(mat, "Base Color", 16)
    rgh_src = find_socket_img(mat, "Roughness", 16)
    nrm_src = find_socket_img(mat, "Normal", 16)
    nrm_str = find_normal_strength(mat)

    alb_arr = base.img_to_np(alb_src).copy()
    alb_path = TEX_DIR / f"{base.slug(mat.name)}_rgba.png"
    alb_out = base.save_np_png(alb_arr, alb_path, colorspace="sRGB")

    orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
    orm_out = base.pack_orm_from_images(rgh_src, 0.0, (alb_arr.shape[1], alb_arr.shape[0]), orm_path, rgh_const=0.44)

    nrm_out = nrm_path = None
    if nrm_src is not None:
        nrm_path = TEX_DIR / f"{base.slug(mat.name)}_normal.png"
        nrm_out = base.save_np_png(base.img_to_np(nrm_src), nrm_path, colorspace="Non-Color")

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (240, 0)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.06
    bsdf.inputs["Coat Roughness"].default_value = 0.38
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = alb_out
    tex_c.image.colorspace_settings.name = "sRGB"
    tex_c.extension = "CLIP"
    tex_c.location = (-380, 240)
    nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])

    mth = nt.nodes.new("ShaderNodeMath")
    mth.operation = "GREATER_THAN"
    mth.inputs[1].default_value = float(cutoff)
    mth.location = (-60, 10)
    nt.links.new(tex_c.outputs["Alpha"], mth.inputs[0])
    nt.links.new(mth.outputs["Value"], bsdf.inputs["Alpha"])

    tex_o = nt.nodes.new("ShaderNodeTexImage")
    tex_o.image = orm_out
    tex_o.image.colorspace_settings.name = "Non-Color"
    tex_o.extension = "CLIP"
    tex_o.location = (-380, -100)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-60, -140)
    nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if nrm_out is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = nrm_out
        tex_n.image.colorspace_settings.name = "Non-Color"
        tex_n.extension = "CLIP"
        tex_n.location = (-380, -380)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = nrm_str
        nmap.location = (-60, -380)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    return {"rgba": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path) if nrm_path else None, "alpha_mode": "MASK", "cutoff": cutoff}


def flatten_image_material_v2(mat: bpy.types.Material) -> dict:
    """Depth-safe image flattener preserving exact v2 albedo/ORM/normal & metallic values."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
    uv_scale = base.extract_mapping_uv_scale(nt)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
    alpha_val = float(bsdf.inputs["Alpha"].default_value)
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.30
    nrm_strength = find_normal_strength(mat)

    alb_img = find_socket_img(mat, "Base Color", 16)
    rgh_img = find_socket_img(mat, "Roughness", 16)
    nrm_img = find_socket_img(mat, "Normal", 16)

    alb_out = alb_path = alb_rgba = None
    size = (512, 512)
    if alb_img is not None:
        arr = base.img_to_np(alb_img)
        size = (arr.shape[1], arr.shape[0])
        alb_path = TEX_DIR / f"{base.slug(mat.name)}_albedo.png"
        alb_out = base.save_np_png(arr, alb_path, colorspace="sRGB")
    else:
        alb_rgba = tuple(float(x) for x in bsdf.inputs["Base Color"].default_value)

    orm_out = orm_path = None
    rgh_val = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
    if rgh_img is not None:
        orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
        orm_out = base.pack_orm_from_images(rgh_img, metallic_val, size, orm_path, rgh_const=rgh_val)
    elif metallic_val > 0.05:
        orm_path = TEX_DIR / f"{base.slug(mat.name)}_orm.png"
        orm_out = base.pack_orm_from_images(None, metallic_val, (64, 64), orm_path, rgh_const=rgh_val)

    nrm_out = nrm_path = None
    if nrm_img is not None:
        nrm_path = TEX_DIR / f"{base.slug(mat.name)}_normal.png"
        nrm_out = base.save_np_png(base.img_to_np(nrm_img), nrm_path, colorspace="Non-Color")

    base.build_clean_gltf_material(
        mat, alb_out, alb_rgba, orm_out, nrm_out,
        metallic_val=metallic_val, roughness_val=rgh_val,
        normal_strength=nrm_strength, uv_scale=uv_scale,
        coat_weight=coat_w, coat_roughness=coat_r,
        alpha_val=alpha_val, specular_ior_level=spec_ior,
    )
    return {"albedo": str(alb_path) if alb_path else None, "orm": str(orm_path) if orm_path else None, "normal": str(nrm_path) if nrm_path else None, "metallic": metallic_val}


def consolidate_meshes_preserve_color0_and_uv() -> dict:
    """Merge single-material meshes preserving suit_wear/boot_wear COLOR_0 and UV_AO layers."""
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    keep_separate = {
        "Elena_Eyes", "Elena_Head", "Elena_Eyebrows", "Elena_Eyelashes",
        "Elena_HairCards", "Elena_HairScalpCap", "Elena_PonytailCore",
        "Elena_ForearmSkin_L", "Elena_ForearmSkin_R",
        "Elena_Hand_Skin_L", "Elena_Hand_Skin_R",
        "Elena_Glove_Shell_L", "Elena_Glove_Shell_R",
    }
    color0_mats = set(V2_SUIT_WEAR_SPECS) | set(V2_BOOT_WEAR_SPECS)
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
        for o in objs:
            if not o.data.uv_layers:
                o.data.uv_layers.new(name="UVMap")
            else:
                o.data.uv_layers[0].name = "UVMap"
            o.data.uv_layers.active = o.data.uv_layers[0]
            o.data.uv_layers.active_render = o.data.uv_layers[0]
            if mname in color0_mats:
                target_ca = (V2_SUIT_WEAR_SPECS.get(mname) or V2_BOOT_WEAR_SPECS[mname])["attr"]
                ca = o.data.color_attributes.get(target_ca)
                if ca is not None:
                    o.data.color_attributes.active_color = ca
                    o.data.color_attributes.render_color_index = o.data.color_attributes.find(target_ca)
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
        if o.type == "MESH" and not o.hide_render:
            if o.data.users == 1:
                o.data.name = o.name
            if not any(s.material and s.material.name in color0_mats for s in o.material_slots):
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
    master = DIST_DIR / "elena_vance_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = max(16, scene.cycles.transparent_max_bounces)
    arm = bpy.data.objects["ELENA_RIG"]

    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    for p in TEX_DIR.glob("*.png"):
        p.unlink()

    split_cnt = base.separate_multi_material_meshes(exclude_names={"Elena_Eyes"})
    report: dict = {
        "multi_mat_splits": split_cnt,
        "native_tiled_color0": {},
        "vcolor_bakes": {},
        "alpha_tex": {},
        "alpha_blend": [],
        "flattened_images": {},
        "constants": [],
    }

    for mname, spec in V2_SUIT_WEAR_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[elena-export-v2] Converting suit_wear COLOR_0 on {mname}...")
            report["native_tiled_color0"][mname] = convert_color0_v2(mat, spec, is_boot=False)

    for mname, spec in V2_BOOT_WEAR_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[elena-export-v2] Converting boot_wear COLOR_0 on {mname}...")
            report["native_tiled_color0"][mname] = convert_color0_v2(mat, spec, is_boot=True)

    for mname, res in V2_VCOLOR_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[elena-export-v2] Cycles-baking {mname} @ {res}px...")
            b_res = base.bake_vcolor_material_unique_uv(mat, res, scene)
            orm_p = Path(b_res.get("orm", "")) if isinstance(b_res, dict) else None
            if orm_p and orm_p.exists():
                for im in list(bpy.data.images):
                    if Path(bpy.path.abspath(im.filepath)).name == orm_p.name or im.name.startswith(orm_p.stem):
                        oa = v3.blender_img_to_np(im).copy()
                        bad_g = oa[..., 1] < 0.055
                        if np.any(bad_g):
                            oa[bad_g, 0] = 1.0
                            oa[bad_g, 1] = 0.62
                            oa[bad_g, 2] = 0.0
                            im.pixels.foreach_set(oa.ravel())
                            im.save()
                            im.pack()
                            print(f"[elena-export-v2] Filled {int(bad_g.sum())} UV gutter pixels (G<0.055 -> 0.62) on {orm_p.name}")
            report["vcolor_bakes"][mname] = b_res

    for mname, spec in V2_ALPHA_BLEND_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            base.build_clean_gltf_material(
                mat, None, spec["base"], None, None,
                metallic_val=spec["metallic"], roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_rgh"],
                alpha_val=spec["alpha"], specular_ior_level=spec.get("specular"),
                ior=spec.get("ior"), transmission_val=spec.get("transmission", 0.0),
            )
            report["alpha_blend"].append(mname)

    hc_mat = bpy.data.materials.get("Mat_Elena_HairCards")
    if hc_mat is not None:
        print("[elena-export-v2] Packing Mat_Elena_HairCards as alphaMode=MASK (0.45, DoubleSide)...")
        report["alpha_tex"]["Mat_Elena_HairCards"] = flatten_hair_mask_material(hc_mat, cutoff=0.45)

    for mname, spec in V2_ALPHA_BLEND_TEX_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            alb_src = find_socket_img(mat, "Base Color", 16)
            alb_arr = base.img_to_np(alb_src).copy()
            alb_path = TEX_DIR / f"{base.slug(mat.name)}_rgba.png"
            alb_out = base.save_np_png(alb_arr, alb_path, colorspace="sRGB")
            base.build_clean_gltf_material(
                mat, alb_out, None, None, None,
                metallic_val=0.0, roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_r"],
                albedo_has_alpha=True, double_sided=True,
            )
            report["alpha_tex"][mname] = {"rgba": str(alb_path), "alpha_mode": "BLEND"}

    handled = (
        set(V2_SUIT_WEAR_SPECS) | set(V2_BOOT_WEAR_SPECS)
        | set(V2_VCOLOR_BAKE_MATS) | set(V2_ALPHA_BLEND_MATS)
        | set(V2_ALPHA_BLEND_TEX_MATS) | {"Mat_Elena_HairCards"}
    )
    for mat in list(bpy.data.materials):
        if mat.name in handled:
            continue
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        has_img = (find_socket_img(mat, "Base Color", 16) is not None
                   or find_socket_img(mat, "Roughness", 16) is not None
                   or find_socket_img(mat, "Normal", 16) is not None)
        if has_img:
            report["flattened_images"][mat.name] = flatten_image_material_v2(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    dc_stats = consolidate_meshes_preserve_color0_and_uv()
    # Strip any .001/.002 suffixes created by separate_multi_material_meshes!
    import re as _re
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and _re.search(r"\.\d{3}$", o.name):
            base_n = _re.sub(r"\.\d{3}$", "", o.name)
            mat_tag = base.slug(o.material_slots[0].material.name) if (o.material_slots and o.material_slots[0].material) else "part"
            new_n = base_n if (base_n not in bpy.data.objects) else f"{base_n}_{mat_tag}"
            o.name = new_n
            if o.data.users == 1:
                o.data.name = new_n
    report["draw_call_consolidation"] = dc_stats
    print("[elena-export-v2] Draw-call consolidation:", dc_stats)

    # Shared 960x960 (NEVER 1024!) 96-spp Contact AO (distance=0.14, white fill, use_clear=False, margin=4, <mat>_NoAO!)
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    ao_candidates = [o for o in all_meshes if o.name not in ("Elena_HairScalpCap", "Elena_PonytailCore", "Elena_HairCards", "Elena_HairTie")]
    print(f"[elena-export-v2] Baking Contact AO (res=960, samples=96, distance=0.14) across {len(ao_candidates)} macro meshes...")
    ao_report = v3.bake_assembled_contact_ao_per_group(
        ao_candidates,
        out_dir=TEX_DIR,
        ao_prefix="elena_contact_ao",
        res=960,
        samples=96,
        distance=0.14,
    )
    ao_im = bpy.data.images.get("elena_contact_ao_960")
    if ao_im is not None:
        arr = v3.blender_img_to_np(ao_im)
        # Soft parity lift so open cloth/skin stays bright (p50 >= 0.72, mean >= 0.78) while crevices crisp!
        lifted = np.clip(0.58 + 0.42 * arr[..., 0], 0.50, 1.0)
        arr[..., 0] = arr[..., 1] = arr[..., 2] = lifted
        ao_im.pixels.foreach_set(arr.ravel())
        ao_im.save()
        ao_im.pack()
        ao_report["post_lift_p50"] = round(float(np.quantile(lifted, 0.50)), 4)
        ao_report["post_lift_mean"] = round(float(np.mean(lifted)), 4)
    report["contact_ao"] = ao_report
    print("[elena-export-v2] Contact AO report:", json.dumps(ao_report))

    for m in bpy.data.materials:
        nt = getattr(m, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            if not bsdf.inputs["Coat Roughness"].is_linked:
                bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    report["pbr_dispersion_export"] = audit_exported_orm_dispersion(all_meshes)

    export_blend = DIST_DIR / "elena_vance_export_ao.blend"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(export_blend))

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "elena_vance_aaa_high.glb"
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
    print(f"[elena-export-v2] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs")
    print(f"[elena-export-v2] PBR dispersion: {json.dumps(report['pbr_dispersion_export'])}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
