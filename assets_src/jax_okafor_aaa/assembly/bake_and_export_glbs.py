"""Wave 3 Shader Flattener & GLB Exporter for #05 Jax 'Rhino' Okafor (Blender 5.3.1).

Reads dist/jax_okafor_master.blend (NEVER mutates it!) and outputs:
  - dist/textures/*.png       (flattened Albedo sRGB with exact Tint & HueSat baked in,
                               ORM linear with exact MapRange/Clamp baked in, OpenGL +Y Normal)
  - dist/jax_okafor_aaa_high.glb (uncompressed crisp PBR, 53 Mixamo deform bones incl. HeadTop_End,
                               0 CTRL_*, <= 100 primitives, camo_wear -> COLOR_0 preserved,
                               glTF-native Mat_Jax_GoggleLensSmoked & Mat_Jax_EyeCornea)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/jax_okafor_aaa")
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
ASSEMBLY_DIR = ROOT / "assembly"
TEX_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045

# Native tiled UV0 + glTF COLOR_0 specifications matching 02_camo_bdu_uniform/build_camo_bdu_uniform.py
CAMO_WEAR_COLOR0_SPECS = {
    "Mat_Jax_BDU_UrbanCamo": {
        "attr": "camo_wear",
        "ridge_fac": 0.16,
        "ridge_rgb": (0.28, 0.29, 0.28),
        "dust_fac": 0.22,
        "dust_rgb": (0.145, 0.142, 0.132),
        "ao_vert_fac": 0.78,
        "rough_dust": 0.045,
        "rough_min": 0.78,
        "rough_max": 0.92,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.26,
    },
    "Mat_Jax_BDU_TrimDark": {
        "attr": "camo_wear",
        "ridge_fac": 0.16,
        "ridge_rgb": (0.28, 0.29, 0.28),
        "dust_fac": 0.14,
        "dust_rgb": (0.145, 0.142, 0.132),
        "ao_vert_fac": 0.65,
        "rough_dust": 0.045,
        "rough_min": 0.78,
        "rough_max": 0.92,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.48,
        "spec_ior": 0.26,
    },
}

ALPHA_BLEND_MATS = {
    "Mat_Jax_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.045, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.045, "specular": 1.0, "ior": 1.40, "transmission": 0.0,
    },
    "Mat_Jax_GoggleLensSmoked": {
        "base": (0.032, 0.036, 0.042, 1.0), "alpha": 0.66, "roughness": 0.048, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.048, "specular": 0.90, "ior": 1.585, "transmission": 0.0,
    },
}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "_")


def img_to_np(img: bpy.types.Image) -> np.ndarray:
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    return arr.reshape((h, w, 4))


def save_np_png(arr: np.ndarray, path: Path, colorspace: str = "Non-Color") -> bpy.types.Image:
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = arr
    else:
        rgba = arr
    rgba = np.clip(rgba, 0.0, 1.0).astype(np.float32)
    img = bpy.data.images.new(name=path.name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    return img


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def apply_hsv_linear(rgb: np.ndarray, hue_shift: float, sat_mult: float, val_mult: float) -> np.ndarray:
    """Exact Blender ShaderNodeHueSaturation approximation on linear RGB."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (cmax == g)
    bm = nz & (cmax == b)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    h = (h / 6.0 + (hue_shift - 0.5)) % 1.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    s = np.clip(s * sat_mult, 0.0, 1.0)
    v = np.clip(cmax * val_mult, 0.0, 1.0)

    hi = (np.floor(h * 6.0).astype(np.int32)) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.empty_like(rgb)
    for k, (rr, gg, bb) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        msk = hi == k
        out[:, :, 0][msk] = rr[msk]
        out[:, :, 1][msk] = gg[msk]
        out[:, :, 2][msk] = bb[msk]
    return np.clip(out, 0.0, 1.0)


def build_clean_gltf_material(
    mat: bpy.types.Material,
    albedo_img: bpy.types.Image | None,
    albedo_rgba: tuple[float, float, float, float] | None,
    orm_img: bpy.types.Image | None,
    normal_img: bpy.types.Image | None,
    metallic_val: float = 0.0,
    roughness_val: float = 0.72,
    normal_strength: float = 1.0,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    coat_weight: float = 0.0,
    coat_roughness: float = 0.35,
    alpha_val: float = 1.0,
    specular_ior_level: float | None = None,
    ior: float | None = None,
    transmission_val: float = 0.0,
    vcolor_layer: str | None = None,
) -> None:
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (240, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(coat_roughness))
    bsdf.inputs["Transmission Weight"].default_value = float(transmission_val)
    bsdf.inputs["Alpha"].default_value = float(alpha_val)
    if specular_ior_level is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if ior is not None and "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(ior)
    if (alpha_val < 0.999 or transmission_val > 0.0) and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"

    vec_out = None
    if abs(uv_scale[0] - 1.0) > 1e-4 or abs(uv_scale[1] - 1.0) > 1e-4:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-920, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-700, 0)
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    if albedo_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = albedo_img
        tex.image.colorspace_settings.name = "sRGB"
        tex.location = (-380, 260)
        if vec_out is not None:
            nt.links.new(vec_out, tex.inputs["Vector"])
        if vcolor_layer:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = vcolor_layer
            vc.location = (-380, 480)
            mix_vc = nt.nodes.new("ShaderNodeMix")
            mix_vc.data_type = "RGBA"
            mix_vc.blend_type = "MULTIPLY"
            mix_vc.inputs["Factor"].default_value = 1.0
            mix_vc.location = (-60, 280)
            nt.links.new(tex.outputs["Color"], mix_vc.inputs["A"])
            nt.links.new(vc.outputs["Color"], mix_vc.inputs["B"])
            nt.links.new(mix_vc.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif albedo_rgba is not None:
        bsdf.inputs["Base Color"].default_value = tuple(float(c) for c in albedo_rgba)

    if orm_img is not None:
        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.image = orm_img
        tex_o.image.colorspace_settings.name = "Non-Color"
        tex_o.location = (-380, -20)
        if vec_out is not None:
            nt.links.new(vec_out, tex_o.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-60, -20)
        nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    else:
        bsdf.inputs["Metallic"].default_value = float(metallic_val)
        bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(roughness_val))

    if normal_img is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        tex_n.image.colorspace_settings.name = "Non-Color"
        tex_n.location = (-380, -320)
        if vec_out is not None:
            nt.links.new(vec_out, tex_n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = float(normal_strength)
        nmap.location = (-60, -320)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def extract_mapping_uv_scale(nt: bpy.types.NodeTree) -> tuple[float, float]:
    for n in nt.nodes:
        if n.type == "MAPPING":
            sx, sy = float(n.inputs["Scale"].default_value[0]), float(n.inputs["Scale"].default_value[1])
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                return (sx, sy)
    return (1.0, 1.0)


def separate_multi_material_meshes(exclude_names: set[str]) -> int:
    split_count = 0
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render or o.name in exclude_names:
            continue
        if len(o.material_slots) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.separate(type="MATERIAL")
            bpy.ops.object.mode_set(mode="OBJECT")
            split_count += 1
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render or o.name in exclude_names:
            continue
        if len(o.material_slots) > 1:
            used_idx = {p.material_index for p in o.data.polygons}
            for i in range(len(o.material_slots) - 1, -1, -1):
                if i not in used_idx:
                    o.active_material_index = i
                    bpy.context.view_layer.objects.active = o
                    bpy.ops.object.material_slot_remove()
    return split_count


def convert_camo_wear_color0(mat: bpy.types.Material, spec: dict) -> dict:
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
    uv_scale = extract_mapping_uv_scale(nt)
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

    # Note: image.pixels on sRGB PNGs loaded via Blender returns linear values or sRGB depending on API.
    # Let's check: Blender 5.3.1 image.pixels holds raw float values stored in the buffer; for sRGB PNGs
    # loaded from disk via bpy.data.images.load(), image.pixels are sRGB encoded bytes/255!
    alb_srgb = np.clip(img_to_np(alb_src)[:, :, :3], 0.0, 1.0)
    alb_lin = srgb_to_linear(alb_srgb)
    base_mean = np.maximum(alb_lin.mean(axis=(0, 1)), 1e-4)
    attr_name = spec["attr"]

    target_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    per_obj_c3: list[tuple[bpy.types.Object, np.ndarray]] = []
    max_c3 = base_mean.copy()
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
        if len(c3) > 0:
            max_c3 = np.maximum(max_c3, c3.max(axis=0))
        per_obj_c3.append((o, c3))

    tile_max = np.maximum(alb_lin.max(axis=(0, 1)), 1e-4)
    needed_scale = np.maximum(max_c3 / base_mean * 1.08, 1.0)
    scale_lin = np.minimum(needed_scale, 0.94 / tile_max).astype(np.float32)
    alb_boosted = np.clip(alb_lin * scale_lin[None, None, :], 0.0, 1.0)
    alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
    alb_out = save_np_png(linear_to_srgb(alb_boosted), alb_path, colorspace="sRGB")

    mean_r = float(np.mean(mean_r_vals)) if mean_r_vals else 0.0
    rgh_arr = img_to_np(rgh_src)[:, :, 0]
    rgh_arr = np.clip(rgh_arr + mean_r * float(spec["rough_dust"]), float(spec["rough_min"]), float(spec["rough_max"]))
    rgh_arr = np.clip(rgh_arr, MIN_ROUGHNESS, 0.99)
    orm = np.ones((rgh_arr.shape[0], rgh_arr.shape[1], 4), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = rgh_arr
    orm[:, :, 2] = float(spec["metallic"])
    orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
    orm_out = save_np_png(orm, orm_path, colorspace="Non-Color")

    nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
    nrm_out = save_np_png(img_to_np(nrm_src), nrm_path, colorspace="Non-Color")

    denom = np.maximum(base_mean * scale_lin, 1e-4)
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

    build_clean_gltf_material(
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


def flatten_image_material(mat: bpy.types.Material) -> dict:
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
    uv_scale = extract_mapping_uv_scale(nt)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
    alpha_val = float(bsdf.inputs["Alpha"].default_value)
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.36

    # Extract color tint (MIX MULTIPLY factor=1.0 w/ unlinked B) and HueSat nodes
    tint_rgb = None
    hs_params = None
    mr_params = None
    cl_params = None
    nrm_strength = 1.0
    alb_img = rgh_img = nrm_img = None
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            nm = n.image.name.lower()
            if "albedo" in nm or "color" in nm or "iris" in nm or "diff" in nm:
                alb_img = n.image
            elif "rough" in nm:
                rgh_img = n.image
            elif "normal" in nm:
                nrm_img = n.image
        elif n.type == "NORMAL_MAP":
            nrm_strength = float(n.inputs["Strength"].default_value)
        elif n.type == "MIX" and n.blend_type == "MULTIPLY":
            if not n.inputs["B"].is_linked and not n.inputs["Factor"].is_linked:
                fac = float(n.inputs["Factor"].default_value)
                bc = [float(x) for x in n.inputs["B"].default_value[:3]]
                tint_rgb = (fac, bc)
        elif n.type == "HUE_SAT":
            hs_params = (
                float(n.inputs["Hue"].default_value),
                float(n.inputs["Saturation"].default_value),
                float(n.inputs["Value"].default_value),
            )
        elif n.type == "MAP_RANGE":
            mr_params = (
                float(n.inputs["From Min"].default_value),
                float(n.inputs["From Max"].default_value),
                float(n.inputs["To Min"].default_value),
                float(n.inputs["To Max"].default_value),
            )
        elif n.type == "CLAMP":
            cl_params = (
                float(n.inputs["Min"].default_value),
                float(n.inputs["Max"].default_value),
            )

    if alb_img is None and bsdf.inputs["Base Color"].is_linked:
        nd = bsdf.inputs["Base Color"].links[0].from_node
        if nd.type == "TEX_IMAGE" and nd.image:
            alb_img = nd.image

    alb_out = alb_path = alb_rgba = None
    size = (512, 512)
    applied_ops = []
    if alb_img is not None:
        arr = img_to_np(alb_img)
        size = (arr.shape[1], arr.shape[0])
        rgb_srgb = np.clip(arr[:, :, :3], 0.0, 1.0)
        if tint_rgb is not None or hs_params is not None:
            rgb_lin = srgb_to_linear(rgb_srgb)
            if tint_rgb is not None:
                fac, bc = tint_rgb
                t_arr = np.array(bc, dtype=np.float32)[None, None, :]
                rgb_lin = np.clip(rgb_lin * ((1.0 - fac) + fac * t_arr), 0.0, 1.0)
                applied_ops.append(f"tint({round(fac,2)},{[round(x,2) for x in bc]})")
            if hs_params is not None:
                rgb_lin = apply_hsv_linear(rgb_lin, hs_params[0], hs_params[1], hs_params[2])
                applied_ops.append(f"hsv({round(hs_params[1],2)},{round(hs_params[2],2)})")
            out_arr = np.ones((size[1], size[0], 4), dtype=np.float32)
            out_arr[:, :, :3] = linear_to_srgb(rgb_lin)
            out_arr[:, :, 3] = arr[:, :, 3]
        else:
            out_arr = arr
        alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
        alb_out = save_np_png(out_arr, alb_path, colorspace="sRGB")
    else:
        alb_rgba = tuple(float(x) for x in bsdf.inputs["Base Color"].default_value)

    orm_out = orm_path = None
    rgh_val = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
    if rgh_img is not None:
        r_arr = img_to_np(rgh_img)
        if r_arr.shape[0] != size[1] or r_arr.shape[1] != size[0]:
            yi = np.linspace(0, r_arr.shape[0] - 1, size[1]).astype(int)
            xi = np.linspace(0, r_arr.shape[1] - 1, size[0]).astype(int)
            r_g = r_arr[np.ix_(yi, xi, [0])][:, :, 0]
        else:
            r_g = r_arr[:, :, 0]
        if mr_params is not None:
            f0, f1, t0, t1 = mr_params
            u = np.clip((r_g - f0) / max(f1 - f0, 1e-6), 0.0, 1.0)
            r_g = t0 + u * (t1 - t0)
            applied_ops.append(f"mr({round(t0,3)},{round(t1,3)})")
        if cl_params is not None:
            r_g = np.clip(r_g, cl_params[0], cl_params[1])
            applied_ops.append(f"cl({round(cl_params[0],3)},{round(cl_params[1],3)})")
        r_g = np.clip(r_g, MIN_ROUGHNESS, 0.99)
        orm = np.ones((size[1], size[0], 4), dtype=np.float32)
        orm[:, :, 0] = 1.0
        orm[:, :, 1] = r_g
        orm[:, :, 2] = float(np.clip(metallic_val, 0.0, 1.0))
        orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
        orm_out = save_np_png(orm, orm_path, colorspace="Non-Color")

    nrm_out = nrm_path = None
    if nrm_img is not None:
        nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
        nrm_out = save_np_png(img_to_np(nrm_img), nrm_path, colorspace="Non-Color")

    build_clean_gltf_material(
        mat, alb_out, alb_rgba, orm_out, nrm_out,
        metallic_val=metallic_val, roughness_val=rgh_val,
        normal_strength=nrm_strength, uv_scale=uv_scale,
        coat_weight=coat_w, coat_roughness=coat_r,
        alpha_val=alpha_val, specular_ior_level=spec_ior,
    )
    return {
        "albedo": str(alb_path) if alb_path else None,
        "orm": str(orm_path) if orm_path else None,
        "normal": str(nrm_path) if nrm_path else None,
        "uv_scale": list(uv_scale),
        "metallic": metallic_val,
        "applied_ops": applied_ops,
    }


def consolidate_meshes_by_material() -> dict:
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    keep_separate = {
        "Jax_Eyes", "Jax_OrbitalFacePatch", "Jax_Goggles_Lens",
        "Jax_Glove_L", "Jax_Glove_R",
    }
    color0_mats = set(CAMO_WEAR_COLOR0_SPECS.keys())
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
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        joined = bpy.context.active_object
        joined.name = f"Merged_{slug(mname)}"
        merged_groups += 1

    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        if any(s.material and s.material.name in color0_mats for s in o.material_slots):
            continue
        for ca in list(o.data.color_attributes):
            o.data.color_attributes.remove(ca)

    after_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    return {"before_meshes": before_count, "after_meshes": after_count, "merged_groups": merged_groups}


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

    split_cnt = separate_multi_material_meshes(exclude_names={"Jax_Eyes", "Jax_Glove_L", "Jax_Glove_R"})
    print(f"[export] Separated {split_cnt} multi-material meshes")

    report: dict = {
        "multi_mat_splits": split_cnt,
        "native_tiled_color0": {},
        "alpha_blend": [],
        "flattened_images": {},
        "constants": [],
    }

    for mname, spec in CAMO_WEAR_COLOR0_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Converting native tiled UV0 + COLOR_0 on {mname}...")
            report["native_tiled_color0"][mname] = convert_camo_wear_color0(mat, spec)

    for mname, spec in ALPHA_BLEND_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            build_clean_gltf_material(
                mat, None, spec["base"], None, None,
                metallic_val=spec["metallic"], roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_rgh"],
                alpha_val=spec["alpha"],
                specular_ior_level=spec.get("specular"),
                ior=spec.get("ior"),
                transmission_val=spec.get("transmission", 0.0),
            )
            report["alpha_blend"].append({"mat": mname, "transmission": spec.get("transmission", 0.0), "alpha": spec["alpha"]})

    handled = set(CAMO_WEAR_COLOR0_SPECS) | set(ALPHA_BLEND_MATS)
    for mat in list(bpy.data.materials):
        if mat.name in handled:
            continue
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        has_img = any(n.type == "TEX_IMAGE" and n.image is not None for n in nt.nodes)
        if has_img:
            print(f"[export] Flattening image material {mat.name}...")
            report["flattened_images"][mat.name] = flatten_image_material(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    dc_stats = consolidate_meshes_by_material()
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and o.data is not None and o.data.users == 1:
            o.data.name = o.name
    report["draw_call_consolidation"] = dc_stats
    print("[export] Draw-call consolidation:", dc_stats)

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "jax_okafor_aaa_high.glb"
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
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
    (ASSEMBLY_DIR / "bake_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[export] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
