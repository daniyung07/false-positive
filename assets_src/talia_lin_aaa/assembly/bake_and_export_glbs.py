"""Wave 3 Procedural/VColor Texture Baker & GLB Exporter for #04 Dr. Talia 'Doc' Lin (Blender 5.3.1).

Reads dist/talia_lin_master.blend (NEVER mutates it!) and outputs:
  - dist/textures/*.png  (baked/flattened Albedo sRGB, ORM linear, OpenGL +Y Normal)
  - dist/talia_lin_aaa_high.glb (uncompressed crisp PBR, 53 Mixamo deform bones incl. HeadTop_End,
    0 CTRL_*, <= 100 primitives)

Supports optional CLI flag `--glasses-no-transmission` to export Mat_Talia_SafetyGlasses* as pure
crisp glTF alpha BLEND (Transmission=0.0, Alpha=0.14/0.19/0.28, Rough>=0.048, Coat=1.0) if
KHR_materials_transmission exhibits milky haze on Blender/Three.js roundtrip.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/talia_lin_aaa")
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
ASSEMBLY_DIR = ROOT / "assembly"
TEX_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045
GLASSES_NO_TRANSMISSION = "--glasses-no-transmission" in sys.argv

# Native tiled UV0 + glTF COLOR_0 materials (ZERO unique-UV Nyquist moire!)
TYVEK_GRIME_COLOR0_SPECS = {
    "Mat_Talia_TyvekSuit": {
        "attr": "suit_grime",
        "mode": "tyvek_rgb",
        "hi_rgb": (0.644, 0.644, 0.610),
        "hi_fac": 0.22,
        "mud_rgb": (0.132, 0.114, 0.088),
        "mud_fac": 0.78,
        "ao_vert_fac": 0.76,
        "rough_dust": 0.12,
        "rough_min": 0.58,
        "rough_max": 0.88,
        "metallic": 0.0,
        "coat_weight": 0.03,
        "coat_roughness": 0.46,
        "spec_ior": 0.36,
    },
    "Mat_Talia_TyvekSeam": {
        "attr": "suit_grime",
        "mode": "tyvek_rgb",
        "hi_rgb": (0.644, 0.644, 0.610),
        "hi_fac": 0.14,
        "mud_rgb": (0.132, 0.114, 0.088),
        "mud_fac": 0.70,
        "ao_vert_fac": 0.74,
        "rough_dust": 0.12,
        "rough_min": 0.64,
        "rough_max": 0.90,
        "metallic": 0.0,
        "coat_weight": 0.02,
        "coat_roughness": 0.46,
        "spec_ior": 0.32,
    },
    "Mat_Talia_DuctTape": {
        "attr": "suit_grime",
        "mode": "ao_green_only",
        "ao_vert_fac": 0.65,
        "rough_dust": 0.0,
        "rough_min": 0.30,
        "rough_max": 0.44,
        "metallic": 0.29,
        "coat_weight": 0.22,
        "coat_roughness": 0.24,
        "spec_ior": 0.56,
    },
    "Mat_Talia_PelicanCase": {
        "attr": "pelican_wear",
        "mode": "pelican_scuff",
        "scuff_rgb": (0.0459, 0.0467, 0.0475),
        "rough_dust": 0.0,
        "rough_min": 0.045,
        "rough_max": 0.99,
        "metallic": 0.04,
        "coat_weight": 0.10,
        "coat_roughness": 0.34,
        "spec_ior": 0.48,
    },
    "Mat_Pack_CorduraStone": {
        "attr": "pack_wear",
        "mode": "multiply_rgb",
        "mul_fac": 0.34,
        "rough_dust": 0.0,
        "rough_min": 0.045,
        "rough_max": 0.99,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.45,
        "spec_ior": 0.35,
    },
}

# World-space muddy/grimy boot materials Cycles-baked onto packed unique UVs
WORLD_DUST_BAKE_MATS = {
    "Mat_Talia_Boot_TyvekCover": 1024,
    "Mat_Talia_Boot_VibramSole": 1024,
    "Mat_Talia_Boot_FoxingRim": 512,
    "Mat_Talia_Boot_SeamTape": 512,
    "Mat_Talia_Boot_ElasticBand": 512,
}

# Clean glTF-native BLENDED translucent materials
ALPHA_BLEND_MATS = {
    "Mat_Talia_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.045, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.045, "specular": 1.0, "ior": 1.40, "transmission": 0.0,
    },
    "Mat_Talia_SafetyGlassesLens": {
        "base": (0.93, 0.96, 0.99, 1.0), "alpha": 0.14, "roughness": 0.048, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.048, "specular": 0.80, "ior": 1.49,
        "transmission": 0.0 if GLASSES_NO_TRANSMISSION else 0.96,
    },
    "Mat_Talia_SafetyGlassesFrame": {
        "base": (0.92, 0.95, 0.99, 1.0), "alpha": 0.19, "roughness": 0.048, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.048, "specular": 0.85, "ior": 1.50,
        "transmission": 0.0 if GLASSES_NO_TRANSMISSION else 0.96,
    },
    "Mat_Talia_SafetyGlassesNosePads": {
        "base": (0.90, 0.92, 0.94, 1.0), "alpha": 0.28, "roughness": 0.24, "metallic": 0.0,
        "coat": 0.15, "coat_rgh": 0.22, "specular": 0.48, "ior": 1.44,
        "transmission": 0.0 if GLASSES_NO_TRANSMISSION else 0.78,
    },
}

ALPHA_TEX_MATS = {
    "Mat_Talia_Eyebrows",
    "Mat_Talia_Eyelashes",
    "Mat_Talia_HairBangs",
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


def pack_orm_from_images(
    rgh_img: bpy.types.Image | None,
    metallic: float,
    size: tuple[int, int],
    out_path: Path,
    rgh_const: float = 0.72,
) -> bpy.types.Image:
    w, h = size
    if rgh_img is not None:
        r_arr = img_to_np(rgh_img)
        if r_arr.shape[0] != h or r_arr.shape[1] != w:
            yi = np.linspace(0, r_arr.shape[0] - 1, h).astype(int)
            xi = np.linspace(0, r_arr.shape[1] - 1, w).astype(int)
            r_g = r_arr[np.ix_(yi, xi, [0])][:, :, 0]
        else:
            r_g = r_arr[:, :, 0]
    else:
        r_g = np.full((h, w), rgh_const, dtype=np.float32)
    r_g = np.clip(r_g, MIN_ROUGHNESS, 0.99)
    orm = np.ones((h, w, 4), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = r_g
    orm[:, :, 2] = float(np.clip(metallic, 0.0, 1.0))
    orm[:, :, 3] = 1.0
    return save_np_png(orm, out_path, colorspace="Non-Color")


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
    albedo_has_alpha: bool = False,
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
    if (alpha_val < 0.999 or albedo_has_alpha or transmission_val > 0.0) and hasattr(mat, "surface_render_method"):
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
        if albedo_has_alpha:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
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


def bypass_ao_nodes(nt: bpy.types.NodeTree) -> None:
    for n in nt.nodes:
        if n.type == "AMBIENT_OCCLUSION":
            for out_s in n.outputs:
                for lnk in list(out_s.links):
                    to_s = lnk.to_socket
                    nt.links.remove(lnk)
                    to_s.default_value = (1.0, 1.0, 1.0, 1.0) if to_s.type == "RGBA" else 1.0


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


def convert_native_tiled_wear_color0(mat: bpy.types.Material, spec: dict) -> dict:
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

    alb_lin = srgb_to_linear(img_to_np(alb_src)[:, :, :3])
    base_mean = np.maximum(alb_lin.mean(axis=(0, 1)), 1e-4)
    attr_name = spec["attr"]
    mode = spec["mode"]

    target_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    per_obj_c3: list[tuple[bpy.types.Object, np.ndarray]] = []
    max_c3 = base_mean.copy()
    mean_r_vals = []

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
            if mode == "tyvek_rgb":
                hi_col = np.array(spec["hi_rgb"], dtype=np.float32)
                mud_col = np.array(spec["mud_rgb"], dtype=np.float32)
                r_mud = np.clip(raw[:, 0] * float(spec["mud_fac"]), 0.0, 1.0)[:, None]
                g_ao = raw[:, 1:2]
                b_hi = np.clip(raw[:, 2] * float(spec["hi_fac"]), 0.0, 1.0)[:, None]
                mean_r_vals.append(float(raw[:, 0].mean()))
                c1 = base_mean[None, :] * (1.0 - b_hi) + hi_col[None, :] * b_hi
                c2 = c1 * (1.0 - r_mud) + mud_col[None, :] * r_mud
                af = float(spec["ao_vert_fac"])
                c3 = c2 * ((1.0 - af) + af * g_ao)
            elif mode == "ao_green_only":
                g_ao = raw[:, 1:2]
                af = float(spec["ao_vert_fac"])
                c3 = base_mean[None, :] * ((1.0 - af) + af * g_ao)
            elif mode == "pelican_scuff":
                scuff_col = np.array(spec["scuff_rgb"], dtype=np.float32)
                lum = np.clip(0.2126 * raw[:, 0] + 0.7152 * raw[:, 1] + 0.0722 * raw[:, 2], 0.0, 1.0)[:, None]
                c3 = base_mean[None, :] * (1.0 - lum) + scuff_col[None, :] * lum
            elif mode == "multiply_rgb":
                mf = float(spec["mul_fac"])
                c3 = base_mean[None, :] * ((1.0 - mf) + mf * raw[:, :3])
            else:
                c3 = np.broadcast_to(base_mean[None, :], (n, 3)).copy()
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


def bake_world_dust_material_unique_uv(mat: bpy.types.Material, res: int, scene: bpy.types.Scene) -> dict:
    objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    if not objs:
        return {}
    for o in objs:
        if not o.data.uv_layers:
            o.data.uv_layers.new(name="UVMap")
        src_uv = o.data.uv_layers[0]
        src_uv.active_render = True
        bake_uv = o.data.uv_layers.get("UV_Bake") or o.data.uv_layers.new(name="UV_Bake")
        o.data.uv_layers.active = bake_uv

    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, scale_to_bounds=False)
    bpy.ops.uv.pack_islands(rotate=True, margin=0.004)
    bpy.ops.object.mode_set(mode="OBJECT")

    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.30

    src_uv_name = objs[0].data.uv_layers[0].name
    for n in list(nt.nodes):
        if n.type == "TEX_COORD":
            uvm = nt.nodes.new("ShaderNodeUVMap")
            uvm.uv_map = src_uv_name
            for lnk in list(n.outputs["UV"].links):
                to_s = lnk.to_socket
                nt.links.remove(lnk)
                nt.links.new(uvm.outputs["UV"], to_s)
    for n in list(nt.nodes):
        if n.type == "TEX_IMAGE" and not n.inputs["Vector"].is_linked:
            uvm = nt.nodes.new("ShaderNodeUVMap")
            uvm.uv_map = src_uv_name
            nt.links.new(uvm.outputs["UV"], n.inputs["Vector"])

    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 6
    scene.render.bake.use_clear = True

    def make_target(suffix: str, cs: str):
        im = bpy.data.images.new(f"{slug(mat.name)}_{suffix}", width=res, height=res, alpha=False, float_buffer=False)
        im.colorspace_settings.name = cs
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = im
        for nd in nt.nodes:
            nd.select = False
        tn.select = True
        nt.nodes.active = tn
        return im, tn

    emit = nt.nodes.new("ShaderNodeEmission")
    orig_surface = out.inputs["Surface"].links[0].from_socket

    nt.links.new(bsdf.inputs["Base Color"].links[0].from_socket, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    im_alb, tn_alb = make_target("baked_albedo", "sRGB")
    bpy.ops.object.bake(type="EMIT")
    alb_path = TEX_DIR / f"{slug(mat.name)}_baked_albedo.png"
    im_alb.filepath_raw = str(alb_path)
    im_alb.file_format = "PNG"
    im_alb.save()
    nt.nodes.remove(tn_alb)

    scene.cycles.samples = 1
    rg_in = bsdf.inputs["Roughness"]
    if rg_in.is_linked:
        nt.links.new(rg_in.links[0].from_socket, emit.inputs["Color"])
    else:
        rv = max(MIN_ROUGHNESS, float(rg_in.default_value))
        emit.inputs["Color"].default_value = (rv, rv, rv, 1.0)
    im_rgh, tn_rgh = make_target("baked_rgh_tmp", "Non-Color")
    bpy.ops.object.bake(type="EMIT")
    orm_path = TEX_DIR / f"{slug(mat.name)}_baked_orm.png"
    im_orm = pack_orm_from_images(im_rgh, metallic_val, (res, res), orm_path)
    nt.nodes.remove(tn_rgh)
    bpy.data.images.remove(im_rgh)

    nt.links.new(orig_surface, out.inputs["Surface"])
    nt.nodes.remove(emit)
    im_nrm, tn_nrm = make_target("baked_normal", "Non-Color")
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"
    bpy.ops.object.bake(type="NORMAL")
    nrm_path = TEX_DIR / f"{slug(mat.name)}_baked_normal.png"
    im_nrm.filepath_raw = str(nrm_path)
    im_nrm.file_format = "PNG"
    im_nrm.save()
    nt.nodes.remove(tn_nrm)

    for o in objs:
        bake_uv = o.data.uv_layers["UV_Bake"]
        bake_uv.active_render = True
        o.data.uv_layers.active = bake_uv
        for u in list(o.data.uv_layers):
            if u != bake_uv:
                o.data.uv_layers.remove(u)
        bake_uv.name = "UVMap"

    build_clean_gltf_material(
        mat, im_alb, None, im_orm, im_nrm,
        metallic_val=metallic_val, coat_weight=coat_w, coat_roughness=coat_r,
        specular_ior_level=spec_ior,
    )
    return {"albedo": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path), "res": res, "objects": [o.name for o in objs]}


def flatten_alpha_tex_material(mat: bpy.types.Material) -> dict:
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.22

    alb_img = rgh_img = nrm_img = None
    nrm_str = 1.0
    if bsdf.inputs["Base Color"].is_linked and bsdf.inputs["Base Color"].links[0].from_node.type == "TEX_IMAGE":
        alb_img = bsdf.inputs["Base Color"].links[0].from_node.image
    if bsdf.inputs["Roughness"].is_linked and bsdf.inputs["Roughness"].links[0].from_node.type == "TEX_IMAGE":
        rgh_img = bsdf.inputs["Roughness"].links[0].from_node.image
    if bsdf.inputs["Normal"].is_linked and bsdf.inputs["Normal"].links[0].from_node.type == "NORMAL_MAP":
        nm = bsdf.inputs["Normal"].links[0].from_node
        nrm_str = float(nm.inputs["Strength"].default_value)
        if nm.inputs["Color"].is_linked and nm.inputs["Color"].links[0].from_node.type == "TEX_IMAGE":
            nrm_img = nm.inputs["Color"].links[0].from_node.image

    alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
    alb_arr = img_to_np(alb_img)
    out_alb = save_np_png(alb_arr, alb_path, colorspace="sRGB")

    orm_path = out_orm = None
    rgh_val = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
    if rgh_img is not None:
        orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
        out_orm = pack_orm_from_images(rgh_img, metallic_val, (alb_arr.shape[1], alb_arr.shape[0]), orm_path, rgh_const=rgh_val)

    nrm_path = out_nrm = None
    if nrm_img is not None:
        nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
        out_nrm = save_np_png(img_to_np(nrm_img), nrm_path, colorspace="Non-Color")

    build_clean_gltf_material(
        mat, out_alb, None, out_orm, out_nrm,
        metallic_val=metallic_val, roughness_val=rgh_val,
        normal_strength=nrm_str, coat_weight=coat_w, coat_roughness=coat_r,
        albedo_has_alpha=True, specular_ior_level=spec_ior,
    )
    return {"albedo_rgba": str(alb_path), "orm": str(orm_path) if orm_path else None, "normal": str(nrm_path) if nrm_path else None}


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

    # Pick albedo / roughness / normal images robustly even through AO Multiply / MapRange / Math Maximum!
    alb_img = rgh_img = nrm_img = None
    nrm_strength = 1.0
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
    if alb_img is None and bsdf.inputs["Base Color"].is_linked:
        nd = bsdf.inputs["Base Color"].links[0].from_node
        if nd.type == "TEX_IMAGE" and nd.image:
            alb_img = nd.image

    alb_out = alb_path = alb_rgba = None
    size = (512, 512)
    if alb_img is not None:
        arr = img_to_np(alb_img)
        size = (arr.shape[1], arr.shape[0])
        alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
        alb_out = save_np_png(arr, alb_path, colorspace="sRGB")
    else:
        alb_rgba = tuple(float(x) for x in bsdf.inputs["Base Color"].default_value)

    orm_out = orm_path = None
    rgh_val = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
    if rgh_img is not None:
        orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
        orm_out = pack_orm_from_images(rgh_img, metallic_val, size, orm_path, rgh_const=rgh_val)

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
    }


def consolidate_meshes_by_material() -> dict:
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    keep_separate = {
        "Talia_Eyes", "Talia_HeadFace", "Talia_Eyebrows", "Talia_Eyelashes", "Talia_HairBangs",
        "Talia_SafetyGlasses_Lens", "Talia_SafetyGlasses_Frame",
        "Talia_NitrileGlove_L", "Talia_NitrileGlove_R",
    }
    color0_mats = set(TYVEK_GRIME_COLOR0_SPECS.keys())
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
    master = DIST_DIR / "talia_lin_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["TALIA_RIG"]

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

    split_cnt = separate_multi_material_meshes(exclude_names={"Talia_Eyes"})
    print(f"[export] Separated {split_cnt} multi-material meshes (glasses_no_transmission={GLASSES_NO_TRANSMISSION})")

    report: dict = {
        "glasses_no_transmission": GLASSES_NO_TRANSMISSION,
        "multi_mat_splits": split_cnt,
        "native_tiled_color0": {},
        "world_dust_bakes": {},
        "alpha_tex_mats": {},
        "alpha_blend": [],
        "flattened_images": {},
        "constants": [],
    }

    for mname, spec in TYVEK_GRIME_COLOR0_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Converting native tiled UV0 + COLOR_0 on {mname}...")
            report["native_tiled_color0"][mname] = convert_native_tiled_wear_color0(mat, spec)

    for mname, res in WORLD_DUST_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Cycles-baking world-mud boot material {mname} @ {res}px...")
            report["world_dust_bakes"][mname] = bake_world_dust_material_unique_uv(mat, res, scene)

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

    for mname in sorted(ALPHA_TEX_MATS):
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Preserving RGBA alpha texture material {mname}...")
            report["alpha_tex_mats"][mname] = flatten_alpha_tex_material(mat)

    handled = set(TYVEK_GRIME_COLOR0_SPECS) | set(WORLD_DUST_BAKE_MATS) | set(ALPHA_BLEND_MATS) | ALPHA_TEX_MATS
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
    report["draw_call_consolidation"] = dc_stats
    print("[export] Draw-call consolidation:", dc_stats)

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "talia_lin_aaa_high.glb"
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
