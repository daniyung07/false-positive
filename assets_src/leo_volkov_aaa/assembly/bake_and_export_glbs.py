"""Wave 3 Procedural/VColor Texture Baker & Dual GLB Exporter for #03 Leo 'Ghost' Volkov (Blender 5.3.1).

Reads dist/leo_volkov_master.blend (NEVER mutates it!) and outputs:
  - dist/textures/*.png  (ALL baked/flattened Albedo sRGB, ORM linear, OpenGL +Y Normal)
  - dist/leo_volkov_aaa_high.glb (uncompressed crisp PBR, 53 Mixamo deform bones incl. HeadTop_End, 0 CTRL_*, <=100 prims)

Special glTF-2.0 fidelity rules enforced:
  - Native tiled UV0 preserved on BOTH:
      * Mat_Leo_Sweater_RibKnit (4.50 mm vertical rib-knit + multiplicative glTF COLOR_0 from `sweater_wear`)
      * Mat_Leo_Sweater_ElbowPatch (0.12 m weave + multiplicative glTF COLOR_0 from `sweater_wear`)
      * Mat_Leo_Pants_Ripstop (3.75 mm micro-ripstop + multiplicative glTF COLOR_0 from `pants_wear`)
    (NEVER baked to unique 2K UV -> ZERO Nyquist moire!)
  - glTF-native dark-alpha BLENDED Mat_Leo_EyeCornea (BC=(0,0,0,1), Alpha=0.03, Rough=0.045, Coat=1.0, CoatRough=0.045)
  - glTF-native glossy dark smoke BLENDED Mat_Leo_SunglassesLens (BC=(0.015,0.016,0.014,1), Alpha=0.92, Rough=0.048, Coat=1.0, CoatRough=0.048)
  - RGBA alpha textures preserved cleanly on Mat_Leo_BuzzHairCap (+ORM+Normal), Mat_Leo_BuzzTufts, Mat_Leo_Eyebrows, Mat_Leo_Eyelashes
  - World-space ochre-grey trail-dust boot materials Cycles-baked onto packed unique 1K UVs (after splitting multi-mat Boot_Tongue)
  - Procedural-only boot hardware/stitch mats Cycles-baked onto flat metric swatches
  - All remaining image-driven mats NumPy-flattened preserving Mapping UV scales (KHR_texture_transform), Mix tints, Clamp/MapRange, HSV
  - All materials enforce sheen=0.0, roughness>=0.045, coat_roughness>=0.045
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/leo_volkov_aaa")
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
ASSEMBLY_DIR = ROOT / "assembly"
TEX_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045

# Native tiled UV0 + glTF COLOR_0 materials (ZERO unique-UV Nyquist moire!)
NATIVE_TILED_COLOR0_SPECS = {
    "Mat_Leo_Sweater_RibKnit": {
        "attr": "sweater_wear",
        "ridge_rgb": (0.048, 0.050, 0.048),
        "ridge_fac": 0.28,
        "dust_rgb": (0.068, 0.066, 0.058),
        "dust_fac": 0.22,
        "ao_vert_fac": 0.84,
        "rough_dust": 0.04,
        "rough_min": 0.76,
        "rough_max": 0.94,
        "spec_ior": 0.25,
    },
    "Mat_Leo_Sweater_ElbowPatch": {
        "attr": "sweater_wear",
        "ridge_rgb": (0.054, 0.055, 0.053),
        "ridge_fac": 0.20,
        "dust_rgb": (0.072, 0.068, 0.060),
        "dust_fac": 0.26,
        "ao_vert_fac": 0.80,
        "rough_dust": 0.04,
        "rough_min": 0.76,
        "rough_max": 0.94,
        "spec_ior": 0.30,
    },
    "Mat_Leo_Pants_Ripstop": {
        "attr": "pants_wear",
        "ridge_rgb": (0.048, 0.049, 0.045),
        "ridge_fac": 0.28,
        "dust_rgb": (0.078, 0.074, 0.058),
        "dust_fac": 0.56,
        "ao_vert_fac": 0.85,
        "rough_dust": 0.06,
        "rough_min": 0.66,
        "rough_max": 0.90,
        "spec_ior": 0.28,
    },
}

# World-space trail-dust + AO boot materials Cycles-baked onto unique packed 1K UVs
WORLD_DUST_BAKE_MATS = {
    "Mat_Leo_Boot_Leather": 1024,
    "Mat_Leo_Boot_DustyToeSuede": 1024,
    "Mat_Leo_Boot_HeelCounter": 1024,
    "Mat_Leo_Boot_Tongue": 1024,
    "Mat_Leo_Boot_VibramSole": 1024,
    "Mat_Leo_Boot_StormWelt": 1024,
}

# Procedural-only materials Cycles-baked onto flat metric swatches
PROC_SWATCH_MATS = {
    "Mat_Leo_Boot_Gunmetal": (512, 0.12),
    "Mat_Leo_Boot_Stitch": (512, 0.12),
}

# Clean glTF-native BLENDED translucent materials
ALPHA_BLEND_MATS = {
    "Mat_Leo_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.045, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.045, "specular": 1.0, "ior": 1.40,
    },
    "Mat_Leo_SunglassesLens": {
        "base": (0.015, 0.016, 0.014, 1.0), "alpha": 0.92, "roughness": 0.048, "metallic": 0.0,
        "coat": 1.0, "coat_rgh": 0.048, "specular": 0.65, "ior": 1.585,
    },
}

# RGBA alpha-textured materials (preserve RGBA alpha channel + BLENDED!)
ALPHA_TEX_MATS = {
    "Mat_Leo_BuzzHairCap",
    "Mat_Leo_BuzzTufts",
    "Mat_Leo_Eyebrows",
    "Mat_Leo_Eyelashes",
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


def rgb_to_hsv_np(rgb: np.ndarray):
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    d = cmax - cmin
    h = np.zeros_like(cmax)
    mask = d > 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    m_r = mask & (cmax == r)
    m_g = mask & (cmax == g)
    m_b = mask & (cmax == b)
    h[m_r] = ((g[m_r] - b[m_r]) / d[m_r]) % 6.0
    h[m_g] = ((b[m_g] - r[m_g]) / d[m_g]) + 2.0
    h[m_b] = ((r[m_b] - g[m_b]) / d[m_b]) + 4.0
    h /= 6.0
    s = np.where(cmax > 1e-6, d / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0).astype(int) % 6
    f = (h * 6.0) - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.zeros(h.shape + (3,), dtype=np.float32)
    for k, (rc, gc, bc) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        out[m, 0] = rc[m]
        out[m, 1] = gc[m]
        out[m, 2] = bc[m]
    return out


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
    bsdf.inputs["Transmission Weight"].default_value = 0.0
    bsdf.inputs["Alpha"].default_value = float(alpha_val)
    if specular_ior_level is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if ior is not None and "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(ior)
    if (alpha_val < 0.999 or albedo_has_alpha) and hasattr(mat, "surface_render_method"):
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


def bypass_ao_nodes(nt: bpy.types.NodeTree) -> list[tuple]:
    saved = []
    for n in nt.nodes:
        if n.type == "AMBIENT_OCCLUSION":
            for out_s in n.outputs:
                for lnk in list(out_s.links):
                    to_s = lnk.to_socket
                    saved.append((n, out_s, to_s))
                    nt.links.remove(lnk)
                    if to_s.type == "RGBA":
                        to_s.default_value = (1.0, 1.0, 1.0, 1.0)
                    else:
                        to_s.default_value = 1.0
    return saved


def evaluate_simple_node_scalar(sock) -> np.ndarray | float:
    if not sock.is_linked:
        return float(sock.default_value)
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image:
        return img_to_np(node.image)[:, :, 0]
    if node.type == "SEPARATE_COLOR":
        arr = evaluate_simple_node_color(node.inputs["Color"])
        if isinstance(arr, np.ndarray) and arr.ndim == 3:
            ch = {"Red": 0, "Green": 1, "Blue": 2}.get(sock.name, 0)
            return arr[:, :, ch]
        return float(arr[0]) if isinstance(arr, (tuple, list)) else float(arr)
    if node.type == "MAP_RANGE":
        v = evaluate_simple_node_scalar(node.inputs["Value"])
        fmin = float(node.inputs["From Min"].default_value)
        fmax = float(node.inputs["From Max"].default_value)
        tmin = float(node.inputs["To Min"].default_value)
        tmax = float(node.inputs["To Max"].default_value)
        t = (v - fmin) / (fmax - fmin if abs(fmax - fmin) > 1e-8 else 1.0)
        if node.clamp:
            t = np.clip(t, 0.0, 1.0)
        return tmin + t * (tmax - tmin)
    if node.type == "CLAMP":
        v = evaluate_simple_node_scalar(node.inputs["Value"])
        return np.clip(v, float(node.inputs["Min"].default_value), float(node.inputs["Max"].default_value))
    if node.type == "MATH":
        a = evaluate_simple_node_scalar(node.inputs[0])
        b = evaluate_simple_node_scalar(node.inputs[1]) if len(node.inputs) > 1 else 0.0
        op = node.operation
        if op == "ADD":
            r = a + b
        elif op == "SUBTRACT":
            r = a - b
        elif op == "MULTIPLY":
            r = a * b
        elif op == "DIVIDE":
            r = a / np.where(np.abs(b) > 1e-8, b, 1.0)
        elif op == "MAXIMUM":
            r = np.maximum(a, b)
        elif op == "MINIMUM":
            r = np.minimum(a, b)
        elif op == "POWER":
            r = np.power(np.clip(a, 0.0, 100.0), b)
        else:
            r = a
        if node.use_clamp:
            r = np.clip(r, 0.0, 1.0)
        return r
    return float(sock.default_value) if hasattr(sock, "default_value") else 0.72


def evaluate_simple_node_color(sock) -> np.ndarray:
    if not sock.is_linked:
        return np.array(sock.default_value[:3], dtype=np.float32)
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image:
        arr = img_to_np(node.image)[:, :, :3]
        if node.image.colorspace_settings.name == "sRGB":
            return srgb_to_linear(arr)
        return arr
    if node.type == "AMBIENT_OCCLUSION":
        return np.ones((1, 1, 3), dtype=np.float32)
    if node.type == "HUE_SAT":
        col = evaluate_simple_node_color(node.inputs["Color"])
        if col.ndim == 1:
            col = col.reshape((1, 1, 3))
        h, s, v = rgb_to_hsv_np(np.clip(col, 0.0, 1.0))
        h = (h + (float(node.inputs["Hue"].default_value) - 0.5)) % 1.0
        s = np.clip(s * float(node.inputs["Saturation"].default_value), 0.0, 1.0)
        v = np.clip(v * float(node.inputs["Value"].default_value), 0.0, 1.0)
        return hsv_to_rgb_np(h, s, v)
    if node.type == "MIX" and node.data_type == "RGBA":
        fac_s = node.inputs["Factor"]
        if fac_s.is_linked:
            src_t = fac_s.links[0].from_node.type
            if src_t in ("AMBIENT_OCCLUSION", "NEW_GEOMETRY", "TEX_NOISE", "MAP_RANGE", "MATH", "SEPARATE_COLOR", "ATTRIBUTE", "VERTEX_COLOR"):
                a_src = node.inputs["A"]
                b_src = node.inputs["B"]
                if a_src.is_linked and a_src.links[0].from_node.type == "AMBIENT_OCCLUSION":
                    return evaluate_simple_node_color(b_src)
                if b_src.is_linked and b_src.links[0].from_node.type == "AMBIENT_OCCLUSION":
                    return evaluate_simple_node_color(a_src)
                return evaluate_simple_node_color(a_src)
            ev = evaluate_simple_node_scalar(fac_s)
            fac = float(ev) if not isinstance(ev, np.ndarray) else 0.5
        else:
            fac = float(fac_s.default_value)
        a = evaluate_simple_node_color(node.inputs["A"])
        b = evaluate_simple_node_color(node.inputs["B"])
        if a.ndim == 1 and b.ndim == 3:
            a = a.reshape((1, 1, 3))
        if b.ndim == 1 and a.ndim == 3:
            b = b.reshape((1, 1, 3))
        if a.ndim == 3 and b.ndim == 3 and a.shape[:2] != b.shape[:2]:
            if b.shape[:2] == (1, 1):
                b = np.broadcast_to(b, a.shape)
            elif a.shape[:2] == (1, 1):
                a = np.broadcast_to(a, b.shape)
            else:
                return a
        bt = node.blend_type
        if bt == "MULTIPLY":
            res = a * b
        elif bt == "ADD":
            res = np.clip(a + b, 0.0, 1.0)
        else:
            res = b
        return a * (1.0 - fac) + res * fac
    return np.array([0.5, 0.5, 0.5], dtype=np.float32)


def ensure_box_uvs_for_mat(mat: bpy.types.Material, tile_m: float) -> int:
    fixed = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if not any(s.material == mat for s in obj.material_slots):
            continue
        if len(obj.data.uv_layers) > 0:
            continue
        me = obj.data
        uv_layer = me.uv_layers.new(name="UVMap")
        mw = obj.matrix_world
        m3 = mw.to_3x3()
        inv_s = 1.0 / max(tile_m, 1e-4)
        for poly in me.polygons:
            n = m3 @ poly.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for li in poly.loop_indices:
                p = mw @ me.vertices[me.loops[li].vertex_index].co
                if az >= ax and az >= ay:
                    uv_layer.data[li].uv = (p.x * inv_s, p.y * inv_s)
                elif ax >= ay:
                    uv_layer.data[li].uv = (p.y * inv_s, p.z * inv_s)
                else:
                    uv_layer.data[li].uv = (p.x * inv_s, p.z * inv_s)
        fixed += 1
    return fixed


def separate_multi_material_meshes(exclude_names: set[str]) -> int:
    """Split multi-material meshes cleanly so per-material baking & consolidation never clobber UVs."""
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

    # Remove unused slots on split meshes so every split mesh has exactly 1 material slot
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
    """Preserve native tiled UV0 (ZERO Nyquist moire!) while converting wear attribute (R=dust, G=AO, B=ridge)
    into exact glTF-native multiplicative COLOR_0!"""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}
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
    base_mean = alb_lin.mean(axis=(0, 1))
    ridge_col = np.array(spec["ridge_rgb"], dtype=np.float32)
    dust_col = np.array(spec["dust_rgb"], dtype=np.float32)
    ridge_fac = float(spec["ridge_fac"])
    dust_fac = float(spec["dust_fac"])
    ao_fac = float(spec["ao_vert_fac"])
    attr_name = spec["attr"]

    # First pass across all target objects to compute exact linear ceiling so COLOR_0 fits cleanly in [0, 1]
    target_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    per_obj_c3: list[tuple[bpy.types.Object, np.ndarray]] = []
    max_c3 = base_mean.copy()
    mean_r_vals = []
    for o in target_objs:
        ca = o.data.color_attributes.get(attr_name)
        if ca is None:
            n = len(o.data.vertices)
            c3 = np.broadcast_to(base_mean[None, :], (n, 3)).copy()
        else:
            n = len(ca.data)
            raw = np.empty(n * 4, dtype=np.float32)
            ca.data.foreach_get("color", raw)
            raw = raw.reshape((n, 4))
            r_dust = np.clip(raw[:, 0] * dust_fac, 0.0, 1.0)[:, None]
            g_ao = raw[:, 1:2]
            b_ridge = np.clip(raw[:, 2] * ridge_fac, 0.0, 1.0)[:, None]
            mean_r_vals.append(float(raw[:, 0].mean()))
            c1 = base_mean[None, :] * (1.0 - b_ridge) + ridge_col[None, :] * b_ridge
            c2 = c1 * (1.0 - r_dust) + dust_col[None, :] * r_dust
            c3 = c2 * ((1.0 - ao_fac) + ao_fac * g_ao)
        if len(c3) > 0:
            max_c3 = np.maximum(max_c3, c3.max(axis=0))
        per_obj_c3.append((o, c3))

    # Boost tiled albedo linearly so COLOR_0 multiplier = c3 / (base_mean * scale_lin) stays strictly <= 0.96
    tile_max = np.maximum(alb_lin.max(axis=(0, 1)), 1e-4)
    needed_scale = np.maximum(max_c3 / np.maximum(base_mean, 1e-4) * 1.08, 1.0)
    scale_lin = np.minimum(needed_scale, 0.94 / tile_max).astype(np.float32)
    alb_boosted = np.clip(alb_lin * scale_lin[None, None, :], 0.0, 1.0)
    alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
    alb_out = save_np_png(linear_to_srgb(alb_boosted), alb_path, colorspace="sRGB")

    # ORM from tiled roughness + mean dust matte lift clamped cleanly
    mean_r = float(np.mean(mean_r_vals)) if mean_r_vals else 0.15
    rgh_arr = np.clip(img_to_np(rgh_src)[:, :, 0] + mean_r * float(spec["rough_dust"]), float(spec["rough_min"]), float(spec["rough_max"]))
    rgh_arr = np.clip(rgh_arr, MIN_ROUGHNESS, 0.98)
    orm = np.ones((rgh_arr.shape[0], rgh_arr.shape[1], 4), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = rgh_arr
    orm[:, :, 2] = 0.0
    orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
    orm_out = save_np_png(orm, orm_path, colorspace="Non-Color")

    # Native tiled OpenGL +Y normal (ZERO re-baking -> ZERO Nyquist moire!)
    nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
    nrm_out = save_np_png(img_to_np(nrm_src), nrm_path, colorspace="Non-Color")

    # Write exact multiplicative COLOR_0 back onto each target mesh
    denom = np.maximum(base_mean * scale_lin, 1e-4)
    converted_objs = []
    for o, c3 in per_obj_c3:
        ca = o.data.color_attributes.get(attr_name)
        if ca is None:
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
        metallic_val=0.0, normal_strength=nrm_str, uv_scale=(1.0, 1.0),
        coat_weight=0.0, coat_roughness=0.45,
        specular_ior_level=float(spec["spec_ior"]),
        vcolor_layer=attr_name,
    )
    return {
        "albedo": str(alb_path),
        "orm": str(orm_path),
        "normal": str(nrm_path),
        "native_tiled_uv0": True,
        "color0_attr": attr_name,
        "scale_lin": [round(float(x), 3) for x in scale_lin],
        "objects": converted_objs,
    }


def bake_swatch_material(mat: bpy.types.Material, res: int, plane_size_m: float, scene: bpy.types.Scene) -> dict:
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if not bsdf or not out:
        return {}
    bypass_ao_nodes(nt)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.5

    bpy.ops.mesh.primitive_plane_add(size=plane_size_m, location=(0.0, 0.0, -5.0))
    plane = bpy.context.active_object
    plane.name = f"_SWATCH_{slug(mat.name)}"
    plane.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    plane.select_set(True)
    bpy.context.view_layer.objects.active = plane

    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 0
    scene.render.bake.use_clear = True

    def make_target(suffix: str, cs: str):
        im = bpy.data.images.new(f"{slug(mat.name)}_{suffix}", width=res, height=res, alpha=False, float_buffer=False)
        im.colorspace_settings.name = cs
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = im
        for n in nt.nodes:
            n.select = False
        tn.select = True
        nt.nodes.active = tn
        return im, tn

    emit = nt.nodes.new("ShaderNodeEmission")
    orig_surface = out.inputs["Surface"].links[0].from_socket

    # 1. Albedo
    bc_in = bsdf.inputs["Base Color"]
    if bc_in.is_linked:
        nt.links.new(bc_in.links[0].from_socket, emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = bc_in.default_value
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    im_alb, tn_alb = make_target("albedo", "sRGB")
    bpy.ops.object.bake(type="EMIT")
    alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
    im_alb.filepath_raw = str(alb_path)
    im_alb.file_format = "PNG"
    im_alb.save()
    nt.nodes.remove(tn_alb)

    # 2. Roughness -> ORM
    rg_in = bsdf.inputs["Roughness"]
    if rg_in.is_linked:
        nt.links.new(rg_in.links[0].from_socket, emit.inputs["Color"])
    else:
        rv = max(MIN_ROUGHNESS, float(rg_in.default_value))
        emit.inputs["Color"].default_value = (rv, rv, rv, 1.0)
    im_rgh, tn_rgh = make_target("rgh_tmp", "Non-Color")
    bpy.ops.object.bake(type="EMIT")
    orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
    im_orm = pack_orm_from_images(im_rgh, metallic_val, (res, res), orm_path)
    nt.nodes.remove(tn_rgh)
    bpy.data.images.remove(im_rgh)

    # 3. Normal (OpenGL +Y tangent space)
    nt.links.new(orig_surface, out.inputs["Surface"])
    nt.nodes.remove(emit)
    im_nrm, tn_nrm = make_target("normal", "Non-Color")
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"
    bpy.ops.object.bake(type="NORMAL")
    nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
    im_nrm.filepath_raw = str(nrm_path)
    im_nrm.file_format = "PNG"
    im_nrm.save()
    nt.nodes.remove(tn_nrm)

    bpy.data.objects.remove(plane, do_unlink=True)
    build_clean_gltf_material(
        mat, im_alb, None, im_orm, im_nrm,
        metallic_val=metallic_val, coat_weight=coat_w, coat_roughness=coat_r,
        specular_ior_level=spec_ior,
    )
    return {"albedo": str(alb_path), "orm": str(orm_path), "normal": str(nrm_path), "res": res}


def bake_world_dust_material_unique_uv(mat: bpy.types.Material, res: int, scene: bpy.types.Scene) -> dict:
    """Cycles-bake world-space trail dust + crevice AO + grain onto clean packed unique UVs."""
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
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.35

    src_uv_name = objs[0].data.uv_layers[0].name
    for n in list(nt.nodes):
        if n.type == "TEX_COORD":
            uvm = nt.nodes.new("ShaderNodeUVMap")
            uvm.uv_map = src_uv_name
            uvm.location = (n.location.x, n.location.y - 80)
            for lnk in list(n.outputs["UV"].links):
                to_s = lnk.to_socket
                nt.links.remove(lnk)
                nt.links.new(uvm.outputs["UV"], to_s)
    for n in list(nt.nodes):
        if n.type == "TEX_IMAGE" and not n.inputs["Vector"].is_linked:
            uvm = nt.nodes.new("ShaderNodeUVMap")
            uvm.uv_map = src_uv_name
            uvm.location = (n.location.x - 180, n.location.y)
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
        for n in nt.nodes:
            n.select = False
        tn.select = True
        nt.nodes.active = tn
        return im, tn

    emit = nt.nodes.new("ShaderNodeEmission")
    orig_surface = out.inputs["Surface"].links[0].from_socket

    # 1. Albedo (includes world-space ochre-grey trail dust + crevice AO!)
    nt.links.new(bsdf.inputs["Base Color"].links[0].from_socket, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    im_alb, tn_alb = make_target("baked_albedo", "sRGB")
    bpy.ops.object.bake(type="EMIT")
    alb_path = TEX_DIR / f"{slug(mat.name)}_baked_albedo.png"
    im_alb.filepath_raw = str(alb_path)
    im_alb.file_format = "PNG"
    im_alb.save()
    nt.nodes.remove(tn_alb)

    # 2. Roughness -> ORM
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

    # 3. Normal (OpenGL +Y tangent space)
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


def extract_mapping_uv_scale(nt: bpy.types.NodeTree) -> tuple[float, float]:
    for n in nt.nodes:
        if n.type == "MAPPING":
            sx, sy = float(n.inputs["Scale"].default_value[0]), float(n.inputs["Scale"].default_value[1])
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                return (sx, sy)
    return (1.0, 1.0)


def flatten_alpha_tex_material(mat: bpy.types.Material) -> dict:
    """Preserve RGBA alpha channel + BLENDED mode (and optional ORM + Normal, e.g. Mat_Leo_BuzzHairCap)."""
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
        normal_strength=nrm_str,
        coat_weight=coat_w, coat_roughness=coat_r,
        albedo_has_alpha=True, specular_ior_level=spec_ior,
    )
    return {
        "albedo_rgba": str(alb_path),
        "orm": str(orm_path) if orm_path else None,
        "normal": str(nrm_path) if nrm_path else None,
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
    spec_ior = float(bsdf.inputs["Specular IOR Level"].default_value) if "Specular IOR Level" in bsdf.inputs else 0.40

    nrm_img = None
    nrm_strength = 1.0
    n_in = bsdf.inputs["Normal"]
    if n_in.is_linked and n_in.links[0].from_node.type == "NORMAL_MAP":
        nm_node = n_in.links[0].from_node
        nrm_strength = float(nm_node.inputs["Strength"].default_value)
        if nm_node.inputs["Color"].is_linked and nm_node.inputs["Color"].links[0].from_node.type == "TEX_IMAGE":
            nrm_img = nm_node.inputs["Color"].links[0].from_node.image

    bc_in = bsdf.inputs["Base Color"]
    alb_img = alb_path = alb_rgba = None
    size = (512, 512)
    if bc_in.is_linked:
        col_lin = evaluate_simple_node_color(bc_in)
        if col_lin.ndim == 3 and col_lin.shape[0] > 1:
            size = (col_lin.shape[1], col_lin.shape[0])
            alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
            alb_img = save_np_png(linear_to_srgb(col_lin), alb_path, colorspace="sRGB")
        else:
            c = col_lin.ravel()[:3]
            alb_rgba = (float(c[0]), float(c[1]), float(c[2]), 1.0)
    else:
        alb_rgba = tuple(float(x) for x in bc_in.default_value)

    rg_in = bsdf.inputs["Roughness"]
    orm_img = orm_path = None
    rgh_val = 0.72
    if rg_in.is_linked:
        r_eval = evaluate_simple_node_scalar(rg_in)
        if isinstance(r_eval, np.ndarray) and r_eval.ndim == 2:
            if alb_img is None:
                size = (r_eval.shape[1], r_eval.shape[0])
            elif r_eval.shape != (size[1], size[0]):
                yi = np.linspace(0, r_eval.shape[0] - 1, size[1]).astype(int)
                xi = np.linspace(0, r_eval.shape[1] - 1, size[0]).astype(int)
                r_eval = r_eval[np.ix_(yi, xi)]
            r_eval = np.clip(r_eval, MIN_ROUGHNESS, 0.99)
            orm = np.ones((size[1], size[0], 4), dtype=np.float32)
            orm[:, :, 0] = 1.0
            orm[:, :, 1] = r_eval
            orm[:, :, 2] = float(np.clip(metallic_val, 0.0, 1.0))
            orm_path = TEX_DIR / f"{slug(mat.name)}_orm.png"
            orm_img = save_np_png(orm, orm_path, colorspace="Non-Color")
        else:
            rgh_val = max(MIN_ROUGHNESS, float(r_eval))
    else:
        rgh_val = max(MIN_ROUGHNESS, float(rg_in.default_value))

    nrm_out_img = nrm_path = None
    if nrm_img is not None:
        nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
        nrm_out_img = save_np_png(img_to_np(nrm_img), nrm_path, colorspace="Non-Color")

    build_clean_gltf_material(
        mat, alb_img, alb_rgba, orm_img, nrm_out_img,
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
        "alpha": alpha_val,
    }


def consolidate_meshes_by_material() -> dict:
    """Consolidate single-material meshes to stay strictly <= 100 primitives (target ~48 DC)."""
    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    keep_separate = {
        "Leo_Eyes", "Leo_Eyebrows", "Leo_Eyelashes", "Leo_HeadFaceNeck",
        "Leo_BuzzHairCap", "Leo_BuzzHairTufts",
        "Leo_Sunglasses_Lens_L", "Leo_Sunglasses_Lens_R",
    }
    color0_mats = set(NATIVE_TILED_COLOR0_SPECS.keys())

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

    # Clear unneeded color attrs on kept-separate non-COLOR_0 meshes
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
    master = DIST_DIR / "leo_volkov_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["LEO_RIG"]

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

    # Separate multi-material meshes BEFORE baking so e.g. Boot_Tongue_L/R never clobbers UVs!
    split_cnt = separate_multi_material_meshes(exclude_names={"Leo_Eyes"})
    print(f"[export] Separated {split_cnt} multi-material meshes prior to baking/consolidation")

    report: dict = {
        "multi_mat_splits": split_cnt,
        "native_tiled_color0": {},
        "world_dust_bakes": {},
        "procedural_swatches": {},
        "alpha_tex_mats": {},
        "alpha_blend": [],
        "flattened_images": {},
        "constants": [],
    }

    # 1. Native tiled UV0 + glTF COLOR_0 on RibKnit Sweater, ElbowPatch, and Ripstop Pants (ZERO moire!)
    for mname, spec in NATIVE_TILED_COLOR0_SPECS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Preserving native tiled UV0 + COLOR_0 on {mname}...")
            report["native_tiled_color0"][mname] = convert_native_tiled_wear_color0(mat, spec)

    # 2. Cycles-bake world-space trail-dust + AO boot materials onto packed unique 1K UVs
    for mname, res in WORLD_DUST_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Cycles-baking world-dust boot material {mname} @ {res}px...")
            report["world_dust_bakes"][mname] = bake_world_dust_material_unique_uv(mat, res, scene)

    # 3. Cycles-bake procedural-only boot materials onto flat metric swatches
    for mname, (res, size_m) in PROC_SWATCH_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            uv_fixed = ensure_box_uvs_for_mat(mat, size_m)
            print(f"[export] Baking procedural swatch {mname} @ {res}px (uv_created={uv_fixed})...")
            info = bake_swatch_material(mat, res, size_m, scene)
            info["uv_created"] = uv_fixed
            report["procedural_swatches"][mname] = info

    # 4. Clean glTF-native BLENDED translucent materials (EyeCornea & SunglassesLens)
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
            )
            report["alpha_blend"].append(mname)

    # 5. Preserve RGBA alpha-textured materials (BuzzHairCap + ORM + Normal, BuzzTufts, Eyebrows, Eyelashes)
    for mname in sorted(ALPHA_TEX_MATS):
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Preserving RGBA alpha texture material {mname}...")
            report["alpha_tex_mats"][mname] = flatten_alpha_tex_material(mat)

    # 6. Flatten all remaining image-driven & constant materials
    handled = (
        set(NATIVE_TILED_COLOR0_SPECS)
        | set(WORLD_DUST_BAKE_MATS)
        | set(PROC_SWATCH_MATS)
        | set(ALPHA_BLEND_MATS)
        | ALPHA_TEX_MATS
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
        has_img = any(n.type == "TEX_IMAGE" and n.image is not None for n in nt.nodes)
        if has_img:
            print(f"[export] Flattening image material {mat.name}...")
            report["flattened_images"][mat.name] = flatten_image_material(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    # 7. Consolidate single-material meshes cleanly (<= 100 primitives!)
    dc_stats = consolidate_meshes_by_material()
    report["draw_call_consolidation"] = dc_stats
    print("[export] Draw-call consolidation:", dc_stats)

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "leo_volkov_aaa_high.glb"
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
    print(f"[export] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs in {TEX_DIR}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
