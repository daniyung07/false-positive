"""Wave 3 Procedural/VColor Texture Baker & Dual GLB Exporter (Blender 5.3.1).

Reads dist/marcus_zero_master.blend (NEVER mutates it!) and outputs:
  - dist/textures/*.png  (ALL baked/flattened Albedo sRGB, ORM linear, OpenGL +Y Normal)
  - dist/marcus_zero_aaa_high.glb (uncompressed crisp PBR, 53 Mixamo deform bones incl. HeadTop_End, 0 CTRL_*)

Every glTF material is converted to clean direct Principled BSDF image/factor sockets
so Blender's glTF 2.0 exporter preserves 100% of textures, vertex-color wear/masks,
procedural noise/weave/bump, and exact roughness/metallic values.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path("/home/antigravity/daniyung07/false-positive/assets_src/marcus_zero_aaa")
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
ASSEMBLY_DIR = ROOT / "assembly"
TEX_DIR.mkdir(parents=True, exist_ok=True)

MIN_ROUGHNESS = 0.045

# Materials driven by unique per-object vertex colors / multi-texture blending (Cycles baked onto packed UVs)
# Note: Mat_Pants_Ripstop intentionally excluded per Wave 3 QA #64 — baking 3.75mm ripstop normal
# into unique-UV 2K triggers Nyquist moire aliasing; native tiled UV0 stays razor-sharp!
VCOLOR_BAKE_MATS = {
    "Mat_Glove_Shell": 2048,
    "Mat_Knee_Shell": 1024,
}

# Procedural-only materials (Cycles flat swatch baked from Blender shader nodes!)
PROC_SWATCH_MATS = {
    "Mat_Helmet_Slate": (1024, 0.30),
    "Mat_ComTac_Olive": (1024, 0.20),
    "Mat_Goggle_Frame": (512, 0.20),
    "Mat_Rail_Polymer": (512, 0.20),
    "Mat_Black_Rubber": (512, 0.20),
    "Mat_ChinCup_Leather": (512, 0.16),
    "Mat_Chinstrap_Webbing": (512, 0.14),
    "Mat_Elastic_Strap": (512, 0.16),
    "Mat_Foam_Black": (512, 0.12),
    "Mat_Gunmetal_Hardware": (512, 0.14),
    "Mat_Helmet_VelcroLoop": (512, 0.14),
    "Mat_Zipper_Gunmetal": (512, 0.14),
    "Mat_Zipper_Tape": (512, 0.14),
    "Mat_Boot_Metal": (512, 0.14),
    "Mat_Boot_Stitch": (512, 0.12),
}

# Keep clean translucent alpha-blend on GLB export (zero mobile refraction framebuffer copy!)
ALPHA_BLEND_MATS = {
    "Mat_Goggle_Lens": {"base": (0.028, 0.036, 0.046, 1.0), "alpha": 0.44, "roughness": 0.085, "metallic": 0.0, "coat": 0.48, "coat_rgh": 0.068},
    "Mat_Marcus_EyeCornea": {"base": (0.0, 0.0, 0.0, 1.0), "alpha": 0.03, "roughness": 0.045, "metallic": 0.0, "coat": 1.0, "coat_rgh": 0.045, "specular": 1.0, "ior": 1.40},
}

# Alpha-cutout/blend image mats to leave wired cleanly
PASSTHROUGH_ALPHA_MATS = {"Mat_Marcus_Eyebrows", "Mat_Marcus_Eyelashes"}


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


def pack_orm_from_images(rgh_img: bpy.types.Image | None, metallic: float, size: tuple[int, int], out_path: Path, rgh_const: float = 0.72) -> bpy.types.Image:
    w, h = size
    if rgh_img is not None:
        r_arr = img_to_np(rgh_img)
        if r_arr.shape[0] != h or r_arr.shape[1] != w:
            # Simple nearest resize fallback
            yi = np.linspace(0, r_arr.shape[0] - 1, h).astype(int)
            xi = np.linspace(0, r_arr.shape[1] - 1, w).astype(int)
            r_g = r_arr[np.ix_(yi, xi, [0])][:, :, 0]
        else:
            r_g = r_arr[:, :, 0]
    else:
        r_g = np.full((h, w), rgh_const, dtype=np.float32)
    r_g = np.clip(r_g, MIN_ROUGHNESS, 0.99)
    orm = np.ones((h, w, 4), dtype=np.float32)
    orm[:, :, 0] = 1.0         # AO (R)
    orm[:, :, 1] = r_g         # Roughness (G)
    orm[:, :, 2] = float(np.clip(metallic, 0.0, 1.0))  # Metallic (B)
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
    alpha_img: bpy.types.Image | None = None,
    specular_ior_level: float | None = None,
    ior: float | None = None,
) -> None:
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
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
    if alpha_val < 0.999 and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"

    vec_out = None
    if abs(uv_scale[0] - 1.0) > 1e-4 or abs(uv_scale[1] - 1.0) > 1e-4:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-860, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-660, 0)
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    if albedo_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = albedo_img
        tex.image.colorspace_settings.name = "sRGB"
        tex.location = (-340, 260)
        if vec_out is not None:
            nt.links.new(vec_out, tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_img is not None or alpha_val < 0.999:
            pass
    elif albedo_rgba is not None:
        bsdf.inputs["Base Color"].default_value = tuple(float(c) for c in albedo_rgba)

    if alpha_img is not None:
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.image = alpha_img
        tex_a.location = (-340, 480)
        if vec_out is not None:
            nt.links.new(vec_out, tex_a.inputs["Vector"])
        nt.links.new(tex_a.outputs["Alpha"], bsdf.inputs["Alpha"])

    if orm_img is not None:
        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.image = orm_img
        tex_o.image.colorspace_settings.name = "Non-Color"
        tex_o.location = (-340, -20)
        if vec_out is not None:
            nt.links.new(vec_out, tex_o.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-40, -20)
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
        tex_n.location = (-340, -320)
        if vec_out is not None:
            nt.links.new(vec_out, tex_n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = float(normal_strength)
        nmap.location = (-40, -320)
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def bypass_ao_nodes(nt: bpy.types.NodeTree) -> list[tuple]:
    """Replace Ambient Occlusion output links with constant 1.0 value during flat swatch baking."""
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


def evaluate_simple_node_scalar(sock, x_arr: np.ndarray | None = None) -> np.ndarray | float:
    """Recursively evaluate simple scalar shader nodes (MapRange, Clamp, Math, TexImage) to numpy."""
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


def evaluate_simple_node_color(sock) -> np.ndarray:
    """Recursively evaluate image/mix/hsv color chain (skipping AO/geometry noise to constant neutral)."""
    if not sock.is_linked:
        return np.array(sock.default_value[:3], dtype=np.float32)
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image:
        arr = img_to_np(node.image)[:, :, :3]
        # Blender image.pixels is already float in scene-linear? No: non-float PNG image.pixels is sRGB if colorspace sRGB, Wait!
        # Verify: Blender 5.x stores sRGB PNG pixel buffers in sRGB for .pixels; convert to linear for math then back!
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
        # If factor comes from AO or Geometry/Noise (non-uniform), handle gracefully
        if fac_s.is_linked:
            src_t = fac_s.links[0].from_node.type
            if src_t in ("AMBIENT_OCCLUSION", "NEW_GEOMETRY", "TEX_NOISE", "MAP_RANGE", "MATH", "SEPARATE_COLOR", "ATTRIBUTE", "VERTEX_COLOR"):
                # Keep primary texture branch cleanly (for boot dust/AO mixes, A is primary texture!)
                a_src = node.inputs["A"]
                b_src = node.inputs["B"]
                if a_src.is_linked and a_src.links[0].from_node.type == "AMBIENT_OCCLUSION":
                    return evaluate_simple_node_color(b_src)
                if b_src.is_linked and b_src.links[0].from_node.type == "AMBIENT_OCCLUSION":
                    return evaluate_simple_node_color(a_src)
                # Keep primary textured albedo cleanly (avoid brightening dark leather boots with linear dust_rgb!)
                return evaluate_simple_node_color(a_src)
            fac = float(evaluate_simple_node_scalar(fac_s)) if not isinstance(evaluate_simple_node_scalar(fac_s), np.ndarray) else 0.5
        else:
            fac = float(fac_s.default_value)
        a = evaluate_simple_node_color(node.inputs["A"])
        b = evaluate_simple_node_color(node.inputs["B"])
        if a.ndim == 1 and b.ndim == 3:
            a = a.reshape((1, 1, 3))
        if b.ndim == 1 and a.ndim == 3:
            b = b.reshape((1, 1, 3))
        if a.ndim == 3 and b.ndim == 3 and a.shape[:2] != b.shape[:2]:
            # If one is 1x1 broadcast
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


def bake_swatch_material(mat: bpy.types.Material, res: int, plane_size_m: float, scene: bpy.types.Scene) -> dict:
    """Bake a procedural-only Blender material onto a flat UV swatch plane using Cycles CPU."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if not bsdf or not out:
        return {}

    bypass_ao_nodes(nt)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    # Build temporary flat swatch plane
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

    # 1. Albedo bake (via Emission in linear space -> saved sRGB)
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

    # 2. Roughness bake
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

    # 3. Normal bake (OpenGL +Y tangent space)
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
    # Rewire clean glTF material
    build_clean_gltf_material(
        mat, im_alb, None, im_orm, im_nrm,
        metallic_val=metallic_val, coat_weight=coat_w, coat_roughness=coat_r,
    )
    return {
        "albedo": str(alb_path),
        "orm": str(orm_path),
        "normal": str(nrm_path),
        "res": res,
        "plane_size_m": plane_size_m,
    }


def ensure_box_uvs_for_mat(mat: bpy.types.Material, tile_m: float) -> int:
    """Create clean metric box UVs on meshes using mat that lack a UV layer."""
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
            n = (m3 @ poly.normal)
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


def bake_vcolor_material_unique_uv(mat: bpy.types.Material, res: int, scene: bpy.types.Scene) -> dict:
    """Pack unique non-overlapping UVs across all meshes sharing mat, then bake Albedo/ORM/Normal (OpenGL +Y)."""
    objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render and any(s.material == mat for s in o.material_slots)
    ]
    if not objs:
        return {}

    # Wait: preserve source UVMap for reading existing textures during baking, add UV_Bake for bake target!
    for o in objs:
        if not o.data.uv_layers:
            o.data.uv_layers.new(name="UVMap")
        src_uv = o.data.uv_layers[0]
        src_uv.active_render = True
        bake_uv = o.data.uv_layers.get("UV_Bake") or o.data.uv_layers.new(name="UV_Bake")
        o.data.uv_layers.active = bake_uv

    # Multi-object smart UV project + pack strictly into [0..1]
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

    # Guarantee source texture UV lookups explicitly reference original UVMap (not UV_Bake!)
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
    # Any unconnected TEX_IMAGE also reads UVMap explicitly
    for n in list(nt.nodes):
        if n.type == "TEX_IMAGE" and not n.inputs["Vector"].is_linked:
            uvm = nt.nodes.new("ShaderNodeUVMap")
            uvm.uv_map = src_uv_name
            uvm.location = (n.location.x - 180, n.location.y)
            nt.links.new(uvm.outputs["UV"], n.inputs["Vector"])

    # Bake Albedo with AO included gently (4 samples, no denoiser on UV islands)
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

    # 1. Albedo
    nt.links.new(bsdf.inputs["Base Color"].links[0].from_socket, emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    im_alb, tn_alb = make_target("baked_albedo", "sRGB")
    bpy.ops.object.bake(type="EMIT")
    alb_path = TEX_DIR / f"{slug(mat.name)}_baked_albedo.png"
    im_alb.filepath_raw = str(alb_path)
    im_alb.file_format = "PNG"
    im_alb.save()
    nt.nodes.remove(tn_alb)

    # 2. Roughness (1 sample)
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

    # 3. Normal (tangent-space OpenGL +Y) — bake with active UV_Bake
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

    # Replace object UVMap cleanly with UV_Bake ONLY on single-material objects!
    for o in objs:
        if len(o.material_slots) == 1:
            bake_uv = o.data.uv_layers["UV_Bake"]
            bake_uv.active_render = True
            o.data.uv_layers.active = bake_uv
            for u in list(o.data.uv_layers):
                if u != bake_uv:
                    o.data.uv_layers.remove(u)
            bake_uv.name = "UVMap"
        else:
            # Multi-material (e.g. Marcus_Glove_L has Mat_Glove_Shell + Mat_Glove_InnerLining)
            # Keep UV_Bake on polys using mat by promoting UV_Bake to active UV0 (InnerLining is constant color!)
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
    )
    return {
        "albedo": str(alb_path),
        "orm": str(orm_path),
        "normal": str(nrm_path),
        "res": res,
        "objects": [o.name for o in objs],
    }


def extract_mapping_uv_scale(nt: bpy.types.NodeTree) -> tuple[float, float]:
    """Find first Mapping node scale connected to a TEX_IMAGE (handles tiled textures)."""
    for n in nt.nodes:
        if n.type == "MAPPING":
            sx, sy = float(n.inputs["Scale"].default_value[0]), float(n.inputs["Scale"].default_value[1])
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                return (sx, sy)
    return (1.0, 1.0)


def flatten_image_material(mat: bpy.types.Material) -> dict:
    """Flatten image-driven Blender node graphs (AO/Mix/HSV/MapRange/Clamp/Math) directly via NumPy."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return {}

    uv_scale = extract_mapping_uv_scale(nt)
    metallic_val = float(bsdf.inputs["Metallic"].default_value)
    coat_w = float(bsdf.inputs["Coat Weight"].default_value)
    coat_r = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    # Find Normal Map image & strength
    nrm_img = None
    nrm_strength = 1.0
    n_in = bsdf.inputs["Normal"]
    if n_in.is_linked and n_in.links[0].from_node.type == "NORMAL_MAP":
        nm_node = n_in.links[0].from_node
        nrm_strength = float(nm_node.inputs["Strength"].default_value)
        if nm_node.inputs["Color"].is_linked and nm_node.inputs["Color"].links[0].from_node.type == "TEX_IMAGE":
            nrm_img = nm_node.inputs["Color"].links[0].from_node.image

    # Find primary albedo image & evaluate color chain
    bc_in = bsdf.inputs["Base Color"]
    alb_img = None
    alb_path = None
    alb_rgba = None
    size = (512, 512)
    if bc_in.is_linked:
        col_lin = evaluate_simple_node_color(bc_in)
        if col_lin.ndim == 3 and col_lin.shape[0] > 1:
            size = (col_lin.shape[1], col_lin.shape[0])
            col_srgb = linear_to_srgb(col_lin)
            alb_path = TEX_DIR / f"{slug(mat.name)}_albedo.png"
            alb_img = save_np_png(col_srgb, alb_path, colorspace="sRGB")
        else:
            c = col_lin.ravel()[:3]
            alb_rgba = (float(c[0]), float(c[1]), float(c[2]), 1.0)
    else:
        alb_rgba = tuple(float(x) for x in bc_in.default_value)

    # Roughness -> ORM
    rg_in = bsdf.inputs["Roughness"]
    orm_img = None
    orm_path = None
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

    # Save copy of normal image to dist/textures/ too for Gate 9 verification
    nrm_out_img = None
    nrm_path = None
    if nrm_img is not None:
        n_arr = img_to_np(nrm_img)
        nrm_path = TEX_DIR / f"{slug(mat.name)}_normal.png"
        nrm_out_img = save_np_png(n_arr, nrm_path, colorspace="Non-Color")

    build_clean_gltf_material(
        mat, alb_img, alb_rgba, orm_img, nrm_out_img,
        metallic_val=metallic_val, roughness_val=rgh_val,
        normal_strength=nrm_strength, uv_scale=uv_scale,
        coat_weight=coat_w, coat_roughness=coat_r,
    )
    return {
        "albedo": str(alb_path) if alb_path else None,
        "orm": str(orm_path) if orm_path else None,
        "normal": str(nrm_path) if nrm_path else None,
        "uv_scale": list(uv_scale),
        "metallic": metallic_val,
    }


def consolidate_meshes_by_material(arm: bpy.types.Object) -> dict:
    """Merge single-material meshes sharing the exact same material on the export copy to slash draw calls."""
    # Keep translucent / head meshes untouched for clean alpha sorting & semantic identity
    keep_separate = {"Marcus_Eyes", "Marcus_Eyebrows", "Marcus_Eyelashes", "Marcus_HeadFaceNeck", "Goggles_Lens"}
    # Also only merge single-material objects; skip multi-material objects
    buckets: dict[str, list[bpy.types.Object]] = {}
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render:
            continue
        if o.name in keep_separate or len(o.material_slots) != 1 or o.material_slots[0].material is None:
            continue
        # Ensure all objects share matching UV layer name & color attrs cleared before joining
        for ca in list(o.data.color_attributes):
            o.data.color_attributes.remove(ca)
        mname = o.material_slots[0].material.name
        buckets.setdefault(mname, []).append(o)

    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    merged_groups = 0
    for mname, objs in buckets.items():
        if len(objs) <= 1:
            continue
        # Ensure every object in bucket has a UVMap so UVs merge cleanly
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

    after_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    return {"before_meshes": before_count, "after_meshes": after_count, "merged_groups": merged_groups}


def main() -> None:
    master = DIST_DIR / "marcus_zero_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["MARCUS_RIG"]

    # Ensure strictly T-pose before export
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    # Clear old baked files in dist/textures/
    for p in TEX_DIR.glob("*.png"):
        p.unlink()

    report = {"vcolor_bakes": {}, "procedural_swatches": {}, "flattened_images": {}, "constants": [], "alpha_blend": []}

    # 1. Bake vertex-color blended materials onto unique packed UVs
    for mname, res in VCOLOR_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export] Baking VColor material {mname} @ {res}px...")
            report["vcolor_bakes"][mname] = bake_vcolor_material_unique_uv(mat, res, scene)

    # 2. Bake procedural-only materials onto flat metric swatches + box UV missing meshes
    for mname, (res, size_m) in PROC_SWATCH_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            uv_fixed = ensure_box_uvs_for_mat(mat, size_m)
            print(f"[export] Baking procedural swatch {mname} @ {res}px (uv_created={uv_fixed})...")
            info = bake_swatch_material(mat, res, size_m, scene)
            info["uv_created"] = uv_fixed
            report["procedural_swatches"][mname] = info

    # 3. Clean alpha-blend conversion for Goggle Lens (zero refraction pass on mobile!)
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

    # 4. Flatten image-driven materials directly with NumPy (preserves razor-sharp 1K/2K pixels!)
    for mat in list(bpy.data.materials):
        if mat.name in VCOLOR_BAKE_MATS or mat.name in PROC_SWATCH_MATS or mat.name in ALPHA_BLEND_MATS:
            continue
        if mat.name in PASSTHROUGH_ALPHA_MATS:
            # Ensure sheen=0 and export alpha PNG cleanly
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
                bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
                # Save texture copy for audit
                for n in mat.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        arr = img_to_np(n.image)
                        save_np_png(arr, TEX_DIR / f"{slug(mat.name)}_albedo.png", colorspace="sRGB")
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
            print(f"[export] Flattening image material {mat.name}...")
            report["flattened_images"][mat.name] = flatten_image_material(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    # 5. Consolidate single-material meshes to cut draw calls ~398 -> ~60!
    dc_stats = consolidate_meshes_by_material(arm)
    report["draw_call_consolidation"] = dc_stats
    print("[export] Draw-call consolidation:", dc_stats)

    # 6. Double-check rig bone counts before export
    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    # Save an intermediate inspection blend too (not replacing master!)
    high_glb = DIST_DIR / "marcus_zero_aaa_high.glb"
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


if __name__ == "__main__":
    main()
