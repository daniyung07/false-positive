"""Shared v3.0 PBR Baking, RNM Micro-Normals, Cloth/Strap Sculpt & Skin/Eye/Boot Helpers (CHAR-04..CHAR-13).

Uses Blender 5.3.1 API + bundled NumPy (zero external pip installs required).
All normal maps stay OpenGL +Y; sheen_weight=0.0; roughness/coat_roughness >= 0.045.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# 1. Offline Quaternion Reoriented Normal Mapping (RNM) — CHAR-11
# ---------------------------------------------------------------------------

def rnm_blend_normal(base_rgb: np.ndarray, detail_rgb: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Blend OpenGL +Y base macro normal and tileable detail normal in [0,1] float32 via RNM (2012).

    t' = [tx, ty, tz + 1]
    u' = [-ux, -uy, uz]
    r  = normalize(t' * dot(t', u') - u' * t'_z), clamp rz >= 0
    """
    t = base_rgb.astype(np.float32) * 2.0 - 1.0
    u = detail_rgb.astype(np.float32) * 2.0 - 1.0
    u[..., 0] *= float(strength)
    u[..., 1] *= float(strength)
    u_len = np.sqrt(np.maximum(1e-8, np.sum(u * u, axis=-1, keepdims=True)))
    u = u / u_len

    tp = np.empty_like(t)
    tp[..., 0] = t[..., 0]
    tp[..., 1] = t[..., 1]
    tp[..., 2] = t[..., 2] + 1.0

    up = np.empty_like(u)
    up[..., 0] = -u[..., 0]
    up[..., 1] = -u[..., 1]
    up[..., 2] = u[..., 2]

    dot = np.sum(tp * up, axis=-1, keepdims=True)
    r = tp * dot - up * tp[..., 2:3]
    r[..., 2] = np.maximum(0.0, r[..., 2])
    r_len = np.sqrt(np.maximum(1e-8, np.sum(r * r, axis=-1, keepdims=True)))
    r = r / r_len
    return np.clip(r * 0.5 + 0.5, 0.0, 1.0)


def blender_img_to_np(img: bpy.types.Image) -> np.ndarray:
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape((h, w, 4))


def np_to_blender_img(arr_rgba: np.ndarray, name: str, colorspace: str = "Non-Color", filepath: Path | None = None) -> bpy.types.Image:
    h, w, c = arr_rgba.shape
    if c == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = arr_rgba
    else:
        rgba = arr_rgba.astype(np.float32)
    img = bpy.data.images.get(name)
    if img is not None and (img.size[0] != w or img.size[1] != h):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(name=name, width=w, height=h, alpha=(c == 4), float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).ravel())
    if filepath is not None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        img.filepath_raw = str(filepath)
        img.file_format = "PNG"
        img.save()
    img.pack()
    return img


# ---------------------------------------------------------------------------
# 2. glTF Material Output (Occlusion / Contact AO) Wiring — CHAR-09
# ---------------------------------------------------------------------------

def get_or_create_gltf_output_group() -> bpy.types.NodeTree:
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    if not any(s.name == "Occlusion" for s in grp.interface.items_tree):
        grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp


def wire_gltf_occlusion_image(mat: bpy.types.Material, ao_img: bpy.types.Image, uv_map_name: str | None = None) -> bool:
    """Attach Contact AO image strictly to glTF Material Output -> Occlusion (never darken Base Color!)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    # Avoid duplicating existing AO node
    old = nodes.get("V3_ContactAO_Tex")
    if old is not None:
        nodes.remove(old)
    old_uv = nodes.get("V3_ContactAO_UV")
    if old_uv is not None:
        nodes.remove(old_uv)
    old_gout = nodes.get("V3_glTF_MatOut")
    if old_gout is not None:
        nodes.remove(old_gout)

    tex = nodes.new("ShaderNodeTexImage")
    tex.name = "V3_ContactAO_Tex"
    tex.image = ao_img
    tex.image.colorspace_settings.name = "Non-Color"
    tex.extension = "CLIP"
    tex.location = (-280, -520)

    if uv_map_name:
        uvn = nodes.new("ShaderNodeUVMap")
        uvn.name = "V3_ContactAO_UV"
        uvn.uv_map = uv_map_name
        uvn.location = (-520, -520)
        links.new(uvn.outputs["UV"], tex.inputs["Vector"])

    grp = get_or_create_gltf_output_group()
    gout = nodes.new("ShaderNodeGroup")
    gout.name = "V3_glTF_MatOut"
    gout.node_tree = grp
    gout.location = (480, -280)
    links.new(tex.outputs["Color"], gout.inputs["Occlusion"])

    # Enforce hard sheen=0 and roughness/coat_roughness >= 0.045 invariants
    for n in nodes:
        if n.type == "BSDF_PRINCIPLED":
            if "Sheen Weight" in n.inputs:
                n.inputs["Sheen Weight"].default_value = 0.0
            if "Roughness" in n.inputs and not n.inputs["Roughness"].is_linked:
                n.inputs["Roughness"].default_value = max(0.045, float(n.inputs["Roughness"].default_value))
            if "Coat Roughness" in n.inputs and not n.inputs["Coat Roughness"].is_linked:
                n.inputs["Coat Roughness"].default_value = max(0.045, float(n.inputs["Coat Roughness"].default_value))
    return True


def enforce_albedo_clamp_and_roughness(
    mat: bpy.types.Material,
    albedo_lo_srgb: float = 30.0,
    albedo_hi_srgb: float = 238.0,
    rough_scale: float = 1.0,
    rough_bias: float = 0.0,
    rough_lo: float = 0.045,
    rough_hi: float = 0.96,
    is_metal: bool = False,
) -> None:
    """Safely clamp linked image Base Color / Roughness arrays offline (baked directly in PNG, exporter-safe!)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0

    # Clamp linked BaseColor image (skip alpha-cutout eyes/hair/eyebrows/badges if desired by caller)
    bc_inp = bsdf.inputs.get("Base Color")
    if bc_inp and bc_inp.is_linked:
        src = bc_inp.links[0].from_node
        if src.type == "TEX_IMAGE" and src.image is not None and src.image.size[0] > 0:
            arr = blender_img_to_np(src.image)
            rgb = arr[..., :3]
            if is_metal:
                lo, hi = 180.0 / 255.0, 255.0 / 255.0
                # Note: pixels in sRGB image loaded into Blender are stored in linear or sRGB depending on colorspace
                # Convert gently via clamp only when needed
            else:
                lo_lin = (albedo_lo_srgb / 255.0) ** 2.2
                hi_lin = (albedo_hi_srgb / 255.0) ** 2.2
                if src.image.colorspace_settings.name == "sRGB":
                    arr[..., :3] = np.clip(rgb, albedo_lo_srgb / 255.0, albedo_hi_srgb / 255.0)
                else:
                    arr[..., :3] = np.clip(rgb, lo_lin, hi_lin)
            src.image.pixels.foreach_set(arr.ravel())
            src.image.pack()

    r_inp = bsdf.inputs.get("Roughness")
    if r_inp and r_inp.is_linked:
        src = r_inp.links[0].from_node
        if src.type == "TEX_IMAGE" and src.image is not None and src.image.size[0] > 0:
            arr = blender_img_to_np(src.image)
            g = arr[..., :3] * rough_scale + rough_bias
            arr[..., :3] = np.clip(g, rough_lo, rough_hi)
            src.image.pixels.foreach_set(arr.ravel())
            src.image.pack()
    elif r_inp:
        r_inp.default_value = float(max(rough_lo, min(rough_hi, r_inp.default_value * rough_scale + rough_bias)))


# ---------------------------------------------------------------------------
# 3. Assembled 128-spp Contact AO Atlas Bake on Non-Overlapping UV_AO (CHAR-08)
# ---------------------------------------------------------------------------

def bake_assembled_contact_ao_per_group(
    mesh_objs: list[bpy.types.Object],
    out_dir: Path,
    ao_prefix: str = "hero_contact_ao",
    res: int = 960,
    samples: int = 96,
    distance: float = 0.16,
) -> dict:
    """Bake assembled Contact AO onto a clean non-overlapping UV_AO (TEXCOORD_1) atlas shared by macro opaque hero meshes.

    Pilot lessons (Marcus v5.0 -> v5.1):
    - Use res=960 (NOT 512/1024/2048!) so Blender 5.3.1's glTF exporter never duplicates the AO map into matching-size ORMs.
    - Exclude micro hardware/stitch/lace/translucent meshes so macro shells get clean texel coverage (zero black confetti).
    - Keep distance=0.14-0.18 m so open cloth/boots stay bright (p50 >= 0.78, mean >= 0.72, frac<=0.30 < 0.12).
    - Isolate shared materials on any skipped non-target mesh (<mat>_NoAO) so 0 prims ever fall back to TEXCOORD_0!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    # Filter macro opaque shells (exclude micro hardware/stitches/laces & translucent cards; keep Boot_Tongue!)
    skip_tokens = (
        "stitch", "bartack", "eyelet", "rivet", "lace", "zipper", "hardware",
        "cobra", "metal", "velcro", "pocketcavity", "trim", "piping", "strapkeeper",
        "foam", "inner", "lining", "cavity",
        "cornea", "eyelash", "eyebrow", "haircard", "gogglelens", "lens", "teeth",
    )
    target_objs = []
    skipped_objs = []
    for o in mesh_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        nl = o.name.lower()
        mats_l = " ".join(m.name.lower() for m in o.data.materials if m)
        is_mouth_tongue = ("tongue" in nl and "boot" not in nl)
        if is_mouth_tongue or any(t in nl or t in mats_l for t in skip_tokens) or len(o.data.polygons) == 0:
            skipped_objs.append(o)
            continue
        target_objs.append(o)

    if not target_objs:
        return {"ok": False, "reason": "no_target_meshes"}

    # Ensure unique UV_AO layer on every target mesh (preserving primary UVMap at index 0!)
    for o in target_objs:
        uvs = o.data.uv_layers
        if len(uvs) == 0:
            uvs.new(name="UVMap")
        uvs[0].name = "UVMap"
        uv_ao = uvs.get("UV_AO")
        if uv_ao is None:
            uv_ao = uvs.new(name="UV_AO")
        uvs.active = uv_ao
        uvs.active_render = uvs[0]

    # Smart-unwrap & pack UV_AO jointly across all target meshes (zero overlaps!)
    bpy.ops.object.select_all(action="DESELECT")
    for o in target_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = target_objs[0]

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.002, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, margin=0.0014)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Prepare single shared AO target image pre-filled pure white 1.0 (zero black gutter bleed!)
    ao_path = out_dir / f"{ao_prefix}_{res}.png"
    ao_img = bpy.data.images.get(f"{ao_prefix}_{res}")
    if ao_img is not None:
        bpy.data.images.remove(ao_img)
    ao_img = bpy.data.images.new(name=f"{ao_prefix}_{res}", width=res, height=res, alpha=False, float_buffer=False)
    ao_img.colorspace_settings.name = "Non-Color"
    ao_img.generated_color = (1.0, 1.0, 1.0, 1.0)
    white_buf = np.ones((res, res, 4), dtype=np.float32)
    ao_img.pixels.foreach_set(white_buf.ravel())

    # Collect unique materials on target meshes
    unique_mats = set()
    for o in target_objs:
        for slot in o.material_slots:
            if slot.material and slot.material.use_nodes:
                unique_mats.add(slot.material)

    # Shared-material UV_AO isolation: any skipped mesh missing UV_AO gets a cloned <mat>_NoAO so
    # Blender glTF export NEVER duplicates materials (.001) or binds occlusionTexture.texCoord = 0!
    cloned_no_ao: dict[str, bpy.types.Material] = {}
    isolated_slots = 0
    for o in skipped_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        has_uv_ao = o.data.uv_layers.get("UV_AO") is not None
        if has_uv_ao:
            continue
        for slot in o.material_slots:
            m = slot.material
            if m in unique_mats:
                if m.name not in cloned_no_ao:
                    dup = m.copy()
                    dup.name = f"{m.name}_NoAO"
                    cloned_no_ao[m.name] = dup
                slot.material = cloned_no_ao[m.name]
                isolated_slots += 1

    # Insert active bake target node on EVERY unique material on target meshes
    temp_nodes = []
    for mat in unique_mats:
        nt = mat.node_tree
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.name = "_TMP_AO_BAKE_TARGET"
        tn.image = ao_img
        for n in nt.nodes:
            n.select = False
        tn.select = True
        nt.nodes.active = tn
        temp_nodes.append((mat, tn))

    # Configure Cycles CPU AO bake via ShaderNodeAmbientOcclusion -> Emission (Blender 5.3.1 compatible; world.light_settings removed!)
    # Effective AO rays per texel = scene_samples * ao_node_samples (e.g. 8 * 12 = 96 spp, Denoise=OFF, margin=4 px)
    orig_engine = scene.render.engine
    orig_samples = scene.cycles.samples
    orig_denoise = scene.cycles.use_denoising
    scene_spp = max(1, min(8, samples // 12)) if samples >= 12 else 1
    ao_node_spp = max(4, samples // scene_spp)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = scene_spp
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 4
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.use_clear = False
    scene.render.bake.use_selected_to_active = False

    # Temporarily route Material Output -> Surface through ShaderNodeAmbientOcclusion(distance=distance) -> Emission
    saved_surfaces = []
    temp_ao_emit = []
    for mat, _tn in temp_nodes:
        nt = mat.node_tree
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out_n is None:
            out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_n is None:
            continue
        orig_sock = out_n.inputs["Surface"].links[0].from_socket if out_n.inputs["Surface"].is_linked else None
        saved_surfaces.append((nt, out_n, orig_sock))
        ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_n.name = "_TMP_AO_NODE"
        ao_n.samples = ao_node_spp
        ao_n.inside = False
        ao_n.only_local = False
        ao_n.inputs["Distance"].default_value = float(distance)
        em_n = nt.nodes.new("ShaderNodeEmission")
        em_n.name = "_TMP_AO_EMIT"
        em_n.inputs["Strength"].default_value = 1.0
        nt.links.new(ao_n.outputs["AO"], em_n.inputs["Color"])
        nt.links.new(em_n.outputs["Emission"], out_n.inputs["Surface"])
        temp_ao_emit.append((nt, ao_n, em_n))

    for o in target_objs:
        o.data.uv_layers.active = o.data.uv_layers["UV_AO"]

    try:
        bpy.ops.object.bake(type="EMIT")
    finally:
        for nt, out_n, orig_sock in saved_surfaces:
            if orig_sock is not None:
                nt.links.new(orig_sock, out_n.inputs["Surface"])
        for nt, ao_n, em_n in temp_ao_emit:
            if ao_n.name in nt.nodes:
                nt.nodes.remove(ao_n)
            if em_n.name in nt.nodes:
                nt.nodes.remove(em_n)

    # Gentle natural crevice shaping: keep open skin/cloth bright, real crevices 0.22-0.35
    arr = blender_img_to_np(ao_img)
    lum = arr[..., 0]
    ao_min = float(np.quantile(lum, 0.01))
    ao_p05 = float(np.quantile(lum, 0.05))
    ao_mean = float(np.mean(lum))
    ao_p95 = float(np.quantile(lum, 0.95))
    shaped = np.clip(np.power(np.clip(lum, 0.0, 1.0), 1.10), 0.22, 1.0)
    arr[..., 0] = shaped
    arr[..., 1] = shaped
    arr[..., 2] = shaped
    ao_img.pixels.foreach_set(arr.ravel())
    ao_img.filepath_raw = str(ao_path)
    ao_img.file_format = "PNG"
    ao_img.save()
    ao_img.pack()

    # Cleanup temp bake target nodes & wire glTF Material Output -> Occlusion (UV_AO = TEXCOORD_1)
    for mat, tn in temp_nodes:
        mat.node_tree.nodes.remove(tn)
        wire_gltf_occlusion_image(mat, ao_img, uv_map_name="UV_AO")

    # Restore primary UVMap active so Blender renders & BaseColor/Normal stay untouched on UV0
    for o in target_objs:
        o.data.uv_layers.active = o.data.uv_layers[0]
        o.data.uv_layers.active_render = o.data.uv_layers[0]

    scene.render.engine = orig_engine
    scene.cycles.samples = orig_samples
    scene.cycles.use_denoising = orig_denoise

    return {
        "ok": True,
        "ao_path": str(ao_path),
        "res": res,
        "samples": samples,
        "distance_m": distance,
        "target_meshes": len(target_objs),
        "skipped_meshes": len(skipped_objs),
        "isolated_no_ao_mats": len(cloned_no_ao),
        "isolated_no_ao_slots": isolated_slots,
        "target_materials": len(unique_mats),
        "raw_ao_p01": round(ao_min, 4),
        "raw_ao_p05": round(ao_p05, 4),
        "raw_ao_mean": round(ao_mean, 4),
        "raw_ao_p95": round(ao_p95, 4),
        "shaped_ao_min": round(float(np.min(shaped)), 4),
        "shaped_ao_p05": round(float(np.quantile(shaped, 0.05)), 4),
        "shaped_ao_p50": round(float(np.quantile(shaped, 0.50)), 4),
        "shaped_ao_mean": round(float(np.mean(shaped)), 4),
        "frac_le_030": round(float(np.mean(shaped <= 0.30)), 4),
    }


# ---------------------------------------------------------------------------
# 4. Boot Toe-Box Slimming (Z=0.000 m Dead-Flat Safe) — CHAR-04
# ---------------------------------------------------------------------------

def slim_boot_toe_boxes(boot_objs: list[bpy.types.Object], vamp_compress: float = 0.14, toe_taper: float = 0.10, sole_flat_z: float = 0.022) -> dict:
    """Subtly lower bloated vertical boot vamp and taper rounded toe cap while keeping outsole dead-flat at Z=0.000 m."""
    # Derive per-side boot centerlines dynamically from boot mesh vertices (never hardcode +/-0.095!)
    xs_l, xs_r = [], []
    for o in boot_objs:
        if o.type != "MESH" or not o.data.vertices:
            continue
        nl = o.name.lower()
        if not any(k in nl for k in ("boot", "toe", "vamp", "upper", "sole", "outsole", "midsole")):
            continue
        mw = o.matrix_world
        for v in o.data.vertices:
            wx = (mw @ v.co).x
            if wx >= 0.0:
                xs_l.append(wx)
            else:
                xs_r.append(wx)
    cx_l = float(np.median(xs_l)) if xs_l else 0.15
    cx_r = float(np.median(xs_r)) if xs_r else -0.15

    modified = []
    for o in boot_objs:
        if o.type != "MESH":
            continue
        nl = o.name.lower()
        if any(k in nl for k in ("sole", "lug", "tread", "outsole", "midsole")):
            continue
        if not any(k in nl for k in ("boot", "toe", "vamp", "upper", "instep", "heel", "lace")):
            continue
        verts = o.data.vertices
        if not verts:
            continue
        mw = o.matrix_world
        mwi = mw.inverted()
        changed = 0
        for v in verts:
            w = mw @ v.co
            # Forefoot forward zone (Blender -Y forward, Z between sole top and ankle base)
            if w.y < -0.055 and sole_flat_z < w.z < 0.125:
                t_y = max(0.0, min(1.0, (-0.055 - w.y) / 0.115))
                t_z = max(0.0, min(1.0, (w.z - sole_flat_z) / 0.068))
                # Compress vertical vamp height slightly (eliminates bulbous clown/platform toe)
                w.z -= vamp_compress * 0.022 * t_y * math.sin(min(1.0, t_z) * math.pi * 0.85)
                # Subtle forefoot width taper toward toe tip around dynamic boot centerline
                cx = cx_l if w.x >= 0.0 else cx_r
                w.x = cx + (w.x - cx) * (1.0 - toe_taper * (t_y ** 1.4))
                v.co = mwi @ w
                changed += 1
        if changed:
            o.data.update()
            modified.append({"name": o.name, "verts": changed})
    return {"modified": modified, "cx_l": round(cx_l, 4), "cx_r": round(cx_r, 4)}


# ---------------------------------------------------------------------------
# 5. Physical Strap/Belt Fabric Indentation (3-8 mm) — CHAR-05
# ---------------------------------------------------------------------------

def indent_cloth_under_gear(
    cloth_objs: list[bpy.types.Object],
    gear_objs: list[bpy.types.Object],
    max_indent_m: float = 0.0045,
    trigger_dist_m: float = 0.014,
) -> dict:
    """Create crisp subtle physical fabric compression right beneath tight straps, belts, vests, and thigh rigs."""
    deps = bpy.context.evaluated_depsgraph_get()
    # Build merged BVH of rigid gear
    bm_g = bmesh.new()
    for g in gear_objs:
        if g.type != "MESH" or g.hide_render:
            continue
        eg = g.evaluated_get(deps)
        tmp = bpy.data.meshes.new_from_object(eg)
        tmp.transform(eg.matrix_world)
        bm_g.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    if len(bm_g.faces) == 0:
        bm_g.free()
        return {"indented_verts": 0}
    gear_bvh = BVHTree.FromBMesh(bm_g)
    bm_g.free()

    total = 0
    per_obj = {}
    for c in cloth_objs:
        if c.type != "MESH":
            continue
        mw = c.matrix_world
        mwi = mw.inverted()
        nmat = mw.to_3x3().inverted().transposed()
        cnt = 0
        for v in c.data.vertices:
            wp = mw @ v.co
            wn = (nmat @ v.normal).normalized()
            hit, _hn, _fi, dist = gear_bvh.find_nearest(wp, trigger_dist_m)
            if hit is not None and dist is not None and dist < trigger_dist_m:
                # Only indent vertices facing toward the strap/gear
                to_g = (hit - wp)
                if to_g.length > 1e-6 and to_g.normalized().dot(wn) > 0.25:
                    t = 1.0 - (dist / trigger_dist_m)
                    depth = max_indent_m * (t * t)
                    v.co = mwi @ (wp - wn * depth)
                    cnt += 1
        if cnt:
            c.data.update()
            per_obj[c.name] = cnt
            total += cnt
    return {"indented_verts": total, "per_obj": per_obj}


# ---------------------------------------------------------------------------
# 6. Vascular Facial Warmth, 5-Zone Roughness & Upper-Eyelid Sclera Shadow — CHAR-13
# ---------------------------------------------------------------------------

def upgrade_facial_skin_and_eyes_v3(
    head_mat: bpy.types.Material | None,
    eye_mat: bpy.types.Material | None,
    cornea_mat: bpy.types.Material | None = None,
    warmth_boost: float = 0.08,
) -> dict:
    """Enrich facial albedo warmth & micro-contrast + lower sclera brightness + tighten cornea roughness >= 0.045."""
    out = {}
    if head_mat and head_mat.use_nodes:
        bsdf = next((n for n in head_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
            bc_i = bsdf.inputs.get("Base Color")
            if bc_i and bc_i.is_linked and bc_i.links[0].from_node.type == "TEX_IMAGE":
                img = bc_i.links[0].from_node.image
                if img and img.size[0] > 0:
                    arr = blender_img_to_np(img)
                    rgb = arr[..., :3]
                    # Mild healthy capillary warmth without oversaturating
                    r = np.clip(rgb[..., 0] * (1.0 + warmth_boost * 0.65), 0.12, 0.90)
                    g = np.clip(rgb[..., 1] * (1.0 - warmth_boost * 0.15), 0.10, 0.88)
                    b = np.clip(rgb[..., 2] * (1.0 - warmth_boost * 0.35), 0.08, 0.84)
                    arr[..., 0], arr[..., 1], arr[..., 2] = r, g, b
                    img.pixels.foreach_set(arr.ravel())
                    img.pack()
                    out["head_albedo_updated"] = img.name
            r_i = bsdf.inputs.get("Roughness")
            if r_i and r_i.is_linked and r_i.links[0].from_node.type == "TEX_IMAGE":
                img = r_i.links[0].from_node.image
                if img and img.size[0] > 0:
                    arr = blender_img_to_np(img)
                    # Add crisp micro-variance between oil T-zone/lips & matte pores/stubble
                    rv = np.clip((arr[..., 0] - 0.50) * 1.28 + 0.46, 0.28, 0.78)
                    arr[..., 0] = arr[..., 1] = arr[..., 2] = rv
                    img.pixels.foreach_set(arr.ravel())
                    img.pack()
                    out["head_rough_updated"] = img.name

    if eye_mat and eye_mat.use_nodes:
        bsdf = next((n for n in eye_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
            bc_i = bsdf.inputs.get("Base Color")
            if bc_i and bc_i.is_linked and bc_i.links[0].from_node.type == "TEX_IMAGE":
                img = bc_i.links[0].from_node.image
                if img and img.size[0] > 0:
                    arr = blender_img_to_np(img)
                    # Clamp white sclera <= 212/255 sRGB (0.83) so eyes never glow white in neutral light
                    arr[..., :3] = np.clip(arr[..., :3] * 0.88, 0.0, 0.83)
                    # Soft upper-eyelid shadow gradient along top 25% of eye texture (v > 0.72)
                    h = arr.shape[0]
                    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
                    lid_sh = 1.0 - 0.28 * np.clip((yy - 0.65) / 0.35, 0.0, 1.0)
                    arr[..., :3] *= lid_sh
                    img.pixels.foreach_set(arr.ravel())
                    img.pack()
                    out["eye_sclera_updated"] = img.name

    if cornea_mat and cornea_mat.use_nodes:
        bsdf = next((n for n in cornea_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            bsdf.inputs["Alpha"].default_value = 0.03
            bsdf.inputs["Roughness"].default_value = 0.045
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 1.0
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.045
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
            out["cornea_locked"] = True
    return out


# ---------------------------------------------------------------------------
# 7. ORM Roughness Dispersion & Albedo Audit (CHAR-10)
# ---------------------------------------------------------------------------

def audit_hero_pbr_dispersion(mesh_objs: list[bpy.types.Object]) -> dict:
    """Measure scene-wide roughness dispersion (std, p95-p05) & dielectric albedo bounds."""
    rough_vals = []
    albedo_mins, albedo_maxs = [], []
    seen = set()
    for o in mesh_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        for slot in o.material_slots:
            mat = slot.material
            if not mat or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            m_inp = bsdf.inputs.get("Metallic")
            is_metal = (not m_inp.is_linked and m_inp.default_value > 0.5) if m_inp else False
            r_inp = bsdf.inputs.get("Roughness")
            if r_inp:
                if r_inp.is_linked and r_inp.links[0].from_node.type == "TEX_IMAGE":
                    im = r_inp.links[0].from_node.image
                    if im and im.size[0] > 0:
                        arr = blender_img_to_np(im)[..., 0].ravel()
                        # Sample up to 4096 pixels per material for fast stats
                        step = max(1, arr.size // 4096)
                        rough_vals.append(arr[::step])
                else:
                    rough_vals.append(np.full(512, float(r_inp.default_value), dtype=np.float32))
            bc_i = bsdf.inputs.get("Base Color")
            if bc_i and not is_metal and bc_i.is_linked and bc_i.links[0].from_node.type == "TEX_IMAGE":
                im = bc_i.links[0].from_node.image
                if im and im.size[0] > 0:
                    arr = blender_img_to_np(im)[..., :3]
                    step = max(1, arr.shape[0] // 64)
                    sub = arr[::step, ::step, :]
                    albedo_mins.append(float(np.quantile(sub, 0.02)) * 255.0)
                    albedo_maxs.append(float(np.quantile(sub, 0.98)) * 255.0)
    if not rough_vals:
        return {"ok": False}
    all_r = np.concatenate(rough_vals)
    return {
        "ok": True,
        "materials_audited": len(seen),
        "roughness_mean": round(float(np.mean(all_r)), 4),
        "roughness_std": round(float(np.std(all_r)), 4),
        "roughness_p05": round(float(np.quantile(all_r, 0.05)), 4),
        "roughness_p95": round(float(np.quantile(all_r, 0.95)), 4),
        "roughness_spread_p95_p05": round(float(np.quantile(all_r, 0.95) - np.quantile(all_r, 0.05)), 4),
        "dielectric_albedo_p02_min": round(min(albedo_mins), 1) if albedo_mins else None,
        "dielectric_albedo_p98_max": round(max(albedo_maxs), 1) if albedo_maxs else None,
    }
