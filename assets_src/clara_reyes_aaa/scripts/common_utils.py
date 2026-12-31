"""Shared Blender 5.3.1 utilities for Dr. Clara 'Catalyst' Reyes AAA asset pipeline.

Blender 5.3.1 Hard Laws honored strictly:
  - Zero removed 4.x APIs (no scene.use_nodes, scene.node_tree, BLENDER_EEVEE_NEXT,
    action.fcurves, mesh.use_auto_smooth, Boolean(solver='FAST'), read_factory_settings).
  - Cycles CPU + OpenImageDenoise (RGB_ALBEDO_NORMAL) + AgX / AgX - Punchy.
  - max_bounces = 8, transparent_max_bounces = 16 (feathered hair cards + IV/glass vials).
  - Principled BSDF invariants enforced everywhere: sheen = 0.0, roughness >= 0.045,
    coat_roughness >= 0.045.
  - Clean quad-friendly modeling helpers, BVH shrinkwrap/offset, UV texel normalizer,
    shade_smooth_by_angle + weighted normal, and mesh hygiene sanitizer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import addon_utils
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree


SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent
BLUEPRINT_PATH = ASSET_DIR / "blueprint.json"

DEFAULT_EXTENSIONS = (
    "bl_ext.user_default.mpfb",
    "bl_ext.user_default.looptools",
    "bl_ext.user_default.boltfactory",
    "bl_ext.user_default.mio3_uv",
    "bl_ext.user_default.extra_mesh_objects",
)

MIN_ROUGHNESS = 0.045
MIN_COAT_ROUGHNESS = 0.045
FORCED_SHEEN = 0.0


# ---------------------------------------------------------------------------
# 1. Scene Setup, Extension Enablement & Blueprint Loading
# ---------------------------------------------------------------------------

def reset_scene(enable_extensions: bool = True, extensions: Sequence[str] = DEFAULT_EXTENSIONS) -> bpy.types.Scene:
    """Reset Blender 5.3.1 to an empty metric scene with Cycles CPU + OIDN + AgX - Punchy."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Cycles CPU + OIDN (RGB_ALBEDO_NORMAL) + AgX - Punchy
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    if enable_extensions:
        for ext in extensions:
            try:
                _loaded_default, loaded_state = addon_utils.check(ext)
                if not loaded_state:
                    addon_utils.enable(ext, default_set=False, persistent=False)
            except Exception as exc:
                print(f"[common_utils] WARN: could not enable {ext}: {exc}")
    return scene


def load_blueprint(path: Path | str = BLUEPRINT_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"blueprint.json not found at {p}; run extract_blueprint.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def get_swatch(bp: dict, name: str) -> dict:
    mats = bp["materials"]
    if name not in mats:
        raise KeyError(f"Material swatch '{name}' not in blueprint.json (have {sorted(mats)})")
    return mats[name]


def ensure_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target = parent if parent is not None else bpy.context.scene.collection
        target.children.link(col)
    return col


def link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


# ---------------------------------------------------------------------------
# 2. PBR Shader Node Builders (Blender 5.3.1 Principled BSDF, linear colors)
# ---------------------------------------------------------------------------

def _clamp_rough(r: float) -> float:
    return max(MIN_ROUGHNESS, min(0.99, float(r)))


def _clamp_coat_rough(r: float) -> float:
    return max(MIN_COAT_ROUGHNESS, min(0.99, float(r)))


def enforce_pbr_invariants(mat: bpy.types.Material) -> bpy.types.Material:
    """Hard-enforce sheen = 0.0, roughness >= 0.045, and coat_roughness >= 0.045 on a material."""
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return mat
    for node in nt.nodes:
        if node.type != "BSDF_PRINCIPLED":
            continue
        if "Sheen Weight" in node.inputs:
            node.inputs["Sheen Weight"].default_value = FORCED_SHEEN
            for link in list(node.inputs["Sheen Weight"].links):
                nt.links.remove(link)
        if "Roughness" in node.inputs:
            node.inputs["Roughness"].default_value = _clamp_rough(node.inputs["Roughness"].default_value)
        if "Coat Roughness" in node.inputs:
            node.inputs["Coat Roughness"].default_value = _clamp_coat_rough(node.inputs["Coat Roughness"].default_value)
    return mat


def _new_material(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    existing = bpy.data.materials.get(name)
    if existing is not None:
        mat = existing
    else:
        mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    bsdf.inputs["Roughness"].default_value = _clamp_rough(bsdf.inputs["Roughness"].default_value)
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(bsdf.inputs["Coat Roughness"].default_value)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _rgba(rgb: Sequence[float], alpha: float = 1.0) -> tuple[float, float, float, float]:
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha))


def _add_uv_mapping(nt: bpy.types.NodeTree, scale: tuple[float, float, float], loc=(-950, 0), use_object: bool = False):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (loc[0] - 200, loc[1])
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = loc
    mp.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["Object" if use_object else "UV"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def _add_ao_dirt(
    nt: bpy.types.NodeTree,
    base_rgb: Sequence[float],
    ao_dark: float = 0.55,
    ao_dist: float = 0.08,
    noise_scale: float = 28.0,
    noise_amp: float = 0.14,
    vec_out=None,
    loc=(-450, 180),
):
    """Add crevice Ambient Occlusion darkening + subtle mottled weathering."""
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (loc[0] - 180, loc[1] + 120)
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    ao.inputs["Color"].default_value = _rgba(base_rgb)

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (loc[0] + 20, loc[1] + 80)
    mix_ao.inputs["Factor"].default_value = ao_dark
    mix_ao.inputs["A"].default_value = _rgba(base_rgb)
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (loc[0] - 220, loc[1] - 90)
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.62
    if vec_out is not None:
        nt.links.new(vec_out, noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (loc[0] - 30, loc[1] - 90)
    c_lo = max(0.0, 1.0 - noise_amp)
    c_hi = min(1.25, 1.0 + noise_amp * 0.65)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (c_lo, c_lo, c_lo, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (c_hi, c_hi, c_hi, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    mix_w = nt.nodes.new("ShaderNodeMix")
    mix_w.data_type = "RGBA"
    mix_w.blend_type = "MULTIPLY"
    mix_w.location = (loc[0] + 220, loc[1] + 20)
    mix_w.inputs["Factor"].default_value = 0.85
    nt.links.new(mix_ao.outputs["Result"], mix_w.inputs["A"])
    nt.links.new(ramp.outputs["Color"], mix_w.inputs["B"])
    return mix_w.outputs["Result"], noise.outputs["Fac"]


def build_ripstop_material(
    name: str,
    base_rgb: Sequence[float],
    roughness: float = 0.86,
    sheen: float = 0.0,
    grid_scale: float = 266.0,
    bump_strength: float = 0.16,
    wear_amount: float = 0.18,
    use_object: bool = False,
) -> bpy.types.Material:
    """Tactical ripstop micro-weave fabric (default UV0 tiled ~3.75 mm grid at 1 UV/m, sheen=0.0)."""
    del sheen  # Enforced globally to 0.0 for glTF/Three.js parity
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=use_object)

    wx = nt.nodes.new("ShaderNodeTexWave")
    wx.wave_type = "BANDS"
    wx.bands_direction = "X"
    wx.wave_profile = "SAW"
    wx.inputs["Scale"].default_value = grid_scale
    wx.inputs["Distortion"].default_value = 0.35
    wx.location = (-680, -240)
    nt.links.new(vec, wx.inputs["Vector"])

    wy = nt.nodes.new("ShaderNodeTexWave")
    wy.wave_type = "BANDS"
    wy.bands_direction = "Y"
    wy.wave_profile = "SAW"
    wy.inputs["Scale"].default_value = grid_scale
    wy.inputs["Distortion"].default_value = 0.35
    wy.location = (-680, -450)
    nt.links.new(vec, wy.inputs["Vector"])

    weave_max = nt.nodes.new("ShaderNodeMath")
    weave_max.operation = "MAXIMUM"
    weave_max.location = (-440, -320)
    nt.links.new(wx.outputs["Fac"], weave_max.inputs[0])
    nt.links.new(wy.outputs["Fac"], weave_max.inputs[1])

    color_out, wear_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.58, ao_dist=0.07, noise_scale=18.0, noise_amp=wear_amount, vec_out=vec)
    mix_rib = nt.nodes.new("ShaderNodeMix")
    mix_rib.data_type = "RGBA"
    mix_rib.blend_type = "MIX"
    mix_rib.location = (-20, 120)
    nt.links.new(weave_max.outputs["Value"], mix_rib.inputs["Factor"])
    nt.links.new(color_out, mix_rib.inputs["A"])
    rib_rgb = [min(1.0, c * 1.12) for c in base_rgb]
    mix_rib.inputs["B"].default_value = _rgba(rib_rgb)
    nt.links.new(mix_rib.outputs["Result"], bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -100)
    mr.clamp = True
    mr.inputs["To Min"].default_value = _clamp_rough(roughness - 0.07)
    mr.inputs["To Max"].default_value = _clamp_rough(roughness + 0.07)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0025
    nt.links.new(weave_max.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.32
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.45)
    return enforce_pbr_invariants(mat)


def build_cordura_material(
    name: str,
    base_rgb: Sequence[float],
    roughness: float = 0.84,
    basket_scale: float = 280.0,
    bump_strength: float = 0.24,
    use_object: bool = False,
) -> bpy.types.Material:
    """1000D Cordura heavy ballistic nylon basketweave shader with edge dust/AO (sheen=0.0)."""
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=use_object)

    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.location = (-680, -300)
    chk.inputs["Scale"].default_value = basket_scale
    chk.inputs["Color1"].default_value = (0.2, 0.2, 0.2, 1.0)
    chk.inputs["Color2"].default_value = (0.9, 0.9, 0.9, 1.0)
    nt.links.new(vec, chk.inputs["Vector"])

    micro = nt.nodes.new("ShaderNodeTexNoise")
    micro.location = (-680, -500)
    micro.inputs["Scale"].default_value = basket_scale * 0.45
    micro.inputs["Detail"].default_value = 8.0
    micro.inputs["Roughness"].default_value = 0.72
    nt.links.new(vec, micro.inputs["Vector"])

    mix_h = nt.nodes.new("ShaderNodeMix")
    mix_h.data_type = "FLOAT"
    mix_h.location = (-400, -360)
    mix_h.inputs["Factor"].default_value = 0.35
    nt.links.new(chk.outputs["Fac"], mix_h.inputs["A"])
    nt.links.new(micro.outputs["Fac"], mix_h.inputs["B"])

    color_out, wear_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.65, ao_dist=0.06, noise_scale=24.0, noise_amp=0.16, vec_out=vec)
    nt.links.new(color_out, bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -100)
    mr.clamp = True
    mr.inputs["To Min"].default_value = _clamp_rough(roughness - 0.08)
    mr.inputs["To Max"].default_value = _clamp_rough(roughness + 0.08)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.003
    nt.links.new(mix_h.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.45)
    return enforce_pbr_invariants(mat)


def build_skin_material(
    name: str,
    base_rgb: Sequence[float],
    roughness: float = 0.46,
    sss_weight: float = 0.35,
    pore_scale: float = 420.0,
    bump_strength: float = 0.14,
) -> bpy.types.Material:
    """Weathered realistic human skin with Cycles Random Walk SSS + dual-scale pore bump (sheen=0.0)."""
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)

    color_out, var_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.38, ao_dist=0.04, noise_scale=26.0, noise_amp=0.10, vec_out=vec)
    nt.links.new(color_out, bsdf.inputs["Base Color"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-680, -320)
    vor.inputs["Scale"].default_value = pore_scale
    vor.feature = "F1"
    nt.links.new(vec, vor.inputs["Vector"])

    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.location = (-680, -520)
    fine.inputs["Scale"].default_value = 110.0
    fine.inputs["Detail"].default_value = 8.0
    fine.inputs["Roughness"].default_value = 0.65
    nt.links.new(vec, fine.inputs["Vector"])

    mix_p = nt.nodes.new("ShaderNodeMix")
    mix_p.data_type = "FLOAT"
    mix_p.location = (-400, -360)
    mix_p.inputs["Factor"].default_value = 0.45
    nt.links.new(vor.outputs["Distance"], mix_p.inputs["A"])
    nt.links.new(fine.outputs["Fac"], mix_p.inputs["B"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -100)
    mr.clamp = True
    mr.inputs["To Min"].default_value = _clamp_rough(roughness - 0.10)
    mr.inputs["To Max"].default_value = _clamp_rough(roughness + 0.12)
    nt.links.new(var_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(mix_p.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Subsurface Weight"].default_value = sss_weight
    bsdf.inputs["Subsurface Scale"].default_value = 0.012
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.18)
    bsdf.inputs["Specular IOR Level"].default_value = 0.48
    bsdf.inputs["Coat Weight"].default_value = 0.06
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.38)
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    return enforce_pbr_invariants(mat)


def build_polymer_material(
    name: str,
    base_rgb: Sequence[float],
    roughness: float = 0.46,
    metallic: float = 0.05,
    coat: float = 0.08,
    grain_scale: float = 220.0,
    bump_strength: float = 0.10,
) -> bpy.types.Material:
    """Matte tactical polymer / respirator / radio / Crye kneepad shader (sheen=0.0)."""
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)

    color_out, wear_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.52, ao_dist=0.045, noise_scale=32.0, noise_amp=0.14, vec_out=vec)
    nt.links.new(color_out, bsdf.inputs["Base Color"])

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.location = (-680, -320)
    grain.inputs["Scale"].default_value = grain_scale
    grain.inputs["Detail"].default_value = 6.0
    grain.inputs["Roughness"].default_value = 0.6
    nt.links.new(vec, grain.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -100)
    mr.clamp = True
    mr.inputs["To Min"].default_value = _clamp_rough(roughness - 0.08)
    mr.inputs["To Max"].default_value = _clamp_rough(roughness + 0.10)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0015
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.32)
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    return enforce_pbr_invariants(mat)


def build_dusty_leather_rubber_material(
    name: str,
    base_rgb: Sequence[float],
    dust_rgb: Sequence[float] = (0.14, 0.135, 0.12),
    roughness: float = 0.78,
    dust_amount: float = 0.30,
) -> bpy.types.Material:
    """Dusty combat boot suede/leather/vulcanized rubber shader with ground-height dust mix (sheen=0.0)."""
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (1.0, 1.0, 1.0), use_object=True)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-950, 260)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-740, 260)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.location = (-520, 260)
    mr_z.clamp = True
    mr_z.inputs["From Min"].default_value = 0.01
    mr_z.inputs["From Max"].default_value = 0.22
    mr_z.inputs["To Min"].default_value = dust_amount
    mr_z.inputs["To Max"].default_value = dust_amount * 0.22
    nt.links.new(sep.outputs["Z"], mr_z.inputs["Value"])

    base_out, wear_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.58, ao_dist=0.05, noise_scale=35.0, noise_amp=0.18, vec_out=vec)

    mix_d = nt.nodes.new("ShaderNodeMix")
    mix_d.data_type = "RGBA"
    mix_d.location = (0, 120)
    nt.links.new(mr_z.outputs["Result"], mix_d.inputs["Factor"])
    nt.links.new(base_out, mix_d.inputs["A"])
    mix_d.inputs["B"].default_value = _rgba(dust_rgb)
    nt.links.new(mix_d.outputs["Result"], bsdf.inputs["Base Color"])

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.location = (-680, -320)
    grain.inputs["Scale"].default_value = 180.0
    grain.inputs["Detail"].default_value = 8.0
    grain.inputs["Roughness"].default_value = 0.68
    nt.links.new(vec, grain.inputs["Vector"])

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.location = (-20, -100)
    mr_r.clamp = True
    mr_r.inputs["To Min"].default_value = _clamp_rough(roughness - 0.12)
    mr_r.inputs["To Max"].default_value = _clamp_rough(roughness + 0.12)
    nt.links.new(wear_fac, mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.45)
    return enforce_pbr_invariants(mat)


def build_gunmetal_material(
    name: str,
    base_rgb: Sequence[float],
    roughness: float = 0.30,
    metallic: float = 0.85,
) -> bpy.types.Material:
    """Brushed anodized gunmetal / surgical stainless / hardware shader (sheen=0.0)."""
    mat, nt, bsdf, _ = _new_material(name)
    vec = _add_uv_mapping(nt, (8.0, 1.0, 1.0), use_object=True)

    color_out, wear_fac = _add_ao_dirt(nt, base_rgb, ao_dark=0.45, ao_dist=0.03, noise_scale=60.0, noise_amp=0.14, vec_out=vec)
    nt.links.new(color_out, bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (-20, -100)
    mr.clamp = True
    mr.inputs["To Min"].default_value = _clamp_rough(roughness - 0.06)
    mr.inputs["To Max"].default_value = _clamp_rough(roughness + 0.12)
    nt.links.new(wear_fac, mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    brush = nt.nodes.new("ShaderNodeTexNoise")
    brush.location = (-680, -320)
    brush.inputs["Scale"].default_value = 220.0
    brush.inputs["Detail"].default_value = 6.0
    nt.links.new(vec, brush.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-20, -300)
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(brush.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.32)
    return enforce_pbr_invariants(mat)


def build_polycarbonate_material(
    name: str,
    tint_rgb: Sequence[float] = (0.04, 0.045, 0.055),
    roughness: float = 0.065,
    transmission: float = 0.72,
    ior: float = 1.585,
) -> bpy.types.Material:
    """Clear/smoked ballistic polycarbonate / glass shader (roughness >= 0.045, sheen=0.0, AgX-safe)."""
    mat, _nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Base Color"].default_value = _rgba(tint_rgb)
    bsdf.inputs["Roughness"].default_value = _clamp_rough(roughness)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["Coat Weight"].default_value = 0.9
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.05)
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    return enforce_pbr_invariants(mat)


def build_translucent_medical_material(
    name: str,
    tint_rgb: Sequence[float] = (0.72, 0.76, 0.78),
    roughness: float = 0.14,
    transmission: float = 0.78,
    alpha: float = 0.42,
    ior: float = 1.46,
) -> bpy.types.Material:
    """Translucent PVC saline IV bag / vinyl drip tubing / reagent bottle shader (sheen=0.0)."""
    mat, _nt, bsdf, _ = _new_material(name)
    bsdf.inputs["Base Color"].default_value = _rgba(tint_rgb, alpha=1.0)
    bsdf.inputs["Alpha"].default_value = max(0.03, min(1.0, float(alpha)))
    bsdf.inputs["Roughness"].default_value = _clamp_rough(roughness)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["Coat Weight"].default_value = 0.55
    bsdf.inputs["Coat Roughness"].default_value = _clamp_coat_rough(0.08)
    bsdf.inputs["Sheen Weight"].default_value = FORCED_SHEEN
    return enforce_pbr_invariants(mat)


# ---------------------------------------------------------------------------
# 3. Parametric Procedural Geometry Helpers (Clean Quad Topology)
# ---------------------------------------------------------------------------

def superellipse_ring(
    rx: float,
    ry: float,
    n_verts: int = 24,
    power: float = 2.0,
    z: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
) -> list[Vector]:
    """Generate a closed superellipse cross-section ring (power=2 ellipse, 3-5 soft rect)."""
    pts: list[Vector] = []
    inv_p = 2.0 / max(0.5, float(power))
    for i in range(n_verts):
        ang = (2.0 * math.pi * i) / n_verts
        ca, sa = math.cos(ang), math.sin(ang)
        x = offset[0] + math.copysign(abs(ca) ** inv_p, ca) * rx
        y = offset[1] + math.copysign(abs(sa) ** inv_p, sa) * ry
        pts.append(Vector((x, y, z)))
    return pts


def create_loft_mesh(
    name: str,
    rings: Sequence[Sequence[Vector]],
    cap_start: bool = True,
    cap_end: bool = True,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Loft a clean quad tube/shell across ordered rings of equal vertex count."""
    if len(rings) < 2:
        raise ValueError("create_loft_mesh requires at least 2 rings")
    n = len(rings[0])
    bm = bmesh.new()
    bm_rings = []
    for ring in rings:
        if len(ring) != n:
            raise ValueError("All loft rings must have equal vertex count")
        bm_rings.append([bm.verts.new(Vector(p)) for p in ring])
    for r0, r1 in zip(bm_rings[:-1], bm_rings[1:]):
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    if cap_start:
        bm.faces.new(list(reversed(bm_rings[0])))
    if cap_end:
        bm.faces.new(bm_rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def create_tube_along_points(
    name: str,
    points: Sequence[Vector],
    radius: float | Sequence[float] = 0.008,
    sides: int = 12,
    closed_caps: bool = True,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Sweep a parallel-transport circular quad tube along a 3D polyline (zero twist flips)."""
    pts = [Vector(p) for p in points]
    if len(pts) < 2:
        raise ValueError("create_tube_along_points needs >= 2 points")
    radii = [float(radius)] * len(pts) if isinstance(radius, (int, float)) else [float(r) for r in radius]

    t0 = (pts[1] - pts[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    rings: list[list[Vector]] = []
    prev_t = t0
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = ((pts[i] - pts[i - 1]).normalized() + (pts[i + 1] - pts[i]).normalized())
            t = t.normalized() if t.length > 1e-6 else prev_t
        rot_axis = prev_t.cross(t)
        if rot_axis.length > 1e-6:
            ang = prev_t.angle(t)
            rot = Matrix.Rotation(ang, 3, rot_axis.normalized())
            n_vec = (rot @ n_vec).normalized()
            b_vec = t.cross(n_vec).normalized()
        prev_t = t
        r = radii[i]
        ring = [
            p + (n_vec * math.cos(2.0 * math.pi * k / sides) + b_vec * math.sin(2.0 * math.pi * k / sides)) * r
            for k in range(sides)
        ]
        rings.append(ring)

    return create_loft_mesh(name, rings, cap_start=closed_caps, cap_end=closed_caps, col=col)


def create_strap_along_points(
    name: str,
    points: Sequence[Vector],
    normals: Sequence[Vector],
    width: float = 0.038,
    thickness: float = 0.004,
    bevel_segments: int = 1,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a solid rectangular-beveled webbing strap following 3D curve points + surface normals."""
    pts = [Vector(p) for p in points]
    nrms = [Vector(n).normalized() for n in normals]
    hw, ht = width * 0.5, thickness * 0.5
    rings: list[list[Vector]] = []
    for i, (p, n) in enumerate(zip(pts, nrms)):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        side = t.cross(n)
        if side.length < 1e-6:
            side = Vector((1.0, 0.0, 0.0))
        side.normalize()
        n_orth = side.cross(t).normalized()
        ch = min(hw, ht) * 0.30
        prof = [
            (-hw + ch, -ht), (hw - ch, -ht),
            (hw, -ht + ch), (hw, ht - ch),
            (hw - ch, ht), (-hw + ch, ht),
            (-hw, ht - ch), (-hw, -ht + ch),
        ]
        rings.append([p + side * u + n_orth * v for (u, v) in prof])
    obj = create_loft_mesh(name, rings, cap_start=True, cap_end=True, col=col)
    if bevel_segments > 1:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = thickness * 0.14
        mod.segments = bevel_segments
        mod.limit_method = "ANGLE"
    return obj


def create_buckle(
    name: str,
    width: float = 0.048,
    length: float = 0.056,
    thickness: float = 0.011,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a hard-surface beveled Fastex/tactical buckle with side ears and center bar."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((width * 0.72, thickness, length * 0.88, 1.0)))
    for sy in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((sy * width * 0.38, 0.0, 0.0))
            @ Matrix.Diagonal((width * 0.24, thickness * 1.15, length * 0.42, 1.0)),
        )
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(width, thickness) * 0.14, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def create_molle_strip(
    name: str,
    start: Vector,
    end: Vector,
    normal: Vector,
    bar_count: int = 4,
    strip_height: float = 0.025,
    strip_thick: float = 0.0038,
    arch_lift: float = 0.0022,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Build a realistic 1-inch MOLLE/PALS webbing row with slight arched loops and bar-tack dips."""
    a, b = Vector(start), Vector(end)
    n = Vector(normal).normalized()
    pts: list[Vector] = []
    nrms: list[Vector] = []
    samples_per_bar = 4
    total_samples = max(2, bar_count * samples_per_bar)
    for i in range(total_samples + 1):
        u = i / total_samples
        bar_phase = (u * bar_count) % 1.0
        lift = math.sin(bar_phase * math.pi) * arch_lift
        pts.append(a.lerp(b, u) + n * lift)
        nrms.append(n)
    return create_strap_along_points(name, pts, nrms, width=strip_height, thickness=strip_thick, col=col)


def create_stitch_line(
    name: str,
    points: Sequence[Vector],
    normal: Vector,
    stitch_len: float = 0.0055,
    gap_len: float = 0.0035,
    thread_radius: float = 0.0009,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Build a single merged mesh of dashed raised saddle-stitch capsules along a seam polyline."""
    pts = [Vector(p) for p in points]
    n = Vector(normal).normalized()
    cum = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (p1 - p0).length)
    total = cum[-1]
    if total < stitch_len:
        return create_tube_along_points(name, pts, radius=thread_radius, sides=6, col=col)

    def sample_at(s: float) -> Vector:
        for i in range(len(cum) - 1):
            if cum[i] <= s <= cum[i + 1]:
                span = max(1e-8, cum[i + 1] - cum[i])
                return pts[i].lerp(pts[i + 1], (s - cum[i]) / span)
        return pts[-1]

    bm = bmesh.new()
    step = stitch_len + gap_len
    s = 0.0
    while s + stitch_len <= total:
        p0 = sample_at(s) + n * (thread_radius * 0.45)
        p1 = sample_at(s + stitch_len) + n * (thread_radius * 0.45)
        d = (p1 - p0)
        if d.length > 1e-5:
            mid = (p0 + p1) * 0.5
            quat = d.normalized().to_track_quat("Z", "X")
            mat = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=6,
                radius1=thread_radius,
                radius2=thread_radius,
                depth=d.length,
                matrix=mat,
            )
        s += step
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 4. BVH Surface Shrinkwrap / Offset Helpers
# ---------------------------------------------------------------------------

def build_bvh_from_object(obj: bpy.types.Object, evaluated: bool = True) -> BVHTree:
    """Build a world-space BVHTree from a mesh object (evaluated depsgraph by default)."""
    if evaluated:
        deps = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.transform(obj.matrix_world)
            bm.normal_update()
            tree = BVHTree.FromBMesh(bm)
            bm.free()
            return tree
        finally:
            ev.to_mesh_clear()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def shrinkwrap_offset_to_bvh(
    obj: bpy.types.Object,
    target_bvh: BVHTree,
    offset_m: float = 0.005,
    mode: str = "outside_only",
) -> None:
    """Project vertices onto target BVH + outward normal offset (mode: 'always' | 'outside_only')."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    for v in obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _idx, dist = target_bvh.find_nearest(wp)
        if loc is None or nrm is None:
            continue
        delta = wp - loc
        signed = delta.dot(nrm)
        if mode == "always" or signed < offset_m:
            v.co = mwi @ (loc + nrm.normalized() * offset_m)
    obj.data.update()


# ---------------------------------------------------------------------------
# 5. UV Unwrap, Texel Density, Shading & Hygiene Sanitizer
# ---------------------------------------------------------------------------

def _activate_single(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def unwrap_and_normalize_uv(
    obj: bpy.types.Object,
    target_texel_density: float = 1.0,
    angle_limit_deg: float = 66.0,
    island_margin: float = 0.02,
) -> None:
    """Smart-UV unwrap and scale UV islands to uniform world-meter texel density.

    Default target_texel_density=1.0 gives 1.0 UV unit per world meter so UV0-tiled
    materials (e.g. 3.75 mm micro-ripstop at grid_scale=266.0) stay scale-consistent.
    """
    if obj.type != "MESH" or not obj.data.polygons:
        return
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    _activate_single(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(angle_limit_deg),
        island_margin=island_margin,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    bpy.ops.object.mode_set(mode="OBJECT")

    uv_layer = obj.data.uv_layers.active.data
    world_area = 0.0
    uv_area = 0.0
    sx, sy, sz = obj.scale
    area_scale = (abs(sx * sy * sz)) ** (2.0 / 3.0) if (sx * sy * sz) != 0 else 1.0
    for poly in obj.data.polygons:
        world_area += poly.area * area_scale
        loops = poly.loop_indices
        if len(loops) >= 3:
            u0 = uv_layer[loops[0]].uv
            for k in range(1, len(loops) - 1):
                u1 = uv_layer[loops[k]].uv
                u2 = uv_layer[loops[k + 1]].uv
                uv_area += 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y))
    if world_area > 1e-8 and uv_area > 1e-10:
        cur_td = math.sqrt(uv_area / world_area)
        scale_f = target_texel_density / cur_td
        scale_f = max(0.05, min(20.0, scale_f))
        for item in uv_layer:
            item.uv.x *= scale_f
            item.uv.y *= scale_f


def apply_smooth_by_angle(
    obj: bpy.types.Object,
    angle_deg: float = 35.0,
    weighted_normal: bool = True,
) -> None:
    """Blender 5.3.1 safe smooth-by-angle + optional WeightedNormal modifier (zero use_auto_smooth)."""
    if obj.type != "MESH":
        return
    _activate_single(obj)
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle_deg), keep_sharp_edges=True)
    if weighted_normal and "WeightedNormal" not in obj.modifiers:
        wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
        wn.mode = "FACE_AREA"
        wn.keep_sharp = True


def sanitize_mesh(
    obj: bpy.types.Object,
    merge_dist: float = 1e-5,
    apply_scale: bool = True,
    remove_unused_materials: bool = True,
    purge_orphans: bool = False,
) -> dict:
    """Clean loose verts, zero-area faces, duplicate verts, fix normals, apply scale, drop unused mats."""
    if obj.type != "MESH":
        return {}
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    zero_faces = [f for f in bm.faces if f.calc_area() <= 1e-8]
    if zero_faces:
        bmesh.ops.delete(bm, geom=zero_faces, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    if apply_scale:
        _activate_single(obj)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    removed_slots = 0
    if remove_unused_materials and obj.material_slots:
        used = {p.material_index for p in obj.data.polygons}
        _activate_single(obj)
        for idx in range(len(obj.material_slots) - 1, -1, -1):
            if idx not in used:
                obj.active_material_index = idx
                bpy.ops.object.material_slot_remove()
                removed_slots += 1

    if purge_orphans:
        try:
            bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        except Exception:
            pass

    return {
        "object": obj.name,
        "verts": len(obj.data.vertices),
        "polys": len(obj.data.polygons),
        "loose_removed": len(loose),
        "zero_faces_removed": len(zero_faces),
        "unused_slots_removed": removed_slots,
    }


def join_objects(objs: Iterable[bpy.types.Object], name: str) -> bpy.types.Object:
    items = [o for o in objs if o is not None and o.type == "MESH"]
    if not items:
        raise ValueError("join_objects received no mesh objects")
    bpy.ops.object.select_all(action="DESELECT")
    for o in items:
        o.select_set(True)
    bpy.context.view_layer.objects.active = items[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = name
    return joined
