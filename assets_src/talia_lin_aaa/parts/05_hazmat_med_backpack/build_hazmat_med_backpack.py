"""Build Character #04 Dr. Talia 'Doc' Lin (1.68 m) — Part 05: Stone-Grey Tactical Medical Assault Pack.

Saves strictly collection `PART_HAZMAT_MED_BACKPACK` into:
  assets_src/talia_lin_aaa/parts/05_hazmat_med_backpack/hazmat_med_backpack.blend
and writes detailed fit/clearance/symmetry/material telemetry to `metadata.json`.

Coordinate frame (Blender Mixamo): -Y forward, +Y back, +Z up, +X Character LEFT, -X Character RIGHT.
Loads 02_tyvek_hazmat_suit/tyvek_hazmat_suit.blend and 00_base_body/base_body.blend STRICTLY READ-ONLY
for exact ergonomic back conformation and vertex + 5x5 bilinear face-sample BVH penetration audits.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/05_hazmat_med_backpack/build_hazmat_med_backpack.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "hazmat_med_backpack.blend"
OUT_META = PART_DIR / "metadata.json"
SUIT_BLEND = ASSET_DIR / "parts" / "02_tyvek_hazmat_suit" / "tyvek_hazmat_suit.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402


# ---------------------------------------------------------------------------
# Pack Dimension Constants (matched to refs/back.jpg & refs/left_profile.jpg)
# ---------------------------------------------------------------------------
Z_BOT = 0.946        # sits cleanly above olive waist belt (0.89..0.95 m)
Z_TOP = 1.376        # upper trapezius / just below hood nape (handle apex ~1.404 m)
PACK_HEIGHT = Z_TOP - Z_BOT

MAIN_HW_BASE = 0.123   # broad compact rectangular-rounded clamshell (total ~0.246 m)
MAIN_DEPTH = 0.114     # main clamshell mid depth (+Y beyond inner back panel)

# Upper front (+Y) admin pocket + Velcro loop panel
UP_Z0, UP_Z1 = 1.224, 1.346
UP_HW = 0.098
UP_DEPTH = 0.045

# Lower front (+Y) zippered MOLLE pouch + 5 olive MOLLE rows + twin Fastex straps
LO_Z0, LO_Z1 = 0.974, 1.198
LO_HW = 0.105
LO_DEPTH = 0.053

# Bilateral side pockets & grey-olive decontamination canisters
CAN_X_ABS = 0.145      # canister inner ~0.120 m flush against pack flank, outer ~0.170 m
CAN_RADIUS = 0.0252    # 50.4 mm diameter decon/canteen bottle
CAN_Z_BOT = 1.002      # seated strictly above curved pocket bottom cradle (v=0.22 > 0.18, zero poke!)
CAN_Z_SHOULDER = 1.154
CAN_Z_CAP_BOT = 1.174
CAN_Z_CAP_TOP = 1.212
POCKET_Z_BOT = 0.968
POCKET_Z_TOP = 1.124

# Ergonomic back-panel clearance off 02_tyvek_hazmat_suit (zero clipping, zero lumbar daylight gap)
GAP_CENTER_LUMBAR = 0.0055   # ~5.5 mm lumbar/center spine flush seating
GAP_STRAP_LANE = 0.0110      # ~11.0 mm behind 02 back clearing 04 rear harness + crossbody straps (max +10.6 mm at Z=1.22)


# ---------------------------------------------------------------------------
# Smooth Math Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp((x - edge0) / max(1e-8, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def main_half_width(z: float) -> float:
    """Broad rectangular-rounded tactical pack half-width profile (matches refs/back.jpg)."""
    u = _clamp((z - Z_BOT) / PACK_HEIGHT, 0.0, 1.0)
    # Full rectangular profile through lower & upper shoulders with gentle rounded top/bottom corners
    bot_round = _smoothstep(0.0, 0.075, u)
    top_taper = 1.0 - 0.045 * _smoothstep(0.72, 0.96, u)
    top_arch = 1.0
    if u > 0.86:
        tu = (u - 0.86) / 0.14
        top_arch = math.sqrt(max(0.18, 1.0 - tu * tu * 0.78))
    swell = 1.0 + 0.025 * math.sin(u * math.pi)
    base_w = MAIN_HW_BASE * (0.93 + 0.07 * bot_round) * swell * top_taper * top_arch
    return max(0.068, base_w)


def main_depth_profile(z: float) -> float:
    """Main clamshell +Y depth profile (fuller mid-lower, rounded shoulder top matching left_profile.jpg)."""
    u = _clamp((z - Z_BOT) / PACK_HEIGHT, 0.0, 1.0)
    bot_curve = 0.91 + 0.09 * _smoothstep(0.0, 0.14, u)
    mid_swell = 1.0 + 0.05 * math.sin(_clamp((u - 0.04) / 0.88, 0.0, 1.0) * math.pi)
    top_taper = 1.0 - 0.17 * _smoothstep(0.72, 1.0, u)
    return MAIN_DEPTH * bot_curve * mid_swell * top_taper


# ---------------------------------------------------------------------------
# Read-Only Context Loader & Suit Back Heightfield Sampler
# ---------------------------------------------------------------------------

def load_readonly_bvh(blend_path: Path, prefix: str | None = None) -> tuple[BVHTree, list[bpy.types.Object]]:
    """Append meshes temporarily to build world-space BVHTree, returning (bvh, temp_objs)."""
    temp_col = bpy.data.collections.new(f"_tmp_ctx_{blend_path.stem}")
    bpy.context.scene.collection.children.link(temp_col)
    objs: list[bpy.types.Object] = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        if prefix:
            dt.objects = [n for n in df.objects if n.startswith(prefix)]
        else:
            dt.objects = [n for n in df.objects]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        temp_col.objects.link(o)
        objs.append(o)
    bpy.context.view_layer.update()
    bvh = cu.build_bvh_from_objects(objs, evaluated=True)
    return bvh, objs


def cleanup_temp_contexts() -> None:
    for col in list(bpy.data.collections):
        if col.name.startswith("_tmp_ctx_"):
            for o in list(col.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(col)
    # Remove any orphaned meshes/materials pulled from read-only context blends
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


class BackSurfaceField:
    """Smooth symmetric upper-envelope Y(x, z) field sampled from 02_tyvek_hazmat_suit back BVH."""

    def __init__(self, suit_bvh: BVHTree):
        self.nx = 33
        self.nz = 45
        self.x_min, self.x_max = -0.16, 0.16
        self.z_min, self.z_max = 0.91, 1.40
        raw = [[0.095 for _ in range(self.nx)] for _ in range(self.nz)]
        for iz in range(self.nz):
            z = self.z_min + (self.z_max - self.z_min) * (iz / (self.nz - 1))
            for ix in range(self.nx):
                x = self.x_min + (self.x_max - self.x_min) * (ix / (self.nx - 1))
                # Mirror-safe max hit across +x and -x so pack is mathematically symmetric
                ys = []
                for sx in (x, -x):
                    for dx in (-0.002, 0.0, 0.002):
                        for dz in (-0.002, 0.0, 0.002):
                            hit, _nrm, _idx, _d = suit_bvh.ray_cast(
                                Vector((sx + dx, 0.55, z + dz)),
                                Vector((0.0, -1.0, 0.0)),
                                0.65,
                            )
                            if hit is not None:
                                ys.append(hit.y)
                if ys:
                    raw[iz][ix] = max(ys)
                else:
                    loc, _nrm, _idx, _d = suit_bvh.find_nearest(Vector((x, 0.18, z)))
                    raw[iz][ix] = loc.y if loc is not None else 0.105

        # Gentle 2D Gaussian mollification (preserving upper envelope so crinkles never pierce pack)
        smooth = [[0.0 for _ in range(self.nx)] for _ in range(self.nz)]
        for iz in range(self.nz):
            for ix in range(self.nx):
                num, den = 0.0, 0.0
                for jz in range(max(0, iz - 1), min(self.nz, iz + 2)):
                    for jx in range(max(0, ix - 1), min(self.nx, ix + 2)):
                        d2 = (jz - iz) ** 2 + (jx - ix) ** 2
                        w = math.exp(-d2 / 1.4)
                        num += w * raw[jz][jx]
                        den += w
                smooth[iz][ix] = num / den

        for iz in range(self.nz):
            for ix in range(self.nx):
                if smooth[iz][ix] < raw[iz][ix]:
                    smooth[iz][ix] = 0.50 * smooth[iz][ix] + 0.50 * raw[iz][ix]
        self.grid = smooth
        self.raw = raw

    def sample_suit_y(self, x: float, z: float) -> float:
        ux = _clamp((x - self.x_min) / (self.x_max - self.x_min), 0.0, 1.0) * (self.nx - 1)
        uz = _clamp((z - self.z_min) / (self.z_max - self.z_min), 0.0, 1.0) * (self.nz - 1)
        ix0 = min(self.nx - 2, int(ux))
        iz0 = min(self.nz - 2, int(uz))
        tx = ux - ix0
        tz = uz - iz0
        v00 = self.grid[iz0][ix0]
        v10 = self.grid[iz0][ix0 + 1]
        v01 = self.grid[iz0 + 1][ix0]
        v11 = self.grid[iz0 + 1][ix0 + 1]
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz

    def sample_pack_back_y(self, x: float, z: float) -> float:
        """Exact contoured ergonomic back panel Y coordinate for (x, z).

        - Hugs Talia's Tyvek lumbar curve snugly (~4.0–5.5 mm clearance, 0 daylight gap, 0 penetration)
        - Recesses smoothly to ~8.5–9.5 mm behind where 04 rear harness webbing straps cross the scapula
          (|X| in [0.055..0.125], Z in [1.02..1.375]) so harness straps pass cleanly without clipping!
        - Clamps flank wrap-forward cleanly so outer ribs stay structured & crisp.
        """
        sy = self.sample_suit_y(x, z)
        sy_center = self.sample_suit_y(0.0, z)
        ax = abs(x)
        in_x = _smoothstep(0.042, 0.072, ax) * (1.0 - 0.15 * _smoothstep(0.118, 0.145, ax))
        in_z = _smoothstep(1.015, 1.095, z)
        strap_channel = in_x * in_z
        gap = GAP_CENTER_LUMBAR * (1.0 - strap_channel) + GAP_STRAP_LANE * strap_channel
        y_local_clear = sy + gap
        # At outer waist flanks, prevent sharp inward bend while keeping center/lumbar tightly hugged
        flank_curve = sy_center + GAP_CENTER_LUMBAR - 0.015 * ((ax / MAIN_HW_BASE) ** 1.8)
        return max(y_local_clear, flank_curve)

    def sample_pack_front_y(self, x: float, z: float) -> float:
        """Outer +Y front plane of the main clamshell compartment (structured flat face w/ subtle dome)."""
        hw = max(0.04, main_half_width(z))
        nx = _clamp(abs(x) / hw, 0.0, 1.0)
        sy_spine = max(self.sample_suit_y(0.0, z), self.sample_suit_y(0.06, z))
        y_front_flat = sy_spine + GAP_CENTER_LUMBAR + main_depth_profile(z)
        y_back_local = self.sample_pack_back_y(x, z)
        crown_bulge = 0.010 * (1.0 - nx * nx)
        return max(y_back_local + 0.056, y_front_flat + crown_bulge - 0.008 * (nx ** 2.4))


# ---------------------------------------------------------------------------
# PBR Material Builders (Packed Image Textures, OpenGL +Y Normals, sheen=0.0)
# ---------------------------------------------------------------------------

def _load_tex(filename: str, is_srgb: bool) -> bpy.types.Image:
    p = TEX_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Missing texture {p}; run generate_textures.py first")
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    return img


def build_textured_pbr_mat(
    name: str,
    prefix: str,
    uv_scale: float = 1.0,
    metallic: float = 0.0,
    spec_ior: float = 0.36,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.45,
    normal_strength: float = 1.0,
    ao_dark: float = 0.42,
    ao_dist: float = 0.035,
    use_wear_attr: bool = False,
    wear_factor: float = 0.36,
) -> bpy.types.Material:
    mat, nt, bsdf, _ = cu._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1200, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1000, 0)
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    img_col = _load_tex(f"{prefix}_albedo.png", is_srgb=True)
    img_rgh = _load_tex(f"{prefix}_roughness.png", is_srgb=False)
    img_nrm = _load_tex(f"{prefix}_normal.png", is_srgb=False)

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = img_col
    t_col.location = (-740, 260)
    nt.links.new(mp.outputs["Vector"], t_col.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = img_rgh
    t_rgh.location = (-740, -30)
    nt.links.new(mp.outputs["Vector"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = img_nrm
    t_nrm.location = (-740, -340)
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])

    color_out = t_col.outputs["Color"]
    if ao_dark > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_dist
        ao.location = (-440, 420)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = ao_dark
        mix_ao.location = (-200, 280)
        nt.links.new(color_out, mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        color_out = mix_ao.outputs["Result"]

    if use_wear_attr:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "pack_wear"
        attr.location = (-440, 120)
        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.blend_type = "MULTIPLY"
        mix_w.inputs["Factor"].default_value = wear_factor
        mix_w.location = (-20, 220)
        nt.links.new(color_out, mix_w.inputs["A"])
        nt.links.new(attr.outputs["Color"], mix_w.inputs["B"])
        color_out = mix_w.outputs["Result"]

    nt.links.new(color_out, bsdf.inputs["Base Color"])

    # Safe linear floor clamp guaranteeing roughness >= 0.045 even after texture sampling
    mr_r = nt.nodes.new("ShaderNodeMath")
    mr_r.operation = "MAXIMUM"
    mr_r.use_clamp = True
    mr_r.inputs[1].default_value = 0.045
    mr_r.location = (-160, -40)
    nt.links.new(t_rgh.outputs["Color"], mr_r.inputs[0])
    nt.links.new(mr_r.outputs["Value"], bsdf.inputs["Roughness"])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    nmap.location = (-180, -320)
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(0.045, coat_roughness)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


def build_stitch_material(name: str, hex_srgb: str = "#403D34") -> bpy.types.Material:
    mat, _nt, bsdf, _ = cu._new_material(name)
    h = hex_srgb.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    bsdf.inputs["Base Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.45
    return cu.enforce_pbr_invariants(mat)


def build_all_materials() -> dict[str, bpy.types.Material]:
    return {
        "cordura_stone": build_textured_pbr_mat(
            "Mat_Pack_CorduraStone", "cordura_stone_grey", uv_scale=6.5,
            metallic=0.0, spec_ior=0.35, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=0.95, ao_dark=0.44, ao_dist=0.045, use_wear_attr=True, wear_factor=0.34,
        ),
        "cordura_trim": build_textured_pbr_mat(
            "Mat_Pack_CorduraTrim", "cordura_stone_trim", uv_scale=8.0,
            metallic=0.0, spec_ior=0.34, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=0.90, ao_dark=0.48, ao_dist=0.030, use_wear_attr=False,
        ),
        "molle_olive": build_textured_pbr_mat(
            "Mat_Pack_MolleOlive", "molle_olive", uv_scale=1.0,
            metallic=0.0, spec_ior=0.34, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.10, ao_dark=0.52, ao_dist=0.025,
        ),
        "velcro": build_textured_pbr_mat(
            "Mat_Pack_VelcroLoop", "velcro_loop_stone", uv_scale=15.0,
            metallic=0.0, spec_ior=0.22, coat_weight=0.0, coat_roughness=0.48,
            normal_strength=1.15, ao_dark=0.38, ao_dist=0.020,
        ),
        "zipper": build_textured_pbr_mat(
            "Mat_Pack_ZipperTrack", "zipper_track", uv_scale=1.0,
            metallic=0.14, spec_ior=0.48, coat_weight=0.05, coat_roughness=0.32,
            normal_strength=1.35, ao_dark=0.40, ao_dist=0.015,
        ),
        "paracord": build_textured_pbr_mat(
            "Mat_Pack_Paracord", "paracord_olive", uv_scale=1.0,
            metallic=0.0, spec_ior=0.30, coat_weight=0.0, coat_roughness=0.45,
            normal_strength=1.20, ao_dark=0.40, ao_dist=0.015,
        ),
        "hardware": build_textured_pbr_mat(
            "Mat_Pack_HardwareBlack", "hardware_matte_black", uv_scale=11.0,
            metallic=0.08, spec_ior=0.56, coat_weight=0.14, coat_roughness=0.24,
            normal_strength=0.85, ao_dark=0.36, ao_dist=0.020,
        ),
        "canister": build_textured_pbr_mat(
            "Mat_Pack_CanisterGreyOlive", "canister_grey_olive", uv_scale=1.0,
            metallic=0.06, spec_ior=0.50, coat_weight=0.10, coat_roughness=0.32,
            normal_strength=0.85, ao_dark=0.42, ao_dist=0.030,
        ),
        "stitch": build_stitch_material("Mat_Pack_StitchOlive", "#403D34"),
    }


# ---------------------------------------------------------------------------
# Procedural Pure-Quad Geometry Builders
# ---------------------------------------------------------------------------

def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> bpy.types.Object:
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def _finalize_obj(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    angle_deg: float = 42.0,
    unwrap_td: float | None = 1.0,
) -> bpy.types.Object:
    _assign_mat(obj, mat)
    cu.sanitize_mesh(obj, merge_dist=1e-5, apply_scale=True, remove_unused_materials=True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.poke(bm, faces=ngons)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()
    if unwrap_td is not None:
        cu.unwrap_and_normalize_uv(obj, target_texel_density=unwrap_td, angle_limit_deg=62.0, island_margin=0.015)
    cu.apply_smooth_by_angle(obj, angle_deg=angle_deg, weighted_normal=False)
    return obj


def _set_pack_wear_attr(obj: bpy.types.Object, z0: float, z1: float, base_darken: float = 0.24) -> None:
    """Subtle height/edge grime & crevice darkening via FLOAT_COLOR attribute `pack_wear`."""
    mesh = obj.data
    attr = mesh.color_attributes.get("pack_wear")
    if attr is None:
        attr = mesh.color_attributes.new(name="pack_wear", type="FLOAT_COLOR", domain="POINT")
    zs = [v.co.z for v in mesh.vertices]
    span = max(0.01, z1 - z0)
    for i, v in enumerate(mesh.vertices):
        zn = _clamp((zs[i] - z0) / span, 0.0, 1.0)
        # Mild bottom dust/grime + subtle inner seam shadow near -Y
        bot_dirt = (1.0 - _smoothstep(0.0, 0.34, zn)) * base_darken
        top_lift = _smoothstep(0.68, 1.0, zn) * 0.06
        back_ao = (1.0 - _smoothstep(0.11, 0.17, v.co.y)) * 0.10
        edge_ao = _smoothstep(0.09, 0.13, abs(v.co.x)) * 0.06
        val = _clamp(1.0 - bot_dirt - back_ao - edge_ao + top_lift, 0.66, 1.06)
        attr.data[i].color = (val, val * 0.995, val * 0.975, 1.0)


def _build_rounded_box_grid(
    name: str,
    nx: int,
    ny: int,
    nz: int,
    map_fn: Callable[[float, float, float], Vector],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Pure-quad subdivided cube grid mapped smoothly by map_fn(ux, uy, uz) for u in [-1, 1]^3."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(
        bm, edges=list(bm.edges), cuts=max(nx, ny, nz) - 1, use_grid_fill=True
    )
    # Wait: uniform cuts keeps topology 100% symmetric & pure quads; map exact coordinates cleanly
    for v in bm.verts:
        v.co = map_fn(v.co.x, v.co.y, v.co.z)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def create_closed_tube(
    name: str,
    points: Sequence[Vector],
    radius: float = 0.0024,
    sides: int = 8,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Seamless watertight closed-loop piping welt (torus topology, zero caps, zero non-manifold edges)."""
    pts = [Vector(p) for p in points]
    n = len(pts)
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    prev_nrm = Vector((0.0, 1.0, 0.0))
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        t = (p_next - p_prev)
        if t.length < 1e-6:
            t = Vector((1.0, 0.0, 0.0))
        t.normalize()
        # Parallel-transport frame avoids sudden twist
        nrm = prev_nrm - t * prev_nrm.dot(t)
        if nrm.length < 1e-5:
            ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            nrm = ref - t * ref.dot(t)
        nrm.normalize()
        prev_nrm = nrm
        binrm = t.cross(nrm).normalized()
        ring = [
            bm.verts.new(p_curr + (nrm * math.cos(2.0 * math.pi * k / sides) + binrm * math.sin(2.0 * math.pi * k / sides)) * radius)
            for k in range(sides)
        ]
        rings.append(ring)
    for i in range(n):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        for k in range(sides):
            kn = (k + 1) % sides
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def build_main_clamshell(
    field: BackSurfaceField,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Build contoured ergonomic clamshell pack body + piping welts + main zipper track + pullers."""
    def map_main(ux: float, uy: float, uz: float) -> Vector:
        sx = math.copysign(abs(ux) ** 0.90, ux)
        sz_raw = 0.5 * (uz + 1.0)
        corner_r = math.sqrt(max(0.0, (abs(ux) ** 4.4) * 0.5 + (abs(uz) ** 4.4) * 0.5))
        round_shrink = 1.0 - 0.055 * _smoothstep(0.76, 1.06, corner_r)
        depth_round = 1.0 - 0.12 * (abs(uy) ** 3.4) * (abs(sx) ** 2.0 + abs(uz) ** 2.2) * 0.42

        z = Z_BOT + sz_raw * PACK_HEIGHT
        hw = main_half_width(z)
        x = sx * hw * round_shrink * depth_round

        y_back = field.sample_pack_back_y(x, z)
        y_front = field.sample_pack_front_y(x, z)
        y_mid = 0.5 * (y_back + y_front)
        half_d = 0.5 * (y_front - y_back)

        wy = math.copysign(abs(uy) ** 0.72, uy)
        lumbar_bulge = 0.0
        if uy < -0.5:
            b_fac = _smoothstep(-0.5, -1.0, uy)
            channel = 1.0 - math.exp(-((abs(x) / 0.022) ** 2))
            rib = 0.0022 * math.sin(sz_raw * math.pi * 6.0) ** 2 * channel
            lumbar_bulge = b_fac * rib

        zip_groove = -0.0008 * math.exp(-(((uy - 0.22) / 0.14) ** 2)) * _smoothstep(0.72, 0.99, abs(ux))
        soft_bulge = 0.0038 * (1.0 - uz * uz) * (1.0 - uy * uy) * _smoothstep(0.45, 0.95, abs(ux))
        lower_crease = -0.0012 * math.sin(sz_raw * math.pi * 9.0) * (1.0 - _smoothstep(0.0, 0.42, sz_raw)) * _smoothstep(0.60, 0.98, abs(ux))

        y = y_mid + wy * half_d + lumbar_bulge
        x_out = x + math.copysign(zip_groove + soft_bulge + lower_crease, x) if abs(x) > 1e-4 else x
        if uz < -0.92:
            z = z + 0.006 * ((-0.92 - uz) / 0.08) * (abs(uy) ** 2.2)
        if uz > 0.92:
            z = z - 0.006 * ((uz - 0.92) / 0.08) * (abs(uy) ** 2.0)
        return Vector((x_out, y, z))

    body = _build_rounded_box_grid("Talia_Pack_MainBody", 16, 16, 16, map_main, col)
    _set_pack_wear_attr(body, Z_BOT, Z_TOP, base_darken=0.22)
    _finalize_obj(body, mats["cordura_stone"], angle_deg=48.0, unwrap_td=1.0)

    extras: list[bpy.types.Object] = []

    def sample_perimeter_loop(uy_val: float, n_pts: int = 84, offset_nrm: float = 0.0014) -> list[Vector]:
        pts: list[Vector] = []
        for i in range(n_pts):
            t = 2.0 * math.pi * i / n_pts
            ct, st = math.cos(t), math.sin(t)
            denom = (abs(ct) ** 4.4 + abs(st) ** 4.4) ** (1.0 / 4.4)
            ux = _clamp(ct / denom, -1.0, 1.0)
            uz = _clamp(st / denom, -1.0, 1.0)
            p = map_main(ux, uy_val, uz)
            d = Vector((ux, 0.0, uz)).normalized()
            pts.append(p + d * offset_nrm)
        return pts

    for tag, uy_val in (("BackPiping", -0.78), ("FrontPiping", 0.78)):
        loop_pts = sample_perimeter_loop(uy_val, n_pts=88, offset_nrm=0.0015)
        pip = create_closed_tube(f"Talia_Pack_{tag}", loop_pts, radius=0.0024, sides=8, col=col)
        _finalize_obj(pip, mats["cordura_trim"], angle_deg=55.0, unwrap_td=1.0)
        extras.append(pip)

    # Main clamshell zipper track conformed cleanly onto MainBody BVH (+1.8 mm proud, ZERO clipping!)
    body_bvh = cu.build_bvh_from_object(body, evaluated=True)
    zip_pts: list[Vector] = []
    zip_nrms: list[Vector] = []
    n_zip = 64
    for i in range(n_zip):
        t = math.pi * (0.04 + 0.92 * i / (n_zip - 1))
        ct, st = math.cos(t), math.sin(t)
        denom = (abs(ct) ** 4.4 + abs(st) ** 4.4) ** (1.0 / 4.4)
        ux = _clamp(ct / denom, -1.0, 1.0)
        uz = _clamp(0.24 + 0.76 * (st / denom), 0.24, 1.0)
        p_raw = map_main(ux, 0.26, uz)
        loc, nrm, _idx, _d = body_bvh.find_nearest(p_raw)
        if loc is not None and nrm is not None:
            out_n = nrm.normalized()
            zip_pts.append(loc + out_n * 0.0018)
            zip_nrms.append(out_n)
        else:
            out_n = Vector((ux * 0.92, 0.14, max(0.0, uz) * 0.85)).normalized()
            zip_pts.append(p_raw + out_n * 0.0020)
            zip_nrms.append(out_n)
    zip_obj = create_uv_strap("Talia_Pack_MainZipper", zip_pts, zip_nrms, width=0.015, thickness=0.0036, uv_u_scale=18.0, col=col)
    _finalize_obj(zip_obj, mats["zipper"], angle_deg=42.0, unwrap_td=None)
    extras.append(zip_obj)

    # Symmetric dual clamshell zipper sliders + paracord pull loops near top center (exact L<->R symmetry!)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        idx = int(n_zip * (0.43 if sgn > 0 else 0.57))
        sp = zip_pts[idx]
        sn = zip_nrms[idx]
        tang = (zip_pts[min(n_zip - 1, idx + 1)] - zip_pts[max(0, idx - 1)]).normalized()
        rot = _frame_euler(tang, sn)
        slider = cu.create_buckle(f"Talia_Pack_MainZipSlider_{side}", width=0.011, length=0.016, thickness=0.006, location=tuple(sp + sn * 0.0028), rotation=tuple(rot), col=col)
        _finalize_obj(slider, mats["hardware"], angle_deg=35.0, unwrap_td=1.0)
        extras.append(slider)
        pull_pts = [
            sp + sn * 0.0055,
            sp + sn * 0.010 + tang * (0.012 * sgn),
            sp + sn * 0.006 + tang * (0.025 * sgn) + Vector((0, 0, -0.008)),
            sp + sn * 0.004 + tang * (0.012 * sgn) + Vector((0, 0, -0.012)),
        ]
        cord = cu.create_tube_along_points(f"Talia_Pack_MainZipPull_{side}", pull_pts, radius=0.0016, sides=8, closed_caps=True, col=col)
        _finalize_obj(cord, mats["paracord"], angle_deg=55.0, unwrap_td=1.0)
        extras.append(cord)

    return body, extras


def _frame_euler(along: Vector, normal: Vector) -> Euler:
    """Return XYZ Euler aligning local Z along `along`, local Y along `normal`."""
    z_ax = along.normalized()
    y_ax = (normal - z_ax * normal.dot(z_ax))
    if y_ax.length < 1e-6:
        y_ax = Vector((0.0, 1.0, 0.0))
    y_ax.normalize()
    x_ax = y_ax.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    rot_m = Matrix((x_ax, y_ax, z_ax)).transposed()
    return rot_m.to_euler("XYZ")


def create_uv_strap(
    name: str,
    points: Sequence[Vector],
    normals: Sequence[Vector],
    width: float = 0.022,
    thickness: float = 0.0040,
    uv_u_scale: float = 10.0,
    col: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Beveled solid strap loft with clean arc-length UVs (U=along strap, V=across width)."""
    pts = [Vector(p) for p in points]
    nrms = [Vector(n).normalized() for n in normals]
    hw, ht = width * 0.5, thickness * 0.5
    ch = min(hw, ht) * 0.28
    # 8-vertex chamfered rectangle profile
    prof = [
        (-hw + ch, -ht), (hw - ch, -ht),
        (hw, -ht + ch), (hw, ht - ch),
        (hw - ch, ht), (-hw + ch, ht),
        (-hw, ht - ch), (-hw, -ht + ch),
    ]
    v_coords = [0.08, 0.92, 0.98, 0.98, 0.92, 0.08, 0.02, 0.02]

    cum = [0.0]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + (p1 - p0).length)

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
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
        ring = [bm.verts.new(p + side * u + n_orth * v) for (u, v) in prof]
        rings.append(ring)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    m = len(prof)
    for r_i in range(len(rings) - 1):
        u0 = cum[r_i] * uv_u_scale
        u1 = cum[r_i + 1] * uv_u_scale
        for k in range(m):
            kn = (k + 1) % m
            f = bm.faces.new((rings[r_i][k], rings[r_i][kn], rings[r_i + 1][kn], rings[r_i + 1][k]))
            vv0, vv1 = v_coords[k], v_coords[kn]
            uvs = ((u0, vv0), (u0, vv1), (u1, vv1), (u1, vv0))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    # Quad end caps (split 8-gon into clean quads via opposite pairs — zero n-gons!)
    def _cap_ring_quads(r: list[bmesh.types.BMVert], rev: bool, u_val: float) -> None:
        # 8-ring indices 0..7 -> 3 clean quads: (0,1,2,3)? wait: (7,0,1,2), (6,7,2,3), (5,6,3,4)
        quads = [(7, 0, 1, 2), (6, 7, 2, 3), (5, 6, 3, 4)]
        for q in quads:
            verts = [r[idx] for idx in (reversed(q) if rev else q)]
            f = bm.faces.new(verts)
            for loop in f.loops:
                loop[uv_layer].uv = (u_val, 0.5)

    _cap_ring_quads(rings[0], rev=True, u_val=0.0)
    _cap_ring_quads(rings[-1], rev=False, u_val=cum[-1] * uv_u_scale)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


def _build_front_pouch(
    name: str,
    field: BackSurfaceField,
    z0: float,
    z1: float,
    hw: float,
    depth: float,
    bulge: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, Callable[[float, float], Vector]]:
    """Build a rounded gusseted front zippered pouch cleanly seated into main clamshell +Y face."""
    zc = 0.5 * (z0 + z1)
    hh = 0.5 * (z1 - z0)

    def surface_front_y(x: float, z: float) -> float:
        nx = _clamp(abs(x) / max(1e-4, hw), 0.0, 1.0)
        nz = _clamp((z - zc) / max(1e-4, hh), -1.0, 1.0)
        base_y = field.sample_pack_front_y(x, z)
        dome = 1.0 - 0.16 * (nx ** 3.2) - 0.18 * (abs(nz) ** 3.2)
        soft = bulge * (1.0 - nx * nx) * (1.0 - nz * nz)
        return base_y + depth * dome + soft

    def map_pouch(ux: float, uy: float, uz: float) -> Vector:
        sx = math.copysign(abs(ux) ** 0.90, ux)
        sz = math.copysign(abs(uz) ** 0.92, uz)
        # Soft corner rounding along pouch outline
        cr = math.sqrt(max(0.0, (abs(ux) ** 4.0) * 0.5 + (abs(uz) ** 4.0) * 0.5))
        shrink = 1.0 - 0.10 * _smoothstep(0.72, 1.05, cr)
        # Slight rear taper where pouch sews flush into main body
        back_flare = 1.0 + 0.025 * _smoothstep(0.4, -1.0, uy)
        x = sx * hw * shrink * back_flare
        z = zc + sz * hh * shrink * back_flare
        y_base = field.sample_pack_front_y(x, z) - 0.008  # embedded 8 mm into main body for 0-gap sewn seam
        y_out = surface_front_y(x, z)
        # Rounded pillowy front edge
        wy = 0.5 * (uy + 1.0)
        edge_round = 1.0 - 0.14 * (max(0.0, uy) ** 2.6) * (abs(ux) ** 2.4 + abs(uz) ** 2.4) * 0.45
        y = y_base + (y_out - y_base) * (wy ** 0.78) * edge_round
        return Vector((x, y, z))

    obj = _build_rounded_box_grid(name, 16, 12, 16, map_pouch, col)
    _set_pack_wear_attr(obj, z0, z1, base_darken=0.18)
    _finalize_obj(obj, mats["cordura_stone"], angle_deg=46.0, unwrap_td=1.0)

    def query_front(x: float, z: float) -> Vector:
        return Vector((x, surface_front_y(x, z), z))

    return obj, query_front


def build_upper_admin_pocket(
    field: BackSurfaceField,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Upper front admin pocket w/ horizontal zipper welt, cord pull & stitched Velcro loop panel."""
    objs: list[bpy.types.Object] = []
    pouch, qf = _build_front_pouch(
        "Talia_Pack_UpperPocket", field, UP_Z0, UP_Z1, UP_HW, UP_DEPTH, bulge=0.005, col=col, mats=mats
    )
    objs.append(pouch)

    # Outer front piping loop
    pip_pts = []
    n_p = 64
    zc, hh = 0.5 * (UP_Z0 + UP_Z1), 0.5 * (UP_Z1 - UP_Z0)
    for i in range(n_p):
        t = 2.0 * math.pi * i / n_p
        ct, st = math.cos(t), math.sin(t)
        d = (abs(ct) ** 4.0 + abs(st) ** 4.0) ** (1.0 / 4.0)
        ux, uz = ct / d, st / d
        x = ux * UP_HW * 0.94
        z = zc + uz * hh * 0.93
        p = qf(x, z)
        pip_pts.append(p + Vector((0.0, -0.004, 0.0)))
    pip = create_closed_tube("Talia_Pack_UpperPiping", pip_pts, radius=0.0022, sides=8, col=col)
    _finalize_obj(pip, mats["cordura_trim"], angle_deg=55.0, unwrap_td=1.0)
    objs.append(pip)

    # Horizontal recessed zipper track + protective storm welt lip above it (Z ~ 1.318 m)
    zz = 1.318
    z_xs = [(-0.084 + 0.168 * i / 18) for i in range(19)]
    z_pts = [qf(x, zz) + Vector((0.0, 0.0012, 0.0)) for x in z_xs]
    z_nrms = [Vector((0.0, 1.0, 0.0)) for _ in z_xs]
    uzip = create_uv_strap("Talia_Pack_UpperZipper", z_pts, z_nrms, width=0.011, thickness=0.0024, uv_u_scale=20.0, col=col)
    _finalize_obj(uzip, mats["zipper"], angle_deg=42.0, unwrap_td=None)
    objs.append(uzip)

    lip_pts = [qf(x, zz + 0.0075) + Vector((0.0, 0.0028, 0.0)) for x in z_xs]
    ulip = create_uv_strap("Talia_Pack_UpperZipFlap", lip_pts, z_nrms, width=0.010, thickness=0.0034, uv_u_scale=8.0, col=col)
    _finalize_obj(ulip, mats["cordura_trim"], angle_deg=42.0, unwrap_td=None)
    objs.append(ulip)

    # Zipper slider & knotted paracord pull on Character LEFT (+X, viewer LEFT in back.jpg)
    sp = qf(0.068, zz) + Vector((0.0, 0.0040, 0.0))
    slider = cu.create_buckle("Talia_Pack_UpperZipSlider", width=0.010, length=0.014, thickness=0.0055, location=tuple(sp), rotation=(0.0, math.pi * 0.5, 0.0), col=col)
    _finalize_obj(slider, mats["hardware"], angle_deg=35.0, unwrap_td=1.0)
    objs.append(slider)
    cord_pts = [
        sp + Vector((0.004, 0.002, 0.0)),
        sp + Vector((0.011, 0.006, -0.006)),
        sp + Vector((0.013, 0.004, -0.020)),
        sp + Vector((0.006, 0.003, -0.018)),
    ]
    pull = cu.create_tube_along_points("Talia_Pack_UpperZipPull", cord_pts, radius=0.0014, sides=8, closed_caps=True, col=col)
    _finalize_obj(pull, mats["paracord"], angle_deg=55.0, unwrap_td=1.0)
    objs.append(pull)

    # Matte fuzzy loop Velcro patch panel (Z 1.236..1.304 m, W 0.160 m) + double stitch border
    v_hw, v_z0, v_z1 = 0.079, 1.236, 1.304
    v_zc, v_hh = 0.5 * (v_z0 + v_z1), 0.5 * (v_z1 - v_z0)

    def map_velcro(ux: float, uy: float, uz: float) -> Vector:
        cr = math.sqrt(max(0.0, (abs(ux) ** 8.0) * 0.5 + (abs(uz) ** 8.0) * 0.5))
        shrink = 1.0 - 0.04 * _smoothstep(0.84, 1.04, cr)
        x = ux * v_hw * shrink
        z = v_zc + uz * v_hh * shrink
        p = qf(x, z)
        depth_v = 0.0034 * (0.5 * (uy + 1.0)) - 0.0012
        return Vector((x, p.y + depth_v, z))

    velcro = _build_rounded_box_grid("Talia_Pack_VelcroPanel", 14, 4, 8, map_velcro, col)
    _finalize_obj(velcro, mats["velcro"], angle_deg=38.0, unwrap_td=1.0)
    objs.append(velcro)

    # Perimeter saddle-stitch line around Velcro border
    s_pts: list[Vector] = []
    for k in range(28):
        x = -v_hw * 0.94 + 2.0 * v_hw * 0.94 * (k / 27)
        s_pts.append(qf(x, v_z0 + 0.0032) + Vector((0, 0.0024, 0)))
    for k in range(1, 14):
        z = v_z0 + 0.0032 + (v_z1 - v_z0 - 0.0064) * (k / 13)
        s_pts.append(qf(v_hw * 0.94, z) + Vector((0, 0.0024, 0)))
    for k in range(1, 28):
        x = v_hw * 0.94 - 2.0 * v_hw * 0.94 * (k / 27)
        s_pts.append(qf(x, v_z1 - 0.0032) + Vector((0, 0.0024, 0)))
    for k in range(1, 14):
        z = v_z1 - 0.0032 - (v_z1 - v_z0 - 0.0064) * (k / 13)
        s_pts.append(qf(-v_hw * 0.94, z) + Vector((0, 0.0024, 0)))
    v_stitch = cu.create_stitch_line(
        "Talia_Pack_VelcroStitch", s_pts, normal=Vector((0.0, 1.0, 0.0)),
        stitch_len=0.0042, gap_len=0.0026, thread_radius=0.0008, col=col,
    )
    _finalize_obj(v_stitch, mats["stitch"], angle_deg=55.0, unwrap_td=1.0)
    objs.append(v_stitch)

    return objs, {"z_span": [UP_Z0, UP_Z1], "velcro_bounds_x": [-v_hw, v_hw], "velcro_bounds_z": [v_z0, v_z1]}


def build_fastex_buckle(
    name: str,
    center: Vector,
    normal: Vector,
    along: Vector,
    width: float,
    length: float,
    thickness: float,
    col: bpy.types.Collection,
    mat_hw: bpy.types.Material,
) -> bpy.types.Object:
    """Detailed multi-part acetal Fastex side-release buckle (100% manifold, 0 shared coplanar edges)."""
    parts = [
        # Female socket body (upper half along +Z)
        (Vector((0.0, 0.0, length * 0.22)), (width * 0.94, thickness, length * 0.50)),
        # Side release ears (slightly thicker so zero coplanar Y faces)
        (Vector((-width * 0.44, 0.0, -length * 0.04)), (width * 0.22, thickness * 1.18, length * 0.34)),
        (Vector((width * 0.44, 0.0, -length * 0.04)), (width * 0.22, thickness * 1.18, length * 0.34)),
        # Male bridge head (lower half along -Z)
        (Vector((0.0, 0.0, -length * 0.27)), (width * 0.88, thickness * 0.92, length * 0.30)),
        # Outer molded spine bars top/bottom
        (Vector((0.0, thickness * 0.16, -length * 0.44)), (width * 0.98, thickness * 0.84, length * 0.12)),
        (Vector((0.0, thickness * 0.16, length * 0.46)), (width * 0.98, thickness * 0.84, length * 0.12)),
        # Center thumb rib on female housing face
        (Vector((0.0, thickness * 0.48, length * 0.16)), (width * 0.52, thickness * 0.24, length * 0.26)),
    ]
    bm = bmesh.new()
    bev_off = min(width, thickness) * 0.11
    for tr, sc in parts:
        pbm = bmesh.new()
        bmesh.ops.create_cube(
            pbm, size=1.0,
            matrix=Matrix.Translation(tr) @ Matrix.Diagonal((sc[0], sc[1], sc[2], 1.0)),
        )
        bmesh.ops.bevel(
            pbm, geom=list(pbm.edges), offset=min(bev_off, min(sc) * 0.22),
            segments=2, affect="EDGES", clamp_overlap=True,
        )
        v_map = [bm.verts.new(v.co) for v in pbm.verts]
        for f in pbm.faces:
            bm.faces.new([v_map[v.index] for v in f.verts])
        pbm.free()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = _frame_euler(along, normal)
    col.objects.link(obj)
    _finalize_obj(obj, mat_hw, angle_deg=36.0, unwrap_td=1.0)
    return obj


def build_lower_molle_pouch(
    field: BackSurfaceField,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], Callable[[float, float], Vector]]:
    """Lower front zippered pouch w/ 5 horizontal rows of bar-tacked olive MOLLE + twin vertical compression straps & Fastex buckles."""
    objs: list[bpy.types.Object] = []
    pouch, qf = _build_front_pouch(
        "Talia_Pack_LowerPocket", field, LO_Z0, LO_Z1, LO_HW, LO_DEPTH, bulge=0.006, col=col, mats=mats
    )
    objs.append(pouch)

    # Outer perimeter piping
    zc, hh = 0.5 * (LO_Z0 + LO_Z1), 0.5 * (LO_Z1 - LO_Z0)
    pip_pts = []
    for i in range(72):
        t = 2.0 * math.pi * i / 72
        ct, st = math.cos(t), math.sin(t)
        d = (abs(ct) ** 4.0 + abs(st) ** 4.0) ** (1.0 / 4.0)
        ux, uz = ct / d, st / d
        p = qf(ux * LO_HW * 0.94, zc + uz * hh * 0.94)
        pip_pts.append(p + Vector((0.0, -0.0045, 0.0)))
    pip = create_closed_tube("Talia_Pack_LowerPiping", pip_pts, radius=0.0024, sides=8, col=col)
    _finalize_obj(pip, mats["cordura_trim"], angle_deg=55.0, unwrap_td=1.0)
    objs.append(pip)

    # Lower pouch curved upper zipper track conformed cleanly onto pouch BVH (+1.5 mm proud, ZERO clipping!)
    lp_bvh = cu.build_bvh_from_object(pouch, evaluated=True)
    zip_pts: list[Vector] = []
    zip_nrms: list[Vector] = []
    for i in range(40):
        t = math.pi * (0.06 + 0.88 * i / 39)
        ct, st = math.cos(t), math.sin(t)
        d = (abs(ct) ** 4.0 + abs(st) ** 4.0) ** (1.0 / 4.0)
        x = (ct / d) * LO_HW * 0.99
        z = zc + (-0.08 + 1.07 * (st / d)) * hh
        p_probe = qf(x, z) + Vector((0.0, -0.020, 0.0))
        loc, nrm, _idx, _d = lp_bvh.find_nearest(p_probe)
        if loc is not None and nrm is not None:
            out_n = nrm.normalized()
            zip_pts.append(loc + out_n * 0.0015)
            zip_nrms.append(out_n)
        else:
            out_n = Vector((ct * 0.55, 0.80, max(0.0, st) * 0.45)).normalized()
            zip_pts.append(p_probe + out_n * 0.0030)
            zip_nrms.append(out_n)
    lzip = create_uv_strap("Talia_Pack_LowerZipper", zip_pts, zip_nrms, width=0.012, thickness=0.0030, uv_u_scale=19.0, col=col)
    _finalize_obj(lzip, mats["zipper"], angle_deg=42.0, unwrap_td=None)
    objs.append(lzip)

    # 5 horizontal rows of olive PALS/MOLLE webbing (bar_count=5 stitched cells across width!)
    molle_zs = [1.004, 1.043, 1.082, 1.121, 1.160]
    molle_hw = 0.097
    bar_count = 5
    bartack_pts_all: list[bpy.types.Object] = []
    for r_idx, mz in enumerate(molle_zs):
        n_s = bar_count * 6 + 1
        m_pts: list[Vector] = []
        m_nrms: list[Vector] = []
        for i in range(n_s):
            u = i / (n_s - 1)
            x = -molle_hw + 2.0 * molle_hw * u
            phase = (u * bar_count) % 1.0
            arch = math.sin(phase * math.pi) * 0.0028
            p = qf(x, mz)
            m_pts.append(Vector((x, p.y + 0.0018 + arch, mz)))
            nx = _clamp(x / (LO_HW * 1.4), -0.35, 0.35)
            m_nrms.append(Vector((nx, 1.0, 0.0)).normalized())
        strip = create_uv_strap(
            f"Talia_Pack_MolleRow_{r_idx + 1}", m_pts, m_nrms,
            width=0.0205, thickness=0.0038, uv_u_scale=12.0, col=col,
        )
        _finalize_obj(strip, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(strip)

        for b_i in range(bar_count + 1):
            bx = -molle_hw + 2.0 * molle_hw * (b_i / bar_count)
            bp = qf(bx, mz)
            bt = cu.create_strap_along_points(
                f"Talia_Pack_MolleBarTack_{r_idx + 1}_{b_i}",
                [Vector((bx, bp.y + 0.0041, mz - 0.0092)), Vector((bx, bp.y + 0.0041, mz + 0.0092))],
                [Vector((0, 1, 0)), Vector((0, 1, 0))],
                width=0.0032, thickness=0.0014, bevel_segments=1, col=col,
            )
            bartack_pts_all.append(bt)

    bartacks = cu.join_objects(bartack_pts_all, "Talia_Pack_MolleBarTacks")
    _finalize_obj(bartacks, mats["stitch"], angle_deg=45.0, unwrap_td=1.0)
    objs.append(bartacks)

    # Twin vertical olive compression straps + matte-black Fastex buckles at X = ±0.045 m
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        cx = sgn * 0.045
        up_pts = [
            Vector((cx, field.sample_pack_front_y(cx, 1.204) + 0.002, 1.206)),
            Vector((cx, qf(cx, 1.198).y - 0.012, 1.202)),
            Vector((cx, qf(cx, 1.186).y + 0.0045, 1.188)),
            Vector((cx, qf(cx, 1.160).y + 0.0076, 1.160)),
            Vector((cx, qf(cx, 1.140).y + 0.0078, 1.140)),
            Vector((cx, qf(cx, 1.124).y + 0.0076, 1.124)),
        ]
        up_nrms = [
            Vector((0.0, 0.35, 0.94)).normalized(),
            Vector((0.0, 0.65, 0.76)).normalized(),
            Vector((0.0, 0.92, 0.38)).normalized(),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
        ]
        st_up = create_uv_strap(f"Talia_Pack_FrontStrapTop_{side}", up_pts, up_nrms, width=0.021, thickness=0.0040, uv_u_scale=11.0, col=col)
        _finalize_obj(st_up, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(st_up)

        lo_pts = [
            Vector((cx, qf(cx, 1.108).y + 0.0076, 1.108)),
            Vector((cx, qf(cx, 1.082).y + 0.0076, 1.082)),
            Vector((cx, qf(cx, 1.043).y + 0.0076, 1.043)),
            Vector((cx, qf(cx, 1.004).y + 0.0076, 1.004)),
            Vector((cx, qf(cx, 0.985).y + 0.0045, 0.985)),
            Vector((cx, qf(cx, 0.974).y - 0.014, 0.972)),
            Vector((cx, field.sample_pack_front_y(cx, 0.966) + 0.001, 0.966)),
        ]
        lo_nrms = [
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 0.88, -0.46)).normalized(),
            Vector((0.0, 0.30, -0.95)).normalized(),
            Vector((0.0, -0.20, -0.98)).normalized(),
        ]
        st_lo = create_uv_strap(f"Talia_Pack_FrontStrapBot_{side}", lo_pts, lo_nrms, width=0.021, thickness=0.0040, uv_u_scale=11.0, col=col)
        _finalize_obj(st_lo, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(st_lo)

        bc = Vector((cx, qf(cx, 1.118).y + 0.0094, 1.118))
        bkl = build_fastex_buckle(
            f"Talia_Pack_FrontFastex_{side}", bc,
            normal=Vector((0.0, 1.0, 0.0)), along=Vector((0.0, 0.0, 1.0)),
            width=0.030, length=0.044, thickness=0.010, col=col, mat_hw=mats["hardware"],
        )
        objs.append(bkl)

        kp = Vector((cx, qf(cx, 1.076).y + 0.0080, 1.076))
        keeper = create_uv_strap(
            f"Talia_Pack_FrontKeeper_{side}",
            [kp + Vector((-0.013, 0.0, 0.0)), kp + Vector((0.013, 0.0, 0.0))],
            [Vector((0.0, 1.0, 0.0)), Vector((0.0, 1.0, 0.0))],
            width=0.010, thickness=0.0055, uv_u_scale=12.0, col=col,
        )
        _finalize_obj(keeper, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(keeper)

    return objs, qf


def build_side_pockets_and_canisters(
    field: BackSurfaceField,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> tuple[list[bpy.types.Object], dict]:
    """Symmetric L & R elasticized stone-grey side pockets holding matte grey-olive ribbed-cap decon canisters."""
    objs: list[bpy.types.Object] = []
    can_bounds = {}

    y_mid_back = field.sample_pack_back_y(0.11, 1.06)
    y_mid_front = field.sample_pack_front_y(0.11, 1.06)
    can_y = 0.52 * y_mid_back + 0.48 * y_mid_front + 0.004

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        cx = sgn * CAN_X_ABS
        # 1. Elasticated side pocket (closed manifold curved U-cup sewn to main pack flank)
        n_arc = 20
        n_z = 12
        bm = bmesh.new()
        outer_grid: list[list[bmesh.types.BMVert]] = []
        inner_grid: list[list[bmesh.types.BMVert]] = []
        wall_t = 0.0028
        for iz in range(n_z):
            v = iz / (n_z - 1)
            z = POCKET_Z_BOT + (POCKET_Z_TOP - POCKET_Z_BOT) * v
            # Pocket stays full-radius over entire canister (v >= 0.18), curving smoothly shut underneath!
            bot_round = 0.68 + 0.32 * _smoothstep(0.0, 0.18, v)
            top_cinch = 1.0 - 0.055 * _smoothstep(0.76, 1.0, v)
            r_out = (CAN_RADIUS + 0.0064) * bot_round * top_cinch
            r_in = r_out - wall_t
            o_row, i_row = [], []
            for ia in range(n_arc):
                u = ia / (n_arc - 1)
                ang = (u - 0.5) * math.radians(220.0)
                pleat = 0.0011 * math.sin(u * math.pi * 6.0) * (1.0 - v * 0.45) * _smoothstep(0.0, 0.25, v)
                dx_o = math.cos(ang) * (r_out + pleat) * sgn
                dy_o = math.sin(ang) * (r_out + pleat)
                edge_tuck = _smoothstep(0.70, 1.0, abs(2.0 * u - 1.0)) * 0.026 * sgn
                bot_tuck = (1.0 - _smoothstep(0.0, 0.17, v)) * 0.015 * sgn
                ox = cx + dx_o - edge_tuck - bot_tuck
                oy = can_y + dy_o
                ix = cx + math.cos(ang) * r_in * sgn - edge_tuck - bot_tuck
                iy = can_y + math.sin(ang) * r_in
                o_row.append(bm.verts.new(Vector((ox, oy, z))))
                i_row.append(bm.verts.new(Vector((ix, iy, z))))
            outer_grid.append(o_row)
            inner_grid.append(i_row)

        # Skin outer wall, inner wall, top rim, bottom rim, front & back seam ends
        for iz in range(n_z - 1):
            for ia in range(n_arc - 1):
                if sgn > 0:
                    bm.faces.new((outer_grid[iz][ia], outer_grid[iz][ia + 1], outer_grid[iz + 1][ia + 1], outer_grid[iz + 1][ia]))
                    bm.faces.new((inner_grid[iz][ia + 1], inner_grid[iz][ia], inner_grid[iz + 1][ia], inner_grid[iz + 1][ia + 1]))
                else:
                    bm.faces.new((outer_grid[iz][ia + 1], outer_grid[iz][ia], outer_grid[iz + 1][ia], outer_grid[iz + 1][ia + 1]))
                    bm.faces.new((inner_grid[iz][ia], inner_grid[iz][ia + 1], inner_grid[iz + 1][ia + 1], inner_grid[iz + 1][ia]))
        for ia in range(n_arc - 1):
            bm.faces.new((outer_grid[-1][ia], outer_grid[-1][ia + 1], inner_grid[-1][ia + 1], inner_grid[-1][ia]))
            bm.faces.new((inner_grid[0][ia], inner_grid[0][ia + 1], outer_grid[0][ia + 1], outer_grid[0][ia]))
        for iz in range(n_z - 1):
            bm.faces.new((inner_grid[iz][0], outer_grid[iz][0], outer_grid[iz + 1][0], inner_grid[iz + 1][0]))
            bm.faces.new((outer_grid[iz][-1], inner_grid[iz][-1], inner_grid[iz + 1][-1], outer_grid[iz + 1][-1]))

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        pm = bpy.data.meshes.new(f"Talia_Pack_SidePocket_{side}")
        bm.to_mesh(pm)
        bm.free()
        pobj = bpy.data.objects.new(f"Talia_Pack_SidePocket_{side}", pm)
        col.objects.link(pobj)
        _set_pack_wear_attr(pobj, POCKET_Z_BOT, POCKET_Z_TOP, base_darken=0.20)
        _finalize_obj(pobj, mats["cordura_stone"], angle_deg=48.0, unwrap_td=1.0)
        objs.append(pobj)

        # Solid bottom cradle floor recessed strictly INSIDE pocket cavity (zero visible protrusion!)
        fl_bm = bmesh.new()
        bmesh.ops.create_cone(
            fl_bm, cap_ends=True, cap_tris=False, segments=20,
            radius1=0.011, radius2=0.015, depth=0.008,
            matrix=Matrix.Translation((cx - sgn * 0.015, can_y, POCKET_Z_BOT + 0.015)),
        )
        bmesh.ops.recalc_face_normals(fl_bm, faces=fl_bm.faces)
        fl_m = bpy.data.meshes.new(f"Talia_Pack_PocketFloor_{side}")
        fl_bm.to_mesh(fl_m)
        fl_bm.free()
        fl_obj = bpy.data.objects.new(f"Talia_Pack_PocketFloor_{side}", fl_m)
        col.objects.link(fl_obj)
        _finalize_obj(fl_obj, mats["cordura_trim"], angle_deg=45.0, unwrap_td=1.0)
        objs.append(fl_obj)

        # Ruched elastic top lip binding band wrapping snugly around canister
        band_pts: list[Vector] = []
        band_nrms: list[Vector] = []
        for ia in range(28):
            u = ia / 27
            ang = (u - 0.5) * math.radians(212.0)
            gather = 0.0016 * math.sin(u * math.pi * 16.0)
            r_b = CAN_RADIUS + 0.0046 + gather
            tuck = _smoothstep(0.78, 1.0, abs(2.0 * u - 1.0)) * 0.017 * sgn
            px = cx + math.cos(ang) * r_b * sgn - tuck
            py = can_y + math.sin(ang) * r_b
            band_pts.append(Vector((px, py, POCKET_Z_TOP + 0.002)))
            band_nrms.append(Vector((math.cos(ang) * sgn, math.sin(ang), 0.12)).normalized())
        band = create_uv_strap(f"Talia_Pack_PocketElastic_{side}", band_pts, band_nrms, width=0.014, thickness=0.0045, uv_u_scale=14.0, col=col)
        _finalize_obj(band, mats["cordura_trim"], angle_deg=48.0, unwrap_td=None)
        objs.append(band)

        # 2. Matte grey-olive cylindrical decontamination canister w/ ribbed screw cap (lathed pure quads!)
        can = _build_decon_canister(f"Talia_Pack_Canister_{side}", cx, can_y, col, mats["canister"])
        objs.append(can)
        can_bounds[side] = {
            "center_xy": [round(cx, 5), round(can_y, 5)],
            "radius_m": CAN_RADIUS,
            "z_span_m": [CAN_Z_BOT, CAN_Z_CAP_TOP],
        }

    return objs, {"can_y_center_m": round(can_y, 5), "canisters": can_bounds}


def _build_decon_canister(
    name: str,
    cx: float,
    cy: float,
    col: bpy.types.Collection,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Detailed HDPE decontamination/water canister: rounded base, molded grip grooves, shoulder, neck collar & 28-rib screw cap."""
    # Profile (radius, z) bottom-to-top
    profile = [
        (0.004, CAN_Z_BOT),
        (0.018, CAN_Z_BOT),
        (0.0245, CAN_Z_BOT + 0.004),
        (CAN_RADIUS, CAN_Z_BOT + 0.012),
        (CAN_RADIUS, 1.036),
        (CAN_RADIUS - 0.0014, 1.041),
        (CAN_RADIUS - 0.0014, 1.048),
        (CAN_RADIUS, 1.053),
        (CAN_RADIUS, 1.098),
        (CAN_RADIUS - 0.0014, 1.103),
        (CAN_RADIUS - 0.0014, 1.110),
        (CAN_RADIUS, 1.115),
        (CAN_RADIUS, CAN_Z_SHOULDER - 0.004),
        (CAN_RADIUS - 0.0022, CAN_Z_SHOULDER + 0.005),
        (0.0218, CAN_Z_SHOULDER + 0.013),
        (0.0190, CAN_Z_CAP_BOT - 0.005),
        # Neck retention collar ring
        (0.0212, CAN_Z_CAP_BOT - 0.003),
        (0.0212, CAN_Z_CAP_BOT),
        (0.0188, CAN_Z_CAP_BOT + 0.001),
        # Ribbed screw cap (knurled radially on rings flagged below!)
        (0.0216, CAN_Z_CAP_BOT + 0.002),  # idx 19 (cap_bot)
        (0.0218, CAN_Z_CAP_BOT + 0.010),  # idx 20
        (0.0218, CAN_Z_CAP_TOP - 0.007),  # idx 21
        (0.0210, CAN_Z_CAP_TOP - 0.003),  # idx 22 (cap_top bevel)
        (0.0185, CAN_Z_CAP_TOP - 0.001),
        (0.0120, CAN_Z_CAP_TOP - 0.0005),
        # Slight recessed spout / center cap boss
        (0.0095, CAN_Z_CAP_TOP + 0.0030),
        (0.0085, CAN_Z_CAP_TOP + 0.0040),
        (0.0030, CAN_Z_CAP_TOP + 0.0040),
    ]
    rib_rings = {19, 20, 21, 22}
    segs = 56  # 28 crisp knurl ribs (alternating ridge/groove)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings: list[list[bmesh.types.BMVert]] = []
    for r_idx, (rad, z) in enumerate(profile):
        ring = []
        is_rib = r_idx in rib_rings
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            rr = rad
            if is_rib:
                rr += 0.0011 if (s % 2 == 0) else -0.0006
            ring.append(bm.verts.new(Vector((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr, z))))
        rings.append(ring)

    z_span = max(0.01, CAN_Z_CAP_TOP - CAN_Z_BOT)
    for ri in range(len(rings) - 1):
        v0 = (profile[ri][1] - CAN_Z_BOT) / z_span * 1.4
        v1 = (profile[ri + 1][1] - CAN_Z_BOT) / z_span * 1.4
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = s / segs * 1.2
            u1 = (s + 1) / segs * 1.2
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_layer].uv = uv

    # Close bottom and top rings cleanly using small cap-center vertices (zero n-gons, watertight manifold)
    c_bot = bm.verts.new(Vector((cx, cy, CAN_Z_BOT)))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((rings[0][sn], rings[0][s], c_bot))
        for loop in f.loops:
            loop[uv_layer].uv = (0.5, 0.02)
    c_top = bm.verts.new(Vector((cx, cy, CAN_Z_CAP_TOP + 0.0040)))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((rings[-1][s], rings[-1][sn], c_top))
        for loop in f.loops:
            loop[uv_layer].uv = (0.5, 0.98)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    _finalize_obj(obj, mat, angle_deg=34.0, unwrap_td=None)
    return obj


def build_side_compression_straps_and_handle(
    field: BackSurfaceField,
    can_y: float,
    col: bpy.types.Collection,
    mats: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    """Upper & lower horizontal olive side compression straps w/ matte-black buckles + top webbed grab handle & D-ring loops."""
    objs: list[bpy.types.Object] = []

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        # 1. Upper horizontal side compression strap (Z ~ 1.280 m, flanking upper admin pocket)
        uz = 1.280
        hw_u = main_half_width(uz)
        yb_u = field.sample_pack_back_y(hw_u * 0.85 * sgn, uz)
        yf_u = field.sample_pack_front_y(hw_u * 0.85 * sgn, uz)
        u_pts = [
            Vector((sgn * (hw_u - 0.022), yb_u + 0.018, uz)),
            Vector((sgn * (hw_u + 0.002), 0.5 * (yb_u + yf_u), uz)),
            Vector((sgn * (hw_u + 0.002), yf_u - 0.004, uz)),
            Vector((sgn * (UP_HW + 0.005), yf_u + 0.022, uz)),
            Vector((sgn * (UP_HW - 0.006), yf_u + 0.032, uz)),
        ]
        u_nrms = [
            Vector((sgn, -0.35, 0.0)).normalized(),
            Vector((sgn, 0.0, 0.0)),
            Vector((sgn, 0.35, 0.0)).normalized(),
            Vector((sgn * 0.72, 0.69, 0.0)).normalized(),
            Vector((sgn * 0.35, 0.94, 0.0)).normalized(),
        ]
        st_u = create_uv_strap(f"Talia_Pack_SideStrapUp_{side}", u_pts, u_nrms, width=0.020, thickness=0.0038, uv_u_scale=11.0, col=col)
        _finalize_obj(st_u, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(st_u)

        bk_u = build_fastex_buckle(
            f"Talia_Pack_SideBuckleUp_{side}",
            u_pts[3] + Vector((sgn * 0.003, 0.003, 0.0)),
            normal=Vector((sgn * 0.72, 0.69, 0.0)).normalized(),
            along=Vector((-sgn * 0.69, 0.72, 0.0)).normalized(),
            width=0.026, length=0.032, thickness=0.0085, col=col, mat_hw=mats["hardware"],
        )
        objs.append(bk_u)

        # 2. Lower horizontal side compression strap (Z ~ 1.052 m, wrapping snugly over elasticated side pocket & canister!)
        lz = 1.052
        hw_l = main_half_width(lz)
        yb_l = field.sample_pack_back_y(hw_l * 0.86 * sgn, lz)
        yf_l = field.sample_pack_front_y(hw_l * 0.86 * sgn, lz)
        r_wrap = CAN_RADIUS + 0.0102
        l_pts = [
            Vector((sgn * (hw_l - 0.022), yb_l + 0.020, lz)),
            Vector((sgn * (CAN_X_ABS + r_wrap * 0.50), can_y - r_wrap * 0.82, lz)),
            Vector((sgn * (CAN_X_ABS + r_wrap * 1.02), can_y, lz)),
            Vector((sgn * (CAN_X_ABS + r_wrap * 0.62), can_y + r_wrap * 0.84, lz)),
            Vector((sgn * (LO_HW + 0.010), yf_l + 0.024, lz)),
            Vector((sgn * (LO_HW - 0.005), yf_l + 0.036, lz)),
        ]
        l_nrms = [
            Vector((sgn * 0.90, -0.44, 0.0)).normalized(),
            Vector((sgn * 0.62, -0.78, 0.0)).normalized(),
            Vector((sgn, 0.0, 0.0)),
            Vector((sgn * 0.62, 0.78, 0.0)).normalized(),
            Vector((sgn * 0.72, 0.69, 0.0)).normalized(),
            Vector((sgn * 0.35, 0.94, 0.0)).normalized(),
        ]
        st_l = create_uv_strap(f"Talia_Pack_SideStrapLo_{side}", l_pts, l_nrms, width=0.021, thickness=0.0040, uv_u_scale=11.0, col=col)
        _finalize_obj(st_l, mats["molle_olive"], angle_deg=42.0, unwrap_td=None)
        objs.append(st_l)

        bk_l = build_fastex_buckle(
            f"Talia_Pack_SideBuckleLo_{side}",
            l_pts[4] + Vector((sgn * 0.003, 0.004, 0.0)),
            normal=Vector((sgn * 0.72, 0.69, 0.0)).normalized(),
            along=Vector((-sgn * 0.69, 0.72, 0.0)).normalized(),
            width=0.027, length=0.035, thickness=0.009, col=col, mat_hw=mats["hardware"],
        )
        objs.append(bk_l)

    # Sleek top arched webbed olive grab handle (spanning X = -0.052 .. +0.052, apex Z ~ 1.394 m, flush on broad crown)
    yb_t = field.sample_pack_back_y(0.0, Z_TOP - 0.015)
    yf_t = field.sample_pack_front_y(0.0, Z_TOP - 0.015)
    hy = 0.56 * yb_t + 0.44 * yf_t
    n_h = 21
    h_pts: list[Vector] = []
    h_nrms: list[Vector] = []
    for i in range(n_h):
        u = i / (n_h - 1)
        t = u * 2.0 - 1.0  # -1..1
        x = t * 0.052
        arch = math.cos(t * math.pi * 0.5) ** 0.72
        z = (Z_TOP - 0.008) + 0.026 * arch
        h_pts.append(Vector((x, hy, z)))
        h_nrms.append(Vector((t * 0.20, 0.0, 1.0)).normalized())
    handle = create_uv_strap("Talia_Pack_GrabHandle", h_pts, h_nrms, width=0.017, thickness=0.0052, uv_u_scale=11.0, col=col)
    _finalize_obj(handle, mats["molle_olive"], angle_deg=45.0, unwrap_td=None)
    objs.append(handle)

    # Stitched bar-tack reinforcement anchor pads seated flush on broadened top crown
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        pad = create_uv_strap(
            f"Talia_Pack_HandlePad_{side}",
            [Vector((sgn * 0.062, hy, Z_TOP - 0.009)), Vector((sgn * 0.044, hy, Z_TOP - 0.007))],
            [Vector((sgn * 0.14, 0.0, 0.99)).normalized(), Vector((sgn * 0.06, 0.0, 1.0)).normalized()],
            width=0.026, thickness=0.0050, uv_u_scale=12.0, col=col,
        )
        _finalize_obj(pad, mats["stitch"], angle_deg=42.0, unwrap_td=None)
        objs.append(pad)

    return objs


# ---------------------------------------------------------------------------
# Strict Vertex + 5x5 Bilinear Face-Sample BVH Penetration Audits
# ---------------------------------------------------------------------------

def audit_clearance_vs_bvh(
    pack_objs: Sequence[bpy.types.Object],
    target_bvh: BVHTree,
    label: str,
) -> dict:
    """Test every vertex AND 5x5 bilinear face samples on every pack mesh against target BVH.

    Signed distance along outward target normal: positive = safely outside target shell!
    """
    total_pen_v = 0
    total_pen_f = 0
    min_v_clr = float("inf")
    min_f_clr = float("inf")
    per_obj: dict = {}

    for obj in pack_objs:
        mw = obj.matrix_world
        pen_v = 0
        pen_f = 0
        o_min_v = float("inf")
        o_min_f = float("inf")
        mesh = obj.data
        verts_w = [mw @ v.co for v in mesh.vertices]
        for wp in verts_w:
            loc, nrm, _idx, _dist = target_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            signed = (wp - loc).dot(nrm.normalized())
            if signed < o_min_v:
                o_min_v = signed
            if signed < 0.0:
                pen_v += 1

        # 5x5 bilinear face sample audit (sub-triangle interior poke-through catch)
        step = (0.1, 0.3, 0.5, 0.7, 0.9)
        for poly in mesh.polygons:
            vids = list(poly.vertices)
            if len(vids) == 4:
                p0, p1, p2, p3 = (verts_w[k] for k in vids)
                for su in step:
                    a = p0.lerp(p1, su)
                    b = p3.lerp(p2, su)
                    for sv in step:
                        wp = a.lerp(b, sv)
                        loc, nrm, _idx, _dist = target_bvh.find_nearest(wp)
                        if loc is None or nrm is None:
                            continue
                        signed = (wp - loc).dot(nrm.normalized())
                        if signed < o_min_f:
                            o_min_f = signed
                        if signed < 0.0:
                            pen_f += 1
            elif len(vids) >= 3:
                p0 = verts_w[vids[0]]
                for k in range(1, len(vids) - 1):
                    p1, p2 = verts_w[vids[k]], verts_w[vids[k + 1]]
                    for su in (0.15, 0.4, 0.65):
                        for sv in (0.15, 0.4):
                            if su + sv < 0.98:
                                wp = p0 * (1.0 - su - sv) + p1 * su + p2 * sv
                                loc, nrm, _idx, _dist = target_bvh.find_nearest(wp)
                                if loc is None or nrm is None:
                                    continue
                                signed = (wp - loc).dot(nrm.normalized())
                                if signed < o_min_f:
                                    o_min_f = signed
                                if signed < 0.0:
                                    pen_f += 1

        total_pen_v += pen_v
        total_pen_f += pen_f
        min_v_clr = min(min_v_clr, o_min_v)
        min_f_clr = min(min_f_clr, o_min_f)
        per_obj[obj.name] = {
            "pen_verts": pen_v,
            "min_vert_clr_mm": round(o_min_v * 1000.0, 3) if o_min_v != float("inf") else None,
            "pen_5x5_face_samples": pen_f,
            "min_5x5_face_clr_mm": round(o_min_f * 1000.0, 3) if o_min_f != float("inf") else None,
        }

    return {
        "target": label,
        "total_pen_verts": total_pen_v,
        "total_pen_5x5_face_samples": total_pen_f,
        "min_vert_clearance_mm": round(min_v_clr * 1000.0, 3) if min_v_clr != float("inf") else None,
        "min_5x5_face_clearance_mm": round(min_f_clr * 1000.0, 3) if min_f_clr != float("inf") else None,
        "per_object": per_obj,
    }


def measure_back_panel_contour_gaps(body_obj: bpy.types.Object, suit_bvh: BVHTree) -> dict:
    """Measure exact Y gap between the backpack's inner (-Y) back face and 02_tyvek_hazmat_suit back."""
    all_gaps = []
    lumbar_gaps = []
    strap_lane_gaps = []
    slices = []
    for z in (0.96, 1.00, 1.04, 1.08, 1.12, 1.16, 1.20, 1.24, 1.28, 1.32, 1.35):
        row = {"z_m": z}
        for x in (-0.10, -0.08, -0.04, 0.0, 0.04, 0.08, 0.10):
            # Cast +Y ray from slightly inside suit toward pack back panel
            hit_s, _ns, _is, _ds = suit_bvh.ray_cast(Vector((x, 0.50, z)), Vector((0.0, -1.0, 0.0)), 0.60)
            if hit_s is None:
                continue
            # Raycast +Y onto body mesh in local space
            ok, loc, _np, _ip = body_obj.ray_cast(Vector((x, hit_s.y - 0.005, z)), Vector((0.0, 1.0, 0.0)), distance=0.20)
            if not ok:
                continue
            gap_mm = (loc.y - hit_s.y) * 1000.0
            row[f"x_{x:+.2f}_mm"] = round(gap_mm, 2)
            # Only aggregate true back-panel face (exclude rounded outer corner wrap-off > 40 mm)
            if gap_mm < 40.0:
                all_gaps.append(gap_mm)
                if 0.96 <= z <= 1.045:
                    lumbar_gaps.append(gap_mm)
                if abs(x) >= 0.075 and 1.06 <= z <= 1.35:
                    strap_lane_gaps.append(gap_mm)
        slices.append(row)
    return {
        "min_gap_mm": round(min(all_gaps), 2) if all_gaps else None,
        "max_gap_mm": round(max(all_gaps), 2) if all_gaps else None,
        "mean_gap_mm": round(sum(all_gaps) / len(all_gaps), 2) if all_gaps else None,
        "lumbar_min_mm": round(min(lumbar_gaps), 2) if lumbar_gaps else None,
        "lumbar_max_mm": round(max(lumbar_gaps), 2) if lumbar_gaps else None,
        "lumbar_mean_mm": round(sum(lumbar_gaps) / len(lumbar_gaps), 2) if lumbar_gaps else None,
        "strap_lane_min_mm": round(min(strap_lane_gaps), 2) if strap_lane_gaps else None,
        "strap_lane_max_mm": round(max(strap_lane_gaps), 2) if strap_lane_gaps else None,
        "strap_lane_mean_mm": round(sum(strap_lane_gaps) / len(strap_lane_gaps), 2) if strap_lane_gaps else None,
        "slices": slices,
    }


def collect_bounds_and_stats(objs: Sequence[bpy.types.Object]) -> tuple[dict, dict, dict]:
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    per_mesh = {}
    totals = {"objects": len(objs), "verts": 0, "polys": 0, "quads": 0, "tris": 0, "ngons": 0, "non_manifold_edges": 0, "zero_area_faces": 0, "loose_verts": 0}
    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        tris = sum(1 for f in bm.faces if len(f.verts) == 3)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        bm.free()
        mw = o.matrix_world
        for v in o.data.vertices:
            wp = mw @ v.co
            mn.x, mn.y, mn.z = min(mn.x, wp.x), min(mn.y, wp.y), min(mn.z, wp.z)
            mx.x, mx.y, mx.z = max(mx.x, wp.x), max(mx.y, wp.y), max(mx.z, wp.z)
        per_mesh[o.name] = {
            "verts": len(o.data.vertices), "polys": len(o.data.polygons),
            "quads": quads, "tris": tris, "ngons": ngons,
            "non_manifold_edges": nm, "zero_area_faces": za, "loose_verts": lv,
            "scale": [round(float(s), 5) for s in o.scale],
            "materials": [s.material.name for s in o.material_slots if s.material],
        }
        totals["verts"] += len(o.data.vertices)
        totals["polys"] += len(o.data.polygons)
        totals["quads"] += quads
        totals["tris"] += tris
        totals["ngons"] += ngons
        totals["non_manifold_edges"] += nm
        totals["zero_area_faces"] += za
        totals["loose_verts"] += lv

    bounds = {
        "min_m": [round(mn.x, 5), round(mn.y, 5), round(mn.z, 5)],
        "max_m": [round(mx.x, 5), round(mx.y, 5), round(mx.z, 5)],
        "size_m": [round(mx.x - mn.x, 5), round(mx.y - mn.y, 5), round(mx.z - mn.z, 5)],
        "x_mid_m": round(0.5 * (mn.x + mx.x), 6),
    }
    return bounds, totals, per_mesh


def audit_materials() -> dict:
    out = {}
    for m in sorted(bpy.data.materials, key=lambda x: x.name):
        if m.users == 0:
            continue
        info = {"sheen_weight": None, "roughness_default": None, "coat_roughness": None, "metallic": None, "emission_sampling": None}
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            info["emission_sampling"] = m.cycles.emission_sampling
        if m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    info["sheen_weight"] = round(float(n.inputs["Sheen Weight"].default_value), 4)
                    info["roughness_default"] = round(float(n.inputs["Roughness"].default_value), 4)
                    info["coat_roughness"] = round(float(n.inputs["Coat Roughness"].default_value), 4)
                    info["metallic"] = round(float(n.inputs["Metallic"].default_value), 4)
        out[m.name] = info
    return out


def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection("PART_HAZMAT_MED_BACKPACK")

    # Load 02 & 00 strictly READ-ONLY for back conformation & BVH penetration checks
    suit_bvh, _suit_objs = load_readonly_bvh(SUIT_BLEND, prefix="Talia_TyvekSuit_")
    body_bvh, _body_objs = load_readonly_bvh(BASE_BODY_BLEND, prefix="Talia_BaseBody")

    field = BackSurfaceField(suit_bvh)
    mats = build_all_materials()

    pack_objs: list[bpy.types.Object] = []
    main_body, main_extras = build_main_clamshell(field, col, mats)
    pack_objs.append(main_body)
    pack_objs.extend(main_extras)

    up_objs, up_meta = build_upper_admin_pocket(field, col, mats)
    pack_objs.extend(up_objs)

    lo_objs, _lo_qf = build_lower_molle_pouch(field, col, mats)
    pack_objs.extend(lo_objs)

    side_objs, side_meta = build_side_pockets_and_canisters(field, col, mats)
    pack_objs.extend(side_objs)

    strap_objs = build_side_compression_straps_and_handle(field, side_meta["can_y_center_m"], col, mats)
    pack_objs.extend(strap_objs)

    # Confirm zero stray objects outside PART_HAZMAT_MED_BACKPACK (before removing temp contexts)
    bpy.context.view_layer.update()

    # Exact BVH penetration & back-panel gap audits against 02_tyvek_hazmat_suit and 00_base_body
    clr_suit = audit_clearance_vs_bvh(pack_objs, suit_bvh, "02_tyvek_hazmat_suit")
    clr_body = audit_clearance_vs_bvh(pack_objs, body_bvh, "00_base_body")
    contour_gaps = measure_back_panel_contour_gaps(main_body, suit_bvh)

    # Remove all temporary read-only context collections/meshes/materials before saving!
    cleanup_temp_contexts()
    bpy.context.view_layer.update()

    # Pack all image textures inside hazmat_med_backpack.blend
    bpy.ops.file.pack_all()
    unpacked = [img.name for img in bpy.data.images if img.source == "FILE" and not img.packed_file]

    bounds, totals, per_mesh = collect_bounds_and_stats(pack_objs)
    mat_audit = audit_materials()

    meta = {
        "part": "05_hazmat_med_backpack",
        "collection": "PART_HAZMAT_MED_BACKPACK",
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "pack_world_bounds_m": bounds,
        "upper_pocket_meta": up_meta,
        "side_pockets_and_canisters_m": side_meta,
        "back_panel_y_vs_02_suit": contour_gaps,
        "clearances_vs_02_suit_mm": clr_suit,
        "clearances_vs_00_base_body_mm": clr_body,
        "unpacked_images": unpacked,
        "materials_audit": mat_audit,
        "totals": totals,
        "mesh_stats": per_mesh,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save clean standalone part .blend containing ONLY PART_HAZMAT_MED_BACKPACK
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND), compress=True)

    print("=== 05_hazmat_med_backpack BUILD SUMMARY ===", flush=True)
    print(f"Bounds (m): min={bounds['min_m']} max={bounds['max_m']} size={bounds['size_m']} x_mid={bounds['x_mid_m']}", flush=True)
    print(f"Totals: {totals}", flush=True)
    print(f"Back gap vs 02 (mm): min={contour_gaps['min_gap_mm']} max={contour_gaps['max_gap_mm']} mean={contour_gaps['mean_gap_mm']} | lumbar={contour_gaps['lumbar_mean_mm']} | strap_lane={contour_gaps['strap_lane_mean_mm']}", flush=True)
    print(f"BVH vs 02_tyvek_hazmat_suit: pen_v={clr_suit['total_pen_verts']} pen_5x5={clr_suit['total_pen_5x5_face_samples']} min_v={clr_suit['min_vert_clearance_mm']}mm min_f={clr_suit['min_5x5_face_clearance_mm']}mm", flush=True)
    print(f"BVH vs 00_base_body: pen_v={clr_body['total_pen_verts']} pen_5x5={clr_body['total_pen_5x5_face_samples']} min_v={clr_body['min_vert_clearance_mm']}mm min_f={clr_body['min_5x5_face_clearance_mm']}mm", flush=True)
    print(f"Unpacked images: {unpacked}", flush=True)
    print(f"Saved: {OUT_BLEND}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
