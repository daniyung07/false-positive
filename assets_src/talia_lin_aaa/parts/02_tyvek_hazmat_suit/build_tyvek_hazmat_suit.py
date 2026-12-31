"""Build #04 Dr. Talia 'Doc' Lin (1.68 m) One-Piece Weathered Off-White Crinkled
DuPont Tyvek Biohazard Coverall + Crinkled Silver-Grey Duct-Tape Wrist Seals +
Elasticated Gathered Calf Bands.

Outputs (strictly inside assets_src/talia_lin_aaa/parts/02_tyvek_hazmat_suit/):
  - tyvek_hazmat_suit.blend  (isolated collection PART_TYVEK_HAZMAT_SUIT, packed PBR PNGs)
  - metadata.json            (complete Wave 2B/2A/3 mating datums, clearances & audit)

Inputs (read-only):
  - assets_src/talia_lin_aaa/parts/00_base_body/{base_body.blend,metadata.json}
  - assets_src/talia_lin_aaa/blueprint.json
  - textures/{tyvek_suit,tyvek_seam,duct_tape}_{albedo,normal,roughness}.png

Hard laws honored strictly (Blender 5.3.1):
  - 100% unified continuous watertight double-walled pure-quad coverall (`Talia_TyvekSuit_Body`)
    extracted from Talia_BaseBody's exact quad manifold -> ZERO armhole gaps, ZERO crotch seam
    pinches, 0 non-manifold edges, 0 zero-area faces, 0 loose verts, 0 base-body penetrations!
  - Native tiled UV0 (0.360 m world tile) multi-scale papery Tyvek crinkle OpenGL +Y normal map
    + FLOAT_COLOR `suit_grime` (R=earthy mud/grime #68645B, G=fold/seam AO, B=papery ridge lift)
    -> ZERO rubber plastic, ZERO Nyquist moire!
  - Exact L<->R mirror symmetry (`X = 0.000000`), `scale = (1, 1, 1)`, `sheen = 0.0`,
    `roughness >= 0.045`, `coat_roughness >= 0.045`, `0` unused slots, `0` stray objects.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/02_tyvek_hazmat_suit/build_tyvek_hazmat_suit.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
TEX_DIR = PART_DIR / "textures"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BASE_BODY_META = ASSET_DIR / "parts" / "00_base_body" / "metadata.json"
OUT_BLEND = PART_DIR / "tyvek_hazmat_suit.blend"
OUT_META = PART_DIR / "metadata.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common_utils as cu  # noqa: E402

COL_NAME = "PART_TYVEK_HAZMAT_SUIT"
GRIME_ATTR = "suit_grime"

# World-meter UV tiling constants matching generate_textures.py
TYVEK_TILE_M = 0.360
SEAM_TILE_M = 0.240
TAPE_TILE_M = 0.120

# Calibrated spatial datums for Dr. Talia "Doc" Lin (1.68 m)
NECK_TOP_FRONT_Z = 1.422     # 30.7 mm clear of chin_z=1.45269; mates seamlessly w/ 01 hood skirt
NECK_TOP_BACK_Z = 1.432      # snug nape collar rim inside 01 hood skirt (Z ~ 1.38..1.43 m)

WRIST_TAPE_X0 = 0.618        # proximal edge of 34 mm silver duct-tape wrist seal
WRIST_TAPE_X1 = 0.652        # distal edge of silver duct-tape wrist seal
SLEEVE_CUFF_END_X = 0.656    # distal gathered elastic Tyvek lip sealing around 03 nitrile gloves

CALF_BAND_Z0 = 0.248         # bottom of horizontal elasticated calf band
CALF_BAND_Z1 = 0.262         # top of horizontal elasticated calf band
CALF_BAND_MID_Z = 0.255
CALF_BOT_Z = 0.150           # bottom hem of lower calf cuff overlapping 06 overboot ankle collar

PLACKET_BOT_Z = 0.722        # horizontal boxed fly bar-tack bottom (front.jpg, three_quarter.jpg)
PLACKET_TOP_Z = 1.418        # top of front storm-flap zipper placket at neck collar
PLACKET_HALF_W = 0.017       # 34 mm wide front storm-flap zipper placket
CHEST_SEAM_Z = 1.148         # horizontal mid-chest panel seam (front, three_quarter, left_profile)
BACK_SEAM_HALF_W = 0.0095    # 19 mm wide vertical center-back taped Tyvek seam (back.jpg)


# ---------------------------------------------------------------------------
# 1. Math & Papery Tyvek Fold Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(x: float, center: float, half_w: float) -> float:
    d = abs(x - center) / max(1e-6, half_w)
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _gauss(x: float, mu: float, sigma: float) -> float:
    t = (x - mu) / max(1e-6, sigma)
    return math.exp(-0.5 * t * t)


def _ang_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _tyvek_paper_fold(phase: float, sharp: float = 0.52) -> float:
    """Crisp angular papery Tyvek ridge/trough waveform in [-1, 1].

    Sharper crease valleys and flatter faceted crests than jersey knit or soft cotton.
    """
    s = abs(math.sin(phase * 0.5))
    return (s ** sharp) * 2.0 - 1.0


def _paper_ridge_fold(phase: float) -> float:
    """Triangular-faceted origami-like paper fold wave in [-1, 1] for spunbond Tyvek."""
    t = (phase / (2.0 * math.pi)) % 1.0
    tri = 1.0 - 4.0 * abs(t - 0.5)
    # Blend crisp linear paper facet with slight smooth bend
    return 0.68 * tri + 0.32 * math.sin(phase)


def _mottle_3d(x: float, y: float, z: float) -> float:
    """Multi-frequency organic 3D field-mud & grime blotch noise in [0, 1] (zero regular banding)."""
    a = 0.5 + 0.5 * math.sin(x * 19.3 + z * 13.7 + 1.15 * math.cos(y * 23.1 - z * 9.4))
    b = 0.5 + 0.5 * math.cos(y * 37.2 - z * 29.8 + 1.05 * math.sin(x * 31.7 + y * 17.3))
    c = 0.5 + 0.5 * math.sin(x * 58.1 - y * 44.3 + z * 51.9 + 0.85 * math.cos(x * 41.0 - z * 37.0))
    d = 0.5 + 0.5 * math.cos(x * 11.4 + y * 14.9 + z * 8.3 + 1.4 * math.sin(z * 16.2 - x * 13.1))
    raw = 0.34 * a + 0.28 * b + 0.18 * c + 0.20 * d
    # Contrast-shape into authentic organic dirt smudges & cleaner patches
    return _clamp((raw - 0.22) * 1.48, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. PBR Material Builders (Packed Seamless Textures + `suit_grime` FLOAT_COLOR)
# ---------------------------------------------------------------------------

def _load_image_packed(filename: str, colorspace: str) -> bpy.types.Image:
    path = TEX_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing texture: {path}; run generate_textures.py first")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _build_tyvek_pbr_mat(
    name: str,
    prefix: str,
    rough_min: float = 0.58,
    rough_max: float = 0.86,
    normal_strength: float = 1.15,
    grime_strength: float = 0.68,
    ridge_strength: float = 0.22,
    ao_vert_factor: float = 0.78,
    ao_cycles_factor: float = 0.42,
    coat_weight: float = 0.03,
    coat_roughness: float = 0.46,
    spec_ior: float = 0.36,
) -> bpy.types.Material:
    """Weathered crinkled DuPont Tyvek shader driven by packed PBR maps + `suit_grime` FLOAT_COLOR.

    `suit_grime` channels:
      - R: earthy mud/grime smudge mask (#68645B, linear ~(0.1384, 0.1275, 0.1046))
      - G: structural fold-trough, seam, armpit, crotch & elastic-gather AO [0.56..1.04]
      - B: papery Tyvek fold-crest highlight lift [0..1]
    Hard invariants: sheen = 0.0, roughness >= 0.045, coat_roughness >= 0.045.
    """
    mat, nt, bsdf, _ = cu._new_material(name)

    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1160, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed(f"{prefix}_albedo.png", "sRGB")
    t_alb.location = (-840, 260)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed(f"{prefix}_roughness.png", "Non-Color")
    t_rgh.location = (-840, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed(f"{prefix}_normal.png", "Non-Color")
    t_nrm.location = (-840, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = GRIME_ATTR
    attr.location = (-880, 580)

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-660, 580)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # Subtle bright papery Tyvek fold-crest lift (B)
    mul_ridge = nt.nodes.new("ShaderNodeMath")
    mul_ridge.operation = "MULTIPLY"
    mul_ridge.inputs[1].default_value = ridge_strength
    mul_ridge.location = (-460, 680)
    nt.links.new(sep.outputs["Blue"], mul_ridge.inputs[0])

    mix_ridge = nt.nodes.new("ShaderNodeMix")
    mix_ridge.data_type = "RGBA"
    mix_ridge.blend_type = "MIX"
    mix_ridge.location = (-280, 560)
    nt.links.new(mul_ridge.outputs["Value"], mix_ridge.inputs["Factor"])
    nt.links.new(t_alb.outputs["Color"], mix_ridge.inputs["A"])
    # Crisp bright off-white paper crest (#D2D2CD -> linear ~(0.644, 0.644, 0.610))
    mix_ridge.inputs["B"].default_value = (0.644, 0.644, 0.610, 1.0)

    # Organic earthy mud/grime/dust smudges (R -> blueprint tyvek_suit_grime_mud #68645B)
    mul_grime = nt.nodes.new("ShaderNodeMath")
    mul_grime.operation = "MULTIPLY"
    mul_grime.inputs[1].default_value = grime_strength
    mul_grime.use_clamp = True
    mul_grime.location = (-460, 420)
    nt.links.new(sep.outputs["Red"], mul_grime.inputs[0])

    mix_grime = nt.nodes.new("ShaderNodeMix")
    mix_grime.data_type = "RGBA"
    mix_grime.blend_type = "MIX"
    mix_grime.location = (-120, 340)
    nt.links.new(mul_grime.outputs["Value"], mix_grime.inputs["Factor"])
    nt.links.new(mix_ridge.outputs["Result"], mix_grime.inputs["A"])
    # Authentic weathered earthy field mud/grime (#68645B warm-earthy patina matching all 4 refs)
    mix_grime.inputs["B"].default_value = (0.132, 0.114, 0.088, 1.0)

    # Vertex fold-trough & seam AO darkening (G)
    mix_vao = nt.nodes.new("ShaderNodeMix")
    mix_vao.data_type = "RGBA"
    mix_vao.blend_type = "MULTIPLY"
    mix_vao.inputs["Factor"].default_value = ao_vert_factor
    mix_vao.location = (40, 280)
    nt.links.new(mix_grime.outputs["Result"], mix_vao.inputs["A"])
    nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])

    # Raytraced Cycles AO for realistic placket, calf-band, armpit & deep crease depth
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.055
    ao_node.location = (-160, 80)

    mix_cao = nt.nodes.new("ShaderNodeMix")
    mix_cao.data_type = "RGBA"
    mix_cao.blend_type = "MULTIPLY"
    mix_cao.inputs["Factor"].default_value = ao_cycles_factor
    mix_cao.location = (200, 200)
    nt.links.new(mix_vao.outputs["Result"], mix_cao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cao.inputs["B"])
    nt.links.new(mix_cao.outputs["Result"], bsdf.inputs["Base Color"])

    # Dirty/muddy areas become chalkier matte (+0.12 roughness on mud)
    mul_gr = nt.nodes.new("ShaderNodeMath")
    mul_gr.operation = "MULTIPLY"
    mul_gr.inputs[1].default_value = 0.12
    mul_gr.location = (-460, -140)
    nt.links.new(sep.outputs["Red"], mul_gr.inputs[0])

    add_r = nt.nodes.new("ShaderNodeMath")
    add_r.operation = "ADD"
    add_r.location = (-260, -60)
    nt.links.new(t_rgh.outputs["Color"], add_r.inputs[0])
    nt.links.new(mul_gr.outputs["Value"], add_r.inputs[1])

    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = max(cu.MIN_ROUGHNESS, rough_min)
    clamp_r.inputs["Max"].default_value = min(0.95, rough_max)
    clamp_r.location = (-40, -60)
    nt.links.new(add_r.outputs["Value"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Tangent-space OpenGL +Y normal map
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = normal_strength
    nrm_node.location = (-160, -320)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = spec_ior
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = max(cu.MIN_COAT_ROUGHNESS, coat_roughness)
    return cu.enforce_pbr_invariants(mat)


def _build_duct_tape_pbr_mat(name: str = "Mat_Talia_DuctTape") -> bpy.types.Material:
    """Metallic-satin crinkled silver-grey cloth-scrim duct tape shader (#949594, sheen=0.0)."""
    mat, nt, bsdf, _ = cu._new_material(name)

    uv = nt.nodes.new("ShaderNodeTexCoord")
    uv.location = (-1100, 0)

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = _load_image_packed("duct_tape_albedo.png", "sRGB")
    t_alb.location = (-780, 240)
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = _load_image_packed("duct_tape_roughness.png", "Non-Color")
    t_rgh.location = (-780, -40)
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = _load_image_packed("duct_tape_normal.png", "Non-Color")
    t_nrm.location = (-780, -340)
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = GRIME_ATTR
    attr.location = (-820, 520)

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-600, 520)
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    # Subtle edge dust & overlap crease AO
    mix_vao = nt.nodes.new("ShaderNodeMix")
    mix_vao.data_type = "RGBA"
    mix_vao.blend_type = "MULTIPLY"
    mix_vao.inputs["Factor"].default_value = 0.65
    mix_vao.location = (-140, 240)
    nt.links.new(t_alb.outputs["Color"], mix_vao.inputs["A"])
    nt.links.new(sep.outputs["Green"], mix_vao.inputs["B"])

    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 4
    ao_node.inputs["Distance"].default_value = 0.028
    ao_node.location = (-180, 40)

    mix_cao = nt.nodes.new("ShaderNodeMix")
    mix_cao.data_type = "RGBA"
    mix_cao.blend_type = "MULTIPLY"
    mix_cao.inputs["Factor"].default_value = 0.38
    mix_cao.location = (120, 200)
    nt.links.new(mix_vao.outputs["Result"], mix_cao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_cao.inputs["B"])
    nt.links.new(mix_cao.outputs["Result"], bsdf.inputs["Base Color"])

    # Metallic-satin roughness strictly in [0.30, 0.44]
    clamp_r = nt.nodes.new("ShaderNodeClamp")
    clamp_r.inputs["Min"].default_value = 0.30
    clamp_r.inputs["Max"].default_value = 0.44
    clamp_r.location = (-60, -40)
    nt.links.new(t_rgh.outputs["Color"], clamp_r.inputs["Value"])
    nt.links.new(clamp_r.outputs["Result"], bsdf.inputs["Roughness"])

    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.space = "TANGENT"
    nrm_node.inputs["Strength"].default_value = 1.15
    nrm_node.location = (-160, -320)
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.29
    bsdf.inputs["Specular IOR Level"].default_value = 0.56
    bsdf.inputs["Coat Weight"].default_value = 0.22
    bsdf.inputs["Coat Roughness"].default_value = 0.24
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    return cu.enforce_pbr_invariants(mat)


def create_materials() -> dict[str, bpy.types.Material]:
    return {
        "tyvek_suit": _build_tyvek_pbr_mat(
            "Mat_Talia_TyvekSuit",
            "tyvek_suit",
            rough_min=0.58,
            rough_max=0.88,
            normal_strength=1.28,
            grime_strength=0.78,
            ridge_strength=0.22,
            ao_vert_factor=0.76,
            ao_cycles_factor=0.38,
            coat_weight=0.03,
            coat_roughness=0.46,
            spec_ior=0.36,
        ),
        "tyvek_seam": _build_tyvek_pbr_mat(
            "Mat_Talia_TyvekSeam",
            "tyvek_seam",
            rough_min=0.64,
            rough_max=0.90,
            normal_strength=0.98,
            grime_strength=0.70,
            ridge_strength=0.14,
            ao_vert_factor=0.74,
            ao_cycles_factor=0.42,
            coat_weight=0.02,
            coat_roughness=0.46,
            spec_ior=0.34,
        ),
        "duct_tape": _build_duct_tape_pbr_mat("Mat_Talia_DuctTape"),
    }


# ---------------------------------------------------------------------------
# 3. Read-Only Base Body Loading & Analytical Limb/Torso Samplers
# ---------------------------------------------------------------------------

def load_base_body() -> tuple[bpy.types.Object, BVHTree, BVHTree, dict]:
    meta = json.loads(BASE_BODY_META.read_text(encoding="utf-8"))
    with bpy.data.libraries.load(str(BASE_BODY_BLEND), link=False) as (_df, dt):
        dt.objects = ["Talia_BaseBody"]
    bb_obj = dt.objects[0]
    if bb_obj is None:
        raise RuntimeError(f"Talia_BaseBody not found in {BASE_BODY_BLEND}")
    bpy.context.scene.collection.objects.link(bb_obj)

    body_bvh = cu.build_bvh_from_object(bb_obj, evaluated=False)

    # Left-side-only BVH (X > 0.002) for clean leg centerline/radius ray-casting
    bm_l = bmesh.new()
    bm_l.from_mesh(bb_obj.data)
    bm_l.transform(bb_obj.matrix_world)
    bmesh.ops.delete(bm_l, geom=[f for f in bm_l.faces if f.calc_center_median().x < 0.002], context="FACES")
    bm_l.normal_update()
    body_left_bvh = BVHTree.FromBMesh(bm_l)
    bm_l.free()

    return bb_obj, body_bvh, body_left_bvh, meta


def sample_arm_axis_table(body_bvh: BVHTree) -> tuple[list[float], list[tuple[float, float]]]:
    """Sample exact left-arm centerline (cy, cz) along X in [0.20, 0.665]."""
    xs = [0.20 + i * 0.015 for i in range(32)]
    centers: list[tuple[float, float]] = []
    cy, cz = 0.018, 1.348
    for x in xs:
        for _ in range(3):
            o = Vector((x, cy, cz))
            rs = {}
            for k, d in (
                ("yp", Vector((0, 1, 0))),
                ("ym", Vector((0, -1, 0))),
                ("zp", Vector((0, 0, 1))),
                ("zm", Vector((0, 0, -1))),
            ):
                h, _, _, dist = body_bvh.ray_cast(o, d, 0.14)
                rs[k] = dist if h is not None else 0.030
            cy += 0.5 * (rs["yp"] - rs["ym"])
            cz += 0.5 * (rs["zp"] - rs["zm"])
        centers.append((cy, cz))
    return xs, centers


def sample_leg_axis_table(body_left_bvh: BVHTree) -> tuple[list[float], list[tuple[float, float, float, float]]]:
    """Sample exact left-leg centerline & bare radii (cx, cy, rx, ry) along Z in [0.12, 0.72]."""
    zs = [0.12 + i * 0.015 for i in range(41)]
    table: list[tuple[float, float, float, float]] = []
    cx, cy = 0.154, 0.016
    for z in zs:
        for _ in range(4):
            o = Vector((cx, cy, z))
            rs = {}
            for k, d in (
                ("xp", Vector((1, 0, 0))),
                ("xm", Vector((-1, 0, 0))),
                ("yp", Vector((0, 1, 0))),
                ("ym", Vector((0, -1, 0))),
            ):
                h, _, _, dist = body_left_bvh.ray_cast(o, d, 0.18)
                rs[k] = dist if h is not None else 0.040
            cx += 0.5 * (rs["xp"] - rs["xm"])
            cy += 0.5 * (rs["yp"] - rs["ym"])
        rx = 0.5 * (rs["xp"] + rs["xm"])
        ry = 0.5 * (rs["yp"] + rs["ym"])
        table.append((cx, cy, rx, ry))
    return zs, table


def sample_torso_envelope_table(body_bvh: BVHTree) -> tuple[list[float], list[tuple[float, float]]]:
    """Sample bare torso front-peak (-Y) and back-peak (+Y) along Z in [0.68, 1.44] for valley bridging."""
    zs = [0.68 + i * 0.020 for i in range(39)]
    table: list[tuple[float, float]] = []
    for z in zs:
        fy = 0.5
        by = -0.5
        for xx in (0.0, 0.025, 0.050, 0.075, 0.100, 0.125):
            hf, _, _, _ = body_bvh.ray_cast(Vector((xx, -0.35, z)), Vector((0, 1, 0)), 0.45)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = body_bvh.ray_cast(Vector((xx, 0.35, z)), Vector((0, -1, 0)), 0.45)
            if hb is not None:
                by = max(by, hb.y)
        if fy > 0.2:
            fy = -0.085
        if by < -0.2:
            by = 0.075
        table.append((fy, by))
    return zs, table


def _interp_1d_tuple(keys: list[float], vals: list[tuple[float, ...]], q: float) -> tuple[float, ...]:
    if q <= keys[0]:
        return vals[0]
    if q >= keys[-1]:
        return vals[-1]
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid] <= q:
            lo = mid
        else:
            hi = mid
    t = (q - keys[lo]) / max(1e-8, keys[hi] - keys[lo])
    v0, v1 = vals[lo], vals[hi]
    return tuple(a * (1.0 - t) + b * t for a, b in zip(v0, v1))


# ---------------------------------------------------------------------------
# 4. Grime & Weathering Evaluator (Shared Across Suit Body, Seams & Calf Bands)
# ---------------------------------------------------------------------------

def evaluate_suit_grime(
    p: Vector,
    trough: float = 0.0,
    crest: float = 0.0,
    seam_ao: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute per-vertex FLOAT_COLOR `suit_grime` (R=mud/grime, G=AO, B=papery ridge lift, A=1).

    Matches refs/{front,three_quarter,left_profile,back}.jpg:
      - Authentic earthy brown-taupe mud/grime smudges heaviest on lower calves, shins, knees,
        lower/outer thighs, rear seat & back of knees, and forearms/elbows.
      - Crisp weathered off-white (#C0C0BB) across upper chest & shoulders with faint dry dust.
    """
    ax = abs(p.x)
    y = p.y
    z = p.z

    # Multi-scale organic 3D smudge blotches (slightly asymmetric so grime reads authentic & hand-worn)
    m_macro = _mottle_3d(p.x * 0.78 + 0.35, p.y * 0.78 - 0.15, p.z * 0.78)
    m_detail = _mottle_3d(p.x * 1.95 - 0.65, p.y * 1.95 + 0.45, p.z * 1.95)
    m_pat = _clamp(0.58 * m_macro + 0.42 * m_detail, 0.08, 1.0)
    # High-contrast dirt blotch peaks for authentic rubbed-in mud streaks on knees/calves/thighs
    m_streak = _clamp((m_pat - 0.25) * 1.65, 0.0, 1.0)

    is_front = _smoothstep(0.05, -0.04, y)
    is_back = _smoothstep(-0.02, 0.07, y)

    # 1. Lower calf cuff & boot-splash mud (Z = 0.15..0.34 m, heaviest near bottom!)
    lower_calf_mud = 0.96 * _smoothstep(0.36, 0.155, z) * (0.72 + 0.28 * is_front)
    # 2. Knees & upper shins rubbed-in grime (Z = 0.34..0.56 m, front & outer sides!)
    knee_grime = 0.88 * _gauss(z, 0.465, 0.095) * (0.48 + 0.52 * is_front)
    # 3. Thigh smudges (Z = 0.52..0.78 m, matching refs/front.jpg & three_quarter.jpg!)
    thigh_grime = 0.56 * _gauss(z, 0.645, 0.115) * (0.70 + 0.30 * is_front)
    # 4. Rear seat & back-of-knee grime (refs/back.jpg!)
    seat_grime = 0.62 * _gauss(z, 0.785, 0.095) * is_back
    pop_grime = 0.56 * _gauss(z, 0.475, 0.080) * is_back
    # 5. Lower sleeves / forearms & elbows field smudges (|X| = 0.34..0.63 m)
    arm_grime = 0.48 * _smoothstep(0.28, 0.48, ax) * (1.0 - _smoothstep(0.625, 0.658, ax))
    # 6. Light dry dust on lower/mid torso
    torso_dust = 0.18 * _smoothstep(1.36, 0.82, z) * (1.0 - _smoothstep(0.24, 0.36, ax))

    raw_grime = max(lower_calf_mud, knee_grime, thigh_grime, seat_grime, pop_grime, arm_grime, torso_dust)
    grime = raw_grime * (0.28 + 0.78 * m_pat + 0.22 * m_streak) + 0.18 * trough * _smoothstep(1.12, 0.22, z)
    grime = _clamp(grime, 0.0, 0.94)

    # Structural fold-trough, armpit, crotch, calf-band & seam AO (G channel)
    ao = 1.03
    ao -= 0.26 * trough
    ao -= 0.22 * seam_ao
    pit_ao = _gauss(z, 1.285, 0.048) * _gauss(ax, 0.175, 0.045) * 0.20
    # Softened crotch AO (prevents harsh dark vertical pinch right below fly bar-tack!)
    crotch_ao = _gauss(z, 0.662, 0.044) * _smoothstep(0.080, 0.008, ax) * 0.16
    calf_ao = _gauss(z, CALF_BAND_MID_Z, 0.014) * 0.20
    waist_ao = _gauss(z, 0.920, 0.028) * (1.0 - _smoothstep(0.18, 0.23, ax)) * 0.08
    ao -= (pit_ao + crotch_ao + calf_ao + waist_ao)
    ao += 0.05 * crest
    ao = _clamp(ao, 0.58, 1.04)

    ridge = _clamp(crest * 0.92 + 0.06 * (1.0 - trough), 0.0, 1.0)
    return (grime, ao, ridge, 1.0)


# ---------------------------------------------------------------------------
# 5. Unified Watertight Pure-Quad Coverall (`Talia_TyvekSuit_Body`)
# ---------------------------------------------------------------------------

def _walk_boundary_rings(
    bm: bmesh.types.BMesh,
    seed_pred,
    max_rings: int = 26,
    max_ring_verts: int = 38,
) -> list[set[bmesh.types.BMVert]]:
    b_edges = [e for e in bm.edges if e.is_boundary and seed_pred(e)]
    ring = {v for e in b_edges for v in e.verts}
    if not ring:
        return []
    visited = set(ring)
    rings = [ring]
    for _ in range(max_rings - 1):
        nxt = set()
        for v in ring:
            for e in v.link_edges:
                ov = e.other_vert(v)
                if ov not in visited:
                    nxt.add(ov)
        if not nxt or len(nxt) > max_ring_verts:
            break
        visited |= nxt
        rings.append(nxt)
        ring = nxt
    return rings


def _collect_ring_band_edges(
    rings: list[set[bmesh.types.BMVert]],
    band_indices: list[int],
) -> set[bmesh.types.BMEdge]:
    """Collect longitudinal quad edges connecting rings[k] to rings[k+1]."""
    target_edges: set[bmesh.types.BMEdge] = set()
    for k in band_indices:
        if k < 0 or k + 1 >= len(rings):
            continue
        r0, r1 = rings[k], rings[k + 1]
        for v in r0:
            if not v.is_valid:
                continue
            for e in v.link_edges:
                if e.is_valid and e.other_vert(v) in r1:
                    target_edges.add(e)
    return target_edges


def build_coverall_body(
    bb_obj: bpy.types.Object,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    torso_zs: list[float],
    torso_table: list[tuple[float, float]],
    mat_suit: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree, dict]:
    """Build ONE unbroken watertight pure-quad double-walled one-piece Tyvek coverall."""
    bm = bmesh.new()
    bm.from_mesh(bb_obj.data)
    bm.transform(bb_obj.matrix_world)

    # 1. Extract continuous pure-quad manifold from ankles (Z=0.145) to neck (Z=1.430) & wrists (|X|<=0.660)
    keep = {
        f for f in bm.faces
        if 0.145 <= f.calc_center_median().z <= 1.430 and abs(f.calc_center_median().x) <= 0.660
    }
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")

    # 2. Walk topological arm rings (L & R) and leg rings (L & R) BEFORE any cuts/subdivision
    arm_l = _walk_boundary_rings(bm, lambda e: e.verts[0].co.x > 0.60, max_rings=24, max_ring_verts=32)
    arm_r = _walk_boundary_rings(bm, lambda e: e.verts[0].co.x < -0.60, max_rings=24, max_ring_verts=32)
    leg_l = _walk_boundary_rings(bm, lambda e: e.verts[0].co.z < 0.22 and e.verts[0].co.x > 0.05, max_rings=26, max_ring_verts=32)
    leg_r = _walk_boundary_rings(bm, lambda e: e.verts[0].co.z < 0.22 and e.verts[0].co.x < -0.05, max_rings=26, max_ring_verts=32)
    print(f"[suit] Walked rings: arm L={len(arm_l)} R={len(arm_r)}, leg L={len(leg_l)} R={len(leg_r)}")

    # Drop ring 0 on both wrists (24-vert palm split) so sleeves end cleanly on 20-vert ring 1!
    drop_wrist_v = arm_l[0] | arm_r[0]
    drop_wrist_f = [f for f in bm.faces if any(v in drop_wrist_v for v in f.verts)]
    if drop_wrist_f:
        bmesh.ops.delete(bm, geom=drop_wrist_f, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    # Re-walk cleanly after dropping palm-split ring 0
    arm_l = _walk_boundary_rings(bm, lambda e: e.verts[0].co.x > 0.60, max_rings=23, max_ring_verts=32)
    arm_r = _walk_boundary_rings(bm, lambda e: e.verts[0].co.x < -0.60, max_rings=23, max_ring_verts=32)
    leg_l = _walk_boundary_rings(bm, lambda e: e.verts[0].co.z < 0.22 and e.verts[0].co.x > 0.05, max_rings=25, max_ring_verts=32)
    leg_r = _walk_boundary_rings(bm, lambda e: e.verts[0].co.z < 0.22 and e.verts[0].co.x < -0.05, max_rings=25, max_ring_verts=32)

    # Tag topological regions via material_index (preserved automatically through edge split & Catmull-Clark!):
    #   0 = Torso/Pelvis, 1 = Left Sleeve, 2 = Right Sleeve, 3 = Left Leg, 4 = Right Leg
    sleeve_l_v = set().union(*arm_l[: min(21, len(arm_l))])
    sleeve_r_v = set().union(*arm_r[: min(21, len(arm_r))])
    leg_l_v = set().union(*leg_l[: min(23, len(leg_l))])
    leg_r_v = set().union(*leg_r[: min(23, len(leg_r))])

    for f in bm.faces:
        vs = set(f.verts)
        if vs.issubset(sleeve_l_v):
            f.material_index = 1
        elif vs.issubset(sleeve_r_v):
            f.material_index = 2
        elif vs.issubset(leg_l_v):
            f.material_index = 3
        elif vs.issubset(leg_r_v):
            f.material_index = 4
        else:
            f.material_index = 0

    # 3. Insert targeted pure-quad loop cuts in sparse forearm/wrist & calf-band/blousing zones (ONE atomic call!)
    sub_edges = (
        _collect_ring_band_edges(arm_l, [0, 1, 2, 3, 4, 5, 6, 7])
        | _collect_ring_band_edges(arm_r, [0, 1, 2, 3, 4, 5, 6, 7])
        | _collect_ring_band_edges(leg_l, [0, 1, 2, 3, 4, 5, 6, 7])
        | _collect_ring_band_edges(leg_r, [0, 1, 2, 3, 4, 5, 6, 7])
    )
    if sub_edges:
        bmesh.ops.subdivide_edges(bm, edges=list(sub_edges), cuts=1, use_grid_fill=True)

    # Clean planar/contoured boundary loops BEFORE subdivision
    wrist_bv = [v for v in bm.verts if v.is_boundary and abs(v.co.x) > 0.62]
    ankle_bv = [v for v in bm.verts if v.is_boundary and v.co.z < 0.20]
    neck_bv = [v for v in bm.verts if v.is_boundary and v.co.z > 1.38]

    for v in wrist_bv:
        v.co.x = math.copysign(SLEEVE_CUFF_END_X, v.co.x)
    for v in wrist_bv:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in wrist_bv and abs(ov.co.x) > SLEEVE_CUFF_END_X - 0.005:
                ov.co.x = math.copysign(SLEEVE_CUFF_END_X - 0.005, ov.co.x)

    for v in ankle_bv:
        v.co.z = CALF_BOT_Z
    for v in ankle_bv:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in ankle_bv and ov.co.z < CALF_BOT_Z + 0.007:
                ov.co.z = CALF_BOT_Z + 0.007

    for v in neck_bv:
        phi = math.atan2(v.co.x, -(v.co.y + 0.006))
        t_back = _smoothstep(0.0, math.pi, abs(phi))
        v.co.z = NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back
    for v in neck_bv:
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov not in neck_bv and ov.co.z > v.co.z - 0.005:
                ov.co.z = v.co.z - 0.005

    # Heavily relax dense MPFB chest/bust/under-bust rings BEFORE subsurf -> ZERO anatomical breast/nipple molding!
    chest_dense = [
        v for v in bm.verts
        if (not v.is_boundary) and abs(v.co.x) <= 0.145 and 1.095 <= v.co.z <= 1.285 and v.co.y < -0.045
    ]
    for _ in range(24):
        upd = {}
        for v in chest_dense:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                # Preserve horizontal/vertical flow while flattening inward under-bust/nipple dimples cleanly
                upd[v] = Vector((v.co.x * 0.65 + avg.x * 0.35, v.co.y * 0.30 + avg.y * 0.70, v.co.z * 0.65 + avg.z * 0.35))
        for v, np_v in upd.items():
            v.co = np_v

    non_quads_pre = sum(1 for f in bm.faces if len(f.verts) != 4)
    print(f"[suit] Pre-subsurf: verts={len(bm.verts)}, faces={len(bm.faces)}, non_quads={non_quads_pre}")

    # 4. Catmull-Clark Subdivision Level 1 (preserves region material_index & exact quad manifold!)
    tmp_mesh = bpy.data.meshes.new("_tmp_tyvek_sub")
    bm.to_mesh(tmp_mesh)
    bm.free()
    tmp_obj = bpy.data.objects.new("_tmp_tyvek_sub", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    for _ in range(5):
        tmp_obj.data.materials.append(mat_suit)
    sub = tmp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"
    cu._activate_single(tmp_obj)
    bpy.ops.object.modifier_apply(modifier="Subsurf")

    bm = bmesh.new()
    bm.from_mesh(tmp_obj.data)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)

    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Classify vertices by region & locate armscye seam vertices
    armscye_verts: set[bmesh.types.BMVert] = set()
    vert_region: dict[int, int] = {}
    for v in bm.verts:
        mats = {f.material_index for f in v.link_faces}
        if 0 in mats and (1 in mats or 2 in mats):
            armscye_verts.add(v)
        if 1 in mats and 0 not in mats:
            vert_region[v.index] = 1
        elif 2 in mats and 0 not in mats:
            vert_region[v.index] = 2
        elif 3 in mats and 0 not in mats:
            vert_region[v.index] = 3
        elif 4 in mats and 0 not in mats:
            vert_region[v.index] = 4
        else:
            vert_region[v.index] = 0

    # Enforce razor-clean boundary planes after Catmull-Clark
    for v in bm.verts:
        if not v.is_boundary:
            continue
        if abs(v.co.x) > 0.62:
            v.co.x = math.copysign(SLEEVE_CUFF_END_X, v.co.x)
        elif v.co.z < 0.20:
            v.co.z = CALF_BOT_Z
        elif v.co.z > 1.38:
            phi = math.atan2(v.co.x, -(v.co.y + 0.006))
            t_back = _smoothstep(0.0, math.pi, abs(phi))
            v.co.z = NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back

    # 5. Relaxed Coverall Base Expansion + Full Anatomical Drape Bridging
    #    Precompute exact per-|X| bust apex & waist anterior reach so front Tyvek chest drapes
    #    100% straight down across under-bust (ZERO under-bust shadow creases, ZERO nipple contours!).
    bust_xs = [i * 0.005 for i in range(31)]  # 0.000 .. 0.150 m
    bust_ys: list[float] = []
    waist_ys: list[float] = []
    for bx in bust_xs:
        b_min = 0.0
        for bz in (1.175, 1.190, 1.205, 1.220, 1.235):
            h, _, _, _ = body_bvh.ray_cast(Vector((bx, -0.35, bz)), Vector((0.0, 1.0, 0.0)), 0.45)
            if h is not None:
                b_min = min(b_min, h.y)
        w_min = 0.0
        for wz in (0.955, 0.975, 0.995):
            h, _, _, _ = body_bvh.ray_cast(Vector((bx, -0.35, wz)), Vector((0.0, 1.0, 0.0)), 0.45)
            if h is not None:
                w_min = min(w_min, h.y)
        bust_ys.append(b_min if b_min < -0.02 else -0.050)
        waist_ys.append(w_min if w_min < -0.02 else -0.050)
    # Bridge sternum valley in bust_ys (ax <= 0.085) smoothly to the bilateral bust crest!
    peak_bust = min(bust_ys[:20])
    for i, bx in enumerate(bust_xs):
        if bx <= 0.095:
            bust_ys[i] = min(bust_ys[i], peak_bust + 0.002 * (bx / 0.095))
    # Smooth bust_ys & waist_ys across X so lateral chest contour is buttery-smooth
    for _ in range(4):
        bust_ys = [bust_ys[0]] + [0.25 * bust_ys[k - 1] + 0.5 * bust_ys[k] + 0.25 * bust_ys[k + 1] for k in range(1, len(bust_ys) - 1)] + [bust_ys[-1]]
        waist_ys = [waist_ys[0]] + [0.25 * waist_ys[k - 1] + 0.5 * waist_ys[k] + 0.25 * waist_ys[k + 1] for k in range(1, len(waist_ys) - 1)] + [waist_ys[-1]]

    def _interp_x_val(xs_arr: list[float], ys_arr: list[float], qx: float) -> float:
        if qx <= xs_arr[0]:
            return ys_arr[0]
        if qx >= xs_arr[-1]:
            return ys_arr[-1]
        idx = int(qx / 0.005)
        idx = min(len(xs_arr) - 2, max(0, idx))
        t = (qx - xs_arr[idx]) / 0.005
        return ys_arr[idx] * (1.0 - t) + ys_arr[idx + 1] * t

    bm.normal_update()
    for v in bm.verts:
        p = v.co.copy()
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        reg = vert_region[v.index]
        ax = abs(p.x)
        sx = 1.0 if p.x >= 0.0 else -1.0

        if reg == 0:
            fy_peak, by_peak = _interp_1d_tuple(torso_zs, torso_table, p.z)

            # A. True per-|X| straight-hanging Tyvek front chest chord (Z=0.95..1.28):
            #    Connects bust crest (Z=1.21) straight down to waist front (Z=0.965) at EVERY |X| ->
            #    100% eliminates under-bust shelf crease & breast-cup shadows!
            if p.y < -0.020 and 0.94 <= p.z <= 1.29 and ax <= 0.145:
                y_b = _interp_x_val(bust_xs, bust_ys, ax)
                y_w = _interp_x_val(bust_xs, waist_ys, ax)
                t_z = _clamp((p.z - 0.965) / (1.210 - 0.965), 0.0, 1.0)
                chord_y = y_w * (1.0 - t_z) + (y_b - 0.002) * t_z
                w_front = (
                    _smoothstep(0.145, 0.115, ax)
                    * _smoothstep(0.940, 0.985, p.z)
                    * (1.0 - _smoothstep(1.225, 1.285, p.z))
                )
                if chord_y < p.y:
                    p.y = p.y * (1.0 - w_front) + chord_y * w_front

            # B. Relaxed lateral ribcage/waist fullness (Z=0.95..1.24): removes catsuit hourglass pinch!
            if 0.94 <= p.z <= 1.26 and ax > 0.085:
                w_lat = _bell(p.z, 1.085, 0.155) * _smoothstep(0.085, 0.135, ax)
                p.x += sx * 0.0125 * w_lat

            # C. Bridge lumbar hollow gently (Z=0.94..1.34) so back hangs straighter & 05 pack seats flush!
            if p.y > 0.015 and 0.92 <= p.z <= 1.34 and ax < 0.140:
                w_sp = _smoothstep(0.140, 0.0, ax) * _bell(p.z, 1.11, 0.21)
                lumbar_target = max(by_peak, 0.084 + 0.018 * _smoothstep(1.04, 1.24, p.z))
                if lumbar_target > p.y:
                    p.y = p.y * (1.0 - 0.78 * w_sp) + lumbar_target * (0.78 * w_sp)

            # D. Bridge rear gluteal cleft & under-buttock crease (Z=0.68..0.93) -> relaxed baggy coverall seat!
            if p.y > 0.025 and 0.68 <= p.z <= 0.93 and ax < 0.145:
                w_gl_cleft = _smoothstep(0.115, 0.0, ax) * _bell(p.z, 0.825, 0.120)
                target_by = by_peak - 0.001
                if target_by > p.y:
                    p.y = p.y * (1.0 - 0.90 * w_gl_cleft) + target_by * (0.90 * w_gl_cleft)
                t_seat = _smoothstep(0.68, 0.84, p.z)
                lat_b = math.cos(_clamp(ax / 0.165, 0.0, 1.0) * math.pi * 0.5) ** 0.75
                seat_plane_y = (0.088 * (1.0 - t_seat) + 0.118 * t_seat) * lat_b
                w_ub = _smoothstep(0.155, 0.03, ax) * _bell(p.z, 0.755, 0.095)
                if seat_plane_y > p.y:
                    p.y = p.y * (1.0 - 0.72 * w_ub) + seat_plane_y * (0.72 * w_ub)

            # E. Bridge front pelvic midline & drop coverall crotch saddle smoothly by ~22 mm
            if p.y < -0.02 and 0.66 <= p.z <= 0.86 and ax < 0.095:
                w_pub = _smoothstep(0.095, 0.0, ax) * _bell(p.z, 0.755, 0.105)
                if fy_peak < p.y:
                    p.y = p.y * (1.0 - 0.82 * w_pub) + fy_peak * (0.82 * w_pub)
            if p.z < 0.755 and ax < 0.095:
                w_cr = _smoothstep(0.095, 0.0, ax) * _smoothstep(0.755, 0.675, p.z)
                p.z -= 0.022 * w_cr

            # Base torso drape clearance (belt-cinched waist Z=0.88..0.95, relaxed coverall elsewhere!)
            neck_w = _smoothstep(1.375, 1.425, p.z) * _smoothstep(0.105, 0.065, ax)
            sh_w = _smoothstep(1.345, 1.390, p.z) * _smoothstep(0.070, 0.130, ax)
            waist_cinch = _bell(p.z, 0.916, 0.044)
            hip_relax = _smoothstep(0.89, 0.74, p.z)
            blouse_above_belt = _bell(p.z, 1.005, 0.065)

            base_clr = (
                0.0135
                - 0.0052 * waist_cinch
                + 0.0032 * blouse_above_belt
                + 0.0045 * hip_relax
            )
            base_clr = base_clr * (1.0 - neck_w) + 0.0062 * neck_w
            base_clr = base_clr * (1.0 - 0.22 * sh_w)
            p = p + n * base_clr

        elif reg in (1, 2):
            # Sleeves: naturally tapered relaxed coverall sleeves (NOT bloated sausage tubes!)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            dy, dz = p.y - cy, p.z - cz
            r_cur = math.hypot(dy, dz)
            theta = math.atan2(dz, -dy)
            under = max(0.0, -math.sin(theta))

            t_sh = _smoothstep(0.19, 0.27, ax)
            t_fore = _smoothstep(0.36, 0.595, ax)
            t_tape_in = _smoothstep(0.585, WRIST_TAPE_X0 + 0.004, ax)
            pre_gather = _bell(ax, 0.598, 0.024) * 0.0018
            u_lip = _clamp((ax - WRIST_TAPE_X1) / max(1e-5, SLEEVE_CUFF_END_X - WRIST_TAPE_X1), 0.0, 1.0)
            distal_lip = math.sin(math.pi * u_lip) * 0.0014

            arm_clr = (0.0115 + 0.0045 * t_sh - 0.0022 * t_fore + pre_gather) * (1.0 - t_tape_in) + (0.0066 + distal_lip) * t_tape_in
            sag_env = _smoothstep(0.24, 0.34, ax) * (1.0 - _smoothstep(0.555, WRIST_TAPE_X0, ax))
            arm_clr += 0.0042 * sag_env * (under ** 1.35)

            if r_cur > 1e-5:
                r_floor = (0.044 * (1.0 - t_fore) + 0.035 * t_fore) * (1.0 - t_tape_in) + 0.024 * t_tape_in
                w_fl = 0.40 * t_sh * (1.0 - t_tape_in)
                r_base = r_cur * (1.0 - w_fl) + max(r_cur, r_floor) * w_fl
                r_new = max(r_cur + arm_clr, r_base + arm_clr * 0.68)
                if ax >= WRIST_TAPE_X0 - 0.002:
                    r_new = r_cur + (0.0066 + distal_lip)
                p.y = cy + (dy / r_cur) * r_new
                p.z = cz + (dz / r_cur) * r_new
            else:
                p = p + n * arm_clr

        else:
            # Legs: straight-relaxed coverall trouser column -> subtle natural papery blousing above
            #       Z=0.255 elastic calf band (ZERO round donut bulb!) -> gathered lower calf cuff!
            cx_l, cy, rx_b, ry_b = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            dx, dy = p.x - cx, p.y - cy
            r_cur = math.hypot(dx, dy)
            phi_l = math.atan2(dy, dx * sx)
            is_inner = max(0.0, -math.cos(phi_l))
            is_back = max(0.0, math.sin(phi_l))

            if r_cur > 1e-5:
                if p.z >= 0.305:
                    t_up = _smoothstep(0.305, 0.650, p.z)
                    r_floor = 0.062 + 0.022 * t_up
                    col_w = 0.65 * (1.0 - 0.35 * is_inner * _smoothstep(0.58, 0.68, p.z))
                    base_r = r_cur * (1.0 - col_w) + max(r_cur, r_floor) * col_w
                    clr = 0.0150 + 0.0030 * t_up - 0.0038 * is_inner * _smoothstep(0.56, 0.68, p.z)
                    r_new = max(r_cur + 0.0105, base_r + clr * 0.52)
                elif p.z >= CALF_BAND_Z1:
                    blouse_pk = _gauss(p.z, 0.282, 0.024)
                    t_cinch = _smoothstep(0.282, CALF_BAND_Z1, p.z)
                    r_blouse = max(r_cur + 0.0155, 0.0635) + 0.0028 * blouse_pk
                    r_cinch = max(r_cur + 0.0115, 0.0532)
                    r_new = r_blouse * (1.0 - t_cinch) + r_cinch * t_cinch
                    p.z -= 0.0030 * _gauss(p.z, 0.273, 0.011)
                elif p.z >= CALF_BAND_Z0:
                    r_new = max(r_cur + 0.0115, 0.0528 + 0.0020 * is_back)
                else:
                    # Lower gathered calf cuff (Z = 0.150..0.248 m):
                    # Generously clears 06_hazmat_boots overboot (outer_rx=0.04374, outer_ry=0.04823 at Z=0.155)
                    # by >= +3.2 mm across the full 25 mm overlap (Z=0.150..0.175 m)!
                    t_bot = _smoothstep(CALF_BAND_Z0, CALF_BOT_Z, p.z)
                    puff = math.sin(math.pi * _clamp(t_bot, 0.0, 1.0))
                    r_mid = max(r_cur + 0.0205, 0.0558 + 0.0026 * abs(math.sin(phi_l)))
                    r_hem = max(r_cur + 0.0200, 0.0508 + 0.0042 * abs(math.sin(phi_l)))
                    r_band = max(r_cur + 0.0115, 0.0528)
                    if t_bot < 0.24:
                        u = _smoothstep(0.0, 0.24, t_bot)
                        r_new = r_band * (1.0 - u) + r_mid * u
                    else:
                        u = _smoothstep(0.24, 1.0, t_bot)
                        r_new = (r_mid + 0.0020 * puff) * (1.0 - u) + r_hem * u

                nx_pt = cx + (dx / r_cur) * r_new
                ny_pt = cy + (dy / r_cur) * r_new
                if p.z < 0.690:
                    min_abs_x = 0.016 if p.z > 0.62 else 0.022
                    if abs(nx_pt) < min_abs_x:
                        nx_pt = sx * min_abs_x
                p.x = nx_pt
                p.y = ny_pt
            else:
                p = p + n * 0.014

        if v.is_boundary:
            if ax > 0.62:
                p.x = math.copysign(SLEEVE_CUFF_END_X, p.x)
            elif p.z < 0.20:
                p.z = CALF_BOT_Z
            elif p.z > 1.38:
                phi = math.atan2(p.x, -(p.y + 0.006))
                t_back = _smoothstep(0.0, math.pi, abs(phi))
                p.z = NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back
        v.co = p

    # Smooth coverall base envelope (8 passes on torso chest/back, 5 passes elsewhere) -> crisp zero-dimple drape!
    for _pass in range(8):
        nxt_pos: dict[int, Vector] = {}
        for v in bm.verts:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if not nbs:
                continue
            avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
            if v.is_boundary:
                b_nbs = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
                if b_nbs:
                    bavg = sum(b_nbs, Vector((0, 0, 0))) / len(b_nbs)
                    np_v = v.co.lerp(bavg, 0.28)
                    if abs(v.co.x) > 0.62:
                        np_v.x = math.copysign(SLEEVE_CUFF_END_X, v.co.x)
                    elif v.co.z < 0.20:
                        np_v.z = CALF_BOT_Z
                    elif v.co.z > 1.38:
                        phi = math.atan2(np_v.x, -(np_v.y + 0.006))
                        t_back = _smoothstep(0.0, math.pi, abs(phi))
                        np_v.z = NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back
                    nxt_pos[v.index] = np_v
            else:
                reg = vert_region[v.index]
                if _pass >= 5 and reg != 0:
                    continue
                band_keep = _bell(v.co.z, CALF_BAND_MID_Z, 0.020) + _bell(abs(v.co.x), WRIST_TAPE_X0, 0.018)
                # Extra chest smoothing so zero anatomical under-bust shadows survive!
                chest_boost = 0.16 if (reg == 0 and v.co.y < -0.02 and 1.05 <= v.co.z <= 1.29) else 0.0
                w = ((0.42 + chest_boost) if reg == 0 else 0.26) * (1.0 - 0.62 * min(1.0, band_keep))
                nxt_pos[v.index] = v.co.lerp(avg, w)
        for v in bm.verts:
            if v.index in nxt_pos:
                v.co = nxt_pos[v.index]

    # 6. Sculpt Signature Angular Papery DuPont Tyvek Compression Folds & Elastic Gathers!
    #    Non-periodic organic localized diagonal creases (ZERO caterpillar rings, ZERO donut bulbs!)
    bm.normal_update()
    outer_grime: dict[int, tuple[float, float, float, float]] = {}

    for v in bm.verts:
        p = v.co
        n = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        reg = vert_region[v.index]
        ax = abs(p.x)
        sx = 1.0 if p.x >= 0.0 else -1.0

        fold_disp = 0.0
        dz_disp = 0.0
        trough = 0.0
        crest = 0.0
        seam_ao = 0.0

        if reg == 0:
            phi = math.atan2(ax, -(p.y + 0.006))  # [0..pi], symmetric in |X|!
            is_front = _smoothstep(math.radians(105.0), math.radians(52.0), phi)
            is_back = _smoothstep(math.radians(80.0), math.radians(128.0), phi)
            is_side = _bell(phi, math.radians(90.0), math.radians(40.0))

            placket_calm = 1.0 - (1.0 - _smoothstep(0.020, 0.044, ax)) * is_front * _smoothstep(0.70, 0.74, p.z)
            back_seam_calm = 1.0 - (1.0 - _smoothstep(0.012, 0.032, ax)) * is_back
            neck_calm = 1.0 - _smoothstep(1.365, 1.410, p.z)
            sh_top_calm = 1.0 - 0.85 * _smoothstep(1.345, 1.385, p.z) * _smoothstep(0.06, 0.14, ax)
            waist_belt_calm = 1.0 - 0.72 * _bell(p.z, 0.916, 0.032)
            calm = placket_calm * back_seam_calm * neck_calm * sh_top_calm * waist_belt_calm

            # 1) Above-belt vertical & diagonal papery gathers (Z=0.94..1.14)
            ab_env = _smoothstep(0.935, 0.975, p.z) * (1.0 - _smoothstep(1.11, 1.18, p.z))
            f_ab_h = _tyvek_paper_fold(p.z * 58.0 + 0.85 * math.cos(phi * 2.0 + 0.4) + 0.45 * math.sin(phi * 3.0), 0.54)
            f_ab_v = _paper_ridge_fold(phi * 11.0 + p.z * 16.0) * _bell(p.z, 0.975, 0.048)

            # 2) Upper chest & back subtle diagonal papery folds (Z=1.08..1.35)
            ch_env = _smoothstep(1.06, 1.15, p.z) * (1.0 - _smoothstep(1.32, 1.38, p.z))
            f_ch1 = _paper_ridge_fold((p.z - 0.42 * ax) * 38.0 + 0.65 * math.cos(phi * 2.0))
            f_ch2 = _tyvek_paper_fold((p.z + 0.34 * ax) * 56.0 - 0.55 * math.cos(phi * 3.0), 0.56)

            # 3) Armpit radiating papery folds
            pit_env = _gauss(p.z, 1.295, 0.055) * _smoothstep(0.075, 0.165, ax)
            f_pit = _tyvek_paper_fold((p.z - 0.72 * ax) * 68.0, 0.52)

            # 4) Iconic front groin/hip diagonal whiskers & relaxed rear seat folds (Z=0.69..0.89)
            hip_env = _smoothstep(0.675, 0.720, p.z) * (1.0 - _smoothstep(0.865, 0.915, p.z))
            f_groin = _tyvek_paper_fold((p.z - 0.62 * ax) * 52.0 + 0.5 * math.cos(phi * 2.0), 0.50) * is_front
            f_seat = _tyvek_paper_fold((p.z + 0.28 * ax) * 44.0 + 0.65 * math.cos(phi * 3.0), 0.52) * is_back
            f_side_h = _paper_ridge_fold(p.z * 48.0 + 0.55 * math.sin(phi * 2.0)) * is_side

            raw_f = calm * (
                ab_env * (0.0032 * f_ab_h + 0.0018 * f_ab_v)
                + ch_env * (0.0022 * f_ch1 + 0.0011 * f_ch2)
                + pit_env * 0.0025 * f_pit
                + hip_env * (0.0038 * f_groin + 0.0036 * f_seat + 0.0018 * f_side_h)
            )
            fold_disp = raw_f
            if is_front > 0.35 and ax > PLACKET_HALF_W:
                ch_seam = _gauss(p.z, CHEST_SEAM_Z, 0.0045) * is_front
                fold_disp -= 0.0007 * ch_seam
                seam_ao = max(seam_ao, ch_seam * 0.75)
            if is_front > 0.45 and 0.715 <= p.z <= 1.422:
                pl_edge = _gauss(abs(ax - PLACKET_HALF_W), 0.0, 0.0045) * is_front
                seam_ao = max(seam_ao, pl_edge * 0.68)
            if is_back > 0.45 and 0.675 <= p.z <= 1.430:
                bk_edge = _gauss(ax, 0.0, 0.011) * is_back
                seam_ao = max(seam_ao, bk_edge * 0.65)
            if v in armscye_verts:
                fold_disp -= 0.0008
                seam_ao = max(seam_ao, 0.50)

            sig = raw_f / 0.0034
            trough = _clamp(-sig * 0.76, 0.0, 0.88)
            crest = _clamp(sig * 0.80, 0.0, 0.88)

        elif reg in (1, 2):
            # Sleeves: NON-PERIODIC localized diagonal V-folds at axilla, elbow & pre-wrist (ZERO caterpillar rings!)
            cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
            theta = math.atan2(p.z - cz, -(p.y - cy))  # 0=-Y front, pi/2=+Z top, pi=+Y back, -pi/2=-Z bottom
            top = max(0.0, math.sin(theta))
            front_in = max(0.0, math.cos(theta))
            # Smoothly damp amplitude near top crest so silhouette stays crisp & tailored (not bubbly!)
            sil_mod = 0.68 + 0.32 * (1.0 - top * 0.65)

            # 1) Upper-arm diagonal pull creases radiating out from axilla (ax ~ 0.23..0.36)
            env_ua = _bell(ax, 0.295, 0.075)
            f_ua = _paper_ridge_fold((ax - 0.23) * 42.0 + 1.45 * math.sin(theta + 0.5) - 0.65 * math.cos(2.0 * theta))

            # 2) Elbow V-shaped diagonal compression cluster (ax ~ 0.35..0.49, strongest inner/front bend!)
            env_el = _gauss(ax, 0.420, 0.052)
            # Opposite-tilted diagonal creases forming crisp papery V-folds at elbow!
            f_el1 = _tyvek_paper_fold((ax - 0.42) * 58.0 + 1.85 * math.sin(theta) + 0.70 * math.cos(2.0 * theta), 0.52)
            f_el2 = _paper_ridge_fold((ax - 0.41) * 34.0 - 1.55 * math.cos(theta + 0.35))
            el_fold = env_el * (0.0032 * f_el1 * (0.75 + 0.35 * front_in) + 0.0016 * f_el2)

            # 3) Forearm diagonal & longitudinal gather folds entering silver duct tape (ax ~ 0.49..0.618)
            env_fa = _bell(ax, 0.555, 0.068)
            f_fa = _paper_ridge_fold((ax - 0.50) * 46.0 - 1.65 * math.sin(theta - 0.4) + 0.55 * math.cos(3.0 * theta))

            # 4) Crisp longitudinal elastic gathers tucked tightly under & just proximal to silver tape!
            gath_env = _smoothstep(0.555, 0.608, ax) * (1.0 - _smoothstep(WRIST_TAPE_X0 + 0.006, WRIST_TAPE_X1 - 0.004, ax))
            gath_distal = _smoothstep(WRIST_TAPE_X1 - 0.002, SLEEVE_CUFF_END_X, ax)
            f_gath = _tyvek_paper_fold(theta * 13.0 + ax * 16.0, 0.56)
            gath_disp = (gath_env * 0.0018 + gath_distal * 0.0010) * f_gath

            sleeve_f = (env_ua * 0.0026 * f_ua + el_fold + env_fa * 0.0024 * f_fa) * sil_mod
            fold_disp = sleeve_f + gath_disp
            sig = fold_disp / 0.0036
            trough = _clamp(-sig * 0.78, 0.0, 0.88)
            crest = _clamp(sig * 0.82, 0.0, 0.88)
            tape_edge_ao = (_gauss(ax, WRIST_TAPE_X0, 0.008) + _gauss(ax, WRIST_TAPE_X1, 0.006)) * 0.52
            seam_ao = max(seam_ao, tape_edge_ao)

        else:
            # Legs: natural diagonal papery thigh folds, knee pockets, straight-draped calf creases
            #       (ZERO round donut bulb!), and crisp vertical elastic gathers!
            cx_l, cy, _rx_b, _ry_b = _interp_1d_tuple(leg_zs, leg_table, p.z)
            cx = cx_l * sx
            phi_l = math.atan2(p.y - cy, (p.x - cx) * sx)  # 0=outer, pi=inner, -pi/2=front, +pi/2=back
            is_front = max(0.0, -math.sin(phi_l))
            is_back = max(0.0, math.sin(phi_l))
            is_inner = max(0.0, -math.cos(phi_l))

            dr = 0.0
            # 1) Thigh diagonal papery creases (Z=0.52..0.72)
            if 0.52 <= p.z <= 0.72:
                env_th = _bell(p.z, 0.62, 0.105)
                inner_damp = 1.0 - 0.55 * is_inner * _smoothstep(0.58, 0.69, p.z)
                p1 = 34.0 * p.z + 2.4 * math.sin(phi_l + 0.42)
                p2 = 58.0 * p.z - 2.6 * math.cos(phi_l * 2.0 - 0.25)
                f1 = 0.62 * _tyvek_paper_fold(p1, 0.52) + 0.38 * _paper_ridge_fold(p1 + 0.4)
                f2 = _paper_ridge_fold(p2)
                dr += env_th * inner_damp * (0.0044 * f1 + 0.0020 * f2)
                dz_disp += env_th * inner_damp * (-0.0018 * max(0.0, f1))

            # 2) Knee pocket creases (front above/below patella + crisp back-of-knee popliteal folds!)
            if 0.40 <= p.z <= 0.56:
                env_kn = _bell(p.z, 0.478, 0.082)
                f_kf = _tyvek_paper_fold((p.z - 0.41) * 54.0 + 1.25 * math.cos(phi_l * 2.0), 0.54)
                f_kb = _tyvek_paper_fold((p.z - 0.42) * 68.0 + 0.95 * math.cos(phi_l * 2.0), 0.50)
                dr += env_kn * (is_front * 0.0034 * f_kf + is_back * 0.0048 * f_kb + (1.0 - is_front - is_back) * 0.0026 * f_kf)
                dz_disp += env_kn * (-0.0018 * max(0.0, f_kb) * is_back)

            # 3) Mid/lower calf natural staggered diagonal creases above Z=0.262 elastic band (NO donut bulb!)
            if 0.262 <= p.z <= 0.43:
                env_cb = _smoothstep(0.262, 0.274, p.z) * _smoothstep(0.43, 0.35, p.z)
                tilt = 0.015 * math.sin(phi_l + 0.72) + 0.009 * math.cos(2.0 * phi_l - 0.40)
                zp = p.z + tilt
                fa1 = _tyvek_paper_fold((zp - 0.262) * 74.0, 0.52)
                fa2 = _paper_ridge_fold((zp - 0.262) * 38.0 + 1.4 * math.cos(phi_l))
                g_top = _smoothstep(0.305, 0.266, p.z) * _tyvek_paper_fold(phi_l * 14.0, 0.56)
                dr += env_cb * (0.0038 * fa1 + 0.0018 * fa2) + 0.0022 * g_top
                dz_disp += env_cb * (-0.0020 * (0.5 + 0.5 * fa1))

            # 4) Lower gathered calf cuff (Z=0.150..0.248): vertical elastic flutes + crisp crinkles!
            if p.z <= 0.250:
                env_lc = _smoothstep(CALF_BOT_Z + 0.004, CALF_BOT_Z + 0.018, p.z) * _smoothstep(0.252, 0.236, p.z)
                f_vflute = _tyvek_paper_fold(phi_l * 13.0 + 12.0 * p.z, 0.54)
                f_hcrink = _paper_ridge_fold((p.z - CALF_BOT_Z) * 86.0 + 1.5 * math.sin(phi_l * 2.0))
                hem_flute = _smoothstep(0.185, CALF_BOT_Z, p.z) * 0.0013 * _tyvek_paper_fold(phi_l * 14.0, 0.58)
                dr += env_lc * (0.0030 * f_vflute + 0.0024 * f_hcrink) + hem_flute
                dz_disp += env_lc * (-0.0014 * max(0.0, f_hcrink))

            # Crisp indented groove right along the calf elastic band (Z=0.248..0.262)
            band_groove = _bell(p.z, CALF_BAND_MID_Z, 0.0085)
            dr -= 0.0020 * band_groove
            seam_ao = max(seam_ao, band_groove * 0.80)

            fold_disp = dr
            sig = dr / 0.0044
            trough = _clamp(-sig * 0.78, 0.0, 0.88)
            crest = _clamp(sig * 0.82, 0.0, 0.88)

        new_p = p + n * fold_disp
        new_p.z += dz_disp

        # Enforce zero inner-thigh self-intersection below crotch
        if reg in (3, 4) and new_p.z < 0.690:
            min_abs_x = 0.015 if new_p.z > 0.62 else 0.020
            if abs(new_p.x) < min_abs_x:
                new_p.x = sx * min_abs_x

        if v.is_boundary:
            if ax > 0.62:
                new_p.x = math.copysign(SLEEVE_CUFF_END_X, sx)
            elif p.z < 0.20:
                new_p.z = CALF_BOT_Z
            elif p.z > 1.38:
                phi = math.atan2(new_p.x, -(new_p.y + 0.006))
                t_back = _smoothstep(0.0, math.pi, abs(phi))
                new_p.z = NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back

        v.co = new_p
        outer_grime[v.index] = evaluate_suit_grime(new_p, trough=trough, crest=crest, seam_ao=seam_ao)

    # 7. Gentle Micro-Pinch Relaxation (2 passes) + Exact Mathematical L<->R Symmetry Lock!
    for _sp in range(2):
        nxt_sm: dict[int, Vector] = {}
        for v in bm.verts:
            if v.is_boundary:
                continue
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector((0, 0, 0))) / len(nbs)
                min_e = min((v.co - nb).length for nb in nbs)
                w_sm = 0.50 if min_e < 0.0028 else 0.18
                nxt_sm[v.index] = v.co.lerp(avg, w_sm)
        for v in bm.verts:
            if v.index in nxt_sm:
                v.co = nxt_sm[v.index]

    # 4-pass tangent-preserving outer clearance guard (ZERO penetration vs 00_base_body!)
    for _it in range(4):
        for v in bm.verts:
            loc, nrm, _idx, _dist = body_bvh.find_nearest(v.co)
            if loc is None or nrm is None:
                continue
            n_out = nrm.normalized()
            signed = (v.co - loc).dot(n_out)
            ax = abs(v.co.x)
            if ax > WRIST_TAPE_X0 - 0.004:
                min_clr = 0.0062  # ensures inner wall stays >= +4.2 mm outside bare wrist (clear of 03 gloves!)
            elif v.co.z < 0.190:
                min_clr = 0.0185  # ensures inner wall clears 06_hazmat_boots overboot collar by >= +3.0 mm!
            elif v.co.z > 1.385 and ax < 0.095:
                min_clr = 0.0056
            else:
                min_clr = 0.0065
            if signed < min_clr:
                v.co = v.co + n_out * (min_clr + 0.0003 - signed)
                if v.is_boundary:
                    if ax > 0.62:
                        v.co.x = math.copysign(SLEEVE_CUFF_END_X, v.co.x)
                    elif v.co.z < 0.20:
                        v.co.z = CALF_BOT_Z

    # Enforce exact mathematical L<->R X=0.000000 mirror symmetry on outer shell coordinates
    from mathutils.kdtree import KDTree
    kd = KDTree(len(bm.verts))
    for v in bm.verts:
        kd.insert(v.co, v.index)
    kd.balance()
    mirrored = set()
    for v in bm.verts:
        if v.index in mirrored:
            continue
        if abs(v.co.x) < 0.0015:
            v.co.x = 0.0
            mirrored.add(v.index)
        elif v.co.x > 0.0:
            target = Vector((-v.co.x, v.co.y, v.co.z))
            _co, idx, dist = kd.find(target)
            if dist < 0.008 and idx != v.index:
                ov = bm.verts[idx]
                avg_x = 0.5 * (v.co.x - ov.co.x)
                avg_y = 0.5 * (v.co.y + ov.co.y)
                avg_z = 0.5 * (v.co.z + ov.co.z)
                v.co = Vector((avg_x, avg_y, avg_z))
                ov.co = Vector((-avg_x, avg_y, avg_z))
                mirrored.add(v.index)
                mirrored.add(idx)

    # Save evaluated outer-only BVH (used to conform front placket, seams, silver duct tape & calf bands!)
    bm.normal_update()
    outer_bvh = BVHTree.FromBMesh(bm)

    # 8. Assign Uniform World-Meter Native-Tiled UV0 (`1.0 UV / 0.360 m`) + `suit_grime` FLOAT_COLOR
    while len(bm.loops.layers.uv) > 0:
        bm.loops.layers.uv.remove(bm.loops.layers.uv[0])
    while len(bm.verts.layers.float_color) > 0:
        bm.verts.layers.float_color.remove(bm.verts.layers.float_color[0])

    uv_layer = bm.loops.layers.uv.new("UVMap")
    grime_layer = bm.verts.layers.float_color.new(GRIME_ATTR)
    for v in bm.verts:
        v[grime_layer] = outer_grime.get(v.index, (0.12, 0.96, 0.0, 1.0))

    def _torso_uv(co: Vector, is_front: bool) -> tuple[float, float]:
        x = co.x if is_front else -co.x
        y_rel = (-(co.y - 0.004)) if is_front else (co.y - 0.004)
        flank_arc = max(0.0, 0.11 - max(0.0, y_rel)) * 0.62 * _smoothstep(0.070, 0.155, abs(x))
        s_horiz = x + math.copysign(flank_arc, x)
        v_sh = 0.55 * _smoothstep(1.34, 1.41, co.z) * (co.y + 0.005)
        return s_horiz / TYVEK_TILE_M, ((co.z - 0.65) + v_sh) / TYVEK_TILE_M

    for f in bm.faces:
        reg = f.material_index
        if reg == 0:
            fc = f.calc_center_median()
            is_front = fc.y <= 0.004
            for lp in f.loops:
                lp[uv_layer].uv = _torso_uv(lp.vert.co, is_front)
        elif reg in (1, 2):
            # Cylindrical sleeve UV: U = circumferential arc-length (~0.32 m / 0.36 m), V = axial X
            raw_us = []
            vs_uv = []
            for lp in f.loops:
                co = lp.vert.co
                ax = abs(co.x)
                cy, cz = _interp_1d_tuple(arm_xs, arm_centers, ax)
                th = math.atan2(co.z - cz, -(co.y - cy))
                th_shift = (th + 0.5 * math.pi) % (2.0 * math.pi)  # seam hidden at underarm
                raw_us.append(th_shift / (2.0 * math.pi))
                vs_uv.append(ax / TYVEK_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            # Average sleeve circumference ~0.34 m -> 0.95 UV tiles around circumference
            for lp, u_n, v_val in zip(f.loops, raw_us, vs_uv):
                lp[uv_layer].uv = (u_n * 0.95, v_val)
        else:
            # Cylindrical leg UV: U = circumferential arc-length (~0.45 m / 0.36 m), V = Z
            sx = 1.0 if reg == 3 else -1.0
            raw_us = []
            vs_uv = []
            for lp in f.loops:
                co = lp.vert.co
                cx_l, cy, _, _ = _interp_1d_tuple(leg_zs, leg_table, co.z)
                phi = math.atan2(co.y - cy, (co.x - cx_l * sx) * sx)
                # Seam hidden cleanly at inner leg inseam (phi = pi)
                phi_shift = (phi + math.pi) % (2.0 * math.pi)
                raw_us.append(phi_shift / (2.0 * math.pi))
                vs_uv.append(co.z / TYVEK_TILE_M)
            if max(raw_us) - min(raw_us) > 0.5:
                raw_us = [u + 1.0 if u < 0.5 else u for u in raw_us]
            for lp, u_n, v_val in zip(f.loops, raw_us, vs_uv):
                lp[uv_layer].uv = (u_n * 1.25, v_val)

    # 9. Build Watertight Double-Walled Pure-Quad Shell (1.6 mm Tyvek wall, ZERO non-manifold edges,
    #    ZERO base-body penetration verts!)
    outer_verts = list(bm.verts)
    outer_faces = list(bm.faces)
    outer_boundary_edges = [e for e in bm.edges if e.is_boundary]

    inner_map: dict[int, bmesh.types.BMVert] = {}
    for v in outer_verts:
        n_out = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, -1, 0))
        p_in = v.co - n_out * 0.0016
        ax = abs(v.co.x)
        # Keep inner wall strictly outside Talia_BaseBody everywhere (and generous inside wrist/ankle cuffs!)
        min_in_clr = 0.0042 if ax > WRIST_TAPE_X0 - 0.005 else (0.0165 if v.co.z < 0.190 else 0.0024)
        for _it in range(2):
            loc, bnrm, _idx, _dist = body_bvh.find_nearest(p_in)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (p_in - loc).dot(bn)
                if sd < min_in_clr:
                    p_in = p_in + bn * (min_in_clr + 0.0002 - sd)
        # Keep boundary inner verts aligned with rim plane
        if v.is_boundary:
            if ax > 0.62:
                p_in.x = math.copysign(SLEEVE_CUFF_END_X, v.co.x)
            elif v.co.z < 0.20:
                p_in.z = CALF_BOT_Z
            elif v.co.z > 1.38:
                p_in.z = v.co.z
        iv = bm.verts.new(p_in)
        iv[grime_layer] = (0.10, 0.60, 0.0, 1.0)
        inner_map[v.index] = iv

    for f in outer_faces:
        i_verts = [inner_map[v.index] for v in reversed(f.verts)]
        uvs_rev = [lp[uv_layer].uv.copy() for lp in reversed(f.loops)]
        try:
            nf = bm.faces.new(i_verts)
            nf.material_index = 0
            nf.smooth = True
            for lp, uv in zip(nf.loops, uvs_rev):
                lp[uv_layer].uv = uv
        except ValueError:
            pass

    # Rounded 2-quad rim bevel along all 5 boundary loops (neck, L/R wrists, L/R ankles)
    mid_map: dict[int, bmesh.types.BMVert] = {}
    for e in outer_boundary_edges:
        for v in e.verts:
            if v.index in mid_map:
                continue
            iv = inner_map[v.index]
            mid_p = (v.co + iv.co) * 0.5
            ax = abs(v.co.x)
            if ax > 0.62:
                mid_p.x += math.copysign(0.0007, v.co.x)
            elif v.co.z < 0.20:
                mid_p.z -= 0.0007
            elif v.co.z > 1.38:
                mid_p.z += 0.0007
            loc, bnrm, _idx, _dist = body_bvh.find_nearest(mid_p)
            if loc is not None and bnrm is not None:
                bn = bnrm.normalized()
                sd = (mid_p - loc).dot(bn)
                min_rim = 0.0044 if ax > 0.62 else (0.0138 if v.co.z < 0.20 else 0.0030)
                if sd < min_rim:
                    mid_p = mid_p + bn * (min_rim + 0.0002 - sd)
            mv = bm.verts.new(mid_p)
            mv[grime_layer] = (0.14, 0.74, 0.05, 1.0)
            mid_map[v.index] = mv

    for e in outer_boundary_edges:
        v0, v1 = e.verts[0], e.verts[1]
        lf = e.link_faces[0]
        f_verts = list(lf.verts)
        i0 = f_verts.index(v0)
        if f_verts[(i0 + 1) % len(f_verts)] == v1:
            a, b = v1, v0
        else:
            a, b = v0, v1
        uv_a = uv_b = Vector((0.0, 0.0))
        for lp in lf.loops:
            if lp.vert == a:
                uv_a = lp[uv_layer].uv.copy()
            elif lp.vert == b:
                uv_b = lp[uv_layer].uv.copy()
        ma, mb = mid_map[a.index], mid_map[b.index]
        ia, ib = inner_map[a.index], inner_map[b.index]
        f1 = bm.faces.new((a, b, mb, ma))
        f2 = bm.faces.new((ma, mb, ib, ia))
        for rf, dv in ((f1, 0.008), (f2, 0.016)):
            rf.material_index = 0
            rf.smooth = True
            uvs = (uv_a, uv_b, uv_b + Vector((0.0, dv)), uv_a + Vector((0.0, dv)))
            for lp, uvc in zip(rf.loops, uvs):
                lp[uv_layer].uv = uvc

    # Reset ALL face material indices to 0 (single Mat_Talia_TyvekSuit)
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    # Expand any sub-mm faces strictly >= 5e-7 m^2 (guarantees 0 zero-area faces!)
    for _pass_za in range(10):
        tiny = [f for f in bm.faces if f.calc_area() < 5e-7]
        if not tiny:
            break
        touched = set()
        for f in tiny:
            fc = f.calc_center_median()
            for v in f.verts:
                if v in touched:
                    continue
                dv = v.co - fc
                if dv.length < 1e-6:
                    dv = Vector((0.0005, 0.0005, 0.0005))
                v.co = fc + dv.normalized() * max(dv.length * 1.4, 0.0012)
                touched.add(v)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Final exact mirror pass on inner/rim verts? Wait: inner verts are computed deterministically from mirrored
    # outer verts, so X_mid is already 0.000000. Let's verify & build object!
    mesh = bpy.data.meshes.new("Talia_TyvekSuit_Body")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Talia_TyvekSuit_Body", mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat_suit)

    # Record inner wrist & calf cuff measurements directly from inner vertices
    wrist_inner_pts = [v.co for v in mesh.vertices if abs(v.co.x - SLEEVE_CUFF_END_X) < 0.006]
    calf_bot_pts = [v.co for v in mesh.vertices if v.co.x > 0.02 and abs(v.co.z - CALF_BOT_Z) < 0.006]

    info = {
        "outer_verts": len(outer_verts),
        "total_verts": len(mesh.vertices),
        "total_polys": len(mesh.polygons),
        "wrist_sample_n": len(wrist_inner_pts),
        "calf_sample_n": len(calf_bot_pts),
    }
    return obj, outer_bvh, info


# ---------------------------------------------------------------------------
# 6. Surface-Conformed Beveled Strip / Seam / Placket Builder (Pure Quads)
# ---------------------------------------------------------------------------

def _project_strip_ribbon(
    name: str,
    samples: list[tuple[Vector, Vector, Vector]],  # (center_pos, surf_normal, lateral_tangent)
    half_width: float,
    lift_outer: float,
    embed_inner: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    uv_tile_m: float = SEAM_TILE_M,
    grime_fn=None,
    profile_shape: str = "beveled",
    flap_lip_side: float = 0.0,
    body_bvh: BVHTree | None = None,
) -> bpy.types.Object:
    """Build a watertight closed pure-quad beveled seam/placket ribbon strictly conformed to a surface.

    Cross-section has 8 vertices per ring (flat underside embedded cleanly into suit + beveled
    raised outer face -> 0 floating daylight gap, 0 non-manifold edges, 100% pure quads!).
    """
    n_len = len(samples)
    if n_len < 2:
        raise ValueError(f"{name}: need >= 2 samples")

    cum_s = [0.0]
    for i in range(1, n_len):
        cum_s.append(cum_s[-1] + (samples[i][0] - samples[i - 1][0]).length)

    hw = float(half_width)
    bev = min(hw * 0.22, lift_outer * 0.65)
    if profile_shape == "placket":
        lip_l = 0.0005 if flap_lip_side > 0 else 0.0
        lip_r = 0.0005 if flap_lip_side < 0 else 0.0
        prof = [
            (-hw, -embed_inner, 0.0),
            (-hw, lift_outer * 0.72 + lip_r, 0.08),
            (-hw + bev, lift_outer + lip_r, 0.16),
            (0.0, lift_outer + 0.0002, 0.50),
            (hw - bev, lift_outer + lip_l, 0.84),
            (hw, lift_outer * 0.72 + lip_l, 0.92),
            (hw, -embed_inner, 1.0),
            (0.0, -embed_inner, 0.50),
        ]
    else:
        prof = [
            (-hw, -embed_inner, 0.0),
            (-hw, lift_outer * 0.55, 0.10),
            (-hw + bev, lift_outer, 0.22),
            (0.0, lift_outer * 1.08, 0.50),
            (hw - bev, lift_outer, 0.78),
            (hw, lift_outer * 0.55, 0.90),
            (hw, -embed_inner, 1.0),
            (0.0, -embed_inner, 0.50),
        ]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grime_layer = bm.verts.layers.float_color.new(GRIME_ATTR)

    n_p = len(prof)
    rings: list[list[bmesh.types.BMVert]] = []
    for i, (c_pt, n_vec, lat_vec) in enumerate(samples):
        n_u = n_vec.normalized()
        l_u = lat_vec.normalized()
        end_t = 0.65 if (i == 0 or i == n_len - 1) else 1.0
        ring: list[bmesh.types.BMVert] = []
        for u_lat, v_nrm, _uv_u in prof:
            vn = v_nrm * end_t if v_nrm > 0 else v_nrm
            pt = c_pt + l_u * u_lat + n_u * vn
            if body_bvh is not None:
                loc, bn, _, _ = body_bvh.find_nearest(pt)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (pt - loc).dot(bnu)
                    if sd < 0.0032:
                        pt = pt + bnu * (0.0034 - sd)
            bv = bm.verts.new(pt)
            if grime_fn is not None:
                bv[grime_layer] = grime_fn(pt, u_lat / max(1e-5, hw))
            else:
                bv[grime_layer] = evaluate_suit_grime(
                    pt,
                    trough=0.12 if abs(u_lat) > hw * 0.85 else 0.0,
                    crest=0.22 if v_nrm > 0 else 0.0,
                )
            ring.append(bv)
        rings.append(ring)

    for i in range(n_len - 1):
        r0, r1 = rings[i], rings[i + 1]
        v0 = cum_s[i] / uv_tile_m
        v1 = cum_s[i + 1] / uv_tile_m
        for k in range(n_p):
            nk = (k + 1) % n_p
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            f.smooth = True
            u0 = prof[k][2]
            u1 = prof[nk][2]
            for lp, uvc in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uvc

    def _cap_quads(r: list[bmesh.types.BMVert], flip: bool, v_uv: float) -> None:
        quads = [
            (r[0], r[1], r[2], r[7]),
            (r[2], r[3], r[4], r[7]),
            (r[4], r[5], r[6], r[7]),
        ]
        for q in quads:
            verts = list(reversed(q)) if flip else list(q)
            f = bm.faces.new(verts)
            f.smooth = True
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, v_uv)

    _cap_quads(rings[0], flip=True, v_uv=0.0)
    _cap_quads(rings[-1], flip=False, v_uv=cum_s[-1] / uv_tile_m)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _ray_sample_front(outer_bvh: BVHTree, x: float, z: float) -> tuple[Vector, Vector] | None:
    hit, nrm, _, _ = outer_bvh.ray_cast(Vector((x, -0.45, z)), Vector((0.0, 1.0, 0.0)), 0.55)
    if hit is None or nrm is None:
        return None
    n = nrm.normalized()
    if n.y > 0:
        n = -n
    return hit, n


def _ray_sample_back(outer_bvh: BVHTree, x: float, z: float) -> tuple[Vector, Vector] | None:
    hit, nrm, _, _ = outer_bvh.ray_cast(Vector((x, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
    if hit is None or nrm is None:
        return None
    n = nrm.normalized()
    if n.y < 0:
        n = -n
    return hit, n


def build_front_placket_and_seams(
    outer_bvh: BVHTree,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    mat_suit: bpy.types.Material,
    mat_seam: bpy.types.Material,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Build authentic structural Tyvek coverall placket & seams matching all 4 refs!"""
    created: list[bpy.types.Object] = []

    # 1. Full-length vertical center-front storm-flap zipper placket (Z = 0.722..1.418, width = 34 mm!)
    n_pl = 64
    pl_samples: list[tuple[Vector, Vector, Vector]] = []
    for i in range(n_pl):
        u = i / (n_pl - 1)
        z = PLACKET_BOT_Z + u * (PLACKET_TOP_Z - PLACKET_BOT_Z)
        res = _ray_sample_front(outer_bvh, 0.0, z)
        if res is None:
            continue
        pt, nrm = res
        res_l = _ray_sample_front(outer_bvh, PLACKET_HALF_W * 0.92, z)
        res_r = _ray_sample_front(outer_bvh, -PLACKET_HALF_W * 0.92, z)
        if res_l is not None and res_r is not None:
            edge_y = min(res_l[0].y, res_r[0].y)
            if edge_y < pt.y:
                pt.y = 0.5 * (pt.y + edge_y)
        pl_samples.append((pt, nrm, Vector((1.0, 0.0, 0.0))))

    def _placket_grime(pt: Vector, u_norm: float) -> tuple[float, float, float, float]:
        edge_ao = _smoothstep(0.70, 1.0, abs(u_norm)) * 0.52
        flap_shadow = _smoothstep(-0.72, -1.0, u_norm) * 0.35
        return evaluate_suit_grime(pt, trough=edge_ao * 0.5, crest=0.28 * (1.0 - abs(u_norm)), seam_ao=edge_ao + flap_shadow)

    placket_obj = _project_strip_ribbon(
        "Talia_TyvekSuit_FrontPlacket",
        pl_samples,
        half_width=PLACKET_HALF_W,
        lift_outer=0.0026,
        embed_inner=0.0014,
        mat=mat_suit,
        col=col,
        uv_tile_m=TYVEK_TILE_M,
        grime_fn=_placket_grime,
        profile_shape="placket",
        flap_lip_side=-1.0,
        body_bvh=body_bvh,
    )
    created.append(placket_obj)

    # Boxed horizontal fly bar-tack seam right at bottom of front placket (exact placket width, Z = PLACKET_BOT_Z)
    fly_bar_samples: list[tuple[Vector, Vector, Vector]] = []
    for k in range(9):
        x = -PLACKET_HALF_W * 0.96 + (2.0 * PLACKET_HALF_W * 0.96) * (k / 8.0)
        res = _ray_sample_front(outer_bvh, x, PLACKET_BOT_Z)
        if res is not None:
            fly_bar_samples.append((res[0], res[1], Vector((0.0, 0.0, 1.0))))
    if len(fly_bar_samples) >= 3:
        created.append(
            _project_strip_ribbon(
                "Talia_TyvekSuit_FlyBarTack",
                fly_bar_samples,
                half_width=0.0032,
                lift_outer=0.0028,
                embed_inner=0.0014,
                mat=mat_seam,
                col=col,
                uv_tile_m=SEAM_TILE_M,
                body_bvh=body_bvh,
            )
        )

    # 2. Horizontal Mid-Chest Panel Seam (front.jpg, three_quarter.jpg, left_profile.jpg — Z = 1.148 m!)
    # Starts tucked cleanly INSIDE FrontPlacket (ang = 1.8 deg -> x ~ 0.004 m) -> ZERO T-junction gap!
    chest_samples_l: list[tuple[Vector, Vector, Vector]] = []
    n_cs = 28
    for i in range(n_cs):
        u = i / (n_cs - 1)
        ang = math.radians(1.8) + u * math.radians(82.0)
        origin = Vector((0.42 * math.sin(ang), -0.42 * math.cos(ang), CHEST_SEAM_Z))
        d_in = Vector((-math.sin(ang), math.cos(ang), 0.0)).normalized()
        hit, nrm, _, _ = outer_bvh.ray_cast(origin, d_in, 0.44)
        if hit is None or nrm is None:
            continue
        n_out = nrm.normalized()
        if n_out.dot(-d_in) < 0:
            n_out = -n_out
        chest_samples_l.append((hit, n_out, Vector((0.0, 0.0, 1.0))))
    if len(chest_samples_l) >= 4:
        chest_samples_r = [
            (Vector((-p.x, p.y, p.z)), Vector((-n.x, n.y, n.z)), Vector((0.0, 0.0, 1.0)))
            for (p, n, _t) in chest_samples_l
        ]
        for side_tag, samps in (("L", chest_samples_l), ("R", chest_samples_r)):
            created.append(
                _project_strip_ribbon(
                    f"Talia_TyvekSuit_ChestSeam_{side_tag}",
                    samps,
                    half_width=0.0042,
                    lift_outer=0.0011,
                    embed_inner=0.0012,
                    mat=mat_seam,
                    col=col,
                    uv_tile_m=SEAM_TILE_M,
                    body_bvh=body_bvh,
                )
            )

    # 3. Full-Length Center-Back Taped Vertical Seam (back.jpg — Z = 0.674..1.428 m, width = 19 mm!)
    n_bk = 68
    bk_samples: list[tuple[Vector, Vector, Vector]] = []
    for i in range(n_bk):
        u = i / (n_bk - 1)
        z = 0.674 + u * (1.428 - 0.674)
        res = _ray_sample_back(outer_bvh, 0.0, z)
        if res is not None:
            bk_samples.append((res[0], res[1], Vector((1.0, 0.0, 0.0))))
    if len(bk_samples) >= 4:
        created.append(
            _project_strip_ribbon(
                "Talia_TyvekSuit_BackSeam",
                bk_samples,
                half_width=BACK_SEAM_HALF_W,
                lift_outer=0.0013,
                embed_inner=0.0012,
                mat=mat_seam,
                col=col,
                uv_tile_m=SEAM_TILE_M,
                body_bvh=body_bvh,
            )
        )

    # 4. Seamless Raglan Shoulder-Armscye & Under-Sleeve Seams (tucked cleanly INTO CollarTrim & Armpit!)
    # Front raglan: starts right at collar seam (x=0.052, z=1.415) curving smoothly down into front armpit (x=0.188, z=1.278)
    rag_f_l: list[tuple[Vector, Vector, Vector]] = []
    for i in range(22):
        u = i / 21.0
        x = 0.050 + u * (0.188 - 0.050)
        z = 1.416 - u * (1.416 - 1.278) - 0.015 * math.sin(math.pi * u)
        res = _ray_sample_front(outer_bvh, x, z)
        if res is not None:
            pt, nrm = res
            t_dir = Vector((0.138, 0.0, -0.138)).normalized()
            lat = t_dir.cross(nrm).normalized()
            rag_f_l.append((pt, nrm, lat))
    if len(rag_f_l) >= 4:
        rag_f_r = [
            (Vector((-p.x, p.y, p.z)), Vector((-n.x, n.y, n.z)), Vector((-l.x, l.y, l.z)))
            for (p, n, l) in rag_f_l
        ]
        for side_tag, samps in (("L", rag_f_l), ("R", rag_f_r)):
            created.append(
                _project_strip_ribbon(
                    f"Talia_TyvekSuit_RaglanFront_{side_tag}",
                    samps,
                    half_width=0.0036,
                    lift_outer=0.0009,
                    embed_inner=0.0012,
                    mat=mat_seam,
                    col=col,
                    uv_tile_m=SEAM_TILE_M,
                    body_bvh=body_bvh,
                )
            )

    # Rear raglan: starts right at nape collar seam (x=0.052, z=1.422) curving smoothly down into rear armpit (x=0.188, z=1.278)
    rag_b_l: list[tuple[Vector, Vector, Vector]] = []
    for i in range(22):
        u = i / 21.0
        x = 0.050 + u * (0.188 - 0.050)
        z = 1.422 - u * (1.422 - 1.278) - 0.012 * math.sin(math.pi * u)
        res = _ray_sample_back(outer_bvh, x, z)
        if res is not None:
            pt, nrm = res
            t_dir = Vector((0.138, 0.0, -0.144)).normalized()
            lat = t_dir.cross(nrm).normalized()
            rag_b_l.append((pt, nrm, lat))
    if len(rag_b_l) >= 4:
        rag_b_r = [
            (Vector((-p.x, p.y, p.z)), Vector((-n.x, n.y, n.z)), Vector((-l.x, l.y, l.z)))
            for (p, n, l) in rag_b_l
        ]
        for side_tag, samps in (("L", rag_b_l), ("R", rag_b_r)):
            created.append(
                _project_strip_ribbon(
                    f"Talia_TyvekSuit_RaglanBack_{side_tag}",
                    samps,
                    half_width=0.0036,
                    lift_outer=0.0009,
                    embed_inner=0.0012,
                    mat=mat_seam,
                    col=col,
                    uv_tile_m=SEAM_TILE_M,
                    body_bvh=body_bvh,
                )
            )

    # Under-sleeve longitudinal Tyvek seam (armpit x=0.22 out to tape edge x=0.616, hidden cleanly along bottom -Z)
    slv_s_l: list[tuple[Vector, Vector, Vector]] = []
    for i in range(24):
        u = i / 23.0
        x = 0.220 + u * (WRIST_TAPE_X0 - 0.002 - 0.220)
        cy, cz = _interp_1d_tuple(arm_xs, arm_centers, x)
        hit, nrm, _, _ = outer_bvh.ray_cast(Vector((x, cy, cz - 0.14)), Vector((0.0, 0.0, 1.0)), 0.15)
        if hit is not None and nrm is not None:
            n_out = nrm.normalized()
            if n_out.z > 0:
                n_out = -n_out
            slv_s_l.append((hit, n_out, Vector((0.0, 1.0, 0.0))))
    if len(slv_s_l) >= 4:
        slv_s_r = [
            (Vector((-p.x, p.y, p.z)), Vector((-n.x, n.y, n.z)), Vector((0.0, 1.0, 0.0)))
            for (p, n, _l) in slv_s_l
        ]
        for side_tag, samps in (("L", slv_s_l), ("R", slv_s_r)):
            created.append(
                _project_strip_ribbon(
                    f"Talia_TyvekSuit_SleeveSeam_{side_tag}",
                    samps,
                    half_width=0.0034,
                    lift_outer=0.0009,
                    embed_inner=0.0012,
                    mat=mat_seam,
                    col=col,
                    uv_tile_m=SEAM_TILE_M,
                    body_bvh=body_bvh,
                )
            )

    # 5. Smooth Ear-Free Snug Bound Neck Collar Rim Trim (exact X mirror, clean finish for 01 hood!)
    # Sample strictly on cylindrical neck envelope (r <= 0.070 m around neck center) & smooth 3 passes!
    n_nk = 48
    half_nk = n_nk // 2
    nk_cy = 0.010
    nk_half_r: list[float] = []
    nk_half_z: list[float] = []
    nk_angs = [(math.pi * i) / half_nk for i in range(half_nk + 1)]
    for i, ang in enumerate(nk_angs):
        dx = math.sin(ang)
        dy = -math.cos(ang)
        t_back = _smoothstep(0.0, math.pi, ang)
        z_rim = (NECK_TOP_FRONT_Z + (NECK_TOP_BACK_Z - NECK_TOP_FRONT_Z) * t_back) - 0.0026
        # Cast OUTWARD from neck center so we strictly hit the neck tube (NEVER stray shoulder slope!)
        origin_in = Vector((0.0, nk_cy, z_rim - 0.002))
        d_out = Vector((dx, dy, 0.0)).normalized()
        hit, _, _, dist = outer_bvh.ray_cast(origin_in, d_out, 0.095)
        r_hit = min(0.068, dist) if (hit is not None and dist is not None and dist > 0.035) else 0.058
        nk_half_r.append(r_hit)
        nk_half_z.append(z_rim)

    # Mirror full ring radii & smooth 3 circular passes for razor-clean circular collar trim!
    full_r = list(nk_half_r) + list(reversed(nk_half_r[1:-1]))
    full_z = list(nk_half_z) + list(reversed(nk_half_z[1:-1]))
    full_ang = list(nk_angs) + [2.0 * math.pi - a for a in reversed(nk_angs[1:-1])]
    for _ in range(3):
        full_r = [0.25 * full_r[(k - 1) % n_nk] + 0.50 * full_r[k] + 0.25 * full_r[(k + 1) % n_nk] for k in range(n_nk)]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grime_layer = bm.verts.layers.float_color.new(GRIME_ATTR)
    hw_nk = 0.0058
    prof_nk = [
        (-hw_nk, -0.0018, 0.0),
        (-hw_nk * 0.72, 0.0014, 0.22),
        (0.0, 0.0018, 0.50),
        (hw_nk * 0.75, 0.0014, 0.78),
        (hw_nk, -0.0018, 1.0),
        (0.0, -0.0020, 0.50),
    ]
    rings_nk: list[list[bmesh.types.BMVert]] = []
    for k_i in range(n_nk):
        ang = full_ang[k_i]
        dx = math.sin(ang)
        dy = -math.cos(ang)
        n_out = Vector((dx, dy, 0.0)).normalized()
        pt = Vector((dx * full_r[k_i], nk_cy + dy * full_r[k_i], full_z[k_i]))
        if k_i in (0, half_nk):
            pt.x = 0.0
            n_out.x = 0.0
            n_out.normalize()
        ring = []
        for u_z, v_n, _ in prof_nk:
            co = pt + Vector((0.0, 0.0, u_z)) + n_out * v_n
            loc, bn, _, _ = body_bvh.find_nearest(co)
            if loc is not None and bn is not None:
                bnu = bn.normalized()
                if (co - loc).dot(bnu) < 0.0040:
                    co = co + bnu * (0.0042 - (co - loc).dot(bnu))
            bv = bm.verts.new(co)
            bv[grime_layer] = evaluate_suit_grime(co, trough=0.12, crest=0.18, seam_ao=0.20)
            ring.append(bv)
        rings_nk.append(ring)
    np_k = len(prof_nk)
    for i in range(n_nk):
        ni = (i + 1) % n_nk
        r0, r1 = rings_nk[i], rings_nk[ni]
        v0 = (i / n_nk) * (0.40 / SEAM_TILE_M)
        v1 = ((i + 1) / n_nk) * (0.40 / SEAM_TILE_M)
        for k in range(np_k):
            nk = (k + 1) % np_k
            f = bm.faces.new((r0[k], r0[nk], r1[nk], r1[k]))
            f.smooth = True
            for lp, uvc in zip(f.loops, ((prof_nk[k][2], v0), (prof_nk[nk][2], v0), (prof_nk[nk][2], v1), (prof_nk[k][2], v1))):
                lp[uv_layer].uv = uvc
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_nk = bpy.data.meshes.new("Talia_TyvekSuit_CollarTrim")
    bm.to_mesh(m_nk)
    bm.free()
    o_nk = bpy.data.objects.new("Talia_TyvekSuit_CollarTrim", m_nk)
    col.objects.link(o_nk)
    o_nk.data.materials.append(mat_seam)
    created.append(o_nk)

    # 6. Subtle Flush Bilateral Side/Leg Outseam Welts (dense 56-step from calf band Z=0.264 up to armpit Z=1.265!)
    out_samples_l: list[tuple[Vector, Vector, Vector]] = []
    n_os = 56
    for i in range(n_os):
        u = i / (n_os - 1)
        z = 0.264 + u * (1.265 - 0.264)
        # Follow lateral silhouette cleanly at exact center-Y of leg/torso
        y_probe = 0.015 if z < 0.72 else (0.008 if z < 1.05 else 0.002)
        hit, nrm, _, _ = outer_bvh.ray_cast(Vector((0.42, y_probe, z)), Vector((-1.0, 0.0, 0.0)), 0.38)
        if hit is None or nrm is None:
            continue
        n_out = nrm.normalized()
        if n_out.x < 0:
            n_out = -n_out
        out_samples_l.append((hit, n_out, Vector((0.0, 1.0, 0.0))))
    if len(out_samples_l) >= 4:
        out_samples_r = [
            (Vector((-p.x, p.y, p.z)), Vector((-n.x, n.y, n.z)), Vector((0.0, 1.0, 0.0)))
            for (p, n, _t) in out_samples_l
        ]
        for side_tag, samps in (("L", out_samples_l), ("R", out_samples_r)):
            created.append(
                _project_strip_ribbon(
                    f"Talia_TyvekSuit_LegOutseam_{side_tag}",
                    samps,
                    half_width=0.0034,
                    lift_outer=0.00075,
                    embed_inner=0.0016,
                    mat=mat_seam,
                    col=col,
                    uv_tile_m=SEAM_TILE_M,
                    body_bvh=body_bvh,
                )
            )

    return created


# ---------------------------------------------------------------------------
# 7. Crinkled Silver-Grey Duct-Tape Sealed Wrist Cuffs (`Talia_WristTape_L/R`)
# ---------------------------------------------------------------------------

def build_wrist_duct_tape(
    outer_bvh: BVHTree,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    mat_tape: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object, dict]:
    """Build exact L<->R mirrored crinkled overlapping silver-grey duct-tape wrist seals!

    Spans |X| = 0.618..0.652 m (34 mm wide) tightly wrapped around the gathered Tyvek wrist cuff
    with realistic spiral wrap wander, diagonal tension crinkles, and raised outer lap-edge step!
    """
    n_ang = 56
    n_x = 16
    tape_thick = 0.00135

    def _build_one(side_tag: str, sx: float) -> tuple[bpy.types.Object, dict]:
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        grime_layer = bm.verts.layers.float_color.new(GRIME_ATTR)

        outer_grid: list[list[bmesh.types.BMVert]] = []
        inner_grid: list[list[bmesh.types.BMVert]] = []

        # Sample outer sleeve radii at every (ix, ia) on LEFT (+X) then mirror to sx so L<->R is 0.000 mm exact!
        inner_rs_sample: list[float] = []
        outer_rs_sample: list[float] = []

        for ix in range(n_x):
            ux = ix / (n_x - 1)
            row_out: list[bmesh.types.BMVert] = []
            row_in: list[bmesh.types.BMVert] = []
            for ia in range(n_ang):
                ang = (2.0 * math.pi * ia) / n_ang  # 0=-Y front, pi/2=+Z top, pi=+Y back, 3pi/2=-Z bottom
                # Subtle organic hand-wrapped spiral edge wander (+-1.1 mm)
                wander = 0.0011 * math.sin(ang + 0.4) + 0.0005 * math.cos(2.0 * ang - 0.3)
                x_abs = WRIST_TAPE_X0 + ux * (WRIST_TAPE_X1 - WRIST_TAPE_X0) + wander * (1.0 - 0.35 * abs(ux - 0.5) * 2.0)
                x_abs = _clamp(x_abs, WRIST_TAPE_X0 - 0.0015, WRIST_TAPE_X1 + 0.0015)

                cy, cz = _interp_1d_tuple(arm_xs, arm_centers, x_abs)
                d_rad = Vector((0.0, -math.cos(ang), math.sin(ang))).normalized()

                # Cast inward from outside sleeve to hit exact outer surface of gathered Tyvek cuff
                origin = Vector((x_abs, cy, cz)) + d_rad * 0.09
                hit, nrm, _, _ = outer_bvh.ray_cast(origin, -d_rad, 0.09)
                if hit is not None:
                    r_surf = (hit - Vector((x_abs, cy, cz))).dot(d_rad)
                else:
                    r_surf = 0.030

                # Realistic hand-wrapped diagonal polyethylene crinkle undulations (+-0.85 mm)
                cr1 = _paper_ridge_fold(ang * 5.0 + ux * 11.0 + 0.5 * math.sin(ang * 3.0))
                cr2 = _tyvek_paper_fold(ang * 11.0 - ux * 8.0, 0.56)
                edge_flat = _smoothstep(0.0, 0.14, ux) * _smoothstep(1.0, 0.86, ux)
                crinkle_dr = (0.00065 * cr1 + 0.00032 * cr2) * (0.45 + 0.55 * edge_flat)

                # Authentic second-wrap overlapping tape-end lap ridge along dorsal/front arc (ang in [0.15, 2.05])!
                # Sharp crisp +1.05 mm step right at ang ~ 0.25 (visible cut edge in closeups!) tapering cleanly at back
                lap_mask = _smoothstep(0.18, 0.30, ang) * (1.0 - _smoothstep(1.85, 2.25, ang))
                lap_ridge = 0.00105 * lap_mask
                # Subtle overlap crease AO right beside the cut tape edge
                lap_edge_ao = _gauss(ang, 0.22, 0.09) * 0.65

                # Outer & inner radii (inner slightly hugs sleeve surface -0.3 mm so ZERO gap, strictly >= +5 mm from bare wrist!)
                r_in = r_surf - 0.00035
                r_out = r_surf + tape_thick + crinkle_dr + lap_ridge

                p_in = Vector((x_abs * sx, cy + d_rad.y * r_in, cz + d_rad.z * r_in))
                p_out = Vector((x_abs * sx, cy + d_rad.y * r_out, cz + d_rad.z * r_out))

                # Guard inner wall strictly outside Talia_BaseBody (>= +5.0 mm -> clear of 03 nitrile gloves!)
                loc, bn, _, _ = body_bvh.find_nearest(p_in)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (p_in - loc).dot(bnu)
                    if sd < 0.0052:
                        shift = bnu * (0.0054 - sd)
                        p_in += shift
                        p_out += shift

                if ix == n_x - 2:
                    inner_rs_sample.append(r_in)
                    outer_rs_sample.append(r_out)

                edge_ao = (1.0 - edge_flat) * 0.30 + lap_edge_ao
                ao_out = _clamp(1.02 - 0.24 * edge_ao - 0.14 * max(0.0, -cr1), 0.64, 1.04)

                vo = bm.verts.new(p_out)
                vi = bm.verts.new(p_in)
                vo[grime_layer] = (0.12, ao_out, _clamp(0.45 + 0.45 * cr1, 0.0, 1.0), 1.0)
                vi[grime_layer] = (0.08, 0.62, 0.0, 1.0)
                row_out.append(vo)
                row_in.append(vi)
            outer_grid.append(row_out)
            inner_grid.append(row_in)

        # Wrap U = circumferential (~0.19 m / 0.12 m = 1.60 tiles), V = axial tape width (0.034 m / 0.12 m = 0.285 tiles)
        u_scale = 1.60
        v_scale = (WRIST_TAPE_X1 - WRIST_TAPE_X0) / TAPE_TILE_M

        for ix in range(n_x - 1):
            v0 = (ix / (n_x - 1)) * v_scale
            v1 = ((ix + 1) / (n_x - 1)) * v_scale
            for ia in range(n_ang):
                nia = (ia + 1) % n_ang
                u0 = (ia / n_ang) * u_scale
                u1 = ((ia + 1) / n_ang) * u_scale

                fo = bm.faces.new((outer_grid[ix][ia], outer_grid[ix][nia], outer_grid[ix + 1][nia], outer_grid[ix + 1][ia]))
                fo.smooth = True
                for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uvc

                fi = bm.faces.new((inner_grid[ix][nia], inner_grid[ix][ia], inner_grid[ix + 1][ia], inner_grid[ix + 1][nia]))
                fi.smooth = True
                for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                    lp[uv_layer].uv = uvc

        # Close proximal (ix=0) and distal (ix=n_x-1) tape edges cleanly with pure quads
        for ia in range(n_ang):
            nia = (ia + 1) % n_ang
            u0 = (ia / n_ang) * u_scale
            u1 = ((ia + 1) / n_ang) * u_scale
            fp = bm.faces.new((inner_grid[0][ia], inner_grid[0][nia], outer_grid[0][nia], outer_grid[0][ia]))
            fp.smooth = True
            for lp, uvc in zip(fp.loops, ((u0, 0.0), (u1, 0.0), (u1, 0.015), (u0, 0.015))):
                lp[uv_layer].uv = uvc

            fd = bm.faces.new((outer_grid[-1][ia], outer_grid[-1][nia], inner_grid[-1][nia], inner_grid[-1][ia]))
            fd.smooth = True
            for lp, uvc in zip(fd.loops, ((u0, v_scale), (u1, v_scale), (u1, v_scale + 0.015), (u0, v_scale + 0.015))):
                lp[uv_layer].uv = uvc

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Talia_WristTape_{side_tag}")
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new(f"Talia_WristTape_{side_tag}", mesh)
        col.objects.link(obj)
        obj.data.materials.append(mat_tape)
        stats = {
            "inner_r_min_m": round(min(inner_rs_sample), 5) if inner_rs_sample else 0.0,
            "inner_r_avg_m": round(sum(inner_rs_sample) / len(inner_rs_sample), 5) if inner_rs_sample else 0.0,
            "outer_r_avg_m": round(sum(outer_rs_sample) / len(outer_rs_sample), 5) if outer_rs_sample else 0.0,
        }
        return obj, stats

    tape_l, st_l = _build_one("L", 1.0)
    tape_r, _st_r = _build_one("R", -1.0)
    return tape_l, tape_r, st_l


# ---------------------------------------------------------------------------
# 8. Elasticated Gathered Calf Bands (`Talia_CalfBand_L/R`)
# ---------------------------------------------------------------------------

def build_calf_elastic_bands(
    outer_bvh: BVHTree,
    body_bvh: BVHTree,
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    mat_seam: bpy.types.Material,
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build exact L<->R mirrored elasticated calf casing bands at Z = 0.248..0.262 m."""
    n_ang = 56
    n_z = 8
    cx_l, cy_b, _, _ = _interp_1d_tuple(leg_zs, leg_table, CALF_BAND_MID_Z)

    def _build_one(side_tag: str, sx: float) -> bpy.types.Object:
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        grime_layer = bm.verts.layers.float_color.new(GRIME_ATTR)

        outer_grid: list[list[bmesh.types.BMVert]] = []
        inner_grid: list[list[bmesh.types.BMVert]] = []

        for iz in range(n_z):
            uz = iz / (n_z - 1)
            z = CALF_BAND_Z0 + uz * (CALF_BAND_Z1 - CALF_BAND_Z0)
            # Crowned elastic casing cross-section profile
            crown = math.sin(math.pi * uz)
            row_out: list[bmesh.types.BMVert] = []
            row_in: list[bmesh.types.BMVert] = []
            for ia in range(n_ang):
                phi_l = (2.0 * math.pi * ia) / n_ang
                d_rad = Vector((math.cos(phi_l), math.sin(phi_l), 0.0))
                # Ray-cast inward on LEFT (+X) suit leg then mirror by sx for exact 0.000 mm symmetry
                orig_l = Vector((cx_l, cy_b, z)) + d_rad * 0.14
                hit, _, _, _ = outer_bvh.ray_cast(orig_l, -d_rad, 0.14)
                r_surf = (hit - Vector((cx_l, cy_b, z))).dot(d_rad) if hit is not None else 0.053

                # Fine elastic channel gathering ripples (16 pleats around calf)
                pucker = 0.00075 * _tyvek_paper_fold(phi_l * 16.0, 0.56) * crown
                r_in = r_surf - 0.0009
                r_out = r_surf + 0.0012 + 0.0018 * crown + pucker

                p_in = Vector(((cx_l + d_rad.x * r_in) * sx, cy_b + d_rad.y * r_in, z))
                p_out = Vector(((cx_l + d_rad.x * r_out) * sx, cy_b + d_rad.y * r_out, z))

                loc, bn, _, _ = body_bvh.find_nearest(p_in)
                if loc is not None and bn is not None:
                    bnu = bn.normalized()
                    sd = (p_in - loc).dot(bnu)
                    if sd < 0.0060:
                        shift = bnu * (0.0062 - sd)
                        p_in += shift
                        p_out += shift

                vo = bm.verts.new(p_out)
                vi = bm.verts.new(p_in)
                edge_ao = (1.0 - crown) * 0.45
                vo[grime_layer] = evaluate_suit_grime(p_out, trough=edge_ao * 0.6, crest=0.25 * crown, seam_ao=edge_ao)
                vi[grime_layer] = (0.35, 0.60, 0.0, 1.0)
                row_out.append(vo)
                row_in.append(vi)
            outer_grid.append(row_out)
            inner_grid.append(row_in)

        u_scale = 0.36 / SEAM_TILE_M
        v_scale = (CALF_BAND_Z1 - CALF_BAND_Z0) / SEAM_TILE_M

        for iz in range(n_z - 1):
            v0 = (iz / (n_z - 1)) * v_scale
            v1 = ((iz + 1) / (n_z - 1)) * v_scale
            for ia in range(n_ang):
                nia = (ia + 1) % n_ang
                u0 = (ia / n_ang) * u_scale
                u1 = ((ia + 1) / n_ang) * u_scale

                fo = bm.faces.new((outer_grid[iz][ia], outer_grid[iz][nia], outer_grid[iz + 1][nia], outer_grid[iz + 1][ia]))
                fo.smooth = True
                for lp, uvc in zip(fo.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uvc

                fi = bm.faces.new((inner_grid[iz][nia], inner_grid[iz][ia], inner_grid[iz + 1][ia], inner_grid[iz + 1][nia]))
                fi.smooth = True
                for lp, uvc in zip(fi.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                    lp[uv_layer].uv = uvc

        for ia in range(n_ang):
            nia = (ia + 1) % n_ang
            u0 = (ia / n_ang) * u_scale
            u1 = ((ia + 1) / n_ang) * u_scale
            fb = bm.faces.new((inner_grid[0][ia], inner_grid[0][nia], outer_grid[0][nia], outer_grid[0][ia]))
            fb.smooth = True
            for lp, uvc in zip(fb.loops, ((u0, 0.0), (u1, 0.0), (u1, 0.015), (u0, 0.015))):
                lp[uv_layer].uv = uvc

            ft = bm.faces.new((outer_grid[-1][ia], outer_grid[-1][nia], inner_grid[-1][nia], inner_grid[-1][ia]))
            ft.smooth = True
            for lp, uvc in zip(ft.loops, ((u0, v_scale), (u1, v_scale), (u1, v_scale + 0.015), (u0, v_scale + 0.015))):
                lp[uv_layer].uv = uvc

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Talia_CalfBand_{side_tag}")
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new(f"Talia_CalfBand_{side_tag}", mesh)
        col.objects.link(obj)
        obj.data.materials.append(mat_seam)
        return obj

    return _build_one("L", 1.0), _build_one("R", -1.0)


# ---------------------------------------------------------------------------
# 9. Exact BVH Penetration Audit & Wave 2B/2A/3 Mating Datum Extraction
# ---------------------------------------------------------------------------

def audit_penetrations_and_datums(
    suit_objs: list[bpy.types.Object],
    suit_body: bpy.types.Object,
    outer_bvh: BVHTree,
    body_bvh: BVHTree,
    arm_xs: list[float],
    arm_centers: list[tuple[float, float]],
    leg_zs: list[float],
    leg_table: list[tuple[float, float, float, float]],
    tape_stats: dict,
) -> dict:
    """Compute exact vertex + 5x5 bilinear face-sample BVH clearances vs 00_base_body & Wave 2B datums."""
    # Build combined suit BVH for Wave 2B exterior slice measurements
    suit_all_bvh = cu.build_bvh_from_objects(suit_objs, evaluated=False)

    # 1. Per-object & combined penetration audit vs 00_base_body (verts + 5x5 bilinear face samples)
    total_pen_verts = 0
    total_pen_face_samples = 0
    min_vert_clr_mm = 999.0
    min_face_clr_mm = 999.0
    per_obj_audit: dict[str, dict] = {}
    mesh_stats: dict[str, dict] = {}

    for obj in suit_objs:
        mw = obj.matrix_world
        pen_v = 0
        min_v_mm = 999.0
        for v in obj.data.vertices:
            wp = mw @ v.co
            loc, nrm, _, _ = body_bvh.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            sd_mm = (wp - loc).dot(nrm.normalized()) * 1000.0
            if sd_mm < min_v_mm:
                min_v_mm = sd_mm
            if sd_mm < 0.0:
                pen_v += 1

        # 5x5 bilinear face samples on quads/tris
        pen_f = 0
        min_f_mm = 999.0
        verts = obj.data.vertices
        for poly in obj.data.polygons:
            vids = list(poly.vertices)
            if len(vids) == 4:
                p0, p1, p2, p3 = (mw @ verts[k].co for k in vids)
                for iu in range(5):
                    u = iu / 4.0
                    a = p0.lerp(p1, u)
                    b = p3.lerp(p2, u)
                    for iv in range(5):
                        v_t = iv / 4.0
                        sp = a.lerp(b, v_t)
                        loc, nrm, _, _ = body_bvh.find_nearest(sp)
                        if loc is not None and nrm is not None:
                            sd_mm = (sp - loc).dot(nrm.normalized()) * 1000.0
                            if sd_mm < min_f_mm:
                                min_f_mm = sd_mm
                            if sd_mm < 0.0:
                                pen_f += 1

        total_pen_verts += pen_v
        total_pen_face_samples += pen_f
        min_vert_clr_mm = min(min_vert_clr_mm, min_v_mm)
        min_face_clr_mm = min(min_face_clr_mm, min_f_mm)
        per_obj_audit[obj.name] = {
            "pen_verts": pen_v,
            "min_vert_clr_mm": round(min_v_mm, 3),
            "pen_5x5_face_samples": pen_f,
            "min_5x5_face_clr_mm": round(min_f_mm, 3),
        }

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        mesh_stats[obj.name] = {
            "verts": len(bm.verts),
            "polys": len(bm.faces),
            "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
            "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
            "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
            "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
            "zero_area_faces": sum(1 for f in bm.faces if f.calc_area() <= 1e-8),
            "loose_verts": sum(1 for v in bm.verts if not v.link_edges),
            "materials": [s.material.name for s in obj.material_slots if s.material],
            "scale": [round(float(s), 6) for s in obj.scale],
        }
        bm.free()

    # 2. Exact X=0.000000 Symmetry Bands
    all_pts = [o.matrix_world @ v.co for o in suit_objs for v in o.data.vertices]
    bbox_min_x = min(p.x for p in all_pts)
    bbox_max_x = max(p.x for p in all_pts)
    sym_bands = {}
    for bname, pred in (
        ("FullSuit", lambda p: True),
        ("NeckCollar (Z>1.39)", lambda p: p.z > 1.39 and abs(p.x) < 0.12),
        ("Sleeves/Wrists (|X|>0.40)", lambda p: abs(p.x) > 0.40),
        ("Torso (Z 0.90..1.25)", lambda p: 0.90 <= p.z <= 1.25 and abs(p.x) < 0.25),
        ("Legs/CalfBands (Z<0.40)", lambda p: p.z < 0.40),
    ):
        xs = [p.x for p in all_pts if pred(p)]
        if xs:
            sym_bands[bname] = {
                "min_x": round(min(xs), 6),
                "max_x": round(max(xs), 6),
                "mid_x": round(0.5 * (min(xs) + max(xs)), 6),
            }

    # 3. Wave 2B Datum: `suit_shoulder_outer_top_z` + 10-point shoulder top profile (`X = 0.07..0.22`)
    sh_xs = [0.07 + i * ((0.22 - 0.07) / 9.0) for i in range(10)]
    sh_profile: list[dict] = []
    for x in sh_xs:
        best_z = 0.0
        best_y = 0.0
        for yy in [(-0.04 + k * 0.01) for k in range(12)]:
            h, _, _, _ = suit_all_bvh.ray_cast(Vector((x, yy, 1.52)), Vector((0.0, 0.0, -1.0)), 0.26)
            if h is not None and h.z > best_z:
                best_z = h.z
                best_y = yy
        sh_profile.append({
            "x_m": round(x, 5),
            "top_z_m": round(best_z, 5),
            "crest_y_m": round(best_y, 5),
        })
    suit_shoulder_outer_top_z = round(max(p["top_z_m"] for p in sh_profile if 0.095 <= p["x_m"] <= 0.22), 5)

    # 4. Wave 2B Datum: `suit_torso_outer_slices` (`Z = 0.85..1.40`, front -Y, back +Y, side +-X)
    torso_slice_zs = [round(0.85 + i * 0.025, 4) for i in range(23)]  # 0.850..1.400 every 2.5 cm!
    torso_outer_slices: list[dict] = []
    for z in torso_slice_zs:
        fy = 1.0
        by = -1.0
        lx = 0.0
        rx = 0.0
        for xx in [(-0.16 + k * 0.02) for k in range(17)]:
            hf, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, -0.45, z)), Vector((0.0, 1.0, 0.0)), 0.55)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.06, -0.03, 0.0, 0.03, 0.06):
            hl, _, _, _ = suit_all_bvh.ray_cast(Vector((0.40, yy, z)), Vector((-1.0, 0.0, 0.0)), 0.42)
            if hl is not None and abs(hl.x) < 0.28:
                lx = max(lx, hl.x)
            hr, _, _, _ = suit_all_bvh.ray_cast(Vector((-0.40, yy, z)), Vector((1.0, 0.0, 0.0)), 0.42)
            if hr is not None and abs(hr.x) < 0.28:
                rx = min(rx, hr.x)
        entry = {
            "z_m": z,
            "front_neg_y_m": round(fy, 5),
            "back_pos_y_m": round(by, 5),
            "half_depth_y_m": round(0.5 * (by - fy), 5),
            "center_y_m": round(0.5 * (by + fy), 5),
        }
        if lx > 0.01:
            entry["left_pos_x_m"] = round(lx, 5)
            entry["right_neg_x_m"] = round(rx, 5)
            entry["half_width_x_m"] = round(0.5 * (lx - rx), 5)
        torso_outer_slices.append(entry)

    # 5. Wave 2B Datum: `suit_waist_belt_slices` (`Z = 0.86..0.98`, detailed for 04 belt & LEFT pouch!)
    waist_zs = [round(0.86 + i * 0.015, 4) for i in range(9)]  # 0.860..0.980
    waist_belt_slices: list[dict] = []
    for z in waist_zs:
        fy = 1.0
        by = -1.0
        lx = 0.0
        rx = 0.0
        for xx in [(-0.18 + k * 0.02) for k in range(19)]:
            hf, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, -0.45, z)), Vector((0.0, 1.0, 0.0)), 0.55)
            if hf is not None:
                fy = min(fy, hf.y)
            hb, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, 0.45, z)), Vector((0.0, -1.0, 0.0)), 0.55)
            if hb is not None:
                by = max(by, hb.y)
        for yy in (-0.06, -0.03, 0.0, 0.03, 0.06):
            hl, _, _, _ = suit_all_bvh.ray_cast(Vector((0.40, yy, z)), Vector((-1.0, 0.0, 0.0)), 0.42)
            if hl is not None:
                lx = max(lx, hl.x)
            hr, _, _, _ = suit_all_bvh.ray_cast(Vector((-0.40, yy, z)), Vector((1.0, 0.0, 0.0)), 0.42)
            if hr is not None:
                rx = min(rx, hr.x)
        cy = 0.5 * (fy + by)
        # 24-point polar outer ring around waist for ultra-exact 04 waist belt fitting!
        polar_ring = []
        for k in range(24):
            ang = (2.0 * math.pi * k) / 24.0
            d = Vector((math.cos(ang), math.sin(ang), 0.0))
            h, _, _, _ = suit_all_bvh.ray_cast(Vector((0.0, cy, z)) + d * 0.35, -d, 0.35)
            if h is not None:
                polar_ring.append([round(h.x, 5), round(h.y, 5)])
        waist_belt_slices.append({
            "z_m": z,
            "front_neg_y_m": round(fy, 5),
            "back_pos_y_m": round(by, 5),
            "left_pos_x_m": round(lx, 5),
            "right_neg_x_m": round(rx, 5),
            "half_width_x_m": round(0.5 * (lx - rx), 5),
            "half_depth_y_m": round(0.5 * (by - fy), 5),
            "center_y_m": round(cy, 5),
            "outer_ring_xy_m": polar_ring,
        })

    # 6. Wave 2B Datum: `suit_right_hip_pelican_profile` (`X < 0`, `Z = 0.60..0.92`, matte-black Pelican case!)
    pelican_zs = [round(0.60 + i * 0.02, 4) for i in range(17)]  # 0.60..0.92 every 2 cm
    pelican_profile: list[dict] = []
    for z in pelican_zs:
        min_x = 0.0
        min_x_y = 0.0
        fy_r = 1.0
        by_r = -1.0
        outer_x_by_y: dict[str, float] = {}
        for yy in (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09):
            hr, _, _, _ = suit_all_bvh.ray_cast(Vector((-0.42, yy, z)), Vector((1.0, 0.0, 0.0)), 0.42)
            if hr is not None and hr.x < 0.0:
                outer_x_by_y[f"{yy:+.2f}"] = round(hr.x, 5)
                if hr.x < min_x:
                    min_x = hr.x
                    min_x_y = yy
        for xx in (-0.06, -0.10, -0.14, -0.18, -0.21):
            hf, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, -0.40, z)), Vector((0.0, 1.0, 0.0)), 0.45)
            if hf is not None:
                fy_r = min(fy_r, hf.y)
            hb, _, _, _ = suit_all_bvh.ray_cast(Vector((xx, 0.40, z)), Vector((0.0, -1.0, 0.0)), 0.45)
            if hb is not None:
                by_r = max(by_r, hb.y)
        pelican_profile.append({
            "z_m": z,
            "right_outer_min_x_m": round(min_x, 5),
            "crest_y_at_min_x_m": round(min_x_y, 5),
            "right_front_neg_y_m": round(fy_r, 5),
            "right_back_pos_y_m": round(by_r, 5),
            "outer_x_by_y_m": outer_x_by_y,
        })

    # 7. Wrist Cuff & Duct-Tape Inner Radius Datums (for 03_nitrile_gloves!)
    cy_w, cz_w = _interp_1d_tuple(arm_xs, arm_centers, SLEEVE_CUFF_END_X)
    wrist_rim_pts = [v.co for v in suit_body.data.vertices if v.co.x > 0.648]
    # Measure exact inner opening rays from wrist axis outward to inner wall of Talia_TyvekSuit_Body
    w_in_rs = []
    w_in_ys = []
    w_in_zs = []
    for k in range(36):
        ang = (2.0 * math.pi * k) / 36.0
        d = Vector((0.0, math.cos(ang), math.sin(ang)))
        h, _, _, dist = suit_all_bvh.ray_cast(Vector((WRIST_TAPE_X1, cy_w, cz_w)), d, 0.10)
        if h is not None and dist is not None:
            w_in_rs.append(dist)
            w_in_ys.append(abs(h.y - cy_w))
            w_in_zs.append(abs(h.z - cz_w))
    wrist_tape_inner_r = {
        "x_ref_m": WRIST_TAPE_X1,
        "center_yz_m": [round(cy_w, 5), round(cz_w, 5)],
        "inner_r_min_m": round(min(w_in_rs), 5) if w_in_rs else tape_stats["inner_r_min_m"],
        "inner_r_avg_m": round(sum(w_in_rs) / len(w_in_rs), 5) if w_in_rs else tape_stats["inner_r_avg_m"],
        "inner_ry_m": round(max(w_in_ys), 5) if w_in_ys else 0.027,
        "inner_rz_m": round(max(w_in_zs), 5) if w_in_zs else 0.023,
        "tape_outer_r_avg_m": tape_stats["outer_r_avg_m"],
    }

    # 8. Calf Bottom Inner Opening & Lower Inner Slices (for 06_hazmat_boots!)
    calf_lower_inner_slices: list[dict] = []
    for z in (0.152, 0.160, 0.170, 0.180):
        cx_l, cy_l, _, _ = _interp_1d_tuple(leg_zs, leg_table, z)
        orig = Vector((cx_l, cy_l, z))
        xp_h, _, _, xp_d = suit_all_bvh.ray_cast(orig, Vector((1, 0, 0)), 0.14)
        xm_h, _, _, xm_d = suit_all_bvh.ray_cast(orig, Vector((-1, 0, 0)), 0.14)
        yp_h, _, _, yp_d = suit_all_bvh.ray_cast(orig, Vector((0, 1, 0)), 0.14)
        ym_h, _, _, ym_d = suit_all_bvh.ray_cast(orig, Vector((0, -1, 0)), 0.14)
        in_rx = 0.5 * ((xp_d or 0.044) + (xm_d or 0.044))
        in_ry = 0.5 * ((yp_d or 0.050) + (ym_d or 0.050))
        c_x = cx_l + 0.5 * ((xp_d or 0.044) - (xm_d or 0.044))
        c_y = cy_l + 0.5 * ((yp_d or 0.050) - (ym_d or 0.050))
        calf_lower_inner_slices.append({
            "z_m": z,
            "center_xy_left_m": [round(c_x, 5), round(c_y, 5)],
            "inner_rx_m": round(in_rx, 5),
            "inner_ry_m": round(in_ry, 5),
        })

    # 9. Neck Collar Profile (for 01_head_goggles_n95_hood!)
    neck_pts = [o.matrix_world @ v.co for o in suit_objs for v in o.data.vertices if (o.matrix_world @ v.co).z > 1.405 and abs((o.matrix_world @ v.co).x) < 0.10]
    neck_top_z = max(p.z for p in neck_pts) if neck_pts else NECK_TOP_BACK_Z
    neck_profile = {
        "top_z_m": round(neck_top_z, 5),
        "front_top_z_m": NECK_TOP_FRONT_Z,
        "back_top_z_m": NECK_TOP_BACK_Z,
        "outer_half_x_m": round(max(abs(p.x) for p in neck_pts), 5) if neck_pts else 0.062,
        "front_min_y_m": round(min(p.y for p in neck_pts), 5) if neck_pts else -0.048,
        "back_max_y_m": round(max(p.y for p in neck_pts), 5) if neck_pts else 0.066,
    }

    # 10. Material Audit (strictly suit_objs materials saved into tyvek_hazmat_suit.blend)
    used_mats = []
    seen_mat_names = set()
    for o in suit_objs:
        for slot in o.material_slots:
            if slot.material and slot.material.name not in seen_mat_names:
                used_mats.append(slot.material)
                seen_mat_names.add(slot.material.name)
    mat_audit = {}
    for m in sorted(used_mats, key=lambda x: x.name):
        nt = getattr(m, "node_tree", None)
        if nt is None:
            continue
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                mat_audit[m.name] = {
                    "sheen_weight": round(float(node.inputs["Sheen Weight"].default_value), 4),
                    "roughness_default": round(float(node.inputs["Roughness"].default_value), 4),
                    "coat_roughness": round(float(node.inputs["Coat Roughness"].default_value), 4),
                    "metallic": round(float(node.inputs["Metallic"].default_value), 4),
                    "emission_sampling": getattr(m.cycles, "emission_sampling", "N/A"),
                }

    return {
        "part": "02_tyvek_hazmat_suit",
        "collection": COL_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "native_tiled_uv0": {
            "tyvek_suit_tile_m": TYVEK_TILE_M,
            "tyvek_seam_tile_m": SEAM_TILE_M,
            "duct_tape_tile_m": TAPE_TILE_M,
            "grime_color_attribute": GRIME_ATTR,
            "grime_channels": {
                "R": "earthy_mud_grime_#68645B",
                "G": "fold_seam_elastic_ao",
                "B": "papery_fold_crest_lift",
            },
        },
        # Required Wave 2B & Wave 2A/3 top-level mating datums
        "suit_shoulder_outer_top_z": suit_shoulder_outer_top_z,
        "suit_shoulder_outer_top_profile": sh_profile,
        "suit_torso_outer_slices": torso_outer_slices,
        "suit_waist_belt_slices": waist_belt_slices,
        "suit_right_hip_pelican_profile": pelican_profile,
        "wrist_tape_x_span_m": [WRIST_TAPE_X0, WRIST_TAPE_X1],
        "wrist_tape_end_x": WRIST_TAPE_X1,
        "sleeve_cuff_end_x": SLEEVE_CUFF_END_X,
        "wrist_tape_inner_r": wrist_tape_inner_r,
        "calf_band_z_span_m": [CALF_BAND_Z0, CALF_BAND_Z1],
        "calf_bottom_z": CALF_BOT_Z,
        "calf_bottom_inner_rx": calf_lower_inner_slices[0]["inner_rx_m"],
        "calf_bottom_inner_ry": calf_lower_inner_slices[0]["inner_ry_m"],
        "calf_bottom_center_xy_left": calf_lower_inner_slices[0]["center_xy_left_m"],
        "calf_lower_inner_slices_m": calf_lower_inner_slices,
        "neck_collar_top_z": neck_profile["top_z_m"],
        "neck_collar_outer_profile": neck_profile,
        "clearances_vs_base_body_mm": {
            "total_base_body_pen_verts": total_pen_verts,
            "total_base_body_pen_5x5_face_samples": total_pen_face_samples,
            "min_vert_clearance_mm": round(min_vert_clr_mm, 3),
            "min_5x5_face_clearance_mm": round(min_face_clr_mm, 3),
            "per_object": per_obj_audit,
        },
        "symmetry_audit": {
            "bbox_min_x_m": round(bbox_min_x, 6),
            "bbox_max_x_m": round(bbox_max_x, 6),
            "bbox_x_mid_m": round(0.5 * (bbox_min_x + bbox_max_x), 6),
            "bands_m": sym_bands,
        },
        "materials_audit": mat_audit,
        "totals": {
            "objects": len(suit_objs),
            "verts": sum(s["verts"] for s in mesh_stats.values()),
            "polys": sum(s["polys"] for s in mesh_stats.values()),
            "non_manifold_edges": sum(s["non_manifold_edges"] for s in mesh_stats.values()),
            "zero_area_faces": sum(s["zero_area_faces"] for s in mesh_stats.values()),
            "loose_verts": sum(s["loose_verts"] for s in mesh_stats.values()),
        },
        "mesh_stats": mesh_stats,
    }


# ---------------------------------------------------------------------------
# 10. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    cu.reset_scene(enable_extensions=False)
    col = cu.ensure_collection(COL_NAME)

    mats = create_materials()
    bb_obj, body_bvh, body_left_bvh, _bb_meta = load_base_body()

    arm_xs, arm_centers = sample_arm_axis_table(body_bvh)
    leg_zs, leg_table = sample_leg_axis_table(body_left_bvh)
    torso_zs, torso_table = sample_torso_envelope_table(body_bvh)

    # 1. Unified watertight pure-quad Tyvek coverall body
    suit_body, outer_bvh, body_info = build_coverall_body(
        bb_obj,
        body_bvh,
        arm_xs,
        arm_centers,
        leg_zs,
        leg_table,
        torso_zs,
        torso_table,
        mats["tyvek_suit"],
        col,
    )
    print(f"[suit] Built Talia_TyvekSuit_Body: {body_info}")

    # 2. Front storm-flap zipper placket, fly bar-tack, horizontal chest seam, raglan/sleeve/back seams, collar & leg outseams
    seam_objs = build_front_placket_and_seams(
        outer_bvh,
        body_bvh,
        arm_xs,
        arm_centers,
        mats["tyvek_suit"],
        mats["tyvek_seam"],
        col,
    )

    # 3. Crinkled silver-grey duct tape wrist seals (L & R)
    tape_l, tape_r, tape_stats = build_wrist_duct_tape(
        outer_bvh,
        body_bvh,
        arm_xs,
        arm_centers,
        mats["duct_tape"],
        col,
    )

    # 4. Elasticated gathered calf bands (L & R)
    calf_l, calf_r = build_calf_elastic_bands(
        outer_bvh,
        body_bvh,
        leg_zs,
        leg_table,
        mats["tyvek_seam"],
        col,
    )

    suit_objs = [suit_body] + seam_objs + [tape_l, tape_r, calf_l, calf_r]

    # Clean hygiene pass on every mesh (preserve exact topology & apply scale=(1,1,1))
    for obj in suit_objs:
        cu.link_to_collection(obj, col)
        cu._activate_single(obj)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # Smooth organic cloth shading on suit body; 42 deg smooth-by-angle on beveled placket/seams/tape
        if obj == suit_body:
            for p in obj.data.polygons:
                p.use_smooth = True
        else:
            cu.apply_smooth_by_angle(obj, angle_deg=42.0, weighted_normal=False)

    # Audit clearances vs read-only base body & extract all Wave 2B/2A/3 mating datums
    meta = audit_penetrations_and_datums(
        suit_objs,
        suit_body,
        outer_bvh,
        body_bvh,
        arm_xs,
        arm_centers,
        leg_zs,
        leg_table,
        tape_stats,
    )

    # Remove read-only base body & purge ALL orphans BEFORE saving clean isolated part .blend!
    bb_mesh = bb_obj.data
    bpy.data.objects.remove(bb_obj, do_unlink=True)
    if bb_mesh.users == 0:
        bpy.data.meshes.remove(bb_mesh)
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Pack all external images cleanly
    bpy.ops.file.pack_all()

    # Re-enforce PBR invariants across all remaining materials
    for m in bpy.data.materials:
        cu.enforce_pbr_invariants(m)

    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[suit] Saved {OUT_BLEND} | objs={meta['totals']['objects']} "
        f"verts={meta['totals']['verts']} polys={meta['totals']['polys']} "
        f"nm={meta['totals']['non_manifold_edges']} za={meta['totals']['zero_area_faces']} "
        f"pen_v={meta['clearances_vs_base_body_mm']['total_base_body_pen_verts']} "
        f"pen_5x5={meta['clearances_vs_base_body_mm']['total_base_body_pen_5x5_face_samples']} "
        f"x_mid={meta['symmetry_audit']['bbox_x_mid_m']}"
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
