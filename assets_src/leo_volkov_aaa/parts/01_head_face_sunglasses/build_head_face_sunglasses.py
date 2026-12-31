"""Build Wave 2A PART_HEAD_FACE_SUNGLASSES — #03 Leo 'Ghost' Volkov (1.82 m).

Builds all modular head/face/hair/eyewear meshes inside PART_HEAD_FACE_SUNGLASSES:
  1. Leo_HeadFaceNeck: Extracted from 00_base_body/base_body.blend (read-only), cleanly sliced at
     lower-neck boundary Z=1.496 m + symmetric collar taper (tucked deeply inside
     02_turtleneck_sweater_sleeves high collar Z~1.52-1.595 m), sculpted symmetrically (X=0.000)
     into Leo's lean athletic Slavic male portrait likeness, with 2K 3D-space PBR facial pores,
     subtle 1-day stubble shadow, 100% clean rear neck/scalp, and continuous high-skin-fade undercoat.
  2. Leo_Eyes, Leo_Teeth, Leo_Tongue: Multi-layer eyes with refined Slavic steel-grey-hazel iris
     (slot 0) and glTF-native dark-alpha cornea (slot 1: BC=(0,0,0,1), Alpha=0.03, Rough=0.045,
     Coat=1.0, CoatRough=0.045, BLENDED).
  3. Leo_Eyebrows & Leo_Eyelashes: Skin-hugging (<=0.55 mm) organic feathered brow cards (rows=10,
     cols=24) and short masculine upper lashes sitting cleanly behind the sunglasses with 0 clip.
  4. Leo_BuzzHairCap & Leo_BuzzHairTufts: Tight cropped dark-brown (#332921) military buzz-fade
     (~9 mm plush top volume reaching buzzcut_target_crown_z ~ 1.830 m, alpha-feathered seamless
     taper into high skin fade along temples/ears/nape with ZERO bowl step, matte roughness >= 0.74,
     Coat=0.0, sheen=0.0) + soft color-matched alpha micro-tufts along crown silhouette & hairline.
  5. Leo_Sunglasses_Frame, Leo_Sunglasses_Lens_L, Leo_Sunglasses_Lens_R: Unified single-chassis
     wrap-around matte-black ballistic tactical sunglasses (Oakley SI / ESS Crossbow sleek
     rectangular-wrap style) with continuous straight-swept brow bar, seamless integrated nasal arch,
     sculpted soft rubber nose pads (slot 1), straight horizontal side temple arms resting cleanly
     over the top of BOTH ears into matte rubberized ear-sock tips (slot 1) subtly visible in
     back.jpg, and curved glossy smoke-black polarized polycarbonate lenses (glTF-native Principled
     BSDF, Rough=0.048, Coat=1.0, CoatRough=0.048, Alpha=0.92, BLENDED).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/leo_volkov_aaa/parts/01_head_face_sunglasses/build_head_face_sunglasses.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BLUEPRINT_PATH = ASSET_DIR / "blueprint.json"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "head_face_sunglasses.blend"
OUT_META = PART_DIR / "metadata.json"

MPFB_DATA = Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data")
MPFB_SKIN_PNG = MPFB_DATA / "skins" / "young_caucasian_male2" / "young_lightskinned_male_diffuse2.png"
MPFB_EYE_PNG = MPFB_DATA / "eyes" / "materials" / "grey_eye.png"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import common_utils  # noqa: E402

sys.path.insert(0, str(PART_DIR))
import generate_head_textures  # noqa: E402

MIN_ROUGHNESS = 0.045
TEX_SIZE = 2048
CAP_TEX_SIZE = 1024


def _clamp_r(val: float) -> float:
    return max(MIN_ROUGHNESS, min(0.99, float(val)))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _gauss3(ax: float, y: float, z: float, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> float:
    dx = (ax - cx) / sx
    dy = (y - cy) / sy
    dz = (z - cz) / sz
    d2 = dx * dx + dy * dy + dz * dz
    if d2 > 14.0:
        return 0.0
    return math.exp(-d2)


def _hex_to_lin(hex_str: str) -> Tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


# ---------------------------------------------------------------------------
# 1. Load Base Body Objects & Extract Clean Head / Neck Bust
# ---------------------------------------------------------------------------

def _load_part_objects(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    """Append Leo_BaseBody, Leo_Eyes, Leo_Teeth, Leo_Tongue from 00_base_body/base_body.blend (read-only)."""
    wanted = ("Leo_BaseBody", "Leo_Eyes", "Leo_Teeth", "Leo_Tongue")
    with bpy.data.libraries.load(str(BASE_BLEND), link=False) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects if n in wanted]
    objs: Dict[str, bpy.types.Object] = {}
    for o in data_to.objects:
        if o is None:
            continue
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        o.parent = None
        col.objects.link(o)
        objs[o.name] = o
    for nm in wanted:
        if nm not in objs:
            raise RuntimeError(f"Missing expected object '{nm}' in {BASE_BLEND}")
    return objs


def _extract_head_neck_collar(body_obj: bpy.types.Object) -> Tuple[bpy.types.Object, int]:
    """Extract symmetric head, ears & neck tucked cleanly inside 02_turtleneck_sweater_sleeves collar."""
    body_obj.name = "Leo_HeadFaceNeck"
    body_obj.data.name = "Leo_HeadFaceNeck_Mesh"

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Clean planar bust cut at Z=1.498 m + compact symmetric trap/back cuts (clean bust silhouette,
    # zero paper-like lower trap wings, and ~10 cm deep overlap inside turtleneck collar Z~1.52-1.595 m!)
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 1.500)), Vector((0.0, 0.0, -1.0))),
        (Vector((0.086, 0.0, 1.524)), Vector((0.94, 0.0, -0.34)).normalized()),
        (Vector((-0.086, 0.0, 1.524)), Vector((-0.94, 0.0, -0.34)).normalized()),
        (Vector((0.0, 0.056, 1.518)), Vector((0.0, 0.85, -0.52)).normalized()),
    ):
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-5,
            plane_co=plane_co,
            plane_no=plane_no,
            use_snap_center=False,
            clear_outer=True,
            clear_inner=False,
        )
    bm.faces.ensure_lookup_table()
    crown_f = max(bm.faces, key=lambda f: f.calc_center_median().z)
    vis = {crown_f}
    stack = [crown_f]
    while stack:
        cf = stack.pop()
        for e in cf.edges:
            for nf in e.link_faces:
                if nf not in vis:
                    vis.add(nf)
                    stack.append(nf)
    del_faces = [f for f in bm.faces if f not in vis]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    # Gentle radial tuck (-1.8 mm) strictly below Z=1.525 m so lower bust sits comfortably inside turtleneck
    neck_c = Vector((0.0, -0.008, 1.505))
    for v in bm.verts:
        if v.co.z < 1.525:
            t = _smoothstep(1.525, 1.498, v.co.z)
            dxy = Vector((v.co.x - neck_c.x, v.co.y - neck_c.y, 0.0))
            if dxy.length > 0.025:
                v.co.x -= dxy.normalized().x * 0.0018 * t
                v.co.y -= dxy.normalized().y * 0.0018 * t

    bm.edges.ensure_lookup_table()
    b_edges = [e for e in bm.edges if e.is_boundary]
    uv_layer = bm.loops.layers.uv.active
    b_set = set(b_edges)
    ev_seen = set()
    cap_count = 0
    neutral_uv = Vector((0.06, 0.90))
    for e in b_edges:
        if e in ev_seen:
            continue
        loop_edges = []
        st = [e]
        ev_seen.add(e)
        while st:
            ce = st.pop()
            loop_edges.append(ce)
            for v in ce.verts:
                for ne in v.link_edges:
                    if ne in b_set and ne not in ev_seen:
                        ev_seen.add(ne)
                        st.append(ne)
        adj: Dict[int, List[bmesh.types.BMVert]] = {}
        for ce in loop_edges:
            v0, v1 = ce.verts
            adj.setdefault(v0.index, []).append(v1)
            adj.setdefault(v1.index, []).append(v0)
        start_v = loop_edges[0].verts[0]
        ring = [start_v]
        prev = None
        cur = start_v
        for _ in range(len(loop_edges) + 2):
            nxts = [nv for nv in adj[cur.index] if nv != prev]
            if not nxts:
                break
            nxt = nxts[0]
            if nxt == start_v:
                break
            ring.append(nxt)
            prev, cur = cur, nxt
        if len(ring) < 3:
            continue
        centroid = sum((v.co for v in ring), Vector()) / float(len(ring))
        inset_ring = [bm.verts.new(v.co.lerp(centroid, 0.22) + Vector((0.0, 0.0, 0.003))) for v in ring]
        center_v = bm.verts.new(centroid + Vector((0.0, 0.0, 0.006)))
        n = len(ring)
        for i in range(n):
            ni = (i + 1) % n
            try:
                fq = bm.faces.new((ring[i], ring[ni], inset_ring[ni], inset_ring[i]))
                if uv_layer:
                    for lp in fq.loops:
                        lp[uv_layer].uv = neutral_uv.copy()
                ft = bm.faces.new((inset_ring[i], inset_ring[ni], center_v))
                if uv_layer:
                    for lp in ft.loops:
                        lp[uv_layer].uv = neutral_uv.copy()
            except ValueError:
                pass
        cap_count += 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(body_obj.data)
    bm.free()
    body_obj.data.update()

    vg_spine2 = body_obj.vertex_groups.get("mixamorig:Spine2") or body_obj.vertex_groups.new(name="mixamorig:Spine2")
    unweighted = [v.index for v in body_obj.data.vertices if not any(g.weight > 1e-5 for g in v.groups)]
    if unweighted:
        vg_spine2.add(unweighted, 1.0, "REPLACE")

    print(f"[head_shades] Extracted Leo_HeadFaceNeck: verts={len(body_obj.data.vertices)} polys={len(body_obj.data.polygons)} caps={cap_count}")
    return body_obj, cap_count


# ---------------------------------------------------------------------------
# 2. Symmetric Slavic Facial Likeness Refinement
# ---------------------------------------------------------------------------

def _refine_facial_anatomy(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object) -> Dict[str, List[float]]:
    """Sculpt lean athletic Slavic male facial planes symmetrically (X=0.000, bare crown Z=1.820 m)."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    eye_center_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_front_y = min(v.y for v in l_eye)
    cornea_r = max((v - eye_center_l).length for v in l_eye if v.y <= eye_center_l.y)
    ec_x, ec_y, ec_z = eye_center_l.x, eye_center_l.y, eye_center_l.z

    mesh = head_obj.data
    mw = head_obj.matrix_world
    mwi = mw.inverted_safe()

    for v in mesh.vertices:
        p = mw @ v.co
        x, y, z = p.x, p.y, p.z
        ax = abs(x)
        sx = 1.0 if x > 1e-6 else (-1.0 if x < -1e-6 else 0.0)
        dx = dy = dz = 0.0

        d_eye = (Vector((ax, y, z)) - eye_center_l).length
        lid_protect = _smoothstep(cornea_r + 0.0015, cornea_r + 0.0080, d_eye) if y < ec_y - 0.004 and 1.686 < z < 1.720 else 1.0

        # 1. Strong athletic Slavic supraorbital brow ridge
        brow_w = _gauss3(ax, y, z, 0.030, -0.136, 1.723, 0.032, 0.025, 0.011) * _smoothstep(-0.104, -0.128, y)
        dy -= 0.0022 * brow_w
        dz -= 0.0007 * brow_w

        # Calm focused upper eyelid & firm lower lid behind lenses
        ulid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.012, ec_z + 0.006, 0.015, 0.011, 0.0055) * _smoothstep(-0.120, -0.128, y)
        dz -= 0.0012 * ulid_w
        llid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.012, ec_z - 0.006, 0.014, 0.011, 0.0045) * _smoothstep(-0.120, -0.128, y)
        dz += 0.0007 * llid_w

        # 2. Straight crisp masculine Slavic nose bridge + clean athletic tip (matching left_profile.jpg!)
        bridge_w = _gauss3(ax, y, z, 0.000, -0.146, 1.688, 0.011, 0.022, 0.022) * _smoothstep(-0.120, -0.138, y)
        dy -= 0.0014 * bridge_w
        bridge_sq = _gauss3(ax, y, z, 0.0075, -0.145, 1.686, 0.0065, 0.018, 0.020) * _smoothstep(-0.122, -0.138, y)
        dx += 0.0009 * bridge_sq * sx
        tip_w = _gauss3(ax, y, z, 0.000, -0.160, 1.659, 0.012, 0.018, 0.012) * _smoothstep(-0.134, -0.152, y)
        dy -= 0.0008 * tip_w
        dz -= 0.0006 * tip_w
        tip_sq = _gauss3(ax, y, z, 0.0085, -0.156, 1.658, 0.008, 0.014, 0.010) * _smoothstep(-0.136, -0.150, y)
        dx += 0.0012 * tip_sq * sx
        ala_w = _gauss3(ax, y, z, 0.0180, -0.144, 1.651, 0.0095, 0.014, 0.009) * _smoothstep(-0.124, -0.138, y)
        dx += 0.0014 * ala_w * sx

        # 3. Athletic Slavic cheekbones + subtle lean sub-malar hollow
        zyg_w = _gauss3(ax, y, z, 0.053, -0.098, 1.678, 0.020, 0.025, 0.014) * _smoothstep(-0.058, -0.090, y) * lid_protect
        dx += 0.0028 * zyg_w * sx
        dy -= 0.0020 * zyg_w
        hollow_w = _gauss3(ax, y, z, 0.046, -0.092, 1.636, 0.016, 0.023, 0.016) * _smoothstep(-0.060, -0.092, y)
        dx -= 0.0022 * hollow_w * sx
        dy += 0.0008 * hollow_w

        # 4. Firm stoic closed mouth (slightly wider athletic mouth corners matching front.jpg!)
        llip_close = _gauss3(ax, y, z, 0.000, -0.141, 1.620, 0.024, 0.010, 0.0052) * _smoothstep(-0.131, -0.138, y)
        dy -= 0.0017 * llip_close
        dz += 0.0007 * llip_close
        mcorner_w = _gauss3(ax, y, z, 0.026, -0.132, 1.625, 0.010, 0.012, 0.007) * _smoothstep(-0.118, -0.129, y)
        dx += 0.0018 * mcorner_w * sx
        dz -= 0.0003 * mcorner_w

        # 5. Crisp angular Slavic jawline (gonion) + defined masculine chin with subtle vertical plane
        gon_w = _gauss3(ax, y, z, 0.057, -0.062, 1.610, 0.022, 0.030, 0.020) * _smoothstep(-0.024, -0.052, y)
        dx += 0.0038 * gon_w * sx
        dz -= 0.0018 * gon_w
        jaw_mid_w = _gauss3(ax, y, z, 0.040, -0.098, 1.592, 0.019, 0.024, 0.016) * _smoothstep(-0.068, -0.094, y)
        dx += 0.0024 * jaw_mid_w * sx
        dz -= 0.0011 * jaw_mid_w
        chin_w = _gauss3(ax, y, z, 0.000, -0.139, 1.590, 0.021, 0.022, 0.015) * _smoothstep(-0.100, -0.126, y)
        dy -= 0.0026 * chin_w
        dz -= 0.0009 * chin_w
        chin_sq = _gauss3(ax, y, z, 0.017, -0.132, 1.589, 0.011, 0.016, 0.012) * _smoothstep(-0.104, -0.125, y)
        dx += 0.0020 * chin_sq * sx
        dy -= 0.0016 * chin_sq
        chin_cleft = _gauss3(ax, y, z, 0.000, -0.141, 1.588, 0.0045, 0.012, 0.008) * _smoothstep(-0.125, -0.138, y)
        dy += 0.0007 * chin_cleft
        labio_w = _gauss3(ax, y, z, 0.000, -0.139, 1.607, 0.020, 0.012, 0.005) * _smoothstep(-0.122, -0.134, y)
        dy += 0.0013 * labio_w

        # 6. Subtle athletic neck SCM cords & Adam's apple (strictly <= 1.2 mm)
        if 1.560 < z < 1.635 and y < 0.015:
            t_scm = max(0.0, min(1.0, (1.632 - z) / 0.072))
            scm_x = 0.052 - 0.032 * t_scm
            scm_y = -0.005 - 0.058 * t_scm
            scm_w = math.exp(-((ax - scm_x) / 0.011) ** 2 - ((y - scm_y) / 0.015) ** 2) * math.sin(t_scm * math.pi)
            dy -= 0.0011 * scm_w
            dx += 0.0008 * scm_w * sx
        adam_w = _gauss3(ax, y, z, 0.000, -0.076, 1.576, 0.012, 0.014, 0.011) * _smoothstep(-0.052, -0.068, y)
        dy -= 0.0012 * adam_w

        if ax < 1e-5:
            dx = 0.0
        v.co = mwi @ Vector((x + dx, y + dy, z + dz))

    # Post-sculpt safety check strictly against actual outer anterior cornea surface
    pushed = 0
    for v in mesh.vertices:
        p = mw @ v.co
        if p.y < ec_y - 0.008 and 1.690 < p.z < 1.716 and 0.016 < abs(p.x) < 0.047:
            ec = Vector((ec_x if p.x >= 0 else -ec_x, ec_y, ec_z))
            dv = p - ec
            min_r = 0.0138
            if 1e-5 < dv.length < min_r:
                v.co = mwi @ (ec + dv.normalized() * min_r)
                pushed += 1
    mesh.update()

    vs = [mw @ v.co for v in mesh.vertices]

    def fmin_y(pred):
        c = [p for p in vs if pred(p)]
        return min(c, key=lambda p: p.y) if c else Vector((0, 0, 0))

    nose_tip = fmin_y(lambda p: 1.650 < p.z < 1.682 and abs(p.x) < 0.008)
    nose_bridge = fmin_y(lambda p: 1.688 < p.z < 1.706 and abs(p.x) < 0.006)
    subnasale = fmin_y(lambda p: 1.638 < p.z < 1.654 and abs(p.x) < 0.006)
    cleft_cand = [p for p in vs if 1.621 < p.z < 1.628 and abs(p.x) < 0.004 and p.y < -0.125]
    mouth_mid = max(cleft_cand, key=lambda p: p.y) if cleft_cand else fmin_y(lambda p: 1.622 < p.z < 1.628 and abs(p.x) < 0.006)
    chin_front = fmin_y(lambda p: 1.582 < p.z < 1.602 and abs(p.x) < 0.008)
    chin_bottom = min([p for p in vs if 1.560 < p.z < 1.585 and p.y < -0.085 and abs(p.x) < 0.008], key=lambda p: p.z)
    brow_l = fmin_y(lambda p: 1.714 < p.z < 1.732 and 0.020 < p.x < 0.042)
    glabella = fmin_y(lambda p: 1.714 < p.z < 1.732 and abs(p.x) < 0.006)
    crown = max(vs, key=lambda p: p.z)
    ear_pts = [p for p in vs if p.x > 0.075 and 1.650 < p.z < 1.738 and -0.048 < p.y < 0.008]
    jaw_l = max([p for p in vs if 1.590 < p.z < 1.625 and -0.085 < p.y < -0.030], key=lambda p: p.x)
    back_skull = max([p for p in vs if p.z > 1.64], key=lambda p: p.y)

    lm = {
        "crown_bare": [round(c, 5) for c in crown],
        "glabella": [round(c, 5) for c in glabella],
        "brow_L": [round(c, 5) for c in brow_l],
        "eye_L": [round(c, 5) for c in eye_center_l],
        "eye_R": [round(-ec_x, 5), round(ec_y, 5), round(ec_z, 5)],
        "eye_cornea_front_y": round(cornea_front_y, 5),
        "nose_bridge": [round(c, 5) for c in nose_bridge],
        "nose_tip": [round(c, 5) for c in nose_tip],
        "subnasale": [round(c, 5) for c in subnasale],
        "mouth_mid": [round(c, 5) for c in mouth_mid],
        "chin_front": [round(c, 5) for c in chin_front],
        "chin_bottom": [round(c, 5) for c in chin_bottom],
        "jaw_gonion_L": [round(c, 5) for c in jaw_l],
        "ear_L_min": [round(min(p[i] for p in ear_pts), 5) for i in range(3)],
        "ear_L_max": [round(max(p[i] for p in ear_pts), 5) for i in range(3)],
        "back_skull_max_y": [round(c, 5) for c in back_skull],
    }
    print(f"[head_shades] Slavic sculpt done (cornea_nudges={pushed}, bare_crown_z={lm['crown_bare'][2]:.5f})")
    return lm


# ---------------------------------------------------------------------------
# 3. UV Repacking & 3D-World-Space Buffer Rasterizer
# ---------------------------------------------------------------------------

def _repack_head_neck_uvs(head_obj: bpy.types.Object) -> np.ndarray:
    """Keep hm08 island continuity with uniform aspect-preserving repacking into [0.02, 0.98]."""
    mesh = head_obj.data
    uv_layer = mesh.uv_layers.active
    n_loops = len(uv_layer.data)
    orig_uvs = np.empty((n_loops, 2), dtype=np.float32)
    for i, item in enumerate(uv_layer.data):
        orig_uvs[i, 0] = item.uv.x
        orig_uvs[i, 1] = item.uv.y

    head_polys, neck_polys = [], []
    for p in mesh.polygons:
        if min(orig_uvs[li, 0] for li in p.loop_indices) > 0.58:
            head_polys.append(p)
        else:
            neck_polys.append(p)

    h_u = [orig_uvs[li, 0] for p in head_polys for li in p.loop_indices]
    h_v = [orig_uvs[li, 1] for p in head_polys for li in p.loop_indices]
    hu0, hu1, hv0, hv1 = min(h_u), max(h_u), min(h_v), max(h_v)
    h_scale = min(0.415 / max(hu1 - hu0, 1e-5), 0.945 / max(hv1 - hv0, 1e-5))
    h_dst_u0, h_dst_v0 = 0.562, 0.028

    n_u = [orig_uvs[li, 0] for p in neck_polys for li in p.loop_indices]
    n_v = [orig_uvs[li, 1] for p in neck_polys for li in p.loop_indices]
    nu0, nu1, nv0, nv1 = min(n_u), max(n_u), min(n_v), max(n_v)
    n_scale = min(0.505 / max(nu1 - nu0, 1e-5), 0.440 / max(nv1 - nv0, 1e-5))
    n_dst_u0, n_dst_v0 = 0.025, 0.045

    for p in head_polys:
        for li in p.loop_indices:
            uv_layer.data[li].uv.x = h_dst_u0 + (orig_uvs[li, 0] - hu0) * h_scale
            uv_layer.data[li].uv.y = h_dst_v0 + (orig_uvs[li, 1] - hv0) * h_scale

    for p in neck_polys:
        for li in p.loop_indices:
            uv_layer.data[li].uv.x = n_dst_u0 + (orig_uvs[li, 0] - nu0) * n_scale
            uv_layer.data[li].uv.y = n_dst_v0 + (orig_uvs[li, 1] - nv0) * n_scale

    mesh.update()
    return orig_uvs


def _rasterize_uv_buffers(
    obj: bpy.types.Object,
    orig_hm08_uvs: np.ndarray | None,
    size: int = TEX_SIZE,
    skip_transparent_corner: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world pos, world normal, and optional hm08 UV onto (size x size) top-down UV canvas."""
    mesh = obj.data
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()
    uv_data = mesh.uv_layers.active.data

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    hm_map = np.zeros((size, size, 2), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    w_verts = [mw @ v.co for v in mesh.vertices]
    w_nrms = [(nmat @ v.normal).normalized() for v in mesh.vertices]

    def raster_tri(u_pts, v_pts, p_pts, n_pts, h_pts):
        if skip_transparent_corner and max(u_pts) < 0.03 and max(v_pts) < 0.03:
            return
        xs = np.array(u_pts, dtype=np.float32) * (size - 1)
        ys = (1.0 - np.array(v_pts, dtype=np.float32)) * (size - 1)
        x0 = max(0, int(math.floor(float(xs.min()))))
        x1 = min(size - 1, int(math.ceil(float(xs.max()))))
        y0 = max(0, int(math.floor(float(ys.min()))))
        y1 = min(size - 1, int(math.ceil(float(ys.max()))))
        if x1 < x0 or y1 < y0:
            return
        denom = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(denom) < 1e-6:
            return
        inv_d = 1.0 / denom
        gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) * inv_d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.002) & (w1 >= -0.002) & (w2 >= -0.002)
        if not np.any(inside):
            return
        ry, rx = np.nonzero(inside)
        b0 = w0[ry, rx][:, None]
        b1 = w1[ry, rx][:, None]
        b2 = w2[ry, rx][:, None]
        py_i = ry + y0
        px_i = rx + x0
        pos_map[py_i, px_i] = b0 * p_pts[0] + b1 * p_pts[1] + b2 * p_pts[2]
        nn = b0 * n_pts[0] + b1 * n_pts[1] + b2 * n_pts[2]
        nl = np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-8
        nrm_map[py_i, px_i] = nn / nl
        if h_pts is not None:
            hm_map[py_i, px_i] = b0 * h_pts[0] + b1 * h_pts[1] + b2 * h_pts[2]
        mask[py_i, px_i] = True

    for poly in mesh.polygons:
        lis = list(poly.loop_indices)
        vis = list(poly.vertices)
        for k in range(1, len(lis) - 1):
            tri_l = (lis[0], lis[k], lis[k + 1])
            tri_v = (vis[0], vis[k], vis[k + 1])
            h_pts = [orig_hm08_uvs[li] for li in tri_l] if orig_hm08_uvs is not None else None
            raster_tri(
                [uv_data[li].uv.x for li in tri_l],
                [uv_data[li].uv.y for li in tri_l],
                [np.array(w_verts[vi], dtype=np.float32) for vi in tri_v],
                [np.array(w_nrms[vi], dtype=np.float32) for vi in tri_v],
                h_pts,
            )
    return pos_map, nrm_map, hm_map, mask


# ---------------------------------------------------------------------------
# 4. Closed-Manifold Hair Cards (Eyebrows, Eyelashes, Buzz Micro-Tufts)
# ---------------------------------------------------------------------------

def _make_closed_hair_card_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    grid_pts: List[List[Vector]],
    grid_nrms: List[List[Vector]],
    thickness: float = 0.00016,
    rim_uv: Tuple[float, float] = (0.001, 0.001),
    front_only_uv: bool = True,
) -> None:
    """Append a curved closed manifold micro-thin hair card strip (0 non-manifold edges, transparent walls)."""
    rows = len(grid_pts)
    cols = len(grid_pts[0])
    f_verts = [[bm.verts.new(grid_pts[r][c] + grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]
    b_verts = [[bm.verts.new(grid_pts[r][c] - grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for r in range(rows - 1):
        v0, v1 = r / float(rows - 1), (r + 1) / float(rows - 1)
        for c in range(cols - 1):
            u0, u1 = c / float(cols - 1), (c + 1) / float(cols - 1)
            ff = bm.faces.new((f_verts[r][c], f_verts[r][c + 1], f_verts[r + 1][c + 1], f_verts[r + 1][c]))
            set_uv(ff, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            fb = bm.faces.new((b_verts[r][c], b_verts[r + 1][c], b_verts[r + 1][c + 1], b_verts[r][c + 1]))
            if front_only_uv:
                set_uv(fb, [rim_uv] * 4)
            else:
                set_uv(fb, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    for c in range(cols - 1):
        set_uv(bm.faces.new((f_verts[0][c], b_verts[0][c], b_verts[0][c + 1], f_verts[0][c + 1])), [rim_uv] * 4)
        set_uv(bm.faces.new((f_verts[rows - 1][c], f_verts[rows - 1][c + 1], b_verts[rows - 1][c + 1], b_verts[rows - 1][c])), [rim_uv] * 4)
    for r in range(rows - 1):
        set_uv(bm.faces.new((f_verts[r][0], f_verts[r + 1][0], b_verts[r + 1][0], b_verts[r][0])), [rim_uv] * 4)
        set_uv(bm.faces.new((f_verts[r][cols - 1], b_verts[r][cols - 1], b_verts[r + 1][cols - 1], f_verts[r + 1][cols - 1])), [rim_uv] * 4)


def _build_eyebrows(head_obj: bpy.types.Object, bvh: BVHTree, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build 1 skin-hugging (<= 0.55 mm) feathered eyebrow card per side (rows=10, cols=24, behind sunglasses)."""
    eye_l = Vector(lm["eye_L"])
    brow_l = Vector(lm["brow_L"])

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    off_n = 0.00042
    thickness = 0.00010
    rows, cols = 10, 24

    for side in (1.0, -1.0):
        g_pts, g_nrms = [], []
        for r in range(rows):
            tv = r / float(rows - 1) - 0.5
            row_p, row_n = [], []
            for c in range(cols):
                tu = c / float(cols - 1)
                ax = 0.0095 + tu * 0.0475
                z_c = (
                    (eye_l.z + 0.0145)
                    + 0.0032 * math.sin(min(1.0, tu * 1.12) * math.pi * 0.80)
                    - 0.0014 * (1.0 - _smoothstep(0.0, 0.24, tu))
                    - 0.0028 * max(0.0, tu - 0.58) ** 1.25 * 2.0
                )
                taper_in = 0.84 + 0.22 * _smoothstep(0.0, 0.24, tu)
                taper_out = 1.0 - 0.50 * _smoothstep(0.46, 1.0, tu) ** 1.15
                lh = 0.0132 * taper_in * taper_out
                z = z_c + tv * lh
                origin = Vector((side * ax, -0.220, z))
                hit_loc, hit_nrm, _idx, _dist = bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.16)
                if hit_loc is None or hit_nrm is None:
                    hit_loc, hit_nrm, _idx, _dist = bvh.find_nearest(Vector((side * ax, -0.175, z)))
                if hit_loc is None or hit_nrm is None:
                    hit_loc = Vector((side * ax, brow_l.y, z))
                    hit_nrm = Vector((0.0, -1.0, 0.15)).normalized()
                hn = hit_nrm.normalized()
                splay = max(0.0, tv + 0.5) * 0.00006
                row_p.append(hit_loc + hn * (off_n + splay))
                row_n.append(hn)
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_hair_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=thickness, front_only_uv=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_Eyebrows_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Leo_Eyebrows", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_eyelashes(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build short masculine upper lash-line hair cards nestled cleanly behind sunglasses lenses."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    ec_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_r = 0.0155
    hvs = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    cand = [
        p for p in hvs
        if 0.016 < p.x < 0.048 and p.y < ec_l.y - 0.004 and ec_l.z + 0.001 < p.z < ec_l.z + 0.011
        and abs((p - ec_l).length - cornea_r) < 0.0045
    ]
    cols = 9
    xs_bin = np.linspace(0.017, 0.046, cols)
    rim_pts_l = []
    for xb in xs_bin:
        near = [p for p in cand if abs(p.x - xb) < 0.0028]
        if near:
            best = min(near, key=lambda p: p.z)
            if not rim_pts_l or (best - rim_pts_l[-1]).length > 0.0015:
                rim_pts_l.append(best)
    if len(rim_pts_l) < 5:
        rim_pts_l = []
        for i in range(cols):
            u = i / float(cols - 1)
            ang = (u - 0.5) * 1.38
            x = ec_l.x + math.sin(ang) * 0.0140
            z = ec_l.z + 0.0050 * math.cos(ang * 1.05) + 0.0012
            y = ec_l.y - math.sqrt(max(1e-5, cornea_r * cornea_r - (x - ec_l.x) ** 2 - (z - ec_l.z) ** 2)) - 0.0010
            rim_pts_l.append(Vector((x, y, z)))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rows = 3
    c_len = len(rim_pts_l)
    for side in (1.0, -1.0):
        g_pts, g_nrms = [], []
        for r in range(rows):
            tv = r / float(rows - 1)
            row_p, row_n = [], []
            for c, p_l in enumerate(rim_pts_l):
                tu = c / float(c_len - 1)
                base = Vector((side * p_l.x, p_l.y - 0.0006, p_l.z + 0.0002))
                ec = Vector((side * ec_l.x, ec_l.y, ec_l.z))
                rad = (base - ec).normalized()
                lash_dir = (Vector((side * 0.20 * tu, -0.94, 0.20)) + rad * 0.14).normalized()
                lash_len = 0.0040 * (0.72 + 0.34 * math.sin(tu * math.pi))
                row_p.append(base + rad * 0.0004 + lash_dir * (lash_len * tv))
                row_n.append(Vector((0.0, -0.35, 0.94)).normalized())
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_hair_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00032, front_only_uv=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_Eyelashes_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Leo_Eyelashes", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


# ---------------------------------------------------------------------------
# 5. Seamless Alpha-Feathered Military Buzz-Fade Cap + Subtle Crown Micro-Tufts
# ---------------------------------------------------------------------------

def _buzz_cap_skirt_z(az: float) -> float:
    """Wide lower fade skirt Z where alpha-feathered Leo_BuzzHairCap starts at +0.3 mm (alpha=0.0 -> ZERO step!)."""
    a = abs(math.atan2(math.sin(az), math.cos(az)))  # 0=forehead, pi/2=temple, pi=occiput back
    k_az = np.array([0.00, 0.36, 0.72, 1.05, 1.38, 1.72, 2.08, 2.52, 3.1416], dtype=np.float64)
    # Extends cleanly into the fade transition zone so alpha=0.0 at skirt rim -> 100% seamless barber fade!
    k_z = np.array([1.758, 1.761, 1.760, 1.732, 1.716, 1.708, 1.692, 1.674, 1.666], dtype=np.float64)
    return float(np.interp(a, k_az, k_z))


def _build_buzz_hair_cap(head_obj: bpy.types.Object, head_bvh: BVHTree, col: bpy.types.Collection) -> bpy.types.Object:
    """Build silky-smooth 64x28 alpha-feathered plush buzz-fade volume cap (crown Z ~ 1.8295 m, ZERO bowl step!).

    Starts flush (+0.28 mm, alpha=0.0) in the mid-fade zone and swells gradually via C2 barber-taper up to
    +9.2 mm plush cropped top volume. Inner backing shell & perimeter rim map to transparent UV (0.005, 0.005)
    so closed manifold topology renders strictly as a seamless feathered outer hair surface!
    """
    skull_c = Vector((0.0, -0.036, 1.726))
    crown_axis = Vector((0.0, -0.06, 1.0)).normalized()
    n_az = 64
    n_ring = 28

    def ray_head(d_vec: Vector) -> Tuple[Vector, Vector]:
        d = d_vec.normalized()
        origin = skull_c + d * 0.24
        loc, nrm, _i, _dist = head_bvh.ray_cast(origin, -d, 0.24)
        if loc is None or nrm is None:
            loc, nrm, _i, _dist = head_bvh.find_nearest(skull_c + d * 0.095)
        n = nrm.normalized() if nrm is not None else d
        if n.dot(d) < 0:
            n = -n
        return (loc if loc is not None else skull_c + d * 0.092), n

    outer_grid: List[List[Vector]] = []
    inner_grid: List[List[Vector]] = []
    rng = np.random.default_rng(4099)
    phase_a = rng.uniform(0.0, 2.0 * math.pi, size=4)

    for r in range(n_ring):
        tv = r / float(n_ring - 1)  # 0=alpha-0 fade skirt, 1=crown apex ring
        row_o, row_i = [], []
        for c in range(n_az):
            az = 2.0 * math.pi * c / float(n_az)
            a_abs = abs(math.atan2(math.sin(az), math.cos(az)))
            z_hl = _buzz_cap_skirt_z(az)
            h_dir = Vector((math.sin(az), -math.cos(az), 0.0)).normalized()
            p_org = Vector((h_dir.x * 0.22, skull_c.y + h_dir.y * 0.22, z_hl))
            hit_hl, hit_hn, _hi, _hd = head_bvh.ray_cast(p_org, -h_dir, 0.24)
            if hit_hl is None or hit_hn is None:
                hit_hl, hit_hn = ray_head(Vector((h_dir.x * 0.10, h_dir.y * 0.10, z_hl - skull_c.z)))
            else:
                hit_hn = hit_hn.normalized()
                if hit_hn.dot(h_dir) < 0:
                    hit_hn = -hit_hn

            if r == 0:
                p_surf, n_surf = hit_hl, hit_hn
            else:
                d_hl = (hit_hl - skull_c).normalized()
                dot_v = max(-0.999, min(0.999, d_hl.dot(crown_axis)))
                om = math.acos(dot_v)
                s = tv * 0.94
                if om < 1e-4:
                    d_r = crown_axis.copy()
                else:
                    d_r = (d_hl * math.sin((1.0 - s) * om) + crown_axis * math.sin(s * om)) / math.sin(om)
                p_surf, n_surf = ray_head(d_r)

            # Long silky barber-tapered height profile:
            # Near forehead (a_abs < 0.7): brisk natural rise from 0.25 mm at hairline to ~8.5 mm across frontal crown.
            # On sides & back (a_abs >= 0.9): very smooth gradual barber fade (+0.25 mm -> +2.5 mm at parietal -> +9.2 mm on top)!
            side_back = _smoothstep(0.68, 1.25, a_abs)
            ramp_start = 0.04 + 0.14 * side_back
            ramp_end = 0.36 + 0.32 * side_back
            fade_ramp = _smoothstep(ramp_start, ramp_end, tv)

            # Tight high-fade sides, athletic flat-rounded plush top crown (matches refs/front.jpg & back.jpg!)
            top_z_taper = _smoothstep(1.738, 1.805, p_surf.z)
            side_slim = 1.0 - 0.56 * math.exp(-((a_abs - 1.50) / 0.65) ** 2) * (1.0 - top_z_taper)
            corner_sq = 1.0 + 0.12 * math.exp(-((abs(p_surf.x) - 0.045) / 0.022) ** 2) * _smoothstep(1.768, 1.798, p_surf.z) * _smoothstep(1.818, 1.796, p_surf.z)

            micro_w = (
                0.00020 * math.sin(az * 13.0 + tv * 9.0 + phase_a[0])
                + 0.00014 * math.cos(az * 23.0 - tv * 14.0 + phase_a[1])
            ) * fade_ramp * _smoothstep(1.0, 0.85, tv)

            max_lift = 0.0093 * side_slim * corner_sq
            # Always positive (+0.28 mm min) above head skin -> ZERO Z-fighting and ZERO hard mesh intersection seam!
            lift = 0.00028 + fade_ramp * (max_lift - 0.00028) + micro_w
            p_out = p_surf + n_surf * lift
            if p_out.z > 1.8298:
                p_out.z = 1.8298 + (p_out.z - 1.8298) * 0.20
            row_o.append(p_out)
            # Inner backing sheet sits just -0.35 mm behind outer sheet (and mapped to transparent UV -> invisible!)
            row_i.append(p_out - n_surf * 0.00035)
        outer_grid.append(row_o)
        inner_grid.append(row_i)

    # Gentle relaxation on interior rings for silky facet-free dome
    for _ in range(2):
        nxt = [[p.copy() for p in row] for row in outer_grid]
        for r in range(2, n_ring - 1):
            for c in range(n_az):
                avg = (
                    outer_grid[r - 1][c]
                    + outer_grid[r + 1][c]
                    + outer_grid[r][(c - 1) % n_az]
                    + outer_grid[r][(c + 1) % n_az]
                ) * 0.25
                nxt[r][c] = outer_grid[r][c].lerp(avg, 0.28)
        outer_grid = nxt

    # CRITICAL BVH clearance guard: guarantee EVERY outer_grid vertex stays >= +0.65 mm strictly OUTSIDE
    # Leo_HeadFaceNeck (prevents post-smoothing occipital Z-clipping comb teeth in back/side fade views!)
    for r in range(n_ring):
        for c in range(n_az):
            p = outer_grid[r][c]
            loc, nrm, _idx, _dist = head_bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                n_out = nrm.normalized()
                if n_out.dot(p - skull_c) < 0:
                    n_out = -n_out
                sd = (p - loc).dot(n_out)
                min_gap = 0.00065
                if sd < min_gap:
                    p = loc + n_out * min_gap
                    if p.z > 1.8300:
                        p.z = 1.8300
                    outer_grid[r][c] = p

    # Re-sync inner_grid -0.25 mm inside outer_grid (keeps inner backing strictly outside skull too, mapped alpha=0!)
    for r in range(n_ring):
        for c in range(n_az):
            d_o = (outer_grid[r][c] - skull_c).normalized()
            inner_grid[r][c] = outer_grid[r][c] - d_o * 0.00025

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ov = [[bm.verts.new(p) for p in row] for row in outer_grid]
    iv = [[bm.verts.new(p) for p in row] for row in inner_grid]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    # Map outer shell into [0.06, 0.94] circle; map inner shell & rim strictly to transparent corner (0.005, 0.005)!
    transp_uv = (0.005, 0.005)

    def polar_uv(r_idx: int, c_idx: int) -> Tuple[float, float]:
        rad = 0.43 * (1.0 - (r_idx / float(n_ring)) * 0.95)
        az = 2.0 * math.pi * c_idx / float(n_az)
        return (0.50 + rad * math.sin(az), 0.50 - rad * math.cos(az))

    for r in range(n_ring - 1):
        for c in range(n_az):
            nc = (c + 1) % n_az
            fo = bm.faces.new((ov[r][c], ov[r][nc], ov[r + 1][nc], ov[r + 1][c]))
            set_uv(fo, [polar_uv(r, c), polar_uv(r, nc), polar_uv(r + 1, nc), polar_uv(r + 1, c)])
            fi = bm.faces.new((iv[r][c], iv[r + 1][c], iv[r + 1][nc], iv[r][nc]))
            set_uv(fi, [transp_uv] * 4)

    for c in range(n_az):
        nc = (c + 1) % n_az
        set_uv(bm.faces.new((ov[0][c], iv[0][c], iv[0][nc], ov[0][nc])), [transp_uv] * 4)

    apex_o = sum((v.co for v in ov[-1]), Vector()) / float(n_az)
    apex_o.z = min(1.8300, apex_o.z + 0.0004)
    c_top_o = bm.verts.new(apex_o)
    c_top_i = bm.verts.new(apex_o - Vector((0.0, 0.0, 0.00035)))
    for c in range(n_az):
        nc = (c + 1) % n_az
        fo = bm.faces.new((ov[-1][c], ov[-1][nc], c_top_o))
        set_uv(fo, [polar_uv(n_ring - 1, c), polar_uv(n_ring - 1, nc), (0.50, 0.50)])
        fi = bm.faces.new((iv[-1][nc], iv[-1][c], c_top_i))
        set_uv(fi, [transp_uv] * 3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_BuzzHairCap_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers.active:
        mesh.uv_layers.active.name = "UVMap"
    obj = bpy.data.objects.new("Leo_BuzzHairCap", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True

    zs = [v.co.z for v in mesh.vertices]
    print(f"[head_shades] Leo_BuzzHairCap (alpha-feathered) built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} Z={min(zs):.5f}..{max(zs):.5f}")
    return obj


def _build_buzz_hair_tufts(
    head_bvh: BVHTree,
    cap_obj: bpy.types.Object,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build ultra-fine color-matched silhouette micro-tuft cards across upper crown dome (zero dark dash stripes!)."""
    cap_bvh = common_utils.build_bvh_from_object(cap_obj, evaluated=False)
    skull_c = Vector((0.0, -0.036, 1.726))
    crown_axis = Vector((0.0, -0.06, 1.0)).normalized()
    rng = np.random.default_rng(8199)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def sample_cap(d_r: Vector) -> Tuple[Vector, Vector]:
        d = d_r.normalized()
        loc, nrm, _i, _dist = cap_bvh.ray_cast(skull_c + d * 0.25, -d, 0.25)
        if loc is None or nrm is None:
            loc, nrm, _i, _dist = cap_bvh.find_nearest(skull_c + d * 0.10)
        if loc is None or nrm is None:
            return skull_c + d * 0.10, d
        n = nrm.normalized()
        if n.dot(d) < 0:
            n = -n
        return loc, n

    def add_micro_tuft(
        center: Vector,
        n_out: Vector,
        tangent_u: Vector,
        width: float,
        height: float,
        tilt_rad: float,
        root_tuck: float = 0.0018,
        max_z_cap: float = 1.8315,
    ) -> None:
        t_u = tangent_u - n_out * tangent_u.dot(n_out)
        if t_u.length < 1e-5:
            ref = Vector((1.0, 0.0, 0.0)) if abs(n_out.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            t_u = (ref - n_out * ref.dot(n_out)).normalized()
        else:
            t_u.normalize()
        t_v = n_out.cross(t_u).normalized()
        grow_dir = (n_out * math.cos(tilt_rad) + t_v * math.sin(tilt_rad)).normalized()
        card_nrm = t_u.cross(grow_dir).normalized()
        if card_nrm.dot(n_out) < 0:
            card_nrm = -card_nrm

        rows, cols = 3, 5
        g_pts, g_nrms = [], []
        for r in range(rows):
            tv = r / float(rows - 1)
            row_p, row_n = [], []
            for c in range(cols):
                tu = c / float(cols - 1) - 0.5
                p = center - n_out * root_tuck + t_u * (tu * width) + grow_dir * (tv * height)
                if p.z > max_z_cap:
                    p.z = max_z_cap
                row_p.append(p)
                row_n.append(card_nrm)
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_hair_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00012, front_only_uv=True)

    # Soft fine crown silhouette micro-tufts (tightly tucked so only 1.5-2.5 mm fuzzy hair tips peek out at rim!)
    # Strictly ABOVE dense upper buzzline (Z > 1.768 front, > 1.745 back) -> ZERO floating forehead shelf!
    ring_specs = [
        (0.46, 36, 0.015, 0.0038, 0.55),
        (0.62, 32, 0.016, 0.0040, 0.42),
        (0.76, 24, 0.015, 0.0040, 0.32),
        (0.88, 16, 0.014, 0.0036, 0.24),
    ]
    for s_ring, count, w_nom, h_nom, tilt in ring_specs:
        for i in range(count):
            az = 2.0 * math.pi * (i + float(rng.uniform(-0.22, 0.22))) / float(count)
            z_hl = _buzz_cap_skirt_z(az)
            h_dir = Vector((math.sin(az), -math.cos(az), 0.0)).normalized()
            p_hl = Vector((h_dir.x * 0.088, skull_c.y + h_dir.y * 0.088, z_hl))
            d_hl = (p_hl - skull_c).normalized()
            dot_v = max(-0.999, min(0.999, d_hl.dot(crown_axis)))
            om = math.acos(dot_v)
            s_j = min(0.95, max(0.38, s_ring + float(rng.uniform(-0.03, 0.03))))
            d_r = (d_hl * math.sin((1.0 - s_j) * om) + crown_axis * math.sin(s_j * om)) / max(math.sin(om), 1e-4)
            loc, n_out = sample_cap(d_r)
            if loc.z < 1.752:
                continue
            ang_rot = az + (0.0 if i % 2 == 0 else math.pi * 0.5) + float(rng.uniform(-0.30, 0.30))
            tan_dir = Vector((math.cos(ang_rot), math.sin(ang_rot), 0.0)).normalized()
            add_micro_tuft(
                loc, n_out, tan_dir,
                width=w_nom * float(rng.uniform(0.85, 1.15)),
                height=h_nom * float(rng.uniform(0.85, 1.15)),
                tilt_rad=tilt + float(rng.uniform(-0.10, 0.10)),
                root_tuck=0.0018,
                max_z_cap=1.8315,
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_BuzzHairTufts_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers.active:
        mesh.uv_layers.active.name = "UVMap"
    obj = bpy.data.objects.new("Leo_BuzzHairTufts", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True

    zs = [v.co.z for v in mesh.vertices]
    print(f"[head_shades] Leo_BuzzHairTufts built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} Z={min(zs):.5f}..{max(zs):.5f}")
    return obj


# ---------------------------------------------------------------------------
# 6. Unified Single-Chassis Oakley SI / ESS Crossbow Wrap-Around Sunglasses
# ---------------------------------------------------------------------------

WRAP_CY = -0.068
WRAP_RX = 0.0798
WRAP_RY = 0.0872
WRAP_Z_REF = 1.702
WRAP_TILT = 0.090  # subtle athletic pantoscopic forward lean at brow


def _wrap_surface(theta: float, z: float, dr: float = 0.0) -> Tuple[Vector, Vector]:
    """Evaluate point & outward unit normal on Base-8 ballistic wrap surface."""
    st, ct = math.sin(theta), math.cos(theta)
    x0 = WRAP_RX * st
    dz = z - WRAP_Z_REF
    y0 = WRAP_CY - WRAP_RY * ct - dz * WRAP_TILT
    n_out = Vector((st / WRAP_RX, -ct / WRAP_RY, dz * 0.22)).normalized()
    # Smooth subtle vertical toroidal dome so curved lenses catch crisp studio softbox highlights!
    dome = -0.0016 * ((dz / 0.018) ** 2)
    pt = Vector((x0, y0, z)) + n_out * (dr + dome)
    return pt, n_out


def _frame_outer_top_z(theta_abs: float) -> float:
    """ONE continuous straight-swept athletic Oakley SI brow line (ZERO double-egg humps!)."""
    u = min(1.0, theta_abs / 1.06)
    center_dip = -0.0005 * math.exp(-((theta_abs / 0.14) ** 2))
    arch = 0.0011 * math.sin(u * math.pi * 0.78) - 0.0038 * (u ** 2.1)
    return 1.7212 + center_dip + arch


def _lens_top_z(t_u: float) -> float:
    """Sleek straight-swept top edge of rectangular-wrap ballistic lens opening (t_u in [0..1])."""
    t = max(0.0, min(1.0, t_u))
    return 1.7172 + 0.0011 * math.sin(t * math.pi * 0.80) - 0.0032 * (t ** 2.0)


def _lens_bot_z(t_u: float) -> float:
    """Athletic low-profile rectangular-wrap bottom edge of ballistic lens opening (height ~ 33 mm!)."""
    t = max(0.0, min(1.0, t_u))
    # Smooth athletic sweep matching refs/front.jpg & three_quarter.jpg:
    # Slanted inner nasal edge (1.6930) -> smooth low cheek sweep (1.6844) -> rising cleanly to 1.6952 outer!
    return 1.6930 - 0.0092 * math.sin((t ** 0.82) * math.pi * 0.90) + 0.0038 * (t ** 2.1)


def _bridge_bot_z(theta_abs: float) -> float:
    """Smooth integrated keyhole nose-bridge underside arch across |theta| <= 0.112."""
    u = min(1.0, theta_abs / 0.112)
    return 1.7128 - 0.0044 * (u ** 2.0)


def _frame_outer_bot_z(theta_abs: float) -> float:
    """Outer bottom rim Z along lenses, sloped inner nasal rims, and outer hinge wings."""
    th_in = 0.148
    th_out = 0.945
    if theta_abs <= 0.106:
        return _bridge_bot_z(theta_abs)
    if theta_abs < th_in:
        # Smooth diagonal nasal bridge-to-lower-rim transition (ZERO staircase L-notch!)
        u_n = (theta_abs - 0.106) / (th_in - 0.106)
        return _bridge_bot_z(0.106) * (1.0 - u_n) + (_lens_bot_z(0.0) - 0.0029) * u_n
    if theta_abs >= th_out:
        u_w = min(1.0, (theta_abs - th_out) / (1.06 - th_out))
        return (_lens_bot_z(1.0) - 0.0032) + 0.0085 * (u_w ** 1.3)
    t_u = (theta_abs - th_in) / (th_out - th_in)
    return _lens_bot_z(t_u) - (0.0029 + 0.0005 * (t_u ** 2.0))


def _build_ballistic_lens(name: str, side: float, col: bpy.types.Collection) -> bpy.types.Object:
    """Build smooth toroidal closed-manifold rectangular-wrap polycarbonate lens seated cleanly inside bezel groove.

    Uses the EXACT same (theta, z) lens curves as the unified frame with uniform +1.6 mm perimeter seat margin
    so the lens locks completely inside the frame channel around all 4 sides & corners (ZERO edge slivers!).
    """
    nu, nv = 26, 18
    th_in = 0.148
    th_out = 0.945
    # Seat margin: +1.1 mm laterally inside bezel & +1.6 mm vertically inside bezel -> ZERO gap, ZERO nose clip!
    th_lo = th_in - 0.014
    th_hi = th_out + 0.022
    z_pad = 0.0016
    dr_out = 0.0013
    dr_in = -0.0003

    def grid_pt(iu: int, iv: int, dr: float) -> Vector:
        u = iu / float(nu - 1)  # 0=inner nasal, 1=outer temple
        v = iv / float(nv - 1)  # 0=bottom, 1=top
        th_abs = th_lo + u * (th_hi - th_lo)
        t_c = max(0.0, min(1.0, (th_abs - th_in) / (th_out - th_in)))
        zb = _lens_bot_z(t_c) - z_pad
        zt = _lens_top_z(t_c) + z_pad
        z = zb + v * (zt - zb)
        # Subtle lens front meniscus pillow (+0.5 mm at center, tapering smoothly to 0 at edges)
        su = 2.0 * u - 1.0
        sv = 2.0 * v - 1.0
        meniscus = 0.00055 * max(0.0, 1.0 - 0.55 * (su * su + sv * sv))
        pt, _n = _wrap_surface(side * th_abs, z, dr=dr + meniscus)
        return pt

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    f_grid = [[bm.verts.new(grid_pt(iu, iv, dr_out)) for iu in range(nu)] for iv in range(nv)]
    b_grid = [[bm.verts.new(grid_pt(iu, iv, dr_in)) for iu in range(nu)] for iv in range(nv)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for iv in range(nv - 1):
        v0, v1 = iv / float(nv - 1), (iv + 1) / float(nv - 1)
        for iu in range(nu - 1):
            u0, u1 = iu / float(nu - 1), (iu + 1) / float(nu - 1)
            if side > 0:
                ff = bm.faces.new((f_grid[iv][iu], f_grid[iv][iu + 1], f_grid[iv + 1][iu + 1], f_grid[iv + 1][iu]))
                fb = bm.faces.new((b_grid[iv][iu], b_grid[iv + 1][iu], b_grid[iv + 1][iu + 1], b_grid[iv][iu + 1]))
            else:
                ff = bm.faces.new((f_grid[iv][iu], f_grid[iv + 1][iu], f_grid[iv + 1][iu + 1], f_grid[iv][iu + 1]))
                fb = bm.faces.new((b_grid[iv][iu], b_grid[iv][iu + 1], b_grid[iv + 1][iu + 1], b_grid[iv + 1][iu]))
            set_uv(ff, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            set_uv(fb, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    for iu in range(nu - 1):
        set_uv(bm.faces.new((f_grid[0][iu], b_grid[0][iu], b_grid[0][iu + 1], f_grid[0][iu + 1])), [(0.5, 0.0)] * 4)
        set_uv(bm.faces.new((f_grid[nv - 1][iu], f_grid[nv - 1][iu + 1], b_grid[nv - 1][iu + 1], b_grid[nv - 1][iu])), [(0.5, 1.0)] * 4)
    for iv in range(nv - 1):
        set_uv(bm.faces.new((f_grid[iv][0], f_grid[iv + 1][0], b_grid[iv + 1][0], b_grid[iv][0])), [(0.0, 0.5)] * 4)
        set_uv(bm.faces.new((f_grid[iv][nu - 1], b_grid[iv][nu - 1], b_grid[iv + 1][nu - 1], f_grid[iv + 1][nu - 1])), [(1.0, 0.5)] * 4)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers.active:
        mesh.uv_layers.active.name = "UVMap"
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def _add_loft_to_bmesh(
    bm: bmesh.types.BMesh,
    uv_layer,
    rings: List[List[Vector]],
    closed_u: bool = False,
    cap_ends: bool = True,
    mat_idx: int = 0,
    uv_scale: float = 8.0,
) -> None:
    n_rings = len(rings)
    n_prof = len(rings[0])
    bm_rings = [[bm.verts.new(p) for p in ring] for ring in rings]

    n_seg = n_rings if closed_u else (n_rings - 1)
    for i in range(n_seg):
        ni = (i + 1) % n_rings
        v0 = (i / float(max(1, n_seg))) * uv_scale
        v1 = ((i + 1) / float(max(1, n_seg))) * uv_scale
        for j in range(n_prof):
            nj = (j + 1) % n_prof
            u0 = j / float(n_prof)
            u1 = (j + 1) / float(n_prof)
            f = bm.faces.new((bm_rings[i][j], bm_rings[i][nj], bm_rings[ni][nj], bm_rings[ni][j]))
            f.material_index = mat_idx
            for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv

    if cap_ends and not closed_u:
        c0 = bm.verts.new(sum((v.co for v in bm_rings[0]), Vector()) / float(n_prof))
        c1 = bm.verts.new(sum((v.co for v in bm_rings[-1]), Vector()) / float(n_prof))
        for j in range(n_prof):
            nj = (j + 1) % n_prof
            f0 = bm.faces.new((bm_rings[0][nj], bm_rings[0][j], c0))
            f0.material_index = mat_idx
            for lp in f0.loops:
                lp[uv_layer].uv = (0.5, 0.0)
            f1 = bm.faces.new((bm_rings[-1][j], bm_rings[-1][nj], c1))
            f1.material_index = mat_idx
            for lp in f1.loops:
                lp[uv_layer].uv = (0.5, 1.0)


def _chamfer_rect_profile(hw: float, ht: float, ch: float | None = None) -> List[Tuple[float, float]]:
    c = min(hw, ht) * 0.34 if ch is None else min(ch, hw * 0.45, ht * 0.45)
    return [
        (-hw + c, -ht), (hw - c, -ht),
        (hw, -ht + c), (hw, ht - c),
        (hw - c, ht), (-hw + c, ht),
        (-hw, ht - c), (-hw, -ht + c),
    ]


def _build_unified_front_chassis(bm: bmesh.types.BMesh, uv_layer, mat_idx: int = 0) -> None:
    """Build ONE seamless watertight sculpted Oakley SI wrap-around front chassis with 2 lens cutouts.

    Includes dedicated continuous inner nasal rim columns flanking the arched bridge cutout so the
    inner-lower bezel sweeps smoothly with ZERO staircase L-notch!
    """
    # Column zones:
    #   Zone 0 (R wing):      [-1.060 .. -0.945], 3 segs -> cols 0..3
    #   Zone 1 (R lens):      [-0.945 .. -0.148], 16 segs -> cols 3..19
    #   Zone 2 (R nasal rim): [-0.148 .. -0.106], 1 seg  -> cols 19..20 (SOLID r=0..6, curved inner bezel!)
    #   Zone 3 (Bridge arch): [-0.106 .. +0.106], 4 segs -> cols 20..24 (SOLID r=3..6, open nose arch r=0..2!)
    #   Zone 4 (L nasal rim): [+0.106 .. +0.148], 1 seg  -> cols 24..25 (SOLID r=0..6, curved inner bezel!)
    #   Zone 5 (L lens):      [+0.148 .. +0.945], 16 segs -> cols 25..41
    #   Zone 6 (L wing):      [+0.945 .. +1.060], 3 segs -> cols 41..44
    th_cols: List[float] = []
    th_cols.extend(np.linspace(-1.060, -0.945, 4)[:-1].tolist())
    th_cols.extend(np.linspace(-0.945, -0.148, 17)[:-1].tolist())
    th_cols.append(-0.148)
    th_cols.extend(np.linspace(-0.106, 0.106, 5).tolist())
    th_cols.append(0.148)
    th_cols.extend(np.linspace(0.148, 0.945, 17)[1:-1].tolist())
    th_cols.extend(np.linspace(0.945, 1.060, 4).tolist())
    nc = len(th_cols)  # 45 cols (0..44)
    nr = 7

    grid_tz: List[List[Tuple[float, float]]] = [[(0.0, 0.0)] * nc for _ in range(nr)]
    for c, th in enumerate(th_cols):
        ath = abs(th)
        z_top_o = _frame_outer_top_z(ath)
        z_bot_o = _frame_outer_bot_z(ath)

        if 3 <= c <= 19 or 25 <= c <= 41:
            t_u = max(0.0, min(1.0, (ath - 0.148) / (0.945 - 0.148)))
            z_top_i = _lens_top_z(t_u)
            z_bot_i = _lens_bot_z(t_u)
        elif 20 <= c <= 24:
            z_top_i = _lens_top_z(0.0)
            z_bot_i = _lens_bot_z(0.0)
        else:
            z_top_i = _lens_top_z(1.0)
            z_bot_i = _lens_bot_z(1.0)

        zs = [
            z_bot_o,
            z_bot_i,
            z_bot_i * 0.68 + z_top_i * 0.32,
            z_bot_i * 0.44 + z_top_i * 0.56,
            z_bot_i * 0.22 + z_top_i * 0.78,
            z_top_i,
            z_top_o,
        ]
        # Smooth nasal bridge underside arch across bridge columns 20..24 (rows 3..5)
        if 20 <= c <= 24:
            zb_arch = _bridge_bot_z(ath)
            zs[3] = zb_arch
            zs[4] = zb_arch * 0.52 + z_top_i * 0.48
            zs[5] = zb_arch * 0.14 + z_top_i * 0.86

        # Smooth diagonal flare on nasal rim columns (c=20 on R, c=24 on L) for r=0..2,
        # maintaining >= 2.4 mm width from c=19/c=25 so bevel NEVER collapses quads (0 zero-area faces!)
        th_adj = th
        for r in range(nr):
            th_r = th_adj
            if c == 20 and r <= 2:
                th_r = -0.106 - (3 - r) * 0.0055
                zs[r] = (_lens_bot_z(0.0) - 0.0029) + (r / 3.0) * (_bridge_bot_z(0.106) - (_lens_bot_z(0.0) - 0.0029))
            elif c == 24 and r <= 2:
                th_r = 0.106 + (3 - r) * 0.0055
                zs[r] = (_lens_bot_z(0.0) - 0.0029) + (r / 3.0) * (_bridge_bot_z(0.106) - (_lens_bot_z(0.0) - 0.0029))
            grid_tz[r][c] = (th_r, zs[r])

    # Subtle athletic corner fillet on both lens opening inner corners
    def fillet_lens_corners(c_in: int, c_out: int, side: float):
        for (rc, cc, d_th, d_z) in (
            (1, c_in, 0.024 * side, 0.0032),
            (5, c_in, 0.018 * side, -0.0020),
            (1, c_out, -0.028 * side, 0.0038),
            (5, c_out, -0.022 * side, -0.0024),
        ):
            th0, z0 = grid_tz[rc][cc]
            grid_tz[rc][cc] = (th0 + d_th, z0 + d_z)

    fillet_lens_corners(25, 41, +1.0)  # Left lens (+X)
    fillet_lens_corners(19, 3, -1.0)   # Right lens (-X)

    active_cells = set()
    for r in range(nr - 1):
        for c in range(nc - 1):
            # Right lens aperture: cols 3..18, rows 1..4
            if 3 <= c <= 18 and 1 <= r <= 4:
                continue
            # Left lens aperture: cols 25..40, rows 1..4
            if 25 <= c <= 40 and 1 <= r <= 4:
                continue
            # Open arched nose bridge notch STRICTLY between nasal rims: cols 20..23, rows 0..2!
            if 20 <= c <= 23 and 0 <= r <= 2:
                continue
            active_cells.add((r, c))

    tmp = bmesh.new()
    v_grid: Dict[Tuple[int, int], bmesh.types.BMVert] = {}
    for (r, c) in active_cells:
        for dr_i in (0, 1):
            for dc_i in (0, 1):
                key = (r + dr_i, c + dc_i)
                if key not in v_grid:
                    th, z = grid_tz[key[0]][key[1]]
                    p3, _n3 = _wrap_surface(th, z, dr=0.0022)
                    v_grid[key] = tmp.verts.new(p3)

    for (r, c) in sorted(active_cells):
        tmp.faces.new((v_grid[(r, c)], v_grid[(r, c + 1)], v_grid[(r + 1, c + 1)], v_grid[(r + 1, c)]))

    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
    tmp.normal_update()

    front_faces = list(tmp.faces)
    front_verts = list(tmp.verts)
    back_map: Dict[int, bmesh.types.BMVert] = {}
    for v in front_verts:
        n_rad = Vector((v.co.x / WRAP_RX, -(WRAP_CY - v.co.y) / WRAP_RY, 0.0)).normalized()
        depth = 0.0037 + 0.0006 * _smoothstep(1.692, 1.720, v.co.z)
        back_map[v.index] = tmp.verts.new(v.co - n_rad * depth)

    for f in front_faces:
        tmp.faces.new([back_map[v.index] for v in reversed(f.verts)])

    for e in list(tmp.edges):
        if len(e.link_faces) == 1 and e.verts[0].index in back_map and e.verts[1].index in back_map:
            v0, v1 = e.verts
            tmp.faces.new((v0, v1, back_map[v1.index], back_map[v0.index]))

    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)

    sharp_edges = [e for e in tmp.edges if e.is_manifold and e.calc_face_angle(0.0) > math.radians(52.0)]
    if sharp_edges:
        bmesh.ops.bevel(
            tmp,
            geom=sharp_edges,
            offset=0.00065,
            offset_type="OFFSET",
            segments=2,
            profile=0.55,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)

    v_copy = {v.index: bm.verts.new(v.co) for v in tmp.verts}
    for f in tmp.faces:
        try:
            nf = bm.faces.new([v_copy[v.index] for v in f.verts])
            nf.material_index = mat_idx
            for lp in nf.loops:
                co = lp.vert.co
                lp[uv_layer].uv = (co.x * 18.0 + 0.5, co.z * 18.0)
        except ValueError:
            pass
    tmp.free()


def _build_sunglasses_frame(
    head_bvh: BVHTree,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, List[int]]:
    """Build complete wrap-around matte-black ballistic sunglasses frame (slot 0: polymer, slot 1: soft rubber).

    Returns (obj, poly_mat_indices) so material indices are preserved cleanly across material slot setup!
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Unified Seamless Oakley SI / ESS Crossbow Wrap Front Chassis (Slot 0: polymer)
    _build_unified_front_chassis(bm, uv_layer, mat_idx=0)

    # 2. Sculpted Soft Rubber Nose Pads (Slot 1: rubber, resting cleanly at ~1.0-1.6 mm off nasal flanks!)
    for side in (1.0, -1.0):
        pad_rings = []
        n_pad = 10
        for i in range(n_pad):
            t = i / float(n_pad - 1)
            z = 1.7110 - t * 0.0145
            ax = 0.0126 - 0.0022 * math.sin(t * math.pi)
            y_base = -0.1502 + 0.0036 * math.sin(t * math.pi) - 0.0020 * t
            p_c = Vector((side * ax, y_base, z))
            loc, nrm, _idx, _dist = head_bvh.find_nearest(p_c)
            if loc is not None and nrm is not None:
                n_out = nrm.normalized()
                sd = (p_c - loc).dot(n_out)
                if sd < 0.0022:
                    p_c = p_c + n_out * (0.0022 - sd)
            w_pad = 0.0013 + 0.0015 * math.sin(t * math.pi) ** 0.7
            d_pad = 0.0015 + 0.0013 * math.sin(t * math.pi) ** 0.7
            prof = _chamfer_rect_profile(w_pad, d_pad, ch=0.0006)
            ang = side * 0.55
            ax_u = Vector((math.cos(ang), math.sin(ang), 0.0))
            ax_v = Vector((-math.sin(ang), math.cos(ang), 0.0))
            pad_rings.append([p_c + ax_u * uu + ax_v * vv for (uu, vv) in prof])
        _add_loft_to_bmesh(bm, uv_layer, pad_rings, closed_u=False, cap_ends=True, mat_idx=1, uv_scale=1.5)

    # 3. Sleek Straight-Horizontal Ballistic Side Temple Arms + Compact Ear-Socks (refs/left_profile.jpg & back.jpg!)
    # Notice: runs almost STRAIGHT HORIZONTALLY from outer wrap wing (Z=1.7095) snugly across the top
    # of the ear-skull attachment crease (Z=1.714..1.716, ZERO floating air gap!) into compact tapered
    # rubberized ear-sock tips peeking cleanly past upper rear of BOTH ears in back.jpg!
    for side in (1.0, -1.0):
        # (u, abs_x, y, z, half_height, half_thick)
        stations = [
            (0.00, 0.0694, -0.1112, 1.7092, 0.0062, 0.0023),  # welded seamlessly inside outer wing
            (0.06, 0.0732, -0.1045, 1.7095, 0.0060, 0.0022),  # sleek hinge bend
            (0.14, 0.0762, -0.0945, 1.7100, 0.0054, 0.0020),  # flared tactical shoulder
            (0.26, 0.0766, -0.0800, 1.7108, 0.0044, 0.0018),  # tapered mid-arm
            (0.42, 0.0772, -0.0620, 1.7118, 0.0036, 0.0016),  # sleek horizontal arm over faded temple
            (0.58, 0.0785, -0.0440, 1.7130, 0.0032, 0.0016),  # resting right on anterior ear root crease!
            (0.70, 0.0798, -0.0280, 1.7146, 0.0030, 0.0016),  # snugly over ear-skull top attachment
            (0.82, 0.0806, -0.0120, 1.7148, 0.0029, 0.0016),  # upper-mid rear ear groove (rubber sleeve)
            (0.92, 0.0802,  0.0025, 1.7115, 0.0027, 0.0015),  # gentle compact curve behind ear (visible in back.jpg!)
            (1.00, 0.0790,  0.0125, 1.7072, 0.0021, 0.0013),  # clean tapered ballistic temple tip (no big hook!)
        ]

        def cr_eval(vals: List[float], u: float) -> float:
            n = len(vals)
            f = u * (n - 1)
            i = min(n - 2, max(0, int(math.floor(f))))
            lt = f - i
            p0 = vals[max(0, i - 1)]
            p1 = vals[i]
            p2 = vals[min(n - 1, i + 1)]
            p3 = vals[min(n - 1, i + 2)]
            return 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * lt
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (lt * lt)
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (lt * lt * lt)
            )

        xs_s = [s[1] for s in stations]
        ys_s = [s[2] for s in stations]
        zs_s = [s[3] for s in stations]
        hhs_s = [s[4] for s in stations]
        hts_s = [s[5] for s in stations]

        n_arm = 32
        spine_pts, arm_hhs, arm_hts = [], [], []
        for k in range(n_arm):
            u = k / float(n_arm - 1)
            pt = Vector((side * cr_eval(xs_s, u), cr_eval(ys_s, u), cr_eval(zs_s, u)))
            hh = max(0.0018, cr_eval(hhs_s, u))
            ht = max(0.0012, cr_eval(hts_s, u))
            # Tight snug BVH clearance guard (+1.0 mm clear of skull & ear without lifting into floating air!)
            if k >= 2:
                loc, nrm, _idx, _dist = head_bvh.find_nearest(pt)
                if loc is not None and nrm is not None:
                    n_out = nrm.normalized()
                    sd = (pt - loc).dot(n_out)
                    req_clr = ht + 0.0011
                    if sd < req_clr:
                        push = Vector((side * abs(n_out.x) + side * 0.40, n_out.y * 0.20, max(0.0, n_out.z) * 0.45)).normalized()
                        pt = pt + push * (req_clr - sd + 0.0004)
            spine_pts.append(pt)
            arm_hhs.append(hh)
            arm_hts.append(ht)

        def build_arm_seg(i0: int, i1: int, mat_slot: int, scale_extra: float = 1.0, flute: bool = False):
            seg_rings = []
            for k in range(i0, i1 + 1):
                p = spine_pts[k]
                if k == 0:
                    tan = (spine_pts[1] - spine_pts[0]).normalized()
                elif k == n_arm - 1:
                    tan = (spine_pts[-1] - spine_pts[-2]).normalized()
                else:
                    tan = (spine_pts[k + 1] - spine_pts[k - 1]).normalized()
                up = Vector((0.0, 0.0, 1.0))
                up = (up - tan * up.dot(tan)).normalized()
                out_lat = tan.cross(up).normalized()
                if out_lat.x * side < 0:
                    out_lat = -out_lat
                hh = arm_hhs[k] * scale_extra
                ht = arm_hts[k] * scale_extra
                c = min(hh, ht) * 0.34
                if flute and 3 <= k <= 10:
                    u_f = math.sin(((k - 3) / 7.0) * math.pi)
                    prof = [
                        (-hh + c, -ht), (hh - c, -ht),
                        (hh, -ht + c), (hh, ht - c),
                        (hh - c, ht), (hh * 0.30, ht),
                        (hh * 0.18, ht - 0.00050 * u_f), (-hh * 0.18, ht - 0.00050 * u_f),
                        (-hh * 0.30, ht), (-hh + c, ht),
                        (-hh, ht - c), (-hh, -ht + c),
                    ]
                else:
                    prof = [
                        (-hh + c, -ht), (hh - c, -ht),
                        (hh, -ht + c), (hh, ht - c),
                        (hh - c, ht), (hh * 0.30, ht),
                        (hh * 0.18, ht), (-hh * 0.18, ht),
                        (-hh * 0.30, ht), (-hh + c, ht),
                        (-hh, ht - c), (-hh, -ht + c),
                    ]
                ring = [p + up * uu + out_lat * vv for (uu, vv) in prof]
                if side < 0:
                    ring = list(reversed(ring))
                seg_rings.append(ring)
            _add_loft_to_bmesh(bm, uv_layer, seg_rings, closed_u=False, cap_ends=True, mat_idx=mat_slot, uv_scale=4.0)

        build_arm_seg(0, 23, mat_slot=0, scale_extra=1.0, flute=True)
        build_arm_seg(20, n_arm - 1, mat_slot=1, scale_extra=1.08, flute=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Leo_Sunglasses_Frame_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers.active:
        mesh.uv_layers.active.name = "UVMap"
    # Snapshot exact per-polygon material indices BEFORE material slot clear/assign!
    saved_mat_indices = [p.material_index for p in mesh.polygons]
    obj = bpy.data.objects.new("Leo_Sunglasses_Frame", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=42.0, weighted_normal=False)
    print(f"[head_shades] Unified Leo_Sunglasses_Frame built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} rubber_polys={sum(1 for i in saved_mat_indices if i == 1)}")
    return obj, saved_mat_indices


# ---------------------------------------------------------------------------
# 7. PBR Material Assignment (Strict Blender 5.3.1 & glTF Invariants)
# ---------------------------------------------------------------------------

def _load_packed_image(path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _assign_all_materials(
    head_obj: bpy.types.Object,
    eyes_obj: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
    brows_obj: bpy.types.Object,
    lashes_obj: bpy.types.Object,
    buzz_cap: bpy.types.Object,
    buzz_tufts: bpy.types.Object,
    shades_frame: bpy.types.Object,
    frame_mat_indices: List[int],
    lens_l: bpy.types.Object,
    lens_r: bpy.types.Object,
    tex_info: dict,
    bp: dict,
) -> None:
    # 1. Head / Face / Neck 2K PBR Skin Shader
    smat, nt, bsdf, _ = common_utils._new_material("Mat_Leo_HeadSkin")
    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = _load_packed_image(Path(tex_info["albedo"]), "sRGB"); t_alb.location = (-420, 260)
    t_rgh = nt.nodes.new("ShaderNodeTexImage"); t_rgh.image = _load_packed_image(Path(tex_info["roughness"]), "Non-Color"); t_rgh.location = (-420, -20)
    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = _load_packed_image(Path(tex_info["normal"]), "Non-Color"); t_nrm.location = (-680, -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.space = "TANGENT"; nmap.uv_map = "UVMap"; nmap.inputs["Strength"].default_value = 1.0; nmap.location = (-360, -300)

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Subsurface Weight"].default_value = 0.14
    bsdf.inputs["Subsurface Scale"].default_value = 0.010
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.19)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.015
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.40)

    head_obj.data.materials.clear()
    head_obj.data.materials.append(smat)
    for p in head_obj.data.polygons:
        p.use_smooth = True

    # 2. Multi-Layer Leo_Eyes (Slot 0: Slavic grey-hazel iris/sclera, Slot 1: glTF-native dark-alpha cornea)
    emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Leo_EyeIrisSclera")
    etex = ent.nodes.new("ShaderNodeTexImage"); etex.image = _load_packed_image(Path(tex_info["eye"]), "sRGB"); etex.location = (-360, 120)
    ent.links.new(etex.outputs["Color"], ebsdf.inputs["Base Color"])
    ebsdf.inputs["Roughness"].default_value = _clamp_r(0.22)
    ebsdf.inputs["IOR"].default_value = 1.40
    ebsdf.inputs["Specular IOR Level"].default_value = 0.38
    ebsdf.inputs["Subsurface Weight"].default_value = 0.05
    ebsdf.inputs["Subsurface Scale"].default_value = 0.004
    ebsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.32, 0.20)
    ebsdf.inputs["Sheen Weight"].default_value = 0.0
    ebsdf.inputs["Coat Weight"].default_value = 0.0
    ebsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.18)

    emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Leo_EyeCornea")
    cbsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    cbsdf.inputs["Alpha"].default_value = 0.03
    cbsdf.inputs["Roughness"].default_value = _clamp_r(0.045)
    cbsdf.inputs["IOR"].default_value = 1.40
    cbsdf.inputs["Specular IOR Level"].default_value = 1.0
    cbsdf.inputs["Coat Weight"].default_value = 1.0
    cbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.045)
    cbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(emat_cornea, "blend_method"):
        emat_cornea.blend_method = "BLEND"
    if hasattr(emat_cornea, "surface_render_method"):
        emat_cornea.surface_render_method = "BLENDED"

    eyes_obj.data.materials.clear()
    eyes_obj.data.materials.append(emat_inner)
    eyes_obj.data.materials.append(emat_cornea)
    bm = bmesh.new()
    bm.from_mesh(eyes_obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    for v in bm.verts:
        if v.index in visited:
            continue
        st, comp_v = [v], []
        visited.add(v.index)
        while st:
            cv = st.pop()
            comp_v.append(cv)
            for e in cv.link_edges:
                ov = e.other_vert(cv)
                if ov.index not in visited:
                    visited.add(ov.index)
                    st.append(ov)
        mat_idx = 1 if len(comp_v) <= 265 else 0
        for cv in comp_v:
            for f in cv.link_faces:
                f.material_index = mat_idx
    bm.to_mesh(eyes_obj.data)
    bm.free()
    eyes_obj.data.update()
    for p in eyes_obj.data.polygons:
        p.use_smooth = True

    # 3. Teeth & Tongue
    tmat, _, tbsdf, _ = common_utils._new_material("Mat_Leo_Teeth")
    tbsdf.inputs["Base Color"].default_value = (0.78, 0.74, 0.65, 1.0)
    tbsdf.inputs["Roughness"].default_value = _clamp_r(0.28)
    tbsdf.inputs["IOR"].default_value = 1.54
    tbsdf.inputs["Subsurface Weight"].default_value = 0.14
    tbsdf.inputs["Subsurface Scale"].default_value = 0.004
    tbsdf.inputs["Sheen Weight"].default_value = 0.0
    tbsdf.inputs["Coat Weight"].default_value = 0.35
    tbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.085)
    teeth_obj.data.materials.clear()
    teeth_obj.data.materials.append(tmat)

    gmat, _, gbsdf, _ = common_utils._new_material("Mat_Leo_Tongue")
    gbsdf.inputs["Base Color"].default_value = (0.35, 0.11, 0.11, 1.0)
    gbsdf.inputs["Roughness"].default_value = _clamp_r(0.42)
    gbsdf.inputs["IOR"].default_value = 1.38
    gbsdf.inputs["Subsurface Weight"].default_value = 0.25
    gbsdf.inputs["Subsurface Scale"].default_value = 0.006
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gbsdf.inputs["Coat Weight"].default_value = 0.22
    gbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.11)
    tongue_obj.data.materials.clear()
    tongue_obj.data.materials.append(gmat)

    # 4. Feathered Alpha Hair-Card Builder (Eyebrows, Eyelashes, Buzz Micro-Tufts)
    def build_alpha_card_mat(mat_name: str, png_path: Path, rough: float, spec: float = 0.22) -> bpy.types.Material:
        mat, mnt, mbsdf, _ = common_utils._new_material(mat_name)
        tn = mnt.nodes.new("ShaderNodeTexImage")
        tn.image = _load_packed_image(png_path, "sRGB")
        tn.extension = "CLIP"
        tn.location = (-360, 120)
        mnt.links.new(tn.outputs["Color"], mbsdf.inputs["Base Color"])
        mnt.links.new(tn.outputs["Alpha"], mbsdf.inputs["Alpha"])
        mbsdf.inputs["Roughness"].default_value = _clamp_r(rough)
        mbsdf.inputs["Specular IOR Level"].default_value = spec
        mbsdf.inputs["Sheen Weight"].default_value = 0.0
        mbsdf.inputs["Coat Weight"].default_value = 0.0
        mbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.48)
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        return mat

    brows_obj.data.materials.clear()
    brows_obj.data.materials.append(build_alpha_card_mat("Mat_Leo_Eyebrows", Path(tex_info["eyebrow"]), 0.68, 0.22))
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(build_alpha_card_mat("Mat_Leo_Eyelashes", Path(tex_info["eyelash"]), 0.56, 0.24))
    buzz_tufts.data.materials.clear()
    buzz_tufts.data.materials.append(build_alpha_card_mat("Mat_Leo_BuzzTufts", Path(tex_info["buzz_tuft_card"]), 0.84, 0.16))

    # 5. Alpha-Feathered Plush Matte Dark-Brown Buzzcut Crown Cap (roughness 0.74..0.92, Coat=0.0, sheen=0.0!)
    bmat, bnt, bbsdf, _ = common_utils._new_material("Mat_Leo_BuzzHairCap")
    ba = bnt.nodes.new("ShaderNodeTexImage"); ba.image = _load_packed_image(Path(tex_info["buzz_cap_albedo"]), "sRGB"); ba.extension = "CLIP"; ba.location = (-440, 260)
    br = bnt.nodes.new("ShaderNodeTexImage"); br.image = _load_packed_image(Path(tex_info["buzz_cap_roughness"]), "Non-Color"); br.location = (-440, -10)
    bn = bnt.nodes.new("ShaderNodeTexImage"); bn.image = _load_packed_image(Path(tex_info["buzz_cap_normal"]), "Non-Color"); bn.location = (-700, -280)
    bnm = bnt.nodes.new("ShaderNodeNormalMap"); bnm.space = "TANGENT"; bnm.uv_map = "UVMap"; bnm.inputs["Strength"].default_value = 1.25; bnm.location = (-380, -280)
    bnt.links.new(ba.outputs["Color"], bbsdf.inputs["Base Color"])
    bnt.links.new(ba.outputs["Alpha"], bbsdf.inputs["Alpha"])
    bnt.links.new(br.outputs["Color"], bbsdf.inputs["Roughness"])
    bnt.links.new(bn.outputs["Color"], bnm.inputs["Color"])
    bnt.links.new(bnm.outputs["Normal"], bbsdf.inputs["Normal"])
    bbsdf.inputs["Metallic"].default_value = 0.0
    bbsdf.inputs["Specular IOR Level"].default_value = 0.18
    bbsdf.inputs["Coat Weight"].default_value = 0.0
    bbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.50)
    bbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(bmat, "blend_method"):
        bmat.blend_method = "BLEND"
    if hasattr(bmat, "surface_render_method"):
        bmat.surface_render_method = "BLENDED"
    buzz_cap.data.materials.clear()
    buzz_cap.data.materials.append(bmat)

    # 6. Wrap-Around Ballistic Sunglasses Frame (Slot 0: #181816 matte polymer, Slot 1: soft matte rubber)
    frame_lin = bp["materials"]["sunglasses_frame_matte_black"]["linear_rgb"]
    fmat, fnt, fbsdf, _ = common_utils._new_material("Mat_Leo_ShadesFrame")
    fbsdf.inputs["Base Color"].default_value = (float(frame_lin[0]), float(frame_lin[1]), float(frame_lin[2]), 1.0)
    fr_n = fnt.nodes.new("ShaderNodeTexImage"); fr_n.image = _load_packed_image(Path(tex_info["frame_roughness"]), "Non-Color"); fr_n.location = (-420, -20)
    fn_n = fnt.nodes.new("ShaderNodeTexImage"); fn_n.image = _load_packed_image(Path(tex_info["frame_normal"]), "Non-Color"); fn_n.location = (-680, -280)
    fnm = fnt.nodes.new("ShaderNodeNormalMap"); fnm.space = "TANGENT"; fnm.uv_map = "UVMap"; fnm.inputs["Strength"].default_value = 0.55; fnm.location = (-360, -280)
    fnt.links.new(fr_n.outputs["Color"], fbsdf.inputs["Roughness"])
    fnt.links.new(fn_n.outputs["Color"], fnm.inputs["Color"])
    fnt.links.new(fnm.outputs["Normal"], fbsdf.inputs["Normal"])
    fbsdf.inputs["Metallic"].default_value = 0.04
    fbsdf.inputs["Specular IOR Level"].default_value = 0.44
    fbsdf.inputs["Coat Weight"].default_value = 0.08
    fbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.32)
    fbsdf.inputs["Sheen Weight"].default_value = 0.0

    rmat, _, rbsdf, _ = common_utils._new_material("Mat_Leo_ShadesRubber")
    rbsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#121211"), 1.0)
    rbsdf.inputs["Roughness"].default_value = _clamp_r(0.68)
    rbsdf.inputs["Metallic"].default_value = 0.0
    rbsdf.inputs["Specular IOR Level"].default_value = 0.28
    rbsdf.inputs["Coat Weight"].default_value = 0.0
    rbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.45)
    rbsdf.inputs["Sheen Weight"].default_value = 0.0

    shades_frame.data.materials.clear()
    shades_frame.data.materials.append(fmat)
    shades_frame.data.materials.append(rmat)
    # Restore exact saved polygon material indices (slot 1 on nose pads + rear ear-socks!)
    for p, mi in zip(shades_frame.data.polygons, frame_mat_indices):
        p.material_index = mi

    # 7. Curved Smoke-Black Polarized Lenses (EXACT glTF-native Principled BSDF spec!)
    lmat, _, lbsdf, _ = common_utils._new_material("Mat_Leo_SunglassesLens")
    lbsdf.inputs["Base Color"].default_value = (0.015, 0.016, 0.014, 1.0)
    lbsdf.inputs["Roughness"].default_value = _clamp_r(0.048)
    lbsdf.inputs["Metallic"].default_value = 0.0
    lbsdf.inputs["IOR"].default_value = 1.585
    lbsdf.inputs["Specular IOR Level"].default_value = 0.65
    lbsdf.inputs["Coat Weight"].default_value = 1.0
    lbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.048)
    lbsdf.inputs["Alpha"].default_value = 0.92
    lbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(lmat, "blend_method"):
        lmat.blend_method = "BLEND"
    if hasattr(lmat, "surface_render_method"):
        lmat.surface_render_method = "BLENDED"

    for lo in (lens_l, lens_r):
        lo.data.materials.clear()
        lo.data.materials.append(lmat)


# ---------------------------------------------------------------------------
# 8. Exterior BVH & Euclidean Clearance Audits
# ---------------------------------------------------------------------------

def _build_exterior_head_bvh(head_obj: bpy.types.Object, orig_hm08_uvs: np.ndarray) -> BVHTree:
    """Build BVH strictly over exterior skin polygons (excluding recessed internal mouth/eye-socket mucosa bags)."""
    mesh = head_obj.data
    mw = head_obj.matrix_world
    bm = bmesh.new()
    v_map: Dict[int, bmesh.types.BMVert] = {}
    for poly in mesh.polygons:
        c = mw @ poly.center
        us = [float(orig_hm08_uvs[li, 0]) for li in poly.loop_indices]
        vs = [float(orig_hm08_uvs[li, 1]) for li in poly.loop_indices]
        u_m = sum(us) / len(us)
        v_m = sum(vs) / len(vs)
        is_mouth_int = u_m > 0.68 and v_m < 0.185 and c.y < -0.025
        is_eye_int = u_m < 0.22 and v_m < 0.56 and c.y < -0.04
        if is_mouth_int or is_eye_int:
            continue
        fvs = []
        for vi in poly.vertices:
            if vi not in v_map:
                v_map[vi] = bm.verts.new(mw @ mesh.vertices[vi].co)
            fvs.append(v_map[vi])
        try:
            bm.faces.new(fvs)
        except ValueError:
            pass
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def _measure_signed_clearance(
    probe_obj: bpy.types.Object,
    target_bvh: BVHTree,
    label: str,
) -> Dict[str, float | int]:
    mw = probe_obj.matrix_world
    v_clrs, f_clrs, v_eucs = [], [], []
    pen_v = 0
    for v in probe_obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _i, dist = target_bvh.find_nearest(wp)
        if loc is not None and nrm is not None:
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            ed = dist * 1000.0
            v_clrs.append(sd)
            v_eucs.append(ed)
            # Note: on concave eye-socket/ear creases, a point > 6 mm in front of the orbit can align
            # negatively with an inward-facing eyelid crease normal; check true local penetration (< 5 mm)!
            if sd < 0.0 and ed < 5.0:
                pen_v += 1
    pen_f = 0
    for poly in probe_obj.data.polygons:
        fc = mw @ poly.center
        loc, nrm, _i, dist = target_bvh.find_nearest(fc)
        if loc is not None and nrm is not None:
            sd = (fc - loc).dot(nrm.normalized()) * 1000.0
            ed = dist * 1000.0
            f_clrs.append(sd)
            if sd < 0.0 and ed < 5.0:
                pen_f += 1
    res = {
        "min_euclid_mm": round(min(v_eucs) if v_eucs else 0.0, 3),
        "min_vert_mm": round(min(v_clrs) if v_clrs else 0.0, 3),
        "p05_vert_mm": round(float(np.percentile(v_clrs, 5)) if v_clrs else 0.0, 3),
        "min_face_mm": round(min(f_clrs) if f_clrs else 0.0, 3),
        "penetrated_verts": int(pen_v),
        "penetrated_faces": int(pen_f),
    }
    print(f"[head_shades] Clearance {label}: {res}")
    return res


def _measure_min_euclid(probe_obj: bpy.types.Object, target_obj: bpy.types.Object) -> float:
    tb = common_utils.build_bvh_from_object(target_obj, evaluated=False)
    mw = probe_obj.matrix_world
    return round(min(tb.find_nearest(mw @ v.co)[3] * 1000.0 for v in probe_obj.data.vertices), 3)


def main() -> None:
    bp = common_utils.load_blueprint(BLUEPRINT_PATH)
    face_hex = bp["materials"]["skin_slavic_face"]["srgb_hex"]
    hair_hex = bp["materials"]["hair_dark_brown_buzz"]["srgb_hex"]

    common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection("PART_HEAD_FACE_SUNGLASSES")

    objs = _load_part_objects(col)
    head_obj = objs["Leo_BaseBody"]
    eyes_obj = objs["Leo_Eyes"]
    teeth_obj = objs["Leo_Teeth"]
    tongue_obj = objs["Leo_Tongue"]

    # 1. Extract clean head + neck bust & sculpt Slavic portrait anatomy
    head_obj, n_caps = _extract_head_neck_collar(head_obj)
    landmarks = _refine_facial_anatomy(head_obj, eyes_obj)

    # 2. Repack head+neck UVs cleanly & rasterize 2K 3D-space UV buffers
    orig_hm08_uvs = _repack_head_neck_uvs(head_obj)
    uv_pos, uv_nrm, uv_hm08, uv_mask = _rasterize_uv_buffers(head_obj, orig_hm08_uvs, size=TEX_SIZE)

    # 3. Build exterior head BVH & construct Brows/Lashes + Alpha-Feathered Buzz-Fade + Unified Ballistic Sunglasses
    ext_head_bvh = _build_exterior_head_bvh(head_obj, orig_hm08_uvs)
    brows_obj = _build_eyebrows(head_obj, ext_head_bvh, landmarks, col)
    lashes_obj = _build_eyelashes(head_obj, eyes_obj, col)
    buzz_cap = _build_buzz_hair_cap(head_obj, ext_head_bvh, col)
    buzz_tufts = _build_buzz_hair_tufts(ext_head_bvh, buzz_cap, col)

    # Rasterize outer-surface 3D UV buffers for Leo_BuzzHairCap (skipping transparent corner inner shell!)
    cap_uv_pos, _cap_nrm, _cap_hm, cap_uv_mask = _rasterize_uv_buffers(
        buzz_cap, None, size=CAP_TEX_SIZE, skip_transparent_corner=True
    )

    shades_frame, frame_mat_indices = _build_sunglasses_frame(ext_head_bvh, col)
    lens_l = _build_ballistic_lens("Leo_Sunglasses_Lens_L", +1.0, col)
    lens_r = _build_ballistic_lens("Leo_Sunglasses_Lens_R", -1.0, col)

    # 4. Generate all 2K/1K PBR textures in 3D world space
    tex_info = generate_head_textures.generate_all_head_textures(
        out_dir=TEX_DIR,
        uv_pos=uv_pos,
        uv_nrm=uv_nrm,
        uv_hm08=uv_hm08,
        uv_mask=uv_mask,
        cap_uv_pos=cap_uv_pos,
        cap_uv_mask=cap_uv_mask,
        mpfb_skin_path=MPFB_SKIN_PNG,
        mpfb_eye_path=MPFB_EYE_PNG,
        landmarks=landmarks,
        face_skin_hex=face_hex,
        hair_hex=hair_hex,
    )
    print(f"[head_shades] Textures generated: {json.dumps(tex_info)}")

    # 5. Assign all PBR materials & pack images
    _assign_all_materials(
        head_obj, eyes_obj, teeth_obj, tongue_obj,
        brows_obj, lashes_obj, buzz_cap, buzz_tufts,
        shades_frame, frame_mat_indices, lens_l, lens_r, tex_info, bp,
    )

    # 6. Sanitize every mesh (0 non-manifold, 0 zero-area, 0 loose verts, scale=(1,1,1), 0 unused slots)
    all_objs = (
        head_obj, eyes_obj, teeth_obj, tongue_obj,
        brows_obj, lashes_obj, buzz_cap, buzz_tufts,
        shades_frame, lens_l, lens_r,
    )
    mesh_stats = {}
    for o in all_objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        if sum(1 for f in bm.faces if f.calc_area() <= 1e-8) > 0:
            bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=list(bm.edges))
        loose = [v for v in bm.verts if not v.link_edges]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()

        common_utils._activate_single(o)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        removed_slots = 0
        if o.material_slots:
            used = {p.material_index for p in o.data.polygons}
            for idx in range(len(o.material_slots) - 1, -1, -1):
                if idx not in used:
                    o.active_material_index = idx
                    bpy.ops.object.material_slot_remove()
                    removed_slots += 1

        bm = bmesh.new()
        bm.from_mesh(o.data)
        info = {
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "unused_slots_removed": removed_slots,
            "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
            "zero_area_faces": sum(1 for f in bm.faces if f.calc_area() <= 1e-8),
            "loose_verts": sum(1 for v in bm.verts if not v.link_edges),
            "max_gon": max((len(f.verts) for f in bm.faces), default=0),
        }
        bm.free()
        mesh_stats[o.name] = info
        print(f"[head_shades] Mesh {o.name}: {info}")

    # 7. Exterior Head + Eyebrow + Eyelash Clearance Audits
    clr_audit = {
        "frame_vs_exterior_head": _measure_signed_clearance(shades_frame, ext_head_bvh, "Frame vs Exterior Head"),
        "lens_L_vs_exterior_head": _measure_signed_clearance(lens_l, ext_head_bvh, "Lens_L vs Exterior Head"),
        "lens_R_vs_exterior_head": _measure_signed_clearance(lens_r, ext_head_bvh, "Lens_R vs Exterior Head"),
        "frame_min_euclid_to_brows_mm": _measure_min_euclid(shades_frame, brows_obj),
        "frame_min_euclid_to_lashes_mm": _measure_min_euclid(shades_frame, lashes_obj),
        "lens_L_min_euclid_to_brows_mm": _measure_min_euclid(lens_l, brows_obj),
        "lens_R_min_euclid_to_brows_mm": _measure_min_euclid(lens_r, brows_obj),
        "lens_L_min_euclid_to_lashes_mm": _measure_min_euclid(lens_l, lashes_obj),
        "lens_R_min_euclid_to_lashes_mm": _measure_min_euclid(lens_r, lashes_obj),
    }
    print(f"[head_shades] Euclid clearances: frame->brows={clr_audit['frame_min_euclid_to_brows_mm']}mm, "
          f"lens->brows={clr_audit['lens_L_min_euclid_to_brows_mm']}mm, lens->lashes={clr_audit['lens_L_min_euclid_to_lashes_mm']}mm")

    # 8. Purge orphans & pack textures
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[head_shades] WARN pack_all: {exc}")

    # 9. Hard-check all PBR invariants
    mat_audit = {}
    for m in bpy.data.materials:
        common_utils.enforce_pbr_invariants(m)
        if not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                r_in = n.inputs["Roughness"]
                cr_in = n.inputs["Coat Roughness"]
                sh_in = n.inputs["Sheen Weight"]
                if not r_in.is_linked and float(r_in.default_value) < MIN_ROUGHNESS:
                    raise RuntimeError(f"Roughness violation on {m.name}: {r_in.default_value}")
                if float(cr_in.default_value) < MIN_ROUGHNESS:
                    raise RuntimeError(f"Coat Roughness violation on {m.name}: {cr_in.default_value}")
                if float(sh_in.default_value) != 0.0:
                    raise RuntimeError(f"Sheen violation on {m.name}: {sh_in.default_value}")
                mat_audit[m.name] = {
                    "roughness": "LINKED" if r_in.is_linked else round(float(r_in.default_value), 4),
                    "coat_weight": round(float(n.inputs["Coat Weight"].default_value), 4),
                    "coat_roughness": round(float(cr_in.default_value), 4),
                    "sheen_weight": round(float(sh_in.default_value), 4),
                    "alpha": "LINKED" if n.inputs["Alpha"].is_linked else round(float(n.inputs["Alpha"].default_value), 4),
                }

    head_pts = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    cap_pts = [buzz_cap.matrix_world @ v.co for v in buzz_cap.data.vertices]
    tuft_pts = [buzz_tufts.matrix_world @ v.co for v in buzz_tufts.data.vertices]
    frame_pts = [shades_frame.matrix_world @ v.co for v in shades_frame.data.vertices]

    meta = {
        "part": "01_head_face_sunglasses",
        "collection": "PART_HEAD_FACE_SUNGLASSES",
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "source_base_body": str(BASE_BLEND),
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "crown_metrics_m": {
            "bare_skull_crown_z": round(max(p.z for p in head_pts), 5),
            "buzz_cap_crown_z": round(max(p.z for p in cap_pts), 5),
            "buzz_tufts_crown_z": round(max(p.z for p in tuft_pts), 5),
            "total_buzz_crown_z": round(max(max(p.z for p in cap_pts), max(p.z for p in tuft_pts)), 5),
            "target_buzz_crown_z": [1.829, 1.832],
        },
        "neck_collar_datum_m": {
            "bust_min_z": round(min(p.z for p in head_pts), 5),
            "turtleneck_collar_overlap_z": [1.520, 1.595],
            "bust_caps": n_caps,
        },
        "sunglasses_bounds_m": {
            "frame_min": [round(min(p[i] for p in frame_pts), 5) for i in range(3)],
            "frame_max": [round(max(p[i] for p in frame_pts), 5) for i in range(3)],
            "temple_rear_max_y": round(max(p.y for p in frame_pts), 5),
            "ear_L_back_y": landmarks["ear_L_max"][1],
        },
        "clearance_audit_mm": clr_audit,
        "landmarks_m": landmarks,
        "meshes": mesh_stats,
        "materials": mat_audit,
        "textures": tex_info,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[head_shades] SAVED {OUT_BLEND} and {OUT_META}")


if __name__ == "__main__":
    main()
