"""Build Wave 2A PART_HEAD_HAIR_NECK — Dr. Clara 'Catalyst' Reyes head, face, neck, eyes, feathered brows/lashes & messy high bun hair.

Reads parts/00_base_body/base_body.blend (read-only), extracts head/ears/neck/upper-collar V-skin (Z >= 1.365 m),
refines ~32yo Latina/Mediterranean female facial likeness symmetrically (X=0.000), builds multi-layer eyes with
glTF-native dark-alpha cornea, skin-hugging feathered eyebrows & upper lashes, fitted combed-up scalp hair cap,
twisted messy high bun coils + hair tie (~1.748 m crown peak), and layered alpha-cutout feathered hair cards.

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/clara_reyes_aaa/parts/01_head_hair_neck/build_head_hair_neck.py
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
BASE_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
BLUEPRINT_PATH = ASSET_DIR / "blueprint.json"
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "head_hair_neck.blend"
OUT_META = PART_DIR / "metadata.json"

MPFB_DATA = Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data")
MPFB_SKIN_PNG = MPFB_DATA / "skins" / "young_caucasian_female" / "young_lightskinned_female_diffuse.png"
MPFB_EYE_PNG = MPFB_DATA / "eyes" / "materials" / "brown_eye.png"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import common_utils  # noqa: E402

sys.path.insert(0, str(PART_DIR))
import generate_head_textures  # noqa: E402

MIN_ROUGHNESS = 0.045
TEX_SIZE = 2048

# Measured bun anchor aft-high on crown (matches refs/left_profile.jpg & back.jpg, peak Z ≈ 1.745..1.755 m)
BUN_BASE = Vector((0.0, 0.068, 1.674))
BUN_AXIS = Vector((0.0, 0.72, 0.69)).normalized()
BUN_CENTER = BUN_BASE + BUN_AXIS * 0.044  # ≈ (0.0, 0.100, 1.705) -> crown peak ~1.747 m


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


def _load_part_objects(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    """Append Clara_BaseBody, Clara_Eyes, Clara_Teeth, Clara_Tongue from base_body.blend (read-only)."""
    wanted = ("Clara_BaseBody", "Clara_Eyes", "Clara_Teeth", "Clara_Tongue")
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
    """Extract symmetric head, ears, neck & upper-collar V-skin (Z >= 1.365 m) and cap bottom manifold cleanly."""
    body_obj.name = "Clara_HeadHairNeck"
    body_obj.data.name = "Clara_HeadHairNeck_Mesh"

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Clean planar bust cuts: Z = 1.365 m bottom + symmetric angled clavicle/trap cuts so collar/scrubs fit cleanly
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 1.365)), Vector((0.0, 0.0, -1.0))),
        (Vector((0.104, 0.0, 1.395)), Vector((0.92, 0.0, -0.39)).normalized()),
        (Vector((-0.104, 0.0, 1.395)), Vector((-0.92, 0.0, -0.39)).normalized()),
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
        inset_ring = [bm.verts.new(v.co.lerp(centroid, 0.14) + Vector((0.0, 0.0, 0.001))) for v in ring]
        center_v = bm.verts.new(centroid + Vector((0.0, 0.0, 0.003)))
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

    print(f"[head_hair_neck] Extracted Clara head+neck: verts={len(body_obj.data.vertices)} polys={len(body_obj.data.polygons)} caps={cap_count}")
    return body_obj, cap_count


def _refine_facial_anatomy(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object) -> Dict[str, List[float]]:
    """Subtle symmetric Latina/Mediterranean likeness refinement keeping exact cranial/ear/neck clearance."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    eye_center_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_front_y = min(v.y for v in l_eye)
    cornea_r = 0.5 * (max(v.x for v in l_eye) - min(v.x for v in l_eye))
    ant_r = max((v - eye_center_l).length for v in l_eye if v.y <= eye_center_l.y)
    cornea_r = max(cornea_r, min(ant_r, 0.0168))

    mesh = head_obj.data
    mw = head_obj.matrix_world
    mwi = mw.inverted_safe()

    ec_x, ec_y, ec_z = eye_center_l.x, eye_center_l.y, eye_center_l.z
    # Gentle, refined C-infinity Gaussian sculpts calibrated to Clara's base_body coordinates:
    # crown Z=1.700, eye_L=(0.0308,-0.0898,1.5858), nose=(0,-0.1326,1.5526), mouth~1.520, chin~1.496
    for v in mesh.vertices:
        p = mw @ v.co
        x, y, z = p.x, p.y, p.z
        ax = abs(x)
        sx = 1.0 if x > 1e-6 else (-1.0 if x < -1e-6 else 0.0)
        dx = dy = dz = 0.0

        d_eye = (Vector((ax, y, z)) - eye_center_l).length
        lid_protect = _smoothstep(cornea_r + 0.0022, cornea_r + 0.0085, d_eye) if y < ec_y - 0.004 and 1.568 < z < 1.602 else 1.0

        # 1. Refined confident brow ridge (subtle, feminine, NOT overhanging masculine shelf)
        brow_w = _gauss3(ax, y, z, 0.030, -0.106, 1.604, 0.030, 0.024, 0.010) * _smoothstep(-0.082, -0.100, y)
        dy -= 0.0014 * brow_w
        dz += 0.0005 * brow_w

        # 2. Calm, focused almond eyes (lower upper lid ~1.1 mm, raise lower lid ~0.6 mm — alert NOT surprised!)
        ulid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.012, ec_z + 0.0052, 0.015, 0.011, 0.0052) * _smoothstep(-0.094, -0.101, y)
        dz -= 0.0012 * ulid_w
        llid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.011, ec_z - 0.0062, 0.014, 0.011, 0.0044) * _smoothstep(-0.094, -0.100, y)
        dz += 0.0007 * llid_w
        # Slight upward almond tilt at outer canthus
        canthus_w = _gauss3(ax, y, z, ec_x + 0.014, ec_y - 0.007, ec_z + 0.0005, 0.008, 0.010, 0.006) * _smoothstep(-0.086, -0.095, y)
        dz += 0.0008 * canthus_w

        # 3. Straight refined nose bridge, sleek slightly-narrowed alae & delicate sculpted tip
        bridge_w = _gauss3(ax, y, z, 0.000, -0.118, 1.576, 0.009, 0.020, 0.018) * _smoothstep(-0.098, -0.114, y)
        dy -= 0.0014 * bridge_w
        bridge_pinch = _gauss3(ax, y, z, 0.0085, -0.116, 1.572, 0.0065, 0.018, 0.018) * _smoothstep(-0.098, -0.112, y)
        dx -= 0.0010 * bridge_pinch * sx
        tip_w = _gauss3(ax, y, z, 0.000, -0.132, 1.553, 0.011, 0.016, 0.011) * _smoothstep(-0.110, -0.125, y)
        dy -= 0.0016 * tip_w
        dz += 0.0006 * tip_w
        ala_pinch = _gauss3(ax, y, z, 0.0165, -0.118, 1.546, 0.008, 0.014, 0.008) * _smoothstep(-0.104, -0.115, y)
        dx -= 0.0009 * ala_pinch * sx

        # 4. Defined Latina/Mediterranean cheekbones + subtle lean cheek taper beneath
        zyg_w = _gauss3(ax, y, z, 0.048, -0.075, 1.564, 0.018, 0.022, 0.012) * _smoothstep(-0.042, -0.068, y) * lid_protect
        dx += 0.0024 * zyg_w * sx
        dy -= 0.0018 * zyg_w
        hollow_w = _gauss3(ax, y, z, 0.044, -0.072, 1.530, 0.015, 0.020, 0.015) * _smoothstep(-0.044, -0.068, y)
        dx -= 0.0018 * hollow_w * sx

        # 5. Soft-full natural lips closed calmly (match refs/front.jpg!)
        ulip_w = _gauss3(ax, y, z, 0.000, -0.121, 1.527, 0.018, 0.010, 0.0045) * _smoothstep(-0.110, -0.118, y)
        dy -= 0.0012 * ulip_w
        llip_w = _gauss3(ax, y, z, 0.000, -0.117, 1.516, 0.018, 0.011, 0.0052) * _smoothstep(-0.107, -0.115, y)
        dy -= 0.0022 * llip_w
        dz += 0.0006 * llip_w

        # 6. Firm sculpted feminine jawline & slightly refined chin (left_profile.jpg & front.jpg!)
        gon_w = _gauss3(ax, y, z, 0.050, -0.042, 1.512, 0.018, 0.026, 0.018) * _smoothstep(-0.010, -0.036, y)
        dx -= 0.0012 * gon_w * sx
        dz -= 0.0010 * gon_w
        chin_w = _gauss3(ax, y, z, 0.000, -0.112, 1.494, 0.017, 0.020, 0.014) * _smoothstep(-0.080, -0.104, y)
        dy -= 0.0020 * chin_w
        dz -= 0.0006 * chin_w

        # 7. Graceful subtle sternocleidomastoid lines on neck
        if 1.400 < z < 1.510 and y < 0.020:
            t_scm = max(0.0, min(1.0, (1.505 - z) / 0.095))
            scm_x = 0.044 - 0.032 * t_scm
            scm_y = 0.010 - 0.056 * t_scm
            scm_w = math.exp(-((ax - scm_x) / 0.010) ** 2 - ((y - scm_y) / 0.014) ** 2) * math.sin(t_scm * math.pi)
            dy -= 0.0012 * scm_w
            dx += 0.0008 * scm_w * sx

        if ax < 1e-5:
            dx = 0.0
        v.co = mwi @ Vector((x + dx, y + dy, z + dz))

    # Post-sculpt safety check: ensure zero anterior eyelid verts pierce outer cornea shell
    pushed = 0
    for v in mesh.vertices:
        p = mw @ v.co
        if p.y < ec_y - 0.004 and 1.572 < p.z < 1.598 and 0.014 < abs(p.x) < 0.049:
            ec = Vector((ec_x if p.x >= 0 else -ec_x, ec_y, ec_z))
            dv = p - ec
            min_r = 0.0122
            if 1e-5 < dv.length < min_r:
                v.co = mwi @ (ec + dv.normalized() * min_r)
                pushed += 1
    mesh.update()
    print(f"[head_hair_neck] Female likeness sculpt done (cornea_nudges={pushed}, eye_center_L={tuple(round(c,5) for c in eye_center_l)})")

    # Measure exact post-sculpt landmarks
    vs = [mw @ v.co for v in mesh.vertices]
    def fmin_y(pred):
        c = [p for p in vs if pred(p)]
        return min(c, key=lambda p: p.y) if c else Vector((0, 0, 0))

    nose_tip = fmin_y(lambda p: 1.545 < p.z < 1.570 and abs(p.x) < 0.008)
    subnasale = fmin_y(lambda p: 1.535 < p.z < 1.546 and abs(p.x) < 0.006)
    cleft_cand = [p for p in vs if 1.517 < p.z < 1.523 and abs(p.x) < 0.004 and p.y < -0.112]
    mouth_mid = max(cleft_cand, key=lambda p: p.y) if cleft_cand else fmin_y(lambda p: 1.518 < p.z < 1.524 and abs(p.x) < 0.006)
    chin_front = fmin_y(lambda p: 1.484 < p.z < 1.505 and abs(p.x) < 0.008)
    chin_bottom = min([p for p in vs if 1.462 < p.z < 1.490 and p.y < -0.065 and abs(p.x) < 0.008], key=lambda p: p.z)
    brow_l = fmin_y(lambda p: 1.598 < p.z < 1.616 and 0.020 < p.x < 0.042)
    glabella = fmin_y(lambda p: 1.598 < p.z < 1.616 and abs(p.x) < 0.006)
    crown = max(vs, key=lambda p: p.z)
    ear_pts = [p for p in vs if p.x > 0.072 and 1.532 < p.z < 1.618 and -0.036 < p.y < 0.020]
    jaw_l = max([p for p in vs if 1.490 < p.z < 1.525 and -0.065 < p.y < -0.015], key=lambda p: p.x)
    back_skull = max([p for p in vs if p.z > 1.55], key=lambda p: p.y)

    lm = {
        "crown": [round(c, 5) for c in crown],
        "glabella": [round(c, 5) for c in glabella],
        "brow_L": [round(c, 5) for c in brow_l],
        "eye_L": [round(c, 5) for c in eye_center_l],
        "eye_R": [round(-ec_x, 5), round(ec_y, 5), round(ec_z, 5)],
        "eye_cornea_front_y": round(cornea_front_y, 5),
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
    print(f"[head_hair_neck] Landmarks: mouth_mid={lm['mouth_mid']} nose_tip={lm['nose_tip']} ear_L={lm['ear_L_min']}..{lm['ear_L_max']}")
    return lm


def _repack_head_neck_uvs(head_obj: bpy.types.Object) -> np.ndarray:
    """Uniform aspect-preserving repack of hm08 head & neck UV islands into [0.02, 0.98] for 2K texel density."""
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
    print(f"[head_hair_neck] UV packed: head_polys={len(head_polys)} scale={h_scale:.3f}, neck_polys={len(neck_polys)} scale={n_scale:.3f}")
    return orig_uvs


def _rasterize_uv_buffers(
    head_obj: bpy.types.Object,
    orig_hm08_uvs: np.ndarray,
    size: int = TEX_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mesh = head_obj.data
    mw = head_obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()
    uv_data = mesh.uv_layers.active.data

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    hm_map = np.zeros((size, size, 2), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    w_verts = [mw @ v.co for v in mesh.vertices]
    w_nrms = [(nmat @ v.normal).normalized() for v in mesh.vertices]

    def raster_tri(u_pts, v_pts, p_pts, n_pts, h_pts):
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
        hm_map[py_i, px_i] = b0 * h_pts[0] + b1 * h_pts[1] + b2 * h_pts[2]
        mask[py_i, px_i] = True

    for poly in mesh.polygons:
        lis = list(poly.loop_indices)
        vis = list(poly.vertices)
        for k in range(1, len(lis) - 1):
            tri_l = (lis[0], lis[k], lis[k + 1])
            tri_v = (vis[0], vis[k], vis[k + 1])
            raster_tri(
                [uv_data[li].uv.x for li in tri_l],
                [uv_data[li].uv.y for li in tri_l],
                [np.array(w_verts[vi], dtype=np.float32) for vi in tri_v],
                [np.array(w_nrms[vi], dtype=np.float32) for vi in tri_v],
                [orig_hm08_uvs[li] for li in tri_l],
            )
    return pos_map, nrm_map, hm_map, mask


def _make_closed_card_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    grid_pts: List[List[Vector]],
    grid_nrms: List[List[Vector]],
    thickness: float = 0.00014,
    rim_uv: Tuple[float, float] = (0.001, 0.001),
    front_only_uv: bool = False,
    u_range: Tuple[float, float] = (0.0, 1.0),
    v_range: Tuple[float, float] = (0.0, 1.0),
) -> None:
    """Append a closed manifold micro-thin curved card strip (0 non-manifold edges, transparent walls)."""
    rows = len(grid_pts)
    cols = len(grid_pts[0])
    f_verts = [[bm.verts.new(grid_pts[r][c] + grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]
    b_verts = [[bm.verts.new(grid_pts[r][c] - grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    u_lo, u_hi = u_range
    v_lo, v_hi = v_range
    for r in range(rows - 1):
        v0 = v_lo + (v_hi - v_lo) * (r / float(rows - 1))
        v1 = v_lo + (v_hi - v_lo) * ((r + 1) / float(rows - 1))
        for c in range(cols - 1):
            u0 = u_lo + (u_hi - u_lo) * (c / float(cols - 1))
            u1 = u_lo + (u_hi - u_lo) * ((c + 1) / float(cols - 1))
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


def _ortho_frame(tangent: Vector, hint: Vector | None = None) -> Tuple[Vector, Vector]:
    t = tangent.normalized()
    up = hint if hint is not None else (Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.90 else Vector((1.0, 0.0, 0.0)))
    side = t.cross(up)
    if side.length < 1e-5:
        side = t.cross(Vector((0.0, 1.0, 0.0)))
    side.normalize()
    nrm = side.cross(t).normalized()
    return side, nrm


def _add_ribbon_from_spine(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine: List[Vector],
    widths: List[float],
    nrm_hints: List[Vector],
    thickness: float = 0.00012,
    arch_cup: float = 0.0012,
    cols: int = 5,
    front_only_uv: bool = False,
    u_range: Tuple[float, float] = (0.04, 0.96),
    v_range: Tuple[float, float] = (0.0, 1.0),
    clear_bvhs: Tuple[Tuple[BVHTree, float], ...] = (),
    head_ctr: Vector = Vector((0.0, -0.012, 1.608)),
) -> None:
    """Build a silky smooth parallel-transport cupped hair card with optional per-vertex BVH clearance (zero slicing!)."""
    rows = len(spine)
    # Initialize smooth parallel transport frame
    t0 = (spine[1] - spine[0]).normalized() if rows > 1 else Vector((0.0, 0.0, 1.0))
    h0 = nrm_hints[0].normalized() if nrm_hints[0].length > 1e-5 else Vector((0.0, 0.0, 1.0))
    side = t0.cross(h0)
    if side.length < 1e-4:
        side, h0 = _ortho_frame(t0)
    else:
        side.normalize()

    g_pts: List[List[Vector]] = []
    g_nrms: List[List[Vector]] = []
    for r in range(rows):
        if r == 0:
            tan = spine[1] - spine[0]
        elif r == rows - 1:
            tan = spine[-1] - spine[-2]
        else:
            tan = spine[r + 1] - spine[r - 1]
        tan = tan.normalized() if tan.length > 1e-6 else t0
        # Blend gently toward local surface normal hint while maintaining frame continuity (zero twist flips!)
        hint_raw = nrm_hints[r].normalized() if nrm_hints[r].length > 1e-5 else h0
        prev_side = side.copy()
        s_cand = tan.cross(hint_raw)
        if s_cand.length > 0.25:
            s_cand.normalize()
            if s_cand.dot(side) < 0:
                s_cand = -s_cand
            side = (side * 0.45 + s_cand * 0.55)
        side = side - tan * side.dot(tan)
        if side.length < 1e-5:
            side, hint = _ortho_frame(tan, hint_raw)
        else:
            side.normalize()
            hint = side.cross(tan).normalized()
            if hint.dot(hint_raw) < 0:
                hint = -hint
        if side.dot(prev_side) < 0:
            side = -side
            hint = side.cross(tan).normalized()
            if hint.dot(hint_raw) < 0:
                hint = -hint

        w = max(0.005, widths[r])
        sp_p = spine[r].copy()
        # Push CENTERLINE outside BVHs (preserves uniform lateral width -> ZERO pinched zero-area faces or non-manifold edges!)
        for bvh_c, min_clr in clear_bvhs:
            loc, bn, _bi, _bd = bvh_c.find_nearest(sp_p)
            if loc is not None and bn is not None:
                n_out = bn.normalized()
                if n_out.dot(loc - head_ctr) < 0:
                    n_out = -n_out
                signed_d = (sp_p - loc).dot(n_out)
                if signed_d < min_clr:
                    sp_p = loc + n_out * min_clr
        row_p, row_n = [], []
        for c in range(cols):
            u = c / float(cols - 1) - 0.5
            cup = arch_cup * (1.0 - 4.0 * u * u)
            row_p.append(sp_p + side * (u * w) + hint * cup)
            row_n.append((hint - side * (u * 0.20)).normalized())
        g_pts.append(row_p)
        g_nrms.append(row_n)
    _make_closed_card_strip(
        bm, uv_layer, g_pts, g_nrms, thickness=max(0.00030, thickness),
        front_only_uv=front_only_uv, u_range=u_range, v_range=v_range,
    )


def _add_twisted_tube(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine: List[Vector],
    rx_list: List[float],
    ry_list: List[float],
    twists: List[float],
    seg_circ: int = 12,
    v_repeat: float = 1.6,
    u_repeat: float = 1.0,
) -> None:
    """Build a closed manifold flattened-ribbon twisted hair bundle coil with strand-aligned UVs."""
    n = len(spine)
    rings = []
    # Parallel transport frame so coils never flip!
    t0 = (spine[1] - spine[0]).normalized()
    side, up = _ortho_frame(t0)
    for i in range(n):
        ti = (spine[1] - spine[0]) if i == 0 else ((spine[-1] - spine[-2]) if i == n - 1 else (spine[i + 1] - spine[i - 1]))
        ti.normalize()
        # Rotate side smoothly onto plane perpendicular to ti
        side = (side - ti * side.dot(ti))
        if side.length < 1e-5:
            side, up = _ortho_frame(ti)
        else:
            side.normalize()
            up = ti.cross(side).normalized()
        tw = twists[i]
        ct, st = math.cos(tw), math.sin(tw)
        ax_s = side * ct + up * st
        ax_u = -side * st + up * ct
        ring = []
        for j in range(seg_circ):
            ang = 2.0 * math.pi * j / float(seg_circ)
            # Subtle organic strand-bundle fluting around circumference
            flute = 1.0 + 0.14 * math.sin(ang * 3.0 + i * 0.45) + 0.08 * math.cos(ang * 5.0 - i * 0.3)
            p = spine[i] + ax_s * (math.cos(ang) * rx_list[i] * flute) + ax_u * (math.sin(ang) * ry_list[i] * flute)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for i in range(n - 1):
        v0 = v_repeat * i / float(n - 1)
        v1 = v_repeat * (i + 1) / float(n - 1)
        for j in range(seg_circ):
            nj = (j + 1) % seg_circ
            u0 = u_repeat * j / float(seg_circ)
            u1 = u_repeat * (j + 1) / float(seg_circ)
            f = bm.faces.new((rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]))
            set_uv(f, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    # Closed end caps (triangle fan around centroid -> 0 non-manifold edges)
    c0 = bm.verts.new(sum((v.co for v in rings[0]), Vector()) / float(seg_circ))
    c1 = bm.verts.new(sum((v.co for v in rings[-1]), Vector()) / float(seg_circ))
    for j in range(seg_circ):
        nj = (j + 1) % seg_circ
        f0 = bm.faces.new((rings[0][nj], rings[0][j], c0))
        set_uv(f0, [(0.5, 0.0), (0.5, 0.0), (0.5, 0.0)])
        f1 = bm.faces.new((rings[-1][j], rings[-1][nj], c1))
        set_uv(f1, [(0.5, 1.0), (0.5, 1.0), (0.5, 1.0)])


def _build_eyebrows(head_obj: bpy.types.Object, bvh: BVHTree, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build 1 front-textured skin-hugging (<= 0.58 mm) organically arched eyebrow card per side."""
    eye_l = Vector(lm["eye_L"])
    brow_l = Vector(lm["brow_L"])

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    off_n = 0.00036
    thickness = 0.00009
    rows, cols = 10, 26
    for side in (1.0, -1.0):
        g_pts, g_nrms = [], []
        for r in range(rows):
            tv = r / float(rows - 1) - 0.5
            row_p, row_n = [], []
            for c in range(cols):
                tu = c / float(cols - 1)
                ax = 0.0102 + tu * 0.0455
                z_c = (
                    (eye_l.z + 0.0154)
                    + 0.0046 * math.sin(min(1.0, tu / 0.90) * math.pi * 0.82)
                    - 0.0007 * (1.0 - _smoothstep(0.0, 0.22, tu))
                    - 0.0042 * max(0.0, tu - 0.58) ** 1.20 * 1.85
                )
                taper_in = 0.82 + 0.26 * _smoothstep(0.0, 0.22, tu)
                taper_out = 1.0 - 0.56 * _smoothstep(0.42, 1.0, tu) ** 1.15
                lh = 0.0168 * taper_in * taper_out
                z = z_c + tv * lh
                origin = Vector((side * ax, -0.220, z))
                hit_loc, hit_nrm, _idx, _dist = bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.16)
                if hit_loc is None or hit_nrm is None:
                    hit_loc, hit_nrm, _idx, _dist = bvh.find_nearest(Vector((side * ax, -0.15, z)))
                if hit_loc is None or hit_nrm is None:
                    hit_loc = Vector((side * ax, brow_l.y, z))
                    hit_nrm = Vector((0.0, -1.0, 0.15)).normalized()
                hn = hit_nrm.normalized()
                splay = max(0.0, tv + 0.5) * 0.00004
                row_p.append(hit_loc + hn * (off_n + splay))
                row_n.append(hn)
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=thickness, front_only_uv=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    clrs_mm, bad_facing = [], 0
    for f in bm.faces:
        if not any(lp[uv_layer].uv.x > 0.02 or lp[uv_layer].uv.y > 0.02 for lp in f.loops):
            continue
        if f.normal.y > 0.25:
            bad_facing += 1
        fc = f.calc_center_median()
        loc, nrm, _i, _d = bvh.find_nearest(fc)
        if loc is not None and nrm is not None:
            clrs_mm.append((fc - loc).dot(nrm.normalized()) * 1000.0)
    print(f"[head_hair_neck] Eyebrows clr_mm={min(clrs_mm):.3f}..{max(clrs_mm):.3f} bad_facing={bad_facing} n={len(clrs_mm)}")

    mesh = bpy.data.meshes.new("Clara_Eyebrows_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_Eyebrows", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_eyelashes(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build fine feathered upper lash-line hair cards nestled cleanly along the upper eyelid margins."""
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
        if 0.015 < p.x < 0.048 and p.y < ec_l.y - 0.004 and ec_l.z + 0.001 < p.z < ec_l.z + 0.010
        and abs((p - ec_l).length - cornea_r) < 0.0045
    ]
    cols = 10
    xs_bin = np.linspace(0.017, 0.046, cols)
    rim_pts_l = []
    for xb in xs_bin:
        near = [p for p in cand if abs(p.x - xb) < 0.0026]
        if near:
            best = min(near, key=lambda p: p.z)
            if not rim_pts_l or (best - rim_pts_l[-1]).length > 0.0014:
                rim_pts_l.append(best)
    if len(rim_pts_l) < 5:
        rim_pts_l = []
        for i in range(cols):
            u = i / float(cols - 1)
            ang = (u - 0.5) * 1.38
            x = ec_l.x + math.sin(ang) * 0.0138
            z = ec_l.z + 0.0048 * math.cos(ang * 1.05) + 0.0010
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
                lash_dir = (Vector((side * 0.25 * tu, -0.92, 0.26)) + rad * 0.16).normalized()
                lash_len = 0.0062 * (0.68 + 0.42 * math.sin(tu * math.pi * 0.92))
                row_p.append(base + rad * 0.0004 + lash_dir * (lash_len * tv))
                row_n.append(Vector((0.0, -0.35, 0.94)).normalized())
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00032)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_Eyelashes_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_Eyelashes", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _hairline_z_smooth(az: float) -> float:
    """Continuous smooth rounded female hairline covering ear-head crease & lower nape (ZERO buzzcut band!)."""
    a = abs(math.atan2(math.sin(az), math.cos(az)))  # [0, pi]
    k_az = np.array([0.00, 0.32, 0.65, 0.92, 1.18, 1.42, 1.68, 1.96, 2.28, 2.68, 3.1416], dtype=np.float64)
    k_hz = np.array([1.656, 1.658, 1.642, 1.610, 1.586, 1.586, 1.572, 1.528, 1.498, 1.488, 1.484], dtype=np.float64)
    return float(np.interp(a, k_az, k_hz))


def _build_hair_scalp_cap(head_obj: bpy.types.Object, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build silky-smooth closed manifold 56x22 radial loft scalp hair cap with soft fullness (+3..6 mm loft)."""
    head_bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    skull_c = Vector((0.0, -0.006, 1.602))
    n_az = 56
    n_ring = 22
    uv_rep = 3.0

    bun_dir = (BUN_BASE + BUN_AXIS * 0.008 - skull_c).normalized()

    def ray_head(d_vec: Vector) -> Tuple[Vector, Vector]:
        d = d_vec.normalized()
        origin = skull_c + d * 0.24
        loc, nrm, _idx, _dist = head_bvh.ray_cast(origin, -d, 0.24)
        if loc is None or nrm is None:
            loc, nrm, _idx, _dist = head_bvh.find_nearest(skull_c + d * 0.088)
        n = nrm.normalized() if nrm is not None else d
        if n.dot(d) < 0:
            n = -n
        return (loc if loc is not None else skull_c + d * 0.085), n

    outer_grid: List[List[Vector]] = []
    inner_grid: List[List[Vector]] = []
    for r in range(n_ring):
        tv = r / float(n_ring - 1)
        s = tv
        lift_env = _smoothstep(0.0, 0.22, tv)
        row_o, row_i = [], []
        for c in range(n_az):
            az = 2.0 * math.pi * c / float(n_az)
            a_abs = abs(math.atan2(math.sin(az), math.cos(az)))
            z_hl = _hairline_z_smooth(az)
            # Horizontal inward ray for rear/nape (a_abs > 1.8) so occipital curve never blocks lower nape hit!
            h_dir = Vector((math.sin(az), -math.cos(az), 0.0)).normalized()
            if a_abs > 1.80:
                p_org = Vector((h_dir.x * 0.22, -0.006 + h_dir.y * 0.22, z_hl))
                hit_hl, hit_hn, _hi, _hd = head_bvh.ray_cast(p_org, -h_dir, 0.24)
                if hit_hl is None or hit_hn is None:
                    hit_hl, hit_hn = ray_head(Vector((h_dir.x * 0.11, h_dir.y * 0.11, z_hl - skull_c.z)))
            else:
                p_probe = Vector((math.sin(az) * 0.11, -0.006 - math.cos(az) * 0.11, z_hl))
                hit_hl, hit_hn = ray_head(p_probe - skull_c)
            if 1.10 < a_abs < 1.98 and abs(hit_hl.x) > 0.070:
                hit_hl.x = math.copysign(0.070, hit_hl.x)
            if r == 0:
                p_surf, n_surf = hit_hl, hit_hn.normalized()
            else:
                d_hl = (hit_hl - skull_c).normalized()
                dot_v = max(-0.999, min(0.999, d_hl.dot(bun_dir)))
                om = math.acos(dot_v)
                if om < 1e-4:
                    d_r = bun_dir.copy()
                else:
                    d_r = (d_hl * math.sin((1.0 - s * 0.90) * om) + bun_dir * math.sin(s * 0.90 * om)) / math.sin(om)
                p_surf, n_surf = ray_head(d_r)
                # Guard: never allow rear/side ray to overshoot concave neck onto shoulders/trapezius!
                if p_surf.z < z_hl - 0.002:
                    z_t = max(z_hl, z_hl * (1.0 - s) + 1.665 * s)
                    p_org2 = Vector((h_dir.x * 0.22, -0.006 + h_dir.y * 0.22, z_t))
                    lh2, ln2, _i2, _d2 = head_bvh.ray_cast(p_org2, -h_dir, 0.24)
                    if lh2 is not None and ln2 is not None:
                        p_surf, n_surf = lh2, ln2.normalized()
                    else:
                        p_surf = hit_hl.lerp(BUN_BASE, s * 0.85)
                        n_surf = hit_hn.normalized()
                if p_surf.z < 1.482:
                    p_surf.z = 1.482
            bun_pull = math.exp(-((p_surf - BUN_BASE).length / 0.082) ** 2)
            side_puff = _smoothstep(1.54, 1.65, p_surf.z) * (0.65 + 0.35 * _smoothstep(-0.08, 0.04, p_surf.y))
            part_dip = math.exp(-((p_surf.x - 0.008) / 0.011) ** 2) * _smoothstep(0.00, -0.075, p_surf.y) * _smoothstep(1.63, 1.67, p_surf.z) * 0.0032 * lift_env
            strand_rip = (0.00055 * math.sin(az * 22.0) + 0.00032 * math.cos(az * 38.0 + tv * 3.0)) * lift_env
            lift = -0.00035 + lift_env * (0.0068 + 0.0046 * side_puff + 0.0042 * bun_pull) + strand_rip - part_dip
            row_o.append(p_surf + n_surf * lift)
            row_i.append(p_surf - n_surf * 0.0022)
        outer_grid.append(row_o)
        inner_grid.append(row_i)

    # Azimuth-only smooth on r=0,1 (keeps exact hairline Z while eliminating jagged steps around ears/temples!)
    for _ in range(2):
        for r in (0, 1):
            nxt_r = []
            for c in range(n_az):
                avg_c = (outer_grid[r][(c - 1) % n_az] + outer_grid[r][(c + 1) % n_az]) * 0.5
                nxt_r.append(outer_grid[r][c].lerp(avg_c, 0.35))
            outer_grid[r] = nxt_r

    # Smooth interior rings (r >= 2) leaving hairline rim flush down to ear/nape!
    for _ in range(3):
        nxt = [[p.copy() for p in row] for row in outer_grid]
        for r in range(2, n_ring - 1):
            for c in range(n_az):
                avg = (
                    outer_grid[r - 1][c] + outer_grid[r + 1][c]
                    + outer_grid[r][(c - 1) % n_az] + outer_grid[r][(c + 1) % n_az]
                ) * 0.25
                nxt[r][c] = outer_grid[r][c].lerp(avg, 0.40)
        outer_grid = nxt

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ov = [[bm.verts.new(p) for p in row] for row in outer_grid]
    iv = [[bm.verts.new(p) for p in row] for row in inner_grid]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for r in range(n_ring - 1):
        v0 = r / float(n_ring - 1)
        v1 = (r + 1) / float(n_ring - 1)
        for c in range(n_az):
            nc = (c + 1) % n_az
            u0 = uv_rep * c / float(n_az)
            u1 = uv_rep * (c + 1) / float(n_az)
            fo = bm.faces.new((ov[r][c], ov[r][nc], ov[r + 1][nc], ov[r + 1][c]))
            set_uv(fo, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            fi = bm.faces.new((iv[r][c], iv[r + 1][c], iv[r + 1][nc], iv[r][nc]))
            set_uv(fi, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    for c in range(n_az):
        nc = (c + 1) % n_az
        set_uv(bm.faces.new((ov[0][c], iv[0][c], iv[0][nc], ov[0][nc])), [(0.5, 0.02)] * 4)
    c_top_o = bm.verts.new(sum((v.co for v in ov[-1]), Vector()) / float(n_az))
    c_top_i = bm.verts.new(sum((v.co for v in iv[-1]), Vector()) / float(n_az))
    for c in range(n_az):
        nc = (c + 1) % n_az
        set_uv(bm.faces.new((ov[-1][c], ov[-1][nc], c_top_o)), [(0.5, 0.98)] * 3)
        set_uv(bm.faces.new((iv[-1][nc], iv[-1][c], c_top_i)), [(0.5, 0.98)] * 3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_HairScalpCap_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if mesh.uv_layers.active:
        mesh.uv_layers.active.name = "UVMap"
    obj = bpy.data.objects.new("Clara_HairScalpCap", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    print(f"[head_hair_neck] Full-loft HairScalpCap built: verts={len(mesh.vertices)} polys={len(mesh.polygons)}")
    return obj


def _build_hair_tie(col: bpy.types.Collection) -> bpy.types.Object:
    """Subtle dark matte elastic hair tie wrapped around bun base neck."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ax_u, ax_v = _ortho_frame(BUN_AXIS, Vector((1.0, 0.0, 0.0)))
    center = BUN_BASE + BUN_AXIS * 0.010
    n_maj, n_min = 32, 12
    major_r = 0.024
    rings = []
    for i in range(n_maj):
        th = 2.0 * math.pi * i / float(n_maj)
        radial = ax_u * math.cos(th) + ax_v * math.sin(th)
        c = center + radial * (major_r + 0.0012 * math.sin(th * 3.0)) + BUN_AXIS * (0.0012 * math.cos(th * 2.0))
        minor_r = 0.0040
        ring = []
        for j in range(n_min):
            ph = 2.0 * math.pi * j / float(n_min)
            p = c + radial * (math.cos(ph) * minor_r * 0.9) + BUN_AXIS * (math.sin(ph) * minor_r * 1.15)
            ring.append(bm.verts.new(p))
        rings.append(ring)
    for i in range(n_maj):
        ni = (i + 1) % n_maj
        for j in range(n_min):
            nj = (j + 1) % n_min
            f = bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
            for lp in f.loops:
                lp[uv_layer].uv = (i / float(n_maj), j / float(n_min))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_HairTie_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_HairTie", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def _build_messy_bun_core(col: bpy.types.Collection) -> bpy.types.Object:
    """Compact 0.85x hidden inner volume support core beneath 42 tangential messy bun hair cards (no clay rolls!)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    x_dir = Vector((1.0, 0.0, 0.0))
    u_dir = BUN_AXIS.cross(x_dir).normalized()
    if u_dir.z < 0:
        u_dir = -u_dir

    # Scale inner core to 0.85x around BUN_CENTER so outer feathery cards form the real textured silhouette!
    def local_to_world(lx: float, lu: float, la: float) -> Vector:
        return BUN_CENTER + (x_dir * lx + u_dir * lu + BUN_AXIS * la) * 0.85

    core_spine = []
    for k in range(26):
        t = k / 25.0
        ang = t * math.pi * 2.15
        core_spine.append(local_to_world(0.017 * math.cos(ang), 0.015 * math.sin(ang) + 0.002, -0.008 + 0.018 * math.sin(ang * 0.85)))
    _add_twisted_tube(
        bm, uv_layer, core_spine,
        [0.016 + 0.0025 * math.sin(i * 0.45) for i in range(26)],
        [0.012 + 0.0018 * math.cos(i * 0.40) for i in range(26)],
        [i * 0.16 for i in range(26)],
        seg_circ=12, v_repeat=2.2,
    )

    coil_specs = [
        (28, 0.029, 0.026, -0.019, 0.016, 0.1, 2.25 * math.pi, 0.0145, 0.0078, 0.0, 0.22),
        (28, 0.032, 0.028, -0.004, 0.020, 0.8, 2.05 * math.pi, 0.0150, 0.0075, 1.3, 0.24),
        (26, 0.027, 0.031, 0.009, 0.018, 2.1, 1.95 * math.pi, 0.0135, 0.0070, 2.4, 0.26),
        (24, 0.024, 0.024, 0.016, 0.014, -0.6, 1.85 * math.pi, 0.0120, 0.0064, 0.6, 0.28),
        (22, 0.012, 0.014, 0.014, 0.012, 0.3, 1.80 * math.pi, 0.0125, 0.0075, 1.1, 0.25),
    ]
    for ci, (np_c, rx, ru, a0, a_amp, th0, span, wb, hb, ph, twr) in enumerate(coil_specs):
        pts, rxs, rys, tws = [], [], [], []
        for k in range(np_c):
            t = k / float(np_c - 1)
            th = th0 + span * t
            wob = 1.0 + 0.10 * math.sin(t * math.pi * 3.0 + ph)
            lx = rx * math.cos(th) * wob
            lu = ru * math.sin(th) * (1.0 + 0.09 * math.cos(t * math.pi * 2.5 - ph))
            la = a0 + a_amp * math.sin(th * 0.9 + ph) + 0.006 * math.sin(t * math.pi)
            tuck = 0.72 + 0.28 * math.sin(t * math.pi) ** 0.45
            pts.append(local_to_world(lx * tuck, lu * tuck, la))
            taper = 0.56 + 0.44 * math.sin(t * math.pi) ** 0.55
            rxs.append(wb * taper * (0.92 + 0.12 * math.sin(t * 6.0 + ci)))
            rys.append(hb * taper)
            tws.append(ph + t * twr * np_c)
        _add_twisted_tube(bm, uv_layer, pts, rxs, rys, tws, seg_circ=12, v_repeat=1.8, u_repeat=1.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_HairBunCore_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_HairBunCore", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    print(f"[head_hair_neck] Hidden 0.85x HairBunCore built: verts={len(mesh.vertices)} Z={min(zs):.4f}..{max(zs):.4f} Y={min(ys):.4f}..{max(ys):.4f}")
    return obj


def _build_feathered_hair_cards(head_bvh: BVHTree, cap_obj: bpy.types.Object, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Continuous full-length hairline->bun tucked cards, face-framing drapes, nape wisps, and 62 messy bun wrap/flyaway cards."""
    cap_bvh = common_utils.build_bvh_from_object(cap_obj, evaluated=False)
    rng = np.random.default_rng(7411)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    head_ctr = Vector((0.0, -0.006, 1.602))

    def snap_to_cap(p: Vector, lift: float = 0.0018) -> Tuple[Vector, Vector]:
        loc, nrm, _i, _d = cap_bvh.find_nearest(p)
        if loc is None or nrm is None:
            loc, nrm, _i, _d = head_bvh.find_nearest(p)
        if loc is None or nrm is None:
            return p, (p - head_ctr).normalized()
        n = nrm.normalized()
        if n.dot(p - head_ctr) < 0:
            n = -n
        return loc + n * lift, n

    def add_wisp(
        pts_ctrl: List[Vector],
        w_root: float,
        w_tip: float,
        n_hint: Vector,
        v_lo: float = 0.0,
        v_hi: float = 0.99,
        cup: float = 0.0008,
        rows: int = 14,
        cols: int = 5,
        clear_bvhs: Tuple[Tuple[BVHTree, float], ...] = (),
        front_only_uv: bool = False,
    ):
        t_vals = np.linspace(0.0, 1.0, rows)
        pts_arr = np.array([[p.x, p.y, p.z] for p in pts_ctrl], dtype=np.float64)
        m = len(pts_ctrl) - 1
        spine = []
        for t in t_vals:
            acc = np.zeros(3)
            for j in range(m + 1):
                acc += math.comb(m, j) * (t ** j) * ((1.0 - t) ** (m - j)) * pts_arr[j]
            spine.append(Vector(acc.tolist()))
        widths = [w_root * (1.0 - t) + w_tip * t for t in t_vals]
        hints = [n_hint.normalized()] * rows
        _add_ribbon_from_spine(
            bm, uv_layer, spine, widths, hints,
            thickness=0.00018, arch_cup=cup, cols=cols,
            front_only_uv=front_only_uv, v_range=(v_lo, v_hi),
            clear_bvhs=clear_bvhs, head_ctr=head_ctr,
        )

    # --- Tier A: 28 Continuous FULL-LENGTH Hairline -> Bun Tie Cards (t=0 tucked -3.2 mm INSIDE cap -> ZERO cut root strips/sawtooth!) ---
    n_crown = 28
    for i in range(n_crown):
        az = 2.0 * math.pi * (i + float(rng.uniform(-0.12, 0.12))) / float(n_crown)
        a_abs = abs(math.atan2(math.sin(az), math.cos(az)))
        z0 = _hairline_z_smooth(az) + 0.009  # cleanly inside smooth cap rim!
        dir_xy = Vector((math.sin(az), -math.cos(az), 0.0)).normalized()
        p_probe = Vector((dir_xy.x * 0.22, -0.006 + dir_xy.y * 0.22, z0))
        hit_loc, _hn, _idx, _d = head_bvh.ray_cast(p_probe, -dir_xy, 0.24)
        if hit_loc is None:
            hit_loc = Vector((dir_xy.x * 0.070, -0.006 + dir_xy.y * 0.074, z0))
        if 1.10 < a_abs < 1.98 and abs(hit_loc.x) > 0.070:
            hit_loc.x = math.copysign(0.070, hit_loc.x)
        target_bun = BUN_BASE + Vector((math.sin(az) * 0.020, -math.cos(az) * 0.015, 0.012))
        spine, widths, hints = [], [], []
        n_s = 16
        w0 = float(rng.uniform(0.028, 0.040))
        mid_lift = float(rng.uniform(0.0016, 0.0044))
        for k in range(n_s):
            t = k / float(n_s - 1)
            raw = hit_loc.lerp(target_bun, t)
            root_ramp = _smoothstep(0.0, 0.28, t)
            tip_ramp = _smoothstep(1.0, 0.80, t)
            env_lift = -0.0032 * (1.0 - root_ramp) + mid_lift * math.sin(t * math.pi) * root_ramp * (0.4 + 0.6 * tip_ramp)
            p_c, n_c = snap_to_cap(raw, lift=env_lift)
            spine.append(p_c)
            widths.append(w0 * (0.86 + 0.30 * math.sin(t * math.pi) - 0.18 * t))
            hints.append(n_c)
        _add_ribbon_from_spine(
            bm, uv_layer, spine, widths, hints,
            thickness=0.00030, arch_cup=0.0008, cols=5,
            front_only_uv=True, v_range=(0.0, 0.99),
            clear_bvhs=(), head_ctr=head_ctr,
        )

    # --- Tier B: Softer Arched Forehead Parting Veils & Face-Framing Temple/Cheekbone Drapes (refs/front.jpg!) ---
    clear_face = ((head_bvh, 0.0034),)
    # Soft off-center parted forehead hairline sweep drapes (breaks up horizontal forehead line at Z≈1.655!)
    add_wisp([Vector((0.008, -0.095, 1.664)), Vector((0.036, -0.092, 1.652)), Vector((0.064, -0.078, 1.632)), Vector((0.076, -0.060, 1.602))], 0.024, 0.013, Vector((0.35, -0.90, 0.22)), clear_bvhs=clear_face)
    add_wisp([Vector((0.004, -0.095, 1.664)), Vector((-0.028, -0.094, 1.654)), Vector((-0.058, -0.080, 1.634)), Vector((-0.074, -0.060, 1.604))], 0.024, 0.013, Vector((-0.35, -0.90, 0.22)), clear_bvhs=clear_face)

    # LEFT (+X, viewer right in Front): fuller looser wispy face-framing tendrils curving past cheekbones
    left_wisps = [
        ([Vector((0.048, -0.076, 1.652)), Vector((0.074, -0.074, 1.614)), Vector((0.080, -0.064, 1.572)), Vector((0.074, -0.056, 1.526))], 0.024, 0.014, Vector((0.76, -0.65, 0.05))),
        ([Vector((0.058, -0.058, 1.646)), Vector((0.082, -0.054, 1.604)), Vector((0.084, -0.044, 1.562)), Vector((0.076, -0.038, 1.520))], 0.022, 0.012, Vector((0.90, -0.42, 0.0))),
        ([Vector((0.066, -0.038, 1.642)), Vector((0.085, -0.034, 1.598)), Vector((0.085, -0.028, 1.554))], 0.018, 0.010, Vector((0.96, -0.22, 0.0))),
        ([Vector((0.024, -0.095, 1.660)), Vector((0.056, -0.088, 1.640)), Vector((0.078, -0.068, 1.604))], 0.024, 0.013, Vector((0.45, -0.88, 0.15))),
    ]
    for pts, wr, wt, nh in left_wisps:
        add_wisp(pts, wr, wt, nh, v_lo=0.0, v_hi=0.99, clear_bvhs=clear_face)

    # RIGHT (-X, viewer left in Front): delicate slightly shorter tendrils clear of right-cheek smudge
    right_wisps = [
        ([Vector((-0.048, -0.076, 1.652)), Vector((-0.074, -0.074, 1.616)), Vector((-0.080, -0.064, 1.578)), Vector((-0.074, -0.056, 1.538))], 0.022, 0.013, Vector((-0.76, -0.65, 0.05))),
        ([Vector((-0.058, -0.056, 1.646)), Vector((-0.082, -0.052, 1.606)), Vector((-0.083, -0.042, 1.566))], 0.020, 0.011, Vector((-0.90, -0.42, 0.0))),
        ([Vector((-0.024, -0.095, 1.660)), Vector((-0.056, -0.088, 1.640)), Vector((-0.078, -0.068, 1.608))], 0.022, 0.012, Vector((-0.45, -0.88, 0.15))),
    ]
    for pts, wr, wt, nh in right_wisps:
        add_wisp(pts, wr, wt, nh, v_lo=0.0, v_hi=0.99, clear_bvhs=clear_face)

    # --- Tier C: Behind-Ear Tendrils & 14 Soft Nape Baby-Hair Wisps (tucked inside lowered 1.484 m nape!) ---
    clear_nape = ((head_bvh, 0.0022),)
    for side in (1.0, -1.0):
        add_wisp(
            [Vector((side * 0.065, 0.020, 1.580)), Vector((side * 0.072, 0.030, 1.542)), Vector((side * 0.064, 0.038, 1.500))],
            0.014, 0.007, Vector((side * 0.78, 0.62, 0.0)), v_lo=0.0, v_hi=0.99, clear_bvhs=clear_nape,
        )
    for i in range(14):
        u = i / 13.0 - 0.5
        x0 = u * 0.084 + float(rng.uniform(-0.003, 0.003))
        z0 = 1.506 + 0.014 * (4.0 * u * u) + float(rng.uniform(-0.003, 0.003))
        p0, n0 = snap_to_cap(Vector((x0, 0.054, z0)), lift=-0.0012)
        drop = float(rng.uniform(0.026, 0.048))
        flare = float(rng.uniform(0.004, 0.011))
        dx_out = u * 0.012 + float(rng.uniform(-0.005, 0.005))
        add_wisp(
            [p0, p0 + Vector((dx_out * 0.4, flare * 0.5, -drop * 0.45)), p0 + Vector((dx_out, flare, -drop))],
            float(rng.uniform(0.013, 0.019)), 0.007, n0, v_lo=0.0, v_hi=0.99, rows=10, cols=4, clear_bvhs=clear_nape,
        )

    # --- Tier D: 42 Tangential Layered Messy Bun Wrap Cards + 20 Loose Curving Flyaway Wisps (refs/left_profile.jpg!) ---
    x_dir = Vector((1.0, 0.0, 0.0))
    u_dir = BUN_AXIS.cross(x_dir).normalized()
    if u_dir.z < 0:
        u_dir = -u_dir

    def b_pt(lx: float, lu: float, la: float) -> Vector:
        return BUN_CENTER + x_dir * lx + u_dir * lu + BUN_AXIS * la

    def soft_z(pp: Vector) -> Vector:
        if pp.z > 1.748:
            pp.z = min(1.754, 1.748 + (pp.z - 1.748) * 0.45)
        return pp

    # 24 wider airy tangential cards sheathing the 0.85x inner core (prevents black transparent-bounce stacking!)
    for i in range(24):
        th0 = 2.0 * math.pi * i / 24.0 + float(rng.uniform(-0.18, 0.18))
        span = float(rng.uniform(1.45, 2.40)) * (1.0 if i % 2 == 0 else -1.0)
        rx = float(rng.uniform(0.030, 0.044))
        ru = float(rng.uniform(0.028, 0.043))
        a_base = float(rng.uniform(-0.022, 0.026))
        a_swirl = float(rng.uniform(-0.015, 0.018))
        ctrl = []
        for k in range(4):
            tk = k / 3.0
            th = th0 + span * tk
            bulge = 0.90 + 0.24 * math.sin(tk * math.pi)
            pp = b_pt(rx * bulge * math.cos(th), ru * bulge * math.sin(th), a_base + a_swirl * math.sin(tk * math.pi))
            ctrl.append(soft_z(pp))
        n_out = ((ctrl[1] + ctrl[2]) * 0.5 - BUN_CENTER).normalized()
        add_wisp(
            ctrl, float(rng.uniform(0.028, 0.040)), float(rng.uniform(0.018, 0.028)),
            n_out, v_lo=0.0, v_hi=0.99, cup=0.0014, rows=12, cols=4,
        )

    # 20 loose curving flyaway wisps & trailing rear tails breaking up the messy bun silhouette!
    for i in range(20):
        th = 2.0 * math.pi * i / 20.0 + float(rng.uniform(-0.15, 0.15))
        rad0 = float(rng.uniform(0.022, 0.036))
        a0 = float(rng.uniform(-0.018, 0.022))
        p0 = b_pt(rad0 * math.cos(th), rad0 * math.sin(th), a0)
        if i % 3 == 0:
            # Loose trailing messy tail ends arcing back & down (refs/left_profile.jpg & back.jpg!)
            p1 = p0 + Vector((float(rng.uniform(-0.016, 0.016)), float(rng.uniform(0.024, 0.042)), float(rng.uniform(-0.006, 0.014))))
            p2 = p1 + Vector((float(rng.uniform(-0.020, 0.020)), float(rng.uniform(0.010, 0.026)), float(rng.uniform(-0.048, -0.020))))
        else:
            # Airy haloing curls fanning +10..24 mm outside bun surface!
            th2 = th + float(rng.uniform(0.65, 1.25)) * (1.0 if i % 2 == 0 else -1.0)
            rad1 = rad0 + float(rng.uniform(0.014, 0.024))
            p1 = b_pt(rad1 * math.cos(0.5 * (th + th2)), rad1 * math.sin(0.5 * (th + th2)), a0 + float(rng.uniform(-0.012, 0.016)))
            rad2 = rad0 + float(rng.uniform(0.010, 0.022))
            p2 = b_pt(rad2 * math.cos(th2), rad2 * math.sin(th2), a0 + float(rng.uniform(-0.018, 0.018)))
        for pp in (p0, p1, p2):
            soft_z(pp)
        n_out = ((p1 - BUN_CENTER).normalized() + BUN_AXIS * 0.25).normalized()
        add_wisp(
            [p0, p1, p2], float(rng.uniform(0.012, 0.021)), float(rng.uniform(0.008, 0.014)),
            n_out, v_lo=0.0, v_hi=0.99, cup=0.0008, rows=12, cols=4,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Clara_HairCards_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Clara_HairCards", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    print(f"[head_hair_neck] Smooth HairCards built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} Z={min(zs):.4f}..{max(zs):.4f}")
    return obj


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
    scalp_cap: bpy.types.Object,
    bun_core: bpy.types.Object,
    hair_tie: bpy.types.Object,
    hair_cards: bpy.types.Object,
    tex_info: dict,
) -> None:
    # 1. Head / Face / Neck 2K PBR Skin Shader (sheen=0.0, roughness>=0.045, OpenGL +Y normal)
    smat, nt, bsdf, _ = common_utils._new_material("Mat_Clara_HeadSkin")
    img_alb = _load_packed_image(Path(tex_info["albedo"]), "sRGB")
    img_nrm = _load_packed_image(Path(tex_info["normal"]), "Non-Color")
    img_rgh = _load_packed_image(Path(tex_info["roughness"]), "Non-Color")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = img_alb
    t_alb.location = (-420, 260)
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = img_rgh
    t_rgh.location = (-420, -20)
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = img_nrm
    t_nrm.location = (-680, -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = 1.0
    nmap.location = (-360, -300)
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.010
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.20)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.02
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.40)

    head_obj.data.materials.clear()
    head_obj.data.materials.append(smat)
    for p in head_obj.data.polygons:
        p.use_smooth = True

    # 2. Multi-Layer Clara_Eyes (slot 0 = sclera/iris brown_eye.png, slot 1 = glTF-native dark-alpha cornea)
    emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Clara_EyeIrisSclera")
    img_eye = _load_packed_image(Path(tex_info["eye"]), "sRGB")
    etex = ent.nodes.new("ShaderNodeTexImage")
    etex.image = img_eye
    etex.location = (-360, 120)
    ent.links.new(etex.outputs["Color"], ebsdf.inputs["Base Color"])
    ebsdf.inputs["Roughness"].default_value = _clamp_r(0.20)
    ebsdf.inputs["IOR"].default_value = 1.40
    ebsdf.inputs["Specular IOR Level"].default_value = 0.38
    ebsdf.inputs["Subsurface Weight"].default_value = 0.05
    ebsdf.inputs["Subsurface Scale"].default_value = 0.004
    ebsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.32, 0.20)
    ebsdf.inputs["Sheen Weight"].default_value = 0.0
    ebsdf.inputs["Coat Weight"].default_value = 0.0
    ebsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.18)

    emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Clara_EyeCornea")
    cbsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    cbsdf.inputs["Alpha"].default_value = 0.03
    cbsdf.inputs["Roughness"].default_value = _clamp_r(0.045)
    cbsdf.inputs["IOR"].default_value = 1.40
    cbsdf.inputs["Specular IOR Level"].default_value = 1.0
    cbsdf.inputs["Coat Weight"].default_value = 1.0
    cbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.045)
    cbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(emat_cornea, "surface_render_method"):
        emat_cornea.surface_render_method = "BLENDED"

    eyes_obj.data.materials.clear()
    eyes_obj.data.materials.append(emat_inner)
    eyes_obj.data.materials.append(emat_cornea)
    # Assign outer cornea shells (<=265 verts) to slot 1, inner iris/sclera shells (277v) to slot 0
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

    # 3. Teeth & Tongue (roughness/coat_roughness >= 0.045, sheen=0.0)
    tmat, _, tbsdf, _ = common_utils._new_material("Mat_Clara_Teeth")
    tbsdf.inputs["Base Color"].default_value = (0.80, 0.77, 0.69, 1.0)
    tbsdf.inputs["Roughness"].default_value = _clamp_r(0.26)
    tbsdf.inputs["IOR"].default_value = 1.54
    tbsdf.inputs["Subsurface Weight"].default_value = 0.14
    tbsdf.inputs["Subsurface Scale"].default_value = 0.004
    tbsdf.inputs["Sheen Weight"].default_value = 0.0
    tbsdf.inputs["Coat Weight"].default_value = 0.35
    tbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.085)
    teeth_obj.data.materials.clear()
    teeth_obj.data.materials.append(tmat)

    gmat, _, gbsdf, _ = common_utils._new_material("Mat_Clara_Tongue")
    gbsdf.inputs["Base Color"].default_value = (0.36, 0.12, 0.12, 1.0)
    gbsdf.inputs["Roughness"].default_value = _clamp_r(0.40)
    gbsdf.inputs["IOR"].default_value = 1.38
    gbsdf.inputs["Subsurface Weight"].default_value = 0.25
    gbsdf.inputs["Subsurface Scale"].default_value = 0.006
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gbsdf.inputs["Coat Weight"].default_value = 0.22
    gbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.11)
    tongue_obj.data.materials.clear()
    tongue_obj.data.materials.append(gmat)

    # 4. Feathered Eyebrow & Upper Lash Cards (sheen=0.0, BLENDED alpha)
    def build_alpha_card_mat(mat_name: str, png_path: Path, rough: float) -> bpy.types.Material:
        mat, mnt, mbsdf, _ = common_utils._new_material(mat_name)
        tn = mnt.nodes.new("ShaderNodeTexImage")
        tn.image = _load_packed_image(png_path, "sRGB")
        tn.extension = "CLIP"
        tn.location = (-360, 120)
        mnt.links.new(tn.outputs["Color"], mbsdf.inputs["Base Color"])
        mnt.links.new(tn.outputs["Alpha"], mbsdf.inputs["Alpha"])
        mbsdf.inputs["Roughness"].default_value = _clamp_r(rough)
        mbsdf.inputs["Specular IOR Level"].default_value = 0.30
        mbsdf.inputs["Sheen Weight"].default_value = 0.0
        mbsdf.inputs["Coat Weight"].default_value = 0.0
        mbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.28)
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        return mat

    brows_obj.data.materials.clear()
    brows_obj.data.materials.append(build_alpha_card_mat("Mat_Clara_Eyebrows", Path(tex_info["eyebrow"]), 0.56))
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(build_alpha_card_mat("Mat_Clara_Eyelashes", Path(tex_info["eyelash"]), 0.52))

    # 5. Opaque Multi-Tone Chestnut Hair Cap & Bun Coils (sheen=0.0, glossy hair clearcoat accent!)
    cap_mat, cnt, cbsdf_h, _ = common_utils._new_material("Mat_Clara_HairBase")
    img_cap_a = _load_packed_image(Path(tex_info["hair_cap_albedo"]), "sRGB")
    img_cap_n = _load_packed_image(Path(tex_info["hair_cap_normal"]), "Non-Color")
    img_cap_r = _load_packed_image(Path(tex_info["hair_cap_roughness"]), "Non-Color")
    ca_n = cnt.nodes.new("ShaderNodeTexImage"); ca_n.image = img_cap_a; ca_n.location = (-440, 260)
    cr_n = cnt.nodes.new("ShaderNodeTexImage"); cr_n.image = img_cap_r; cr_n.location = (-440, -10)
    cn_n = cnt.nodes.new("ShaderNodeTexImage"); cn_n.image = img_cap_n; cn_n.location = (-700, -280)
    cnmap = cnt.nodes.new("ShaderNodeNormalMap"); cnmap.uv_map = "UVMap"; cnmap.inputs["Strength"].default_value = 0.85; cnmap.location = (-380, -280)
    cnt.links.new(ca_n.outputs["Color"], cbsdf_h.inputs["Base Color"])
    cnt.links.new(cr_n.outputs["Color"], cbsdf_h.inputs["Roughness"])
    cnt.links.new(cn_n.outputs["Color"], cnmap.inputs["Color"])
    cnt.links.new(cnmap.outputs["Normal"], cbsdf_h.inputs["Normal"])
    cbsdf_h.inputs["Specular IOR Level"].default_value = 0.16
    cbsdf_h.inputs["Coat Weight"].default_value = 0.0
    cbsdf_h.inputs["Coat Roughness"].default_value = _clamp_r(0.50)
    cbsdf_h.inputs["Sheen Weight"].default_value = 0.0
    for ho in (scalp_cap, bun_core):
        ho.data.materials.clear()
        ho.data.materials.append(cap_mat)

    # 6. Feathered Alpha-Cutout Chestnut Hair Cards (sheen=0.0, soft natural matte-satin hair!)
    hc_mat, hnt, hbsdf, _ = common_utils._new_material("Mat_Clara_HairCards")
    img_ha = _load_packed_image(Path(tex_info["hair_strand_albedo"]), "sRGB")
    img_h_alp = _load_packed_image(Path(tex_info["hair_strand_alpha"]), "Non-Color")
    img_hn = _load_packed_image(Path(tex_info["hair_strand_normal"]), "Non-Color")
    img_hr = _load_packed_image(Path(tex_info["hair_strand_roughness"]), "Non-Color")
    ha_n = hnt.nodes.new("ShaderNodeTexImage"); ha_n.image = img_ha; ha_n.extension = "CLIP"; ha_n.location = (-460, 280)
    hal_n = hnt.nodes.new("ShaderNodeTexImage"); hal_n.image = img_h_alp; hal_n.extension = "CLIP"; hal_n.location = (-460, 20)
    hr_n = hnt.nodes.new("ShaderNodeTexImage"); hr_n.image = img_hr; hr_n.extension = "CLIP"; hr_n.location = (-460, -240)
    hn_n = hnt.nodes.new("ShaderNodeTexImage"); hn_n.image = img_hn; hn_n.extension = "CLIP"; hn_n.location = (-720, -480)
    hnmap = hnt.nodes.new("ShaderNodeNormalMap"); hnmap.uv_map = "UVMap"; hnmap.inputs["Strength"].default_value = 0.90; hnmap.location = (-400, -480)
    hnt.links.new(ha_n.outputs["Color"], hbsdf.inputs["Base Color"])
    hnt.links.new(hal_n.outputs["Color"], hbsdf.inputs["Alpha"])
    hnt.links.new(hr_n.outputs["Color"], hbsdf.inputs["Roughness"])
    hnt.links.new(hn_n.outputs["Color"], hnmap.inputs["Color"])
    hnt.links.new(hnmap.outputs["Normal"], hbsdf.inputs["Normal"])
    hbsdf.inputs["Specular IOR Level"].default_value = 0.24
    hbsdf.inputs["Coat Weight"].default_value = 0.02
    hbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.46)
    hbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(hc_mat, "surface_render_method"):
        hc_mat.surface_render_method = "BLENDED"
    hair_cards.data.materials.clear()
    hair_cards.data.materials.append(hc_mat)

    # 7. Matte Elastic Hair Tie
    ht_mat, _, ht_bsdf, _ = common_utils._new_material("Mat_Clara_HairTie")
    ht_bsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#1D1917"), 1.0)
    ht_bsdf.inputs["Roughness"].default_value = _clamp_r(0.84)
    ht_bsdf.inputs["Sheen Weight"].default_value = 0.0
    ht_bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.50)
    hair_tie.data.materials.clear()
    hair_tie.data.materials.append(ht_mat)


def main() -> None:
    bp = common_utils.load_blueprint(BLUEPRINT_PATH)
    skin_hex = bp["materials"]["skin_warm"]["srgb_hex"]
    hair_hex = bp["materials"]["hair_chestnut"]["srgb_hex"]
    blood_hex = bp["materials"]["labcoat_blood_rust"]["srgb_hex"]

    common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection("PART_HEAD_HAIR_NECK")

    objs = _load_part_objects(col)
    head_obj = objs["Clara_BaseBody"]
    eyes_obj = objs["Clara_Eyes"]
    teeth_obj = objs["Clara_Teeth"]
    tongue_obj = objs["Clara_Tongue"]

    head_obj, n_caps = _extract_head_neck_collar(head_obj)
    landmarks = _refine_facial_anatomy(head_obj, eyes_obj)
    orig_hm08_uvs = _repack_head_neck_uvs(head_obj)
    uv_pos, uv_nrm, uv_hm08, uv_mask = _rasterize_uv_buffers(head_obj, orig_hm08_uvs, size=TEX_SIZE)

    tex_info = generate_head_textures.generate_all_head_textures(
        out_dir=TEX_DIR,
        uv_pos=uv_pos,
        uv_nrm=uv_nrm,
        uv_hm08=uv_hm08,
        uv_mask=uv_mask,
        mpfb_skin_path=MPFB_SKIN_PNG,
        mpfb_eye_path=MPFB_EYE_PNG,
        landmarks=landmarks,
        skin_hex=skin_hex,
        hair_hex=hair_hex,
        blood_hex=blood_hex,
    )
    print(f"[head_hair_neck] Textures generated: {json.dumps(tex_info)}")

    head_bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    brows_obj = _build_eyebrows(head_obj, head_bvh, landmarks, col)
    lashes_obj = _build_eyelashes(head_obj, eyes_obj, col)
    scalp_cap = _build_hair_scalp_cap(head_obj, landmarks, col)
    hair_tie = _build_hair_tie(col)
    bun_core = _build_messy_bun_core(col)
    hair_cards = _build_feathered_hair_cards(head_bvh, scalp_cap, landmarks, col)

    _assign_all_materials(
        head_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj,
        scalp_cap, bun_core, hair_tie, hair_cards, tex_info,
    )

    all_objs = (head_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj, scalp_cap, hair_tie, bun_core, hair_cards)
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
        print(f"[head_hair_neck] Mesh {o.name}: {info}")

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[head_hair_neck] WARN pack_all: {exc}")

    # Audit BSDF invariants strictly
    r_min_m, r_max_m, _ = tex_info["roughness_min_max_mean"]
    rough_audit = {}
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                r_in = n.inputs["Roughness"]
                cr_in = n.inputs["Coat Roughness"]
                sh_in = n.inputs["Sheen Weight"]
                rough_audit[m.name] = {
                    "roughness": f"LINKED" if r_in.is_linked else round(float(r_in.default_value), 4),
                    "coat_roughness": round(float(cr_in.default_value), 4),
                    "sheen_weight": round(float(sh_in.default_value), 4),
                }
                if not r_in.is_linked and r_in.default_value < MIN_ROUGHNESS:
                    raise RuntimeError(f"Roughness violation on {m.name}")
                if cr_in.default_value < MIN_ROUGHNESS:
                    raise RuntimeError(f"Coat roughness violation on {m.name}")
                if sh_in.default_value > 1e-6:
                    raise RuntimeError(f"Sheen violation on {m.name}")

    all_pts = [o.matrix_world @ v.co for o in all_objs for v in o.data.vertices]
    head_pts = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    meta = {
        "part": "01_head_hair_neck",
        "collection": "PART_HEAD_HAIR_NECK",
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "source_base_body": str(BASE_BLEND),
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "head_bare_bounds_m": {
            "min": [round(min(p[i] for p in head_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in head_pts), 5) for i in range(3)],
        },
        "total_bounds_with_hair_m": {
            "min": [round(min(p[i] for p in all_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in all_pts), 5) for i in range(3)],
        },
        "bun_anchor_m": {
            "base": [round(c, 5) for c in BUN_BASE],
            "center": [round(c, 5) for c in BUN_CENTER],
            "axis": [round(c, 5) for c in BUN_AXIS],
            "crown_peak_z": round(max(p.z for p in all_pts), 5),
        },
        "landmarks_m": landmarks,
        "collar_boundary_caps": n_caps,
        "meshes": mesh_stats,
        "textures": tex_info,
        "skin_roughness_min_max": [r_min_m, r_max_m],
        "roughness_audit": rough_audit,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[head_hair_neck] SAVED {OUT_BLEND} (hair_crown_z={meta['bun_anchor_m']['crown_peak_z']:.5f} m)")


if __name__ == "__main__":
    main()
