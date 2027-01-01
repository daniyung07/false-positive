"""Build Wave 2A PART_HEAD_FACE_PONYTAIL — Character #02 Elena 'Sentry' Vance (1.740 m).

Reads parts/00_base_body/base_body.blend (read-only), extracts Elena_Head (head, ears, neck &
upper-collar V-skin, Z >= 1.420 m), refines ~28-32yo athletic Caucasian female likeness
symmetrically (X=0.000) incl. softened upper-helix ear tips, generates 2K PBR skin + cool
slate-blue eye + dark-brown feathered brows/lashes + 2K dark-chestnut anisotropic hair maps,
and builds a sleek combed-back scalp cap, matte-black elastic hairband (Z≈1.62-1.65 m),
compact inner ponytail core, and thick layered tapered combat ponytail clearing both the
mandarin collar and dorsal canisters (max_y < 0.140 m).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/elena_vance_aaa/parts/01_head_face_ponytail/build_head_face_ponytail.py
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
TEX_DIR = PART_DIR / "textures"
OUT_BLEND = PART_DIR / "head_face_ponytail.blend"
OUT_META = PART_DIR / "metadata.json"
OUT_SELF_METRICS = PART_DIR / "_self_qa_metrics.json"
OUT_SELF_TEX = PART_DIR / "_self_qa_textures.json"

MPFB_DATA = Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data")
MPFB_SKIN_PNG = MPFB_DATA / "skins" / "young_caucasian_female" / "young_lightskinned_female_diffuse.png"
MPFB_EYE_PNG = MPFB_DATA / "eyes" / "materials" / "blue_eye.png"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import common_utils  # noqa: E402

sys.path.insert(0, str(PART_DIR))
import generate_head_textures  # noqa: E402

MIN_ROUGHNESS = 0.045
SKIN_TEX_SIZE = 2048
COLLECTION_NAME = "PART_HEAD_FACE_PONYTAIL"

# Visual palette locked directly to refs/{front,three_quarter,left_profile,back}.jpg
# (QA #269 advised overriding blueprint.json's skin-sampled iris hex.)
SKIN_HEX = "#DFB7A1"        # fair-to-light warm neutral-peach Caucasian (~28-32yo)
LIP_HEX = "#B47972"         # natural rose-neutral lips
BROW_HEX = "#3D2A1F"        # shaped dark-brown arched eyebrows
HAIR_DARK_HEX = "#2E2018"   # cool neutral dark chestnut roots/shadow (refs/back.jpg)
HAIR_LIGHT_HEX = "#463125"  # neutral dark chestnut mid-shaft (zero copper cast)
HAIR_TIE_HEX = "#161618"    # matte-black elastic hairband

# High-mid occipital ponytail anchor matching refs/left_profile.jpg & back.jpg
# Back skull max_y = 0.06223 at Z = 1.66443; eye_z = 1.6334; ear top = 1.656
PONY_BASE = Vector((0.0, 0.0605, 1.638))
PONY_AXIS = Vector((0.0, 0.970, 0.243)).normalized()
HAIRBAND_CENTER = PONY_BASE + PONY_AXIS * 0.008  # ≈ (0.0, 0.0683, 1.640) -> Z span ~1.622..1.658 m
MAX_PONYTAIL_Y = 0.136   # strictly < 0.140 m dorsal canister clearance datum!
MIN_PONYTAIL_Z = 1.498   # cleanly above collar base / neck_z=1.493 m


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


def _hairline_z_smooth(az: float) -> float:
    """Continuous sleek female hairline — smooth forehead arch, hugging behind upper ears, raised occipital nape (~1.576 m)."""
    a = abs(math.atan2(math.sin(az), math.cos(az)))  # [0, pi], 0=front(-Y), pi=back(+Y)
    k_az = np.array([0.00, 0.32, 0.65, 0.94, 1.18, 1.42, 1.68, 1.98, 2.30, 2.68, 3.1416], dtype=np.float64)
    k_hz = np.array([1.700, 1.698, 1.685, 1.664, 1.650, 1.644, 1.610, 1.588, 1.580, 1.577, 1.576], dtype=np.float64)
    return float(np.interp(a, k_az, k_hz))


def _load_part_objects(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    """Append Elena_BaseBody, Elena_Eyes, Elena_Teeth, Elena_Tongue from base_body.blend (read-only)."""
    wanted = ("Elena_BaseBody", "Elena_Eyes", "Elena_Teeth", "Elena_Tongue")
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
    """Extract symmetric Elena_Head (head, ears, neck & upper-collar V-skin, Z >= 1.420 m) keeping smooth weights."""
    body_obj.name = "Elena_Head"
    body_obj.data.name = "Elena_Head"

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Clean planar bust cuts: Z = 1.420 m bottom + symmetric angled clavicle cuts tucked inside mandarin collar
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 1.420)), Vector((0.0, 0.0, -1.0))),
        (Vector((0.095, 0.0, 1.456)), Vector((0.92, 0.0, -0.39)).normalized()),
        (Vector((-0.095, 0.0, 1.456)), Vector((-0.92, 0.0, -0.39)).normalized()),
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

    # Keep ONLY smooth Head / Neck / Spine2 / Spine1 midline blend (fold any trace L/R shoulder into Spine2!)
    keep_vgs = ("mixamorig:Head", "mixamorig:Neck", "mixamorig:Spine2", "mixamorig:Spine1")
    old_names = {g.index: g.name for g in body_obj.vertex_groups}
    saved_w: List[Dict[str, float]] = []
    for v in body_obj.data.vertices:
        d: Dict[str, float] = {}
        for g in v.groups:
            gn = old_names[g.group]
            if g.weight <= 1e-6:
                continue
            target = gn if gn in keep_vgs else "mixamorig:Spine2"
            d[target] = d.get(target, 0.0) + float(g.weight)
        if not d:
            d = {"mixamorig:Spine2": 1.0}
        # Normalize cleanly and keep <= 4
        items = sorted(d.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in items)
        saved_w.append({k: w / tot for k, w in items})

    body_obj.vertex_groups.clear()
    vg_map = {nm: body_obj.vertex_groups.new(name=nm) for nm in keep_vgs}
    for vi, wd in enumerate(saved_w):
        for gn, w in wd.items():
            vg_map[gn].add([vi], w, "REPLACE")

    print(f"[head_face_ponytail] Extracted Elena_Head: verts={len(body_obj.data.vertices)} polys={len(body_obj.data.polygons)} caps={cap_count}")
    return body_obj, cap_count


def _refine_facial_anatomy(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object) -> Dict[str, List[float]]:
    """Refined symmetric athletic Caucasian female likeness matching refs/* + softened ear upper helix tips."""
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
    # Elena exact measured base coordinates:
    # crown=1.740, eye_L=(0.0282,-0.0956,1.6334), brow_L=(0.0229,-0.1179,1.6517),
    # nose_tip=(0,-0.1367,1.6041), upper_lip=1.5807, lower_lip=1.5749, chin_front=1.5464, chin_bot=1.5111
    for v in mesh.vertices:
        p = mw @ v.co
        x, y, z = p.x, p.y, p.z
        ax = abs(x)
        sx = 1.0 if x > 1e-6 else (-1.0 if x < -1e-6 else 0.0)
        dx = dy = dz = 0.0

        d_eye = (Vector((ax, y, z)) - eye_center_l).length
        lid_protect = _smoothstep(cornea_r + 0.0022, cornea_r + 0.0085, d_eye) if y < ec_y - 0.004 and 1.616 < z < 1.650 else 1.0

        # 1. Clean subtle feminine brow ridge
        brow_w = _gauss3(ax, y, z, 0.028, -0.114, 1.652, 0.028, 0.022, 0.009) * _smoothstep(-0.088, -0.106, y)
        dy -= 0.0011 * brow_w
        dz += 0.0004 * brow_w

        # 2. Calm determined almond eyes (slightly relaxed upper lid, subtle outer tilt — zero wide-eyed stare!)
        ulid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.012, ec_z + 0.0052, 0.0145, 0.011, 0.0050) * _smoothstep(-0.099, -0.107, y)
        dz -= 0.0010 * ulid_w
        llid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.011, ec_z - 0.0060, 0.0135, 0.011, 0.0042) * _smoothstep(-0.099, -0.106, y)
        dz -= 0.0004 * llid_w
        # Smooth tiny center lower-eyelid peak that overlapped the lower iris rim by ~0.5 mm (QA #278!)
        llid_ctr = _gauss3(ax, y, z, ec_x, ec_y - 0.011, ec_z - 0.0072, 0.0075, 0.011, 0.0042) * _smoothstep(-0.099, -0.106, y)
        dz -= 0.0012 * llid_ctr
        canthus_w = _gauss3(ax, y, z, ec_x + 0.013, ec_y - 0.007, ec_z + 0.0005, 0.008, 0.010, 0.0055) * _smoothstep(-0.092, -0.101, y)
        dz += 0.0008 * canthus_w

        # 3. Straight refined nose bridge & delicate slightly-narrowed alae/tip (refs/left_profile.jpg!)
        bridge_w = _gauss3(ax, y, z, 0.000, -0.123, 1.624, 0.0085, 0.018, 0.016) * _smoothstep(-0.104, -0.118, y)
        dy -= 0.0012 * bridge_w
        bridge_pinch = _gauss3(ax, y, z, 0.0082, -0.121, 1.620, 0.0060, 0.016, 0.016) * _smoothstep(-0.104, -0.116, y)
        dx -= 0.0009 * bridge_pinch * sx
        tip_w = _gauss3(ax, y, z, 0.000, -0.136, 1.604, 0.010, 0.014, 0.010) * _smoothstep(-0.116, -0.130, y)
        dy -= 0.0013 * tip_w
        dz += 0.0006 * tip_w
        ala_pinch = _gauss3(ax, y, z, 0.0155, -0.123, 1.599, 0.0075, 0.013, 0.0075) * _smoothstep(-0.110, -0.120, y)
        dx -= 0.0010 * ala_pinch * sx

        # 4. Defined sculpted athletic cheekbones + subtle lean cheek taper below (refs/front.jpg!)
        zyg_w = _gauss3(ax, y, z, 0.047, -0.079, 1.612, 0.017, 0.021, 0.011) * _smoothstep(-0.048, -0.072, y) * lid_protect
        dx += 0.0022 * zyg_w * sx
        dy -= 0.0016 * zyg_w
        hollow_w = _gauss3(ax, y, z, 0.043, -0.076, 1.578, 0.015, 0.020, 0.015) * _smoothstep(-0.048, -0.072, y)
        dx -= 0.0016 * hollow_w * sx

        # 5. Calm composed closed rose-neutral lips (balanced upper & lower fullness)
        ulip_w = _gauss3(ax, y, z, 0.000, -0.126, 1.581, 0.017, 0.010, 0.0042) * _smoothstep(-0.115, -0.122, y)
        dy -= 0.0009 * ulip_w
        llip_w = _gauss3(ax, y, z, 0.000, -0.122, 1.574, 0.017, 0.010, 0.0048) * _smoothstep(-0.112, -0.119, y)
        dy -= 0.0016 * llip_w
        dz += 0.0004 * llip_w

        # 6. Defined athletic feminine jawline & softly tapered chin
        gon_w = _gauss3(ax, y, z, 0.048, -0.046, 1.560, 0.017, 0.025, 0.017) * _smoothstep(-0.014, -0.038, y)
        dx -= 0.0010 * gon_w * sx
        dz -= 0.0008 * gon_w
        chin_w = _gauss3(ax, y, z, 0.000, -0.115, 1.546, 0.016, 0.019, 0.013) * _smoothstep(-0.086, -0.108, y)
        dy -= 0.0016 * chin_w
        dz -= 0.0005 * chin_w

        # 7. Soften slightly pointed upper-outer ear helix rim symmetrically on BOTH L & R (QA #269!)
        if ax > 0.064 and 1.630 < z < 1.665 and -0.044 < y < 0.016:
            # Tuck peaked upper pinna rim (z~1.652-1.661, x~0.069-0.072) softly down & in
            ear_top = _gauss3(ax, y, z, 0.0705, -0.014, 1.656, 0.008, 0.022, 0.010)
            dz -= 0.0028 * ear_top
            dx -= 0.0014 * ear_top * sx
            # Round outer upper-front ear corner (x~0.080-0.083, z~1.634-1.640) gently inward
            ear_corner = _gauss3(ax, y, z, 0.081, -0.016, 1.635, 0.008, 0.014, 0.011)
            dx -= 0.0022 * ear_corner * sx
            dz -= 0.0014 * ear_corner

        # 8. Subtle sternocleidomastoid lines on neck
        if 1.445 < z < 1.555 and y < 0.020:
            t_scm = max(0.0, min(1.0, (1.550 - z) / 0.095))
            scm_x = 0.042 - 0.030 * t_scm
            scm_y = 0.010 - 0.054 * t_scm
            scm_w = math.exp(-((ax - scm_x) / 0.010) ** 2 - ((y - scm_y) / 0.014) ** 2) * math.sin(t_scm * math.pi)
            dy -= 0.0010 * scm_w
            dx += 0.0007 * scm_w * sx

        if ax < 1e-5:
            dx = 0.0
        v.co = mwi @ Vector((x + dx, y + dy, z + dz))

    # Gentle symmetric Laplacian polish strictly on upper-outer ear helix crest (removes any sharp vertex kink!)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    ear_helix_vs = [
        v for v in bm.verts
        if abs((mw @ v.co).x) > 0.068 and 1.636 < (mw @ v.co).z < 1.662 and -0.038 < (mw @ v.co).y < 0.006
    ]
    for _ in range(3):
        updates = {}
        for v in ear_helix_vs:
            nbs = [e.other_vert(v).co for e in v.link_edges]
            if nbs:
                avg = sum(nbs, Vector()) / float(len(nbs))
                updates[v.index] = v.co.lerp(avg, 0.35)
        for vi, nco in updates.items():
            bm.verts[vi].co = nco
    bm.to_mesh(mesh)
    bm.free()

    # Post-sculpt safety check: ensure zero anterior eyelid verts pierce outer cornea shell
    # Match actual Elena_Eyes cornea component bounds: width~0.0305 (rx=0.0152), depth~0.0229 (ry=0.0114), height~0.0301 (rz=0.0150)
    eye_bvh = common_utils.build_bvh_from_object(eyes_obj, evaluated=False)
    pushed = 0
    for v in mesh.vertices:
        p = mw @ v.co
        if p.y < ec_y - 0.005 and 1.622 < p.z < 1.646 and 0.015 < abs(p.x) < 0.044:
            ec = Vector((ec_x if p.x >= 0 else -ec_x, ec_y, ec_z))
            loc, nrm, _i, _d = eye_bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                n_out = nrm.normalized()
                if n_out.dot(loc - ec) < 0:
                    n_out = -n_out
                if (p - loc).dot(n_out) < 0.00025:
                    v.co = mwi @ (loc + n_out * 0.00025)
                    pushed += 1

    # Re-enforce exact mirror precision on X (|x|<1e-5 -> 0.0) & crown height ceiling (1.74000 m)
    for v in mesh.vertices:
        p = mw @ v.co
        if abs(p.x) < 1e-5:
            p.x = 0.0
            v.co = mwi @ p
    mesh.update()

    # Measure exact post-sculpt landmarks
    vs = [mw @ v.co for v in mesh.vertices]

    def fmin_y(pred):
        c = [p for p in vs if pred(p)]
        return min(c, key=lambda p: p.y) if c else Vector((0, 0, 0))

    nose_tip = fmin_y(lambda p: 1.592 < p.z < 1.618 and abs(p.x) < 0.008)
    subnasale = fmin_y(lambda p: 1.585 < p.z < 1.600 and abs(p.x) < 0.006)
    cleft_cand = [p for p in vs if 1.572 < p.z < 1.584 and abs(p.x) < 0.005 and p.y < -0.116]
    mouth_mid = max(cleft_cand, key=lambda p: p.y) if cleft_cand else Vector((0.0, -0.120, 1.577))
    chin_front = fmin_y(lambda p: 1.536 < p.z < 1.556 and abs(p.x) < 0.008)
    chin_bottom = min([p for p in vs if 1.506 < p.z < 1.542 and p.y < -0.065 and abs(p.x) < 0.010], key=lambda p: p.z)
    brow_l = fmin_y(lambda p: 1.644 < p.z < 1.664 and 0.018 < p.x < 0.042)
    glabella = fmin_y(lambda p: 1.644 < p.z < 1.664 and abs(p.x) < 0.006)
    crown = max(vs, key=lambda p: p.z)
    ear_pts = [p for p in vs if p.x > 0.068 and 1.586 < p.z < 1.660 and -0.042 < p.y < 0.012]
    jaw_l = max([p for p in vs if 1.538 < p.z < 1.576 and -0.070 < p.y < -0.016], key=lambda p: p.x)
    back_skull = max([p for p in vs if p.z > 1.59], key=lambda p: p.y)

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
    print(f"[head_face_ponytail] Sculpt done (cornea_nudges={pushed}, ear_helix_smoothed={len(ear_helix_vs)}, crown_z={crown.z:.5f}, ear_L_max={lm['ear_L_max']})")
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
    print(f"[head_face_ponytail] UV packed: head_polys={len(head_polys)} scale={h_scale:.3f}, neck_polys={len(neck_polys)} scale={n_scale:.3f}")
    return orig_uvs


def _rasterize_uv_buffers(
    head_obj: bpy.types.Object,
    orig_hm08_uvs: np.ndarray,
    size: int = SKIN_TEX_SIZE,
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


def _ortho_frame(tangent: Vector, hint: Vector | None = None) -> Tuple[Vector, Vector]:
    t = tangent.normalized()
    up = hint if hint is not None else (Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.90 else Vector((1.0, 0.0, 0.0)))
    side = t.cross(up)
    if side.length < 1e-5:
        side = t.cross(Vector((0.0, 1.0, 0.0)))
    side.normalize()
    nrm = side.cross(t).normalized()
    return side, nrm


def _make_closed_card_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    grid_pts: List[List[Vector]],
    grid_nrms: List[List[Vector]],
    thickness: float = 0.00016,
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


def _add_ribbon_from_spine(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine: List[Vector],
    widths: List[float],
    nrm_hints: List[Vector],
    thickness: float = 0.00024,
    arch_cup: float = 0.0014,
    cols: int = 5,
    front_only_uv: bool = False,
    u_range: Tuple[float, float] = (0.04, 0.96),
    v_range: Tuple[float, float] = (0.0, 1.0),
    clear_bvhs: Tuple[Tuple[BVHTree, float], ...] = (),
    head_ctr: Vector = Vector((0.0, -0.012, 1.638)),
    clamp_pony: bool = False,
) -> None:
    """Parallel-transport cupped hair card strip with optional BVH clearance and strict canister Y/collar Z clamps."""
    rows = len(spine)
    t0 = (spine[1] - spine[0]).normalized() if rows > 1 else Vector((0.0, 0.0, -1.0))
    h0 = nrm_hints[0].normalized() if nrm_hints[0].length > 1e-5 else Vector((0.0, 1.0, 0.0))
    side = t0.cross(h0)
    if side.length < 1e-4:
        side, h0 = _ortho_frame(t0)
    else:
        side.normalize()

    g_pts: List[List[Vector]] = []
    g_nrms: List[List[Vector]] = []
    for r in range(rows):
        tan = (spine[1] - spine[0]) if r == 0 else ((spine[-1] - spine[-2]) if r == rows - 1 else (spine[r + 1] - spine[r - 1]))
        tan = tan.normalized() if tan.length > 1e-6 else t0
        hint_raw = nrm_hints[r].normalized() if nrm_hints[r].length > 1e-5 else h0
        prev_side = side.copy()
        s_cand = tan.cross(hint_raw)
        if s_cand.length > 0.25:
            s_cand.normalize()
            if s_cand.dot(side) < 0:
                s_cand = -s_cand
            side = side * 0.45 + s_cand * 0.55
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
        for bvh_c, min_clr in clear_bvhs:
            loc, bn, _bi, _bd = bvh_c.find_nearest(sp_p)
            if loc is not None and bn is not None:
                n_out = bn.normalized()
                if n_out.dot(loc - head_ctr) < 0:
                    n_out = -n_out
                if (sp_p - loc).dot(n_out) < min_clr:
                    sp_p = loc + n_out * min_clr
        row_p, row_n = [], []
        for c in range(cols):
            u = c / float(cols - 1) - 0.5
            cup = arch_cup * (1.0 - 4.0 * u * u)
            pt = sp_p + side * (u * w) + hint * cup
            if clamp_pony:
                if pt.y > MAX_PONYTAIL_Y - 0.0008:
                    pt.y = MAX_PONYTAIL_Y - 0.0008
                if pt.z < MIN_PONYTAIL_Z + 0.0008:
                    pt.z = MIN_PONYTAIL_Z + 0.0008
            row_p.append(pt)
            row_n.append((hint - side * (u * 0.20)).normalized())
        g_pts.append(row_p)
        g_nrms.append(row_n)
    _make_closed_card_strip(
        bm, uv_layer, g_pts, g_nrms, thickness=max(0.00028, thickness),
        front_only_uv=front_only_uv, u_range=u_range, v_range=v_range,
    )


def _ponytail_spine_eval(t: float) -> Tuple[Vector, float, float]:
    """Evaluate Elena's full flat-brushed combat ponytail centerline & cross-section (NO icicle pinch!)."""
    ctrl = [
        Vector((0.0, 0.062, 1.639)),
        Vector((0.0, 0.084, 1.646)),
        Vector((0.0, 0.104, 1.628)),
        Vector((0.0, 0.111, 1.588)),
        Vector((0.0, 0.112, 1.548)),
        Vector((0.0, 0.110, 1.510)),
    ]
    m = len(ctrl) - 1
    p = Vector((0.0, 0.0, 0.0))
    for i, c in enumerate(ctrl):
        p += float(math.comb(m, i) * (t ** i) * ((1.0 - t) ** (m - i))) * c
    # Full ribboned combat ponytail (~4.8-5.2 cm wide across mid-lower drape, matching refs/back.jpg!)
    rx = 0.0160 + 0.0105 * (math.sin(min(1.0, t / 0.90) * math.pi) ** 0.55)
    rx = rx * (1.0 - 0.14 * _smoothstep(0.75, 1.0, t))
    ry = 0.0130 + 0.0045 * (math.sin(min(1.0, t / 0.85) * math.pi) ** 0.70)
    ry = ry * (1.0 - 0.45 * _smoothstep(0.65, 1.0, t))
    return p, max(0.0155, rx), max(0.0065, ry)


def _add_fluted_ponytail_tube(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine: List[Vector],
    rx_list: List[float],
    ry_list: List[float],
    seg_circ: int = 18,
    v_repeat: float = 1.6,
) -> None:
    """Closed manifold fluted inner ponytail volume core with strand-aligned UVs."""
    n = len(spine)
    rings = []
    for i in range(n):
        tan = (spine[1] - spine[0]) if i == 0 else ((spine[-1] - spine[-2]) if i == n - 1 else (spine[i + 1] - spine[i - 1]))
        tan = tan.normalized()
        x_ax = Vector((1.0, 0.0, 0.0))
        y_ax = x_ax.cross(tan).normalized()
        if y_ax.y < 0:
            y_ax = -y_ax
        ring = []
        for j in range(seg_circ):
            ang = 2.0 * math.pi * j / float(seg_circ)
            flute = 1.0 + 0.11 * math.sin(ang * 5.0 + i * 0.25) + 0.07 * math.cos(ang * 8.0 - i * 0.20)
            p = spine[i] + x_ax * (math.cos(ang) * rx_list[i] * flute) + y_ax * (math.sin(ang) * ry_list[i] * flute)
            if p.y > MAX_PONYTAIL_Y - 0.008:
                p.y = MAX_PONYTAIL_Y - 0.008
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
            u0 = j / float(seg_circ)
            u1 = (j + 1) / float(seg_circ)
            f = bm.faces.new((rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]))
            set_uv(f, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    c0 = bm.verts.new(sum((v.co for v in rings[0]), Vector()) / float(seg_circ))
    c1 = bm.verts.new(sum((v.co for v in rings[-1]), Vector()) / float(seg_circ))
    for j in range(seg_circ):
        nj = (j + 1) % seg_circ
        set_uv(bm.faces.new((rings[0][nj], rings[0][j], c0)), [(0.5, 0.0)] * 3)
        set_uv(bm.faces.new((rings[-1][j], rings[-1][nj], c1)), [(0.5, 1.0)] * 3)


def _build_eyebrows(bvh: BVHTree, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build 1 front-textured skin-hugging (<= 0.56 mm) arched dark-brown eyebrow card per side."""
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
                ax = 0.0096 + tu * 0.0445
                z_c = (
                    (eye_l.z + 0.0156)
                    + 0.0046 * math.sin(min(1.0, tu / 0.92) * math.pi * 0.84)
                    - 0.0006 * (1.0 - _smoothstep(0.0, 0.18, tu))
                    - 0.0048 * max(0.0, tu - 0.60) ** 1.22 * 1.90
                )
                taper_in = 0.82 + 0.24 * _smoothstep(0.0, 0.18, tu)
                taper_out = 1.0 - 0.58 * _smoothstep(0.40, 1.0, tu) ** 1.15
                lh = 0.0160 * taper_in * taper_out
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
    print(f"[head_face_ponytail] Eyebrows clr_mm={min(clrs_mm):.3f}..{max(clrs_mm):.3f} bad_facing={bad_facing}")

    mesh = bpy.data.meshes.new("Elena_Eyebrows")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_Eyebrows", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_eyelashes(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build fine feathered upper lash-line hair cards nestled cleanly along Elena's upper eyelid margins."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    ec_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_r = 0.0152
    hvs = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    cand = [
        p for p in hvs
        if 0.014 < p.x < 0.045 and p.y < ec_l.y - 0.004 and ec_l.z + 0.001 < p.z < ec_l.z + 0.010
        and abs((p - ec_l).length - cornea_r) < 0.0045
    ]
    cols = 10
    xs_bin = np.linspace(0.015, 0.043, cols)
    rim_pts_l = []
    for xb in xs_bin:
        near = [p for p in cand if abs(p.x - xb) < 0.0026]
        if near:
            best = min(near, key=lambda p: p.z)
            if not rim_pts_l or (best - rim_pts_l[-1]).length > 0.0013:
                rim_pts_l.append(best)
    if len(rim_pts_l) < 5:
        rim_pts_l = []
        for i in range(cols):
            u = i / float(cols - 1)
            ang = (u - 0.5) * 1.38
            x = ec_l.x + math.sin(ang) * 0.0132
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
                base = Vector((side * p_l.x, p_l.y - 0.0005, p_l.z + 0.0002))
                ec = Vector((side * ec_l.x, ec_l.y, ec_l.z))
                rad = (base - ec).normalized()
                lash_dir = (Vector((side * 0.24 * tu, -0.92, 0.26)) + rad * 0.16).normalized()
                lash_len = 0.0068 * (0.68 + 0.44 * math.sin(tu * math.pi * 0.92))
                row_p.append(base + rad * 0.0004 + lash_dir * (lash_len * tv))
                row_n.append(Vector((0.0, -0.35, 0.94)).normalized())
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00038)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_Eyelashes")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_Eyelashes", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_hair_scalp_cap(head_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build Clara-grade 96x24 smooth analytic SLERP scalp dome with uninterrupted combed-back strands.

    - Zero sawtooth/scalloped forehead rim (96-point exact analytic _hairline_z_smooth curve!).
    - Hugs tightly down behind both upper ears (zero buzz-cut stipple patch!) with raised occipital nape >= 1.576 m.
    - Closed manifold double shell with inner offset strictly -2.6 mm behind outer -> nm=0, za=0, lv=0, max_gon=4.
    """
    head_bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    head_ctr = Vector((0.0, -0.012, 1.640))
    pony_dir = (HAIRBAND_CENTER - head_ctr).normalized()
    n_az = 96
    n_ring = 24
    uv_rep = 3.2

    def ray_head(d_vec: Vector) -> Tuple[Vector, Vector]:
        d = d_vec.normalized()
        loc, nrm, _idx, _dist = head_bvh.ray_cast(head_ctr + d * 0.24, -d, 0.24)
        if loc is None or nrm is None:
            return head_ctr + d * 0.082, d
        n = nrm.normalized()
        if n.dot(d) < 0.0:
            n = -n
        return loc, n

    # 1. Exact 96-point analytic hairline rim projected cleanly onto Elena_Head (zero stair-steps!)
    rim_pts: List[Vector] = []
    rim_nrms: List[Vector] = []
    for c in range(n_az):
        az = 2.0 * math.pi * c / float(n_az)
        a_abs = abs(math.atan2(math.sin(az), math.cos(az)))
        z_hl = max(1.576, _hairline_z_smooth(az))
        dir_xy = Vector((math.sin(az), -math.cos(az), 0.0)).normalized()
        org = Vector((dir_xy.x * 0.22, -0.012 + dir_xy.y * 0.22, z_hl))
        hit_hl, hit_hn, _hi, _hd = head_bvh.ray_cast(org, -dir_xy, 0.24)
        if hit_hl is None or hit_hn is None or hit_hl.z < 1.560:
            p_probe = Vector((math.sin(az) * 0.11, -0.012 - math.cos(az) * 0.11, z_hl))
            hit_hl, hit_hn = ray_head(p_probe - head_ctr)
        else:
            hit_hn = hit_hn.normalized()
            if hit_hn.dot(dir_xy) < 0.0:
                hit_hn = -hit_hn
        # Keep only the protruding ear pinna (y < 0.002) clear; hug right behind the ear root!
        if 1.15 < a_abs < 1.72 and hit_hl.y < 0.002 and abs(hit_hl.x) > 0.067:
            hit_hl.x = math.copysign(0.067, hit_hl.x)
        if hit_hl.z < 1.576:
            hit_hl.z = 1.576
        rim_pts.append(hit_hl)
        rim_nrms.append(hit_hn)

    # Smooth rim curve gently in azimuth (4 passes) so transition behind ears is butter-smooth
    for _ in range(4):
        nxt_r = []
        for c in range(n_az):
            avg = (rim_pts[(c - 1) % n_az] + rim_pts[(c + 1) % n_az]) * 0.5
            p = rim_pts[c].lerp(avg, 0.45)
            d = (p - head_ctr).normalized()
            loc, nrm = ray_head(d)
            if loc.z < 1.576:
                loc.z = 1.576
            nxt_r.append(loc)
            rim_nrms[c] = nrm
        rim_pts = nxt_r

    outer_grid: List[List[Vector]] = []
    inner_grid: List[List[Vector]] = []
    for r in range(n_ring):
        tv = r / float(n_ring - 1)
        lift_env = _smoothstep(0.0, 0.24, tv)
        row_o: List[Vector] = []
        row_i: List[Vector] = []
        for c in range(n_az):
            if r == 0:
                p_surf, n_surf = rim_pts[c].copy(), rim_nrms[c].copy()
                d_r = (p_surf - head_ctr).normalized()
            else:
                d_hl = (rim_pts[c] - head_ctr).normalized()
                dot_v = max(-0.999, min(0.999, d_hl.dot(pony_dir)))
                om = math.acos(dot_v)
                if om < 1e-4:
                    d_r = pony_dir.copy()
                else:
                    ang = tv * 0.93 * om  # stop cleanly inside elastic hairband -> zero pole degeneracy!
                    d_r = (d_hl * math.sin(om - ang) + pony_dir * math.sin(ang)) / math.sin(om)
                p_surf, n_surf = ray_head(d_r)
                if p_surf.z < 1.574 or (p_surf - head_ctr).length < 0.055:
                    p_surf = rim_pts[c].lerp(HAIRBAND_CENTER, tv * 0.93)
                    n_surf = d_r
            crown_puff = _smoothstep(1.62, 1.72, p_surf.z)
            pony_pull = math.exp(-((p_surf - HAIRBAND_CENTER).length / 0.068) ** 2)
            # Soft tight sleek wrap: recessed -0.5 mm at hairline -> +3.0..4.8 mm smooth crown dome
            lift = -0.0005 * (1.0 - lift_env) + lift_env * (0.0030 + 0.0014 * crown_puff + 0.0014 * pony_pull)
            row_o.append(p_surf + n_surf * lift)
            row_i.append(p_surf - n_surf * 0.0026)
        outer_grid.append(row_o)
        inner_grid.append(row_i)

    # Light Laplacian smooth on interior dome (r=1..n_ring-2) for glass-smooth highlights
    for _ in range(3):
        nxt = [[p.copy() for p in row] for row in outer_grid]
        for r in range(1, n_ring - 1):
            for c in range(n_az):
                avg = (
                    outer_grid[r - 1][c] + outer_grid[r + 1][c]
                    + outer_grid[r][(c - 1) % n_az] + outer_grid[r][(c + 1) % n_az]
                ) * 0.25
                nxt[r][c] = outer_grid[r][c].lerp(avg, 0.40)
        outer_grid = nxt

    # Re-clamp ONLY interior dome rings safely outside Elena_Head (only when ray hits scalp Z >= 1.574!)
    for r in range(2, n_ring):
        tv = r / float(n_ring - 1)
        min_clr = 0.0022 + 0.0006 * _smoothstep(0.15, 0.60, tv)
        for c in range(n_az):
            p = outer_grid[r][c]
            d = (p - head_ctr).normalized()
            loc, _nrm, _i, _d = head_bvh.ray_cast(head_ctr + d * 0.24, -d, 0.24)
            if loc is not None and loc.z >= 1.574 and (p - loc).dot(d) < min_clr:
                outer_grid[r][c] = loc + d * min_clr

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

    # Cap pole cleanly inside the hairband using inner ring quad/tri cap (strictly closed manifold!)
    c_top_o = bm.verts.new(sum((v.co for v in ov[-1]), Vector()) / float(n_az))
    c_top_i = bm.verts.new(sum((v.co for v in iv[-1]), Vector()) / float(n_az))
    for c in range(n_az):
        nc = (c + 1) % n_az
        set_uv(bm.faces.new((ov[-1][c], ov[-1][nc], c_top_o)), [(uv_rep * c / float(n_az), 0.98), (uv_rep * (c + 1) / float(n_az), 0.98), (uv_rep * (c + 0.5) / float(n_az), 0.99)])
        set_uv(bm.faces.new((iv[-1][nc], iv[-1][c], c_top_i)), [(0.5, 0.98)] * 3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_HairScalpCap")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_HairScalpCap", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    print(f"[head_face_ponytail] Clara-grade 96x24 HairScalpCap built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} Z={min(zs):.4f}..{max(zs):.4f} Y={min(ys):.4f}..{max(ys):.4f}")
    return obj


def _build_hair_tie(col: bpy.types.Collection) -> bpy.types.Object:
    """Matte-black double-wrap elastic hairband snugly cinching ponytail base at Z≈1.622..1.658 m."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    ax_u, ax_v = _ortho_frame(PONY_AXIS, Vector((1.0, 0.0, 0.0)))
    n_maj, n_min = 36, 12
    for offset_a, maj_r, min_r, phase in (
        (-0.0022, 0.0176, 0.0038, 0.0),
        (0.0028, 0.0172, 0.0036, 0.9),
    ):
        center = HAIRBAND_CENTER + PONY_AXIS * offset_a
        rings = []
        for i in range(n_maj):
            th = 2.0 * math.pi * i / float(n_maj)
            radial = ax_u * math.cos(th) + ax_v * math.sin(th)
            c = center + radial * (maj_r + 0.0008 * math.sin(th * 3.0 + phase)) + PONY_AXIS * (0.0007 * math.cos(th * 2.0 + phase))
            ring = []
            for j in range(n_min):
                ph = 2.0 * math.pi * j / float(n_min)
                p = c + radial * (math.cos(ph) * min_r * 0.85) + PONY_AXIS * (math.sin(ph) * min_r * 1.15)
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
    mesh = bpy.data.meshes.new("Elena_HairTie")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_HairTie", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    print(f"[head_face_ponytail] HairTie built: verts={len(mesh.vertices)} Z={min(zs):.4f}..{max(zs):.4f}")
    return obj


def _build_ponytail_core(col: bpy.types.Collection) -> bpy.types.Object:
    """9 natural tightly-clustered varied-width dark-chestnut locks forming Elena's cohesive combat ponytail.

    Organic asymmetric layering (NO uniform 5-spike fork, NO flat square cut, NO black bounce cutoff!).
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    # (x_frac, y_off, t_end, rx_root, ry_root, wave_ph, fan_dx) — dense overlapping cluster!
    lock_specs = [
        (-0.92, -0.0018, 0.78, 0.0085, 0.0068, 0.3, -0.0030),
        (-0.66,  0.0030, 0.88, 0.0098, 0.0078, 1.1, -0.0020),
        (-0.38, -0.0015, 0.84, 0.0092, 0.0072, 2.0, -0.0005),
        (-0.18,  0.0056, 0.96, 0.0112, 0.0088, 2.7, -0.0012),
        ( 0.04,  0.0042, 0.99, 0.0118, 0.0090, 3.5,  0.0008),
        ( 0.24,  0.0060, 0.93, 0.0108, 0.0084, 4.2,  0.0015),
        ( 0.44, -0.0012, 0.86, 0.0090, 0.0070, 5.0,  0.0010),
        ( 0.68,  0.0032, 0.89, 0.0096, 0.0076, 5.7,  0.0022),
        ( 0.94, -0.0020, 0.79, 0.0084, 0.0066, 0.9,  0.0032),
    ]
    n_seg = 22
    for xf, y_off, t_end, rx_b, ry_b, ph, fan_dx in lock_specs:
        spine, rxs, rys = [], [], []
        for i in range(n_seg):
            u = i / float(n_seg - 1)
            t = u * t_end
            c_p, rx_s, _ry_s = _ponytail_spine_eval(t)
            cinch = 0.50 + 0.50 * _smoothstep(0.0, 0.24, u)
            # Gentle inward convergence right near tips so locks cluster naturally instead of splaying apart!
            gather = 1.0 - 0.24 * _smoothstep(0.55, 1.0, u)
            wave_x = 0.0012 * math.sin(u * math.pi * 1.4 + ph) * u
            wave_y = 0.0014 * math.cos(u * math.pi * 1.1 + ph) * u
            pt = c_p + Vector((
                xf * rx_s * 0.66 * cinch * gather + fan_dx * (u ** 1.35) + wave_x,
                y_off * cinch + wave_y,
                0.0,
            ))
            if pt.z < 1.595 and pt.y < 0.072:
                pt.y = 0.072
            if pt.y > MAX_PONYTAIL_Y - 0.0025:
                pt.y = MAX_PONYTAIL_Y - 0.0025
            if pt.z < MIN_PONYTAIL_Z + 0.0020:
                pt.z = MIN_PONYTAIL_Z + 0.0020
            swell = 0.90 + 0.22 * math.sin(u * math.pi * 0.85)
            # Keep lower body cohesive, tapering smoothly only at tip into delicate natural strand ends
            taper = 1.0 - 0.90 * (_smoothstep(0.50, 1.0, u) ** 1.35)
            spine.append(pt)
            rxs.append(max(0.0009, rx_b * swell * taper))
            rys.append(max(0.0008, ry_b * swell * (1.0 - 0.92 * (_smoothstep(0.48, 1.0, u) ** 1.30))))
        _add_fluted_ponytail_tube(bm, uv_layer, spine, rxs, rys, seg_circ=12, v_repeat=1.18)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_PonytailCore")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_PonytailCore", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    print(f"[head_face_ponytail] 9-lock clustered PonytailCore built: verts={len(mesh.vertices)} Z={min(zs):.4f}..{max(zs):.4f} Y={min(ys):.4f}..{max(ys):.4f}")
    return obj


def _build_hair_cards(head_bvh: BVHTree, cap_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build 6 soft feathery wispy halo HairCards framing the 9-lock clustered ponytail (ZERO crown strips!)."""
    rng = np.random.default_rng(5149)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    head_ctr = Vector((0.0, -0.012, 1.640))

    rows = [
        # Outer feathery hero veil extending slightly past opaque locks for airy wispy hair ends!
        ([-0.74, -0.24, 0.26, 0.76], 0.0092, [0.92, 1.00, 0.98, 0.90], 0.024, 0.017, 1.0),
        # Soft side silhouette wisps
        ([-1.00, 1.00], 0.0018, [0.88, 0.91], 0.018, 0.013, 0.0),
    ]

    for row_idx, (x_fracs, y_off_layer, t_ends, w_r_base, w_t_base, face_y) in enumerate(rows):
        for xf, t_end in zip(x_fracs, t_ends):
            is_flank = (row_idx == 1)
            side = -1.0 if xf < 0 else 1.0
            wave_amp = float(rng.uniform(0.0008, 0.0020))
            wave_ph = float(rng.uniform(0.0, math.pi * 2.0))
            n_s = 18
            spine, widths, hints = [], [], []
            for k in range(n_s):
                u = k / float(n_s - 1)
                t = u * t_end
                c_p, rx, _ry = _ponytail_spine_eval(t)
                cinch = 0.56 + 0.44 * _smoothstep(0.0, 0.24, u)
                gather = 1.0 - 0.18 * _smoothstep(0.55, 1.0, u)
                dx = xf * rx * 0.76 * cinch * gather + wave_amp * math.sin(u * math.pi * 1.4 + wave_ph)
                dy = (y_off_layer + (0.003 * math.sin(u * math.pi) if y_off_layer > 0.004 else 0.001)) * cinch
                pt = c_p + Vector((dx, dy, 0.0))
                if pt.z < 1.595 and pt.y < 0.072:
                    pt.y = 0.072
                if pt.y > MAX_PONYTAIL_Y - 0.0015:
                    pt.y = MAX_PONYTAIL_Y - 0.0015
                if pt.z < MIN_PONYTAIL_Z + 0.0015:
                    pt.z = MIN_PONYTAIL_Z + 0.0015
                spine.append(pt)
                widths.append(w_r_base * (1.0 - 0.28 * u) + w_t_base * u * 0.24)
                if is_flank:
                    hints.append(Vector((side * 0.96, 0.24, 0.10 * (1.0 - u))).normalized())
                else:
                    hints.append(Vector((xf * 0.24, face_y * 0.96, 0.10 * (1.0 - u))).normalized())

            _add_ribbon_from_spine(
                bm, uv_layer, spine, widths, hints,
                thickness=0.00018, arch_cup=(0.0012 if not is_flank else 0.0014), cols=5,
                front_only_uv=True, v_range=(0.04, 0.99),
                clear_bvhs=(), head_ctr=head_ctr, clamp_pony=True,
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Elena_HairCards")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Elena_HairCards", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    for p in mesh.polygons:
        p.use_smooth = True
    zs = [v.co.z for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    print(f"[head_face_ponytail] HairCards (3-row fanned ponytail) built: verts={len(mesh.vertices)} polys={len(mesh.polygons)} Z={min(zs):.4f}..{max(zs):.4f} Y={min(ys):.4f}..{max(ys):.4f}")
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
    pony_core: bpy.types.Object,
    hair_tie: bpy.types.Object,
    hair_cards: bpy.types.Object,
    tex_info: dict,
) -> None:
    # 1. Head / Face / Neck 2K PBR Skin Shader (sheen=0.0, roughness>=0.045, OpenGL +Y normal)
    smat, nt, bsdf, _ = common_utils._new_material("Mat_Elena_HeadSkin")
    img_alb = _load_packed_image(Path(tex_info["albedo"]), "sRGB")
    img_nrm = _load_packed_image(Path(tex_info["normal"]), "Non-Color")
    img_rgh = _load_packed_image(Path(tex_info["roughness"]), "Non-Color")

    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = img_alb; t_alb.location = (-420, 260)
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage"); t_rgh.image = img_rgh; t_rgh.location = (-420, -20)
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = img_nrm; t_nrm.location = (-680, -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = 1.0
    nmap.location = (-360, -300)
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    bsdf.inputs["Subsurface Weight"].default_value = 0.14
    bsdf.inputs["Subsurface Scale"].default_value = 0.010
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.40, 0.22)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.02
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.42)

    head_obj.data.materials.clear()
    head_obj.data.materials.append(smat)
    for p in head_obj.data.polygons:
        p.use_smooth = True

    # 2. Multi-Layer Elena_Eyes (slot 0 = cool slate-blue iris/sclera, slot 1 = glTF-native dark-alpha cornea)
    emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Elena_EyeIrisSclera")
    img_eye = _load_packed_image(Path(tex_info["eye"]), "sRGB")
    etex = ent.nodes.new("ShaderNodeTexImage"); etex.image = img_eye; etex.location = (-360, 120)
    ent.links.new(etex.outputs["Color"], ebsdf.inputs["Base Color"])
    ebsdf.inputs["Roughness"].default_value = _clamp_r(0.18)
    ebsdf.inputs["IOR"].default_value = 1.40
    ebsdf.inputs["Specular IOR Level"].default_value = 0.38
    ebsdf.inputs["Subsurface Weight"].default_value = 0.05
    ebsdf.inputs["Subsurface Scale"].default_value = 0.004
    ebsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.34, 0.22)
    ebsdf.inputs["Sheen Weight"].default_value = 0.0
    ebsdf.inputs["Coat Weight"].default_value = 0.0
    ebsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.18)

    emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Elena_EyeCornea")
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
    tmat, _, tbsdf, _ = common_utils._new_material("Mat_Elena_Teeth")
    tbsdf.inputs["Base Color"].default_value = (0.82, 0.79, 0.72, 1.0)
    tbsdf.inputs["Roughness"].default_value = _clamp_r(0.25)
    tbsdf.inputs["IOR"].default_value = 1.54
    tbsdf.inputs["Subsurface Weight"].default_value = 0.14
    tbsdf.inputs["Subsurface Scale"].default_value = 0.004
    tbsdf.inputs["Sheen Weight"].default_value = 0.0
    tbsdf.inputs["Coat Weight"].default_value = 0.35
    tbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.085)
    teeth_obj.data.materials.clear()
    teeth_obj.data.materials.append(tmat)

    gmat, _, gbsdf, _ = common_utils._new_material("Mat_Elena_Tongue")
    gbsdf.inputs["Base Color"].default_value = (0.38, 0.13, 0.13, 1.0)
    gbsdf.inputs["Roughness"].default_value = _clamp_r(0.38)
    gbsdf.inputs["IOR"].default_value = 1.38
    gbsdf.inputs["Subsurface Weight"].default_value = 0.25
    gbsdf.inputs["Subsurface Scale"].default_value = 0.006
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gbsdf.inputs["Coat Weight"].default_value = 0.22
    gbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.11)
    tongue_obj.data.materials.clear()
    tongue_obj.data.materials.append(gmat)

    # 4. Feathered Eyebrow & Upper Lash Cards
    def build_alpha_card_mat(mat_name: str, png_path: Path, rough: float) -> bpy.types.Material:
        mat, mnt, mbsdf, _ = common_utils._new_material(mat_name)
        tn = mnt.nodes.new("ShaderNodeTexImage")
        tn.image = _load_packed_image(png_path, "sRGB")
        tn.extension = "CLIP"
        tn.location = (-360, 120)
        mnt.links.new(tn.outputs["Color"], mbsdf.inputs["Base Color"])
        mnt.links.new(tn.outputs["Alpha"], mbsdf.inputs["Alpha"])
        mbsdf.inputs["Roughness"].default_value = _clamp_r(rough)
        mbsdf.inputs["Specular IOR Level"].default_value = 0.28
        mbsdf.inputs["Sheen Weight"].default_value = 0.0
        mbsdf.inputs["Coat Weight"].default_value = 0.0
        mbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.30)
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        return mat

    brows_obj.data.materials.clear()
    brows_obj.data.materials.append(build_alpha_card_mat("Mat_Elena_Eyebrows", Path(tex_info["eyebrow"]), 0.54))
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(build_alpha_card_mat("Mat_Elena_Eyelashes", Path(tex_info["eyelash"]), 0.50))

    # 5. Opaque 2K Dark Chestnut Hair Cap & Inner Ponytail Core
    cap_mat, cnt, cbsdf_h, _ = common_utils._new_material("Mat_Elena_HairCap")
    ca_n = cnt.nodes.new("ShaderNodeTexImage"); ca_n.image = _load_packed_image(Path(tex_info["hair_cap_albedo"]), "sRGB"); ca_n.location = (-440, 260)
    cr_n = cnt.nodes.new("ShaderNodeTexImage"); cr_n.image = _load_packed_image(Path(tex_info["hair_cap_roughness"]), "Non-Color"); cr_n.location = (-440, -10)
    cn_n = cnt.nodes.new("ShaderNodeTexImage"); cn_n.image = _load_packed_image(Path(tex_info["hair_cap_normal"]), "Non-Color"); cn_n.location = (-700, -280)
    cnmap = cnt.nodes.new("ShaderNodeNormalMap"); cnmap.uv_map = "UVMap"; cnmap.inputs["Strength"].default_value = 0.72; cnmap.location = (-380, -280)
    cnt.links.new(ca_n.outputs["Color"], cbsdf_h.inputs["Base Color"])
    cnt.links.new(cr_n.outputs["Color"], cbsdf_h.inputs["Roughness"])
    cnt.links.new(cn_n.outputs["Color"], cnmap.inputs["Color"])
    cnt.links.new(cnmap.outputs["Normal"], cbsdf_h.inputs["Normal"])
    cbsdf_h.inputs["Specular IOR Level"].default_value = 0.22
    cbsdf_h.inputs["Coat Weight"].default_value = 0.0
    cbsdf_h.inputs["Coat Roughness"].default_value = _clamp_r(0.46)
    cbsdf_h.inputs["Sheen Weight"].default_value = 0.0
    for ho in (scalp_cap, pony_core):
        ho.data.materials.clear()
        ho.data.materials.append(cap_mat)

    # 6. Feathered 2K Anisotropic Dark Chestnut Hair Cards (sheen=0.0, natural combed satin luster!)
    hc_mat, hnt, hbsdf, _ = common_utils._new_material("Mat_Elena_HairCards")
    ha_n = hnt.nodes.new("ShaderNodeTexImage"); ha_n.image = _load_packed_image(Path(tex_info["hair_strand_albedo"]), "sRGB"); ha_n.extension = "CLIP"; ha_n.location = (-460, 280)
    hal_n = hnt.nodes.new("ShaderNodeTexImage"); hal_n.image = _load_packed_image(Path(tex_info["hair_strand_alpha"]), "Non-Color"); hal_n.extension = "CLIP"; hal_n.location = (-460, 20)
    hr_n = hnt.nodes.new("ShaderNodeTexImage"); hr_n.image = _load_packed_image(Path(tex_info["hair_strand_roughness"]), "Non-Color"); hr_n.extension = "CLIP"; hr_n.location = (-460, -240)
    hn_n = hnt.nodes.new("ShaderNodeTexImage"); hn_n.image = _load_packed_image(Path(tex_info["hair_strand_normal"]), "Non-Color"); hn_n.extension = "CLIP"; hn_n.location = (-720, -480)
    hnmap = hnt.nodes.new("ShaderNodeNormalMap"); hnmap.uv_map = "UVMap"; hnmap.inputs["Strength"].default_value = 0.72; hnmap.location = (-400, -480)
    hnt.links.new(ha_n.outputs["Color"], hbsdf.inputs["Base Color"])
    hnt.links.new(hal_n.outputs["Color"], hbsdf.inputs["Alpha"])
    hnt.links.new(hr_n.outputs["Color"], hbsdf.inputs["Roughness"])
    hnt.links.new(hn_n.outputs["Color"], hnmap.inputs["Color"])
    hnt.links.new(hnmap.outputs["Normal"], hbsdf.inputs["Normal"])
    hbsdf.inputs["Specular IOR Level"].default_value = 0.24
    hbsdf.inputs["Coat Weight"].default_value = 0.02
    hbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.42)
    hbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(hc_mat, "surface_render_method"):
        hc_mat.surface_render_method = "BLENDED"
    hair_cards.data.materials.clear()
    hair_cards.data.materials.append(hc_mat)

    # 7. Matte-Black Elastic Hairband
    ht_mat, _, ht_bsdf, _ = common_utils._new_material("Mat_Elena_HairTie")
    ht_bsdf.inputs["Base Color"].default_value = (*_hex_to_lin(HAIR_TIE_HEX), 1.0)
    ht_bsdf.inputs["Roughness"].default_value = _clamp_r(0.82)
    ht_bsdf.inputs["Specular IOR Level"].default_value = 0.24
    ht_bsdf.inputs["Sheen Weight"].default_value = 0.0
    ht_bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.50)
    hair_tie.data.materials.clear()
    hair_tie.data.materials.append(ht_mat)


def _measure_ponytail_clearance(
    head_obj: bpy.types.Object,
    pony_core: bpy.types.Object,
    hair_cards: bpy.types.Object,
) -> Dict[str, object]:
    """Compute exact dangling ponytail bounds, max-Y, min-Z, profile by Z & rear-neck clearance for Wave 2B."""
    # Filter strictly to the free-hanging ponytail aft of the hairband plane (y > 0.072; excludes tucked nape scalp roots!)
    pony_pts = []
    for o in (pony_core, hair_cards):
        for v in o.data.vertices:
            p = o.matrix_world @ v.co
            if p.y > 0.072 or (p.z < 1.520 and p.y > 0.058):
                pony_pts.append(p)
    min_z = min(p.z for p in pony_pts)
    max_z = max(p.z for p in pony_pts)
    min_y = min(p.y for p in pony_pts)
    max_y = max(p.y for p in pony_pts)
    min_x = min(p.x for p in pony_pts)
    max_x = max(p.x for p in pony_pts)

    nape_vs = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices if (head_obj.matrix_world @ v.co).y > 0.0]
    profile_by_z = {}
    clearances_mm = []
    for z_lo in np.arange(1.495, 1.635, 0.020):
        z_hi = z_lo + 0.020
        p_band = [p for p in pony_pts if z_lo <= p.z < z_hi]
        n_band = [p for p in nape_vs if z_lo <= p.z < z_hi and abs(p.x) < 0.045]
        if not p_band:
            continue
        p_min_y = min(p.y for p in p_band)
        p_max_y = max(p.y for p in p_band)
        p_hw = max(abs(p.x) for p in p_band)
        n_max_y = max((p.y for p in n_band), default=0.038)
        clr_mm = (p_min_y - n_max_y) * 1000.0
        if z_lo < 1.60:
            clearances_mm.append(clr_mm)
        profile_by_z[f"z_{z_lo:.3f}_{z_hi:.3f}"] = {
            "pony_min_y_m": round(p_min_y, 5),
            "pony_max_y_m": round(p_max_y, 5),
            "pony_half_width_x_m": round(p_hw, 5),
            "nape_max_y_m": round(n_max_y, 5),
            "rear_neck_clearance_mm": round(clr_mm, 2),
        }

    # BVH poke check against Elena_Head rear neck (use +Y outward dot check — never skull center below Z=1.60!)
    head_bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    pokes = 0
    for p in pony_pts:
        if p.z >= 1.615:
            continue
        loc, nrm, _i, _d = head_bvh.find_nearest(p)
        if loc is None or nrm is None:
            continue
        n_out = nrm.normalized()
        if n_out.y < 0.0:
            n_out = -n_out
        if (p - loc).dot(n_out) < 0.0:
            pokes += 1

    return {
        "bounds_min_m": [round(min_x, 5), round(min_y, 5), round(min_z, 5)],
        "bounds_max_m": [round(max_x, 5), round(max_y, 5), round(max_z, 5)],
        "ponytail_min_z_m": round(min_z, 5),
        "ponytail_max_y_m": round(max_y, 5),
        "canister_plane_y_m": 0.140,
        "canister_clearance_mm": round((0.140 - max_y) * 1000.0, 2),
        "min_rear_neck_clearance_mm": round(min(clearances_mm), 2) if clearances_mm else 0.0,
        "nape_pokes": pokes,
        "profile_by_z": profile_by_z,
    }


def _run_self_qa(all_objs: Tuple[bpy.types.Object, ...], tex_info: dict, pony_info: dict) -> Tuple[dict, dict]:
    """Run strict Part 01 self-audit (data names, WORLD_BAD_LR, weights, roughness/sheen, texture health)."""
    bad_data_names = [o.name for o in all_objs if o.data.name != o.name]
    scale_bad = [o.name for o in all_objs if any(abs(s - 1.0) > 1e-5 for s in o.scale)]
    stray_objs = [o.name for o in bpy.data.objects if o.type != "MESH"]

    world_bad_lr = []
    w_bad = 0
    for o in all_objs:
        vg_names = {g.index: g.name for g in o.vertex_groups}
        mw = o.matrix_world
        for v in o.data.vertices:
            ws = [g.weight for g in v.groups if g.weight > 1e-6]
            if len(ws) > 4 or not (0.99 <= sum(ws) <= 1.01):
                w_bad += 1
            px = (mw @ v.co).x
            for g in v.groups:
                if g.weight <= 1e-4:
                    continue
                gn = vg_names[g.group]
                if ("Left" in gn and px < -0.025) or ("Right" in gn and px > 0.025):
                    world_bad_lr.append((o.name, v.index, gn, round(px, 4), round(g.weight, 4)))

    rough_issues = []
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
                    "roughness": "LINKED" if r_in.is_linked else round(float(r_in.default_value), 4),
                    "coat_roughness": round(float(cr_in.default_value), 4),
                    "sheen_weight": round(float(sh_in.default_value), 4),
                }
                if not r_in.is_linked and r_in.default_value < MIN_ROUGHNESS:
                    rough_issues.append(f"{m.name}.roughness={r_in.default_value}")
                if cr_in.default_value < MIN_ROUGHNESS:
                    rough_issues.append(f"{m.name}.coat_roughness={cr_in.default_value}")
                if sh_in.default_value > 1e-6:
                    rough_issues.append(f"{m.name}.sheen={sh_in.default_value}")

    unpacked = [img.name for img in bpy.data.images if not img.packed_file and img.source == "FILE"]
    passed = (
        not bad_data_names
        and not scale_bad
        and not stray_objs
        and not world_bad_lr
        and w_bad == 0
        and not rough_issues
        and not unpacked
        and pony_info["ponytail_max_y_m"] <= 0.140
        and pony_info["nape_pokes"] == 0
    )
    metrics = {
        "all_passed": passed,
        "bad_data_names": bad_data_names,
        "scale_bad": scale_bad,
        "stray_objects": stray_objs,
        "world_bad_lr": world_bad_lr,
        "bad_weight_verts": w_bad,
        "roughness_issues": rough_issues,
        "roughness_audit": rough_audit,
        "ponytail_max_y_m": pony_info["ponytail_max_y_m"],
        "ponytail_min_z_m": pony_info["ponytail_min_z_m"],
        "ponytail_canister_clearance_mm": pony_info["canister_clearance_mm"],
        "ponytail_min_rear_neck_clearance_mm": pony_info["min_rear_neck_clearance_mm"],
        "ponytail_nape_pokes": pony_info["nape_pokes"],
    }
    tex_qa = {
        "all_passed": not unpacked and tex_info["normal_b_min"] > 200 and tex_info["hair_strand_normal_mean_rgb"][2] > 235,
        "unpacked_images": unpacked,
        "skin_normal_mean_rgb": tex_info["normal_mean_rgb"],
        "skin_normal_std_rgb": tex_info["normal_std_rgb"],
        "skin_normal_b_min": tex_info["normal_b_min"],
        "skin_roughness_min_max_mean": tex_info["roughness_min_max_mean"],
        "hair_strand_size": tex_info["hair_strand_size"],
        "hair_strand_normal_mean_rgb": tex_info["hair_strand_normal_mean_rgb"],
        "hair_strand_normal_std_rgb": tex_info["hair_strand_normal_std_rgb"],
        "hair_strand_opaque_pct": tex_info["hair_strand_opaque_pct"],
        "hair_cap_normal_mean_rgb": tex_info.get("hair_cap_normal_mean_rgb"),
        "hair_cap_normal_std_rgb": tex_info.get("hair_cap_normal_std_rgb"),
    }
    return metrics, tex_qa


def main() -> None:
    reuse_tex = ("--reuse-tex" in sys.argv) and OUT_META.exists()
    common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection(COLLECTION_NAME)

    objs = _load_part_objects(col)
    head_obj = objs["Elena_BaseBody"]
    eyes_obj = objs["Elena_Eyes"]
    teeth_obj = objs["Elena_Teeth"]
    tongue_obj = objs["Elena_Tongue"]

    head_obj, n_caps = _extract_head_neck_collar(head_obj)
    landmarks = _refine_facial_anatomy(head_obj, eyes_obj)
    orig_hm08_uvs = _repack_head_neck_uvs(head_obj)

    if reuse_tex:
        prev_meta = json.loads(OUT_META.read_text(encoding="utf-8"))
        tex_info = prev_meta["textures"]
        print("[head_face_ponytail] Reusing verified 2K textures from metadata.json")
    else:
        uv_pos, uv_nrm, uv_hm08, uv_mask = _rasterize_uv_buffers(head_obj, orig_hm08_uvs, size=SKIN_TEX_SIZE)
        tex_info = generate_head_textures.generate_all_head_textures(
            out_dir=TEX_DIR,
            uv_pos=uv_pos,
            uv_nrm=uv_nrm,
            uv_hm08=uv_hm08,
            uv_mask=uv_mask,
            mpfb_skin_path=MPFB_SKIN_PNG,
            mpfb_eye_path=MPFB_EYE_PNG,
            landmarks=landmarks,
            hairline_fn=_hairline_z_smooth,
            skin_hex=SKIN_HEX,
            lip_hex=LIP_HEX,
            brow_hex=BROW_HEX,
            hair_dark_hex=HAIR_DARK_HEX,
            hair_light_hex=HAIR_LIGHT_HEX,
        )
        print(f"[head_face_ponytail] Textures generated: {json.dumps(tex_info)}")

    head_bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    brows_obj = _build_eyebrows(head_bvh, landmarks, col)
    lashes_obj = _build_eyelashes(head_obj, eyes_obj, col)
    scalp_cap = _build_hair_scalp_cap(head_obj, col)
    hair_tie = _build_hair_tie(col)
    pony_core = _build_ponytail_core(col)
    hair_cards = _build_hair_cards(head_bvh, scalp_cap, col)

    _assign_all_materials(
        head_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj,
        scalp_cap, pony_core, hair_tie, hair_cards, tex_info,
    )

    all_objs = (head_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj, scalp_cap, hair_tie, pony_core, hair_cards)
    mesh_stats = {}
    for o in all_objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        if o.name != "Elena_HairScalpCap" and sum(1 for f in bm.faces if f.calc_area() <= 1e-8) > 0:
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

        # STRICT naming invariant: o.data.name == o.name
        o.data.name = o.name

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
        print(f"[head_face_ponytail] Mesh {o.name}: {info}")

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[head_face_ponytail] WARN pack_all: {exc}")

    pony_info = _measure_ponytail_clearance(head_obj, pony_core, hair_cards)
    self_metrics, self_tex = _run_self_qa(all_objs, tex_info, pony_info)
    print(f"[head_face_ponytail] SELF-QA: all_passed={self_metrics['all_passed']} max_y={pony_info['ponytail_max_y_m']} min_z={pony_info['ponytail_min_z_m']} rear_clr_mm={pony_info['min_rear_neck_clearance_mm']} pokes={pony_info['nape_pokes']}")

    all_pts = [o.matrix_world @ v.co for o in all_objs for v in o.data.vertices]
    head_pts = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    meta = {
        "part": "01_head_face_ponytail",
        "collection": COLLECTION_NAME,
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "source_base_body": str(BASE_BLEND),
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "palette_override_hex": {
            "skin": SKIN_HEX,
            "lips": LIP_HEX,
            "brows": BROW_HEX,
            "iris_slate_blue": "#6E8594",
            "limbal_ring": "#2A3640",
            "hair_dark": HAIR_DARK_HEX,
            "hair_light": HAIR_LIGHT_HEX,
            "hair_tie": HAIR_TIE_HEX,
        },
        "head_bare_bounds_m": {
            "min": [round(min(p[i] for p in head_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in head_pts), 5) for i in range(3)],
        },
        "total_bounds_with_hair_m": {
            "min": [round(min(p[i] for p in all_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in all_pts), 5) for i in range(3)],
        },
        "hairband_anchor_m": {
            "base": [round(c, 5) for c in PONY_BASE],
            "center": [round(c, 5) for c in HAIRBAND_CENTER],
            "axis": [round(c, 5) for c in PONY_AXIS],
            "crown_peak_z_m": round(max(p.z for p in all_pts), 5),
        },
        "ponytail_clearance_m": pony_info,
        "landmarks_m": landmarks,
        "collar_boundary_caps": n_caps,
        "meshes": mesh_stats,
        "textures": tex_info,
        "roughness_audit": self_metrics["roughness_audit"],
        "self_qa_all_passed": self_metrics["all_passed"],
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    OUT_SELF_METRICS.write_text(json.dumps(self_metrics, indent=2), encoding="utf-8")
    OUT_SELF_TEX.write_text(json.dumps(self_tex, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[head_face_ponytail] SAVED {OUT_BLEND}")


if __name__ == "__main__":
    main()
