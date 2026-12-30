"""Build Wave 2A PART_HEAD_FACE_NECK — Sgt. Marcus 'Zero' Cole rugged head, face, eyes, stubble & neck.

Extracts head/neck/ears/upper-chest V-collar from parts/00_base_body/base_body.blend (read-only),
refines masculine facial anatomy symmetrically (X=0.000), upgrades eyes/teeth/tongue, adds
layered feathered hair-card eyebrows + upper lashes + close-cropped scalp hair contour cap,
and generates 2K UV-mapped PBR textures in 3D world space (zero 2D photo projection).

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/marcus_zero_aaa/parts/01_head_face_neck/build_head_face_neck.py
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
OUT_BLEND = PART_DIR / "head_face_neck.blend"
OUT_META = PART_DIR / "metadata.json"

MPFB_DATA = Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data")
MPFB_SKIN_PNG = MPFB_DATA / "skins" / "middleage_caucasian_male" / "middleage_lightskinned_male_diffuse.png"
MPFB_EYE_PNG = MPFB_DATA / "eyes" / "materials" / "brown_eye.png"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import common_utils  # noqa: E402

sys.path.insert(0, str(PART_DIR))
import generate_head_textures  # noqa: E402

MIN_ROUGHNESS = 0.045
TEX_SIZE = 2048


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


def _load_part_objects(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    """Append Marcus_BaseBody, Marcus_Eyes, Marcus_Teeth, Marcus_Tongue from base_body.blend (read-only)."""
    wanted = ("Marcus_BaseBody", "Marcus_Eyes", "Marcus_Teeth", "Marcus_Tongue")
    with bpy.data.libraries.load(str(BASE_BLEND), link=False) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects if n in wanted]
    objs: Dict[str, bpy.types.Object] = {}
    for o in data_to.objects:
        if o is None:
            continue
        # Remove dead Armature modifier while keeping vertex groups intact for Wave 3 assembly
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
    """Extract symmetric head, neck, ears & upper-chest V-collar (Z >= 1.50 m) and cap boundary cleanly."""
    body_obj.name = "Marcus_HeadFaceNeck"
    body_obj.data.name = "Marcus_HeadFaceNeck_Mesh"

    # Build world-space bmesh
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Clean planar bust cuts: Z = 1.508 m bottom collar + angled symmetric trap cuts (zero jagged Lego tabs!)
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 1.508)), Vector((0.0, 0.0, -1.0))),
        (Vector((0.112, 0.0, 1.540)), Vector((0.92, 0.0, -0.39)).normalized()),
        (Vector((-0.112, 0.0, 1.540)), Vector((-0.92, 0.0, -0.39)).normalized()),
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
    # Keep largest connected component containing crown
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

    # Save Spine2/Neck vertex group indices for clean cap weighting
    bm.edges.ensure_lookup_table()
    b_edges = [e for e in bm.edges if e.is_boundary]
    # Group connected boundary loops and close cleanly with an inset ring + triangle fan (max_gon=3, 0 non-manifold)
    uv_layer = bm.loops.layers.uv.active
    b_set = set(b_edges)
    ev_seen = set()
    cap_count = 0
    cap_vert_indices_info = []
    # Safe neutral UV inside neck_island gutter (before repacking)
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
        # Collect ordered vertex ring along boundary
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
        # Subtle recessed inner bevel ring so normals curve inward gracefully inside shirt collar
        inset_ring = [bm.verts.new(v.co.lerp(centroid, 0.25) + Vector((0.0, 0.0, 0.004))) for v in ring]
        center_v = bm.verts.new(centroid + Vector((0.0, 0.0, 0.009)))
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
        cap_vert_indices_info.append(len(ring))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(body_obj.data)
    bm.free()
    body_obj.data.update()

    # Assign unweighted cap vertices cleanly to Spine2 / Neck
    vg_spine2 = body_obj.vertex_groups.get("mixamorig:Spine2") or body_obj.vertex_groups.new(name="mixamorig:Spine2")
    unweighted = [v.index for v in body_obj.data.vertices if not any(g.weight > 1e-5 for g in v.groups)]
    if unweighted:
        vg_spine2.add(unweighted, 1.0, "REPLACE")

    # Enforce strict X=0.000 midline symmetry on original extracted mesh verts if any micro drift
    print(f"[head_face_neck] Extracted head+neck+collar: verts={len(body_obj.data.vertices)} polys={len(body_obj.data.polygons)} caps={cap_count} {cap_vert_indices_info}")
    return body_obj, cap_count


def _refine_facial_anatomy(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object) -> Dict[str, List[float]]:
    """Mathematically sculpt masculine Sgt. Marcus 'Zero' Cole facial likeness symmetrically (X=0.000)."""
    # Build true sphere center from inner/outer eyeball bounds (avoiding mean bias toward front iris!)
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    eye_center_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_front_y = min(v.y for v in l_eye)
    # Typical MakeHuman eyeball radius (~14.5-15.5mm); take anterior X/Z half-span + 0.5mm safety
    cornea_r = 0.5 * (max(v.x for v in l_eye) - min(v.x for v in l_eye))
    ant_r = max((v - eye_center_l).length for v in l_eye if v.y <= eye_center_l.y)
    cornea_r = max(cornea_r, min(ant_r, 0.0172))

    # Identify exact upper/lower eyelid edge verts to protect from eyeball clipping
    mesh = head_obj.data
    mw = head_obj.matrix_world
    mwi = mw.inverted_safe()

    # Sculpt every vertex symmetrically
    for v in mesh.vertices:
        p = mw @ v.co
        x, y, z = p.x, p.y, p.z
        ax = abs(x)
        sx = 1.0 if x > 1e-6 else (-1.0 if x < -1e-6 else 0.0)

        dx = 0.0
        dy = 0.0
        dz = 0.0

        # Protect actual inner eyeball contact rim & lid margin from inward push
        d_eye = (Vector((ax, y, z)) - eye_center_l).length
        lid_protect = _smoothstep(cornea_r + 0.0025, cornea_r + 0.0095, d_eye) if y < -0.105 and 1.718 < z < 1.750 else 1.0

        # 1. Strong battle-hardened supraorbital brow ridge & furrowed glabella frown (~38-42yo veteran)
        brow_w = _gauss3(ax, y, z, 0.032, -0.133, 1.752, 0.035, 0.028, 0.0115) * _smoothstep(-0.100, -0.125, y)
        dy -= 0.0056 * brow_w
        dz -= 0.0018 * brow_w

        # Furrowed glabella frown trough + strong angled corrugator brow-head pads
        glab_w = _gauss3(ax, y, z, 0.000, -0.136, 1.751, 0.0085, 0.020, 0.012) * _smoothstep(-0.115, -0.130, y)
        dy += 0.0022 * glab_w
        arch_in = _gauss3(ax, y, z, 0.0155, -0.137, 1.7515, 0.0105, 0.020, 0.009) * _smoothstep(-0.115, -0.130, y)
        dy -= 0.0034 * arch_in
        dz -= 0.0010 * arch_in

        # 2. Deep-set upper orbit + weathered lower lids + focused lowered upper lids (intense veteran stare!)
        sock_w = _gauss3(ax, y, z, 0.029, -0.125, 1.743, 0.024, 0.018, 0.007) * lid_protect * _smoothstep(-0.106, -0.124, y)
        dy += 0.0022 * sock_w
        # Lower upper lid slightly more & firm/raise lower lid for focused tactical squint (NOT startled!)
        ulid_w = _gauss3(ax, y, z, 0.031, -0.124, 1.739, 0.016, 0.012, 0.0065) * _smoothstep(-0.114, -0.122, y)
        dz -= 0.0024 * ulid_w
        llid_w = _gauss3(ax, y, z, 0.031, -0.124, 1.727, 0.015, 0.012, 0.0046) * _smoothstep(-0.114, -0.122, y)
        dz += 0.0012 * llid_w
        # Firm weathered orbicularis under-eye ridge
        llid_firm = _gauss3(ax, y, z, 0.031, -0.126, 1.724, 0.016, 0.014, 0.0040) * _smoothstep(-0.112, -0.122, y)
        dy -= 0.0008 * llid_firm

        # 3. Straight rugged masculine nose bridge + subtle dorsal strength + broader nose tip & nostrils
        bridge_w = _gauss3(ax, y, z, 0.000, -0.145, 1.718, 0.013, 0.025, 0.024) * _smoothstep(-0.115, -0.136, y)
        dy -= 0.0030 * bridge_w
        bridge_bump = _gauss3(ax, y, z, 0.000, -0.147, 1.716, 0.009, 0.018, 0.012) * _smoothstep(-0.124, -0.138, y)
        dy -= 0.0004 * bridge_bump
        bridge_sq = _gauss3(ax, y, z, 0.0080, -0.144, 1.714, 0.0075, 0.020, 0.022) * _smoothstep(-0.118, -0.136, y)
        dx += 0.0014 * bridge_sq * sx
        tip_w = _gauss3(ax, y, z, 0.000, -0.155, 1.690, 0.014, 0.020, 0.014) * _smoothstep(-0.125, -0.145, y)
        dy -= 0.0026 * tip_w
        dz -= 0.0020 * tip_w
        # Widen & square the masculine nose tip cartilages
        tip_sq = _gauss3(ax, y, z, 0.0095, -0.152, 1.689, 0.009, 0.016, 0.011) * _smoothstep(-0.128, -0.144, y)
        dx += 0.0021 * tip_sq * sx
        dy -= 0.0012 * tip_sq
        # Broader rugged nostril wings / alae
        ala_w = _gauss3(ax, y, z, 0.0195, -0.136, 1.678, 0.0105, 0.015, 0.010) * _smoothstep(-0.115, -0.130, y)
        dx += 0.0028 * ala_w * sx
        dy -= 0.0012 * ala_w

        # 4. Sharper zygomatic cheekbones + lean sub-malar hollow beneath (~40yo lean veteran)
        zyg_w = _gauss3(ax, y, z, 0.054, -0.097, 1.707, 0.020, 0.026, 0.0135) * _smoothstep(-0.055, -0.088, y)
        dx += 0.0040 * zyg_w * sx
        dy -= 0.0030 * zyg_w
        hollow_w = _gauss3(ax, y, z, 0.047, -0.092, 1.665, 0.016, 0.024, 0.0165) * _smoothstep(-0.058, -0.090, y)
        dx -= 0.0030 * hollow_w * sx
        dy += 0.0010 * hollow_w

        # 5. Deeper nasolabial crease flowing cleanly from nostril wing past mouth corner + subtle cheek overhang
        if 1.630 < z < 1.686 and y < -0.102:
            t_nl = max(0.0, min(1.0, (1.678 - z) / 0.044))
            nl_cx = 0.020 + 0.021 * t_nl
            nl_env = _smoothstep(1.630, 1.644, z) * _smoothstep(1.685, 1.672, z) * _smoothstep(-0.102, -0.126, y)
            nl_w = math.exp(-((ax - nl_cx) / 0.0052) ** 2) * nl_env
            dy += 0.0025 * nl_w
            nl_pad = math.exp(-((ax - (nl_cx + 0.0085)) / 0.0068) ** 2) * nl_env
            dy -= 0.0010 * nl_pad

        # 6. Firm closed determined veteran mouth (brings recessed anterior lower lip forward cleanly!)
        lip_w = _gauss3(ax, y, z, 0.000, -0.135, 1.649, 0.030, 0.016, 0.009) * _smoothstep(-0.115, -0.130, y)
        dy += 0.0010 * lip_w
        # Bring outer anterior lower lip forward & slightly up so lips sit firmly set without dark parted recess
        llip_close = _gauss3(ax, y, z, 0.000, -0.132, 1.642, 0.024, 0.010, 0.0055) * _smoothstep(-0.124, -0.129, y)
        dy -= 0.0020 * llip_close
        dz += 0.0007 * llip_close
        # Slight downward/firm tension on outer mouth corners
        mcorner_w = _gauss3(ax, y, z, 0.028, -0.124, 1.646, 0.010, 0.014, 0.008) * _smoothstep(-0.110, -0.122, y)
        dx += 0.0018 * mcorner_w * sx
        dy += 0.0008 * mcorner_w
        dz -= 0.0008 * mcorner_w

        # 7. Squarer masculine jaw / gonion + firmer projecting chin (stays cleanly inside chinstrap & boom mic!)
        gon_w = _gauss3(ax, y, z, 0.056, -0.057, 1.643, 0.023, 0.033, 0.022) * _smoothstep(-0.018, -0.045, y)
        dx += 0.0048 * gon_w * sx
        dz -= 0.0028 * gon_w
        jaw_mid_w = _gauss3(ax, y, z, 0.041, -0.095, 1.622, 0.020, 0.026, 0.017) * _smoothstep(-0.065, -0.090, y)
        dx += 0.0030 * jaw_mid_w * sx
        dz -= 0.0018 * jaw_mid_w
        chin_w = _gauss3(ax, y, z, 0.000, -0.132, 1.618, 0.023, 0.024, 0.016) * _smoothstep(-0.090, -0.118, y)
        dy -= 0.0042 * chin_w
        dz -= 0.0016 * chin_w
        chin_sq = _gauss3(ax, y, z, 0.019, -0.124, 1.617, 0.0115, 0.018, 0.0125) * _smoothstep(-0.095, -0.118, y)
        dx += 0.0026 * chin_sq * sx
        dy -= 0.0024 * chin_sq
        labio_w = _gauss3(ax, y, z, 0.000, -0.133, 1.633, 0.022, 0.014, 0.005) * _smoothstep(-0.115, -0.128, y)
        dy += 0.0018 * labio_w

        # 8. Smooth +0.65mm buzz-hair micro-volume on skull interior (replaces stepped duplicate cap; crown <= 1.8507m!)
        rel_y_h = y - (-0.025)
        th_h = math.atan2(ax, -rel_y_h)
        k_th = (0.00, 0.42, 0.85, 1.25, 1.56, 1.88, 2.28, 3.1416)
        k_hz = (1.790, 1.800, 1.772, 1.728, 1.746, 1.692, 1.648, 1.630)
        z_hl = float(np.interp(th_h, k_th, k_hz))
        ear_d = math.hypot((y + 0.017) / 0.021, (z - 1.714) / 0.034)
        ear_ex = _smoothstep(0.070, 0.077, ax) * (1.0 - _smoothstep(0.85, 1.25, ear_d))
        buzz_m = _smoothstep(z_hl, z_hl + 0.032, z) * (1.0 - ear_ex)
        if buzz_m > 1e-4:
            rad_h = Vector((x, y + 0.025, z - 1.735))
            if rad_h.length > 1e-4:
                rn = rad_h.normalized()
                dx += rn.x * 0.00065 * buzz_m
                dy += rn.y * 0.00065 * buzz_m
                dz += rn.z * 0.00065 * buzz_m

        # 8. Subtle ear upper-helix tuck inside ComTac earcup clearance zone (Z=1.67..1.74)
        ear_w = _smoothstep(0.076, 0.088, ax) * _smoothstep(1.682, 1.705, z) * _smoothstep(1.750, 1.735, z) * _smoothstep(-0.042, -0.025, y) * _smoothstep(0.004, -0.012, y)
        dx -= 0.0016 * ear_w * sx

        # 9. Muscular neck: thicker lateral neck, sternocleidomastoid cords, Adam's apple, traps
        neck_lat_w = _smoothstep(0.036, 0.056, ax) * _smoothstep(0.088, 0.068, ax) * _smoothstep(1.535, 1.568, z) * _smoothstep(1.645, 1.610, z)
        dx += 0.0030 * neck_lat_w * sx
        # Sternocleidomastoid (SCM) oblique ridge from mastoid (0.056, 0.006, 1.65) -> sternal notch (0.016, -0.064, 1.545)
        if 1.535 < z < 1.655 and y < 0.025:
            t_scm = max(0.0, min(1.0, (1.650 - z) / 0.105))
            scm_x = 0.056 - 0.040 * t_scm
            scm_y = 0.006 - 0.070 * t_scm
            scm_w = math.exp(-((ax - scm_x) / 0.012) ** 2 - ((y - scm_y) / 0.016) ** 2) * math.sin(t_scm * math.pi)
            dy -= 0.0020 * scm_w
            dx += 0.0014 * scm_w * sx
        # Subtle Adam's apple prominence at throat midline Z ≈ 1.594
        adam_w = _gauss3(ax, y, z, 0.000, -0.071, 1.594, 0.013, 0.016, 0.013) * _smoothstep(-0.045, -0.062, y)
        dy -= 0.0024 * adam_w
        # Athletic trapezius fullness
        trap_w = _smoothstep(0.058, 0.088, ax) * _smoothstep(0.145, 0.112, ax) * _smoothstep(1.515, 1.545, z) * _smoothstep(1.592, 1.562, z) * _smoothstep(-0.030, 0.015, y)
        dz += 0.0032 * trap_w
        dy += 0.0012 * trap_w

        # Exact midline zero X clamp
        if ax < 1e-5:
            dx = 0.0

        v.co = mwi @ Vector((x + dx, y + dy, z + dz))

    # Post-sculpt safety check: ensure no anterior eyelid vertex penetrates outer cornea shell
    pushed = 0
    for v in mesh.vertices:
        p = mw @ v.co
        if p.y < eye_center_l.y - 0.004 and 1.720 < p.z < 1.748 and 0.015 < abs(p.x) < 0.050:
            ec = Vector((eye_center_l.x if p.x >= 0 else -eye_center_l.x, eye_center_l.y, eye_center_l.z))
            dv = p - ec
            # Actual anterior radius ~15.8 mm; only nudge if truly buried inside cornea
            min_r = 0.0148
            if dv.length < min_r and dv.length > 1e-5:
                p_out = ec + dv.normalized() * min_r
                v.co = mwi @ p_out
                pushed += 1
    mesh.update()
    print(f"[head_face_neck] Anatomical sculpt done (cornea clearance nudges={pushed}, eye_center_L={tuple(round(c,5) for c in eye_center_l)}, cornea_r={cornea_r:.5f})")

    # Smooth gently ONLY across the non-lid sculpted cheek/jaw transition? No, Gaussian falloffs are already C^inf smooth!
    # Re-measure exact key landmarks post-sculpt
    vs = [mw @ v.co for v in mesh.vertices]
    def fmin_y(pred):
        c = [p for p in vs if pred(p)]
        return min(c, key=lambda p: p.y) if c else Vector((0, 0, 0))
    def fmax_z(pred):
        c = [p for p in vs if pred(p)]
        return max(c, key=lambda p: p.z) if c else Vector((0, 0, 0))
    def fmax_x(pred):
        c = [p for p in vs if pred(p)]
        return max(c, key=lambda p: p.x) if c else Vector((0, 0, 0))

    nose_tip = fmin_y(lambda p: 1.675 < p.z < 1.710 and abs(p.x) < 0.008)
    subnasale = fmin_y(lambda p: 1.665 < p.z < 1.676 and abs(p.x) < 0.006)
    # Exact recessed mouth parting cleft (max Y between upper/lower lips, NOT upper-lip anterior peak!)
    cleft_cand = [p for p in vs if 1.642 < p.z < 1.650 and abs(p.x) < 0.004 and p.y < -0.120]
    mouth_mid = max(cleft_cand, key=lambda p: p.y) if cleft_cand else fmin_y(lambda p: 1.644 < p.z < 1.649 and abs(p.x) < 0.006)
    print(f"[head_face_neck] Measured mouth_cleft={tuple(round(c,5) for c in mouth_mid)}")
    chin_front = fmin_y(lambda p: 1.612 < p.z < 1.630 and abs(p.x) < 0.008)
    chin_bottom = min([p for p in vs if 1.595 < p.z < 1.622 and p.y < -0.095 and abs(p.x) < 0.006], key=lambda p: p.z)
    brow_l = fmin_y(lambda p: 1.748 < p.z < 1.766 and 0.022 < p.x < 0.042)
    glabella = fmin_y(lambda p: 1.748 < p.z < 1.764 and abs(p.x) < 0.006)
    crown = fmax_z(lambda p: True)
    ear_pts = [p for p in vs if p.x > 0.075 and 1.678 < p.z < 1.748 and -0.04 < p.y < 0.002]
    jaw_l = fmax_x(lambda p: 1.620 < p.z < 1.655 and -0.085 < p.y < -0.025)
    back_skull = max([p for p in vs if p.z > 1.66], key=lambda p: p.y)

    lm = {
        "crown": [round(c, 5) for c in crown],
        "glabella": [round(c, 5) for c in glabella],
        "brow_L": [round(c, 5) for c in brow_l],
        "eye_L": [round(c, 5) for c in eye_center_l],
        "eye_R": [round(-eye_center_l.x, 5), round(eye_center_l.y, 5), round(eye_center_l.z, 5)],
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
    return lm


def _repack_head_neck_uvs(head_obj: bpy.types.Object) -> np.ndarray:
    """Keep hm08 island continuity with uniform scale repacking into [0.02, 0.98] for 2K texel density.

    Returns original hm08 UV coordinates per loop (shape (n_loops, 2)) for sampling MakeHuman CC0 diffuse.
    """
    mesh = head_obj.data
    uv_layer = mesh.uv_layers.active
    n_loops = len(uv_layer.data)
    orig_uvs = np.empty((n_loops, 2), dtype=np.float32)
    for i, item in enumerate(uv_layer.data):
        orig_uvs[i, 0] = item.uv.x
        orig_uvs[i, 1] = item.uv.y

    # Classify each polygon into head_island (u > 0.58) vs neck_island (u <= 0.58)
    head_polys = []
    neck_polys = []
    for p in mesh.polygons:
        us = [orig_uvs[li, 0] for li in p.loop_indices]
        if min(us) > 0.58:
            head_polys.append(p)
        else:
            neck_polys.append(p)

    # Exact measured bbox for uniform aspect-preserving packing
    h_u = [orig_uvs[li, 0] for p in head_polys for li in p.loop_indices]
    h_v = [orig_uvs[li, 1] for p in head_polys for li in p.loop_indices]
    hu0, hu1, hv0, hv1 = min(h_u), max(h_u), min(h_v), max(h_v)
    h_scale = min(0.415 / max(hu1 - hu0, 1e-5), 0.945 / max(hv1 - hv0, 1e-5))
    h_dst_u0 = 0.562
    h_dst_v0 = 0.028

    n_u = [orig_uvs[li, 0] for p in neck_polys for li in p.loop_indices]
    n_v = [orig_uvs[li, 1] for p in neck_polys for li in p.loop_indices]
    nu0, nu1, nv0, nv1 = min(n_u), max(n_u), min(n_v), max(n_v)
    n_scale = min(0.505 / max(nu1 - nu0, 1e-5), 0.440 / max(nv1 - nv0, 1e-5))
    n_dst_u0 = 0.025
    n_dst_v0 = 0.045

    for p in head_polys:
        for li in p.loop_indices:
            uv_layer.data[li].uv.x = h_dst_u0 + (orig_uvs[li, 0] - hu0) * h_scale
            uv_layer.data[li].uv.y = h_dst_v0 + (orig_uvs[li, 1] - hv0) * h_scale

    for p in neck_polys:
        for li in p.loop_indices:
            uv_layer.data[li].uv.x = n_dst_u0 + (orig_uvs[li, 0] - nu0) * n_scale
            uv_layer.data[li].uv.y = n_dst_v0 + (orig_uvs[li, 1] - nv0) * n_scale

    mesh.update()
    print(f"[head_face_neck] UV packed: head_polys={len(head_polys)} scale={h_scale:.3f}, neck_polys={len(neck_polys)} scale={n_scale:.3f}")
    return orig_uvs


def _rasterize_uv_buffers(
    head_obj: bpy.types.Object,
    orig_hm08_uvs: np.ndarray,
    size: int = TEX_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world pos, world normal, and original hm08 UV onto (size x size) top-down UV canvas."""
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
        # Convert to top-down pixel coords (v=1 -> row 0)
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
        # Tiny epsilon covers shared triangle edges cleanly without cracks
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
        if len(lis) < 3:
            continue
        for k in range(1, len(lis) - 1):
            tri_l = (lis[0], lis[k], lis[k + 1])
            tri_v = (vis[0], vis[k], vis[k + 1])
            u_pts = [uv_data[li].uv.x for li in tri_l]
            v_pts = [uv_data[li].uv.y for li in tri_l]
            p_pts = [np.array(w_verts[vi], dtype=np.float32) for vi in tri_v]
            n_pts = [np.array(w_nrms[vi], dtype=np.float32) for vi in tri_v]
            h_pts = [orig_hm08_uvs[li] for li in tri_l]
            raster_tri(u_pts, v_pts, p_pts, n_pts, h_pts)

    return pos_map, nrm_map, hm_map, mask


def _make_closed_hair_card_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    grid_pts: List[List[Vector]],
    grid_nrms: List[List[Vector]],
    thickness: float = 0.00018,
    rim_uv: Tuple[float, float] = (0.001, 0.001),
    front_only_uv: bool = False,
) -> None:
    """Append a curved closed manifold micro-thin hair card strip (0 non-manifold edges, transparent rims).

    When front_only_uv=True, only the outward (+grid_nrms) sheet carries hair-card UVs while the inner
    backing sheet and side walls map to transparent rim_uv — preventing double-sheet opacity crush.
    """
    rows = len(grid_pts)
    cols = len(grid_pts[0])
    f_verts = [[bm.verts.new(grid_pts[r][c] + grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]
    b_verts = [[bm.verts.new(grid_pts[r][c] - grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]

    def set_face_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    # Front (+grid_nrms) & Back (-grid_nrms) sheets
    for r in range(rows - 1):
        v0, v1 = r / float(rows - 1), (r + 1) / float(rows - 1)
        for c in range(cols - 1):
            u0, u1 = c / float(cols - 1), (c + 1) / float(cols - 1)
            ff = bm.faces.new((f_verts[r][c], f_verts[r][c + 1], f_verts[r + 1][c + 1], f_verts[r + 1][c]))
            set_face_uv(ff, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            fb = bm.faces.new((b_verts[r][c], b_verts[r + 1][c], b_verts[r + 1][c + 1], b_verts[r][c + 1]))
            if front_only_uv:
                set_face_uv(fb, [rim_uv] * 4)
            else:
                set_face_uv(fb, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    # Closed perimeter side walls mapped strictly to transparent pixel (0.001, 0.001)
    for c in range(cols - 1):
        f1 = bm.faces.new((f_verts[0][c], b_verts[0][c], b_verts[0][c + 1], f_verts[0][c + 1]))
        set_face_uv(f1, [rim_uv] * 4)
        f2 = bm.faces.new((f_verts[rows - 1][c], f_verts[rows - 1][c + 1], b_verts[rows - 1][c + 1], b_verts[rows - 1][c]))
        set_face_uv(f2, [rim_uv] * 4)
    for r in range(rows - 1):
        f1 = bm.faces.new((f_verts[r][0], f_verts[r + 1][0], b_verts[r + 1][0], b_verts[r][0]))
        set_face_uv(f1, [rim_uv] * 4)
        f2 = bm.faces.new((f_verts[r][cols - 1], b_verts[r][cols - 1], b_verts[r + 1][cols - 1], f_verts[r + 1][cols - 1]))
        set_face_uv(f2, [rim_uv] * 4)


def _build_eyebrows(head_obj: bpy.types.Object, bvh: BVHTree, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build 1 skin-hugging (<= 0.58 mm) organically tapered feathered hair-card strip per eyebrow."""
    eye_l = Vector(lm["eye_L"])
    brow_l = Vector(lm["brow_L"])

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Single closed manifold micro-thin sheet (front sheet carries hair UVs, back mapped transparent):
    # High conformity (rows=10, cols=24) eliminates chord-cutting across the sculpted brow overhang bulge!
    # Center offset 0.44 mm + splay 0.00..0.08 mm + half-thickness 0.05 mm = 0.49..0.57 mm MAX (<= 0.60 mm!)
    off_n = 0.00044
    thickness = 0.00010
    rows, cols = 10, 24
    sample_nz = []
    for side in (1.0, -1.0):
        g_pts: List[List[Vector]] = []
        g_nrms: List[List[Vector]] = []
        for r in range(rows):
            tv = r / float(rows - 1) - 0.5  # [-0.5, +0.5]
            row_p, row_n = [], []
            for c in range(cols):
                tu = c / float(cols - 1)
                ax = 0.0095 + tu * 0.0495
                # Furrowed veteran masculine brow curve hugging low right along supraorbital ridge (matches refs/front.jpg!):
                z_c = (
                    (eye_l.z + 0.0124)
                    + 0.0032 * math.sin(min(1.0, tu * 1.12) * math.pi * 0.80)
                    - 0.0018 * (1.0 - _smoothstep(0.0, 0.24, tu))
                    - 0.0032 * max(0.0, tu - 0.56) ** 1.25 * 2.2
                )
                # Organic silhouette height taper (fuller inner-mid, rounded feathered head, wispy lateral tail)
                taper_in = 0.84 + 0.24 * _smoothstep(0.0, 0.26, tu)
                taper_out = 1.0 - 0.52 * _smoothstep(0.46, 1.0, tu) ** 1.15
                lh = 0.0138 * taper_in * taper_out
                z = z_c + tv * lh
                origin = Vector((side * ax, -0.220, z))
                hit_loc, hit_nrm, _idx, _dist = bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.16)
                if hit_loc is None or hit_nrm is None:
                    hit_loc, hit_nrm, _idx, _dist = bvh.find_nearest(Vector((side * ax, -0.175, z)))
                if hit_loc is None or hit_nrm is None:
                    hit_loc = Vector((side * ax, brow_l.y, z))
                    hit_nrm = Vector((0.0, -1.0, 0.15)).normalized()
                hn = hit_nrm.normalized()
                if side > 0 and r == rows // 2 and c in (2, 10, 20):
                    sample_nz.append((round(tu, 2), round(z, 4), round(hn.y, 3), round(hn.z, 3)))
                splay = max(0.0, tv + 0.5) * 0.00008
                p = hit_loc + hn * (off_n + splay)
                row_p.append(p)
                row_n.append(hn)
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_hair_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=thickness, front_only_uv=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Verify outward-facing normals AND positive skin clearance on EVERY textured front quad centroid!
    bad_facing = 0
    clrs_mm = []
    for f in bm.faces:
        uvs = [lp[uv_layer].uv for lp in f.loops]
        is_front = any(u.x > 0.02 or u.y > 0.02 for u in uvs)
        if not is_front:
            continue
        if f.normal.y > 0.25:
            bad_facing += 1
        fc = f.calc_center_median()
        loc, nrm, _i, _d = bvh.find_nearest(fc)
        if loc is not None and nrm is not None:
            clrs_mm.append((fc - loc).dot(nrm.normalized()) * 1000.0)
    min_c = min(clrs_mm) if clrs_mm else 0.0
    max_c = max(clrs_mm) if clrs_mm else 0.0
    n_clip = sum(1 for c in clrs_mm if c < 0.05)
    print(f"[head_face_neck] Eyebrows built (rows={rows} cols={cols}, clr_mm={min_c:.3f}..{max_c:.3f}, clip<0.05mm={n_clip}/{len(clrs_mm)}, ridge_nrm={sample_nz}, bad_facing={bad_facing})")

    mesh = bpy.data.meshes.new("Marcus_Eyebrows_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Marcus_Eyebrows", mesh)
    col.objects.link(obj)
    vg = obj.vertex_groups.new(name="mixamorig:Head")
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_eyelashes(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build subtle dark masculine upper lash-line hair cards nestled cleanly along upper eyelid margins."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    ec_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_r = 0.0155

    # Analytical crisp arc hugging the exact upper eyelid curve
    hvs = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    cand = [
        p for p in hvs
        if 0.016 < p.x < 0.049 and p.y < ec_l.y - 0.004 and ec_l.z + 0.001 < p.z < ec_l.z + 0.011
        and abs((p - ec_l).length - cornea_r) < 0.0045
    ]
    cols = 9
    xs_bin = np.linspace(0.017, 0.047, cols)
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
            ang = (u - 0.5) * 1.40
            x = ec_l.x + math.sin(ang) * 0.0142
            z = ec_l.z + 0.0052 * math.cos(ang * 1.05) + 0.0014
            y = ec_l.y - math.sqrt(max(1e-5, cornea_r * cornea_r - (x - ec_l.x) ** 2 - (z - ec_l.z) ** 2)) - 0.0012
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
                base = Vector((side * p_l.x, p_l.y - 0.0007, p_l.z + 0.0003))
                ec = Vector((side * ec_l.x, ec_l.y, ec_l.z))
                rad = (base - ec).normalized()
                lash_dir = (Vector((side * 0.22 * tu, -0.94, 0.22)) + rad * 0.16).normalized()
                lash_len = 0.0052 * (0.72 + 0.36 * math.sin(tu * math.pi))
                pt = base + rad * 0.0005 + lash_dir * (lash_len * tv)
                row_p.append(pt)
                row_n.append(Vector((0.0, -0.35, 0.94)).normalized())
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_hair_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00040)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Marcus_Eyelashes_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Marcus_Eyelashes", mesh)
    col.objects.link(obj)
    vg = obj.vertex_groups.new(name="mixamorig:Head")
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_buzz_hair_cap(head_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Create a closed manifold close-cropped military hair shell that dips flush inside skin at hairline edges.

    Uses exact UVMap copied from Marcus_HeadFaceNeck so buzz hair color, nape fade & salt-and-pepper texture match seamlessly,
    with <= 1.2 mm crown lift (strictly <= 1.8512 m inside helmet clearance!).
    """
    dup_mesh = head_obj.data.copy()
    dup_obj = bpy.data.objects.new("Marcus_BuzzHairCap", dup_mesh)
    dup_obj.matrix_world = head_obj.matrix_world.copy()
    col.objects.link(dup_obj)

    bm = bmesh.new()
    bm.from_mesh(dup_mesh)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    def hair_keep_score(c: Vector) -> bool:
        ax = abs(c.x)
        rel_y = c.y - (-0.025)
        theta = math.atan2(ax, -rel_y)
        k_th = (0.00, 0.42, 0.85, 1.25, 1.56, 1.88, 2.28, 3.1416)
        k_hz = (1.802, 1.814, 1.786, 1.744, 1.756, 1.712, 1.668, 1.652)
        z_hl = float(np.interp(theta, k_th, k_hz))
        # Exclude ear helix cleanly
        ear_d = math.hypot((c.y + 0.017) / 0.022, (c.z - 1.714) / 0.036)
        if ax > 0.068 and ear_d < 1.25:
            return False
        return c.z >= z_hl

    del_faces = [f for f in bm.faces if not hair_keep_score(f.calc_center_median())]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.normal_update()
    bm.edges.ensure_lookup_table()

    # Compute shortest hop distance from boundary verts to feather hair offset smoothly:
    # boundary = -0.35 mm (tucked cleanly inside skull, ZERO swim-cap step!), interior >= 2 rings = +1.1 mm max
    b_verts = {v for e in bm.edges if e.is_boundary for v in e.verts}
    dist_ring: Dict[int, int] = {v.index: 0 for v in b_verts}
    frontier = list(b_verts)
    for ring in range(1, 5):
        nxt = []
        for v in frontier:
            for e in v.link_edges:
                ov = e.other_vert(v)
                if ov.index not in dist_ring:
                    dist_ring[ov.index] = ring
                    nxt.append(ov)
        frontier = nxt

    # Build inner backing shell tucked -0.8 mm inside head to make closed manifold volume (0 non-manifold edges!)
    orig_verts = list(bm.verts)
    orig_faces = list(bm.faces)
    uv_layer = bm.loops.layers.uv.active
    inner_map: Dict[int, bmesh.types.BMVert] = {}
    for v in orig_verts:
        nrm = v.normal.normalized() if v.normal.length > 1e-5 else Vector((0, 0, 1))
        inner_map[v.index] = bm.verts.new(v.co - nrm * 0.0012)
        d = dist_ring.get(v.index, 4)
        # Smooth offset: dips -0.3 mm at edge, swells gently to +1.05 mm inside scalp (crown <= 1.8511 m)
        t = min(1.0, d / 3.0)
        s = t * t * (3.0 - 2.0 * t)
        lift = -0.00035 + 0.00145 * s
        v.co = v.co + nrm * lift

    for f in orig_faces:
        nf = bm.faces.new([inner_map[v.index] for v in reversed(f.verts)])
        if uv_layer:
            for lp_o, lp_n in zip(reversed(f.loops), nf.loops):
                lp_n[uv_layer].uv = lp_o[uv_layer].uv.copy()

    # Bridge boundary edges between outer and inner shells
    for e in list(bm.edges):
        if len(e.link_faces) == 1 and e.verts[0].index in inner_map and e.verts[1].index in inner_map:
            v0, v1 = e.verts
            iv0, iv1 = inner_map[v0.index], inner_map[v1.index]
            try:
                bf = bm.faces.new((v0, v1, iv1, iv0))
                if uv_layer:
                    for lp in bf.loops:
                        lp[uv_layer].uv = Vector((0.80, 0.20))
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(dup_mesh)
    bm.free()
    dup_mesh.update()

    # Rigidly assign to mixamorig:Head
    dup_obj.vertex_groups.clear()
    vg = dup_obj.vertex_groups.new(name="mixamorig:Head")
    vg.add(list(range(len(dup_mesh.vertices))), 1.0, "REPLACE")
    for p in dup_mesh.polygons:
        p.use_smooth = True
    return dup_obj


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
    buzz_obj: bpy.types.Object,
    eyes_obj: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
    brows_obj: bpy.types.Object,
    lashes_obj: bpy.types.Object,
    tex_info: dict,
) -> None:
    # 1. Head / Face / Neck 2K PBR Skin Shader (Subsurface 0.12, IOR 1.40, OpenGL +Y normal, roughness map)
    smat, nt, bsdf, _ = common_utils._new_material("Mat_Marcus_HeadSkin")
    img_alb = _load_packed_image(Path(tex_info["albedo"]), "sRGB")
    img_nrm = _load_packed_image(Path(tex_info["normal"]), "Non-Color")
    img_rgh = _load_packed_image(Path(tex_info["roughness"]), "Non-Color")

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = img_alb
    tex_alb.location = (-420, 260)
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.image = img_rgh
    tex_rgh.location = (-420, -20)
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.image = img_nrm
    tex_nrm.location = (-680, -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = 1.0
    nmap.location = (-360, -300)
    nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Subsurface Weight"].default_value = 0.12
    bsdf.inputs["Subsurface Scale"].default_value = 0.010
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.015
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.42)

    head_obj.data.materials.clear()
    head_obj.data.materials.append(smat)
    for p in head_obj.data.polygons:
        p.use_smooth = True

    # 2. Optional buzz hair cap shader skipped when smooth micro-volume is sculpted directly on head mesh
    if buzz_obj is not None:
        hmat, hnt, hbsdf, _ = common_utils._new_material("Mat_Marcus_BuzzHair")
        ht_alb = hnt.nodes.new("ShaderNodeTexImage")
        ht_alb.image = img_alb
        ht_alb.location = (-460, 220)
        hnt.links.new(ht_alb.outputs["Color"], hbsdf.inputs["Base Color"])
        ht_nrm = hnt.nodes.new("ShaderNodeTexImage")
        ht_nrm.image = img_nrm
        ht_nrm.location = (-720, -240)
        hnmap = hnt.nodes.new("ShaderNodeNormalMap")
        hnmap.uv_map = "UVMap"
        hnmap.inputs["Strength"].default_value = 1.25
        hnmap.location = (-400, -240)
        hnt.links.new(ht_nrm.outputs["Color"], hnmap.inputs["Color"])
        hnt.links.new(hnmap.outputs["Normal"], hbsdf.inputs["Normal"])
        hbsdf.inputs["Roughness"].default_value = _clamp_r(0.82)
        hbsdf.inputs["Sheen Weight"].default_value = 0.0
        hbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.45)
        buzz_obj.data.materials.clear()
        buzz_obj.data.materials.append(hmat)

    # 3. Multi-Layer Marcus_Eyes: slot 0 = opaque iris/sclera shell (277v), slot 1 = glTF-friendly clear cornea (257v)
    emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Marcus_EyeIrisSclera")
    img_eye = _load_packed_image(Path(tex_info["eye"]), "sRGB")
    etex = ent.nodes.new("ShaderNodeTexImage")
    etex.image = img_eye
    etex.location = (-360, 120)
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

    emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Marcus_EyeCornea")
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

    # Assign outer shells (larger radius / 257 verts each) to slot 1 (cornea), inner shells (277 verts) to slot 0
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
        st = [v]
        comp_v = []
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

    # 4. Teeth & Tongue (fixing #8 advisory: Roughness >= 0.045 AND Coat Roughness >= 0.045!)
    tmat, _, tbsdf, _ = common_utils._new_material("Mat_Marcus_Teeth")
    tbsdf.inputs["Base Color"].default_value = (0.76, 0.72, 0.62, 1.0)
    tbsdf.inputs["Roughness"].default_value = _clamp_r(0.28)
    tbsdf.inputs["IOR"].default_value = 1.54
    tbsdf.inputs["Subsurface Weight"].default_value = 0.14
    tbsdf.inputs["Subsurface Scale"].default_value = 0.004
    tbsdf.inputs["Sheen Weight"].default_value = 0.0
    tbsdf.inputs["Coat Weight"].default_value = 0.35
    tbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.085)
    teeth_obj.data.materials.clear()
    teeth_obj.data.materials.append(tmat)

    gmat, _, gbsdf, _ = common_utils._new_material("Mat_Marcus_Tongue")
    gbsdf.inputs["Base Color"].default_value = (0.34, 0.11, 0.11, 1.0)
    gbsdf.inputs["Roughness"].default_value = _clamp_r(0.42)
    gbsdf.inputs["IOR"].default_value = 1.38
    gbsdf.inputs["Subsurface Weight"].default_value = 0.25
    gbsdf.inputs["Subsurface Scale"].default_value = 0.006
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gbsdf.inputs["Coat Weight"].default_value = 0.22
    gbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.11)
    tongue_obj.data.materials.clear()
    tongue_obj.data.materials.append(gmat)

    # 5. Eyebrow & Eyelash Feathered Alpha-Cutout Hair-Card Shaders (sheen=0.0!)
    def build_hair_card_mat(mat_name: str, png_path: Path, rough: float) -> bpy.types.Material:
        mat, mnt, mbsdf, _ = common_utils._new_material(mat_name)
        img = _load_packed_image(png_path, "sRGB")
        tn = mnt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.extension = "CLIP"
        tn.location = (-360, 120)
        mnt.links.new(tn.outputs["Color"], mbsdf.inputs["Base Color"])
        mnt.links.new(tn.outputs["Alpha"], mbsdf.inputs["Alpha"])
        mbsdf.inputs["Roughness"].default_value = _clamp_r(rough)
        mbsdf.inputs["Specular IOR Level"].default_value = 0.30
        mbsdf.inputs["Sheen Weight"].default_value = 0.0
        mbsdf.inputs["Coat Weight"].default_value = 0.0
        mbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.28)
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        return mat

    brows_obj.data.materials.clear()
    brows_obj.data.materials.append(build_hair_card_mat("Mat_Marcus_Eyebrows", Path(tex_info["eyebrow"]), 0.58))
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(build_hair_card_mat("Mat_Marcus_Eyelashes", Path(tex_info["eyelash"]), 0.54))


def main() -> None:
    bp = common_utils.load_blueprint(BLUEPRINT_PATH)
    face_hex = bp["materials"]["face_skin"]["srgb_hex"]

    scene = common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection("PART_HEAD_FACE_NECK")

    objs = _load_part_objects(col)
    head_obj = objs["Marcus_BaseBody"]
    eyes_obj = objs["Marcus_Eyes"]
    teeth_obj = objs["Marcus_Teeth"]
    tongue_obj = objs["Marcus_Tongue"]

    # 1. Extract head+neck+collar & cap bottom cleanly
    head_obj, n_caps = _extract_head_neck_collar(head_obj)

    # 2. Mathematically refine facial likeness symmetrically (X=0.000)
    landmarks = _refine_facial_anatomy(head_obj, eyes_obj)

    # 3. Repack clean non-overlapping head+neck UV layout & rasterize 2K 3D-space UV buffers
    orig_hm08_uvs = _repack_head_neck_uvs(head_obj)
    uv_pos, uv_nrm, uv_hm08, uv_mask = _rasterize_uv_buffers(head_obj, orig_hm08_uvs, size=TEX_SIZE)

    # 4. Generate 2K PBR maps + refined eye + feathered eyebrow/eyelash cards
    tex_info = generate_head_textures.generate_all_head_textures(
        out_dir=TEX_DIR,
        uv_pos=uv_pos,
        uv_nrm=uv_nrm,
        uv_hm08=uv_hm08,
        uv_mask=uv_mask,
        mpfb_skin_path=MPFB_SKIN_PNG,
        mpfb_eye_path=MPFB_EYE_PNG,
        landmarks=landmarks,
        face_skin_hex=face_hex,
    )
    print(f"[head_face_neck] Textures generated: {json.dumps(tex_info)}")

    # 5. Build BVH from sculpted head & conform layered feathered eyebrows and upper lashes
    bvh = common_utils.build_bvh_from_object(head_obj, evaluated=False)
    brows_obj = _build_eyebrows(head_obj, bvh, landmarks, col)
    lashes_obj = _build_eyelashes(head_obj, eyes_obj, col)
    buzz_obj = None  # Integrated +0.65mm buzz micro-volume directly on Marcus_HeadFaceNeck (zero swim-cap step or seam!)

    # 6. Assign upgraded PBR shaders & pack images
    _assign_all_materials(head_obj, buzz_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj, tex_info)

    # 7. Sanitize every mesh without punching non-manifold holes (scale=(1,1,1), zero unused mats)
    mesh_stats = {}
    for o in (head_obj, eyes_obj, teeth_obj, tongue_obj, brows_obj, lashes_obj):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        za_before = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        if za_before > 0:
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
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        za = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
        lv = sum(1 for v in bm.verts if not v.link_edges)
        mg = max((len(f.verts) for f in bm.faces), default=0)
        bm.free()
        info = {
            "object": o.name,
            "verts": len(o.data.vertices),
            "polys": len(o.data.polygons),
            "unused_slots_removed": removed_slots,
            "non_manifold_edges": nm,
            "zero_area_faces": za,
            "loose_verts": lv,
            "max_gon": mg,
        }
        mesh_stats[o.name] = info
        print(f"[head_face_neck] Mesh {o.name}: {info}")

    # Purge orphaned materials/meshes/data
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[head_face_neck] WARN pack_all: {exc}")

    # Double-check all BSDF roughness & coat_roughness >= 0.045
    r_min_m, r_max_m, _r_mean_m = tex_info["roughness_min_max_mean"]
    rough_audit = {}
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                r_in = n.inputs["Roughness"]
                cr_in = n.inputs["Coat Roughness"]
                rough_audit[m.name] = {
                    "roughness": f"LINKED({r_min_m:.4f}..{r_max_m:.4f})" if r_in.is_linked else round(float(r_in.default_value), 4),
                    "coat_roughness": round(float(cr_in.default_value), 4),
                }
                if not r_in.is_linked and r_in.default_value < MIN_ROUGHNESS:
                    raise RuntimeError(f"Roughness violation on {m.name}: {r_in.default_value}")
                if cr_in.default_value < MIN_ROUGHNESS:
                    raise RuntimeError(f"Coat Roughness violation on {m.name}: {cr_in.default_value}")

    # Compute overall bounds
    all_pts = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    meta = {
        "part": "01_head_face_neck",
        "collection": "PART_HEAD_FACE_NECK",
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "source_base_body": str(BASE_BLEND),
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "head_bounds_m": {
            "min": [round(min(p[i] for p in all_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in all_pts), 5) for i in range(3)],
        },
        "landmarks_m": landmarks,
        "comtac_earcup_clearance_note": {
            "ear_L_z_range_m": [landmarks["ear_L_min"][2], landmarks["ear_L_max"][2]],
            "ear_L_max_x_m": landmarks["ear_L_max"][0],
            "target_zone_z_m": [1.67, 1.74],
        },
        "helmet_crown_clearance_m": {
            "bare_skull_crown_z": 1.850,
            "integrated_buzz_crown_z": landmarks["crown"][2],
            "target_helmet_crown_z": 1.890,
        },
        "collar_boundary_caps": n_caps,
        "meshes": mesh_stats,
        "textures": tex_info,
        "roughness_audit": rough_audit,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[head_face_neck] SAVED {OUT_BLEND} and {OUT_META}")


if __name__ == "__main__":
    main()
