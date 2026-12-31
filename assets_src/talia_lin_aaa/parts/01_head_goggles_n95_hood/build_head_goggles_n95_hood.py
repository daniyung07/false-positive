"""Build Wave 2A PART_HEAD_GOGGLES_N95_HOOD — #04 Dr. Talia 'Doc' Lin (1.68 m bare / 1.70 m hooded).

Produces inside assets_src/talia_lin_aaa/parts/01_head_goggles_n95_hood/:
  - head_goggles_n95_hood.blend  (Collection: PART_HEAD_GOGGLES_N95_HOOD; zero stray objects/lights/cameras)
  - metadata.json                (Crown metrics, hood_neck_bottom_profile, full 5x5 BVH clearance audits,
                                  mesh hygiene stats, material & texture audits)
  - textures/*.png               (All packed inside .blend; OpenGL +Y tangent normals)

Exact Visual Spec:
  1. Talia_HeadFace, Talia_Eyes, Talia_Teeth, Talia_Tongue, Talia_Eyebrows (rows=10, cols=24),
     Talia_Eyelashes, Talia_HairBangs (subtle dark black-brown bangs peeking under hood opening)
  2. Talia_SafetyGlasses_Frame & Talia_SafetyGlasses_Lens (crystal-clear polycarbonate wrap-around
     lab safety glasses w/ brow rim, side shields, soft nose pads & thin temple arms tucked under hood)
  3. Talia_N95_Cup, Talia_N95_NoseClip (brushed aluminum), Talia_N95_Valve (circular 3M Cool Flow
     housing w/ recessed horizontal louvers), Talia_N95_Staples (4 steel staples), Talia_N95_Straps
     (twin thin yellow elastic straps #B1985D running across cheeks into hood)
  4. Talia_TyvekHood (3-panel crinkled off-white DuPont Tyvek hazmat hood, crown ~1.700 m, twin
     parallel vertical crown-to-nape seam ridges, radial gathered elastic face rim, flared neck-base
     collar skirt Z ~ 1.380..1.430 m mating seamlessly onto 02_tyvek_hazmat_suit)

Usage:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/talia_lin_aaa/parts/01_head_goggles_n95_hood/build_head_goggles_n95_hood.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
OUT_BLEND = PART_DIR / "head_goggles_n95_hood.blend"
OUT_META = PART_DIR / "metadata.json"

MPFB_DATA = Path("/home/antigravity/.config/blender/5.3/extensions/.user/user_default/mpfb/data")
MPFB_SKIN_PNG = MPFB_DATA / "skins" / "young_asian_female" / "young_lightskinned_female_diffuse3.png"
MPFB_EYE_PNG = MPFB_DATA / "eyes" / "materials" / "brown_eye.png"

sys.path.insert(0, str(ASSET_DIR / "scripts"))
import common_utils  # noqa: E402

sys.path.insert(0, str(PART_DIR))
import generate_head_textures  # noqa: E402

MIN_ROUGHNESS = 0.045
TEX_SIZE = 2048
SEAM_PHI_NORM = 0.080  # twin parallel vertical hood seam ridges at u = 0.5 +- 0.080 (~+-28.8 deg -> X ~ +-3.8 cm)

# Wrap-around clear safety glasses elliptic surface centered cleanly forward of Talia's eyes & outer temples
GLASS_CY = -0.056
GLASS_RX = 0.0805
GLASS_RY = 0.0755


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


def _cr_eval(xs: Sequence[float], ys: Sequence[float], xq: float) -> float:
    """Monotone-safe PCHIP/Catmull-Rom 1D interpolation over sorted knots (xs, ys)."""
    n = len(xs)
    if xq <= xs[0]:
        return float(ys[0])
    if xq >= xs[-1]:
        return float(ys[-1])
    # Locate segment
    i = 0
    for k in range(n - 1):
        if xs[k] <= xq <= xs[k + 1]:
            i = k
            break
    h = max(1e-8, xs[i + 1] - xs[i])
    t = (xq - xs[i]) / h

    def slope(idx: int) -> float:
        if idx == 0:
            return (ys[1] - ys[0]) / max(1e-8, xs[1] - xs[0])
        if idx == n - 1:
            return (ys[-1] - ys[-2]) / max(1e-8, xs[-1] - xs[-2])
        m0 = (ys[idx] - ys[idx - 1]) / max(1e-8, xs[idx] - xs[idx - 1])
        m1 = (ys[idx + 1] - ys[idx]) / max(1e-8, xs[idx + 1] - xs[idx])
        if m0 * m1 <= 0.0:
            return 0.0
        return 2.0 * m0 * m1 / (m0 + m1)

    m_i = slope(i)
    m_ip1 = slope(i + 1)
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * ys[i]
        + (t3 - 2.0 * t2 + t) * h * m_i
        + (-2.0 * t3 + 3.0 * t2) * ys[i + 1]
        + (t3 - t2) * h * m_ip1
    )


def _load_packed_image(path: Path, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


# ---------------------------------------------------------------------------
# 1. Load 00_base_body Objects & Extract Clean Head+Neck Bust (Z >= 1.385 m)
# ---------------------------------------------------------------------------

def _load_base_objects(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    wanted = ("Talia_BaseBody", "Talia_Eyes", "Talia_Teeth", "Talia_Tongue")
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


def _extract_head_face_bust(body_obj: bpy.types.Object) -> Tuple[bpy.types.Object, int]:
    """Extract head, ears & neck (Z >= 1.390 m) with clean lateral trap trims & watertight bottom cap."""
    body_obj.name = "Talia_HeadFace"
    body_obj.data.name = "Talia_HeadFace_Mesh"

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Planar cut at Z=1.390 m + symmetric angled trapezius/clavicle cuts so neck sits cleanly INSIDE Tyvek hood skirt (0 poke!)
    for plane_co, plane_no in (
        (Vector((0.0, 0.0, 1.390)), Vector((0.0, 0.0, -1.0))),
        (Vector((0.068, 0.0, 1.408)), Vector((0.94, 0.0, -0.34)).normalized()),
        (Vector((-0.068, 0.0, 1.408)), Vector((-0.94, 0.0, -0.34)).normalized()),
        (Vector((0.0, 0.066, 1.398)), Vector((0.0, 0.94, -0.34)).normalized()),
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

    # Watertight manifold bottom cap (inset ring + center pole -> max_gon <= 4, 0 non-manifold edges)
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
        inset_ring = [bm.verts.new(v.co.lerp(centroid, 0.16) + Vector((0.0, 0.0, 0.001))) for v in ring]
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

    # Assign clean weights to newly created bottom cap verts
    vg_neck = body_obj.vertex_groups.get("mixamorig:Neck") or body_obj.vertex_groups.new(name="mixamorig:Neck")
    unweighted = [v.index for v in body_obj.data.vertices if not any(g.weight > 1e-5 for g in v.groups)]
    if unweighted:
        vg_neck.add(unweighted, 1.0, "REPLACE")

    print(f"[talia_head] Extracted Talia_HeadFace: verts={len(body_obj.data.vertices)} polys={len(body_obj.data.polygons)} caps={cap_count}")
    return body_obj, cap_count


# ---------------------------------------------------------------------------
# 2. Symmetric East Asian Female Upper-Face & Epicanthic Eye Refinement
# ---------------------------------------------------------------------------

def _refine_east_asian_face(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object) -> Dict[str, List[float] | float]:
    """Subtle symmetric East Asian female upper-face & eye-fold sculpt keeping bare_crown_z=1.68000 m."""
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
        lid_protect = _smoothstep(cornea_r + 0.0018, cornea_r + 0.0075, d_eye) if y < ec_y - 0.004 and 1.548 < z < 1.584 else 1.0

        # 1. Soft feminine East Asian supraorbital brow plane (smooth, zero heavy overhanging brow ridge)
        brow_w = _gauss3(ax, y, z, 0.030, -0.106, 1.586, 0.030, 0.022, 0.010) * _smoothstep(-0.084, -0.102, y)
        dy -= 0.0007 * brow_w

        # 2. Refined calm East Asian almond eyes & subtle epicanthic inner fold (matching refs/front.jpg!)
        ulid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.011, ec_z + 0.0052, 0.014, 0.011, 0.0048) * _smoothstep(-0.095, -0.103, y)
        dz -= 0.0009 * ulid_w
        dy -= 0.0006 * ulid_w
        # Subtle epicanthic medial upper fold draping softly over medial canthus
        epi_w = _gauss3(ax, y, z, ec_x - 0.0135, ec_y - 0.011, ec_z + 0.0028, 0.0062, 0.0085, 0.0042) * _smoothstep(-0.096, -0.104, y)
        dy -= 0.0009 * epi_w
        dz -= 0.0006 * epi_w
        # Gentle almond upward outer canthus lift & calm lower lid contour
        llid_w = _gauss3(ax, y, z, ec_x, ec_y - 0.011, ec_z - 0.0058, 0.013, 0.010, 0.0042) * _smoothstep(-0.095, -0.103, y)
        dz += 0.0005 * llid_w
        canthus_w = _gauss3(ax, y, z, ec_x + 0.0135, ec_y - 0.007, ec_z + 0.0008, 0.0075, 0.0095, 0.0052) * _smoothstep(-0.086, -0.096, y)
        dz += 0.0009 * canthus_w

        # 3. Soft high East Asian cheekbones & slender nasal bridge (matches front & three_quarter)
        zyg_w = _gauss3(ax, y, z, 0.047, -0.078, 1.548, 0.018, 0.022, 0.012) * _smoothstep(-0.046, -0.072, y) * lid_protect
        dx += 0.0014 * zyg_w * sx
        dy -= 0.0012 * zyg_w
        bridge_w = _gauss3(ax, y, z, 0.000, -0.111, 1.564, 0.0085, 0.016, 0.014) * _smoothstep(-0.095, -0.108, y)
        dy -= 0.0008 * bridge_w

        if ax < 1e-5:
            dx = 0.0
        v.co = mwi @ Vector((x + dx, y + dy, z + dz))

    # Post-sculpt safety guard: zero anterior eyelid verts may pierce outer cornea shell
    pushed = 0
    for v in mesh.vertices:
        p = mw @ v.co
        if p.y < ec_y - 0.005 and 1.552 < p.z < 1.580 and 0.015 < abs(p.x) < 0.048:
            ec = Vector((ec_x if p.x >= 0 else -ec_x, ec_y, ec_z))
            dv = p - ec
            min_r = 0.0124
            if 1e-5 < dv.length < min_r:
                v.co = mwi @ (ec + dv.normalized() * min_r)
                pushed += 1
    mesh.update()

    vs = [mw @ v.co for v in mesh.vertices]

    def fmin_y(pred):
        c = [p for p in vs if pred(p)]
        return min(c, key=lambda p: p.y) if c else Vector((0, 0, 0))

    nose_bridge = fmin_y(lambda p: 1.560 < p.z < 1.578 and abs(p.x) < 0.006)
    nose_tip = fmin_y(lambda p: 1.522 < p.z < 1.545 and abs(p.x) < 0.008)
    subnasale = fmin_y(lambda p: 1.512 < p.z < 1.524 and abs(p.x) < 0.006)
    mouth_mid = fmin_y(lambda p: 1.498 < p.z < 1.508 and abs(p.x) < 0.006)
    chin_front = fmin_y(lambda p: 1.472 < p.z < 1.492 and abs(p.x) < 0.008)
    chin_bottom = min([p for p in vs if 1.442 < p.z < 1.472 and p.y < -0.055 and abs(p.x) < 0.008], key=lambda p: p.z)
    brow_l = fmin_y(lambda p: 1.578 < p.z < 1.594 and 0.020 < p.x < 0.040)
    glabella = fmin_y(lambda p: 1.578 < p.z < 1.594 and abs(p.x) < 0.006)
    crown = max(vs, key=lambda p: p.z)
    ear_pts = [p for p in vs if p.x > 0.072 and 1.514 < p.z < 1.598 and -0.045 < p.y < 0.020]
    back_skull = max([p for p in vs if p.z > 1.53], key=lambda p: p.y)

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
        "ear_L_min": [round(min(p[i] for p in ear_pts), 5) for i in range(3)],
        "ear_L_max": [round(max(p[i] for p in ear_pts), 5) for i in range(3)],
        "back_skull_max_y": [round(c, 5) for c in back_skull],
    }
    print(f"[talia_head] East Asian sculpt done (cornea_nudges={pushed}, bare_crown_z={lm['crown_bare'][2]:.5f})")
    return lm


# ---------------------------------------------------------------------------
# 3. UV Repacking, 3D Rasterizer & Exterior Head BVH
# ---------------------------------------------------------------------------

def _repack_head_uvs(head_obj: bpy.types.Object) -> np.ndarray:
    """Aspect-preserving repack of hm08 head & neck UV islands into [0.02, 0.98] for 2K texel density."""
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
    orig_hm08_uvs: np.ndarray,
    size: int = TEX_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _build_exterior_head_bvh(head_obj: bpy.types.Object, orig_hm08_uvs: np.ndarray) -> BVHTree:
    """Build world-space BVH strictly over exterior skin polygons (excluding recessed internal mouth/eye bags)."""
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
        if (u_m > 0.68 and v_m < 0.185 and c.y < -0.025) or (u_m < 0.22 and v_m < 0.56 and c.y < -0.035):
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


# ---------------------------------------------------------------------------
# 4. Closed-Manifold Hair Cards: Eyebrows, Eyelashes & Subtle Forehead Bangs
# ---------------------------------------------------------------------------

def _make_closed_card_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    grid_pts: List[List[Vector]],
    grid_nrms: List[List[Vector]],
    thickness: float = 0.00014,
    rim_uv: Tuple[float, float] = (0.001, 0.001),
    front_only_uv: bool = True,
    mat_idx: int = 0,
) -> None:
    """Append a closed manifold micro-thin curved hair card strip (0 non-manifold edges, transparent walls)."""
    rows = len(grid_pts)
    cols = len(grid_pts[0])
    f_verts = [[bm.verts.new(grid_pts[r][c] + grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]
    b_verts = [[bm.verts.new(grid_pts[r][c] - grid_nrms[r][c] * (thickness * 0.5)) for c in range(cols)] for r in range(rows)]

    def set_face(face, uvs):
        face.material_index = mat_idx
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for r in range(rows - 1):
        v0, v1 = r / float(rows - 1), (r + 1) / float(rows - 1)
        for c in range(cols - 1):
            u0, u1 = c / float(cols - 1), (c + 1) / float(cols - 1)
            ff = bm.faces.new((f_verts[r][c], f_verts[r][c + 1], f_verts[r + 1][c + 1], f_verts[r + 1][c]))
            set_face(ff, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            fb = bm.faces.new((b_verts[r][c], b_verts[r + 1][c], b_verts[r + 1][c + 1], b_verts[r][c + 1]))
            if front_only_uv:
                set_face(fb, [rim_uv] * 4)
            else:
                set_face(fb, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    for c in range(cols - 1):
        set_face(bm.faces.new((f_verts[0][c], b_verts[0][c], b_verts[0][c + 1], f_verts[0][c + 1])), [rim_uv] * 4)
        set_face(bm.faces.new((f_verts[rows - 1][c], f_verts[rows - 1][c + 1], b_verts[rows - 1][c + 1], b_verts[rows - 1][c])), [rim_uv] * 4)
    for r in range(rows - 1):
        set_face(bm.faces.new((f_verts[r][0], f_verts[r + 1][0], b_verts[r + 1][0], b_verts[r][0])), [rim_uv] * 4)
        set_face(bm.faces.new((f_verts[r][cols - 1], b_verts[r][cols - 1], b_verts[r + 1][cols - 1], f_verts[r + 1][cols - 1])), [rim_uv] * 4)


def _build_eyebrows(ext_bvh: BVHTree, lm: dict, col: bpy.types.Collection) -> bpy.types.Object:
    """Build skin-hugging feathered dark East Asian female eyebrows (rows=10, cols=24 per spec)."""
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
                ax = 0.0105 + tu * 0.0445
                z_c = (
                    (eye_l.z + 0.0178)
                    + 0.0034 * math.sin(min(1.0, tu * 1.08) * math.pi * 0.85)
                    - 0.0004 * (1.0 - _smoothstep(0.0, 0.18, tu))
                    - 0.0034 * max(0.0, tu - 0.64) ** 1.18 * 1.85
                )
                taper_in = 0.88 + 0.18 * _smoothstep(0.0, 0.18, tu)
                taper_out = 1.0 - 0.50 * _smoothstep(0.46, 1.0, tu) ** 1.15
                lh = 0.0130 * taper_in * taper_out
                z = z_c + tv * lh
                origin = Vector((side * ax, -0.220, z))
                hit_loc, hit_nrm, _idx, _dist = ext_bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.16)
                if hit_loc is None or hit_nrm is None:
                    hit_loc, hit_nrm, _idx, _dist = ext_bvh.find_nearest(Vector((side * ax, -0.150, z)))
                if hit_loc is None or hit_nrm is None:
                    hit_loc = Vector((side * ax, brow_l.y, z))
                    hit_nrm = Vector((0.0, -1.0, 0.15)).normalized()
                hn = hit_nrm.normalized()
                splay = max(0.0, tv + 0.5) * 0.00005
                row_p.append(hit_loc + hn * (off_n + splay))
                row_n.append(hn)
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=thickness, front_only_uv=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_Eyebrows_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Talia_Eyebrows", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_eyelashes(head_obj: bpy.types.Object, eyes_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    """Build delicate dark upper lash-line hair cards nestled cleanly behind clear safety glasses."""
    evs = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    l_eye = [v for v in evs if v.x > 0]
    ec_l = Vector((
        0.5 * (min(v.x for v in l_eye) + max(v.x for v in l_eye)),
        0.5 * (min(v.y for v in l_eye) + max(v.y for v in l_eye)),
        0.5 * (min(v.z for v in l_eye) + max(v.z for v in l_eye)),
    ))
    cornea_r = 0.0150
    hvs = [head_obj.matrix_world @ v.co for v in head_obj.data.vertices]
    cand = [
        p for p in hvs
        if 0.016 < p.x < 0.047 and p.y < ec_l.y - 0.004 and ec_l.z + 0.001 < p.z < ec_l.z + 0.010
        and abs((p - ec_l).length - cornea_r) < 0.0045
    ]
    cols = 9
    xs_bin = np.linspace(0.0175, 0.0455, cols)
    rim_pts_l = []
    for xb in xs_bin:
        near = [p for p in cand if abs(p.x - xb) < 0.0028]
        if near:
            best = min(near, key=lambda p: p.z)
            if not rim_pts_l or (best - rim_pts_l[-1]).length > 0.0014:
                rim_pts_l.append(best)
    if len(rim_pts_l) < 5:
        rim_pts_l = []
        for i in range(cols):
            u = i / float(cols - 1)
            ang = (u - 0.5) * 1.36
            x = ec_l.x + math.sin(ang) * 0.0135
            z = ec_l.z + 0.0046 * math.cos(ang * 1.05) + 0.0010
            y = ec_l.y - math.sqrt(max(1e-5, cornea_r * cornea_r - (x - ec_l.x) ** 2 - (z - ec_l.z) ** 2)) - 0.0008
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
                lash_dir = (Vector((side * 0.22 * tu, -0.92, 0.24)) + rad * 0.12).normalized()
                lash_len = 0.0034 * (0.72 + 0.34 * math.sin(tu * math.pi))
                row_p.append(base + rad * 0.00035 + lash_dir * (lash_len * tv))
                row_n.append(Vector((0.0, -0.35, 0.94)).normalized())
            g_pts.append(row_p)
            g_nrms.append(row_n)
        _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00026, front_only_uv=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_Eyelashes_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Talia_Eyelashes", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=70.0, weighted_normal=False)
    return obj


def _build_hair_bangs(ext_bvh: BVHTree, col: bpy.types.Collection) -> bpy.types.Object:
    """Build sleek delicate dark black-brown hair arches flush against the inside of the upper-lateral Tyvek hood rim.

    Matches refs/front.jpg & three_quarter.jpg 1:1: roots extend deep (+24 mm) underneath the white hood rim
    (ZERO bare skin gap between hood rim & hair!) while ONLY a delicate 7-10 mm curved dark hairline fringe
    peeks gracefully along the upper-left and upper-right corners of the forehead (cleanly ABOVE eyebrows!).
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Orthographic (+Y) raycast onto forehead skin so (ax, z) maps 1:1 to exact hood rim front silhouette!
    # Spec: (a_start, a_end, tuck_out_m, peek_in_m, lift_m)
    arch_specs = [
        (0.08, 0.48, 0.024, 0.0155, 0.0008),  # main sleek dark hairline arch tucked deep inside hood rim
        (0.11, 0.45, 0.018, 0.0175, 0.0013),  # delicate wispy secondary fringe peeking gracefully along corners
    ]

    rows, cols = 8, 24
    for side in (1.0, -1.0):
        for (a0, a1, tuck_out, peek_in, lift) in arch_specs:
            a_shift = 0.010 if side > 0 else -0.006
            g_pts, g_nrms = [], []
            for r in range(rows):
                tv = r / float(rows - 1)  # 0=deep root tucked inside hood, 1=delicate wispy forehead tip
                row_p, row_n = [], []
                for c in range(cols):
                    tu = c / float(cols - 1)
                    a_q = max(0.04, min(0.52, (a0 + a_shift) + tu * (a1 - a0)))
                    p_rim = _hood_base_surface_pt(a_q * math.pi, 0.0)
                    oval_c = Vector((0.0, 0.0, 1.552))
                    rad_xz = Vector((p_rim.x - oval_c.x, 0.0, p_rim.z - oval_c.z))
                    if rad_xz.length < 1e-5:
                        rad_xz = Vector((0.0, 0.0, 1.0))
                    rad_xz.normalize()
                    # Fullest peek along upper-lateral corner (tu~0.42), smoothly tapering to 0 at top center part!
                    w_env = math.sin(max(0.06, min(0.96, tu)) * math.pi) ** 0.65
                    # Start tucked deep (+tuck_out) ABOVE/OUTSIDE hood rim, sweep gently inward by peek_in*w_env
                    radial_off = tuck_out - tv * (tuck_out + peek_in * w_env)
                    ax = max(0.008, p_rim.x + rad_xz.x * radial_off)
                    z = p_rim.z + rad_xz.z * radial_off
                    # Hard brow floor: never drop down into eyebrow zone over medial brow!
                    if ax < 0.048:
                        z = max(z, 1.599 - 0.006 * (ax / 0.048))

                    # Cast straight along +Y onto forehead/temple (no perspective shrinkage!) with fallback to nearest
                    origin = Vector((side * ax, -0.220, z))
                    loc, nrm, _i, _d = ext_bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.22)
                    if loc is None or nrm is None or loc.y > -0.045:
                        loc, nrm, _i, _d = ext_bvh.find_nearest(Vector((side * ax, p_rim.y, z)))
                    hn = nrm.normalized() if nrm is not None else Vector((side * 0.3, -0.9, 0.2)).normalized()
                    if hn.y > 0.2:
                        hn = -hn
                    pt = (loc if loc is not None else Vector((side * ax, p_rim.y + 0.005, z))) + hn * lift
                    row_p.append(pt)
                    row_n.append(hn)
                g_pts.append(row_p)
                g_nrms.append(row_n)
            _make_closed_card_strip(bm, uv_layer, g_pts, g_nrms, thickness=0.00014, front_only_uv=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_HairBangs_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Talia_HairBangs", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=65.0, weighted_normal=False)
    print(f"[talia_head] Built Talia_HairBangs: verts={len(mesh.vertices)} polys={len(mesh.polygons)}")
    return obj


# ---------------------------------------------------------------------------
# 5. Molded White 3M Valved N95 Respirator + Aluminum Clip + Staples + Yellow Straps
# ---------------------------------------------------------------------------

def _n95_rim_xz(alpha: float) -> Tuple[float, float]:
    """Perimeter contour of molded 3M N95 cup in (X, Z) projection.

    alpha = 0 at top nasal peak, +pi/2 at Left (+X) cheek, pi at bottom chin, -pi/2 at Right (-X) cheek.
    Matches refs/front.jpg, three_quarter.jpg & left_profile.jpg iconic rounded heart/teardrop N95 contour!
    """
    a = abs(math.atan2(math.sin(alpha), math.cos(alpha)))  # [0..pi]
    sx = 1.0 if math.sin(alpha) >= 0.0 else -1.0
    # Smooth PCHIP contour calibrated directly to Talia's face landmarks:
    # nose_bridge Z=1.565, nose_tip Z=1.527, mouth Z=1.503, chin_bottom Z=1.4527
    ks = [0.00, 0.28, 0.62, 1.05, 1.48, 1.95, 2.42, 2.82, math.pi]
    # X half-widths: crisp nasal arch -> subtle cheek fullness -> gentle taper into chin
    xs = [0.000, 0.0155, 0.0365, 0.0525, 0.0558, 0.0510, 0.0375, 0.0185, 0.000]
    # Z heights: peak 1.554 on upper nose -> dips cleanly below eyes -> hugs bottom of chin at 1.4485
    zs = [1.5545, 1.5475, 1.5345, 1.5210, 1.4995, 1.4765, 1.4590, 1.4505, 1.4480]
    return sx * _cr_eval(ks, xs, a), _cr_eval(ks, zs, a)


def _n95_surface_pt_and_normal(
    alpha: float,
    vr: float,
    ext_bvh: BVHTree,
    rim_y_cache: Dict[int, float] | None = None,
) -> Tuple[Vector, Vector]:
    """Evaluate smooth 3D inner-surface point & outward normal on molded 3M N95 cup for (alpha, vr in [0..1])."""
    rx, rz = _n95_rim_xz(alpha)
    # Cup apex center in XZ (shifted slightly lower toward mouth/nose-tip for classic 3M dome profile)
    cx, cz = 0.0, 1.5035
    x = cx + vr * (rx - cx)
    z = cz + vr * (rz - cz)

    # Query underlying face surface Y at (x, z)
    origin = Vector((x, -0.240, z))
    loc, nrm, _i, _d = ext_bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)), 0.22)
    if loc is None or loc.y > -0.055:
        # Under-chin wrap fallback where horizontal ray misses below chin_bottom (1.4527)
        loc_n, nrm_n, _i, _d = ext_bvh.find_nearest(Vector((x, -0.105, z)))
        y_face = (loc_n.y if loc_n is not None else -0.088)
    else:
        y_face = loc.y

    # Rim resting Y along the face contour (+2.2 mm clear of skin)
    # Blend rim Y smoothly from upper nasal bridge (-0.114) across cheeks (-0.095) down to under-chin (-0.090)
    a_abs = abs(math.atan2(math.sin(alpha), math.cos(alpha)))
    y_rim_guide = _cr_eval(
        [0.00, 0.55, 1.15, 1.65, 2.25, math.pi],
        [-0.1165, -0.1085, -0.1015, -0.0950, -0.0935, -0.0905],
        a_abs,
    )
    # Ensure rim stays >= +2.2 mm forward of actual face skin
    y_rim = min(y_rim_guide, y_face - 0.0024)

    # Dome forward projection (left_profile.jpg: smooth rounded dome projecting to Y ≈ -0.1515 m at vr=0!)
    # Slight nasal peak lift near alpha=0 so upper nose bridge forms crisp 3M contour without flattening
    y_apex = -0.1508
    # Smooth ellipsoidal-cosine dome profile with crisp flat thermo-bonded perimeter flange (vr > 0.88)
    dome_t = max(0.0, 1.0 - (vr / 0.90) ** 1.85) if vr < 0.90 else 0.0
    dome_pow = dome_t ** 0.72
    y_dome = y_rim * (1.0 - dome_pow) + y_apex * dome_pow

    # Subtle molded 3M horizontal stiffening ribs across mid-lower dome (visible in left_profile.jpg!)
    rib_bump = (
        0.0007 * math.exp(-((vr - 0.44) / 0.055) ** 2)
        + 0.0006 * math.exp(-((vr - 0.68) / 0.050) ** 2)
    ) * (0.45 + 0.55 * _smoothstep(0.55, 1.35, a_abs))
    y_inner = y_dome - rib_bump

    # Hard clearance against underlying face surface (inner wall >= +2.0 mm outside skin EVERYWHERE!)
    p_cand = Vector((x, y_inner, z))
    loc_c, nrm_c, _ic, _dc = ext_bvh.find_nearest(p_cand)
    if loc_c is not None and nrm_c is not None:
        nc = nrm_c.normalized()
        sd = (p_cand - loc_c).dot(nc)
        req = 0.0021
        if sd < req:
            # Push cleanly forward/outward along blended normal
            push_dir = (Vector((x * 3.5, -1.0, (z - 1.503) * 2.5)).normalized() * 0.55 + nc * 0.45).normalized()
            p_cand = p_cand + push_dir * (req - sd + 0.0004)

    # Approximate outward dome normal (pointing away from internal center (0, -0.072, 1.503))
    out_n = (p_cand - Vector((0.0, -0.072, 1.503))).normalized()
    return p_cand, out_n


def _build_n95_cup(ext_bvh: BVHTree, col: bpy.types.Collection) -> Tuple[bpy.types.Object, List[List[Vector]], List[List[Vector]]]:
    """Build watertight double-walled molded white 3M N95 cup shell (0 non-manifold edges, >= +1.8 mm face clearance)."""
    n_az = 64
    n_rad = 22
    r_min = 0.06  # small clean center cap behind exhalation valve (zero pinched pole!)

    in_grid: List[List[Vector]] = []
    out_grid: List[List[Vector]] = []
    nrm_grid: List[List[Vector]] = []

    for ir in range(n_rad):
        vr = r_min + (1.0 - r_min) * (ir / float(n_rad - 1))
        row_in, row_out, row_n = [], [], []
        for ia in range(n_az):
            alpha = -math.pi + 2.0 * math.pi * (ia / float(n_az))
            p_in, n_out = _n95_surface_pt_and_normal(alpha, vr, ext_bvh)
            row_in.append(p_in)
            row_n.append(n_out)
        in_grid.append(row_in)
        nrm_grid.append(row_n)

    # Light Laplacian smooth on inner grid (3 passes, keeping rim smooth & re-clamping BVH clearance!)
    for _ in range(3):
        new_in = [[p.copy() for p in row] for row in in_grid]
        for ir in range(1, n_rad - 1):
            for ia in range(n_az):
                p_avg = 0.25 * (
                    in_grid[ir - 1][ia]
                    + in_grid[ir + 1][ia]
                    + in_grid[ir][(ia - 1) % n_az]
                    + in_grid[ir][(ia + 1) % n_az]
                )
                new_in[ir][ia] = in_grid[ir][ia].lerp(p_avg, 0.45)
        # Smooth rim ring tangentially along azimuth
        for ia in range(n_az):
            p_avg = 0.5 * (in_grid[n_rad - 1][(ia - 1) % n_az] + in_grid[n_rad - 1][(ia + 1) % n_az])
            new_in[n_rad - 1][ia] = in_grid[n_rad - 1][ia].lerp(p_avg, 0.35)
        in_grid = new_in

    # Re-enforce strict >= +2.0 mm clearance after smoothing & compute exact outward surface normals + outer wall
    for ir in range(n_rad):
        vr = r_min + (1.0 - r_min) * (ir / float(n_rad - 1))
        for ia in range(n_az):
            p = in_grid[ir][ia]
            loc, nrm, _i, _d = ext_bvh.find_nearest(p)
            if loc is not None and nrm is not None:
                nc = nrm.normalized()
                sd = (p - loc).dot(nc)
                if sd < 0.0020:
                    in_grid[ir][ia] = p + nc * (0.0022 - sd)

    # Compute exact finite-difference surface normals & thickened outer shell (~2.3 mm cup, 1.8 mm crimped rim)
    for ir in range(n_rad):
        vr = r_min + (1.0 - r_min) * (ir / float(n_rad - 1))
        row_out = []
        for ia in range(n_az):
            p = in_grid[ir][ia]
            dp_a = in_grid[ir][(ia + 1) % n_az] - in_grid[ir][(ia - 1) % n_az]
            if ir == 0:
                dp_r = in_grid[1][ia] - in_grid[0][ia]
            elif ir == n_rad - 1:
                dp_r = in_grid[n_rad - 1][ia] - in_grid[n_rad - 2][ia]
            else:
                dp_r = in_grid[ir + 1][ia] - in_grid[ir - 1][ia]
            n_surf = dp_a.cross(dp_r)
            if n_surf.length < 1e-8:
                n_surf = (p - Vector((0.0, -0.072, 1.503)))
            n_surf.normalize()
            if n_surf.dot(p - Vector((0.0, -0.072, 1.503))) < 0:
                n_surf = -n_surf
            nrm_grid[ir][ia] = n_surf
            thick = 0.0023 - 0.0006 * _smoothstep(0.84, 0.98, vr)
            row_out.append(p + n_surf * thick)
        out_grid.append(row_out)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    vo = [[bm.verts.new(out_grid[ir][ia]) for ia in range(n_az)] for ir in range(n_rad)]
    vi = [[bm.verts.new(in_grid[ir][ia]) for ia in range(n_az)] for ir in range(n_rad)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for ir in range(n_rad - 1):
        v0 = r_min + (1.0 - r_min) * (ir / float(n_rad - 1))
        v1 = r_min + (1.0 - r_min) * ((ir + 1) / float(n_rad - 1))
        for ia in range(n_az):
            na = (ia + 1) % n_az
            u0 = ia / float(n_az)
            u1 = (ia + 1) / float(n_az)
            fo = bm.faces.new((vo[ir][ia], vo[ir][na], vo[ir + 1][na], vo[ir + 1][ia]))
            set_uv(fo, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            fi = bm.faces.new((vi[ir][ia], vi[ir + 1][ia], vi[ir + 1][na], vi[ir][na]))
            set_uv(fi, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    # Cap tiny center opening at ir=0 (hidden inside dome center) cleanly with center pole (tris)
    co = bm.verts.new(sum((out_grid[0][ia] for ia in range(n_az)), Vector()) / float(n_az))
    ci = bm.verts.new(sum((in_grid[0][ia] for ia in range(n_az)), Vector()) / float(n_az))
    for ia in range(n_az):
        na = (ia + 1) % n_az
        u0, u1 = ia / float(n_az), (ia + 1) / float(n_az)
        fco = bm.faces.new((co, vo[0][na], vo[0][ia]))
        set_uv(fco, [(0.5, 0.0), (u1, r_min), (u0, r_min)])
        fci = bm.faces.new((ci, vi[0][ia], vi[0][na]))
        set_uv(fci, [(0.5, 0.0), (u0, r_min), (u1, r_min)])

    # Close outer thermo-bonded perimeter lip (rounded bevel edge using mid-ring)
    mid_ring = []
    for ia in range(n_az):
        p_mid = out_grid[n_rad - 1][ia].lerp(in_grid[n_rad - 1][ia], 0.5)
        rad_dir = (in_grid[n_rad - 1][ia] - in_grid[n_rad - 2][ia]).normalized()
        mid_ring.append(bm.verts.new(p_mid + rad_dir * 0.0007))
    for ia in range(n_az):
        na = (ia + 1) % n_az
        u0, u1 = ia / float(n_az), (ia + 1) / float(n_az)
        f1 = bm.faces.new((vo[n_rad - 1][ia], vo[n_rad - 1][na], mid_ring[na], mid_ring[ia]))
        set_uv(f1, [(u0, 0.99), (u1, 0.99), (u1, 1.0), (u0, 1.0)])
        f2 = bm.faces.new((mid_ring[ia], mid_ring[na], vi[n_rad - 1][na], vi[n_rad - 1][ia]))
        set_uv(f2, [(u0, 1.0), (u1, 1.0), (u1, 0.99), (u0, 0.99)])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_N95_Cup_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Talia_N95_Cup", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=55.0, weighted_normal=False)
    print(f"[talia_head] Built Talia_N95_Cup: verts={len(mesh.vertices)} polys={len(mesh.polygons)}")
    return obj, out_grid, nrm_grid


def _sample_cup_outer(cup_bvh: BVHTree, pt_approx: Vector, default_dir: Vector) -> Tuple[Vector, Vector]:
    """Snap a point cleanly onto the outer surface of Talia_N95_Cup along inward ray."""
    d = default_dir.normalized()
    origin = pt_approx - d * 0.04
    loc, nrm, _i, _dist = cup_bvh.ray_cast(origin, d, 0.12)
    if loc is None or nrm is None:
        loc, nrm, _i, _dist = cup_bvh.find_nearest(pt_approx)
    n = nrm.normalized() if nrm is not None else -d
    if n.dot(-d) < 0:
        n = -n
    return (loc if loc is not None else pt_approx), n


def _add_loft_to_bmesh(
    bm: bmesh.types.BMesh,
    uv_layer,
    rings: List[List[Vector]],
    closed_u: bool = False,
    cap_ends: bool = True,
    mat_idx: int = 0,
    uv_scale: float = 4.0,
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


def _build_n95_nose_clip(cup_bvh: BVHTree, col: bpy.types.Collection) -> bpy.types.Object:
    """Build brushed-aluminum malleable nose-bridge clip crimped cleanly onto upper N95 nasal arch."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_pts = 25
    spine_pts, spine_nrms = [], []
    for k in range(n_pts):
        t = (k / float(n_pts - 1)) * 2.0 - 1.0  # [-1 .. +1]
        alpha = t * 0.56  # wraps ~24 mm down each side of upper nasal peak
        rx, rz = _n95_rim_xz(alpha)
        # Seated cleanly just below the thermo-bonded upper rim (vr ~ 0.85)
        vr = 0.83
        px = rx * vr
        pz = 1.5035 + vr * (rz - 1.5035)
        loc, nrm = _sample_cup_outer(cup_bvh, Vector((px, -0.140, pz)), Vector((-px * 2.0, 1.0, -(pz - 1.503) * 1.5)))
        spine_pts.append(loc + nrm * 0.0005)
        spine_nrms.append(nrm)

    rings = []
    for k in range(n_pts):
        p = spine_pts[k]
        n = spine_nrms[k]
        if k == 0:
            tan = (spine_pts[1] - spine_pts[0]).normalized()
        elif k == n_pts - 1:
            tan = (spine_pts[-1] - spine_pts[-2]).normalized()
        else:
            tan = (spine_pts[k + 1] - spine_pts[k - 1]).normalized()
        side = tan.cross(n).normalized()
        n_orth = side.cross(tan).normalized()
        # Rounded ends taper slightly
        end_f = math.sin(max(0.05, min(0.95, k / float(n_pts - 1))) * math.pi) ** 0.25
        hw = 0.0021 * (0.78 + 0.22 * end_f)
        ht = 0.00065
        prof = _chamfer_rect_profile(hw, ht, ch=0.00022)
        rings.append([p + side * u + n_orth * v for (u, v) in prof])

    _add_loft_to_bmesh(bm, uv_layer, rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=2.0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_N95_NoseClip_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Talia_N95_NoseClip", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=40.0, weighted_normal=False)
    return obj


def _build_n95_valve(cup_bvh: BVHTree, col: bpy.types.Collection) -> Tuple[bpy.types.Object, List[int]]:
    """Build 3M Cool Flow circular/rounded-square exhalation valve housing with recessed horizontal louver vents.

    Slot 0: matte off-white molded valve housing (#D6D6D1); Slot 1: dark recessed vent baffle (#28292B).
    """
    # Center-lower front of N95 dome matching refs/front.jpg, three_quarter.jpg & left_profile.jpg!
    probe = Vector((0.0, -0.155, 1.4815))
    center, n_out = _sample_cup_outer(cup_bvh, probe, Vector((0.0, 1.0, 0.32)))
    # Local orthonormal basis: vz = n_out (protruding forward-down), vx = +X, vy = up along cup
    vx = Vector((1.0, 0.0, 0.0))
    vz = n_out.normalized()
    vy = vz.cross(vx).normalized()
    vx = vy.cross(vz).normalized()

    def to_world(lx: float, ly: float, lz: float) -> Vector:
        return center + vx * lx + vy * ly + vz * lz

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Circular tapered outer mounting collar flange (R=14.4 mm, embedded -2.2 mm into cup -> ZERO gap!)
    n_c = 32
    collar_stations = [
        (-0.0022, 0.0146),
        (0.0005, 0.0144),
        (0.0024, 0.0136),
        (0.0032, 0.0124),
        (0.0032, 0.0108),
        (0.0018, 0.0104),
    ]
    c_rings = []
    for (lz, rad) in collar_stations:
        ring = []
        for i in range(n_c):
            th = 2.0 * math.pi * i / float(n_c)
            ring.append(to_world(math.cos(th) * rad, math.sin(th) * rad, lz))
        c_rings.append(ring)
    _add_loft_to_bmesh(bm, uv_layer, c_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=2.0)

    # 2. Dark recessed internal vent baffle disc (Slot 1, seated inside collar at lz = 0.0020..0.0034)
    b_rings = []
    for (lz, rad) in ((0.0016, 0.0106), (0.0036, 0.0106)):
        b_rings.append([to_world(math.cos(2.0 * math.pi * i / 24.0) * rad, math.sin(2.0 * math.pi * i / 24.0) * rad, lz) for i in range(24)])
    _add_loft_to_bmesh(bm, uv_layer, b_rings, closed_u=False, cap_ends=True, mat_idx=1, uv_scale=1.0)

    # 3. Raised rounded-square/octagonal 3M Cool Flow outer cap housing (matching front.jpg & left_profile.jpg!)
    def rounded_sq_ring(hw: float, hh: float, lz: float, tilt_y: float = 0.0) -> List[Vector]:
        pts = []
        n_s = 28
        for i in range(n_s):
            th = 2.0 * math.pi * i / float(n_s)
            ct, st = math.cos(th), math.sin(th)
            # Superellipse (p=3.2) produces authentic 3M Cool Flow rounded-square valve cap!
            sc = (abs(ct) ** 3.2 + abs(st) ** 3.2) ** (-1.0 / 3.2)
            lx = ct * sc * hw
            ly = st * sc * hh
            pts.append(to_world(lx, ly, lz + ly * tilt_y))
        return pts

    # Upper & main front face housing cap (protruding cleanly +7.8 mm off cup face)
    cap_rings = [
        rounded_sq_ring(0.0112, 0.0106, 0.0022, 0.00),
        rounded_sq_ring(0.0110, 0.0104, 0.0052, 0.04),
        rounded_sq_ring(0.0100, 0.0094, 0.0074, 0.08),
        rounded_sq_ring(0.0086, 0.0080, 0.0080, 0.08),
    ]
    _add_loft_to_bmesh(bm, uv_layer, cap_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=2.0)

    # 4. Recessed horizontal louver vent slots & crisp horizontal louver bars across front-lower valve face!
    # Add dark recessed vent slot pocket + 3 horizontal molded louver blades right on the front cap face
    for lv_y in (-0.0052, -0.0024, 0.0004, 0.0032):
        # Dark recessed vent groove strip (Slot 1)
        slot_rings = []
        for s_x in (-0.0074, 0.0074):
            prof = _chamfer_rect_profile(0.00055, 0.00055, ch=0.00018)
            slot_rings.append([to_world(s_x, lv_y + u, 0.0078 + lv_y * 0.08 + v) for (u, v) in prof])
        _add_loft_to_bmesh(bm, uv_layer, slot_rings, closed_u=False, cap_ends=True, mat_idx=1, uv_scale=1.0)
        # Molded white louver rib just above each dark vent slot (Slot 0)
        rib_rings = []
        for s_x in (-0.0076, 0.0076):
            prof = _chamfer_rect_profile(0.00068, 0.00052, ch=0.00018)
            rib_rings.append([to_world(s_x, lv_y + 0.00125 + u, 0.00825 + lv_y * 0.08 + v) for (u, v) in prof])
        _add_loft_to_bmesh(bm, uv_layer, rib_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=1.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_N95_Valve_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    saved_mi = [p.material_index for p in mesh.polygons]
    obj = bpy.data.objects.new("Talia_N95_Valve", mesh)
    col.objects.link(obj)
    obj.vertex_groups.new(name="mixamorig:Head").add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(obj, angle_deg=38.0, weighted_normal=False)
    return obj, saved_mi


def _build_n95_staples_and_straps(
    cup_bvh: BVHTree,
    ext_bvh: BVHTree,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Build 4 small metallic side staples and twin thin yellow elastic head straps (#B1985D) running cleanly into hood."""
    bm_st = bmesh.new()
    uv_st = bm_st.loops.layers.uv.new("UVMap")
    bm_sp = bmesh.new()
    uv_sp = bm_sp.loops.layers.uv.new("UVMap")

    # Anchor stations on the outer perimeter flange of Talia_N95_Cup (matches front.jpg & left_profile.jpg!)
    # Upper staple: alpha ~ +-1.12 rad (cheekbone, Z ~ 1.519 m)
    # Lower staple: alpha ~ +-2.06 rad (lower cheek/jaw, Z ~ 1.473 m)
    anchor_alphas = (1.12, 2.06)

    for side in (1.0, -1.0):
        for s_idx, a_abs in enumerate(anchor_alphas):
            alpha = side * a_abs
            rx, rz = _n95_rim_xz(alpha)
            vr = 0.92
            px = rx * vr
            pz = 1.5035 + vr * (rz - 1.5035)
            anch, anrm = _sample_cup_outer(cup_bvh, Vector((px, -0.110, pz)), Vector((-side * 0.75, 0.65, 0.0)))

            # 1. Small beveled brushed-steel staple (5.0 mm x 1.6 mm x 1.1 mm) aligned tangentially to rim
            up_d = Vector((0.0, 0.0, 1.0))
            tan_d = anrm.cross(up_d)
            if tan_d.length < 1e-5:
                tan_d = Vector((0.0, 1.0, 0.0))
            tan_d.normalize()
            bin_d = tan_d.cross(anrm).normalized()
            st_rings = []
            for k_s in (-0.0024, 0.0024):
                prof = _chamfer_rect_profile(0.00080, 0.00060, ch=0.00022)
                st_rings.append([anch + anrm * 0.0007 + bin_d * k_s + tan_d * u + anrm * v for (u, v) in prof])
            _add_loft_to_bmesh(bm_st, uv_st, st_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=1.0)

            # 2. Twin thin yellow elastic head straps (#B1985D) exiting cleanly beneath staple across cheek into hood!
            # Upper strap angles diagonally UP-BACK across cheek (matching left_profile.jpg!);
            # Lower strap runs nearly HORIZONTALLY back across lower cheek into hood!
            if s_idx == 0:
                # Upper yellow strap waypoints: staple -> visible cheek run -> tuck inside hood -> OVER top of ear (Z=1.608 > ear 1.597) -> upper occiput
                raw_pts = [
                    anch + anrm * 0.0002,
                    Vector((side * 0.0565, -0.088, 1.525)),
                    Vector((side * 0.0645, -0.072, 1.536)),  # clearly visible yellow elastic crossing cheek!
                    Vector((side * 0.0725, -0.052, 1.552)),  # tucks cleanly INSIDE Tyvek hood cheek rim!
                    Vector((side * 0.0805, -0.025, 1.592)),  # sweeps cleanly upward over anterior ear top!
                    Vector((side * 0.0820,  0.005, 1.609)),  # clears ABOVE top of ear (ear_max_z=1.5968 -> 0 ear clips!)
                    Vector((side * 0.0540,  0.064, 1.610)),  # upper rear occiput inside hood
                    Vector((side * 0.0000,  0.081, 1.608)),  # meets symmetrically at back center
                ]
            else:
                # Lower yellow strap waypoints: lower staple -> snug along lower jawline -> cleanly INSIDE hood lower rim -> wrap nape
                raw_pts = [
                    anch + anrm * 0.0002,
                    Vector((side * 0.0485, -0.085, 1.473)),
                    Vector((side * 0.0495, -0.072, 1.471)),  # tucks cleanly INSIDE lower Tyvek hood cheek opening (0 outer poke!)
                    Vector((side * 0.0530, -0.052, 1.469)),  # snugly along jaw inside hood
                    Vector((side * 0.0610, -0.018, 1.466)),  # side of neck inside hood
                    Vector((side * 0.0580,  0.030, 1.465)),  # behind neck inside hood
                    Vector((side * 0.0340,  0.062, 1.465)),
                    Vector((side * 0.0000,  0.070, 1.465)),  # meets symmetrically at nape
                ]

            # Smooth dense 48-pt PCHIP sampling + strict BVH clearance (>= +2.4 mm off cheek/ear/neck skin -> 0 5x5 clips!)
            ts_k = [i / float(len(raw_pts) - 1) for i in range(len(raw_pts))]
            xs_k = [p.x for p in raw_pts]
            ys_k = [p.y for p in raw_pts]
            zs_k = [p.z for p in raw_pts]
            n_sp = 48
            sp_pts = []
            for k in range(n_sp):
                u = k / float(n_sp - 1)
                pt = Vector((_cr_eval(ts_k, xs_k, u), _cr_eval(ts_k, ys_k, u), _cr_eval(ts_k, zs_k, u)))
                if k >= 1:
                    loc, nrm, _i, _d = ext_bvh.find_nearest(pt)
                    if loc is not None and nrm is not None:
                        nn = nrm.normalized()
                        sd = (pt - loc).dot(nn)
                        req = 0.0022 if k < 14 else 0.0030
                        if sd < req:
                            pt = pt + nn * (req - sd + 0.0005)
                sp_pts.append(pt)

            # Build flat braided yellow ribbon loft (4.2 mm wide x 1.00 mm thick) + per-ring vertex clearance guard!
            sp_rings = []
            for k in range(n_sp):
                p = sp_pts[k]
                if k == 0:
                    tan = (sp_pts[1] - sp_pts[0]).normalized()
                elif k == n_sp - 1:
                    tan = (sp_pts[-1] - sp_pts[-2]).normalized()
                else:
                    tan = (sp_pts[k + 1] - sp_pts[k - 1]).normalized()
                n_out = Vector((p.x, p.y - (-0.015), 0.0))
                if n_out.length < 1e-5:
                    n_out = Vector((0.0, 1.0, 0.0))
                n_out.normalize()
                n_orth = (n_out - tan * n_out.dot(tan)).normalized()
                up_rib = tan.cross(n_orth).normalized()
                if up_rib.z < 0:
                    up_rib = -up_rib
                prof = _chamfer_rect_profile(0.0021, 0.00050, ch=0.00016)
                ring = []
                for (u_p, v_p) in prof:
                    rp = p + up_rib * u_p + n_orth * v_p
                    if k >= 1:
                        loc, nrm, _i, _d = ext_bvh.find_nearest(rp)
                        if loc is not None and nrm is not None:
                            nn = nrm.normalized()
                            sd = (rp - loc).dot(nn)
                            if sd < 0.0014:
                                rp = rp + nn * (0.0016 - sd)
                    ring.append(rp)
                if side < 0:
                    ring = list(reversed(ring))
                sp_rings.append(ring)
            _add_loft_to_bmesh(bm_sp, uv_sp, sp_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=8.0)

    bmesh.ops.recalc_face_normals(bm_st, faces=bm_st.faces)
    m_st = bpy.data.meshes.new("Talia_N95_Staples_Mesh")
    bm_st.to_mesh(m_st)
    bm_st.free()
    o_st = bpy.data.objects.new("Talia_N95_Staples", m_st)
    col.objects.link(o_st)
    o_st.vertex_groups.new(name="mixamorig:Head").add(list(range(len(m_st.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(o_st, angle_deg=35.0, weighted_normal=False)

    bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
    m_sp = bpy.data.meshes.new("Talia_N95_Straps_Mesh")
    bm_sp.to_mesh(m_sp)
    bm_sp.free()
    o_sp = bpy.data.objects.new("Talia_N95_Straps", m_sp)
    col.objects.link(o_sp)
    o_sp.vertex_groups.new(name="mixamorig:Head").add(list(range(len(m_sp.vertices))), 1.0, "REPLACE")
    common_utils.apply_smooth_by_angle(o_sp, angle_deg=55.0, weighted_normal=False)
    print(f"[talia_head] Built Talia_N95_Staples ({len(m_st.polygons)}p) & Talia_N95_Straps ({len(m_sp.polygons)}p)")
    return o_st, o_sp


# ---------------------------------------------------------------------------
# 6. Clear Wrap-Around Polycarbonate Lab Safety Glasses (Frame + Lens)
# ---------------------------------------------------------------------------

def _glass_wrap_pt(theta: float, z: float, dr: float = 0.0) -> Tuple[Vector, Vector]:
    """Evaluate smooth elliptic wrap-around polycarbonate safety glasses surface.

    theta = 0 at nasal bridge center (-Y), +theta on Character LEFT (+X), -theta on RIGHT (-X).
    """
    st, ct = math.sin(theta), math.cos(theta)
    # Subtle pantoscopic tilt (top slightly further forward -Y than bottom, realistic lab eyewear!)
    tilt_y = -0.045 * (z - 1.566)
    x = GLASS_RX * st
    y = GLASS_CY - GLASS_RY * ct + tilt_y
    n = Vector((st / GLASS_RX, -ct / GLASS_RY, 0.0)).normalized()
    return Vector((x, y, z)) + n * dr, n


def _glass_top_z(th_abs: float) -> float:
    """Sleek contoured wrap lab safety glass top edge Z (gentle nasal dip, right beneath feathered brows!)."""
    ks = [0.00, 0.16, 0.48, 0.82, 1.06]
    zs = [1.5752, 1.5778, 1.5800, 1.5782, 1.5748]
    return _cr_eval(ks, zs, th_abs)


def _glass_bot_z(th_abs: float) -> float:
    """Wrap safety glass bottom edge Z: arches cleanly OVER N95 nose peak (Z=1.555) and frames cheeks cleanly!"""
    ks = [0.00, 0.14, 0.28, 0.50, 0.80, 1.06]
    zs = [1.5642, 1.5625, 1.5535, 1.5478, 1.5502, 1.5562]
    return _cr_eval(ks, zs, th_abs)


def _enforce_mesh_bvh_clearance(obj: bpy.types.Object, target_bvh: BVHTree, req_m: float, push_scale: float = 1.0) -> int:
    """Push any vertex closer than req_m cleanly outward along target surface normal (guarantees 0 clips!)."""
    mw = obj.matrix_world
    mwi = mw.inverted_safe()
    pushed = 0
    for v in obj.data.vertices:
        wp = mw @ v.co
        loc, nrm, _i, dist = target_bvh.find_nearest(wp)
        if loc is not None and nrm is not None and dist < 0.020:
            nn = nrm.normalized()
            sd = (wp - loc).dot(nn)
            if sd < req_m:
                v.co = mwi @ (wp + nn * ((req_m - sd) * push_scale + 0.0004))
                pushed += 1
    if pushed:
        obj.data.update()
    return pushed


def _build_safety_glasses(
    ext_bvh: BVHTree,
    n95_bvh: BVHTree,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, bpy.types.Object, List[int]]:
    """Build Talia_SafetyGlasses_Lens (crystal-clear curved polycarbonate wrap shield) and Talia_SafetyGlasses_Frame
    (clear brow rim, sleek outer rim accents, side shields, soft nose pads & thin temple arms tucked under hood).
    """
    # --- A. Talia_SafetyGlasses_Lens (continuous curved clear polycarbonate wrap shield) ---
    nu, nv = 58, 16
    th_max = 1.04  # spans |X| up to ~69.4 mm cleanly in front of cheek/temple (zero outer temple clip!)
    dr_out = 0.0008
    dr_in = -0.0005

    def lens_pt(iu: int, iv: int, dr: float) -> Vector:
        u = iu / float(nu - 1)
        v = iv / float(nv - 1)
        th = -th_max + u * (2.0 * th_max)
        ath = abs(th)
        zb = _glass_bot_z(ath)
        zt = _glass_top_z(ath)
        z = zb + v * (zt - zb)
        men = 0.0004 * math.sin(v * math.pi) * (0.5 + 0.5 * math.cos(th * 1.2))
        pt, _n = _glass_wrap_pt(th, z, dr=dr + men)
        return pt

    bm_l = bmesh.new()
    uv_l = bm_l.loops.layers.uv.new("UVMap")
    fg = [[bm_l.verts.new(lens_pt(iu, iv, dr_out)) for iu in range(nu)] for iv in range(nv)]
    bg = [[bm_l.verts.new(lens_pt(iu, iv, dr_in)) for iu in range(nu)] for iv in range(nv)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_l].uv = uv

    for iv in range(nv - 1):
        v0, v1 = iv / float(nv - 1), (iv + 1) / float(nv - 1)
        for iu in range(nu - 1):
            u0, u1 = iu / float(nu - 1), (iu + 1) / float(nu - 1)
            ff = bm_l.faces.new((fg[iv][iu], fg[iv][iu + 1], fg[iv + 1][iu + 1], fg[iv + 1][iu]))
            fb = bm_l.faces.new((bg[iv][iu], bg[iv + 1][iu], bg[iv + 1][iu + 1], bg[iv][iu + 1]))
            set_uv(ff, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            set_uv(fb, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
    for iu in range(nu - 1):
        set_uv(bm_l.faces.new((fg[0][iu], bg[0][iu], bg[0][iu + 1], fg[0][iu + 1])), [(0.5, 0.0)] * 4)
        set_uv(bm_l.faces.new((fg[nv - 1][iu], fg[nv - 1][iu + 1], bg[nv - 1][iu + 1], bg[nv - 1][iu])), [(0.5, 1.0)] * 4)
    for iv in range(nv - 1):
        set_uv(bm_l.faces.new((fg[iv][0], fg[iv + 1][0], bg[iv + 1][0], bg[iv][0])), [(0.0, 0.5)] * 4)
        set_uv(bm_l.faces.new((fg[iv][nu - 1], bg[iv][nu - 1], bg[iv + 1][nu - 1], fg[iv + 1][nu - 1])), [(1.0, 0.5)] * 4)

    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    m_lens = bpy.data.meshes.new("Talia_SafetyGlasses_Lens_Mesh")
    bm_l.to_mesh(m_lens)
    bm_l.free()
    o_lens = bpy.data.objects.new("Talia_SafetyGlasses_Lens", m_lens)
    col.objects.link(o_lens)
    o_lens.vertex_groups.new(name="mixamorig:Head").add(list(range(len(m_lens.vertices))), 1.0, "REPLACE")
    for p in m_lens.polygons:
        p.use_smooth = True
    _enforce_mesh_bvh_clearance(o_lens, ext_bvh, req_m=0.0024)

    # --- B. Talia_SafetyGlasses_Frame (Slot 0: clear polycarbonate brow rim + side shields + temples; Slot 1: soft nose pads) ---
    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")

    # 1. Clear polycarbonate top brow rim guard hugging top edge of wrap lens (catches sharp clear specular edge!)
    brow_rings = []
    n_br = 48
    for k in range(n_br):
        u = k / float(n_br - 1)
        th = -th_max + u * (2.0 * th_max)
        zt = _glass_top_z(abs(th)) + 0.0007
        pt, n_out = _glass_wrap_pt(th, zt, dr=0.0002)
        up = Vector((0.0, 0.0, 1.0))
        prof = _chamfer_rect_profile(0.00105, 0.00135, ch=0.00035)
        brow_rings.append([pt + up * uu + n_out * vv for (uu, vv) in prof])
    _add_loft_to_bmesh(bm_f, uv_f, brow_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=4.0)

    # 1b. Ultra-thin crisp lower clear polycarbonate lens rim bevel (catches clear rim highlight like refs/front.jpg!)
    bot_rings = []
    for k in range(n_br):
        u = k / float(n_br - 1)
        th = -th_max + u * (2.0 * th_max)
        zb = _glass_bot_z(abs(th)) - 0.0003
        pt, n_out = _glass_wrap_pt(th, zb, dr=0.0002)
        up = Vector((0.0, 0.0, 1.0))
        prof = _chamfer_rect_profile(0.00062, 0.00090, ch=0.00024)
        bot_rings.append([pt + up * uu + n_out * vv for (uu, vv) in prof])
    _add_loft_to_bmesh(bm_f, uv_f, bot_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=4.0)

    # 2. Integrated Clear Polycarbonate Side Shields & Thin Side Temple Arms tucking smoothly under Tyvek hood!
    for side in (1.0, -1.0):
        sh_pts = []
        n_sh = 8
        for k in range(n_sh):
            t = k / float(n_sh - 1)
            th = side * (1.02 + t * 0.22)
            p_top, n_s = _glass_wrap_pt(th, 1.5748 - 0.0012 * t, dr=0.0002)
            p_bot, _ = _glass_wrap_pt(th, 1.5562 + 0.0048 * (t ** 1.2), dr=0.0002)
            mid = (p_top + p_bot) * 0.5
            hh = (p_top.z - p_bot.z) * 0.5
            prof = _chamfer_rect_profile(hh, 0.00090, ch=0.00032)
            ring = [mid + Vector((0.0, 0.0, 1.0)) * uu + n_s * vv for (uu, vv) in prof]
            if side < 0:
                ring = list(reversed(ring))
            sh_pts.append(ring)
        _add_loft_to_bmesh(bm_f, uv_f, sh_pts, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=2.0)

        # Thin clear polycarbonate side temple arm extending back under Tyvek hood rim to upper ear root
        # Guaranteed >= +2.0 mm outside temple/ear skin AND strictly inside Tyvek hood inner wall!
        p_hinge, _ = _glass_wrap_pt(side * 1.22, 1.5685, dr=0.0002)
        t_stations = [
            (0.00, abs(p_hinge.x), p_hinge.y, 1.5685, 0.0034, 0.0011),
            (0.18, 0.0775, -0.0680, 1.5692, 0.0029, 0.0010),  # right at hood temple rim entry!
            (0.42, 0.0805, -0.0500, 1.5705, 0.0024, 0.00095), # tucked cleanly inside hood over temple
            (0.68, 0.0835, -0.0300, 1.5720, 0.0022, 0.00095), # cleanly over ear root (clear of skull & ear!)
            (0.88, 0.0850, -0.0140, 1.5720, 0.0020, 0.00090),
            (1.00, 0.0840, -0.0020, 1.5685, 0.0016, 0.00080), # compact clean ear tip inside hood
        ]
        ts_a = [s[0] for s in t_stations]
        xs_a = [s[1] for s in t_stations]
        ys_a = [s[2] for s in t_stations]
        zs_a = [s[3] for s in t_stations]
        hhs_a = [s[4] for s in t_stations]
        hts_a = [s[5] for s in t_stations]

        n_arm = 30
        arm_pts, arm_hhs, arm_hts = [], [], []
        for k in range(n_arm):
            u = k / float(n_arm - 1)
            pt = Vector((side * _cr_eval(ts_a, xs_a, u), _cr_eval(ts_a, ys_a, u), _cr_eval(ts_a, zs_a, u)))
            hh = _cr_eval(ts_a, hhs_a, u)
            ht = _cr_eval(ts_a, hts_a, u)
            if k >= 1:
                loc, nrm, _i, _d = ext_bvh.find_nearest(pt)
                if loc is not None and nrm is not None:
                    nn = nrm.normalized()
                    sd = (pt - loc).dot(nn)
                    req = ht + 0.0024
                    if sd < req:
                        pt = pt + Vector((side * 0.85, nn.y * 0.15, max(0.0, nn.z) * 0.45)).normalized() * (req - sd + 0.0005)
            arm_pts.append(pt)
            arm_hhs.append(hh)
            arm_hts.append(ht)

        arm_rings = []
        for k in range(n_arm):
            p = arm_pts[k]
            tan = (arm_pts[min(n_arm - 1, k + 1)] - arm_pts[max(0, k - 1)]).normalized()
            up = Vector((0.0, 0.0, 1.0))
            up = (up - tan * up.dot(tan)).normalized()
            out_l = tan.cross(up).normalized()
            if out_l.x * side < 0:
                out_l = -out_l
            prof = _chamfer_rect_profile(arm_hhs[k], arm_hts[k], ch=0.00032)
            ring = []
            for (uu, vv) in prof:
                rp = p + up * uu + out_l * vv
                loc, nrm, _i, _d = ext_bvh.find_nearest(rp)
                if loc is not None and nrm is not None:
                    nn = nrm.normalized()
                    sd = (rp - loc).dot(nn)
                    if sd < 0.0018:
                        rp = rp + nn * (0.0020 - sd)
                ring.append(rp)
            if side < 0:
                ring = list(reversed(ring))
            arm_rings.append(ring)
        _add_loft_to_bmesh(bm_f, uv_f, arm_rings, closed_u=False, cap_ends=True, mat_idx=0, uv_scale=4.0)

        # 3. Delicate compact clear silicone nose pads (Slot 1) resting cleanly on nasal bridge ABOVE N95 nose clip!
        pad_rings = []
        n_pad = 10
        for i in range(n_pad):
            t = i / float(n_pad - 1)
            z = 1.5715 - t * 0.0078
            ax = 0.0110 + 0.0018 * t
            y_c = -0.1235 + 0.0038 * math.sin(t * math.pi)
            pc = Vector((side * ax, y_c, z))
            for bvh_chk, req_d in ((ext_bvh, 0.0022), (n95_bvh, 0.0028)):
                loc, nrm, _i, _d = bvh_chk.find_nearest(pc)
                if loc is not None and nrm is not None:
                    nn = nrm.normalized()
                    sd = (pc - loc).dot(nn)
                    if sd < req_d:
                        pc = pc + nn * (req_d - sd + 0.0004)
            wp = 0.00095 + 0.00075 * math.sin(t * math.pi) ** 0.7
            dp = 0.00105 + 0.00065 * math.sin(t * math.pi) ** 0.7
            prof = _chamfer_rect_profile(wp, dp, ch=0.00035)
            ang = side * 0.45
            au = Vector((math.cos(ang), math.sin(ang), 0.0))
            av = Vector((-math.sin(ang), math.cos(ang), 0.0))
            ring = [pc + au * uu + av * vv for (uu, vv) in prof]
            if side < 0:
                ring = list(reversed(ring))
            pad_rings.append(ring)
        _add_loft_to_bmesh(bm_f, uv_f, pad_rings, closed_u=False, cap_ends=True, mat_idx=1, uv_scale=1.5)

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    m_fr = bpy.data.meshes.new("Talia_SafetyGlasses_Frame_Mesh")
    bm_f.to_mesh(m_fr)
    bm_f.free()
    saved_mi = [p.material_index for p in m_fr.polygons]
    o_fr = bpy.data.objects.new("Talia_SafetyGlasses_Frame", m_fr)
    col.objects.link(o_fr)
    o_fr.vertex_groups.new(name="mixamorig:Head").add(list(range(len(m_fr.vertices))), 1.0, "REPLACE")
    _enforce_mesh_bvh_clearance(o_fr, ext_bvh, req_m=0.0018)
    common_utils.apply_smooth_by_angle(o_fr, angle_deg=42.0, weighted_normal=False)
    print(f"[talia_head] Built Talia_SafetyGlasses_Frame ({len(m_fr.polygons)}p) & Lens ({len(m_lens.polygons)}p)")
    return o_fr, o_lens, saved_mi


# ---------------------------------------------------------------------------
# 7. Weathered Crinkled Off-White 3-Panel Tyvek® Hazmat Hood (with Twin Vertical Seams!)
# ---------------------------------------------------------------------------

def _hood_base_surface_pt(phi: float, v: float) -> Vector:
    """Evaluate smooth C2 3-panel Tyvek hood inner-surface coordinates for (phi in [-pi..pi], v in [0..1]).

    Matches ALL 4 refs (front, three_quarter, left_profile, back):
      - Smooth oval elasticated face opening framing forehead bangs, safety glasses & N95 mask snugly (0 under-chin gap!)
      - Generous ear & glasses-temple clearance (+15 mm over ears -> ZERO ear spikes!)
      - Smooth curved forehead-to-crown profile (hooded_crown_z ~ 1.700 m, ZERO boxy forehead ledge!)
      - Parallel twin vertical rear seams at X ~ +-3.8 cm down entire back to neck collar skirt (Z=1.380 m)!
    """
    a = abs(phi) / math.pi  # [0..1]
    sx = 1.0 if phi >= 0.0 else -1.0

    vs_k = [0.00, 0.16, 0.35, 0.54, 0.72, 0.88, 1.00]
    a_knots = [0.00, 0.16, 0.34, 0.52, 0.70, 0.86, 1.00]

    tbl_x = [
        # v=0.00 (graceful oval face opening: forehead -> forehead seam -> temple -> glasses side -> cheek/straps -> chin)
        [0.000, 0.036, 0.065, 0.078, 0.068, 0.044, 0.000],
        # v=0.16 (smooth forehead & cheek swell)
        [0.000, 0.040, 0.082, 0.098, 0.087, 0.056, 0.000],
        # v=0.35 (crown & generous smooth parietal/ear loft X=0.112 -> ZERO ear/temple BVH spikes!)
        [0.000, 0.041, 0.092, 0.112, 0.102, 0.067, 0.000],
        # v=0.54 (upper rear skull & roomy behind-ear drape)
        [0.000, 0.040, 0.089, 0.108, 0.098, 0.064, 0.000],
        # v=0.72 (occiput back & side neck — twin rear seams stay parallel at +-3.8 cm!)
        [0.000, 0.038, 0.080, 0.096, 0.086, 0.056, 0.000],
        # v=0.88 (nape & neck)
        [0.000, 0.037, 0.072, 0.086, 0.078, 0.052, 0.000],
        # v=1.00 (clean flared neck-base collar skirt at Z=1.380 m mating seamlessly onto 02 coverall collar!)
        [0.000, 0.037, 0.076, 0.096, 0.084, 0.054, 0.000],
    ]
    tbl_y = [
        # v=0.00 (face rim: forehead -0.115 -> cheek -0.072 -> snug under-chin -0.101 hugging N95 chin!)
        [-0.115, -0.109, -0.090, -0.072, -0.072, -0.087, -0.101],
        # v=0.16 (smooth forehead rise -> cheek curve -> submental)
        [-0.086, -0.080, -0.058, -0.042, -0.046, -0.066, -0.084],
        # v=0.35 (crown apex Y=-0.010 -> over ears -> throat)
        [-0.010, -0.009, -0.008, -0.010, -0.022, -0.048, -0.072],
        # v=0.54 (upper rear crown -> rear ear -> throat)
        [+0.070, +0.068, +0.056, +0.026, -0.002, -0.038, -0.066],
        # v=0.72 (occiput back -> behind neck -> front throat)
        [+0.096, +0.093, +0.078, +0.042, +0.004, -0.036, -0.064],
        # v=0.88 (nape -> side neck -> front lower throat)
        [+0.086, +0.084, +0.070, +0.028, -0.012, -0.044, -0.065],
        # v=1.00 (collar skirt base Z=1.380: back +0.090 -> side +0.018 -> front -0.068)
        [+0.090, +0.088, +0.072, +0.018, -0.022, -0.050, -0.068],
    ]
    tbl_z = [
        # v=0.00 (graceful oval forehead arch 1.624 -> 1.614 -> 1.589 -> 1.563 -> 1.518 -> 1.464 -> snug chin 1.448!)
        [1.624, 1.614, 1.589, 1.563, 1.518, 1.464, 1.448],
        # v=0.16 (smooth dome curve up forehead — ZERO boxy step in left_profile!)
        [1.668, 1.660, 1.630, 1.582, 1.522, 1.462, 1.438],
        # v=0.35 (CROWN PEAK 1.698 inner -> 1.700 outer!)
        [1.6980, 1.6925, 1.658, 1.592, 1.516, 1.454, 1.428],
        # v=0.54 (upper rear crown -> behind ear -> front neck)
        [1.672, 1.666, 1.634, 1.564, 1.494, 1.442, 1.418],
        # v=0.72 (occiput back -> mastoid/nape -> front throat)
        [1.594, 1.590, 1.566, 1.508, 1.456, 1.424, 1.408],
        # v=0.88 (lower nape -> side neck -> front throat)
        [1.466, 1.464, 1.452, 1.434, 1.416, 1.402, 1.394],
        # v=1.00 (clean uniform horizontal neck-base collar skirt at Z=1.380 m!)
        [1.380, 1.380, 1.380, 1.380, 1.380, 1.380, 1.380],
    ]

    x_at_v = [_cr_eval(a_knots, row, a) for row in tbl_x]
    y_at_v = [_cr_eval(a_knots, row, a) for row in tbl_y]
    z_at_v = [_cr_eval(a_knots, row, a) for row in tbl_z]

    return Vector((sx * _cr_eval(vs_k, x_at_v, v), _cr_eval(vs_k, y_at_v, v), _cr_eval(vs_k, z_at_v, v)))


def _build_tyvek_hood(
    ext_bvh: BVHTree,
    hair_bvh: BVHTree,
    glasses_frame_bvh: BVHTree,
    glasses_lens_bvh: BVHTree,
    n95_cup_bvh: BVHTree,
    n95_straps_bvh: BVHTree,
    col: bpy.types.Collection,
) -> Tuple[bpy.types.Object, dict]:
    """Build closed-manifold pure-quad 3-panel crinkled DuPont Tyvek hazmat hood with twin parallel vertical seams."""
    n_u = 128
    n_v = 56

    in_grid: List[List[Vector]] = []
    for iv in range(n_v):
        v = iv / float(n_v - 1)
        row = []
        for iu in range(n_u):
            u = iu / float(n_u)
            phi = (u - 0.5) * 2.0 * math.pi
            row.append(_hood_base_surface_pt(phi, v))
        in_grid.append(row)

    def calc_normals(grid: List[List[Vector]]) -> List[List[Vector]]:
        nrms: List[List[Vector]] = []
        for iv in range(n_v):
            row_n = []
            for iu in range(n_u):
                p = grid[iv][iu]
                du = grid[iv][(iu + 1) % n_u] - grid[iv][(iu - 1) % n_u]
                if iv == 0:
                    dv = grid[1][iu] - grid[0][iu]
                elif iv == n_v - 1:
                    dv = grid[n_v - 1][iu] - grid[n_v - 2][iu]
                else:
                    dv = grid[iv + 1][iu] - grid[iv - 1][iu]
                n = dv.cross(du)
                if n.length < 1e-8:
                    n = p - Vector((0.0, -0.015, 1.545))
                n.normalize()
                ref_c = Vector((0.0, -0.015, min(1.560, max(1.380, p.z - 0.02))))
                if n.dot(p - ref_c) < 0:
                    n = -n
                row_n.append(n)
            nrms.append(row_n)
        return nrms

    def _is_inside_closed_bvh(bvh_o: BVHTree, pt: Vector, ray_dir: Vector) -> bool:
        """Odd-hit ray-parity inside test (immune to concave ear concha & bottom neck cap normals!)."""
        hits = 0
        cur = pt + ray_dir * 1e-4
        for _ in range(8):
            loc, _n, _i, _d = bvh_o.ray_cast(cur, ray_dir, 0.5)
            if loc is None:
                break
            hits += 1
            cur = loc + ray_dir * 1e-4
        return (hits % 2) == 1

    def apply_smooth_bvh_clearance(grid: List[List[Vector]], nrms: List[List[Vector]]) -> None:
        """True Euclidean + ray-parity clearance check (ZERO concave-ear or bottom-cap spikes!)."""
        push_field = np.zeros((n_v, n_u), dtype=np.float32)
        for iv in range(n_v):
            v = iv / float(n_v - 1)
            for iu in range(n_u):
                p = grid[iv][iu]
                n = nrms[iv][iu]
                need = 0.0
                # Head & hair: ONLY push if point is genuinely INSIDE head (odd ray-parity) OR Euclidean dist < req!
                for bvh_o, req in ((ext_bvh, 0.0028 if v >= 0.06 else 0.0020), (hair_bvh, 0.0028)):
                    loc, _fn, _i, dist = bvh_o.find_nearest(p)
                    if loc is not None and dist < 0.020:
                        inside = _is_inside_closed_bvh(bvh_o, p, n)
                        if inside:
                            need = max(need, dist + req + 0.0005)
                        elif dist < req:
                            need = max(need, req - dist + 0.0005)
                # Glasses temple arms & yellow N95 straps inside hood: ONLY push if Euclidean dist < req or inside!
                if v >= 0.06:
                    for bvh_o, req in ((glasses_frame_bvh, 0.0028), (n95_straps_bvh, 0.0026)):
                        loc, _fn, _i, dist = bvh_o.find_nearest(p)
                        if loc is not None and dist < req:
                            need = max(need, req - dist + 0.0006)
                if v < 0.14:
                    for bvh_o, req in ((glasses_lens_bvh, 0.0024), (n95_cup_bvh, 0.0018)):
                        loc, _fn, _i, dist = bvh_o.find_nearest(p)
                        if loc is not None and dist < req:
                            need = max(need, req - dist + 0.0005)
                push_field[iv, iu] = need
        max_p = float(push_field.max())
        if max_p <= 1e-6:
            return
        print(f"[talia_head] Hood BVH clearance push max={max_p * 1000.0:.2f}mm (nonzero={int((push_field > 1e-6).sum())})")
        # Pure Gaussian diffusion (5 passes) without sharp pinning -> silky-smooth clearance envelope!
        sm = push_field.copy()
        for _ in range(5):
            padded_u = np.concatenate([sm[:, -2:], sm, sm[:, :2]], axis=1)
            tmp = (
                0.08 * padded_u[:, :-4]
                + 0.22 * padded_u[:, 1:-3]
                + 0.40 * padded_u[:, 2:-2]
                + 0.22 * padded_u[:, 3:-1]
                + 0.08 * padded_u[:, 4:]
            )
            padded_v = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
            sm = (
                0.08 * padded_v[:-4, :]
                + 0.22 * padded_v[1:-3, :]
                + 0.40 * padded_v[2:-2, :]
                + 0.22 * padded_v[3:-1, :]
                + 0.08 * padded_v[4:, :]
            )
        # Ensure smoothed field covers every original point with smooth boosted envelope
        scale_f = max(1.0, float(np.max(push_field / np.maximum(sm, 1e-5))))
        scale_f = min(scale_f, 1.8)
        sm *= scale_f
        for iv in range(n_v):
            for iu in range(n_u):
                if sm[iv, iu] > 1e-6:
                    grid[iv][iu] = grid[iv][iu] + nrms[iv][iu] * float(sm[iv, iu])

    # 2. Smooth multi-layer BVH clearance pass before sculpting
    nrm_base = calc_normals(in_grid)
    for _ in range(2):
        apply_smooth_bvh_clearance(in_grid, nrm_base)
        nrm_base = calc_normals(in_grid)

    # 3. Sculpt authentic crisp 3D Tyvek papery geometry matching refs/left_profile.jpg & back.jpg!
    for iv in range(n_v):
        v = iv / float(n_v - 1)
        for iu in range(n_u):
            u = iu / float(n_u)
            phi = (u - 0.5) * 2.0 * math.pi
            a = abs(phi) / math.pi
            p = in_grid[iv][iu]
            n = nrm_base[iv][iu]

            # (a) 36 crisp radial elastic face-opening gathering pleats (front, 3/4, left_profile)
            g_env = _smoothstep(0.0, 0.025, v) * _smoothstep(0.24, 0.03, v)
            g_wave = (
                0.68 * math.sin(u * math.pi * 2.0 * 36.0 + 0.5 * math.sin(u * math.pi * 6.0))
                + 0.32 * math.sin(u * math.pi * 2.0 * 18.0 + 1.1)
            )
            d_gather = 0.0014 * (0.5 + 0.5 * g_wave) * g_env

            # (b) Organic tailored papery neck/collar drape folds (asymmetric phase -> ZERO rigid V-chevron rings under chin!)
            neck_env = _smoothstep(0.50, 0.66, v) * _smoothstep(0.93, 0.78, v)
            f1 = 0.5 + 0.5 * math.sin((v * 3.8 + 0.22 * math.sin(phi * 1.5 + 0.7) + 0.14 * math.cos(phi * 2.0)) * math.pi * 2.0)
            f2 = 0.5 + 0.5 * math.sin((v * 6.5 - 0.28 * math.cos(phi * 2.0 + 0.4)) * math.pi * 2.0)
            d_neck_fold = (0.0017 * (f1 ** 1.35) + 0.0008 * (f2 ** 1.35)) * neck_env

            # (c) Crisp subtle papery Tyvek side & back drape creases (matches left_profile.jpg & back.jpg!)
            crown_damp = 1.0 - 0.85 * math.exp(-((v - 0.35) / 0.14) ** 2 - (a / 0.26) ** 2)
            body_env = crown_damp * _smoothstep(0.10, 0.24, v) * _smoothstep(0.94, 0.82, v)
            d1 = 1.0 - abs(math.sin((u * 4.0 + v * 3.2 + 0.30 * math.cos(v * 7.0 + 0.5)) * math.pi))
            d2 = 1.0 - abs(math.sin((u * 7.0 - v * 4.8 + 0.22 * math.sin(u * 10.0 + 0.8)) * math.pi))
            d3 = 1.0 - abs(math.cos((u * 11.0 + v * 8.0) * math.pi))
            d_crinkle = (0.0015 * (d1 ** 1.45) + 0.0010 * (d2 ** 1.45) + 0.0005 * (d3 ** 1.4)) * body_env

            in_grid[iv][iu] = p + n * (d_gather + d_neck_fold + d_crinkle)

    for iu in range(n_u):
        in_grid[n_v - 1][iu].z = 1.3800

    # Final true ray-parity clearance verify (0 penetrations, 0 spikes!)
    nrm_final = calc_normals(in_grid)
    apply_smooth_bvh_clearance(in_grid, nrm_final)
    for iu in range(n_u):
        in_grid[n_v - 1][iu].z = 1.3800
    nrm_final = calc_normals(in_grid)

    # 4. Build outer wall with crisp twin parallel raised vertical heat-taped seam ridges (seam_hw=0.0112 matches texture!)
    out_grid: List[List[Vector]] = []
    for iv in range(n_v):
        v = iv / float(n_v - 1)
        row_o = []
        for iu in range(n_u):
            u = iu / float(n_u)
            p = in_grid[iv][iu]
            n = nrm_final[iv][iu]

            # Smooth 1.5 mm Tyvek shell, gently rounded to 2.9 mm at elastic face hem (ZERO sharp forehead shelf!)
            thick = 0.0015 + 0.0014 * _smoothstep(0.048, 0.0, v)

            d_seam = min(abs(u - (0.5 + SEAM_PHI_NORM)), abs(u - (0.5 - SEAM_PHI_NORM)))
            seam_hw = 0.0112
            seam_plate = _smoothstep(seam_hw + 0.0030, seam_hw - 0.0015, d_seam) * _smoothstep(0.018, 0.045, v)
            seam_groove = math.exp(-((d_seam - seam_hw) / 0.0022) ** 2) * _smoothstep(0.018, 0.045, v)
            seam_lift = 0.0018 * seam_plate - 0.00038 * seam_groove

            collar_lift = 0.0010 * _smoothstep(0.018, 0.006, abs(v - 0.945))
            row_o.append(p + n * (thick + seam_lift + collar_lift))
        out_grid.append(row_o)

    # Calibrate hooded crown peak strictly to 1.7002 m (within [1.698, 1.703] m!)
    cur_crown_z = max(p.z for row in out_grid for p in row)
    target_crown_z = 1.7002
    dz_crown = target_crown_z - cur_crown_z
    if abs(dz_crown) > 0.0005:
        for iv in range(n_v):
            for iu in range(n_u):
                for grid in (in_grid, out_grid):
                    z0 = grid[iv][iu].z
                    w_top = _smoothstep(1.600, 1.695, z0)
                    grid[iv][iu].z = z0 + dz_crown * w_top

    # 5. Assemble closed pure-quad manifold BMesh (outer shell + inner lining + rounded elastic face hem + bottom hem)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    vo = [[bm.verts.new(out_grid[iv][iu]) for iu in range(n_u)] for iv in range(n_v)]
    vi = [[bm.verts.new(in_grid[iv][iu]) for iu in range(n_u)] for iv in range(n_v)]

    def set_uv(face, uvs):
        for lp, uv in zip(face.loops, uvs):
            lp[uv_layer].uv = uv

    for iv in range(n_v - 1):
        v0 = iv / float(n_v - 1)
        v1 = (iv + 1) / float(n_v - 1)
        for iu in range(n_u):
            nu_i = (iu + 1) % n_u
            u0 = iu / float(n_u)
            u1 = (iu + 1) / float(n_u)
            # Outer face
            fo = bm.faces.new((vo[iv][iu], vo[iv][nu_i], vo[iv + 1][nu_i], vo[iv + 1][iu]))
            set_uv(fo, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            # Inner lining face (reversed winding)
            fi = bm.faces.new((vi[iv][iu], vi[iv + 1][iu], vi[iv + 1][nu_i], vi[iv][nu_i]))
            set_uv(fi, [(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    # Rounded rolled elastic face-opening rim (iv = 0): add 1 rounded lip mid-ring projecting gently along -dv!
    lip_mid = []
    for iu in range(n_u):
        p_m = out_grid[0][iu].lerp(in_grid[0][iu], 0.5)
        fwd_dir = (in_grid[0][iu] - in_grid[1][iu]).normalized()
        lip_mid.append(bm.verts.new(p_m + fwd_dir * 0.0014))
    for iu in range(n_u):
        nu_i = (iu + 1) % n_u
        u0, u1 = iu / float(n_u), (iu + 1) / float(n_u)
        f1 = bm.faces.new((vo[0][iu], lip_mid[iu], lip_mid[nu_i], vo[0][nu_i]))
        set_uv(f1, [(u0, 0.01), (u0, 0.002), (u1, 0.002), (u1, 0.01)])
        f2 = bm.faces.new((lip_mid[iu], vi[0][iu], vi[0][nu_i], lip_mid[nu_i]))
        set_uv(f2, [(u0, 0.002), (u0, 0.01), (u1, 0.01), (u1, 0.002)])

    # Closed bottom neck-collar hem (iv = n_v - 1)
    for iu in range(n_u):
        nu_i = (iu + 1) % n_u
        u0, u1 = iu / float(n_u), (iu + 1) / float(n_u)
        fb = bm.faces.new((vo[n_v - 1][iu], vo[n_v - 1][nu_i], vi[n_v - 1][nu_i], vi[n_v - 1][iu]))
        set_uv(fb, [(u0, 0.995), (u1, 0.995), (u1, 1.0), (u0, 1.0)])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Talia_TyvekHood_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Talia_TyvekHood", mesh)
    col.objects.link(obj)

    # Pre-populate smooth anatomical Head/Neck/Spine2 deform weights for Wave 3 rig transfer
    vg_head = obj.vertex_groups.new(name="mixamorig:Head")
    vg_neck = obj.vertex_groups.new(name="mixamorig:Neck")
    vg_sp2 = obj.vertex_groups.new(name="mixamorig:Spine2")
    for idx, v in enumerate(mesh.vertices):
        z = v.co.z
        w_head = _smoothstep(1.430, 1.505, z)
        w_sp2 = _smoothstep(1.425, 1.380, z)
        w_neck = max(0.0, 1.0 - w_head - w_sp2)
        tot = w_head + w_neck + w_sp2
        if tot < 1e-6:
            w_neck, tot = 1.0, 1.0
        if w_head > 1e-4:
            vg_head.add([idx], w_head / tot, "REPLACE")
        if w_neck > 1e-4:
            vg_neck.add([idx], w_neck / tot, "REPLACE")
        if w_sp2 > 1e-4:
            vg_sp2.add([idx], w_sp2 / tot, "REPLACE")

    common_utils.apply_smooth_by_angle(obj, angle_deg=55.0, weighted_normal=False)

    # Export exact hood_neck_bottom_profile for seamless mating with 02_tyvek_hazmat_suit collar!
    all_out = [p for row in out_grid for p in row]
    all_in = [p for row in in_grid for p in row]
    neck_slices = []
    for z_q in (1.382, 1.390, 1.400, 1.410, 1.420, 1.430):
        sl_o = [p for p in all_out if abs(p.z - z_q) < 0.008]
        sl_i = [p for p in all_in if abs(p.z - z_q) < 0.008]
        if sl_o and sl_i:
            neck_slices.append({
                "z_m": z_q,
                "outer_min_x": round(min(p.x for p in sl_o), 5),
                "outer_max_x": round(max(p.x for p in sl_o), 5),
                "outer_min_y": round(min(p.y for p in sl_o), 5),
                "outer_max_y": round(max(p.y for p in sl_o), 5),
                "outer_rx": round(0.5 * (max(p.x for p in sl_o) - min(p.x for p in sl_o)), 5),
                "outer_ry": round(0.5 * (max(p.y for p in sl_o) - min(p.y for p in sl_o)), 5),
                "inner_rx": round(0.5 * (max(p.x for p in sl_i) - min(p.x for p in sl_i)), 5),
                "inner_ry": round(0.5 * (max(p.y for p in sl_i) - min(p.y for p in sl_i)), 5),
            })

    # 16-angle bottom skirt perimeter ring at Z = 1.380 m
    bot_ring_16 = []
    for k in range(16):
        iu = int(round(k * n_u / 16.0)) % n_u
        po = out_grid[n_v - 1][iu]
        pi = in_grid[n_v - 1][iu]
        bot_ring_16.append({
            "angle_idx": k,
            "outer_xyz": [round(po.x, 5), round(po.y, 5), round(po.z, 5)],
            "inner_xyz": [round(pi.x, 5), round(pi.y, 5), round(pi.z, 5)],
        })

    hood_profile = {
        "collar_z_min_m": round(min(p.z for p in all_out), 5),
        "collar_z_overlap_range_m": [1.380, 1.430],
        "hooded_crown_z_m": round(max(p.z for p in all_out), 5),
        "twin_seam_x_at_crown_m": round(abs(out_grid[int(n_v * 0.35)][int(round(n_u * (0.5 + SEAM_PHI_NORM)))].x), 5),
        "twin_seam_x_at_nape_m": round(abs(out_grid[int(n_v * 0.88)][int(round(n_u * (0.5 + SEAM_PHI_NORM)))].x), 5),
        "slices": neck_slices,
        "bottom_ring_16pt": bot_ring_16,
    }
    print(f"[talia_head] Built Talia_TyvekHood: verts={len(mesh.vertices)} polys={len(mesh.polygons)} crown_z={hood_profile['hooded_crown_z_m']:.5f}")
    return obj, hood_profile


# ---------------------------------------------------------------------------
# 8. PBR Material Assignment (Strict Blender 5.3.1 & glTF Invariants)
# ---------------------------------------------------------------------------

def _assign_all_materials(
    head_obj: bpy.types.Object,
    eyes_obj: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
    brows_obj: bpy.types.Object,
    lashes_obj: bpy.types.Object,
    bangs_obj: bpy.types.Object,
    glasses_frame: bpy.types.Object,
    frame_mat_indices: List[int],
    glasses_lens: bpy.types.Object,
    n95_cup: bpy.types.Object,
    n95_clip: bpy.types.Object,
    n95_valve: bpy.types.Object,
    valve_mat_indices: List[int],
    n95_staples: bpy.types.Object,
    n95_straps: bpy.types.Object,
    tyvek_hood: bpy.types.Object,
    tex_info: dict,
) -> None:
    # 1. East Asian Female 2K PBR Skin Shader (roughness 0.42..0.66, sheen=0.0)
    smat, nt, bsdf, _ = common_utils._new_material("Mat_Talia_HeadSkin")
    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = _load_packed_image(Path(tex_info["head_albedo"]), "sRGB"); t_alb.location = (-420, 260)
    t_rgh = nt.nodes.new("ShaderNodeTexImage"); t_rgh.image = _load_packed_image(Path(tex_info["head_roughness"]), "Non-Color"); t_rgh.location = (-420, -20)
    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = _load_packed_image(Path(tex_info["head_normal"]), "Non-Color"); t_nrm.location = (-680, -300)
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.space = "TANGENT"; nmap.uv_map = "UVMap"; nmap.inputs["Strength"].default_value = 0.95; nmap.location = (-360, -300)
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.009
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.21)
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.02
    bsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.38)
    head_obj.data.materials.clear()
    head_obj.data.materials.append(smat)
    for p in head_obj.data.polygons:
        p.use_smooth = True

    # 2. Multi-Layer Talia_Eyes (Slot 0: dark-brown iris/sclera, Slot 1: EXACT glTF-native dark-alpha cornea!)
    emat_inner, ent, ebsdf, _ = common_utils._new_material("Mat_Talia_EyeIrisSclera")
    etex = ent.nodes.new("ShaderNodeTexImage"); etex.image = _load_packed_image(Path(tex_info["eye"]), "sRGB"); etex.location = (-360, 120)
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

    emat_cornea, _cnt, cbsdf, _ = common_utils._new_material("Mat_Talia_EyeCornea")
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
    tmat, _, tbsdf, _ = common_utils._new_material("Mat_Talia_Teeth")
    tbsdf.inputs["Base Color"].default_value = (0.78, 0.75, 0.67, 1.0)
    tbsdf.inputs["Roughness"].default_value = _clamp_r(0.26)
    tbsdf.inputs["IOR"].default_value = 1.54
    tbsdf.inputs["Subsurface Weight"].default_value = 0.14
    tbsdf.inputs["Subsurface Scale"].default_value = 0.004
    tbsdf.inputs["Sheen Weight"].default_value = 0.0
    tbsdf.inputs["Coat Weight"].default_value = 0.35
    tbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.085)
    teeth_obj.data.materials.clear()
    teeth_obj.data.materials.append(tmat)

    gmat, _, gbsdf, _ = common_utils._new_material("Mat_Talia_Tongue")
    gbsdf.inputs["Base Color"].default_value = (0.36, 0.12, 0.12, 1.0)
    gbsdf.inputs["Roughness"].default_value = _clamp_r(0.40)
    gbsdf.inputs["IOR"].default_value = 1.38
    gbsdf.inputs["Subsurface Weight"].default_value = 0.24
    gbsdf.inputs["Subsurface Scale"].default_value = 0.006
    gbsdf.inputs["Sheen Weight"].default_value = 0.0
    gbsdf.inputs["Coat Weight"].default_value = 0.22
    gbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.11)
    tongue_obj.data.materials.clear()
    tongue_obj.data.materials.append(gmat)

    # 4. Feathered Eyebrows & Eyelashes (alpha-blended hair cards, matte)
    def build_alpha_card_mat(mat_name: str, png_path: Path, rough: float, spec: float = 0.20) -> bpy.types.Material:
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
    brows_obj.data.materials.append(build_alpha_card_mat("Mat_Talia_Eyebrows", Path(tex_info["eyebrow"]), 0.68, 0.20))
    lashes_obj.data.materials.clear()
    lashes_obj.data.materials.append(build_alpha_card_mat("Mat_Talia_Eyelashes", Path(tex_info["eyelash"]), 0.56, 0.22))

    # 5. Matte Dark Black-Brown Hair Bangs / Wisps (roughness >= 0.68, sheen=0.0!)
    hmat, hnt, hbsdf, _ = common_utils._new_material("Mat_Talia_HairBangs")
    ha = hnt.nodes.new("ShaderNodeTexImage"); ha.image = _load_packed_image(Path(tex_info["hair_bangs_albedo"]), "sRGB"); ha.extension = "CLIP"; ha.location = (-440, 260)
    hr = hnt.nodes.new("ShaderNodeTexImage"); hr.image = _load_packed_image(Path(tex_info["hair_bangs_roughness"]), "Non-Color"); hr.location = (-440, -10)
    hn = hnt.nodes.new("ShaderNodeTexImage"); hn.image = _load_packed_image(Path(tex_info["hair_bangs_normal"]), "Non-Color"); hn.location = (-700, -280)
    hnm = hnt.nodes.new("ShaderNodeNormalMap"); hnm.space = "TANGENT"; hnm.uv_map = "UVMap"; hnm.inputs["Strength"].default_value = 1.0; hnm.location = (-380, -280)
    hnt.links.new(ha.outputs["Color"], hbsdf.inputs["Base Color"])
    hnt.links.new(ha.outputs["Alpha"], hbsdf.inputs["Alpha"])
    hnt.links.new(hr.outputs["Color"], hbsdf.inputs["Roughness"])
    hnt.links.new(hn.outputs["Color"], hnm.inputs["Color"])
    hnt.links.new(hnm.outputs["Normal"], hbsdf.inputs["Normal"])
    hbsdf.inputs["Metallic"].default_value = 0.0
    hbsdf.inputs["Specular IOR Level"].default_value = 0.20
    hbsdf.inputs["Coat Weight"].default_value = 0.0
    hbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.52)
    hbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(hmat, "blend_method"):
        hmat.blend_method = "BLEND"
    if hasattr(hmat, "surface_render_method"):
        hmat.surface_render_method = "BLENDED"
    bangs_obj.data.materials.clear()
    bangs_obj.data.materials.append(hmat)

    # 6. Clear Wrap-Around Polycarbonate Lab Safety Glasses (EXACT glTF-native Principled BSDF spec + Transmission=0.96 -> ZERO milky fog!)
    lmat, _, lbsdf, _ = common_utils._new_material("Mat_Talia_SafetyGlassesLens")
    lbsdf.inputs["Base Color"].default_value = (0.93, 0.96, 0.99, 1.0)
    lbsdf.inputs["Alpha"].default_value = 0.14
    lbsdf.inputs["Roughness"].default_value = _clamp_r(0.048)
    lbsdf.inputs["Metallic"].default_value = 0.0
    lbsdf.inputs["IOR"].default_value = 1.49
    lbsdf.inputs["Transmission Weight"].default_value = 0.96
    lbsdf.inputs["Specular IOR Level"].default_value = 0.80
    lbsdf.inputs["Coat Weight"].default_value = 1.0
    lbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.048)
    lbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(lmat, "blend_method"):
        lmat.blend_method = "BLEND"
    if hasattr(lmat, "surface_render_method"):
        lmat.surface_render_method = "BLENDED"
    glasses_lens.data.materials.clear()
    glasses_lens.data.materials.append(lmat)

    fmat, _, fbsdf, _ = common_utils._new_material("Mat_Talia_SafetyGlassesFrame")
    fbsdf.inputs["Base Color"].default_value = (0.92, 0.95, 0.99, 1.0)
    fbsdf.inputs["Alpha"].default_value = 0.19
    fbsdf.inputs["Roughness"].default_value = _clamp_r(0.048)
    fbsdf.inputs["Metallic"].default_value = 0.0
    fbsdf.inputs["IOR"].default_value = 1.50
    fbsdf.inputs["Transmission Weight"].default_value = 0.96
    fbsdf.inputs["Specular IOR Level"].default_value = 0.85
    fbsdf.inputs["Coat Weight"].default_value = 1.0
    fbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.048)
    fbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(fmat, "blend_method"):
        fmat.blend_method = "BLEND"
    if hasattr(fmat, "surface_render_method"):
        fmat.surface_render_method = "BLENDED"

    pmat, _, pbsdf, _ = common_utils._new_material("Mat_Talia_SafetyGlassesNosePads")
    pbsdf.inputs["Base Color"].default_value = (0.90, 0.92, 0.94, 1.0)
    pbsdf.inputs["Alpha"].default_value = 0.28
    pbsdf.inputs["Roughness"].default_value = _clamp_r(0.24)
    pbsdf.inputs["Metallic"].default_value = 0.0
    pbsdf.inputs["IOR"].default_value = 1.44
    pbsdf.inputs["Transmission Weight"].default_value = 0.78
    pbsdf.inputs["Specular IOR Level"].default_value = 0.48
    pbsdf.inputs["Coat Weight"].default_value = 0.15
    pbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.22)
    pbsdf.inputs["Sheen Weight"].default_value = 0.0
    if hasattr(pmat, "blend_method"):
        pmat.blend_method = "BLEND"
    if hasattr(pmat, "surface_render_method"):
        pmat.surface_render_method = "BLENDED"

    glasses_frame.data.materials.clear()
    glasses_frame.data.materials.append(fmat)
    glasses_frame.data.materials.append(pmat)
    for p, mi in zip(glasses_frame.data.polygons, frame_mat_indices):
        p.material_index = mi

    # 7. Molded White 3M N95 Cup (nonwoven felt, roughness 0.78..0.92, sheen=0.0)
    nmat, nnt, nbsdf, _ = common_utils._new_material("Mat_Talia_N95_Cup")
    na = nnt.nodes.new("ShaderNodeTexImage"); na.image = _load_packed_image(Path(tex_info["n95_cup_albedo"]), "sRGB"); na.location = (-440, 260)
    nr = nnt.nodes.new("ShaderNodeTexImage"); nr.image = _load_packed_image(Path(tex_info["n95_cup_roughness"]), "Non-Color"); nr.location = (-440, -10)
    nn = nnt.nodes.new("ShaderNodeTexImage"); nn.image = _load_packed_image(Path(tex_info["n95_cup_normal"]), "Non-Color"); nn.location = (-700, -280)
    nnm = nnt.nodes.new("ShaderNodeNormalMap"); nnm.space = "TANGENT"; nnm.uv_map = "UVMap"; nnm.inputs["Strength"].default_value = 0.85; nnm.location = (-380, -280)
    nnt.links.new(na.outputs["Color"], nbsdf.inputs["Base Color"])
    nnt.links.new(nr.outputs["Color"], nbsdf.inputs["Roughness"])
    nnt.links.new(nn.outputs["Color"], nnm.inputs["Color"])
    nnt.links.new(nnm.outputs["Normal"], nbsdf.inputs["Normal"])
    nbsdf.inputs["Metallic"].default_value = 0.0
    nbsdf.inputs["Specular IOR Level"].default_value = 0.25
    nbsdf.inputs["Subsurface Weight"].default_value = 0.04
    nbsdf.inputs["Subsurface Scale"].default_value = 0.003
    nbsdf.inputs["Coat Weight"].default_value = 0.0
    nbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.48)
    nbsdf.inputs["Sheen Weight"].default_value = 0.0
    n95_cup.data.materials.clear()
    n95_cup.data.materials.append(nmat)

    # 8. Brushed Aluminum Nose Clip & Metallic Side Staples
    amat, _, absdf, _ = common_utils._new_material("Mat_Talia_N95_Aluminum")
    absdf.inputs["Base Color"].default_value = (*_hex_to_lin("#B8BCC0"), 1.0)
    absdf.inputs["Metallic"].default_value = 0.88
    absdf.inputs["Roughness"].default_value = _clamp_r(0.28)
    absdf.inputs["Coat Weight"].default_value = 0.0
    absdf.inputs["Coat Roughness"].default_value = _clamp_r(0.35)
    absdf.inputs["Sheen Weight"].default_value = 0.0
    n95_clip.data.materials.clear()
    n95_clip.data.materials.append(amat)
    n95_staples.data.materials.clear()
    n95_staples.data.materials.append(amat)

    # 9. 3M Exhalation Valve (Slot 0: off-white molded polymer, Slot 1: recessed louver shadow baffle)
    vmat, _, vbsdf, _ = common_utils._new_material("Mat_Talia_N95_Valve")
    vbsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#D5D5D0"), 1.0)
    vbsdf.inputs["Metallic"].default_value = 0.0
    vbsdf.inputs["Roughness"].default_value = _clamp_r(0.42)
    vbsdf.inputs["Specular IOR Level"].default_value = 0.45
    vbsdf.inputs["Coat Weight"].default_value = 0.08
    vbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.32)
    vbsdf.inputs["Sheen Weight"].default_value = 0.0

    vbmat, _, vbbsdf, _ = common_utils._new_material("Mat_Talia_N95_ValveBaffle")
    vbbsdf.inputs["Base Color"].default_value = (*_hex_to_lin("#58595B"), 1.0)
    vbbsdf.inputs["Metallic"].default_value = 0.0
    vbbsdf.inputs["Roughness"].default_value = _clamp_r(0.76)
    vbbsdf.inputs["Coat Weight"].default_value = 0.0
    vbbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.48)
    vbbsdf.inputs["Sheen Weight"].default_value = 0.0

    n95_valve.data.materials.clear()
    n95_valve.data.materials.append(vmat)
    n95_valve.data.materials.append(vbmat)
    for p, mi in zip(n95_valve.data.polygons, valve_mat_indices):
        p.material_index = mi

    # 10. Yellow Braided Elastic N95 Head Straps (#B1985D)
    stmat, stnt, stbsdf, _ = common_utils._new_material("Mat_Talia_N95_YellowStrap")
    sta = stnt.nodes.new("ShaderNodeTexImage"); sta.image = _load_packed_image(Path(tex_info["n95_strap_albedo"]), "sRGB"); sta.location = (-420, 200)
    stn = stnt.nodes.new("ShaderNodeTexImage"); stn.image = _load_packed_image(Path(tex_info["n95_strap_normal"]), "Non-Color"); stn.location = (-680, -240)
    stnm = stnt.nodes.new("ShaderNodeNormalMap"); stnm.space = "TANGENT"; stnm.uv_map = "UVMap"; stnm.inputs["Strength"].default_value = 0.70; stnm.location = (-360, -240)
    stnt.links.new(sta.outputs["Color"], stbsdf.inputs["Base Color"])
    stnt.links.new(stn.outputs["Color"], stnm.inputs["Color"])
    stnt.links.new(stnm.outputs["Normal"], stbsdf.inputs["Normal"])
    stbsdf.inputs["Metallic"].default_value = 0.0
    stbsdf.inputs["Roughness"].default_value = _clamp_r(0.76)
    stbsdf.inputs["Specular IOR Level"].default_value = 0.24
    stbsdf.inputs["Coat Weight"].default_value = 0.0
    stbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.46)
    stbsdf.inputs["Sheen Weight"].default_value = 0.0
    n95_straps.data.materials.clear()
    n95_straps.data.materials.append(stmat)

    # 11. Weathered Crinkled Off-White DuPont Tyvek® Hood (2K packed PBR, roughness 0.58..0.84, sheen=0.0!)
    thmat, thnt, thbsdf, _ = common_utils._new_material("Mat_Talia_TyvekHood")
    tha = thnt.nodes.new("ShaderNodeTexImage"); tha.image = _load_packed_image(Path(tex_info["tyvek_hood_albedo"]), "sRGB"); tha.location = (-440, 260)
    thr = thnt.nodes.new("ShaderNodeTexImage"); thr.image = _load_packed_image(Path(tex_info["tyvek_hood_roughness"]), "Non-Color"); thr.location = (-440, -10)
    thn = thnt.nodes.new("ShaderNodeTexImage"); thn.image = _load_packed_image(Path(tex_info["tyvek_hood_normal"]), "Non-Color"); thn.location = (-700, -280)
    thnm = thnt.nodes.new("ShaderNodeNormalMap"); thnm.space = "TANGENT"; thnm.uv_map = "UVMap"; thnm.inputs["Strength"].default_value = 1.15; thnm.location = (-380, -280)
    thnt.links.new(tha.outputs["Color"], thbsdf.inputs["Base Color"])
    thnt.links.new(thr.outputs["Color"], thbsdf.inputs["Roughness"])
    thnt.links.new(thn.outputs["Color"], thnm.inputs["Color"])
    thnt.links.new(thnm.outputs["Normal"], thbsdf.inputs["Normal"])
    thbsdf.inputs["Metallic"].default_value = 0.0
    thbsdf.inputs["Specular IOR Level"].default_value = 0.36
    thbsdf.inputs["Coat Weight"].default_value = 0.03
    thbsdf.inputs["Coat Roughness"].default_value = _clamp_r(0.46)
    thbsdf.inputs["Sheen Weight"].default_value = 0.0
    tyvek_hood.data.materials.clear()
    tyvek_hood.data.materials.append(thmat)


# ---------------------------------------------------------------------------
# 9. Comprehensive Vertex + 5x5 Bilinear Face-Sample BVH Clearance Audits
# ---------------------------------------------------------------------------

def _sample_face_5x5(poly: bpy.types.MeshPolygon, verts_w: List[Vector]) -> List[Vector]:
    """Return 5x5 bilinear samples on a quad (or barycentric grid on a tri) for airtight poke-through auditing."""
    vs = [verts_w[vi] for vi in poly.vertices]
    if len(vs) == 4:
        p0, p1, p2, p3 = vs
        out = []
        for i in range(5):
            u = (i + 0.5) / 5.0
            for j in range(5):
                v = (j + 0.5) / 5.0
                out.append(p0.lerp(p1, u).lerp(p3.lerp(p2, u), v))
        return out
    if len(vs) == 3:
        p0, p1, p2 = vs
        out = []
        for i in range(4):
            for j in range(4 - i):
                u = (i + 0.33) / 4.0
                v = (j + 0.33) / 4.0
                w = max(0.0, 1.0 - u - v)
                out.append(p0 * u + p1 * v + p2 * w)
        return out
    return [sum(vs, Vector()) / float(len(vs))]


def _measure_signed_clearance_5x5(
    probe_obj: bpy.types.Object,
    target_bvh: BVHTree,
    label: str,
    local_thresh_mm: float = 5.0,
) -> Dict[str, float | int]:
    """Audit signed clearance over ALL vertices AND 5x5 bilinear face samples (qa/README.md §5.4!)."""
    mw = probe_obj.matrix_world
    verts_w = [mw @ v.co for v in probe_obj.data.vertices]
    v_clrs, v_eucs = [], []
    pen_v = 0
    for wp in verts_w:
        loc, nrm, _i, dist = target_bvh.find_nearest(wp)
        if loc is not None and nrm is not None:
            sd = (wp - loc).dot(nrm.normalized()) * 1000.0
            ed = dist * 1000.0
            v_clrs.append(sd)
            v_eucs.append(ed)
            if sd < 0.0 and ed < local_thresh_mm:
                pen_v += 1

    f_clrs = []
    pen_f = 0
    # Sample every polygon with 5x5 bilinear face grid
    for poly in probe_obj.data.polygons:
        for sp in _sample_face_5x5(poly, verts_w):
            loc, nrm, _i, dist = target_bvh.find_nearest(sp)
            if loc is not None and nrm is not None:
                sd = (sp - loc).dot(nrm.normalized()) * 1000.0
                ed = dist * 1000.0
                f_clrs.append(sd)
                if sd < 0.0 and ed < local_thresh_mm:
                    pen_f += 1

    res = {
        "min_euclid_mm": round(min(v_eucs) if v_eucs else 0.0, 3),
        "min_vert_mm": round(min(v_clrs) if v_clrs else 0.0, 3),
        "p05_vert_mm": round(float(np.percentile(v_clrs, 5)) if v_clrs else 0.0, 3),
        "min_face_5x5_mm": round(min(f_clrs) if f_clrs else 0.0, 3),
        "penetrated_verts": int(pen_v),
        "penetrated_face_samples_5x5": int(pen_f),
    }
    print(f"[talia_head] Clearance {label}: {res}")
    return res


def _measure_min_euclid(probe_obj: bpy.types.Object, target_obj: bpy.types.Object) -> float:
    tb = common_utils.build_bvh_from_object(target_obj, evaluated=False)
    mw = probe_obj.matrix_world
    return round(min(tb.find_nearest(mw @ v.co)[3] * 1000.0 for v in probe_obj.data.vertices), 3)


# ---------------------------------------------------------------------------
# 10. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    bp = common_utils.load_blueprint(BLUEPRINT_PATH)
    mats_bp = bp["materials"]

    common_utils.reset_scene(enable_extensions=False)
    col = common_utils.ensure_collection("PART_HEAD_GOGGLES_N95_HOOD")

    # 1. Load 00_base_body objects (read-only), extract head+neck bust & refine East Asian upper-face anatomy
    objs = _load_base_objects(col)
    head_obj = objs["Talia_BaseBody"]
    eyes_obj = objs["Talia_Eyes"]
    teeth_obj = objs["Talia_Teeth"]
    tongue_obj = objs["Talia_Tongue"]

    head_obj, n_caps = _extract_head_face_bust(head_obj)
    landmarks = _refine_east_asian_face(head_obj, eyes_obj)

    # 2. Repack head+neck UVs & rasterize 2K 3D-space UV buffers
    orig_hm08_uvs = _repack_head_uvs(head_obj)
    uv_pos, uv_nrm, uv_hm08, uv_mask = _rasterize_uv_buffers(head_obj, orig_hm08_uvs, size=TEX_SIZE)
    ext_head_bvh = _build_exterior_head_bvh(head_obj, orig_hm08_uvs)

    # 3. Build Brows (rows=10, cols=24), Eyelashes & Subtle Forehead Hair Bangs
    brows_obj = _build_eyebrows(ext_head_bvh, landmarks, col)
    lashes_obj = _build_eyelashes(head_obj, eyes_obj, col)
    bangs_obj = _build_hair_bangs(ext_head_bvh, col)
    hair_bvh = common_utils.build_bvh_from_object(bangs_obj, evaluated=False)

    # 4. Build Molded White 3M Valved N95 Respirator + Aluminum Nose Clip + Valve + Staples + Yellow Straps
    n95_cup, _cup_out, _cup_nrm = _build_n95_cup(ext_head_bvh, col)
    n95_cup_bvh = common_utils.build_bvh_from_object(n95_cup, evaluated=False)
    n95_clip = _build_n95_nose_clip(n95_cup_bvh, col)
    n95_valve, valve_mat_indices = _build_n95_valve(n95_cup_bvh, col)
    n95_staples, n95_straps = _build_n95_staples_and_straps(n95_cup_bvh, ext_head_bvh, col)
    n95_straps_bvh = common_utils.build_bvh_from_object(n95_straps, evaluated=False)

    # 5. Build Clear Wrap-Around Polycarbonate Lab Safety Glasses (Frame + Lens)
    glasses_frame, glasses_lens, frame_mat_indices = _build_safety_glasses(ext_head_bvh, n95_cup_bvh, col)
    glasses_frame_bvh = common_utils.build_bvh_from_object(glasses_frame, evaluated=False)
    glasses_lens_bvh = common_utils.build_bvh_from_object(glasses_lens, evaluated=False)

    # 6. Build Weathered Crinkled Off-White 3-Panel Seamed Tyvek® Hazmat Hood
    tyvek_hood, hood_neck_profile = _build_tyvek_hood(
        ext_head_bvh,
        hair_bvh,
        glasses_frame_bvh,
        glasses_lens_bvh,
        n95_cup_bvh,
        n95_straps_bvh,
        col,
    )

    # 7. Generate all 2K/1K PBR textures (OpenGL +Y normals)
    tex_info = generate_head_textures.generate_all_talia_head_textures(
        out_dir=TEX_DIR,
        uv_pos=uv_pos,
        uv_nrm=uv_nrm,
        uv_hm08=uv_hm08,
        uv_mask=uv_mask,
        mpfb_skin_path=MPFB_SKIN_PNG,
        mpfb_eye_path=MPFB_EYE_PNG,
        landmarks=landmarks,
        skin_hex=mats_bp["skin_east_asian_face"]["srgb_hex"],
        hair_hex=mats_bp["hair_dark_black_brown"]["srgb_hex"],
        tyvek_hex=mats_bp["tyvek_suit_offwhite"]["srgb_hex"],
        seam_hex=mats_bp["tyvek_seam_shadow"]["srgb_hex"],
        grime_hex=mats_bp["tyvek_suit_grime_mud"]["srgb_hex"],
        n95_hex=mats_bp["n95_mask_white"]["srgb_hex"],
        strap_hex=mats_bp["n95_strap_yellow"]["srgb_hex"],
        seam_phi_norm=SEAM_PHI_NORM,
    )
    print(f"[talia_head] Textures generated: {json.dumps(tex_info)}")

    # 8. Assign PBR materials & pack images
    _assign_all_materials(
        head_obj, eyes_obj, teeth_obj, tongue_obj,
        brows_obj, lashes_obj, bangs_obj,
        glasses_frame, frame_mat_indices, glasses_lens,
        n95_cup, n95_clip, n95_valve, valve_mat_indices, n95_staples, n95_straps,
        tyvek_hood, tex_info,
    )

    # 9. Sanitize EVERY mesh (0 non-manifold, 0 zero-area, 0 loose, scale=(1,1,1), 0 unused slots)
    all_objs = (
        head_obj, eyes_obj, teeth_obj, tongue_obj,
        brows_obj, lashes_obj, bangs_obj,
        glasses_frame, glasses_lens,
        n95_cup, n95_clip, n95_valve, n95_staples, n95_straps,
        tyvek_hood,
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
        print(f"[talia_head] Mesh {o.name}: {info}")

    # 10. Comprehensive Vertex + 5x5 Face-Sample BVH Clearance Audits across ALL mating pairs!
    clr_audit = {
        "n95_cup_vs_exterior_head": _measure_signed_clearance_5x5(n95_cup, ext_head_bvh, "N95_Cup vs HeadFace"),
        "n95_straps_vs_exterior_head": _measure_signed_clearance_5x5(n95_straps, ext_head_bvh, "N95_Straps vs HeadFace"),
        "glasses_frame_vs_exterior_head": _measure_signed_clearance_5x5(glasses_frame, ext_head_bvh, "Glasses_Frame vs HeadFace"),
        "glasses_lens_vs_exterior_head": _measure_signed_clearance_5x5(glasses_lens, ext_head_bvh, "Glasses_Lens vs HeadFace"),
        "tyvek_hood_vs_exterior_head": _measure_signed_clearance_5x5(tyvek_hood, ext_head_bvh, "TyvekHood vs HeadFace"),
        "glasses_frame_min_euclid_to_brows_mm": _measure_min_euclid(glasses_frame, brows_obj),
        "glasses_frame_min_euclid_to_lashes_mm": _measure_min_euclid(glasses_frame, lashes_obj),
        "glasses_lens_min_euclid_to_brows_mm": _measure_min_euclid(glasses_lens, brows_obj),
        "glasses_lens_min_euclid_to_lashes_mm": _measure_min_euclid(glasses_lens, lashes_obj),
        "glasses_frame_min_euclid_to_n95_cup_mm": _measure_min_euclid(glasses_frame, n95_cup),
        "glasses_frame_min_euclid_to_n95_clip_mm": _measure_min_euclid(glasses_frame, n95_clip),
        "glasses_lens_min_euclid_to_n95_cup_mm": _measure_min_euclid(glasses_lens, n95_cup),
        "glasses_lens_min_euclid_to_n95_clip_mm": _measure_min_euclid(glasses_lens, n95_clip),
        "tyvek_hood_min_euclid_to_bangs_mm": _measure_min_euclid(tyvek_hood, bangs_obj),
        "tyvek_hood_min_euclid_to_glasses_lens_mm": _measure_min_euclid(tyvek_hood, glasses_lens),
        "tyvek_hood_min_euclid_to_n95_cup_mm": _measure_min_euclid(tyvek_hood, n95_cup),
    }

    # 11. Purge orphans & pack textures
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        print(f"[talia_head] WARN pack_all: {exc}")

    # 12. Hard-check all PBR invariants (sheen=0.0, roughness>=0.045, coat_roughness>=0.045)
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
    hood_pts = [tyvek_hood.matrix_world @ v.co for v in tyvek_hood.data.vertices]
    n95_pts = [n95_cup.matrix_world @ v.co for v in n95_cup.data.vertices]
    gl_pts = [glasses_frame.matrix_world @ v.co for v in glasses_frame.data.vertices]

    meta = {
        "part": "01_head_goggles_n95_hood",
        "collection": "PART_HEAD_GOGGLES_N95_HOOD",
        "blend_file": str(OUT_BLEND),
        "blender_version": "5.3.1",
        "source_base_body": str(BASE_BLEND),
        "coordinate_frame": {"forward": "-Y", "back": "+Y", "left": "+X", "right": "-X", "up": "+Z"},
        "crown_metrics_m": {
            "bare_skull_crown_z": round(max(p.z for p in head_pts), 5),
            "hooded_crown_z": round(max(p.z for p in hood_pts), 5),
            "target_hooded_crown_z": [1.698, 1.703],
        },
        "hood_neck_bottom_profile": hood_neck_profile,
        "head_bust_datum_m": {
            "bust_min_z": round(min(p.z for p in head_pts), 5),
            "bust_caps": n_caps,
        },
        "n95_bounds_m": {
            "min": [round(min(p[i] for p in n95_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in n95_pts), 5) for i in range(3)],
        },
        "safety_glasses_bounds_m": {
            "min": [round(min(p[i] for p in gl_pts), 5) for i in range(3)],
            "max": [round(max(p[i] for p in gl_pts), 5) for i in range(3)],
        },
        "clearance_audit_mm": clr_audit,
        "landmarks_m": landmarks,
        "meshes": mesh_stats,
        "materials": mat_audit,
        "textures": tex_info,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[talia_head] SAVED {OUT_BLEND} and {OUT_META}")


if __name__ == "__main__":
    main()
