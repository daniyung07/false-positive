"""Render all 9 individual 1024x1024 Cycles CPU previews for 04_eod_vest_pauldrons_pouches
(#05 Jax 'Rhino' Okafor, 1.95 m) with 00_base_body, 01_helmet_gasmask_goggles & 02_camo_bdu_uniform
loaded READ-ONLY so collar/helmet/canister/shoulder/groin/elbow clearances pop immediately.

Outputs (1024x1024, 48 spp, Cycles CPU + OIDN RGB_ALBEDO_NORMAL + AgX - Punchy,
max_bounces=8, transparent_max_bounces=16, emission_sampling="NONE", #121315 backdrop):
  previews/front.png
  previews/three_quarter.png
  previews/left.png
  previews/right.png
  previews/back.png
  previews/closeup_chest_shells_comms_collar.png
  previews/closeup_back_handle_molle_cord_pouches.png
  previews/closeup_left_pauldron_elbow.png
  previews/closeup_groin_flap.png

Run:
  flock /tmp/blender.lock nice -n 10 /home/antigravity/tools/blender5/blender \
      --background --python assets_src/jax_okafor_aaa/parts/04_eod_vest_pauldrons_pouches/render_vest_previews.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector

PART_DIR = Path(__file__).resolve().parent
ASSET_DIR = PART_DIR.parent.parent
SCRIPTS_DIR = ASSET_DIR / "scripts"
BLEND_PATH = PART_DIR / "eod_vest_pauldrons_pouches.blend"
BASE_BODY_BLEND = ASSET_DIR / "parts" / "00_base_body" / "base_body.blend"
HEAD_BLEND = ASSET_DIR / "parts" / "01_helmet_gasmask_goggles" / "helmet_gasmask_goggles.blend"
BDU_BLEND = ASSET_DIR / "parts" / "02_camo_bdu_uniform" / "camo_bdu_uniform.blend"
OUT_DIR = PART_DIR / "previews"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_preview as rp  # noqa: E402


def append_context_meshes(blend_path: Path, rig_col: bpy.types.Collection, keep_fn) -> None:
    with bpy.data.libraries.load(str(blend_path), link=False) as (df, dt):
        dt.objects = [n for n in df.objects if keep_fn(n)]
    for o in dt.objects:
        if o is None or o.type != "MESH":
            continue
        rig_col.objects.link(o)


def render_shot(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    out_path: Path,
    cam_loc: Vector,
    target: Vector,
    ortho_scale: float,
) -> None:
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (target - cam_loc).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Rendered {out_path}", flush=True)


def main() -> None:
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    rp.setup_cycles_agx(scene, samples=36, res=1024)
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    for m in bpy.data.materials:
        if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            try:
                m.cycles.emission_sampling = "NONE"
            except Exception:
                pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    studio_center = Vector((0.0, 0.0, 1.00))
    rig_col = rp.setup_studio_world_and_lights(scene, studio_center, radius=1.22)

    append_context_meshes(BASE_BODY_BLEND, rig_col, lambda n: n in ("Jax_BaseBody", "Jax_Eyes"))
    append_context_meshes(HEAD_BLEND, rig_col, lambda n: n.startswith("Jax_"))
    append_context_meshes(BDU_BLEND, rig_col, lambda n: n.startswith("Jax_BDU_"))

    cam_data = bpy.data.cameras.new("_VestCam")
    cam_obj = bpy.data.objects.new("_VestCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Parse optional --only shot1,shot2 after --
    only_set: set[str] | None = None
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
        if "--only" in argv:
            idx = argv.index("--only")
            if idx + 1 < len(argv):
                only_set = {s.strip() for s in argv[idx + 1].split(",") if s.strip()}

    def maybe(name: str, loc: Vector, tgt: Vector, scale: float) -> None:
        if only_set is not None and name not in only_set:
            return
        render_shot(scene, cam_obj, cam_data, OUT_DIR / f"{name}.png", loc, tgt, scale)

    # 1-5: Full-body 1.95 m T-pose studio views
    cf = Vector((0.0, 0.0, 0.99))
    maybe("front", cf + Vector((0.0, -4.4, 0.0)), cf, 2.24)
    maybe("three_quarter", cf + Vector((-1.78, -3.95, 0.16)), cf, 2.18)
    maybe("left", cf + Vector((4.0, 0.0, 0.0)), cf, 2.16)
    maybe("right", cf + Vector((-4.0, 0.0, 0.0)), cf, 2.16)
    maybe("back", cf + Vector((0.0, 4.4, 0.0)), cf, 2.24)

    # 6: Closeup chest shells / RIGHT carabiner / LEFT radio handset+PTT / ballistic collar vs 01 mask!
    t6 = Vector((0.0, -0.10, 1.46))
    maybe("closeup_chest_shells_comms_collar", t6 + Vector((-0.18, -1.65, 0.08)), t6, 0.62)

    # 7: Closeup back drag handle / Velcro ID / 5 MOLLE rows / coiled cord / 2 Fastex pouches!
    t7 = Vector((0.0, 0.12, 1.38))
    maybe("closeup_back_handle_molle_cord_pouches", t7 + Vector((0.16, 1.65, 0.12)), t7, 0.72)

    # 8: Closeup LEFT (+X) pauldron + Velcro + bicep strap + posterior elbow pad + twin straps!
    t8 = Vector((0.40, 0.02, 1.56))
    maybe("closeup_left_pauldron_elbow", t8 + Vector((0.12, 1.35, 0.22)), t8, 0.56)

    # 9: Closeup contoured MOLLE ballistic groin flap clearing 02 thighs & fly!
    t9 = Vector((0.0, -0.10, 0.96))
    maybe("closeup_groin_flap", t9 + Vector((-0.36, -1.50, 0.06)), t9, 0.52)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
