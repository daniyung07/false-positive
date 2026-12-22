---
name: nedo-blender-cloth
description: Headless Blender 5.3.1 offline cloth & garment baking workflow using Ni-zav/nedo-blender v1.6.2 (Native C99 + AVX2/FMA Linux x64, zero CUDA/PyTorch) for FALSE POSITIVE Always-On UHD props, hero garment Shape Keys, and Blender cinema shots.
---
# NeDO Offline Cloth Baking in Blender 5.3.1 (`Ni-zav/nedo-blender` v1.6.2)

> **Nano Banana First (Mandatory — User Rule 2026-12-22):** Before designing, modeling, re-texturing, lighting, scripting VFX/audio visuals, rigging, building UI screens, or expanding biomes/terrains, **ALWAYS call Nano Banana (`generate_image`) first** to produce a grounded visual reference image matching the target aesthetic. Use Nano Banana outputs strictly as (a) visual design/pose/layout references and (b) 2D film-matte backdrops for sky, flat facades, and far skylines — **NEVER** project 2D images onto curved 3D foreground meshes.

> **Why Offline Baking:** FALSE POSITIVE runs Always-On UHD on **Android WebGL2 (`WebGLRenderer`, `precision: 'highp'`)** and Desktop WebGPU at `<= 100` draw calls. Baking penetration-free **NeDO + Divide-and-Truncate (DAT)** cloth offline in Blender 5.3.1 produces realistic multi-layer drapes, folds, and Shape Key caches with **0 ms runtime cloth CPU/GPU cost on mobile**.

---

## 1. Installed Toolchain & Licensing Guardrail

- **Extension:** `Ni-zav/nedo-blender` v1.6.2 (`nedo_sim-1.6.2-linux-x64.zip`, SHA-256 `c7233fca124e71e67f912d57eb65d4d8ec9ba82da0351d3e1b2c9725017d345c`) installed in `/home/antigravity/.config/blender/5.3/extensions/user_default/nedo_sim/`.
- **Native Backend:** `nedo_blender_native` (`cp311-abi3` Stable ABI wheel) loads cleanly under Blender 5.3.1 (Python 3.13) as `Native C99 + Pthread Multi-Core + AVX2/FMA GEMM` (zero PyTorch/CUDA needed; automatic NumPy fallback).
- **Licensing Caveat (`zhojyu/nedo#3`):** Upstream NeDO solver code is **Apache-2.0** and `nedo-blender` is **GPL-3.0-or-later**, **but the bundled pretrained weights (`weights/nedo_2026_12_05.npz` from `checkpoints/2026-12-05.pt`) are non-commercial / research-only** (trained on VTO-Dataset / AMASS / SMPL). Before any commercial release, retrain clean weights (~98 min on 1 GPU) and convert offline via `scripts/convert_weights.py` (`allow_pickle=False` `.npz`), pointing `scene.nedo_scene.weights_path` to the commercial `.npz`.

---

## 2. Exact Headless Blender 5.3.1 Python API

Always follow `LESSONS_LEARNED.md §4` (**strictly 1 Blender process** at a time, `nice -n 10`, `/home/antigravity/tools/blender5/blender`, `AgX` / `None`, `sys.stdout.flush(); os._exit(0)`).

```python
import bpy, addon_utils

# CRITICAL: Enable AFTER any read_factory_settings() call!
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("bl_ext.user_default.nedo_sim", default_set=False, persistent=False)
from bl_ext.user_default.nedo_sim.core import native_bridge
from bl_ext.user_default.nedo_sim.bridge.session import get_session

print(native_bridge.get_active_backend_status(True))
# -> ('Native C99 + Pthread Multi-Core + AVX2/FMA GEMM', True, '')

# Mark Collider (armature modifier may remain active!)
body_obj.nedo_obj.role = "COLLIDER"

# Mark Cloth
cloth_obj.nedo_obj.role = "CLOTH"
cloth_obj.nedo_obj.cloth_preset = "CANVAS"   # COTTON, SILK, CHIFFON, DENIM, LEATHER, CANVAS, CUSTOM
cloth_obj.nedo_obj.pin_group = "TopPin"      # Vertex group (weight >= 0.5 pinned)
cloth_obj.nedo_obj.pin_target_object = body_obj  # Optional animated body mesh driver
cloth_obj.nedo_obj.pin_mode = "HARD"         # HARD or ATTACH (+ attachment_stiffness)

# Scene Solver & DAT Settings
ns = bpy.context.scene.nedo_scene
ns.quality_preset = "CUSTOM"                 # LIVE (4x5), BALANCED (6x8), HIGH (10x15), CUSTOM
ns.substeps = 4                              # 4-6 for static drapes, 6-10 for fast animated characters
ns.iterations = 6                            # 6-8 standard, 15+ for high-velocity breakdance/sprint
ns.enable_self_collision = True
ns.enable_dat = True                         # Divide-and-Truncate zero self-intersection
ns.enable_joint_body_dat = True              # Face/edge cloth-collider DAT
ns.bake_mode = "SHAPE_KEYS"                  # SHAPE_KEYS or POINT_CACHE (.pc2)
ns.bake_start = 1
ns.bake_end = 26

frames, secs = get_session().bake_timeline(bpy.context, 1, 26)
```

---

## 3. Performance & Visual Quality Laws (2-vCPU VM)

1. **Simulate Medium Quad Grids + Subsurf Post-Bake:** On a 2-vCPU VM, keep draped prop cloth meshes at `~400–650` verts (`24×18` quads) with **un-beveled low-poly proxy colliders** (`+1.2 cm` padding), bake with `4 substeps × 6 iters + DAT` (~`15–30s`), then apply `SUBSURF` level 1 **after** baking (~`3,000+` silky-smooth tris, zero crate poke-through). Avoid high-density `1,000+` vert sheets colliding against dense beveled boxes during CPU DAT checks.
2. **Never Overlap Starting Pose:** Ensure initial garment/tarp vertices sit `>= 1.5–3.0 cm` clear of collider surfaces at Frame 1 — DAT cannot untangle an already-penetrating Frame 1 pose.
3. **Single-Material Instanced Prop Export (`1 DC`):** Pack rail/crates + cloth onto one shared UV atlas (`1024px` WebP albedo, `512px` OpenGL `+Y` normal, `512px` ORM with metallic steel/grommets in B channel and cloth roughness in G channel), freeze the settled Shape Key frame into base mesh coordinates, join into **1 mesh**, set `doubleSided: true`, and compress via `@gltf-transform/core` (`EXT_meshopt_compression` + `EXT_texture_webp` + `KHR_mesh_quantization`, target `<= 120 KB`).
4. **Fast Headless EEVEE Proofs:** Set `scene.eevee.taa_render_samples = 16` (`AgX`, `look="None"`) for crisp ~`18s` llvmpipe studio proofs (vs ~`94s` at default 64 samples).
5. **Naked-Body First Hero Dressing (`blender-fps-rig-anim-pipeline` §3a):** Always rig and verify the **unclothed anatomical base body** first, then dress it layer-by-layer (innerwear → pants/shirt → outer coat/jacket) using a `~0.18` decimated armature-deformed copy of that naked body as `COLLIDER` + `pin_target_object` with `Pin Group` + `Joint Body DAT` + `SHAPE_KEYS`. Add `SUBSURF`/`SOLIDIFY` **after** baking. For Three.js GLBs, transfer vertex groups from the verified naked body via Blender `Data Transfer` (`Nearest Face Interpolated`) and delete fully occluded inner body faces before Meshopt + WebP compression.
