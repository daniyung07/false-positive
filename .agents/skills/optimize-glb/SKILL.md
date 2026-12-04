---
name: optimize-glb
description: Compress raw GLB/FBX-exported 3D models with Meshopt and KTX2 (ETC1S albedo + UASTC normal/ORM) to meet FALSE POSITIVE VRAM and polygon budgets.
---

# Optimize GLB Pipeline

1. Ensure `gltf-transform` and `ktx` (KTX-Software v4.4.0+) are installed on `PATH`.
2. For playable survivors and zombies (15k-35k tris, 1K textures):
```bash
gltf-transform optimize raw_actor.glb opt_actor.glb \
  --compress meshopt --meshopt-level high \
  --texture-compress ktx2 --texture-size 1024 \
  --resample true --prune true --weld true --join true
```
3. For heavy environment props like Sector 7 freight railcars (target ~11.5k tris):
```bash
gltf-transform optimize raw_railcar.glb opt_railcar.glb \
  --simplify true --simplify-ratio 0.03 \
  --compress meshopt --meshopt-level high \
  --texture-compress ktx2 --texture-size 1024
```
4. Verify draw calls (`<= 100` active scene) and texture VRAM (`<= 200 MB` Balanced / `<= 100 MB` Cool).
