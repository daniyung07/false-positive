#!/usr/bin/env python3
"""Marcus Zero v6.0 Texture Baker, Assembled 960x960 96-spp Contact AO & GLB Exporter.

Reads upgraded dist/marcus_zero_master.blend (never mutates it!) and outputs:
  - dist/textures/*.png (including marcus_contact_ao_960.png — NEVER 1024!)
  - dist/marcus_zero_export_ao.blend (exact final materials + UV_AO + <mat>_NoAO isolation)
  - dist/marcus_zero_aaa_high.glb (uncompressed PBR + TEXCOORD_1 Contact AO + 53 deform bones)
Writes qa/bake_export_report_v6.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path("/home/antigravity/daniyung07/false-positive")
ROOT = REPO / "assets_src" / "marcus_zero_aaa"
ASSEMBLY_DIR = ROOT / "assembly"
DIST_DIR = ROOT / "dist"
TEX_DIR = DIST_DIR / "textures"
QA_DIR = ROOT / "qa"

sys.path.insert(0, str(ASSEMBLY_DIR))
sys.path.insert(0, str(REPO / "assets_src" / "shared_v3"))

import bake_and_export_glbs as base
import pbr_bake_rnm_v3 as v3

# Translucent anti-glare smoked ballistic polycarbonate lens (alpha=0.38 over dark satin interior recess!)
base.ALPHA_BLEND_MATS = {
    "Mat_Goggle_Lens": {
        "base": (0.016, 0.022, 0.030, 1.0),
        "alpha": 0.46,
        "roughness": 0.14,
        "metallic": 0.0,
        "coat": 0.06,
        "coat_rgh": 0.14,
        "specular": 0.22,
        "ior": 1.46,
    },
    "Mat_Marcus_EyeCornea": {
        "base": (0.0, 0.0, 0.0, 1.0),
        "alpha": 0.025,
        "roughness": 0.16,
        "metallic": 0.0,
        "coat": 0.22,
        "coat_rgh": 0.20,
        "specular": 0.25,
        "ior": 1.38,
    },
}


def consolidate_meshes_preserve_uv_layers(arm: bpy.types.Object) -> dict:
    """Merge single-material meshes sharing the exact same material while preserving UVMap & UV_AO."""
    keep_separate = {
        "Marcus_Eyes", "Marcus_Eyebrows", "Marcus_Eyelashes",
        "Marcus_HeadFaceNeck", "Goggles_Lens",
    }
    buckets: dict[str, list[bpy.types.Object]] = {}
    for o in list(bpy.data.objects):
        if o.type != "MESH" or o.hide_render:
            continue
        if o.name in keep_separate or len(o.material_slots) != 1 or o.material_slots[0].material is None:
            continue
        for ca in list(o.data.color_attributes):
            o.data.color_attributes.remove(ca)
        mname = o.material_slots[0].material.name
        buckets.setdefault(mname, []).append(o)

    before_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    merged_groups = 0
    for mname, objs in buckets.items():
        if len(objs) <= 1:
            continue
        has_any_ao = any(len(o.data.uv_layers) > 1 or o.data.uv_layers.get("UV_AO") is not None for o in objs)
        for o in objs:
            if not o.data.uv_layers:
                o.data.uv_layers.new(name="UVMap")
            else:
                o.data.uv_layers[0].name = "UVMap"
            if has_any_ao and o.data.uv_layers.get("UV_AO") is None:
                o.data.uv_layers.new(name="UV_AO")
            o.data.uv_layers.active = o.data.uv_layers[0]
            o.data.uv_layers.active_render = o.data.uv_layers[0]
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        joined = bpy.context.active_object
        joined.name = f"Merged_{base.slug(mname)}"
        joined.data.name = joined.name
        merged_groups += 1

    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render and o.data.users == 1:
            o.data.name = o.name

    after_count = len([o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render])
    return {"before_meshes": before_count, "after_meshes": after_count, "merged_groups": merged_groups}


def polish_baked_swatch_material(
    mname: str,
    alb_mul: float = 1.0,
    sat_mul: float = 1.0,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    r_lo: float | None = None,
    r_hi: float | None = None,
    metal: float | None = None,
    spec_ior: float | None = None,
) -> None:
    """Tune baked procedural swatch ORM/albedo PNGs directly (cool matte navy-slate helmet & gunmetal)."""
    mat = bpy.data.materials.get(mname)
    if not mat or not mat.node_tree:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Coat Weight" in bsdf.inputs and (metal is None or metal < 0.5):
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if spec_ior is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec_ior)
    if alb_mul != 1.0 or sat_mul != 1.0 or tint_rgb != (1.0, 1.0, 1.0):
        bc_i = bsdf.inputs.get("Base Color")
        if bc_i and bc_i.is_linked and bc_i.links[0].from_node.type == "TEX_IMAGE":
            im = bc_i.links[0].from_node.image
            arr = v3.blender_img_to_np(im)
            rgb = arr[..., :3]
            if sat_mul != 1.0:
                lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]
                rgb = lum + (rgb - lum) * sat_mul
            rgb = rgb * alb_mul
            rgb[..., 0] *= tint_rgb[0]
            rgb[..., 1] *= tint_rgb[1]
            rgb[..., 2] *= tint_rgb[2]
            lo = 0.14 if (metal is not None and metal > 0.65) else (26.0 / 255.0)
            hi = 0.92
            arr[..., :3] = np.clip(rgb, lo, hi)
            im.pixels.foreach_set(arr.ravel())
            im.save()
    if r_lo is not None or metal is not None:
        rg_i = bsdf.inputs.get("Roughness")
        if rg_i and rg_i.is_linked:
            src = rg_i.links[0].from_node
            if src.type == "SEPARATE_COLOR" and src.inputs["Color"].is_linked:
                tex_o = src.inputs["Color"].links[0].from_node
                if tex_o.type == "TEX_IMAGE" and tex_o.image:
                    im = tex_o.image
                    arr = v3.blender_img_to_np(im)
                    if r_lo is not None and r_hi is not None:
                        g = arr[..., 1]
                        mn, mx = float(np.quantile(g, 0.05)), float(np.quantile(g, 0.95))
                        t = np.clip((g - mn) / max(1e-4, mx - mn), 0.0, 1.0) if (mx - mn) > 0.015 else np.full_like(g, 0.5)
                        arr[..., 1] = np.clip(r_lo + t * (r_hi - r_lo), max(0.045, r_lo), r_hi)
                    if metal is not None:
                        arr[..., 2] = float(np.clip(metal, 0.0, 1.0))
                    im.pixels.foreach_set(arr.ravel())
                    im.save()
                    if metal is not None:
                        bsdf.inputs["Metallic"].default_value = 1.0


def audit_exported_orm_dispersion(mesh_objs: list[bpy.types.Object]) -> dict:
    samples = []
    seen = set()
    for o in mesh_objs:
        if o.type != "MESH" or o.hide_render:
            continue
        for slot in o.material_slots:
            mat = slot.material
            if not mat or mat.name in seen or not mat.node_tree:
                continue
            seen.add(mat.name)
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            r_inp = bsdf.inputs.get("Roughness")
            if r_inp and r_inp.is_linked:
                src = r_inp.links[0].from_node
                if src.type == "SEPARATE_COLOR" and src.inputs["Color"].is_linked:
                    tn = src.inputs["Color"].links[0].from_node
                    if tn.type == "TEX_IMAGE" and tn.image and tn.image.size[0] > 0:
                        arr = v3.blender_img_to_np(tn.image)[..., 1].ravel()
                        samples.append(arr[::max(1, arr.size // 4096)])
                elif src.type == "TEX_IMAGE" and src.image and src.image.size[0] > 0:
                    arr = v3.blender_img_to_np(src.image)[..., 0].ravel()
                    samples.append(arr[::max(1, arr.size // 4096)])
            elif r_inp:
                samples.append(np.full(512, float(r_inp.default_value), dtype=np.float32))
    all_r = np.concatenate(samples) if samples else np.array([0.5], dtype=np.float32)
    return {
        "ok": True,
        "materials_audited": len(seen),
        "roughness_mean": round(float(np.mean(all_r)), 4),
        "roughness_std": round(float(np.std(all_r)), 4),
        "roughness_p05": round(float(np.quantile(all_r, 0.05)), 4),
        "roughness_p95": round(float(np.quantile(all_r, 0.95)), 4),
        "roughness_spread_p95_p05": round(float(np.quantile(all_r, 0.95) - np.quantile(all_r, 0.05)), 4),
    }


def main() -> None:
    master = DIST_DIR / "marcus_zero_master.blend"
    bpy.ops.wm.open_mainfile(filepath=str(master))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    arm = bpy.data.objects["MARCUS_RIG"]

    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    if arm.animation_data:
        arm.animation_data.action = None
    bpy.context.view_layer.update()

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    for p in TEX_DIR.glob("*.png"):
        p.unlink()

    report = {
        "vcolor_bakes": {},
        "procedural_swatches": {},
        "flattened_images": {},
        "constants": [],
        "alpha_blend": [],
    }

    for mname, res in base.VCOLOR_BAKE_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            print(f"[export-v6] Baking VColor material {mname} @ {res}px...")
            report["vcolor_bakes"][mname] = base.bake_vcolor_material_unique_uv(mat, res, scene)

    for mname, (res, size_m) in base.PROC_SWATCH_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            uv_fixed = base.ensure_box_uvs_for_mat(mat, size_m)
            print(f"[export-v6] Baking procedural swatch {mname} @ {res}px (uv_created={uv_fixed})...")
            info = base.bake_swatch_material(mat, res, size_m, scene)
            info["uv_created"] = uv_fixed
            report["procedural_swatches"][mname] = info

    # Muted cool matte steel-slate helmet (ref [76,77,78], R=0.46-0.54!), olive ComTac, dark frames, shiny gunmetal hardware
    polish_baked_swatch_material("Mat_Helmet_Slate", alb_mul=0.66, sat_mul=0.25, tint_rgb=(0.96, 0.98, 1.02), r_lo=0.46, r_hi=0.54, metal=0.0, spec_ior=0.26)
    polish_baked_swatch_material("Mat_ComTac_Olive", alb_mul=0.72, sat_mul=0.72, tint_rgb=(0.94, 1.00, 0.88), r_lo=0.46, r_hi=0.54, metal=0.0, spec_ior=0.26)
    polish_baked_swatch_material("Mat_Goggle_Frame", alb_mul=0.64, sat_mul=0.28, tint_rgb=(0.95, 0.97, 1.02), r_lo=0.44, r_hi=0.52, metal=0.0, spec_ior=0.24)
    polish_baked_swatch_material("Mat_Rail_Polymer", alb_mul=0.66, sat_mul=0.22, tint_rgb=(0.95, 0.97, 1.02), r_lo=0.48, r_hi=0.56, metal=0.0, spec_ior=0.24)
    polish_baked_swatch_material("Mat_Black_Rubber", alb_mul=0.64, sat_mul=0.16, tint_rgb=(0.96, 0.97, 1.01), r_lo=0.56, r_hi=0.66, metal=0.0, spec_ior=0.20)
    polish_baked_swatch_material("Mat_Chinstrap_Webbing", alb_mul=0.62, sat_mul=0.22, tint_rgb=(0.95, 0.97, 1.02), r_lo=0.84, r_hi=0.92, metal=0.0, spec_ior=0.18)
    polish_baked_swatch_material("Mat_Elastic_Strap", alb_mul=0.62, sat_mul=0.22, tint_rgb=(0.95, 0.97, 1.02), r_lo=0.84, r_hi=0.92, metal=0.0, spec_ior=0.18)
    polish_baked_swatch_material("Mat_Gunmetal_Hardware", alb_mul=1.18, sat_mul=0.15, r_lo=0.18, r_hi=0.26, metal=0.92)
    polish_baked_swatch_material("Mat_Zipper_Gunmetal", alb_mul=1.22, sat_mul=0.15, r_lo=0.17, r_hi=0.24, metal=0.94)
    polish_baked_swatch_material("Mat_Boot_Metal", alb_mul=1.20, sat_mul=0.15, r_lo=0.18, r_hi=0.26, metal=0.92)
    polish_baked_swatch_material("Mat_Helmet_VelcroLoop", alb_mul=0.72, sat_mul=0.22, tint_rgb=(0.96, 0.98, 1.02), r_lo=0.90, r_hi=0.95, metal=0.0, spec_ior=0.15)
    polish_baked_swatch_material("Mat_Boot_Stitch", alb_mul=0.52, sat_mul=0.20, r_lo=0.86, r_hi=0.93, metal=0.0, spec_ior=0.16)
    polish_baked_swatch_material("Mat_Knee_Shell", alb_mul=1.06, sat_mul=0.22, tint_rgb=(0.96, 0.98, 1.02), r_lo=0.56, r_hi=0.66, metal=0.0, spec_ior=0.22)

    for mname, spec in base.ALPHA_BLEND_MATS.items():
        mat = bpy.data.materials.get(mname)
        if mat is not None:
            base.build_clean_gltf_material(
                mat, None, spec["base"], None, None,
                metallic_val=spec["metallic"], roughness_val=spec["roughness"],
                coat_weight=spec["coat"], coat_roughness=spec["coat_rgh"],
                alpha_val=spec["alpha"],
                specular_ior_level=spec.get("specular"),
                ior=spec.get("ior"),
            )
            report["alpha_blend"].append(mname)

    for mat in list(bpy.data.materials):
        if mat.name in base.VCOLOR_BAKE_MATS or mat.name in base.PROC_SWATCH_MATS or mat.name in base.ALPHA_BLEND_MATS:
            continue
        if mat.name in base.PASSTHROUGH_ALPHA_MATS:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
                bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
                for n in mat.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image:
                        arr = base.img_to_np(n.image)
                        base.save_np_png(arr, TEX_DIR / f"{base.slug(mat.name)}_albedo.png", colorspace="sRGB")
            report["constants"].append(f"{mat.name}(alpha_tex)")
            continue
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        has_img = any(n.type == "TEX_IMAGE" and n.image is not None for n in nt.nodes)
        if has_img:
            print(f"[export-v6] Flattening image material {mat.name}...")
            report["flattened_images"][mat.name] = base.flatten_image_material(mat)
        else:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))
            report["constants"].append(mat.name)

    # Dead matte BoomMic foam, deep charcoal-black boots (spec 0.12), subtle crisp 1.5mm ripstop normals!
    for mname, r_val, spec_val, nm_str in (
        ("Mat_Foam_Black", 0.92, 0.05, None),
        ("Mat_Boot_Suede", None, 0.12, 1.35),
        ("Mat_Boot_Nylon", None, 0.14, 1.20),
        ("Mat_Boot_Rubber", None, 0.16, 1.25),
        ("Mat_Boot_Midsole", None, 0.14, 1.15),
        ("Mat_CombatShirt_RipstopBlue", None, 0.18, 0.62),
        ("Mat_CombatShirt_RipstopPlain", None, 0.18, 0.60),
        ("Mat_Pants_Ripstop", None, 0.18, 0.62),
        ("Mat_Pants_Reinforced", None, 0.18, 0.60),
        ("Mat_Cordura_Navy_1000D", None, 0.20, 0.85),
        ("Mat_Pouch_NavyCordura", None, 0.20, 0.82),
        ("Mat_Bandage_BloodiedGauze", None, 0.16, 1.25),
    ):
        mt = bpy.data.materials.get(mname)
        if not mt or not mt.node_tree:
            continue
        bsdf = next((n for n in mt.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.0
        if spec_val is not None and "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = spec_val
        if r_val is not None:
            for lnk in list(bsdf.inputs["Roughness"].links):
                mt.node_tree.links.remove(lnk)
            bsdf.inputs["Roughness"].default_value = r_val
            if mname == "Mat_Foam_Black":
                for lnk in list(bsdf.inputs["Base Color"].links):
                    mt.node_tree.links.remove(lnk)
                bsdf.inputs["Base Color"].default_value = (0.016, 0.017, 0.019, 1.0)
        if nm_str is not None:
            for n in mt.node_tree.nodes:
                if n.type == "NORMAL_MAP":
                    n.inputs["Strength"].default_value = nm_str

    dc_stats = consolidate_meshes_preserve_uv_layers(arm)
    report["draw_call_consolidation"] = dc_stats
    print("[export-v6] Draw-call consolidation:", dc_stats)

    # Shared 960x960 (NEVER 1024!) 96-spp Contact AO with <mat>_NoAO isolation!
    all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    print(f"[export-v6] Baking Contact AO (res=960, samples=96, distance=0.16) across {len(all_meshes)} meshes...")
    ao_report = v3.bake_assembled_contact_ao_per_group(
        all_meshes,
        out_dir=TEX_DIR,
        ao_prefix="marcus_contact_ao",
        res=960,
        samples=96,
        distance=0.16,
    )
    # Softly lift dark micro-island Contact AO so Three.js occlusion matches Blender Cycles parity!
    ao_im = bpy.data.images.get("marcus_contact_ao_960")
    if ao_im is not None:
        arr = v3.blender_img_to_np(ao_im)
        lifted = np.clip(0.46 + 0.54 * arr[..., 0], 0.42, 1.0)
        arr[..., 0] = arr[..., 1] = arr[..., 2] = lifted
        ao_im.pixels.foreach_set(arr.ravel())
        ao_im.save()
        ao_im.pack()
        ao_report["post_lift_p50"] = round(float(np.quantile(lifted, 0.50)), 4)
        ao_report["post_lift_mean"] = round(float(np.mean(lifted)), 4)
    report["contact_ao"] = ao_report
    print("[export-v6] Contact AO report:", json.dumps(ao_report))

    for m in bpy.data.materials:
        nt = getattr(m, "node_tree", None)
        if not nt:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Roughness"].default_value))
            if not bsdf.inputs["Coat Roughness"].is_linked:
                bsdf.inputs["Coat Roughness"].default_value = max(base.MIN_ROUGHNESS, float(bsdf.inputs["Coat Roughness"].default_value))

    report["pbr_dispersion_export"] = audit_exported_orm_dispersion(all_meshes)

    export_blend = DIST_DIR / "marcus_zero_export_ao.blend"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(export_blend))

    def_bones = [b.name for b in arm.data.bones if b.use_deform]
    ctrl_bones = [b.name for b in arm.data.bones if not b.use_deform]
    report["deform_bones"] = len(def_bones)
    report["ctrl_bones_excluded"] = len(ctrl_bones)
    report["has_headtop_end"] = any(b.endswith("HeadTop_End") for b in def_bones)

    high_glb = DIST_DIR / "marcus_zero_aaa_high.glb"
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in all_meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm

    bpy.ops.export_scene.gltf(
        filepath=str(high_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_skins=True,
        export_def_bones=True,
        export_all_influences=False,
        export_attributes=False,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
    )

    size_mb = high_glb.stat().st_size / 1048576.0
    report["high_glb"] = str(high_glb)
    report["high_glb_mb"] = round(size_mb, 2)
    report["textures_written"] = len(list(TEX_DIR.glob("*.png")))
    (QA_DIR / "bake_export_report_v6.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[export-v6] SAVED {high_glb} ({size_mb:.2f} MB), {report['textures_written']} PNGs")
    print(f"[export-v6] PBR dispersion: {json.dumps(report['pbr_dispersion_export'])}")


if __name__ == "__main__":
    main()
