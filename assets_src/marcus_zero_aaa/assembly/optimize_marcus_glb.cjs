#!/usr/bin/env node
/**
 * Local offline glTF-Transform optimizer for Marcus Zero AAA (Zero network calls).
 * CommonJS so NODE_PATH=assets_src/marcus_zero_aaa/tools/node_modules resolves cleanly.
 */
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const { NodeIO } = require('@gltf-transform/core');
const { ALL_EXTENSIONS, EXTTextureWebP, EXTMeshoptCompression } = require('@gltf-transform/extensions');
const { dedup, prune, reorder } = require('@gltf-transform/functions');
const { MeshoptEncoder, MeshoptDecoder } = require('meshoptimizer');
const sharp = require('sharp');

const args = process.argv.slice(2);
const positional = args.filter((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--')));
const [input, output] = positional;
if (!input || !output) {
  console.error('Usage: optimize_marcus_glb.cjs <input.glb> <output.glb> [--max-tex 1024] [--quality 82] [--normal-quality 86]');
  process.exit(2);
}

function getFlag(name, fallback) {
  const idx = args.indexOf(name);
  return idx >= 0 && args[idx + 1] ? Number(args[idx + 1]) : fallback;
}

const maxTex = getFlag('--max-tex', 1024);
const colorQuality = getFlag('--quality', 82);
const normalQuality = getFlag('--normal-quality', 86);

function sha256(arr) {
  if (!arr) return 'none';
  return createHash('sha256').update(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength)).digest('hex').slice(0, 16);
}

async function main() {
  await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
  const io = new NodeIO()
    .registerExtensions(ALL_EXTENSIONS)
    .registerDependencies({
      'meshopt.encoder': MeshoptEncoder,
      'meshopt.decoder': MeshoptDecoder,
    });

  const doc = await io.read(input);
  const root = doc.getRoot();

  const skinBefore = root.listSkins()[0];
  const jointsBefore = skinBefore ? skinBefore.listJoints().map((j) => j.getName()) : [];
  const ibmBefore = skinBefore ? skinBefore.getInverseBindMatrices()?.getArray() : null;
  const ibmHashBefore = sha256(ibmBefore);

  // Enforce sheen = 0 on every exported material
  for (const mat of root.listMaterials()) {
    const sheen = mat.getExtension('KHR_materials_sheen');
    if (sheen) mat.setExtension('KHR_materials_sheen', null);
  }

  // Run safe rigged transforms FIRST (NO simplify, NO join, NO flatten, NO quantize!)
  await doc.transform(
    dedup(),
    prune({ keepAttributes: true, keepLeaves: true, keepSolidTextures: true }),
    reorder({ encoder: MeshoptEncoder, target: 'size' }),
  );

  // Classify textures into normal/ORM vs color AFTER dedup
  const dataTexSet = new Set();
  for (const mat of root.listMaterials()) {
    const nt = mat.getNormalTexture();
    if (nt) dataTexSet.add(nt);
    const mrt = mat.getMetallicRoughnessTexture();
    if (mrt) dataTexSet.add(mrt);
    const oct = mat.getOcclusionTexture();
    if (oct) dataTexSet.add(oct);
  }

  const allTextures = root.listTextures();
  let totalTexKb = 0;
  const prop512Hints = ['hardware', 'velcro', 'stitch', 'zipper', 'buckle', 'webbing', 'molle', 'strap', 'foam', 'rubber', 'lace', 'chincup', 'midsole'];
  for (const tex of allTextures) {
    const imgBuf = tex.getImage();
    if (!imgBuf) continue;
    const isData = dataTexSet.has(tex);
    const meta = await sharp(Buffer.from(imgBuf)).metadata();
    const tName = (tex.getName() || '').toLowerCase();
    const heroMax = getFlag('--hero-max-tex', maxTex);
    let cap = maxTex;
    if (tName.includes('glove_shell') || tName.includes('pants_ripstop') || tName.includes('head_')) {
      cap = heroMax;
    } else if (prop512Hints.some((h) => tName.includes(h)) && !tName.includes('boot_rubber')) {
      cap = Math.min(maxTex, 512);
    }
    const targetW = Math.min(meta.width || cap, cap);
    const targetH = Math.min(meta.height || cap, cap);
    let pipe = sharp(Buffer.from(imgBuf)).resize(targetW, targetH, { fit: 'inside', withoutEnlargement: true });
    if (isData) {
      pipe = pipe.webp({ quality: normalQuality, smartSubsample: false });
    } else {
      pipe = pipe.webp({ quality: colorQuality, alphaQuality: 92 });
    }
    const outBuf = await pipe.toBuffer();
    tex.setImage(new Uint8Array(outBuf));
    tex.setMimeType('image/webp');
    totalTexKb += outBuf.byteLength / 1024;
  }

  // Register EXT_texture_webp + EXT_meshopt_compression (FILTER mode keeps 1 shared Skin & exact IBM SHA256!)
  doc.createExtension(EXTTextureWebP).setRequired(true);
  doc.createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });

  const skinAfter = root.listSkins()[0];
  const jointsAfter = skinAfter ? skinAfter.listJoints().map((j) => j.getName()) : [];
  const ibmAfter = skinAfter ? skinAfter.getInverseBindMatrices()?.getArray() : null;
  const ibmHashAfter = sha256(ibmAfter);

  await io.write(output, doc);

  const inMB = (fs.statSync(input).size / 1048576).toFixed(2);
  const outMB = (fs.statSync(output).size / 1048576).toFixed(2);
  const meshes = root.listMeshes();
  const prims = meshes.reduce((a, m) => a + m.listPrimitives().length, 0);
  const totalVerts = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + (p.getAttribute('POSITION')?.getCount() || 0), 0), 0);
  const totalTris = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + ((p.getIndices()?.getCount() || 0) / 3), 0), 0);
  const hasHeadTop = jointsAfter.some((n) => n.endsWith('HeadTop_End'));
  const ctrlJoints = jointsAfter.filter((n) => n.includes('CTRL_'));

  const report = {
    input,
    output,
    input_mb: Number(inMB),
    output_mb: Number(outMB),
    max_tex: maxTex,
    hero_max_tex: getFlag('--hero-max-tex', maxTex),
    color_quality: colorQuality,
    normal_quality: normalQuality,
    total_tex_mb: Number((totalTexKb / 1024).toFixed(2)),
    meshes: meshes.length,
    primitives: prims,
    materials: root.listMaterials().length,
    textures: allTextures.length,
    vertices: totalVerts,
    triangles: Math.round(totalTris),
    skins_count: root.listSkins().length,
    joints_before: jointsBefore.length,
    joints_after: jointsAfter.length,
    has_headtop_end: hasHeadTop,
    ctrl_joints: ctrlJoints,
    ibm_sha256_before: ibmHashBefore,
    ibm_sha256_after: ibmHashAfter,
    ibm_unchanged: ibmHashBefore === ibmHashAfter,
    extensions_required: root.listExtensionsRequired().map((e) => e.extensionName),
    extensions_used: root.listExtensionsUsed().map((e) => e.extensionName),
  };
  console.log(JSON.stringify(report, null, 2));

  if (report.skins_count !== 1 || jointsAfter.length !== 53 || !hasHeadTop || ctrlJoints.length > 0 || !report.ibm_unchanged) {
    console.error('[optimize_marcus_glb] RIG INTEGRITY CHECK FAILED!');
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
