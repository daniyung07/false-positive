#!/usr/bin/env node
/**
 * Local offline glTF-Transform optimizer for #05 Jax 'Rhino' Okafor AAA (Zero network calls).
 * Reuses NODE_PATH=assets_src/marcus_zero_aaa/tools/node_modules cleanly.
 * Runs dedup + prune + reorder + EXTMeshoptCompression(FILTER) + EXT_texture_webp.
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
  console.error('Usage: optimize_jax_glb.cjs <input.glb> <output.glb> [--max-tex 1024] [--hero-max-tex 1024] [--quality 84] [--normal-quality 88]');
  process.exit(2);
}

function getFlag(name, fallback) {
  const idx = args.indexOf(name);
  return idx >= 0 && args[idx + 1] ? Number(args[idx + 1]) : fallback;
}

const maxTex = getFlag('--max-tex', 1024);
const heroMaxTex = getFlag('--hero-max-tex', maxTex);
const colorQuality = getFlag('--quality', 84);
const normalQuality = getFlag('--normal-quality', 88);

function sha256Full(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

function sha256Arr(arr) {
  if (!arr) return 'none';
  return createHash('sha256').update(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength)).digest('hex');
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
  const ibmHashBefore = sha256Arr(ibmBefore);

  // Enforce sheen = 0 on every exported material
  for (const mat of root.listMaterials()) {
    const sheen = mat.getExtension('KHR_materials_sheen');
    if (sheen) mat.setExtension('KHR_materials_sheen', null);
  }

  await doc.transform(
    dedup(),
    prune({ keepAttributes: true, keepLeaves: true, keepSolidTextures: true }),
    reorder({ encoder: MeshoptEncoder, target: 'size' }),
  );

  // Classify textures into data (normal/ORM) vs color AFTER dedup
  const dataTexSet = new Set();
  for (const mat of root.listMaterials()) {
    const nt = mat.getNormalTexture();
    if (nt) dataTexSet.add(nt);
    const mrt = mat.getMetallicRoughnessTexture();
    if (mrt) dataTexSet.add(mrt);
    const oct = mat.getOcclusionTexture();
    if (oct) dataTexSet.add(oct);
  }

  const heroHints = [
    'urbancamo', 'helmetshell', 'gasmaskrubber', 'balaclava',
    'vest_cordura', 'vest_molle', 'pauldroncamo', 'olive_cordura',
    'bootleather', 'greavepolymer', 'vibramrubber', 'glove_leather',
    'glove_knuckle', 'eyeiris',
  ];
  const prop512Hints = [
    'button', 'hardware', 'carabiner', 'shellbrass', 'shellcrimson',
    'velcro', 'grommet', 'polymer', 'foamseal',
  ];

  const allTextures = root.listTextures();
  let totalTexKb = 0;
  for (const tex of allTextures) {
    const imgBuf = tex.getImage();
    if (!imgBuf) continue;
    const isData = dataTexSet.has(tex);
    const meta = await sharp(Buffer.from(imgBuf)).metadata();
    const tName = (tex.getName() || '').toLowerCase();
    let cap = maxTex;
    if (tName.includes('contact_ao')) {
      cap = Math.max(maxTex, 960);
    } else if (heroHints.some((h) => tName.includes(h))) {
      cap = heroMaxTex;
    } else if (prop512Hints.some((h) => tName.includes(h))) {
      cap = Math.min(maxTex, 512);
    }
    const targetW = Math.min(meta.width || cap, cap);
    const targetH = Math.min(meta.height || cap, cap);
    let pipe = sharp(Buffer.from(imgBuf)).resize(targetW, targetH, { fit: 'inside', withoutEnlargement: true });
    if (tName.includes('contact_ao')) {
      pipe = pipe.webp({ quality: 90, smartSubsample: false });
    } else if (isData) {
      pipe = pipe.webp({ quality: normalQuality, smartSubsample: false });
    } else {
      pipe = pipe.webp({ quality: colorQuality, alphaQuality: 94 });
    }
    const outBuf = await pipe.toBuffer();
    tex.setImage(new Uint8Array(outBuf));
    tex.setMimeType('image/webp');
    totalTexKb += outBuf.byteLength / 1024;
  }

  doc.createExtension(EXTTextureWebP).setRequired(true);
  doc.createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });

  const skinAfter = root.listSkins()[0];
  const jointsAfter = skinAfter ? skinAfter.listJoints().map((j) => j.getName()) : [];
  const ibmAfter = skinAfter ? skinAfter.getInverseBindMatrices()?.getArray() : null;
  const ibmHashAfter = sha256Arr(ibmAfter);

  await io.write(output, doc);

  // Re-read written game.glb to verify decoded IBM SHA256 roundtrip matches high.glb identically!
  const docVerify = await io.read(output);
  const skinVerify = docVerify.getRoot().listSkins()[0];
  const ibmVerify = skinVerify ? skinVerify.getInverseBindMatrices()?.getArray() : null;
  const ibmHashDecoded = sha256Arr(ibmVerify);

  const inBytes = fs.readFileSync(input);
  const outBytes = fs.readFileSync(output);
  const meshes = docVerify.getRoot().listMeshes();
  const prims = meshes.reduce((a, m) => a + m.listPrimitives().length, 0);
  const totalVerts = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + (p.getAttribute('POSITION')?.getCount() || 0), 0), 0);
  const totalTris = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + ((p.getIndices()?.getCount() || 0) / 3), 0), 0);
  const hasHeadTop = jointsAfter.some((n) => n.endsWith('HeadTop_End'));
  const ctrlJoints = jointsAfter.filter((n) => n.includes('CTRL_'));
  const color0Prims = meshes.reduce((a, m) => a + m.listPrimitives().filter((p) => Boolean(p.getAttribute('COLOR_0'))).length, 0);
  const transMats = docVerify.getRoot().listMaterials()
    .filter((m) => m.getName().includes('GoggleLens') || m.getName().includes('EyeCornea'))
    .map((m) => {
      const tr = m.getExtension('KHR_materials_transmission');
      const cc = m.getExtension('KHR_materials_clearcoat');
      return {
        name: m.getName(),
        alphaMode: m.getAlphaMode(),
        baseColorFactor: m.getBaseColorFactor().map((x) => Number(x.toFixed(4))),
        roughnessFactor: Number(m.getRoughnessFactor().toFixed(4)),
        transmissionFactor: tr ? Number(tr.getTransmissionFactor().toFixed(4)) : 0,
        clearcoatFactor: cc ? Number(cc.getClearcoatFactor().toFixed(4)) : 0,
        clearcoatRoughnessFactor: cc ? Number(cc.getClearcoatRoughnessFactor().toFixed(4)) : 0,
      };
    });

  const report = {
    input,
    output,
    input_bytes: inBytes.byteLength,
    input_mb: Number((inBytes.byteLength / 1048576).toFixed(2)),
    input_sha256: sha256Full(inBytes),
    output_bytes: outBytes.byteLength,
    output_mb: Number((outBytes.byteLength / 1048576).toFixed(2)),
    output_sha256: sha256Full(outBytes),
    max_tex: maxTex,
    hero_max_tex: heroMaxTex,
    color_quality: colorQuality,
    normal_quality: normalQuality,
    total_tex_mb: Number((totalTexKb / 1024).toFixed(2)),
    meshes: meshes.length,
    primitives: prims,
    materials: docVerify.getRoot().listMaterials().length,
    textures: allTextures.length,
    vertices: totalVerts,
    triangles: Math.round(totalTris),
    color0_primitives: color0Prims,
    skins_count: docVerify.getRoot().listSkins().length,
    joints_before: jointsBefore.length,
    joints_after: jointsAfter.length,
    has_headtop_end: hasHeadTop,
    ctrl_joints: ctrlJoints,
    ibm_sha256_high: ibmHashBefore,
    ibm_sha256_game_mem: ibmHashAfter,
    ibm_sha256_game_decoded: ibmHashDecoded,
    ibm_unchanged: ibmHashBefore === ibmHashAfter && ibmHashBefore === ibmHashDecoded,
    extensions_required: docVerify.getRoot().listExtensionsRequired().map((e) => e.extensionName),
    extensions_used: docVerify.getRoot().listExtensionsUsed().map((e) => e.extensionName),
    translucent_materials: transMats,
  };
  console.log(JSON.stringify(report, null, 2));

  if (
    report.skins_count !== 1
    || jointsAfter.length !== 53
    || !hasHeadTop
    || ctrlJoints.length > 0
    || !report.ibm_unchanged
    || prims > 100
    || color0Prims < 2
  ) {
    console.error('[optimize_jax_glb] RIG / BUDGET / COLOR_0 / IBM INTEGRITY CHECK FAILED!');
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
