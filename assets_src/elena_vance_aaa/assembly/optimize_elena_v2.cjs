#!/usr/bin/env node
/**
 * Local offline glTF-Transform v2 optimizer for #02 Elena 'Sentry' Vance AAA (Zero network calls).
 * Reuses NODE_PATH=assets_src/marcus_zero_aaa/tools/node_modules cleanly.
 *
 * v2 upgrades over optimize_elena_glb.cjs:
 *   - Enforces & verifies Mat_Elena_HairCards alphaMode === 'MASK', alphaCutoff ~0.45, doubleSided=true.
 *   - Preserves occlusionTexture & TEXCOORD_1 (ZERO texCoord=0 fallback, duplicate_material_names=[]).
 *   - Keeps exact decoded IBM SHA256: 24e828692a2f4ea671256954422b64a7cb2af8a14c276adfbc90b49ffc644dd3
 *   - Enforces 53/53 bones incl. HeadTop_End, skins=1, <=100 prims, <=18.0 MB, sheen=[], bad_nodes/meshes=[].
 */
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const { NodeIO } = require('@gltf-transform/core');
const { ALL_EXTENSIONS, EXTTextureWebP, EXTMeshoptCompression } = require('@gltf-transform/extensions');
const { dedup, prune, reorder } = require('@gltf-transform/functions');
const { MeshoptEncoder, MeshoptDecoder } = require('meshoptimizer');
const sharp = require('sharp');

const EXPECTED_IBM = '24e828692a2f4ea671256954422b64a7cb2af8a14c276adfbc90b49ffc644dd3';
const args = process.argv.slice(2);
const positional = args.filter((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--')));
const [input, output] = positional;
if (!input || !output) {
  console.error('Usage: optimize_elena_v2.cjs <input.glb> <output.glb> [--max-tex 1024] [--hero-max-tex 1024] [--quality 78] [--normal-quality 84]');
  process.exit(2);
}

function getFlag(name, fallback) {
  const idx = args.indexOf(name);
  return idx >= 0 && args[idx + 1] ? Number(args[idx + 1]) : fallback;
}

const maxTex = getFlag('--max-tex', 1024);
const heroMaxTex = getFlag('--hero-max-tex', maxTex);
const colorQuality = getFlag('--quality', 78);
const normalQuality = getFlag('--normal-quality', 84);

const BAD_NAME_RE = /(_tmp_|^cube(\.\d+)?$|^sphere(\.\d+)?$|^plane(\.\d+)?$|^cylinder(\.\d+)?$|cushion)/i;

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

  // Enforce sheen=0 everywhere + lock Mat_Elena_HairCards to MASK(0.45, doubleSided=true)
  for (const mat of root.listMaterials()) {
    const sheen = mat.getExtension('KHR_materials_sheen');
    if (sheen) mat.setExtension('KHR_materials_sheen', null);
    if (mat.getName() === 'Mat_Elena_HairCards') {
      mat.setAlphaMode('MASK');
      mat.setAlphaCutoff(0.45);
      mat.setDoubleSided(true);
    }
  }

  await doc.transform(
    dedup(),
    prune({ keepAttributes: true, keepLeaves: true, keepSolidTextures: true }),
    reorder({ encoder: MeshoptEncoder, target: 'size' }),
  );

  // Classify textures into data (normal/ORM/occlusion) vs color AFTER dedup
  const dataTexSet = new Set();
  for (const mat of root.listMaterials()) {
    const nt = mat.getNormalTexture();
    if (nt) dataTexSet.add(nt);
    const mrt = mat.getMetallicRoughnessTexture();
    if (mrt) dataTexSet.add(mrt);
    const oct = mat.getOcclusionTexture();
    if (oct) dataTexSet.add(oct);
  }

  const alphaTexSet = new Set();
  for (const mat of root.listMaterials()) {
    const mn = (mat.getName() || '').toLowerCase();
    if (mn.includes('haircards') || mn.includes('eyebrow') || mn.includes('eyelash')) {
      const bt = mat.getBaseColorTexture();
      if (bt) alphaTexSet.add(bt);
    }
  }

  const heroHints = [
    'headskin', 'head_albedo', 'head_normal', 'head_rough', 'haircards', 'hair_strand',
    'haircap', 'eyeiris', 'blue_eye', 'cbrn_jacket', 'cbrn_pants',
    'canister_steel', 'harness_olivecordura', 'belt_corduraolive', 'bootleather',
    'bootcordura', 'kneepadshell', 'gloveshell', 'handskin', 'forearmskin', 'contact_ao',
  ];
  const prop512Hints = [
    'buckle', 'hose', 'valve', 'decon', 'grommet', 'zipmetal', 'shell_brass',
    'shell_crimson', 'elastic', 'strapolive', 'bootlace', 'hardware', 'trimdark',
    'yellowtrim', 'yellowband', 'polymer', 'acetal',
  ];

  const allTextures = root.listTextures();
  let totalTexKb = 0;
  for (const tex of allTextures) {
    const imgBuf = tex.getImage();
    if (!imgBuf) continue;
    const isData = dataTexSet.has(tex);
    const isAlphaCard = alphaTexSet.has(tex);
    const meta = await sharp(Buffer.from(imgBuf)).metadata();
    const tName = (tex.getName() || '').toLowerCase();
    let cap = maxTex;
    if (tName.includes('contact_ao')) {
      cap = 960; // Keep Contact AO distinct from 1024px ORMs!
    } else if (heroHints.some((h) => tName.includes(h))) {
      cap = heroMaxTex;
    } else if (prop512Hints.some((h) => tName.includes(h)) && !isAlphaCard) {
      cap = Math.min(maxTex, 512);
    }
    const targetW = Math.min(meta.width || cap, cap);
    const targetH = Math.min(meta.height || cap, cap);
    let pipe = sharp(Buffer.from(imgBuf)).resize(targetW, targetH, { fit: 'inside', withoutEnlargement: true });
    if (isData) {
      pipe = pipe.webp({ quality: normalQuality, smartSubsample: false });
    } else if (isAlphaCard) {
      pipe = pipe.webp({ quality: Math.max(colorQuality, 86), alphaQuality: 96, nearLossless: false });
    } else {
      pipe = pipe.webp({ quality: colorQuality, alphaQuality: 92 });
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

  // Re-read written game.glb to verify decoded IBM SHA256, occlusion texCoords & hair MASK
  const docVerify = await io.read(output);
  const vRoot = docVerify.getRoot();
  const skinVerify = vRoot.listSkins()[0];
  const ibmVerify = skinVerify ? skinVerify.getInverseBindMatrices()?.getArray() : null;
  const ibmHashDecoded = sha256Arr(ibmVerify);

  const inBytes = fs.readFileSync(input);
  const outBytes = fs.readFileSync(output);
  const meshes = vRoot.listMeshes();
  const nodes = vRoot.listNodes();
  const mats = vRoot.listMaterials();
  const badMeshes = meshes.map((m) => m.getName()).filter((n) => BAD_NAME_RE.test(n || ''));
  const badNodes = nodes.map((n) => n.getName()).filter((n) => BAD_NAME_RE.test(n || ''));
  const prims = meshes.reduce((a, m) => a + m.listPrimitives().length, 0);
  const totalVerts = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + (p.getAttribute('POSITION')?.getCount() || 0), 0), 0);
  const totalTris = meshes.reduce((a, m) => a + m.listPrimitives().reduce((b, p) => b + ((p.getIndices()?.getCount() || 0) / 3), 0), 0);
  const hasHeadTop = jointsAfter.some((n) => n.endsWith('HeadTop_End'));
  const ctrlJoints = jointsAfter.filter((n) => n.includes('CTRL_'));
  const color0Prims = meshes.reduce((a, m) => a + m.listPrimitives().filter((p) => Boolean(p.getAttribute('COLOR_0'))).length, 0);
  const sheenMats = mats.filter((m) => Boolean(m.getExtension('KHR_materials_sheen'))).map((m) => m.getName());

  const seenMat = new Set();
  const dupMatNames = [];
  const occTc = {};
  let occMats = 0;
  for (const m of mats) {
    const mn = m.getName() || '';
    if (seenMat.has(mn) || /\.\d{3}$/.test(mn)) dupMatNames.push(mn);
    seenMat.add(mn);
    if (m.getOcclusionTexture()) {
      occMats += 1;
      const tc = String(m.getOcclusionTextureInfo()?.getTexCoord() ?? 0);
      occTc[tc] = (occTc[tc] || 0) + 1;
    }
  }

  const transMats = mats
    .filter((m) => /EyeCornea|HairCards|Eyebrow|Eyelash/i.test(m.getName() || ''))
    .map((m) => {
      const cc = m.getExtension('KHR_materials_clearcoat');
      return {
        name: m.getName(),
        alphaMode: m.getAlphaMode(),
        alphaCutoff: Number(m.getAlphaCutoff().toFixed(4)),
        doubleSided: m.getDoubleSided(),
        baseColorFactor: m.getBaseColorFactor().map((x) => Number(x.toFixed(4))),
        roughnessFactor: Number(m.getRoughnessFactor().toFixed(4)),
        hasBaseColorTex: Boolean(m.getBaseColorTexture()),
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
    materials: mats.length,
    textures: vRoot.listTextures().length,
    vertices: totalVerts,
    triangles: Math.round(totalTris),
    color0_primitives: color0Prims,
    occlusion_texture_mats: occMats,
    occlusion_texcoords: occTc,
    duplicate_material_names: dupMatNames,
    sheen_materials: sheenMats,
    bad_meshes: badMeshes,
    bad_nodes: badNodes,
    skins_count: vRoot.listSkins().length,
    joints_before: jointsBefore.length,
    joints_after: jointsAfter.length,
    has_headtop_end: hasHeadTop,
    ctrl_joints: ctrlJoints,
    ibm_sha256_high: ibmHashBefore,
    ibm_sha256_game_mem: ibmHashAfter,
    ibm_sha256_game_decoded: ibmHashDecoded,
    ibm_expected: EXPECTED_IBM,
    ibm_unchanged: ibmHashBefore === ibmHashAfter && ibmHashBefore === ibmHashDecoded && ibmHashDecoded === EXPECTED_IBM,
    extensions_required: vRoot.listExtensionsRequired().map((e) => e.extensionName),
    extensions_used: vRoot.listExtensionsUsed().map((e) => e.extensionName),
    translucent_materials: transMats,
  };
  console.log(JSON.stringify(report, null, 2));

  const cornea = transMats.find((m) => m.name === 'Mat_Elena_EyeCornea');
  const hair = transMats.find((m) => m.name === 'Mat_Elena_HairCards');
  if (
    report.skins_count !== 1
    || jointsAfter.length !== 53
    || !hasHeadTop
    || ctrlJoints.length > 0
    || !report.ibm_unchanged
    || prims > 100
    || report.output_mb > 18.0
    || badMeshes.length > 0
    || badNodes.length > 0
    || sheenMats.length > 0
    || dupMatNames.length > 0
    || occMats === 0
    || Boolean(occTc['0'])
    || color0Prims < 4
    || !cornea || cornea.alphaMode !== 'BLEND'
    || !hair || hair.alphaMode !== 'MASK' || Math.abs(hair.alphaCutoff - 0.45) > 0.02 || !hair.doubleSided
  ) {
    console.error('[optimize_elena_v2] V2 RIG / BUDGET / AO / HAIR-MASK / IBM CHECK FAILED!');
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
