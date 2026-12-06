import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { WeaponId } from '../config/weapons';

export interface FpsWeaponRig {
  root: THREE.Group;
  muzzle: THREE.Object3D;
  ejectionPort: THREE.Object3D;
  muzzleFlash: THREE.Group;
  magazine: THREE.Object3D | null;
  slideOrBolt: THREE.Object3D | null;
  reticleMesh: THREE.Mesh | null;
  adsOffset: THREE.Vector3;
  hipOffset: THREE.Vector3;
  triggerFlash: (intensity?: number) => void;
  update: (dt: number, recoilKick: number, reloadRatio: number, isAds: boolean, moveRatio: number, timeSec: number) => void;
}

function xf(
  geom: THREE.BufferGeometry,
  px = 0,
  py = 0,
  pz = 0,
  rx = 0,
  ry = 0,
  rz = 0
): THREE.BufferGeometry {
  const g = geom.index ? geom.toNonIndexed() : geom;
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  m.compose(new THREE.Vector3(px, py, pz), q, new THREE.Vector3(1, 1, 1));
  g.applyMatrix4(m);
  return g;
}

function createStarFlashTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Soft hot plasma core
  const rad = ctx.createRadialGradient(64, 64, 2, 64, 64, 58);
  rad.addColorStop(0.0, 'rgba(255,255,245,1.0)');
  rad.addColorStop(0.22, 'rgba(255,220,115,0.92)');
  rad.addColorStop(0.55, 'rgba(255,120,30,0.42)');
  rad.addColorStop(1.0, 'rgba(255,60,10,0.0)');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, 128, 128);

  // Sharp gas-port star spikes
  ctx.save();
  ctx.translate(64, 64);
  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    const g = ctx.createLinearGradient(0, -6, 0, -60);
    g.addColorStop(0, 'rgba(255,248,210,0.95)');
    g.addColorStop(0.45, 'rgba(255,175,55,0.65)');
    g.addColorStop(1, 'rgba(255,90,15,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(-7, 0);
    ctx.lineTo(0, -60);
    ctx.lineTo(7, 0);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHoloReticleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  // Crisp glowing CODM / EOTech red holographic ring + 4 ticks + 2-MOA center dot
  ctx.shadowColor = '#ff2222';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = 'rgba(255, 58, 48, 0.94)';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.arc(64, 64, 30, 0, Math.PI * 2);
  ctx.stroke();

  // 4 cardinal ticks
  ctx.lineWidth = 3;
  for (const [x1, y1, x2, y2] of [
    [64, 24, 64, 36],
    [64, 92, 64, 104],
    [24, 64, 36, 64],
    [92, 64, 104, 64]
  ]) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // Hot center dot
  ctx.fillStyle = '#ff6055';
  ctx.beginPath();
  ctx.arc(64, 64, 4.2, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWeaponTexture(mode: 'gunmetal' | 'polymer'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = mode === 'gunmetal' ? '#2c3239' : '#202429';
  ctx.fillRect(0, 0, 128, 128);
  let seed = mode === 'gunmetal' ? 137 : 521;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  if (mode === 'gunmetal') {
    // Subtle brushed anodized gunmetal streaks + machined edge wear
    for (let y = 0; y < 128; y += 2) {
      const v = Math.floor(38 + rand() * 22);
      ctx.fillStyle = `rgb(${v},${v + 3},${v + 7})`;
      ctx.fillRect(0, y, 128, 2);
    }
    ctx.strokeStyle = 'rgba(130,142,156,0.16)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 18; i++) {
      const y = rand() * 128;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(128, y);
      ctx.stroke();
    }
  } else {
    // Matte stippled / knurled carbon-polymer texture
    for (let y = 0; y < 128; y += 4) {
      for (let x = 0; x < 128; x += 4) {
        const v = Math.floor(24 + rand() * 16);
        ctx.fillStyle = `rgb(${v},${v + 2},${v + 4})`;
        ctx.fillRect(x, y, 3, 3);
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

let cachedFlashTex: THREE.CanvasTexture | null = null;
let cachedHoloTex: THREE.CanvasTexture | null = null;
let cachedGunmetalTex: THREE.CanvasTexture | null = null;
let cachedPolymerTex: THREE.CanvasTexture | null = null;

/**
 * Builds an AAA-style multi-material First-Person Weapon Viewmodel with:
 * - Brushed anodized gunmetal steel receiver, barrel, and Picatinny top rail
 * - Matte stippled carbon-polymer furniture, foregrip, and contoured tactical stock
 * - Flat-Dark-Earth (FDE) tactical rail guards & anodized accents
 * - Matte-charcoal 3D EOTech / Reflex holographic optic frame with tinted sapphire glass & laser-etched red reticle
 * - Ergonomically tucked gloved operator hands & cuffs (clean zero-obstruction ADS sightline!)
 * - Animated 3D star Muzzle Flash + dynamic muzzle PointLight + sliding bolt + removable magazine reload!
 */
export function buildDetailedFpsViewmodel(weaponId: WeaponId, _sleeveColorHex = 0x2d332d): FpsWeaponRig {
  if (!cachedFlashTex) cachedFlashTex = createStarFlashTexture();
  if (!cachedHoloTex) cachedHoloTex = createHoloReticleTexture();
  if (!cachedGunmetalTex) cachedGunmetalTex = createWeaponTexture('gunmetal');
  if (!cachedPolymerTex) cachedPolymerTex = createWeaponTexture('polymer');

  const root = new THREE.Group();
  root.name = `fps_viewmodel_${weaponId}`;

  // Calibrated matte tactical gunmetal & polymer PBR materials (NO plastic specular blowouts!)
  const gunmetalMat = new THREE.MeshStandardMaterial({
    map: cachedGunmetalTex,
    color: 0xa6aeb8,
    roughness: 0.62,
    metalness: 0.52
  });
  const darkBarrelMat = new THREE.MeshStandardMaterial({
    map: cachedGunmetalTex,
    color: 0x727a84,
    roughness: 0.56,
    metalness: 0.60
  });
  const polymerMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: 0x8e949c,
    roughness: 0.88,
    metalness: 0.08
  });
  const fdeMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: weaponId === 'benelli_m4' ? 0x626870 : weaponId === 'mp5a3' ? 0x4b525c : 0x9c886c,
    roughness: 0.86,
    metalness: 0.08
  });
  const gloveMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: 0x4c5056,
    roughness: 0.92,
    metalness: 0.04
  });
  const sleeveMat = new THREE.MeshStandardMaterial({
    map: cachedPolymerTex,
    color: 0x343a3e,
    roughness: 0.94,
    metalness: 0.02
  });
  const opticGlassMat = new THREE.MeshStandardMaterial({
    color: 0x1a546e,
    emissive: 0x081e2c,
    emissiveIntensity: 0.35,
    roughness: 0.25,
    metalness: 0.4,
    transparent: true,
    opacity: 0.18
  });
  const reticleMat = new THREE.MeshBasicMaterial({
    map: cachedHoloTex,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  const metalParts: THREE.BufferGeometry[] = [];
  const barrelParts: THREE.BufferGeometry[] = [];
  const polyParts: THREE.BufferGeometry[] = [];
  const fdeParts: THREE.BufferGeometry[] = [];
  const gloveParts: THREE.BufferGeometry[] = [];
  const sleeveParts: THREE.BufferGeometry[] = [];

  let muzzleZ = 0.62;
  let muzzleY = 0.025;
  let opticY = 0.088;
  let opticZ = 0.01;
  let hasHolo = true;
  let magazine: THREE.Object3D | null = null;
  let slideOrBolt: THREE.Object3D | null = null;

  if (weaponId === 'm4a1') {
    // Sleek machined upper & lower receiver + beveled rail spine
    metalParts.push(
      xf(new THREE.BoxGeometry(0.044, 0.068, 0.27), 0, 0.008, -0.01),
      xf(new THREE.BoxGeometry(0.040, 0.022, 0.09), 0, -0.036, 0.06), // Magwell flare
      xf(new THREE.CylinderGeometry(0.015, 0.015, 0.22, 10), 0, 0.014, -0.23, Math.PI / 2), // Buffer tube
      xf(new THREE.BoxGeometry(0.014, 0.020, 0.042), 0.027, 0.018, -0.06) // Brass deflector
    );
    // Low-profile matte Picatinny top rail teeth
    for (let rz = -0.10; rz <= 0.35; rz += 0.026) {
      polyParts.push(xf(new THREE.BoxGeometry(0.024, 0.007, 0.013), 0, 0.045, rz));
    }
    // Barrel, gas block, suppressor/flash hider
    barrelParts.push(
      xf(new THREE.CylinderGeometry(0.012, 0.013, 0.44, 12), 0, 0.018, 0.34, Math.PI / 2),
      xf(new THREE.CylinderGeometry(0.004, 0.004, 0.26, 6), 0, 0.034, 0.25, Math.PI / 2),
      xf(new THREE.CylinderGeometry(0.020, 0.018, 0.15, 12), 0, 0.018, 0.58, Math.PI / 2),
      xf(new THREE.BoxGeometry(0.009, 0.024, 0.014), 0, 0.046, 0.44) // Flip-up front sight post
    );
    polyParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.052, 0.27), 0, 0.016, 0.26), // Vented M-LOK handguard
      xf(new THREE.BoxGeometry(0.030, 0.112, 0.046), 0, -0.072, -0.09, -0.28), // Pistol grip
      xf(new THREE.BoxGeometry(0.026, 0.082, 0.030), 0, -0.052, 0.26, 0.12), // Angled foregrip
      xf(new THREE.BoxGeometry(0.042, 0.108, 0.19), 0, -0.008, -0.32), // Collapsible Crane stock
      xf(new THREE.BoxGeometry(0.026, 0.024, 0.086), -0.032, 0.025, 0.31) // Side PEQ-15 laser module
    );
    fdeParts.push(
      xf(new THREE.BoxGeometry(0.052, 0.018, 0.21), 0, 0.014, 0.26), // Side FDE rail covers
      xf(new THREE.BoxGeometry(0.046, 0.028, 0.12), 0, 0.022, -0.28), // Stock cheek weld
      xf(new THREE.BoxGeometry(0.032, 0.018, 0.046), 0, -0.015, 0.26)
    );
    // Subtle glowing green PEQ-15 tactical status LED
    const peqLed = new THREE.Mesh(
      new THREE.BoxGeometry(0.006, 0.006, 0.006),
      new THREE.MeshBasicMaterial({ color: 0x38ff7a })
    );
    peqLed.position.set(-0.032, 0.033, 0.27);
    root.add(peqLed);

    // Separate curved STANAG magazine (animates on reload!)
    const magGeom = mergeGeometries([
      xf(new THREE.BoxGeometry(0.032, 0.11, 0.062), 0, -0.09, 0.062, 0.1),
      xf(new THREE.BoxGeometry(0.032, 0.085, 0.062), 0, -0.175, 0.082, 0.28)
    ], false);
    magazine = new THREE.Mesh(magGeom, fdeMat);
    root.add(magazine);

    // Animated bolt carrier
    slideOrBolt = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.020, 0.072), darkBarrelMat);
    slideOrBolt.position.set(0.024, 0.018, 0.02);
    root.add(slideOrBolt);

    // Ergonomically tucked operator hands & wrists (100% clear ADS bottom corners!)
    gloveParts.push(
      xf(new THREE.BoxGeometry(0.044, 0.064, 0.058), 0.005, -0.078, -0.096, -0.26),
      xf(new THREE.BoxGeometry(0.048, 0.052, 0.064), -0.012, -0.048, 0.25, 0.14, 0.22)
    );
    sleeveParts.push(
      xf(new THREE.CylinderGeometry(0.025, 0.032, 0.22, 8), 0.095, -0.225, -0.24, Math.PI * 0.44, 0, -0.38),
      xf(new THREE.CylinderGeometry(0.026, 0.034, 0.26, 8), -0.155, -0.245, 0.04, Math.PI * 0.44, 0, 0.62)
    );
    muzzleZ = 0.67;
    muzzleY = 0.018;
    opticY = 0.094;
    opticZ = 0.01;
  } else if (weaponId === 'benelli_m4') {
    // Combat semi-auto tactical shotgun (sleek receiver + recessed matte side-saddle shells!)
    metalParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.070, 0.26), 0, 0.004, 0.0)
    );
    for (let rz = -0.09; rz <= 0.11; rz += 0.026) {
      polyParts.push(xf(new THREE.BoxGeometry(0.024, 0.007, 0.013), 0, 0.043, rz));
    }
    barrelParts.push(
      xf(new THREE.CylinderGeometry(0.016, 0.017, 0.58, 12), 0, 0.024, 0.39, Math.PI / 2), // Heavy 12ga barrel
      xf(new THREE.CylinderGeometry(0.014, 0.014, 0.52, 10), 0, -0.010, 0.36, Math.PI / 2), // Under-barrel mag tube
      xf(new THREE.BoxGeometry(0.010, 0.022, 0.016), 0, 0.044, 0.62) // Ghost-ring front sight post
    );
    polyParts.push(
      xf(new THREE.BoxGeometry(0.048, 0.054, 0.24), 0, -0.014, 0.26), // Ribbed tactical forend
      xf(new THREE.BoxGeometry(0.032, 0.108, 0.046), 0, -0.068, -0.11, -0.3), // Pistol grip
      xf(new THREE.BoxGeometry(0.044, 0.102, 0.28), 0, -0.018, -0.27, 0.06) // Tactical buttstock
    );
    // Matte dark-crimson spare 12ga shells tucked cleanly along lower left side-saddle (zero ADS intrusion!)
    const shellMat = new THREE.MeshStandardMaterial({ color: 0x7c1d1a, roughness: 0.84, metalness: 0.08 });
    const shellParts: THREE.BufferGeometry[] = [];
    for (let s = 0; s < 4; s++) {
      shellParts.push(xf(new THREE.CylinderGeometry(0.0072, 0.0072, 0.044, 8), 0.028, -0.014, -0.02 + s * 0.024));
    }
    root.add(new THREE.Mesh(mergeGeometries(shellParts, false), shellMat));

    fdeParts.push(xf(new THREE.BoxGeometry(0.052, 0.016, 0.18), 0, -0.012, 0.26));
    slideOrBolt = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.022, 0.075), darkBarrelMat);
    slideOrBolt.position.set(0.024, 0.014, 0.04);
    root.add(slideOrBolt);

    gloveParts.push(
      xf(new THREE.BoxGeometry(0.048, 0.066, 0.062), 0.005, -0.074, -0.115, -0.26),
      xf(new THREE.BoxGeometry(0.054, 0.054, 0.068), -0.012, -0.032, 0.26, 0.1, 0.18)
    );
    sleeveParts.push(
      xf(new THREE.CylinderGeometry(0.025, 0.032, 0.22, 8), 0.095, -0.225, -0.25, Math.PI * 0.44, 0, -0.38),
      xf(new THREE.CylinderGeometry(0.026, 0.034, 0.26, 8), -0.155, -0.245, 0.05, Math.PI * 0.44, 0, 0.62)
    );
    muzzleZ = 0.70;
    muzzleY = 0.024;
    opticY = 0.092;
    opticZ = 0.01;
  } else if (weaponId === 'mp5a3') {
    // Compact MP5A3 Tactical SMG
    metalParts.push(
      xf(new THREE.BoxGeometry(0.052, 0.074, 0.30), 0, 0.008, 0.03),
      xf(new THREE.CylinderGeometry(0.015, 0.015, 0.24, 10), 0, 0.032, 0.16, Math.PI / 2) // Cocking tube
    );
    barrelParts.push(
      xf(new THREE.CylinderGeometry(0.014, 0.014, 0.22, 10), 0, 0.006, 0.32, Math.PI / 2),
      xf(new THREE.CylinderGeometry(0.02, 0.02, 0.12, 10), 0, 0.006, 0.41, Math.PI / 2)
    );
    polyParts.push(
      xf(new THREE.BoxGeometry(0.054, 0.052, 0.18), 0, -0.008, 0.22), // Forend
      xf(new THREE.BoxGeometry(0.032, 0.105, 0.046), 0, -0.068, -0.06, -0.26),
      xf(new THREE.BoxGeometry(0.042, 0.088, 0.2), 0, 0.0, -0.2)
    );
    const magGeom = xf(new THREE.BoxGeometry(0.026, 0.19, 0.042), 0, -0.115, 0.09, 0.22);
    magazine = new THREE.Mesh(magGeom, darkBarrelMat);
    root.add(magazine);

    gloveParts.push(
      xf(new THREE.BoxGeometry(0.046, 0.064, 0.060), 0.005, -0.072, -0.065, -0.24),
      xf(new THREE.BoxGeometry(0.050, 0.052, 0.064), -0.01, -0.028, 0.21, 0.12, 0.2)
    );
    sleeveParts.push(
      xf(new THREE.CylinderGeometry(0.027, 0.035, 0.23, 8), 0.078, -0.195, -0.22, Math.PI * 0.44, 0, -0.36),
      xf(new THREE.CylinderGeometry(0.028, 0.036, 0.28, 8), -0.115, -0.165, 0.05, Math.PI * 0.42, 0, 0.56)
    );
    muzzleZ = 0.48;
    muzzleY = 0.006;
    opticY = 0.09;
    opticZ = 0.01;
  } else if (weaponId === 'glock17_sup') {
    // Suppressed Glock-17 Tactical Sidearm with micro-RMR reflex sight
    metalParts.push(
      xf(new THREE.BoxGeometry(0.036, 0.04, 0.21), 0, 0.022, 0.06) // Machined slide
    );
    barrelParts.push(
      xf(new THREE.CylinderGeometry(0.017, 0.017, 0.22, 12), 0, 0.022, 0.26, Math.PI / 2) // Osprey suppressor
    );
    polyParts.push(
      xf(new THREE.BoxGeometry(0.034, 0.028, 0.19), 0, -0.008, 0.045), // Polymer lower frame
      xf(new THREE.BoxGeometry(0.032, 0.115, 0.046), 0, -0.066, -0.03, -0.24) // Grip
    );
    fdeParts.push(xf(new THREE.BoxGeometry(0.036, 0.018, 0.065), 0, -0.022, 0.1)); // Under-barrel weapon light
    slideOrBolt = new THREE.Mesh(new THREE.BoxGeometry(0.037, 0.038, 0.19), gunmetalMat);
    slideOrBolt.position.set(0, 0.023, 0.055);
    root.add(slideOrBolt);

    gloveParts.push(
      xf(new THREE.BoxGeometry(0.050, 0.068, 0.062), 0.0, -0.072, -0.032, -0.22)
    );
    sleeveParts.push(
      xf(new THREE.CylinderGeometry(0.026, 0.034, 0.25, 8), 0.088, -0.195, -0.20, Math.PI * 0.44, 0, -0.38),
      xf(new THREE.CylinderGeometry(0.026, 0.034, 0.25, 8), -0.088, -0.195, -0.19, Math.PI * 0.44, 0, 0.38)
    );
    muzzleZ = 0.39;
    muzzleY = 0.022;
    opticY = 0.068;
    opticZ = -0.01;
  } else {
    // Compound Bow
    hasHolo = false;
    metalParts.push(
      xf(new THREE.BoxGeometry(0.034, 0.44, 0.052), 0, 0, 0),
      xf(new THREE.CylinderGeometry(0.052, 0.052, 0.022, 12), 0, 0.48, -0.11, 0, 0, Math.PI / 2),
      xf(new THREE.CylinderGeometry(0.052, 0.052, 0.022, 12), 0, -0.48, -0.11, 0, 0, Math.PI / 2)
    );
    polyParts.push(
      xf(new THREE.BoxGeometry(0.026, 0.36, 0.028), 0, 0.32, -0.055, -0.35),
      xf(new THREE.BoxGeometry(0.026, 0.36, 0.028), 0, -0.32, -0.055, 0.35)
    );
    fdeParts.push(xf(new THREE.CylinderGeometry(0.0055, 0.0055, 0.72, 6), 0.022, 0.018, 0.22, Math.PI / 2));
    gloveParts.push(xf(new THREE.BoxGeometry(0.05, 0.068, 0.06), 0, -0.02, 0));
    sleeveParts.push(xf(new THREE.CylinderGeometry(0.030, 0.038, 0.26, 8), -0.10, -0.16, -0.16, Math.PI * 0.44, 0, 0.42));
    muzzleZ = 0.56;
    muzzleY = 0.018;
  }

  // Real 3D EOTech / Holographic Reflex Sight Frame + Glass + Laser-Etched Reticle!
  let reticleMesh: THREE.Mesh | null = null;
  if (hasHolo) {
    const hw = weaponId === 'glock17_sup' ? 0.026 : 0.036;
    const hh = weaponId === 'glock17_sup' ? 0.024 : 0.034;
    const hd = weaponId === 'glock17_sup' ? 0.042 : 0.068;
    const thick = 0.0052;
    // Matte charcoal hood (uses polymerMat roughness 0.88 -> ZERO blinding yellow streetlamp reflection!)
    polyParts.push(
      xf(new THREE.BoxGeometry(hw + 0.01, 0.014, hd), 0, opticY - hh * 0.5 - 0.008, opticZ),
      xf(new THREE.BoxGeometry(thick, hh, hd), -hw * 0.5, opticY, opticZ),
      xf(new THREE.BoxGeometry(thick, hh, hd), hw * 0.5, opticY, opticZ),
      xf(new THREE.BoxGeometry(hw + thick, thick, hd), 0, opticY + hh * 0.5, opticZ)
    );

    const glass = new THREE.Mesh(new THREE.PlaneGeometry(hw - thick, hh - thick), opticGlassMat);
    glass.position.set(0, opticY, opticZ + 0.005);
    root.add(glass);

    reticleMesh = new THREE.Mesh(new THREE.PlaneGeometry(hw * 0.72, hh * 0.72), reticleMat);
    reticleMesh.position.set(0, opticY, opticZ - 0.002);
    reticleMesh.rotation.y = Math.PI; // Faces back toward camera
    root.add(reticleMesh);
  }

  if (metalParts.length) root.add(new THREE.Mesh(mergeGeometries(metalParts, false), gunmetalMat));
  if (barrelParts.length) root.add(new THREE.Mesh(mergeGeometries(barrelParts, false), darkBarrelMat));
  if (polyParts.length) root.add(new THREE.Mesh(mergeGeometries(polyParts, false), polymerMat));
  if (fdeParts.length) root.add(new THREE.Mesh(mergeGeometries(fdeParts, false), fdeMat));
  if (gloveParts.length) root.add(new THREE.Mesh(mergeGeometries(gloveParts, false), gloveMat));
  if (sleeveParts.length) root.add(new THREE.Mesh(mergeGeometries(sleeveParts, false), sleeveMat));

  // Muzzle & ejection port anchors
  const muzzle = new THREE.Object3D();
  muzzle.name = 'muzzle';
  muzzle.position.set(0, muzzleY, muzzleZ);
  root.add(muzzle);

  const ejectionPort = new THREE.Object3D();
  ejectionPort.name = 'ejectionPort';
  ejectionPort.position.set(0.036, 0.022, 0.02);
  root.add(ejectionPort);

  // Punchy 3D Multi-Plane Star Muzzle Flash + Dynamic Muzzle Flash PointLight!
  const muzzleFlash = new THREE.Group();
  muzzleFlash.position.copy(muzzle.position);
  muzzleFlash.visible = false;
  const flashMat = new THREE.MeshBasicMaterial({
    map: cachedFlashTex,
    transparent: true,
    opacity: 0.98,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const frontStar = new THREE.Mesh(new THREE.PlaneGeometry(0.36, 0.36), flashMat);
  const sideFlameA = new THREE.Mesh(new THREE.PlaneGeometry(0.40, 0.18), flashMat);
  sideFlameA.position.set(0, 0, 0.16);
  sideFlameA.rotation.y = Math.PI / 2;
  const sideFlameB = new THREE.Mesh(new THREE.PlaneGeometry(0.40, 0.18), flashMat);
  sideFlameB.position.set(0, 0, 0.16);
  sideFlameB.rotation.set(Math.PI / 2, 0, Math.PI / 2);
  muzzleFlash.add(frontStar, sideFlameA, sideFlameB);
  root.add(muzzleFlash);

  const muzzleLight = new THREE.PointLight(0xffb44c, 0, 12, 1.5);
  muzzleLight.position.set(0, muzzleY + 0.04, muzzleZ + 0.1);
  muzzleLight.castShadow = false;
  root.add(muzzleLight);

  let flashTimer = 0;
  let kickZ = 0;
  let kickRotX = 0;

  // Exact optic alignment offset so ADS brings the 3D holographic sight window dead-center onto screen!
  const adsOffset = new THREE.Vector3(0.0, -(opticY + 0.002), weaponId === 'glock17_sup' ? -0.25 : -0.205);
  const hipOffset = new THREE.Vector3(0.21, -0.20, weaponId === 'glock17_sup' ? -0.40 : -0.44);

  const triggerFlash = (intensity = 1.0) => {
    flashTimer = 0.082;
    const hasFlash = weaponId !== 'compound_bow';
    muzzleFlash.visible = hasFlash;
    const sc = (weaponId === 'benelli_m4' ? 1.68 : weaponId === 'glock17_sup' ? 0.48 : 1.28) * (0.90 + Math.random() * 0.28) * intensity;
    muzzleFlash.scale.setScalar(sc);
    muzzleFlash.rotation.z = Math.random() * Math.PI * 2;
    muzzleLight.intensity = hasFlash ? (weaponId === 'benelli_m4' ? 7.2 : weaponId === 'glock17_sup' ? 1.2 : 5.0) * intensity : 0;
    kickZ = Math.min(0.09, kickZ + (weaponId === 'benelli_m4' ? 0.074 : 0.038));
    kickRotX = Math.min(0.19, kickRotX + (weaponId === 'benelli_m4' ? 0.14 : 0.058));
  };

  const update = (
    dt: number,
    recoilPitch: number,
    reloadRatio: number,
    isAds: boolean,
    moveRatio: number,
    timeSec: number
  ) => {
    if (flashTimer > 0) {
      flashTimer -= dt;
      muzzleLight.intensity = Math.max(0, muzzleLight.intensity * (1 - Math.min(1, dt * 22)));
      const fadeRatio = Math.max(0.35, flashTimer / 0.082);
      muzzleFlash.scale.multiplyScalar(0.92 + 0.08 * fadeRatio);
      if (flashTimer <= 0) {
        muzzleFlash.visible = false;
        muzzleLight.intensity = 0;
      }
    }

    kickZ = THREE.MathUtils.lerp(kickZ, 0, Math.min(1, dt * 18));
    kickRotX = THREE.MathUtils.lerp(kickRotX, 0, Math.min(1, dt * 14));

    if (slideOrBolt) {
      slideOrBolt.position.z = (weaponId === 'glock17_sup' ? 0.055 : 0.02) - kickZ * 0.9;
    }

    // Smooth figure-8 tactical weapon sway + breathing
    const swayAmt = isAds ? 0.0022 : 0.011 * (0.25 + moveRatio * 0.85);
    const swayX = Math.sin(timeSec * 6.5) * swayAmt;
    const swayY = Math.abs(Math.cos(timeSec * 6.5)) * swayAmt * 0.7 + Math.sin(timeSec * 1.9) * 0.0025;

    // Reload tilt + magazine pull/insert animation (reloadRatio goes 1.0 -> 0.0)
    let reloadRotZ = 0;
    let reloadRotX = 0;
    let reloadDipY = 0;
    if (reloadRatio > 0) {
      const env = Math.sin(reloadRatio * Math.PI);
      reloadRotZ = 0.58 * env;
      reloadRotX = -0.35 * env;
      reloadDipY = -0.075 * env;
      if (magazine) {
        // Pull mag out smoothly during middle of reload
        const magPull = reloadRatio > 0.25 && reloadRatio < 0.78 ? Math.sin(((reloadRatio - 0.25) / 0.53) * Math.PI) : 0;
        magazine.position.y = -magPull * 0.16;
      }
    } else if (magazine) {
      magazine.position.y = 0;
    }

    // Subtle tactical sprint cant when moving fast in hip-fire
    const sprintCant = !isAds && reloadRatio <= 0 && moveRatio > 0.72 ? 0.22 : 0;

    root.position.set(swayX, -swayY + reloadDipY, -kickZ);
    root.rotation.set(
      kickRotX + recoilPitch * 0.45 + reloadRotX,
      -sprintCant * 0.65,
      reloadRotZ - sprintCant * 0.35
    );
  };

  return {
    root,
    muzzle,
    ejectionPort,
    muzzleFlash,
    magazine,
    slideOrBolt,
    reticleMesh,
    adsOffset,
    hipOffset,
    triggerFlash,
    update
  };
}
