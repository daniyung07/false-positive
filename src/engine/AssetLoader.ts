import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import type { WebGPURenderer } from 'three/webgpu';
import type { WeaponId } from '../config/weapons';
import type { SurvivorProfile } from '../config/characters';
import type { HumanSpec, ZombieSpec } from '../config/enemies';

export interface PBRTextureSet {
  diff: THREE.Texture;
  nor: THREE.Texture;
  arm: THREE.Texture;
}

export interface RiggedActorInstance {
  root: THREE.Group;
  model: THREE.Object3D;
  mixer: THREE.AnimationMixer;
  actions: Record<string, THREE.AnimationAction>;
  weaponSocket: THREE.Group | null;
  headBone: THREE.Bone | null;
  spineBone: THREE.Bone | null;
  spine2Bone: THREE.Bone | null;
  leftArmBone: THREE.Bone | null;
  leftForeArmBone: THREE.Bone | null;
  rightArmBone: THREE.Bone | null;
  rightForeArmBone: THREE.Bone | null;
  meshes: THREE.SkinnedMesh[];
  materials: THREE.Material[];
}

/**
 * Helper to transform a primitive BufferGeometry cleanly before merging into 1 draw call.
 */
function xformGeom(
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

function createZombieSkinTexture(variant: 'default' | 'spitter' | 'bloodied' | 'shadow'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  // Dark gritty tattered quarantine rags + necrotic mottled flesh base (high survival-horror contrast!)
  ctx.fillStyle =
    variant === 'shadow' ? '#252a30' : variant === 'spitter' ? '#364232' : variant === 'bloodied' ? '#3f3632' : '#3a4036';
  ctx.fillRect(0, 0, 256, 256);

  let seed = variant === 'shadow' ? 401 : variant === 'spitter' ? 709 : variant === 'bloodied' ? 919 : 211;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  // Mottled necrotic flesh patches & dark soot/grime cloth tears
  for (let i = 0; i < 160; i++) {
    const x = rand() * 256;
    const y = rand() * 256;
    const r = 6 + rand() * 22;
    const dark = rand() > 0.38;
    ctx.fillStyle = dark
      ? `rgba(14, 16, 14, ${(0.28 + rand() * 0.34).toFixed(2)})`
      : `rgba(128, 134, 114, ${(0.22 + rand() * 0.26).toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Deep arterial bloodstains & visceral lacerations
  const stainCount = variant === 'bloodied' ? 46 : 28;
  for (let i = 0; i < stainCount; i++) {
    const x = rand() * 256;
    const y = rand() * 256;
    const rw = 6 + rand() * 20;
    const rh = 8 + rand() * 30;
    ctx.fillStyle =
      variant === 'spitter' && i % 3 === 0
        ? `rgba(82, 148, 38, ${(0.45 + rand() * 0.32).toFixed(2)})`
        : `rgba(98, 14, 14, ${(0.48 + rand() * 0.36).toFixed(2)})`;
    ctx.beginPath();
    ctx.ellipse(x, y, rw, rh, rand() * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }

  // Jagged torn cloth & scar seams
  ctx.strokeStyle = 'rgba(12, 10, 10, 0.58)';
  ctx.lineWidth = 2.0;
  for (let i = 0; i < 32; i++) {
    ctx.beginPath();
    const x = rand() * 256;
    const y = rand() * 256;
    ctx.moveTo(x, y);
    ctx.lineTo(x + (rand() - 0.5) * 48, y + (rand() - 0.5) * 48);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class AssetLoader {
  private gltfLoader: GLTFLoader;
  private ktx2Loader: KTX2Loader;
  private texLoader: THREE.TextureLoader;
  private cdnPrefix: string;

  private gltfCache = new Map<string, GLTF>();
  private pbrCache = new Map<string, PBRTextureSet>();
  private weaponGeomCache = new Map<WeaponId, THREE.BufferGeometry>();
  private zombieTexCache = new Map<string, THREE.CanvasTexture>();
  private sharedWeaponMat: THREE.MeshStandardMaterial;

  constructor(renderer: WebGPURenderer | THREE.WebGLRenderer) {
    this.cdnPrefix = (import.meta.env.VITE_ASSET_CDN_URL as string | undefined)?.replace(/\/$/, '') ?? '';

    this.texLoader = new THREE.TextureLoader();
    this.gltfLoader = new GLTFLoader();
    this.ktx2Loader = new KTX2Loader();
    this.ktx2Loader.setTranscoderPath('./decoders/');
    try {
      this.ktx2Loader.detectSupport(renderer as unknown as THREE.WebGLRenderer);
    } catch {
      // Safe fallback
    }
    this.gltfLoader.setKTX2Loader(this.ktx2Loader);

    this.sharedWeaponMat = new THREE.MeshStandardMaterial({
      color: 0x262c32,
      roughness: 0.62,
      metalness: 0.42
    });
    this.sharedWeaponMat.userData.sharedMaterial = true;
  }

  private getZombieSkinTexture(variant: 'default' | 'spitter' | 'bloodied' | 'shadow'): THREE.CanvasTexture {
    let tex = this.zombieTexCache.get(variant);
    if (!tex) {
      tex = createZombieSkinTexture(variant);
      this.zombieTexCache.set(variant, tex);
    }
    return tex;
  }

  public async initMeshopt(): Promise<void> {
    try {
      const mod = await import('three/examples/jsm/libs/meshopt_decoder.module.js');
      if (mod?.MeshoptDecoder) {
        await mod.MeshoptDecoder.ready;
        this.gltfLoader.setMeshoptDecoder(mod.MeshoptDecoder);
      }
    } catch {
      // Non-meshopt GLBs load cleanly
    }
  }

  public resolveUrl(relativePath: string): string {
    const clean = relativePath.replace(/^\//, '');
    if (this.cdnPrefix) {
      return `${this.cdnPrefix}/${clean}`;
    }
    return `./${clean}`;
  }

  public async loadGLTF(relativePath: string): Promise<GLTF> {
    const cached = this.gltfCache.get(relativePath);
    if (cached) return cached;
    const gltf = await this.gltfLoader.loadAsync(this.resolveUrl(relativePath));
    this.gltfCache.set(relativePath, gltf);
    return gltf;
  }

  public loadPBRSet(name: string, repeatX = 1, repeatY = 1): PBRTextureSet {
    const key = `${name}_${repeatX}_${repeatY}`;
    const existing = this.pbrCache.get(key);
    if (existing) return existing;

    const configure = (url: string, isSRGB: boolean): THREE.Texture => {
      const tex = this.texLoader.load(this.resolveUrl(url));
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(repeatX, repeatY);
      tex.anisotropy = 4;
      tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      return tex;
    };

    const set: PBRTextureSet = {
      diff: configure(`assets/textures/${name}_diff.jpg`, true),
      nor: configure(`assets/textures/${name}_nor.jpg`, false),
      arm: configure(`assets/textures/${name}_arm.jpg`, false)
    };
    this.pbrCache.set(key, set);
    return set;
  }

  /**
   * Clones a rigged Mixamo GLB via SkeletonUtils.clone() so bone bindings stay independent,
   * locates Mixamo upper-body bones for procedural tactical aiming & hunched zombie animation,
   * and compensates Mixamo's 0.01 cm root scale with a 100x socket scale.
   */
  public instantiateRiggedActor(
    gltf: GLTF,
    options: {
      tint: number;
      emissive?: number;
      emissiveIntensity?: number;
      scale?: number;
      scaleVec?: [number, number, number];
      roughness?: number;
      metalness?: number;
      castShadow?: boolean;
      isZombie?: boolean;
      zombieVariant?: 'default' | 'spitter' | 'bloodied' | 'shadow';
    }
  ): RiggedActorInstance {
    const root = new THREE.Group();
    const cloned = SkeletonUtils.clone(gltf.scene);
    if (options.scaleVec) {
      cloned.scale.set(options.scaleVec[0], options.scaleVec[1], options.scaleVec[2]);
    } else {
      cloned.scale.setScalar(options.scale ?? 1.0);
    }
    cloned.rotation.y = Math.PI;
    root.add(cloned);

    const meshes: THREE.SkinnedMesh[] = [];
    const materials: THREE.Material[] = [];
    let rightHandBone: THREE.Bone | null = null;
    let headBone: THREE.Bone | null = null;
    let spineBone: THREE.Bone | null = null;
    let spine2Bone: THREE.Bone | null = null;
    let leftArmBone: THREE.Bone | null = null;
    let leftForeArmBone: THREE.Bone | null = null;
    let rightArmBone: THREE.Bone | null = null;
    let rightForeArmBone: THREE.Bone | null = null;

    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        const bn = bone.name;
        if (bn.endsWith('RightHand') && !rightHandBone) rightHandBone = bone;
        if (bn.endsWith('Head') && !headBone) headBone = bone;
        if (bn.endsWith('Spine1') && !spineBone) spineBone = bone;
        if (bn.endsWith('Spine2') && !spine2Bone) spine2Bone = bone;
        if (bn.endsWith('LeftArm') && !leftArmBone) leftArmBone = bone;
        if (bn.endsWith('LeftForeArm') && !leftForeArmBone) leftForeArmBone = bone;
        if (bn.endsWith('RightArm') && !rightArmBone) rightArmBone = bone;
        if (bn.endsWith('RightForeArm') && !rightForeArmBone) rightForeArmBone = bone;
      }
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const sm = obj as THREE.SkinnedMesh;
        const isVisorSubmesh = sm.name.toLowerCase().includes('visor');
        // Hide sleek sci-fi helmet visor on zombies so they look organic/horrific, NOT space marines!
        if (options.isZombie && isVisorSubmesh) {
          sm.visible = false;
        }
        sm.castShadow = (options.castShadow ?? true) && !isVisorSubmesh;
        sm.receiveShadow = true;
        sm.frustumCulled = false;
        meshes.push(sm);

        const origMat = sm.material as THREE.MeshStandardMaterial;
        const clonedMat = origMat.clone();
        if (options.isZombie) {
          // Gritty matte necrotic skin + tattered bloodstained quarantine cloth (ZERO neon plastic glow!)
          clonedMat.map = this.getZombieSkinTexture(options.zombieVariant ?? 'default');
          clonedMat.metalnessMap = null;
          clonedMat.roughnessMap = null;
          clonedMat.color = new THREE.Color(options.tint);
          clonedMat.roughness = 0.96;
          clonedMat.metalness = 0.02;
          clonedMat.emissive = new THREE.Color(0x000000);
          clonedMat.emissiveIntensity = 0.0;
        } else {
          // Matte tactical Kevlar & woven ripstop gear (NEVER glossy silver chrome robot!)
          clonedMat.color = new THREE.Color(options.tint).lerp(origMat.color, 0.38);
          clonedMat.emissive = new THREE.Color(options.emissive ?? 0x000000);
          clonedMat.emissiveIntensity = options.emissive !== undefined ? (options.emissiveIntensity ?? 0.04) : 0.0;
          clonedMat.roughness = options.roughness ?? 0.86;
          clonedMat.metalness = options.metalness ?? 0.08;
        }
        sm.material = clonedMat;
        materials.push(clonedMat);
      }
    });

    let weaponSocket: THREE.Group | null = null;
    if (rightHandBone && !options.isZombie) {
      weaponSocket = new THREE.Group();
      weaponSocket.name = 'weaponSocket';
      // Mixamo Character root has scale 0.01 (cm -> m), so bone local space is 100x centimeters!
      weaponSocket.scale.setScalar(100);
      weaponSocket.position.set(1.0, 12.0, 2.5);
      // RightHand +Y points forward down the forearm when arm is aimed -> rotate -90 deg X so weapon +Z points straight forward!
      weaponSocket.rotation.set(-Math.PI * 0.48, 0.04, -0.06);
      (rightHandBone as THREE.Bone).add(weaponSocket);
    }

    const mixer = new THREE.AnimationMixer(cloned);
    const actions: Record<string, THREE.AnimationAction> = {};
    for (const clip of gltf.animations) {
      actions[clip.name] = mixer.clipAction(clip);
    }
    if (actions.Idle) {
      actions.Idle.play();
    } else if (gltf.animations[0]) {
      actions[gltf.animations[0].name].play();
    }

    return {
      root,
      model: cloned,
      mixer,
      actions,
      weaponSocket,
      headBone,
      spineBone,
      spine2Bone,
      leftArmBone,
      leftForeArmBone,
      rightArmBone,
      rightForeArmBone,
      meshes,
      materials
    };
  }

  private getMergedWeaponGeometry(weaponId: WeaponId): THREE.BufferGeometry {
    const cached = this.weaponGeomCache.get(weaponId);
    if (cached) return cached;

    const parts: THREE.BufferGeometry[] = [];
    if (weaponId === 'm4a1') {
      parts.push(
        xformGeom(new THREE.BoxGeometry(0.065, 0.09, 0.28), 0, 0, 0),
        xformGeom(new THREE.BoxGeometry(0.056, 0.064, 0.28), 0, 0.008, 0.26),
        xformGeom(new THREE.CylinderGeometry(0.013, 0.013, 0.28, 8), 0, 0.01, 0.48, Math.PI / 2),
        xformGeom(new THREE.CylinderGeometry(0.02, 0.02, 0.12, 8), 0, 0.01, 0.62, Math.PI / 2),
        xformGeom(new THREE.BoxGeometry(0.052, 0.11, 0.24), 0, -0.015, -0.25),
        xformGeom(new THREE.BoxGeometry(0.036, 0.17, 0.068), 0, -0.11, 0.06, 0.18),
        xformGeom(new THREE.BoxGeometry(0.034, 0.11, 0.045), 0, -0.085, -0.08, -0.32),
        xformGeom(new THREE.BoxGeometry(0.048, 0.054, 0.1), 0, 0.07, 0.02)
      );
    } else if (weaponId === 'benelli_m4') {
      parts.push(
        xformGeom(new THREE.BoxGeometry(0.062, 0.08, 0.26), 0, 0, 0),
        xformGeom(new THREE.CylinderGeometry(0.017, 0.017, 0.56, 8), 0, 0.02, 0.38, Math.PI / 2),
        xformGeom(new THREE.CylinderGeometry(0.014, 0.014, 0.48, 8), 0, -0.012, 0.34, Math.PI / 2),
        xformGeom(new THREE.BoxGeometry(0.056, 0.058, 0.22), 0, -0.014, 0.26),
        xformGeom(new THREE.BoxGeometry(0.05, 0.105, 0.3), 0, -0.02, -0.26, 0.08)
      );
    } else if (weaponId === 'compound_bow') {
      parts.push(
        xformGeom(new THREE.BoxGeometry(0.035, 0.44, 0.055), 0, 0, 0),
        xformGeom(new THREE.BoxGeometry(0.026, 0.36, 0.03), 0, 0.34, -0.06, -0.35),
        xformGeom(new THREE.BoxGeometry(0.026, 0.36, 0.03), 0, -0.34, -0.06, 0.35),
        xformGeom(new THREE.CylinderGeometry(0.055, 0.055, 0.022, 10), 0, 0.5, -0.12, 0, 0, Math.PI / 2),
        xformGeom(new THREE.CylinderGeometry(0.055, 0.055, 0.022, 10), 0, -0.5, -0.12, 0, 0, Math.PI / 2),
        xformGeom(new THREE.CylinderGeometry(0.006, 0.006, 0.74, 6), 0.02, 0.02, 0.24, Math.PI / 2),
        xformGeom(new THREE.CylinderGeometry(0.01, 0.01, 0.24, 6), 0, -0.08, 0.14, Math.PI / 2)
      );
    } else if (weaponId === 'glock17_sup') {
      parts.push(
        xformGeom(new THREE.BoxGeometry(0.038, 0.048, 0.2), 0, 0.02, 0.06),
        xformGeom(new THREE.BoxGeometry(0.036, 0.03, 0.18), 0, -0.012, 0.04),
        xformGeom(new THREE.BoxGeometry(0.034, 0.115, 0.048), 0, -0.068, -0.03, -0.25),
        xformGeom(new THREE.CylinderGeometry(0.018, 0.018, 0.2, 8), 0, 0.02, 0.25, Math.PI / 2)
      );
    } else {
      parts.push(
        xformGeom(new THREE.BoxGeometry(0.056, 0.082, 0.32), 0, 0.01, 0.06),
        xformGeom(new THREE.CylinderGeometry(0.013, 0.013, 0.16, 8), 0, 0.012, 0.28, Math.PI / 2),
        xformGeom(new THREE.BoxGeometry(0.028, 0.19, 0.044), 0, -0.11, 0.1, 0.22),
        xformGeom(new THREE.BoxGeometry(0.042, 0.08, 0.2), 0, 0, -0.18),
        xformGeom(new THREE.BoxGeometry(0.04, 0.042, 0.075), 0, 0.066, 0.04)
      );
    }

    const merged = mergeGeometries(parts, false);
    merged.userData.sharedGeometry = true;
    this.weaponGeomCache.set(weaponId, merged);
    return merged;
  }

  /**
   * Builds a SINGLE draw-call merged realistic PBR weapon assembly (cuts ~72 draw calls per firefight!).
   */
  public buildWeaponModel(weaponId: WeaponId): THREE.Group {
    const g = new THREE.Group();
    g.name = `weapon_${weaponId}`;
    const mesh = new THREE.Mesh(this.getMergedWeaponGeometry(weaponId), this.sharedWeaponMat);
    mesh.castShadow = false; // Hand shadows covered by actor mesh; saves shadow pass draw calls!
    g.add(mesh);

    const muzzle = new THREE.Object3D();
    muzzle.name = 'muzzle';
    muzzle.position.set(0, 0.015, weaponId === 'glock17_sup' ? 0.36 : 0.66);
    g.add(muzzle);
    return g;
  }

  /**
   * Attaches survivor-specific full-scale tactical kit (100x bone space compensation!) + glowing forearm bite bandage.
   * Merged cleanly into minimal draw calls (3 total for the hero survivor).
   */
  public decorateSurvivorKit(actor: RiggedActorInstance, profile: SurvivorProfile): void {
    let spineBone: THREE.Bone | null = null;
    let leftForearm: THREE.Bone | null = null;
    actor.model.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        if (obj.name.endsWith('Spine2')) spineBone = obj as THREE.Bone;
        if (obj.name.endsWith('LeftForeArm')) leftForearm = obj as THREE.Bone;
      }
    });

    // 1. Forearm Bite Scar Bandage (signature FALSE POSITIVE story hook, true 1:1 scale!)
    if (leftForearm) {
      const bandage = new THREE.Mesh(
        new THREE.CylinderGeometry(5.8, 5.4, 14, 10),
        new THREE.MeshStandardMaterial({
          color: 0xd8cfc2,
          emissive: 0x991616,
          emissiveIntensity: 0.55,
          roughness: 0.88
        })
      );
      bandage.position.set(0, 12, 0);
      (leftForearm as THREE.Bone).add(bandage);
    }

    // 2. Head Visor + CBRN Twin-Filter Respirator (merged 1 draw call, flush to helmet!)
    if (actor.headBone) {
      const headParts: THREE.BufferGeometry[] = [
        xformGeom(new THREE.BoxGeometry(10.5, 3.6, 3.2), 0, 11.2, 9.6)
      ];
      if (profile.visual.kitStyle === 'cbrn') {
        headParts.push(
          xformGeom(new THREE.CylinderGeometry(3.4, 3.4, 5.2, 8), -6.5, 4.5, 10.8, 0, 0, Math.PI * 0.35),
          xformGeom(new THREE.CylinderGeometry(3.4, 3.4, 5.2, 8), 6.5, 4.5, 10.8, 0, 0, -Math.PI * 0.35)
        );
      }
      const headMesh = new THREE.Mesh(
        mergeGeometries(headParts, false),
        new THREE.MeshStandardMaterial({
          color: profile.visual.visorColor,
          emissive: profile.visual.visorColor,
          emissiveIntensity: 0.75,
          roughness: 0.22,
          metalness: 0.75
        })
      );
      actor.headBone.add(headMesh);
    }

    // 3. Slim Contoured Military Tactical Pack / CBRN Canisters / Quiver / EOD Collar (merged 1 draw call!)
    if (spineBone) {
      const packParts: THREE.BufferGeometry[] = [
        // Slimmer contoured MOLLE pack body + upper flap + lower pouch + radio whip antenna
        xformGeom(new THREE.BoxGeometry(19, 25, 7.5), 0, 8, -13.5),
        xformGeom(new THREE.BoxGeometry(20, 7, 8.5), 0, 19, -14.0),
        xformGeom(new THREE.BoxGeometry(15, 9.5, 4.2), 0, 3, -18.5),
        xformGeom(new THREE.CylinderGeometry(0.9, 1.1, 28, 6), -9.5, 23, -15, -0.12)
      ];
      if (profile.visual.kitStyle === 'cbrn') {
        packParts.push(
          xformGeom(new THREE.CylinderGeometry(4.8, 4.8, 25, 10), -5.8, 10, -18.5),
          xformGeom(new THREE.CylinderGeometry(4.8, 4.8, 25, 10), 5.8, 10, -18.5)
        );
      } else if (profile.visual.kitStyle === 'stealth') {
        packParts.push(xformGeom(new THREE.CylinderGeometry(4.0, 3.4, 44, 8), 11, 14, -17, 0, 0, -0.32));
      } else if (profile.visual.kitStyle === 'heavy') {
        packParts.push(
          xformGeom(new THREE.TorusGeometry(15, 3.8, 8, 12), 0, 26, 0, Math.PI / 2),
          xformGeom(new THREE.BoxGeometry(26, 30, 10), 0, 8, -15)
        );
      } else if (profile.visual.kitStyle === 'medic') {
        packParts.push(
          xformGeom(new THREE.CylinderGeometry(3.0, 3.0, 16, 8), -11, 14, -18),
          xformGeom(new THREE.CylinderGeometry(3.0, 3.0, 16, 8), 11, 14, -18)
        );
      }
      const packColor =
        profile.visual.kitStyle === 'recon'
          ? 0x383f33
          : profile.visual.kitStyle === 'cbrn'
          ? 0x2c3338
          : profile.visual.kitStyle === 'stealth'
          ? 0x242930
          : 0x363b42;
      const packMesh = new THREE.Mesh(
        mergeGeometries(packParts, false),
        new THREE.MeshStandardMaterial({
          color: packColor,
          roughness: 0.90,
          metalness: 0.08
        })
      );
      packMesh.castShadow = false;
      (spineBone as THREE.Bone).add(packMesh);

      // Crisp subtle tactical accent strip / IFF strobe patch on upper pack
      const patch = new THREE.Mesh(
        new THREE.BoxGeometry(8.5, 2.2, 1.2),
        new THREE.MeshStandardMaterial({
          color: profile.visual.accentColor,
          emissive: profile.visual.visorColor,
          emissiveIntensity: 0.32,
          roughness: 0.65
        })
      );
      patch.position.set(0, 18.5, -18.5);
      (spineBone as THREE.Bone).add(patch);
    }
  }

  /**
   * Purge Corps tactical equipment (merged into <= 1 extra mesh per trooper + weapon).
   */
  public decorateHumanEnemy(actor: RiggedActorInstance, spec: HumanSpec): { laserLine?: THREE.Line } {
    if (actor.weaponSocket) {
      const weaponId: WeaponId =
        spec.id === 'breacher' ? 'benelli_m4' : spec.id === 'shield' ? 'glock17_sup' : 'm4a1';
      actor.weaponSocket.add(this.buildWeaponModel(weaponId));
    }

    if (actor.headBone) {
      const visor = new THREE.Mesh(
        new THREE.BoxGeometry(11.0, 3.6, 3.5),
        new THREE.MeshStandardMaterial({
          color: spec.visorColor,
          emissive: spec.visorColor,
          emissiveIntensity: 1.6,
          roughness: 0.2
        })
      );
      visor.position.set(0, 11.2, 9.8);
      actor.headBone.add(visor);
    }

    let leftForearm: THREE.Bone | null = null;
    let spineBone: THREE.Bone | null = null;
    actor.model.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        if (obj.name.endsWith('LeftForeArm')) leftForearm = obj as THREE.Bone;
        if (obj.name.endsWith('Spine2')) spineBone = obj as THREE.Bone;
      }
    });

    if (spec.hasShield && leftForearm) {
      const shieldMesh = new THREE.Mesh(
        new THREE.BoxGeometry(58, 112, 6),
        new THREE.MeshStandardMaterial({ color: 0x1a2028, roughness: 0.42, metalness: 0.82 })
      );
      shieldMesh.position.set(8, 16, 28);
      shieldMesh.rotation.set(0, Math.PI * 0.4, 0);
      (leftForearm as THREE.Bone).add(shieldMesh);
    }

    if (spec.isBoss && spineBone) {
      const vents = mergeGeometries(
        [
          xformGeom(new THREE.CylinderGeometry(7.5, 7.5, 36, 8), -24, 26, -18),
          xformGeom(new THREE.CylinderGeometry(7.5, 7.5, 36, 8), 24, 26, -18)
        ],
        false
      );
      const ventMesh = new THREE.Mesh(
        vents,
        new THREE.MeshStandardMaterial({
          color: 0xff5511,
          emissive: 0xff3300,
          emissiveIntensity: 2.2,
          roughness: 0.25
        })
      );
      (spineBone as THREE.Bone).add(ventMesh);
    }

    let laserLine: THREE.Line | undefined;
    if (spec.hasLaserSight) {
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 1.5, 0.45),
        new THREE.Vector3(0, 1.4, 28)
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: 0xff2424,
        transparent: true,
        opacity: 0.58,
        blending: THREE.AdditiveBlending
      });
      laserLine = new THREE.Line(geom, mat);
      laserLine.frustumCulled = false;
      actor.root.add(laserLine);
    }

    return { laserLine };
  }

  /**
   * Unmistakable Infected Horror Mutations:
   * - Glowing sunken infected eyes on EVERY zombie so you recognize undead immediately vs soldiers
   * - Jagged dorsal bone/flesh growths, glowing Bio-Spitter throat sacs, & Specimen-0 tyrant spines!
   */
  public decorateZombie(actor: RiggedActorInstance, spec: ZombieSpec): void {
    const eyeCol =
      spec.id === 'spitter'
        ? 0x77ff22
        : spec.id === 'stalker'
        ? 0x99e0ff
        : spec.id === 'sprinter' || spec.id === 'specimen0'
        ? 0xff2218
        : 0xd8a832;

    // 1. Sunken glowing infected eyes on EVERY zombie (1 tiny merged mesh on headBone)
    if (actor.headBone) {
      const headParts: THREE.BufferGeometry[] = [
        xformGeom(new THREE.SphereGeometry(2.1, 6, 6), -3.8, 10.5, 11.2),
        xformGeom(new THREE.SphereGeometry(2.1, 6, 6), 3.8, 10.5, 11.2)
      ];
      if (spec.id === 'spitter') {
        headParts.push(xformGeom(new THREE.SphereGeometry(7.2, 10, 8), 0, -2.0, 9.8));
      }
      const eyeMesh = new THREE.Mesh(
        mergeGeometries(headParts, false),
        new THREE.MeshStandardMaterial({
          color: eyeCol,
          emissive: eyeCol,
          emissiveIntensity: spec.id === 'spitter' ? 1.1 : 2.1,
          roughness: 0.3
        })
      );
      actor.headBone.add(eyeMesh);
    }

    // 2. Dark calcified jagged dorsal bone spines (terrifying organic horror — ZERO glowing neon-pink cones!)
    if (actor.spine2Bone) {
      const spineParts: THREE.BufferGeometry[] = [];
      if (spec.id === 'specimen0' || spec.id === 'brute') {
        // Sharp curved dark chitinous tyrant dorsal ridges sweeping cleanly down the back
        spineParts.push(
          xformGeom(new THREE.ConeGeometry(3.4, 20, 5), -9, 20, -16, -0.78, 0, 0.28),
          xformGeom(new THREE.ConeGeometry(4.2, 26, 5), 0, 23, -18, -0.72),
          xformGeom(new THREE.ConeGeometry(3.4, 20, 5), 9, 20, -16, -0.78, 0, -0.28),
          xformGeom(new THREE.ConeGeometry(3.2, 18, 5), -4, 11, -17, -0.92, 0, 0.14),
          xformGeom(new THREE.ConeGeometry(3.2, 18, 5), 4, 11, -17, -0.92, 0, -0.14)
        );
      } else {
        // Hunched ragged organic growths / torn spine shards so every shambler/sprinter reads as mutated undead!
        spineParts.push(
          xformGeom(new THREE.ConeGeometry(3.0, 14, 5), -3, 17, -15, -0.78, 0, 0.2),
          xformGeom(new THREE.ConeGeometry(3.5, 17, 5), 2, 11, -16, -0.85, 0, -0.15),
          xformGeom(new THREE.ConeGeometry(2.6, 12, 5), 6, 20, -14, -0.68, 0, -0.28)
        );
      }
      const ridgeMat = new THREE.MeshStandardMaterial({
        color: spec.id === 'specimen0' ? 0x382022 : spec.id === 'spitter' ? 0x3b5824 : 0x3a2422,
        emissive: spec.id === 'specimen0' ? 0x5c0c12 : spec.id === 'spitter' ? 0x285412 : 0x1a0606,
        emissiveIntensity: spec.id === 'specimen0' ? 0.45 : spec.id === 'spitter' ? 0.55 : 0.18,
        roughness: 0.88,
        metalness: 0.04
      });
      actor.spine2Bone.add(new THREE.Mesh(mergeGeometries(spineParts, false), ridgeMat));
    }
  }

  /**
   * Procedural upper-body tactical shoulder-aim override for Player & Purge Corps troopers.
   * Verified Mixamo local axes:
   * - RightShoulder (+90 Z): RightArm +X = World UP, +Y = Right, +Z = Forward -> +rotX swings arm FORWARD, +rotZ lowers arm!
   * - LeftShoulder (180 on 1,1,0): LeftArm +X = World UP, +Y = Left, +Z = Backward -> -rotX swings arm FORWARD, +rotZ lowers arm!
   */
  public applyTacticalAimPose(
    actor: RiggedActorInstance,
    aimPitch: number,
    recoilKick: number,
    isCrouching: boolean
  ): void {
    const p = THREE.MathUtils.clamp(aimPitch, -0.75, 0.75);
    if (actor.spineBone) {
      actor.spineBone.rotation.x += isCrouching ? 0.24 : 0.06;
    }
    if (actor.spine2Bone) {
      actor.spine2Bone.rotation.x = -p * 0.45 - recoilKick * 0.25;
      actor.spine2Bone.rotation.y = 0.24; // Combat blading stance
    }
    if (actor.rightArmBone) {
      // Swing right arm forward to chest/shoulder rifle ready stance (NEVER overhead!)
      actor.rightArmBone.rotation.set(1.26, 0.08, 0.44 - p * 0.55 - recoilKick * 0.45);
    }
    if (actor.rightForeArmBone) {
      actor.rightForeArmBone.rotation.set(0.28, 0.0, 0.14);
    }
    if (actor.leftArmBone) {
      // Bring left support arm forward & across chest to cradle rifle handguard
      actor.leftArmBone.rotation.set(-1.12, -0.14, 0.52 - p * 0.48);
    }
    if (actor.leftForeArmBone) {
      actor.leftForeArmBone.rotation.set(-0.62, 0.0, 0.22);
    }
    if (actor.headBone) {
      actor.headBone.rotation.x = -p * 0.35;
      actor.headBone.rotation.y = -0.2;
    }
  }

  /**
   * Procedural hunched undead silhouette & clawing lunge pose for Zombies.
   * Reaches BOTH arms aggressively forward with gnarled hunch & twitching head!
   */
  public applyZombieHunchPose(
    actor: RiggedActorInstance,
    specId: ZombieSpec['id'],
    timeSec: number,
    seedPhase: number,
    attackLunge: number
  ): void {
    const sway = Math.sin(timeSec * (specId === 'sprinter' ? 9.5 : 4.2) + seedPhase);
    const twitch = Math.sin(timeSec * 13.0 + seedPhase * 2.3) * 0.09;

    if (actor.spineBone) {
      actor.spineBone.rotation.x += specId === 'sprinter' ? 0.48 : specId === 'brute' ? 0.4 : 0.34;
      actor.spineBone.rotation.z += sway * 0.14;
    }
    if (actor.spine2Bone) {
      actor.spine2Bone.rotation.x += 0.28 + attackLunge * 0.35;
      actor.spine2Bone.rotation.z -= sway * 0.1;
    }
    if (actor.headBone) {
      actor.headBone.rotation.x -= 0.32;
      actor.headBone.rotation.z = 0.28 + sway * 0.16 + twitch;
    }
    // Outstretched grasping zombie arms reaching straight forward toward prey!
    if (actor.rightArmBone) {
      actor.rightArmBone.rotation.set(1.38 + sway * 0.16 + attackLunge * 0.3, 0.0, 0.34 - attackLunge * 0.42);
    }
    if (actor.rightForeArmBone) {
      actor.rightForeArmBone.rotation.set(0.32 + attackLunge * 0.35, 0.0, 0.22);
    }
    if (actor.leftArmBone) {
      actor.leftArmBone.rotation.set(-1.38 + sway * 0.16 - attackLunge * 0.3, 0.0, 0.34 - attackLunge * 0.42);
    }
    if (actor.leftForeArmBone) {
      actor.leftForeArmBone.rotation.set(-0.32 - attackLunge * 0.35, 0.0, 0.22);
    }
  }

  public disposeObjectHierarchy(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.geometry && !mesh.userData.sharedGeometry && !mesh.geometry.userData?.sharedGeometry) {
        mesh.geometry.dispose();
      }
      if (mesh.material) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m.userData?.sharedMaterial) {
            m.dispose();
          }
        }
      }
    });
  }
}
