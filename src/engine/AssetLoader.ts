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

export class AssetLoader {
  private gltfLoader: GLTFLoader;
  private ktx2Loader: KTX2Loader;
  private texLoader: THREE.TextureLoader;
  private cdnPrefix: string;

  private gltfCache = new Map<string, GLTF>();
  private pbrCache = new Map<string, PBRTextureSet>();
  private weaponGeomCache = new Map<WeaponId, THREE.BufferGeometry>();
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
      color: 0x2a3036,
      roughness: 0.42,
      metalness: 0.78
    });
    this.sharedWeaponMat.userData.sharedMaterial = true;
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
   * locates RightHand bone by suffix (GLTFLoader strips colons), compensates Mixamo's 0.01 cm root scale
   * with a 100x socket scale so weapons and kits render at true 1:1 realistic world scale!
   */
  public instantiateRiggedActor(
    gltf: GLTF,
    options: {
      tint: number;
      emissive?: number;
      emissiveIntensity?: number;
      scale?: number;
      roughness?: number;
      metalness?: number;
      castShadow?: boolean;
    }
  ): RiggedActorInstance {
    const root = new THREE.Group();
    const cloned = SkeletonUtils.clone(gltf.scene);
    const scale = options.scale ?? 1.0;
    cloned.scale.setScalar(scale);
    cloned.rotation.y = Math.PI;
    root.add(cloned);

    const meshes: THREE.SkinnedMesh[] = [];
    const materials: THREE.Material[] = [];
    let rightHandBone: THREE.Bone | null = null;
    let headBone: THREE.Bone | null = null;

    cloned.traverse((obj) => {
      if ((obj as THREE.Bone).isBone) {
        const bone = obj as THREE.Bone;
        if (bone.name.endsWith('RightHand') && !rightHandBone) rightHandBone = bone;
        if (bone.name.endsWith('Head') && !headBone) headBone = bone;
      }
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        const sm = obj as THREE.SkinnedMesh;
        // Blueprint Thermal Guardrail #4: castShadow only on primary body mesh, not tiny visor submesh
        const isVisorSubmesh = sm.name.toLowerCase().includes('visor');
        sm.castShadow = (options.castShadow ?? true) && !isVisorSubmesh;
        sm.receiveShadow = true;
        sm.frustumCulled = false;
        meshes.push(sm);

        const origMat = sm.material as THREE.MeshStandardMaterial;
        const clonedMat = origMat.clone();
        clonedMat.color = new THREE.Color(options.tint).lerp(origMat.color, 0.35);
        if (options.emissive !== undefined) {
          clonedMat.emissive = new THREE.Color(options.emissive);
          clonedMat.emissiveIntensity = options.emissiveIntensity ?? 0.05;
        }
        if (options.roughness !== undefined) clonedMat.roughness = options.roughness;
        if (options.metalness !== undefined) clonedMat.metalness = options.metalness;
        sm.material = clonedMat;
        materials.push(clonedMat);
      }
    });

    let weaponSocket: THREE.Group | null = null;
    if (rightHandBone) {
      weaponSocket = new THREE.Group();
      weaponSocket.name = 'weaponSocket';
      // Mixamo Character root has scale 0.01 (cm -> m), so bone local space is 100x centimeters!
      weaponSocket.scale.setScalar(100);
      weaponSocket.position.set(1.5, 11.5, 4.5);
      weaponSocket.rotation.set(Math.PI * 0.92, Math.PI * 0.05, 0.08);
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

    // 3. Tactical Backpack / Quiver / EOD-9 Collar / Medic Bio-Vials (merged 1 draw call!)
    if (spineBone) {
      const packParts: THREE.BufferGeometry[] = [
        xformGeom(
          new THREE.BoxGeometry(
            profile.visual.kitStyle === 'heavy' ? 36 : 28,
            profile.visual.kitStyle === 'heavy' ? 42 : 34,
            16
          ),
          0,
          8,
          -18
        )
      ];
      if (profile.visual.kitStyle === 'stealth') {
        packParts.push(xformGeom(new THREE.CylinderGeometry(5, 4, 52, 8), 14, 14, -21, 0, 0, -0.32));
      } else if (profile.visual.kitStyle === 'heavy') {
        packParts.push(xformGeom(new THREE.TorusGeometry(17, 4.5, 8, 12), 0, 26, 0, Math.PI / 2));
      } else if (profile.visual.kitStyle === 'medic') {
        packParts.push(xformGeom(new THREE.CylinderGeometry(3.6, 3.6, 20, 8), -15, 16, -22));
      }
      const packColor = profile.visual.kitStyle === 'recon' ? 0x373f33 : profile.visual.accentColor;
      const packMesh = new THREE.Mesh(
        mergeGeometries(packParts, false),
        new THREE.MeshStandardMaterial({
          color: packColor,
          roughness: 0.85,
          metalness: 0.18
        })
      );
      packMesh.castShadow = false;
      (spineBone as THREE.Bone).add(packMesh);
    }
  }

  /**
   * Purge Corps tactical equipment (merged into <= 1 extra mesh per trooper + weapon = super low draw calls!).
   */
  public decorateHumanEnemy(actor: RiggedActorInstance, spec: HumanSpec): { laserLine?: THREE.Line } {
    if (actor.weaponSocket) {
      const weaponId: WeaponId =
        spec.id === 'breacher' ? 'benelli_m4' : spec.id === 'shield' ? 'glock17_sup' : 'm4a1';
      actor.weaponSocket.add(this.buildWeaponModel(weaponId));
    }

    if (actor.headBone) {
      const visor = new THREE.Mesh(
        new THREE.BoxGeometry(11.0, 3.8, 3.5),
        new THREE.MeshStandardMaterial({
          color: spec.visorColor,
          emissive: spec.visorColor,
          emissiveIntensity: 1.5,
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
        new THREE.BoxGeometry(62, 118, 7),
        new THREE.MeshStandardMaterial({ color: 0x1e242b, roughness: 0.45, metalness: 0.78 })
      );
      shieldMesh.position.set(8, 16, 28);
      shieldMesh.rotation.set(0, Math.PI * 0.4, 0);
      (leftForearm as THREE.Bone).add(shieldMesh);
    }

    if (spec.isBoss && spineBone) {
      // Commander Vance ("The Warden"): merged twin glowing shoulder vent canisters
      const vents = mergeGeometries(
        [
          xformGeom(new THREE.CylinderGeometry(7.5, 7.5, 36, 8), -26, 26, -18),
          xformGeom(new THREE.CylinderGeometry(7.5, 7.5, 36, 8), 26, 26, -18)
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
        new THREE.Vector3(0, 1.55, 0.4),
        new THREE.Vector3(0, 1.4, 48)
      ]);
      const mat = new THREE.LineBasicMaterial({ color: 0xff1e1e, transparent: true, opacity: 0.8 });
      laserLine = new THREE.Line(geom, mat);
      laserLine.frustumCulled = false;
      actor.root.add(laserLine);
    }

    return { laserLine };
  }

  /**
   * Infected mutations (merged cleanly so every zombie stays at 1-2 draw calls max!).
   * Uses 100x bone-space scale for glowing Bio-Spitter throat sacs & Specimen-0 dorsal weak points.
   */
  public decorateZombie(actor: RiggedActorInstance, spec: ZombieSpec): void {
    // Only add extra attachment mesh for Special Infected & Bosses to keep Shamblers/Sprinters at 1 draw call each!
    if (spec.id === 'spitter' && actor.headBone) {
      const sacParts = [
        xformGeom(new THREE.SphereGeometry(11.5, 10, 8), 0, -2, 11),
        xformGeom(new THREE.SphereGeometry(2.6, 6, 6), -4, 11, 12),
        xformGeom(new THREE.SphereGeometry(2.6, 6, 6), 4, 11, 12)
      ];
      const sacMesh = new THREE.Mesh(
        mergeGeometries(sacParts, false),
        new THREE.MeshStandardMaterial({
          color: 0x77ff22,
          emissive: 0x62ff2e,
          emissiveIntensity: 1.9,
          roughness: 0.25
        })
      );
      actor.headBone.add(sacMesh);
    } else if (spec.id === 'specimen0') {
      let spineBone: THREE.Bone | null = null;
      actor.model.traverse((obj) => {
        if ((obj as THREE.Bone).isBone && obj.name.endsWith('Spine2')) spineBone = obj as THREE.Bone;
      });
      if (spineBone) {
        const spikes = mergeGeometries(
          [
            xformGeom(new THREE.ConeGeometry(9.5, 36, 6), -14, 28, -18, -0.55),
            xformGeom(new THREE.ConeGeometry(10.5, 42, 6), 0, 32, -20, -0.55),
            xformGeom(new THREE.ConeGeometry(9.5, 36, 6), 14, 28, -18, -0.55)
          ],
          false
        );
        const ridgeMesh = new THREE.Mesh(
          spikes,
          new THREE.MeshStandardMaterial({
            color: 0xff2244,
            emissive: 0xff1133,
            emissiveIntensity: 2.2,
            roughness: 0.25
          })
        );
        (spineBone as THREE.Bone).add(ridgeMesh);
      }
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
