import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  Fn,
  uniform,
  positionWorld,
  float,
  clamp,
  smoothstep,
  sub,
  dot,
  length,
  materialOpacity
} from 'three/tsl';

/**
 * Shared TSL Wall-Occlusion Cutaway Uniforms.
 * Compiled natively to WGSL (WebGPU) or GLSL (WebGL2Backend) via three/tsl.
 * Multiplies materialOpacity instead of overwriting base opacity so PBR reflections and shadows remain intact.
 */
export const uCutawayPlayerPos = uniform(new THREE.Vector3(0, 1.2, 0));
export const uCutawayCameraPos = uniform(new THREE.Vector3(0, 18, 18));
export const uCutawayEnabled = uniform(0.0);
export const uCutawayRadius = uniform(3.8);

export function updateWallCutawayUniforms(
  playerPos: THREE.Vector3,
  cameraPos: THREE.Vector3,
  enabled: boolean
): void {
  uCutawayPlayerPos.value.set(playerPos.x, playerPos.y + 1.1, playerPos.z);
  uCutawayCameraPos.value.copy(cameraPos);
  uCutawayEnabled.value = enabled ? 1.0 : 0.0;
}

export interface CutawayMaterialParams {
  color?: number;
  map?: THREE.Texture | null;
  normalMap?: THREE.Texture | null;
  roughnessMap?: THREE.Texture | null;
  metalnessMap?: THREE.Texture | null;
  aoMap?: THREE.Texture | null;
  roughness?: number;
  metalness?: number;
  emissive?: number;
  emissiveIntensity?: number;
}

/**
 * Creates a MeshStandardNodeMaterial with a TSL opacityNode sightline cutaway cylinder
 * between cameraWorldPos and playerWorldPos so tall roofs, brick depot walls, and railcar tops
 * smoothly fade open in Elevated Telephoto & True Orthographic Isometric modes.
 */
export function createCutawayStandardMaterial(
  params: CutawayMaterialParams,
  useNodeMaterial = true
): THREE.Material {
  if (!useNodeMaterial) {
    const mat = new THREE.MeshStandardMaterial({
      color: params.color ?? 0xffffff,
      map: params.map ?? null,
      normalMap: params.normalMap ?? null,
      roughnessMap: params.roughnessMap ?? null,
      metalnessMap: params.metalnessMap ?? null,
      aoMap: params.aoMap ?? null,
      roughness: params.roughness ?? 0.85,
      metalness: params.metalness ?? 0.1,
      emissive: params.emissive !== undefined ? new THREE.Color(params.emissive) : new THREE.Color(0x000000),
      emissiveIntensity: params.emissiveIntensity ?? 0
    });
    return mat;
  }

  const mat = new MeshStandardNodeMaterial({
    color: params.color ?? 0xffffff,
    map: params.map ?? null,
    normalMap: params.normalMap ?? null,
    roughnessMap: params.roughnessMap ?? null,
    metalnessMap: params.metalnessMap ?? null,
    aoMap: params.aoMap ?? null,
    roughness: params.roughness ?? 0.85,
    metalness: params.metalness ?? 0.1,
    emissive: params.emissive !== undefined ? new THREE.Color(params.emissive) : new THREE.Color(0x000000),
    emissiveIntensity: params.emissiveIntensity ?? 0,
    transparent: true
  });

  // TSL Fn(): compute perpendicular distance from fragment to camera->player sightline segment
  const sightlineCutaway = Fn(() => {
    const seg = sub(uCutawayPlayerPos, uCutawayCameraPos);
    const segLenSq = dot(seg, seg).max(float(0.001));
    const toFrag = sub(positionWorld, uCutawayCameraPos);
    const t = clamp(dot(toFrag, seg).div(segLenSq), float(0.05), float(0.95));
    const closest = uCutawayCameraPos.add(seg.mul(t));
    const distToRay = length(sub(positionWorld, closest));

    // Only cut away tall geometry above waist height (> 1.45m) that lies between camera and player
    const heightMask = smoothstep(float(1.35), float(2.15), positionWorld.y);
    const betweenMask = smoothstep(float(0.08), float(0.2), t).mul(
      float(1.0).sub(smoothstep(float(0.86), float(0.96), t))
    );
    const radiusFade = smoothstep(uCutawayRadius.mul(0.45), uCutawayRadius, distToRay);
    const cutFactor = float(1.0).sub(
      float(1.0).sub(radiusFade).mul(heightMask).mul(betweenMask).mul(uCutawayEnabled).mul(0.82)
    );
    return materialOpacity.mul(cutFactor);
  });

  mat.opacityNode = sightlineCutaway();
  return mat;
}
