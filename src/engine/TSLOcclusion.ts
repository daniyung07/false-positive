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
import { detectMobileDevice } from '../config/thermalPresets';

/**
 * Shared TSL & WebGL2 Wall-Occlusion Cutaway Uniforms.
 * Compiled natively to WGSL (WebGPU) or GLSL (WebGL2Backend / WebGLRenderer) via three/tsl + onBeforeCompile.
 * Keeps walls & roofs strictly in the opaque pass during FPS/TPS (`transparent = false`) for full early-Z
 * and material-first opaque sorting, toggling transparency ONLY on camera mode transitions into TOP/ISO.
 */
export const uCutawayPlayerPos = uniform(new THREE.Vector3(0, 1.2, 0));
export const uCutawayCameraPos = uniform(new THREE.Vector3(0, 18, 18));
export const uCutawayEnabled = uniform(0.0);
export const uCutawayRadius = uniform(3.8);

/**
 * Shared WebGL2 uniform objects pointing directly at the same Vector3 instances (zero per-frame allocations).
 */
const webglCutawayUniforms = {
  uCutawayPlayerPos: { value: uCutawayPlayerPos.value },
  uCutawayCameraPos: { value: uCutawayCameraPos.value },
  uCutawayEnabled: { value: 0.0 },
  uCutawayRadius: { value: uCutawayRadius.value }
};

const trackedCutawayMaterials = new Set<THREE.Material>();
let cutawayEnabledState = false;

/**
 * Shared TSL Fn(): computes perpendicular distance from fragment to camera->player sightline segment
 * and multiplies materialOpacity so PBR reflections, normal maps, AO, and shadows remain intact.
 */
const sightlineCutawayNode = Fn(() => {
  const seg = sub(uCutawayPlayerPos, uCutawayCameraPos);
  const segLenSq = dot(seg, seg).max(float(0.001));
  const toFrag = sub(positionWorld, uCutawayCameraPos);
  const t = clamp(dot(toFrag, seg).div(segLenSq), float(0.05), float(0.95));
  const closest = uCutawayCameraPos.add(seg.mul(t));
  const distToRay = length(sub(positionWorld, closest));

  // Cut away geometry above the player's waist/chest (player-relative, so upper catwalks never vanish beneath feet!)
  const heightMask = smoothstep(
    uCutawayPlayerPos.y.add(float(0.25)),
    uCutawayPlayerPos.y.add(float(1.05)),
    positionWorld.y
  );
  const betweenMask = smoothstep(float(0.06), float(0.18), t).mul(
    float(1.0).sub(smoothstep(float(0.86), float(0.96), t))
  );
  const radiusFade = smoothstep(uCutawayRadius.mul(0.42), uCutawayRadius, distToRay);
  const cutFactor = float(1.0).sub(
    float(1.0).sub(radiusFade).mul(heightMask).mul(betweenMask).mul(uCutawayEnabled).mul(0.86)
  );
  return materialOpacity.mul(cutFactor);
});

/**
 * Enables or disables wall-cutaway transparency across all tracked cutaway materials.
 * Only mutates `mat.transparent` and `mat.needsUpdate` on actual state transitions (TOP/ISO <-> FPS/TPS),
 * never per frame. WebGL2 uses screen-door Bayer dithered discard in opaque pass (zero depth-sort holes!).
 */
export function setEnabled(enabled: boolean): void {
  const nextVal = enabled ? 1.0 : 0.0;
  uCutawayEnabled.value = nextVal;
  webglCutawayUniforms.uCutawayEnabled.value = nextVal;

  if (enabled === cutawayEnabledState) return;
  cutawayEnabledState = enabled;

  for (const mat of trackedCutawayMaterials) {
    if (mat.userData.useDitherCutaway) continue;
    const wantTrans = enabled;
    const wantDepth = !enabled;
    if (mat.transparent !== wantTrans || mat.depthWrite !== wantDepth) {
      mat.transparent = wantTrans;
      mat.depthWrite = wantDepth;
      mat.needsUpdate = true;
    }
  }
}

export const setCutawayEnabled = setEnabled;

export function isCutawayEnabled(): boolean {
  return cutawayEnabledState;
}

export function updateWallCutawayUniforms(
  playerPos: THREE.Vector3,
  cameraPos: THREE.Vector3,
  enabled: boolean
): void {
  uCutawayPlayerPos.value.set(playerPos.x, playerPos.y + 1.1, playerPos.z);
  uCutawayCameraPos.value.copy(cameraPos);
  webglCutawayUniforms.uCutawayRadius.value = uCutawayRadius.value;
  setEnabled(enabled);
}

/**
 * Stops tracking all cutaway materials without disposing them (useful if arena disposes its own materials).
 */
export function clearTrackedMaterials(): void {
  trackedCutawayMaterials.clear();
}

/**
 * Disposes all currently tracked cutaway materials and clears the tracking set (for clean arena swaps).
 */
export function dispose(): void {
  const snapshot = Array.from(trackedCutawayMaterials);
  trackedCutawayMaterials.clear();
  for (let i = 0; i < snapshot.length; i++) {
    snapshot[i].dispose();
  }
}

export const disposeCutawayMaterials = dispose;

export function getTrackedCutawayMaterialCount(): number {
  return trackedCutawayMaterials.size;
}

function trackCutawayMaterial<T extends THREE.Material>(mat: T): T {
  mat.userData.isCutawayMaterial = true;
  trackedCutawayMaterials.add(mat);
  const onDispose = () => {
    trackedCutawayMaterials.delete(mat);
    mat.removeEventListener('dispose', onDispose);
  };
  mat.addEventListener('dispose', onDispose);
  return mat;
}

export interface CutawayMaterialParams {
  color?: number;
  map?: THREE.Texture | null;
  normalMap?: THREE.Texture | null;
  normalScale?: THREE.Vector2;
  roughnessMap?: THREE.Texture | null;
  metalnessMap?: THREE.Texture | null;
  aoMap?: THREE.Texture | null;
  aoMapIntensity?: number;
  roughness?: number;
  metalness?: number;
  emissive?: number;
  emissiveIntensity?: number;
}

/**
 * Creates a MeshStandardNodeMaterial (WebGPURenderer) or patched MeshStandardMaterial (WebGL2 fallback)
 * with a sightline cutaway cylinder between cameraWorldPos and playerWorldPos so tall roofs, brick depot walls,
 * and railcar tops smoothly fade open in Elevated Telephoto & True Orthographic Isometric modes,
 * while staying 100% opaque in FPS/TPS modes.
 */
export function createCutawayStandardMaterial(
  params: CutawayMaterialParams,
  useNodeMaterial = true
): THREE.Material {
  if (!useNodeMaterial) {
    const hasPackedAo = Boolean(params.roughnessMap && params.aoMap === params.roughnessMap);
    const hasPackedMetal = Boolean(params.roughnessMap && params.metalnessMap === params.roughnessMap);
    const roughVal = params.roughness ?? 0.85;
    const metalVal = params.metalness ?? 0.1;
    const applyPackedMetal = hasPackedMetal && metalVal > 0.01;
    const useSingleFetchArm = hasPackedAo || hasPackedMetal;
    const useAnalyticalMatteIbl = detectMobileDevice() && roughVal >= 0.78 && metalVal <= 0.18;
    const aoIntensityVal = params.aoMapIntensity ?? 1.0;

    const mat = new THREE.MeshStandardMaterial({
      color: params.color ?? 0xffffff,
      map: params.map ?? null,
      normalMap: params.normalMap ?? null,
      ...(params.normalScale !== undefined ? { normalScale: params.normalScale } : {}),
      roughnessMap: params.roughnessMap ?? null,
      metalnessMap: hasPackedMetal ? null : (params.metalnessMap ?? null),
      aoMap: hasPackedAo ? null : (params.aoMap ?? null),
      aoMapIntensity: aoIntensityVal,
      roughness: roughVal,
      metalness: metalVal,
      emissive: params.emissive !== undefined ? new THREE.Color(params.emissive) : new THREE.Color(0x000000),
      emissiveIntensity: params.emissiveIntensity ?? 0,
      transparent: false,
      depthWrite: true
    });
    mat.userData.useDitherCutaway = true;

    const programCacheKey = useSingleFetchArm || useAnalyticalMatteIbl
      ? `fp_wall_cutaway_webgl2_arm_${hasPackedAo ? 1 : 0}_${applyPackedMetal ? 1 : 0}_${useAnalyticalMatteIbl ? 1 : 0}_v4_dither`
      : 'fp_wall_cutaway_webgl2_v4_dither';
    mat.customProgramCacheKey = () => programCacheKey;
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.uCutawayPlayerPos = webglCutawayUniforms.uCutawayPlayerPos;
      shader.uniforms.uCutawayCameraPos = webglCutawayUniforms.uCutawayCameraPos;
      shader.uniforms.uCutawayEnabled = webglCutawayUniforms.uCutawayEnabled;
      shader.uniforms.uCutawayRadius = webglCutawayUniforms.uCutawayRadius;
      if (hasPackedAo) {
        shader.uniforms.uFpArmAoIntensity = { value: aoIntensityVal };
      }

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
varying vec3 vCutawayWorldPos;`
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
vec4 fpCutawayWp = vec4( transformed, 1.0 );
#ifdef USE_BATCHING
  fpCutawayWp = batchingMatrix * fpCutawayWp;
#endif
#ifdef USE_INSTANCING
  fpCutawayWp = instanceMatrix * fpCutawayWp;
#endif
fpCutawayWp = modelMatrix * fpCutawayWp;
vCutawayWorldPos = fpCutawayWp.xyz;`
        );

      let frag = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
uniform vec3 uCutawayPlayerPos;
uniform vec3 uCutawayCameraPos;
uniform float uCutawayEnabled;
uniform float uCutawayRadius;${hasPackedAo ? '\nuniform float uFpArmAoIntensity;' : ''}
varying vec3 vCutawayWorldPos;
float fpBayer4x4(vec2 p) {
  int x = int(mod(p.x, 4.0));
  int y = int(mod(p.y, 4.0));
  int idx = x + y * 4;
  float m = 0.0;
  if (idx == 0) m = 0.0; else if (idx == 1) m = 8.0; else if (idx == 2) m = 2.0; else if (idx == 3) m = 10.0;
  else if (idx == 4) m = 12.0; else if (idx == 5) m = 4.0; else if (idx == 6) m = 14.0; else if (idx == 7) m = 6.0;
  else if (idx == 8) m = 3.0; else if (idx == 9) m = 11.0; else if (idx == 10) m = 1.0; else if (idx == 11) m = 9.0;
  else if (idx == 12) m = 15.0; else if (idx == 13) m = 7.0; else if (idx == 14) m = 13.0; else m = 5.0;
  return (m + 0.5) / 16.0;
}`
        )
        .replace(
          '#include <alphamap_fragment>',
          `#include <alphamap_fragment>
if ( uCutawayEnabled > 0.5 ) {
  vec3 cSeg = uCutawayPlayerPos - uCutawayCameraPos;
  float cSegLenSq = max( dot( cSeg, cSeg ), 0.001 );
  vec3 cToFrag = vCutawayWorldPos - uCutawayCameraPos;
  float cT = clamp( dot( cToFrag, cSeg ) / cSegLenSq, 0.05, 0.95 );
  vec3 cClosest = uCutawayCameraPos + cSeg * cT;
  float cDistToRay = length( vCutawayWorldPos - cClosest );
  float cHeightMask = smoothstep( uCutawayPlayerPos.y + 0.25, uCutawayPlayerPos.y + 1.05, vCutawayWorldPos.y );
  float cBetweenMask = smoothstep( 0.06, 0.18, cT ) * ( 1.0 - smoothstep( 0.86, 0.96, cT ) );
  float cRadiusFade = smoothstep( uCutawayRadius * 0.42, uCutawayRadius, cDistToRay );
  float cCutFactor = 1.0 - ( 1.0 - cRadiusFade ) * cHeightMask * cBetweenMask * uCutawayEnabled * 0.88;
  if ( cCutFactor < 0.99 && cCutFactor < fpBayer4x4( gl_FragCoord.xy ) ) discard;
}`
        );

      if (useSingleFetchArm) {
        frag = frag.replace(
          '#include <roughnessmap_fragment>',
          `float roughnessFactor = roughness;
vec3 fpArm = vec3( 1.0 );
#ifdef USE_ROUGHNESSMAP
  fpArm = texture2D( roughnessMap, vRoughnessMapUv ).rgb;
  roughnessFactor *= fpArm.g;
#endif`
        );

        if (applyPackedMetal) {
          frag = frag.replace(
            '#include <metalnessmap_fragment>',
            `float metalnessFactor = metalness;
#ifdef USE_ROUGHNESSMAP
  metalnessFactor *= fpArm.b;
#endif`
          );
        }

        if (hasPackedAo) {
          frag = frag.replace(
            '#include <aomap_fragment>',
            `#include <aomap_fragment>
#ifdef USE_ROUGHNESSMAP
  float fpAmbientOcclusion = ( fpArm.r - 1.0 ) * uFpArmAoIntensity + 1.0;
  reflectedLight.indirectDiffuse *= fpAmbientOcclusion;
  #if defined( USE_CLEARCOAT )
    clearcoatSpecularIndirect *= fpAmbientOcclusion;
  #endif
  #if defined( USE_SHEEN )
    sheenSpecularIndirect *= fpAmbientOcclusion;
  #endif
  #if defined( USE_ENVMAP ) && defined( STANDARD )
    float fpDotNV = saturate( dot( geometryNormal, geometryViewDir ) );
    reflectedLight.indirectSpecular *= computeSpecularOcclusion( fpDotNV, fpAmbientOcclusion, material.roughness );
  #endif
#endif`
          );
        }
      }

      if (useAnalyticalMatteIbl) {
        frag = frag.replace(
          '#include <lights_fragment_maps>',
          `#if defined( RE_IndirectDiffuse )
  #ifdef USE_LIGHTMAP
    vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
    vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
    irradiance += lightMapIrradiance;
  #endif
  #if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )
    #if defined( STANDARD ) || defined( LAMBERT ) || defined( PHONG )
      float fpIblUp = clamp( transformNormalByInverseViewMatrix( geometryNormal, viewMatrix ).y * 0.5 + 0.5, 0.0, 1.0 );
      iblIrradiance += mix( vec3( 0.42, 0.44, 0.48 ), vec3( 0.74, 0.80, 0.88 ), fpIblUp ) * envMapIntensity;
    #endif
  #endif
#endif
#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
  float fpSpecUp = clamp( transformNormalByInverseViewMatrix( geometryNormal, viewMatrix ).y * 0.5 + 0.5, 0.0, 1.0 );
  radiance += mix( vec3( 0.14, 0.16, 0.18 ), vec3( 0.28, 0.32, 0.38 ), fpSpecUp ) * envMapIntensity;
#endif`
        );
      }

      shader.fragmentShader = frag;
    };

    return trackCutawayMaterial(mat);
  }

  const mat = new MeshStandardNodeMaterial({
    color: params.color ?? 0xffffff,
    map: params.map ?? null,
    normalMap: params.normalMap ?? null,
    ...(params.normalScale !== undefined ? { normalScale: params.normalScale } : {}),
    roughnessMap: params.roughnessMap ?? null,
    metalnessMap: params.metalnessMap ?? null,
    aoMap: params.aoMap ?? null,
    aoMapIntensity: params.aoMapIntensity ?? 1.0,
    roughness: params.roughness ?? 0.85,
    metalness: params.metalness ?? 0.1,
    emissive: params.emissive !== undefined ? new THREE.Color(params.emissive) : new THREE.Color(0x000000),
    emissiveIntensity: params.emissiveIntensity ?? 0,
    transparent: cutawayEnabledState,
    depthWrite: !cutawayEnabledState
  });

  mat.opacityNode = sightlineCutawayNode();
  return trackCutawayMaterial(mat);
}
