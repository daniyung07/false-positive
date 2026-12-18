import * as THREE from 'three';
import { detectMobileDevice } from '../config/thermalPresets';

/**
 * Wall-Occlusion Material Factory & Compatibility Exports.
 * Elevated/Ortho overhead cameras have been removed in favor of pure TPP/FPP play;
 * all arena walls, pillars, containers, and roofs now compile as 100% pure zero-`discard`
 * opaque MeshStandardMaterials so Adreno/Mali/desktop GPUs execute full hardware Early-Z / HSR
 * with zero fragment overdraw, while keeping single-fetch ARM and mobile analytical matte IBL.
 */

export function setEnabled(_enabled: boolean): void {
  // Zero-cost no-op (TPP/FPP only; walls remain 100% opaque for hardware Early-Z / HSR).
}

export const setCutawayEnabled = setEnabled;

export function isCutawayEnabled(): boolean {
  return false;
}

export function updateWallCutawayUniforms(
  _playerPos: THREE.Vector3,
  _cameraPos: THREE.Vector3,
  _enabled: boolean
): void {
  // Zero-cost no-op (no cutaway shader uniforms required).
}

export function clearTrackedMaterials(): void {
  // Zero-cost no-op.
}

export function dispose(): void {
  // Zero-cost no-op (arenas dispose their own materials directly).
}

export const disposeCutawayMaterials = dispose;

export function getTrackedCutawayMaterialCount(): number {
  return 0;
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
 * Creates a 100% pure zero-`discard` opaque `THREE.MeshStandardMaterial` for arena walls, pillars,
 * containers, and architecture so mobile TBDR GPUs retain full hardware Early-Z / HSR.
 * On WebGL2, preserves the single-fetch packed ARM optimization (1 texture fetch instead of 3)
 * and mobile analytical matte IBL optimization without any cutaway shader code.
 */
export function createCutawayStandardMaterial(
  params: CutawayMaterialParams,
  useNodeMaterial = true
): THREE.Material {
  const roughVal = params.roughness ?? 0.85;
  const metalVal = params.metalness ?? 0.1;
  const aoIntensityVal = params.aoMapIntensity ?? 1.0;

  if (useNodeMaterial) {
    return new THREE.MeshStandardMaterial({
      color: params.color ?? 0xffffff,
      map: params.map ?? null,
      normalMap: params.normalMap ?? null,
      ...(params.normalScale !== undefined ? { normalScale: params.normalScale } : {}),
      roughnessMap: params.roughnessMap ?? null,
      metalnessMap: params.metalnessMap ?? null,
      aoMap: params.aoMap ?? null,
      aoMapIntensity: aoIntensityVal,
      roughness: roughVal,
      metalness: metalVal,
      emissive: params.emissive !== undefined ? new THREE.Color(params.emissive) : new THREE.Color(0x000000),
      emissiveIntensity: params.emissiveIntensity ?? 0,
      transparent: false,
      depthWrite: true
    });
  }

  const hasPackedAo = Boolean(params.roughnessMap && params.aoMap === params.roughnessMap);
  const hasPackedMetal = Boolean(params.roughnessMap && params.metalnessMap === params.roughnessMap);
  const applyPackedMetal = hasPackedMetal && metalVal > 0.01;
  const useSingleFetchArm = hasPackedAo || hasPackedMetal;
  const useAnalyticalMatteIbl = detectMobileDevice() && roughVal >= 0.78 && metalVal <= 0.18;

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

  if (!useSingleFetchArm && !useAnalyticalMatteIbl) {
    return mat;
  }

  const programCacheKey = `fp_wall_opaque_webgl2_arm_${hasPackedAo ? 1 : 0}_${applyPackedMetal ? 1 : 0}_${useAnalyticalMatteIbl ? 1 : 0}_v5`;
  mat.customProgramCacheKey = () => programCacheKey;
  mat.onBeforeCompile = (shader) => {
    let frag = shader.fragmentShader;

    if (hasPackedAo) {
      shader.uniforms.uFpArmAoIntensity = { value: aoIntensityVal };
      frag = frag.replace(
        '#include <common>',
        `#include <common>
uniform float uFpArmAoIntensity;`
      );
    }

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

  return mat;
}
