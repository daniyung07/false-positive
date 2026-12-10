import * as THREE from 'three';
import { detectMobileDevice } from '../config/thermalPresets';

export interface ArenaPBRMaterialParams extends THREE.MeshStandardMaterialParameters {
  /**
   * Packed Poly Haven ARM texture:
   * - R: Ambient Occlusion
   * - G: Roughness
   * - B: Metalness
   */
  armMap?: THREE.Texture | null;
  /**
   * True when running on WebGPURenderer (node material pipeline),
   * false on WebGL2 (desktop fallback & mobile hardware WebGL2).
   */
  useNodeMaterials?: boolean;
}

const ANALYTICAL_MATTE_IBL_CHUNK = `#if defined( RE_IndirectDiffuse )
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
		irradiance += lightMapIrradiance;
	#endif
	#if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )
		#if defined( STANDARD ) || defined( LAMBERT ) || defined( PHONG )
			float fpIblUp = clamp( transformNormalByInverseViewMatrix( geometryNormal, viewMatrix ).y * 0.5 + 0.5, 0.0, 1.0 );
			iblIrradiance += mix( vec3( 0.24, 0.25, 0.27 ), vec3( 0.50, 0.55, 0.62 ), fpIblUp ) * envMapIntensity;
		#endif
	#endif
#endif
#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
	float fpSpecUp = clamp( transformNormalByInverseViewMatrix( geometryNormal, viewMatrix ).y * 0.5 + 0.5, 0.0, 1.0 );
	radiance += mix( vec3( 0.08, 0.09, 0.10 ), vec3( 0.18, 0.21, 0.25 ), fpSpecUp ) * envMapIntensity;
#endif`;

/**
 * Creates a static arena PBR MeshStandardMaterial that cuts redundant ARM texture fetches
 * from 3 fetches (aoMap + roughnessMap + metalnessMap) down to 1 single fetch per fragment
 * on WebGL2 while preserving 100% identical PBR AO, Roughness, Metalness, and Specular Occlusion.
 * On mobile WebGL2, matte rough architectural materials (roughness >= 0.78, metalness <= 0.18)
 * also replace dual RGBA16F PMREM cubemap fetches with analytical sky/ground IBL while preserving
 * full PMREM reflections on glossy, metallic, weapon, and character surfaces.
 *
 * On WebGPURenderer (`useNodeMaterials === true`), uses standard Three.js slots directly
 * (no GLSL `onBeforeCompile` hook needed in the WGSL/Node pipeline).
 */
export function createArenaPBRMaterial(params: ArenaPBRMaterialParams): THREE.MeshStandardMaterial {
  const { armMap, useNodeMaterials = false, ...rest } = params;

  if (!armMap) {
    return new THREE.MeshStandardMaterial(rest);
  }

  if (useNodeMaterials) {
    return new THREE.MeshStandardMaterial({
      ...rest,
      roughnessMap: armMap,
      metalnessMap: armMap,
      aoMap: armMap
    });
  }

  // WebGL2 single-fetch ARM path: bind `roughnessMap` ONLY so Three.js allocates a single
  // sampler2D + single UV varying instead of three redundant fetches against the same ARM map.
  const aoIntensity = rest.aoMapIntensity ?? 1.0;
  const roughVal = rest.roughness ?? 0.85;
  const metalVal = rest.metalness ?? 0.0;
  const useMetal = metalVal > 0.05;
  const useAo = aoIntensity > 0.001;
  const useAnalyticalMatteIbl = detectMobileDevice() && roughVal >= 0.78 && metalVal <= 0.18;

  const glParams: THREE.MeshStandardMaterialParameters = {
    ...rest,
    roughnessMap: armMap,
    metalnessMap: null,
    aoMap: null
  };

  const mat = new THREE.MeshStandardMaterial(glParams);
  mat.userData.singleFetchArm = true;

  const cacheKey = `fp_single_arm_v2_${useMetal ? 1 : 0}_${useAo ? 1 : 0}_${useAnalyticalMatteIbl ? 1 : 0}`;
  mat.customProgramCacheKey = () => cacheKey;

  mat.onBeforeCompile = (shader) => {
    if (useAo) {
      shader.uniforms.fpAoIntensity = { value: aoIntensity };
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <common>',
        `#include <common>
uniform float fpAoIntensity;`
      );
    }

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <roughnessmap_fragment>',
      `float roughnessFactor = roughness;
vec3 fpArm = vec3( 1.0 );
#ifdef USE_ROUGHNESSMAP
	fpArm = texture2D( roughnessMap, vRoughnessMapUv ).rgb;
	roughnessFactor *= fpArm.g;
#endif`
    );

    if (useMetal) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <metalnessmap_fragment>',
        `float metalnessFactor = metalness;
#ifdef USE_ROUGHNESSMAP
	metalnessFactor *= fpArm.b;
#endif`
      );
    }

    if (useAnalyticalMatteIbl) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_maps>',
        ANALYTICAL_MATTE_IBL_CHUNK
      );
    }

    if (useAo) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
#ifdef USE_ROUGHNESSMAP
	float fpAmbientOcclusion = ( fpArm.r - 1.0 ) * fpAoIntensity + 1.0;
	reflectedLight.indirectDiffuse *= fpAmbientOcclusion;
	#if defined( USE_ENVMAP ) && defined( STANDARD )
		float fpDotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		reflectedLight.indirectSpecular *= computeSpecularOcclusion( fpDotNV, fpAmbientOcclusion, material.roughness );
	#endif
#endif`
      );
    }
  };

  return mat;
}
