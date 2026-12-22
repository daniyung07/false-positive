import * as THREE from 'three';
import { MeshBasicNodeMaterial, type Node } from 'three/webgpu';
import {
  Fn,
  abs,
  atan,
  clamp,
  cos,
  dot,
  exp,
  float,
  floor,
  fract,
  materialOpacity,
  max,
  mix,
  normalView,
  normalize,
  positionLocal,
  positionViewDirection,
  pow,
  screenCoordinate,
  sin,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  vec2,
  vec3
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { dequantizeBufferGeometry } from './PropGeometry';

interface SkyGLUniforms {
  [uniform: string]: THREE.IUniform<number | THREE.Texture>;
  uTime: THREE.IUniform<number>;
  uNightMix: THREE.IUniform<number>;
  uLightningFlash: THREE.IUniform<number>;
  uDayCloudTex: THREE.IUniform<THREE.Texture>;
  uNightCloudTex: THREE.IUniform<THREE.Texture>;
  uDayCloudReady: THREE.IUniform<number>;
  uNightCloudReady: THREE.IUniform<number>;
}

/**
 * Analytical High-Precision WebGL2 GPU Atmospheric Sky Shader + Dual-Layer Seamless Parallax
 * Storm Cloud Film-Mattes (`sky_clouds_day.jpg` & `sky_clouds_night.jpg`, 0 extra draw calls).
 * Evaluates Day & Night Storm gradients, drifting parallax stratocumulus clouds reaching down
 * to the horizon, upper volumetric sun/moon halo, horizon ember glow, lightning illumination,
 * ACES tone mapping, sRGB output, and screen-space IGN TPDF dither (±0.5/255).
 */
function createWebGLSkyMaterial(uniforms: SkyGLUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    precision: 'highp',
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    toneMapped: true,
    uniforms,
    vertexShader: /* glsl */ `
      precision highp float;
      varying vec3 vLocalDir;
      void main() {
        vLocalDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform float uTime;
      uniform float uNightMix;
      uniform float uLightningFlash;
      uniform sampler2D uDayCloudTex;
      uniform sampler2D uNightCloudTex;
      uniform float uDayCloudReady;
      uniform float uNightCloudReady;
      varying vec3 vLocalDir;

      // Sin-free 2D hash (deterministic across Adreno/Mali/Apple/Desktop GPUs, zero banding)
      float skyHash(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      // C2-continuous quintic value noise
      float skyNoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        float a = skyHash(i);
        float b = skyHash(i + vec2(1.0, 0.0));
        float c = skyHash(i + vec2(0.0, 1.0));
        float d = skyHash(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }

      // Screen-space Interleaved Gradient Noise for TPDF 8-bit dither
      float fpIgn(vec2 p) {
        return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
      }

      void main() {
        vec3 dir = normalize(vLocalDir);
        float elev = dir.y;
        float upper = clamp(elev, 0.0, 1.0);

        // Exact linear-space sky palettes (ACESFilmic + sRGB output applied at end)
        vec3 dayZenith   = vec3(0.0220, 0.0369, 0.0595);
        vec3 dayMid      = vec3(0.0886, 0.1274, 0.1683);
        vec3 dayHorizon  = vec3(0.1651, 0.2159, 0.2664);
        vec3 dayBelow    = vec3(0.1070, 0.1329, 0.1620);
        vec3 dayNadir    = vec3(0.0343, 0.0467, 0.0612);

        vec3 dayCol = mix(dayHorizon, dayMid, smoothstep(0.0, 0.30, upper));
        dayCol = mix(dayCol, dayZenith, smoothstep(0.20, 0.85, upper));
        dayCol = mix(dayCol, dayBelow, smoothstep(0.0, -0.10, elev));
        dayCol = mix(dayCol, dayNadir, smoothstep(-0.08, -0.45, elev));

        vec3 nightZenith  = vec3(0.0018, 0.0033, 0.0080);
        vec3 nightMid     = vec3(0.0086, 0.0168, 0.0369);
        vec3 nightHorizon = vec3(0.0482, 0.0203, 0.0194);
        vec3 nightBelow   = vec3(0.0052, 0.0091, 0.0185);
        vec3 nightNadir   = vec3(0.0018, 0.0030, 0.0060);

        vec3 nightCol = mix(nightHorizon, nightMid, smoothstep(0.0, 0.24, upper));
        nightCol = mix(nightCol, nightZenith, smoothstep(0.16, 0.78, upper));
        nightCol = mix(nightCol, nightBelow, smoothstep(0.0, -0.09, elev));
        nightCol = mix(nightCol, nightNadir, smoothstep(-0.08, -0.42, elev));

        vec3 skyCol = mix(dayCol, nightCol, uNightMix);

        // Analytical 2-octave FBM storm clouds (fallback + zenith cap without pole pinch)
        vec2 cloudUv = dir.xz / (max(elev, 0.05) + 0.22);
        vec2 p1 = cloudUv * 0.62 + vec2(uTime * 0.014, uTime * 0.006);
        vec2 rotUv = vec2(cloudUv.x * 0.8 - cloudUv.y * 0.6, cloudUv.x * 0.6 + cloudUv.y * 0.8);
        vec2 p2 = rotUv * 1.45 + vec2(uTime * 0.024, -uTime * 0.009);
        float n1 = skyNoise(p1);
        float n2 = skyNoise(p2);
        float fbm = n1 * 0.65 + n2 * 0.35;

        float cloudMask = smoothstep(0.30, 0.74, fbm) * smoothstep(0.00, 0.18, elev);
        float cloudLitMask = smoothstep(0.42, 0.82, n2);

        // Aligned with RendererManager._sunOffset (38, 56, 26) -> (+0.525, +0.774, +0.359)
        vec3 sunDir = normalize(vec3(0.525, 0.774, 0.359));
        float sunDot = max(dot(dir, sunDir), 0.0);

        vec3 dayCloudDark   = vec3(0.0260, 0.0410, 0.0620);
        vec3 dayCloudLit    = vec3(0.4200, 0.4550, 0.4950);
        float dayLitFactor  = clamp(cloudLitMask * 0.55 + pow(sunDot, 3.0) * 0.55 + (1.0 - smoothstep(0.05, 0.45, upper)) * 0.32, 0.0, 1.0);
        vec3 dayCloudCol    = mix(dayCloudDark, dayCloudLit, dayLitFactor);

        vec3 nightCloudDark = vec3(0.0024, 0.0048, 0.0123);
        vec3 nightCloudLit  = vec3(0.0210, 0.0460, 0.1050);
        float nightLitFac   = clamp(cloudLitMask * 0.55 + pow(sunDot, 4.0) * 0.55, 0.0, 1.0);
        vec3 nightCloudCol  = mix(nightCloudDark, nightCloudLit, nightLitFac);

        vec3 cloudCol = mix(dayCloudCol, nightCloudCol, uNightMix);
        skyCol = mix(skyCol, cloudCol, cloudMask * mix(0.68, 0.72, uNightMix));

        // Dual-layer seamless photorealistic Nano Banana parallax storm cloud film-mattes
        // Mapped from horizon (elev ~ 0.0) up to zenith fade so full cloud drama reads in normal TPP/FPP pitch!
        float az = atan(dir.x, dir.z) * 0.15915494 + 0.5;
        float matteV = clamp((elev + 0.03) / 0.62, 0.02, 0.98);
        vec2 cuv1 = vec2(az * 2.0 + uTime * 0.0022, matteV);
        vec2 cuv2 = vec2(az * 3.0 - uTime * 0.0045 + 0.41, clamp(matteV * 1.12 + 0.04, 0.02, 0.98));

        vec3 dayTex1 = pow(max(texture2D(uDayCloudTex, cuv1).rgb, vec3(0.0)), vec3(2.2));
        vec3 dayTex2 = pow(max(texture2D(uDayCloudTex, cuv2).rgb, vec3(0.0)), vec3(2.2));
        vec3 dayMatteCol = mix(dayTex1, dayTex2, 0.34);
        // Subtle contrast & cool atmospheric lift matching FogExp2 without washing out brooding undersides
        dayMatteCol = mix(dayMatteCol, dayMatteCol * dayMatteCol * 1.45, 0.28) * 1.08;

        vec3 nightTex1 = pow(max(texture2D(uNightCloudTex, cuv1).rgb, vec3(0.0)), vec3(2.2));
        vec3 nightTex2 = pow(max(texture2D(uNightCloudTex, cuv2).rgb, vec3(0.0)), vec3(2.2));
        vec3 nightMatteCol = mix(nightTex1, nightTex2, 0.36) * 1.55;

        float bandMask = smoothstep(-0.02, 0.10, elev) * (1.0 - smoothstep(0.56, 0.86, elev));
        float dayBlend = bandMask * uDayCloudReady * 0.96;
        float nightBlend = bandMask * uNightCloudReady * 0.96;
        vec3 matteCol = mix(dayMatteCol, nightMatteCol, uNightMix);
        float matteMask = mix(dayBlend, nightBlend, uNightMix);
        skyCol = mix(skyCol, matteCol, matteMask);

        // Compute cloud luminance so sun/moon halos glow organically through real cloud breaks!
        float matteLuma = dot(matteCol, vec3(0.2126, 0.7152, 0.0722));
        float effectiveCloudCover = mix(cloudMask, clamp(1.0 - matteLuma * 1.65, 0.12, 0.92), matteMask);

        // Soft volumetric overcast sun break (Day) / brooding moon break (Night)
        float sunBroad = pow(sunDot, 7.0);
        float sunTight = pow(sunDot, 42.0);
        float sunCore  = smoothstep(0.9965, 0.9996, sunDot);
        float aboveH   = smoothstep(-0.04, 0.08, elev);
        float cloudAtten = 1.0 - effectiveCloudCover * 0.52;

        vec3 daySunHalo = vec3(0.5776, 0.5029, 0.4020);
        vec3 daySunCore = vec3(0.9560, 0.9216, 0.8469);
        vec3 daySunAdd  = (daySunHalo * sunBroad * 0.24 + daySunCore * (sunTight * 0.38 + sunCore * 0.28) * cloudAtten) * aboveH;

        vec3 nightMoon  = vec3(0.2232, 0.4020, 0.6939);
        vec3 nightMoonAdd = nightMoon * (sunBroad * 0.22 + sunTight * 0.42 * cloudAtten) * aboveH;
        skyCol += mix(daySunAdd, nightMoonAdd, uNightMix);

        // Seamless 360-deg burning quarantine city horizon ember patches + misty day horizon seam
        float hBand = exp(-abs(elev - 0.015) * 14.5) * smoothstep(-0.12, 0.005, elev);
        float w1 = 0.5 + 0.5 * sin(dir.x * 4.7 + dir.z * 3.1 + 0.6);
        float w2 = 0.5 + 0.5 * cos(dir.z * 6.1 - dir.x * 3.5 + 1.5);
        float emberMask = pow(clamp(w1 * 0.62 + w2 * 0.54 - 0.14, 0.0, 1.0), 2.1);
        float emberFlicker = 0.92 + 0.08 * sin(uTime * 1.8 + dir.x * 6.5 - dir.z * 4.2);

        vec3 nightEmber = vec3(0.6240, 0.0561, 0.0116);
        vec3 emberGlow = nightEmber * (emberMask * hBand * emberFlicker * 0.55 + effectiveCloudCover * exp(-upper * 5.2) * emberMask * 0.16);
        vec3 dayMistGlow = dayHorizon * hBand * 0.22;
        skyCol += mix(dayMistGlow, emberGlow, uNightMix);

        // Real-time Storm cloud lightning flash lighting up real cloud ridges & undersides
        float flashSky = smoothstep(-0.02, 0.16, elev);
        float flashCloud = 0.30 + (1.0 - effectiveCloudCover * 0.45) * 0.78 + cloudLitMask * 0.35;
        vec3 lightningCol = vec3(0.4125, 0.6308, 1.0000);
        skyCol += lightningCol * uLightningFlash * flashSky * flashCloud * mix(0.28, 0.88, uNightMix);

        gl_FragColor = vec4(skyCol, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>

        // Subtle screen-space IGN TPDF dither (±0.5/255 in 8-bit sRGB space -> zero sky banding!)
        float d1 = fpIgn(gl_FragCoord.xy);
        float d2 = fpIgn(gl_FragCoord.xy + vec2(17.0, 31.0));
        gl_FragColor.rgb += (d1 + d2 - 1.0) * (0.5 / 255.0);
      }
    `
  });
}

// Shared TSL procedural helpers inlined cleanly inside parameterless skyColorNode = Fn(...)
type SkyFloatUniform = ReturnType<typeof uniform<'float'>>;

function tslSkyHash(p: Node<'vec2'>): Node<'float'> {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(float(0.1031)));
  const p3Shifted = p3.add(dot(p3, vec3(p3.y, p3.z, p3.x).add(float(33.33))));
  return fract(p3Shifted.x.add(p3Shifted.y).mul(p3Shifted.z));
}

function tslSkyNoise(p: Node<'vec2'>): Node<'float'> {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(f).mul(f.mul(f.mul(float(6.0)).sub(float(15.0))).add(float(10.0)));
  const a = tslSkyHash(i);
  const b = tslSkyHash(i.add(vec2(1.0, 0.0)));
  const c = tslSkyHash(i.add(vec2(0.0, 1.0)));
  const d = tslSkyHash(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

function tslIgn(p: Node<'vec2'>): Node<'float'> {
  return fract(float(52.9829189).mul(fract(dot(p, vec2(0.06711056, 0.00583715)))));
}

function createTSLSkyMaterial(
  uTime: SkyFloatUniform,
  uNightMix: SkyFloatUniform,
  uLightningFlash: SkyFloatUniform,
  dayCloudTex: THREE.Texture,
  nightCloudTex: THREE.Texture,
  uDayCloudReady: SkyFloatUniform,
  uNightCloudReady: SkyFloatUniform
): MeshBasicNodeMaterial {
  const skyColorNode = Fn(() => {
    const dir = normalize(positionLocal);
    const elev = dir.y;
    const upper = clamp(elev, float(0.0), float(1.0));

    // Day Storm Overcast sky palette (linear RGB, matched to FogExp2)
    const dayZenith = vec3(0.022, 0.0369, 0.0595);
    const dayMid = vec3(0.0886, 0.1274, 0.1683);
    const dayHorizon = vec3(0.1651, 0.2159, 0.2664);
    const dayBelow = vec3(0.107, 0.1329, 0.162);
    const dayNadir = vec3(0.0343, 0.0467, 0.0612);

    const dayCol1 = mix(dayHorizon, dayMid, smoothstep(float(0.0), float(0.3), upper));
    const dayCol2 = mix(dayCol1, dayZenith, smoothstep(float(0.2), float(0.85), upper));
    const dayCol3 = mix(dayCol2, dayBelow, smoothstep(float(0.0), float(-0.1), elev));
    const dayCol = mix(dayCol3, dayNadir, smoothstep(float(-0.08), float(-0.45), elev));

    // Night Storm sky palette (linear RGB)
    const nightZenith = vec3(0.0018, 0.0033, 0.008);
    const nightMid = vec3(0.0086, 0.0168, 0.0369);
    const nightHorizon = vec3(0.0482, 0.0203, 0.0194);
    const nightBelow = vec3(0.0052, 0.0091, 0.0185);
    const nightNadir = vec3(0.0018, 0.003, 0.006);

    const nightCol1 = mix(nightHorizon, nightMid, smoothstep(float(0.0), float(0.24), upper));
    const nightCol2 = mix(nightCol1, nightZenith, smoothstep(float(0.16), float(0.78), upper));
    const nightCol3 = mix(nightCol2, nightBelow, smoothstep(float(0.0), float(-0.09), elev));
    const nightCol = mix(nightCol3, nightNadir, smoothstep(float(-0.08), float(-0.42), elev));

    const baseSky = mix(dayCol, nightCol, uNightMix);

    // 2-octave perspective-projected drifting FBM storm clouds (fallback + zenith cap)
    const cloudDenom = max(elev, float(0.05)).add(float(0.22));
    const cloudUv = vec2(dir.x, dir.z).div(cloudDenom);
    const p1 = cloudUv.mul(float(0.62)).add(vec2(uTime.mul(float(0.014)), uTime.mul(float(0.006))));
    const rotUv = vec2(
      cloudUv.x.mul(float(0.8)).sub(cloudUv.y.mul(float(0.6))),
      cloudUv.x.mul(float(0.6)).add(cloudUv.y.mul(float(0.8)))
    );
    const p2 = rotUv.mul(float(1.45)).add(vec2(uTime.mul(float(0.024)), uTime.mul(float(-0.009))));
    const n1 = tslSkyNoise(p1);
    const n2 = tslSkyNoise(p2);
    const fbm = n1.mul(float(0.65)).add(n2.mul(float(0.35)));

    const cloudMask = smoothstep(float(0.30), float(0.74), fbm).mul(smoothstep(float(0.0), float(0.18), elev));
    const cloudLitMask = smoothstep(float(0.42), float(0.82), n2);

    const sunDir = normalize(vec3(0.525, 0.774, 0.359));
    const sunDot = max(dot(dir, sunDir), float(0.0));

    const dayCloudDark = vec3(0.026, 0.041, 0.062);
    const dayCloudLit = vec3(0.42, 0.455, 0.495);
    const dayLitFactor = clamp(
      cloudLitMask
        .mul(float(0.55))
        .add(pow(sunDot, float(3.0)).mul(float(0.55)))
        .add(float(1.0).sub(smoothstep(float(0.05), float(0.45), upper)).mul(float(0.32))),
      float(0.0),
      float(1.0)
    );
    const dayCloudCol = mix(dayCloudDark, dayCloudLit, dayLitFactor);

    const nightCloudDark = vec3(0.0024, 0.0048, 0.0123);
    const nightCloudLit = vec3(0.021, 0.046, 0.105);
    const nightLitFactor = clamp(
      cloudLitMask.mul(float(0.55)).add(pow(sunDot, float(4.0)).mul(float(0.55))),
      float(0.0),
      float(1.0)
    );
    const nightCloudCol = mix(nightCloudDark, nightCloudLit, nightLitFactor);

    const cloudCol = mix(dayCloudCol, nightCloudCol, uNightMix);
    const skyWithFbm = mix(baseSky, cloudCol, cloudMask.mul(mix(float(0.68), float(0.72), uNightMix)));

    // Dual-layer seamless photorealistic Nano Banana parallax storm cloud film-mattes
    const az = atan(dir.x, dir.z).mul(float(0.15915494)).add(float(0.5));
    const matteV = clamp(elev.add(float(0.03)).div(float(0.62)), float(0.02), float(0.98));
    const cuv1 = vec2(az.mul(float(2.0)).add(uTime.mul(float(0.0022))), matteV);
    const cuv2 = vec2(
      az.mul(float(3.0)).sub(uTime.mul(float(0.0045))).add(float(0.41)),
      clamp(matteV.mul(float(1.12)).add(float(0.04)), float(0.02), float(0.98))
    );

    const dayRaw1 = pow(max(texture(dayCloudTex, cuv1).rgb, vec3(0.0, 0.0, 0.0)), vec3(2.2, 2.2, 2.2));
    const dayRaw2 = pow(max(texture(dayCloudTex, cuv2).rgb, vec3(0.0, 0.0, 0.0)), vec3(2.2, 2.2, 2.2));
    const dayMix = mix(dayRaw1, dayRaw2, float(0.34));
    const dayMatteCol = mix(dayMix, dayMix.mul(dayMix).mul(float(1.45)), float(0.28)).mul(float(1.08));

    const nightRaw1 = pow(max(texture(nightCloudTex, cuv1).rgb, vec3(0.0, 0.0, 0.0)), vec3(2.2, 2.2, 2.2));
    const nightRaw2 = pow(max(texture(nightCloudTex, cuv2).rgb, vec3(0.0, 0.0, 0.0)), vec3(2.2, 2.2, 2.2));
    const nightMatteCol = mix(nightRaw1, nightRaw2, float(0.36)).mul(float(1.55));

    const bandMask = smoothstep(float(-0.02), float(0.10), elev).mul(
      float(1.0).sub(smoothstep(float(0.56), float(0.86), elev))
    );
    const matteCol = mix(dayMatteCol, nightMatteCol, uNightMix);
    const matteMask = mix(
      bandMask.mul(uDayCloudReady).mul(float(0.96)),
      bandMask.mul(uNightCloudReady).mul(float(0.96)),
      uNightMix
    );
    const skyWithClouds = mix(skyWithFbm, matteCol, matteMask);

    const matteLuma = dot(matteCol, vec3(0.2126, 0.7152, 0.0722));
    const effectiveCloudCover = mix(
      cloudMask,
      clamp(float(1.0).sub(matteLuma.mul(float(1.65))), float(0.12), float(0.92)),
      matteMask
    );

    // Volumetric sun / storm-moon halo
    const sunBroad = pow(sunDot, float(7.0));
    const sunTight = pow(sunDot, float(42.0));
    const sunCore = smoothstep(float(0.9965), float(0.9996), sunDot);
    const aboveH = smoothstep(float(-0.04), float(0.08), elev);
    const cloudAtten = float(1.0).sub(effectiveCloudCover.mul(float(0.52)));

    const daySunHalo = vec3(0.5776, 0.5029, 0.402);
    const daySunCore = vec3(0.956, 0.9216, 0.8469);
    const daySunAdd = daySunHalo
      .mul(sunBroad.mul(float(0.24)))
      .add(daySunCore.mul(sunTight.mul(float(0.38)).add(sunCore.mul(float(0.28))).mul(cloudAtten)))
      .mul(aboveH);

    const nightMoon = vec3(0.2232, 0.402, 0.6939);
    const nightMoonAdd = nightMoon
      .mul(sunBroad.mul(float(0.22)).add(sunTight.mul(float(0.42)).mul(cloudAtten)))
      .mul(aboveH);

    const skyWithSun = skyWithClouds.add(mix(daySunAdd, nightMoonAdd, uNightMix));

    // Seamless burning quarantine city horizon ember glow + subtle Day mist
    const hBand = exp(abs(elev.sub(float(0.015))).mul(float(-14.5))).mul(
      smoothstep(float(-0.12), float(0.005), elev)
    );
    const w1 = float(0.5).add(
      float(0.5).mul(sin(dir.x.mul(float(4.7)).add(dir.z.mul(float(3.1))).add(float(0.6))))
    );
    const w2 = float(0.5).add(
      float(0.5).mul(cos(dir.z.mul(float(6.1)).sub(dir.x.mul(float(3.5))).add(float(1.5))))
    );
    const emberMask = pow(
      clamp(w1.mul(float(0.62)).add(w2.mul(float(0.54))).sub(float(0.14)), float(0.0), float(1.0)),
      float(2.1)
    );
    const emberFlicker = float(0.92).add(
      float(0.08).mul(
        sin(uTime.mul(float(1.8)).add(dir.x.mul(float(6.5))).sub(dir.z.mul(float(4.2))))
      )
    );
    const nightEmber = vec3(0.624, 0.0561, 0.0116);
    const emberGlow = nightEmber.mul(
      emberMask
        .mul(hBand)
        .mul(emberFlicker)
        .mul(float(0.55))
        .add(effectiveCloudCover.mul(exp(upper.mul(float(-5.2)))).mul(emberMask).mul(float(0.16)))
    );
    const dayMistGlow = dayHorizon.mul(hBand.mul(float(0.22)));
    const skyWithHorizon = skyWithSun.add(mix(dayMistGlow, emberGlow, uNightMix));

    // Real-time Storm cloud lightning flash
    const flashSky = smoothstep(float(-0.02), float(0.16), elev);
    const flashCloud = float(0.30)
      .add(float(1.0).sub(effectiveCloudCover.mul(float(0.45))).mul(float(0.78)))
      .add(cloudLitMask.mul(float(0.35)));
    const lightningCol = vec3(0.4125, 0.6308, 1.0);
    const skyLit = skyWithHorizon.add(
      lightningCol.mul(uLightningFlash).mul(flashSky).mul(flashCloud).mul(mix(float(0.28), float(0.88), uNightMix))
    );

    // Subtle screen-space IGN TPDF dither (perceptually matched ±0.5/255 sRGB -> zero banding!)
    const sc = screenCoordinate;
    const d1 = tslIgn(sc);
    const d2 = tslIgn(sc.add(vec2(17.0, 31.0)));
    const tpdf = d1.add(d2).sub(float(1.0)).mul(float(0.5 / 255.0));
    const ditherAmp = vec3(0.18, 0.18, 0.18).add(sqrt(max(skyLit, vec3(0.0001, 0.0001, 0.0001))).mul(float(1.35)));
    return max(skyLit.add(ditherAmp.mul(tpdf)), vec3(0.0, 0.0, 0.0));
  });

  const mat = new MeshBasicNodeMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    toneMapped: true
  });
  mat.colorNode = skyColorNode();
  return mat;
}

/**
 * Shared TSL volumetric beam alpha function:
 * computes smooth Fresnel grazing fade (`normalView`, `positionViewDirection`) and smooth vertical fade (`uv().y`),
 * multiplied by `materialOpacity` so callers can animate opacity at runtime if desired.
 */
const volumetricBeamOpacityNode = Fn(() => {
  const vY = uv().y;
  const ndotv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0001), float(1.0));
  const fresnel = pow(ndotv, float(2.15));
  const bottomRamp = smoothstep(float(0.0), float(0.92), vY);
  const topCapFade = float(1.0).sub(smoothstep(float(0.9), float(1.0), vY));
  const vertFade = pow(bottomRamp.max(float(0.0001)), float(1.45))
    .mul(smoothstep(float(0.0), float(0.02), vY))
    .mul(topCapFade);
  return materialOpacity.mul(fresnel).mul(vertFade);
});

/**
 * Generates a 1D vertical grayscale alphaMap (`4x256` CanvasTexture) for the 360-degree film-matte
 * distant horizon cylinder: opaque (`255`) across the lower skyline silhouette, then smooth cubic
 * fade to `0` at the top rim so the photographic horizon blends seamlessly into the live SkyDome.
 */
function createHorizonAlphaFadeTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 4;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    for (let y = 0; y < 256; y++) {
      // Canvas y=0 is UV v=1.0 (top edge), y=255 is UV v=0.0 (bottom horizon base)
      const v = 1.0 - y / 255;
      let a = 1.0;
      if (v >= 0.94) {
        a = 0.0;
      } else if (v > 0.36) {
        const t = (v - 0.36) / (0.94 - 0.36);
        const smooth = t * t * (3.0 - 2.0 * t);
        a = Math.pow(Math.max(0, 1.0 - smooth), 1.4);
      }
      const g = Math.max(0, Math.min(255, Math.round(a * 255)));
      ctx.fillStyle = `rgb(${g},${g},${g})`;
      ctx.fillRect(0, y, 4, 1);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Atmospheric Quarantine Sky Dome (Analytical GPU Shader) + Distant Layered Industrial Metropolis Skyline
 * + Seamless 360-Degree Film-Matte Distant Horizon Backdrop + Storm Rain & Lightning.
 */
export class QuarantineAtmosphere {
  public group: THREE.Group;
  /** Optional callback fired on each Storm lightning strike peak (e.g. for spatial thunderclap audio). */
  public onLightningFlash?: (intensity: number) => void;

  private skyMesh: THREE.Mesh;
  private skyMat: THREE.ShaderMaterial | MeshBasicNodeMaterial;
  private usingNodeMaterial = false;
  private dayCloudTex: THREE.Texture;
  private nightCloudTex: THREE.Texture;
  private readonly glSkyUniforms: SkyGLUniforms;
  private readonly uSkyTime = uniform(0.0);
  private readonly uSkyNight = uniform(0.0);
  private readonly uSkyLightning = uniform(0.0);
  private readonly uDayCloudReady = uniform(0.0);
  private readonly uNightCloudReady = uniform(0.0);

  private horizonMatteMesh: THREE.Mesh;
  private horizonMatteMat: THREE.MeshBasicMaterial;
  private horizonMatteTex: THREE.Texture;
  private horizonAlphaTex: THREE.CanvasTexture;
  private horizonMatteLoaded = false;
  private horizonMatteY = 92;
  private skylineVisible = true;

  private skylineMesh: THREE.Mesh;
  private skylineMat: THREE.MeshBasicMaterial;
  private importedSkylineMeshes: THREE.InstancedMesh[] = [];
  private importedSkylineSpecs: Array<
    Array<{ ang: number; isFar: boolean; randDist: number; rotJitter: number; sx: number; sy: number; sz: number }>
  > = [];
  private _worldRadiusM = 136;
  public lastWorldRadius = 136;
  public lastFarPlane = 0;
  private winTex: THREE.CanvasTexture;
  private beaconsMesh: THREE.Mesh;
  private beaconMat: THREE.MeshBasicMaterial;
  private rainLines: THREE.LineSegments;
  private rainMat: THREE.LineBasicMaterial;
  private rainGpuMat: THREE.ShaderMaterial;
  private rainPositions: Float32Array;
  private readonly glRainUniforms = {
    uTime: { value: 0 },
    uCamPos: { value: new THREE.Vector3() },
    uColor: { value: new THREE.Color(0x9ec0de) },
    uOpacity: { value: 0.24 }
  };
  private nightMode = false;
  private rainEnabled = true;
  private baseSunIntensity = 1.35;
  private lightningFlash = 0;
  private nextLightningTimer = 4.5;
  private disposed = false;

  private readonly rainCount: number;

  constructor(scene: THREE.Scene, compactSky = false) {
    this.rainCount = compactSky ? 260 : 380;
    this.group = new THREE.Group();
    this.group.name = 'QuarantineAtmosphere';

    // Load seamless horizontally-wrapped Nano Banana storm cloud film-mattes (Day & Night, 0 extra DC!)
    const cloudLoader = new THREE.TextureLoader();
    const configureCloudTex = (tex: THREE.Texture): THREE.Texture => {
      // Explicitly keep NoColorSpace so GLSL & TSL both decode sRGB -> linear deterministically via pow(2.2)
      tex.colorSpace = THREE.NoColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.generateMipmaps = true;
      return tex;
    };
    this.dayCloudTex = configureCloudTex(
      cloudLoader.load('assets/textures/mattes/sky_clouds_day.jpg', (tex) => {
        if (this.disposed) {
          tex.dispose();
          return;
        }
        tex.needsUpdate = true;
        this.glSkyUniforms.uDayCloudReady.value = 1.0;
        this.uDayCloudReady.value = 1.0;
      })
    );
    this.nightCloudTex = configureCloudTex(
      cloudLoader.load('assets/textures/mattes/sky_clouds_night.jpg', (tex) => {
        if (this.disposed) {
          tex.dispose();
          return;
        }
        tex.needsUpdate = true;
        this.glSkyUniforms.uNightCloudReady.value = 1.0;
        this.uNightCloudReady.value = 1.0;
      })
    );
    this.glSkyUniforms = {
      uTime: { value: 0.0 },
      uNightMix: { value: 0.0 },
      uLightningFlash: { value: 0.0 },
      uDayCloudTex: { value: this.dayCloudTex },
      uNightCloudTex: { value: this.nightCloudTex },
      uDayCloudReady: { value: 0.0 },
      uNightCloudReady: { value: 0.0 }
    };

    // 1. Analytical High-Precision Procedural GPU Sky Dome + Seamless Dual-Layer Parallax Storm Clouds (1 DC total)
    // Defaults to WebGL2 ShaderMaterial; RendererManager.init() upgrades to TSL MeshBasicNodeMaterial on WebGPU.
    const skyGeom = new THREE.SphereGeometry(280, 32, 24);
    this.skyMat = createWebGLSkyMaterial(this.glSkyUniforms);
    this.skyMesh = new THREE.Mesh(skyGeom, this.skyMat);
    this.skyMesh.frustumCulled = false;
    // Render AFTER opaque walls/floors/ceilings (renderOrder 0) and BEFORE transparents so hardware Early-Z rejects occluded sky pixels!
    this.skyMesh.renderOrder = 50;
    this.group.add(this.skyMesh);

    // 2. Distant 2-Tier Layered Metropolis & Industrial Port Skyline (Near 148..172m + Far 178..212m, 1 DC!)
    // Max world dist <= 212m + 12m = 224m -> visible from every arena edge even at camera.far = 320m!
    const bldgParts: THREE.BufferGeometry[] = [];
    const beaconParts: THREE.BufferGeometry[] = [];
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    const pos = new THREE.Vector3();
    const unitScale = new THREE.Vector3(1, 1, 1);
    const sunDir = new THREE.Vector3(0.525, 0.774, 0.359).normalize();

    let seed = 7331;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    const pushSkylineGeom = (
      raw: THREE.BufferGeometry,
      x: number,
      y: number,
      z: number,
      ry: number,
      tier: 0 | 1,
      rx = 0
    ) => {
      const g = raw.index ? raw.toNonIndexed() : raw;
      if (g !== raw) raw.dispose();
      e.set(rx, ry, 0, 'YXZ');
      q.setFromEuler(e);
      pos.set(x, y, z);
      m.compose(pos, q, unitScale);
      g.applyMatrix4(m);
      if (!g.getAttribute('normal')) g.computeVertexNormals();
      const posAttr = g.getAttribute('position');
      const normAttr = g.getAttribute('normal');
      const count = posAttr.count;
      if (!g.getAttribute('uv')) {
        g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
      }

      // Bake atmospheric depth, directional sunlit/moonlit 3D relief & warm horizon ember underglow!
      const colors = new Float32Array(count * 3);
      const tierLift = tier === 1 ? 0.16 : 0.0;
      const tierBase = tier === 1 ? 0.72 : 0.52;
      for (let vi = 0; vi < count; vi++) {
        const vx = posAttr.getX(vi);
        const vy = posAttr.getY(vi);
        const vz = posAttr.getZ(vi);
        const nx = normAttr.getX(vi);
        const ny = normAttr.getY(vi);
        const nz = normAttr.getZ(vi);

        const hNorm = THREE.MathUtils.clamp((vy + 4) / 76, 0, 1);
        const ndotl = nx * sunDir.x + ny * sunDir.y + nz * sunDir.z;
        const relief = 0.84 + THREE.MathUtils.clamp(ndotl * 0.5 + 0.5, 0, 1) * 0.34;
        // Subtle vertical mist/skyline rim lift
        const shade = (tierBase + hNorm * 0.42 + tierLift) * relief;

        // Warm burning-quarantine horizon ember wash near base (y < 22m), modulated smoothly around horizon
        const dirLen = Math.hypot(vx, vz) || 1;
        const dx = vx / dirLen;
        const dz = vz / dirLen;
        const w1 = 0.5 + 0.5 * Math.sin(dx * 4.7 + dz * 3.1 + 0.6);
        const w2 = 0.5 + 0.5 * Math.cos(dz * 6.1 - dx * 3.5 + 1.5);
        const emberSector = THREE.MathUtils.clamp(w1 * 0.62 + w2 * 0.54 - 0.16, 0, 1);
        const emberBand = Math.exp(-Math.max(0, vy + 2) * 0.065) * emberSector * (tier === 1 ? 0.52 : 0.34);

        const o = vi * 3;
        colors[o] = THREE.MathUtils.clamp(shade * 0.94 + emberBand * 0.68, 0.12, 1.35);
        colors[o + 1] = THREE.MathUtils.clamp(shade * 0.98 + emberBand * 0.24, 0.12, 1.3);
        colors[o + 2] = THREE.MathUtils.clamp(shade * 1.08 + tierLift * 0.12 + emberBand * 0.08, 0.14, 1.35);
      }
      g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      bldgParts.push(g);
    };

    const addBox = (
      w: number,
      h: number,
      d: number,
      x: number,
      y: number,
      z: number,
      ry: number,
      tier: 0 | 1,
      rz = 0
    ) => {
      pushSkylineGeom(new THREE.BoxGeometry(w, h, d), x, y, z, ry, tier, rz);
    };

    // Tier 1: Near Industrial Silhouette Ring (40 structures at 148..172m — cranes, water towers, damaged ruins, warehouses)
    for (let i = 0; i < 40; i++) {
      const ang = (i / 40) * Math.PI * 2 + (rand() - 0.5) * 0.07;
      const dist = 148 + rand() * 24;
      const x = Math.cos(ang) * dist;
      const z = Math.sin(ang) * dist;
      const rot = -ang;
      const cosA = Math.cos(ang);
      const sinA = Math.sin(ang);
      const tangX = -sinA;
      const tangZ = cosA;

      if (i % 5 === 0) {
        // Tall Industrial Port Gantry Crane (twin lattice legs + horizontal cantilevered boom jib + cab + counterweight)
        const ch = 30 + rand() * 14;
        addBox(1.8, ch, 1.8, x + tangX * 4.2, ch * 0.5 - 3, z + tangZ * 4.2, rot, 0);
        addBox(1.8, ch, 1.8, x - tangX * 4.2, ch * 0.5 - 3, z - tangZ * 4.2, rot, 0);
        // Cross-beam tie & operator cab
        addBox(2.2, 1.8, 10.2, x, ch * 0.58 - 3, z, rot, 0);
        addBox(2.4, 2.2, 26.0, x, ch - 2.2, z, rot, 0);
        // Upper apex A-frame mast + angled suspension stays
        addBox(1.6, 8.5, 1.6, x, ch + 2.2, z, rot, 0);
        addBox(0.8, 0.8, 13.5, x + tangX * 6.2, ch + 1.8, z + tangZ * 6.2, rot, 0, 0.42);
        addBox(0.8, 0.8, 13.5, x - tangX * 6.2, ch + 1.8, z - tangZ * 6.2, rot, 0, -0.42);
        const sg = new THREE.SphereGeometry(0.8, 6, 6);
        sg.translate(x, ch + 6.6, z);
        beaconParts.push(sg);
      } else if (i % 7 === 2) {
        // Refinery Smokestack Pair + Cylindrical Elevated Water Tower
        const sh = 34 + rand() * 16;
        pushSkylineGeom(new THREE.CylinderGeometry(1.4, 2.5, sh, 8), x, sh * 0.5 - 3, z, 0, 0);
        pushSkylineGeom(new THREE.CylinderGeometry(2.1, 2.1, 1.4, 8), x, sh * 0.72 - 3, z, 0, 0);
        const wtH = 18 + rand() * 6;
        pushSkylineGeom(new THREE.CylinderGeometry(3.8, 3.8, 6.2, 10), x + tangX * 9.5, wtH, z + tangZ * 9.5, 0, 0);
        pushSkylineGeom(new THREE.ConeGeometry(4.1, 3.0, 10), x + tangX * 9.5, wtH + 4.6, z + tangZ * 9.5, 0, 0);
        addBox(1.1, wtH, 1.1, x + tangX * 7.5, wtH * 0.5 - 3, z + tangZ * 7.5, rot, 0);
        addBox(1.1, wtH, 1.1, x + tangX * 11.5, wtH * 0.5 - 3, z + tangZ * 11.5, rot, 0);
      } else {
        // Low-to-mid Industrial Warehouse / Damaged Collapsed Quarantine Block with HVAC & rooftop trusses
        const w = 10 + rand() * 14;
        const d = 10 + rand() * 14;
        const h = 13 + rand() * 20;
        addBox(w, h, d, x, h * 0.5 - 3, z, rot, 0);
        // Uneven stepped rooftop parapet / damaged silhouette wing
        addBox(w * 0.52, 4.5 + rand() * 6, d * 0.58, x + tangX * (d * 0.18), h + 0.5, z + tangZ * (d * 0.18), rot, 0);
        // Rooftop HVAC & truss frame
        addBox(w * 0.28, 2.8, d * 0.28, x - tangX * (d * 0.22), h - 1.2, z - tangZ * (d * 0.22), rot, 0);
        if (rand() > 0.5) {
          const antH = 7 + rand() * 8;
          addBox(0.55, antH, 0.55, x, h + antH * 0.5 - 2, z, rot, 0);
        }
      }
    }

    // Tier 2: Far Metropolis Skyscraper Ring (58 stepped towers at 178..212m with crowns, trusses & spires)
    for (let i = 0; i < 58; i++) {
      const ang = (i / 58) * Math.PI * 2 + (rand() - 0.5) * 0.05;
      const dist = 178 + rand() * 34;
      const x = Math.cos(ang) * dist;
      const z = Math.sin(ang) * dist;
      const rot = -ang;
      const w = 11 + rand() * 18;
      const d = 11 + rand() * 16;
      const h = 24 + Math.pow(rand(), 1.35) * 56;
      addBox(w, h, d, x, h * 0.5 - 3, z, rot, 1);

      // Stepped skyscraper upper setback + mechanical penthouse crown + rooftop truss lattice
      const tierH = 7 + rand() * 14;
      addBox(w * 0.68, tierH, d * 0.68, x, h + tierH * 0.5 - 3, z, rot, 1);
      if (h > 42) {
        const crownH = 5 + rand() * 8;
        addBox(w * 0.42, crownH, d * 0.42, x, h + tierH + crownH * 0.5 - 3, z, rot, 1);
        // Open rooftop steel truss crown frame
        addBox(w * 0.56, 0.9, 0.9, x, h + tierH + crownH - 2.6, z, rot, 1);
        addBox(0.9, 0.9, d * 0.56, x, h + tierH + crownH - 2.6, z, rot, 1);
        if (rand() > 0.35) {
          const spireH = 12 + rand() * 15;
          addBox(0.65, spireH, 0.65, x, h + tierH + crownH + spireH * 0.5 - 3, z, 0, 1);
          if (i % 3 === 0) {
            const sg = new THREE.SphereGeometry(0.85, 6, 6);
            sg.translate(x, h + tierH + crownH + spireH - 2.6, z);
            beaconParts.push(sg);
          }
        }
      } else if (rand() > 0.45) {
        const spireH = 10 + rand() * 12;
        addBox(0.55, spireH, 0.55, x, h + tierH + spireH * 0.5 - 3, z, 0, 1);
        if (i % 4 === 0) {
          const sg = new THREE.SphereGeometry(0.8, 6, 6);
          sg.translate(x, h + tierH + spireH - 2.6, z);
          beaconParts.push(sg);
        }
      }
    }

    // High-resolution architectural office-band window texture with realistic floor clustering & blackout stories
    const winCanvas = document.createElement('canvas');
    winCanvas.width = 256;
    winCanvas.height = 512;
    const wctx = winCanvas.getContext('2d')!;
    wctx.fillStyle = '#252e39';
    wctx.fillRect(0, 0, 256, 512);
    // Vertical structural mullions
    wctx.fillStyle = '#182028';
    for (let mx = 0; mx < 256; mx += 32) {
      wctx.fillRect(mx, 0, 4, 512);
    }
    for (let wy = 12; wy < 500; wy += 14) {
      const floorActive = ((wy * 23) % 19) > 10; // Some floors blacked out during quarantine power failures
      wctx.fillStyle = '#151b23';
      wctx.fillRect(0, wy - 3, 256, 3); // Concrete slab spandrel band
      for (let wx = 8; wx < 248; wx += 16) {
        const r = ((wx * 37 + wy * 19) % 101) / 101;
        if (floorActive && r > 0.76) {
          wctx.fillStyle = r > 0.89 ? '#eab66e' : '#8db8d6';
        } else {
          wctx.fillStyle = '#1a222c';
        }
        wctx.fillRect(wx, wy, 10, 6);
      }
    }
    this.winTex = new THREE.CanvasTexture(winCanvas);
    this.winTex.wrapS = THREE.RepeatWrapping;
    this.winTex.wrapT = THREE.RepeatWrapping;
    this.winTex.repeat.set(1, 2);
    this.winTex.colorSpace = THREE.SRGBColorSpace;

    this.skylineMat = new THREE.MeshBasicMaterial({
      color: 0x8694a2,
      map: this.winTex,
      vertexColors: true,
      fog: true
    });
    const mergedSkylineGeom = mergeGeometries(bldgParts, false);
    for (let i = 0; i < bldgParts.length; i++) bldgParts[i].dispose();
    this.skylineMesh = new THREE.Mesh(mergedSkylineGeom, this.skylineMat);
    this.skylineMesh.frustumCulled = false;
    this.group.add(this.skylineMesh);

    this.beaconMat = new THREE.MeshBasicMaterial({
      color: 0xff2218,
      fog: false
    });
    const mergedBeaconGeom = mergeGeometries(beaconParts, false);
    for (let i = 0; i < beaconParts.length; i++) beaconParts[i].dispose();
    this.beaconsMesh = new THREE.Mesh(mergedBeaconGeom, this.beaconMat);
    this.beaconsMesh.frustumCulled = false;
    this.group.add(this.beaconsMesh);

    // 2b. Seamless 360-Degree Film-Matte Distant Horizon Backdrop (1 DC, MirroredRepeatWrapping, top alpha fade, fogged)
    this.horizonAlphaTex = createHorizonAlphaFadeTexture();
    const matteLoader = new THREE.TextureLoader();
    this.horizonMatteTex = matteLoader.load(
      'assets/textures/mattes/skyline_horizon_day.jpg',
      (tex) => {
        if (this.disposed) {
          tex.dispose();
          return;
        }
        this.horizonMatteLoaded = true;
        this.horizonMatteMesh.visible = this.skylineVisible;
        tex.needsUpdate = true;
      }
    );
    this.horizonMatteTex.colorSpace = THREE.SRGBColorSpace;
    this.horizonMatteTex.wrapS = THREE.MirroredRepeatWrapping;
    this.horizonMatteTex.wrapT = THREE.ClampToEdgeWrapping;
    // Crop bottom ~4% waterline and mirror 4 even segments around 360° for zero vertical seam cut
    this.horizonMatteTex.offset.set(0, 0.04);
    this.horizonMatteTex.repeat.set(4, 0.96);
    this.horizonMatteTex.minFilter = THREE.LinearMipmapLinearFilter;
    this.horizonMatteTex.magFilter = THREE.LinearFilter;
    this.horizonMatteTex.generateMipmaps = true;

    this.horizonMatteMat = new THREE.MeshBasicMaterial({
      map: this.horizonMatteTex,
      alphaMap: this.horizonAlphaTex,
      color: 0xb8c4cf,
      side: THREE.BackSide,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
      fog: true
    });
    const horizonGeom = new THREE.CylinderGeometry(1.0, 1.0, 1.0, 48, 1, true);
    this.horizonMatteMesh = new THREE.Mesh(horizonGeom, this.horizonMatteMat);
    this.horizonMatteMesh.name = 'SkyDome_HorizonMatte';
    this.horizonMatteMesh.frustumCulled = false;
    // Render FIRST in the transparent queue (after opaque skyMesh renderOrder=50, before all foreground renderOrder>=0 transparents)
    this.horizonMatteMesh.renderOrder = -10;
    this.horizonMatteMesh.visible = false; // Shown cleanly on texture load (auto-hidden indoors inside Ward 5)
    this._updateHorizonMatteScale();
    this.group.add(this.horizonMatteMesh);

    // 3. Atmospheric Falling Storm Rain Streaks (1 draw call; 100% GPU vertex-shader wrapped on WebGL2 -> 0 CPU uploads/frame!)
    this.rainPositions = new Float32Array(this.rainCount * 6);
    const rainOrigins = new Float32Array(this.rainCount * 6);
    const rainTips = new Float32Array(this.rainCount * 6);
    for (let i = 0; i < this.rainCount; i++) {
      const rx = (Math.random() - 0.5) * 44;
      const ry = Math.random() * 20;
      const rz = (Math.random() - 0.5) * 44;
      const idx = i * 6;
      this.rainPositions[idx] = rx;
      this.rainPositions[idx + 1] = ry;
      this.rainPositions[idx + 2] = rz;
      this.rainPositions[idx + 3] = rx - 0.032;
      this.rainPositions[idx + 4] = ry - 0.21;
      this.rainPositions[idx + 5] = rz - 0.016;

      rainOrigins[idx] = rx;
      rainOrigins[idx + 1] = ry;
      rainOrigins[idx + 2] = rz;
      rainOrigins[idx + 3] = rx;
      rainOrigins[idx + 4] = ry;
      rainOrigins[idx + 5] = rz;

      rainTips[idx] = 0;
      rainTips[idx + 1] = 0;
      rainTips[idx + 2] = 0;
      rainTips[idx + 3] = -0.032;
      rainTips[idx + 4] = -0.21;
      rainTips[idx + 5] = -0.016;
    }
    const rainGeom = new THREE.BufferGeometry();
    rainGeom.setAttribute('position', new THREE.BufferAttribute(this.rainPositions, 3));
    rainGeom.setAttribute('aOrigin', new THREE.BufferAttribute(rainOrigins, 3));
    rainGeom.setAttribute('aTipOffset', new THREE.BufferAttribute(rainTips, 3));
    this.rainMat = new THREE.LineBasicMaterial({
      color: 0x9ec0de,
      transparent: true,
      opacity: 0.24,
      depthWrite: false
    });
    this.rainGpuMat = new THREE.ShaderMaterial({
      uniforms: this.glRainUniforms,
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */ `
        attribute vec3 aOrigin;
        attribute vec3 aTipOffset;
        uniform float uTime;
        uniform vec3 uCamPos;
        void main() {
          vec3 box = vec3(44.0, 19.5, 44.0);
          vec3 drifted = aOrigin + vec3(-3.4, -23.0, -1.8) * uTime;
          vec3 rel = mod(drifted - vec3(uCamPos.x, 0.2, uCamPos.z) + vec3(22.0, 0.0, 22.0), box);
          vec3 worldPos = vec3(uCamPos.x - 22.0 + rel.x, 0.2 + rel.y, uCamPos.z - 22.0 + rel.z) + aTipOffset;
          gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        uniform float uOpacity;
        void main() {
          gl_FragColor = vec4(uColor, uOpacity);
        }
      `
    });
    this.rainLines = new THREE.LineSegments(rainGeom, this.rainGpuMat);
    this.rainLines.visible = false;
    this.rainLines.frustumCulled = false;
    this.group.add(this.rainLines);

    scene.add(this.group);
  }

  /**
   * Selects the active sky shader backend cleanly once RendererManager.init() resolves
   * WebGPURenderer (TSL MeshBasicNodeMaterial) vs WebGL2 (highp ShaderMaterial).
   */
  public setUseNodeMaterials(useNodeMaterials: boolean): void {
    if (this.disposed || this.usingNodeMaterial === useNodeMaterials) return;
    this.usingNodeMaterial = useNodeMaterials;
    const prevMat = this.skyMat;
    this.skyMat = useNodeMaterials
      ? createTSLSkyMaterial(
          this.uSkyTime,
          this.uSkyNight,
          this.uSkyLightning,
          this.dayCloudTex,
          this.nightCloudTex,
          this.uDayCloudReady,
          this.uNightCloudReady
        )
      : createWebGLSkyMaterial(this.glSkyUniforms);
    this.skyMesh.material = this.skyMat;
    this.rainLines.material = useNodeMaterials ? this.rainMat : this.rainGpuMat;
    prevMat.dispose();
  }

  public setBaseSunIntensity(intensity: number): void {
    this.baseSunIntensity = intensity;
  }

  public setRainEnabled(enabled: boolean): void {
    this.rainEnabled = enabled;
    this.rainLines.visible = this.rainEnabled;
  }

  public isRainActive(): boolean {
    return this.rainEnabled && this.rainLines.visible;
  }

  /**
   * Replaces the procedural cardboard skyline boxes with real imported ruined industrial/urban buildings
   * instanced around the 360-degree horizon (strictly 1 draw call per building template, PBR lit & fogged!).
   */
  public mountSkylineModels(templates: THREE.Object3D[]): void {
    if (this.disposed || templates.length === 0) return;

    // Dispose any previously mounted instanced skyline meshes
    for (let i = 0; i < this.importedSkylineMeshes.length; i++) {
      const im = this.importedSkylineMeshes[i];
      im.removeFromParent();
      im.geometry.dispose();
      const mats = Array.isArray(im.material) ? im.material : [im.material];
      for (let m = 0; m < mats.length; m++) mats[m].dispose();
    }
    this.importedSkylineMeshes.length = 0;

    // Extract the primary mesh from each imported building GLB
    const extracted: Array<{ geom: THREE.BufferGeometry; mat: THREE.MeshStandardMaterial }> = [];
    for (let t = 0; t < templates.length; t++) {
      let bestMesh: THREE.Mesh | null = null;
      let bestVerts = 0;
      templates[t].updateMatrixWorld(true);
      templates[t].traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (!mesh.isMesh || !mesh.geometry) return;
        const cnt = mesh.geometry.attributes.position?.count ?? 0;
        if (cnt > bestVerts) {
          bestVerts = cnt;
          bestMesh = mesh;
        }
      });
      if (!bestMesh) continue;
      const bm = bestMesh as THREE.Mesh;
      const g = dequantizeBufferGeometry(bm.geometry.clone());
      g.applyMatrix4(bm.matrixWorld);
      const srcMat = (Array.isArray(bm.material) ? bm.material[0] : bm.material) as THREE.MeshStandardMaterial;
      const mat = new THREE.MeshStandardMaterial({
        color: srcMat?.color ? srcMat.color.clone().multiplyScalar(0.85) : new THREE.Color(0x6e7884),
        map: srcMat?.map ?? null,
        normalMap: srcMat?.normalMap ?? null,
        roughness: Math.max(0.72, srcMat?.roughness ?? 0.84),
        metalness: Math.min(0.25, srcMat?.metalness ?? 0.12),
        fog: true
      });
      extracted.push({ geom: g, mat });
    }
    if (extracted.length === 0) return;

    let seed = 9187;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    const totalPerTemplate = extracted.length === 1 ? 36 : 22;
    this.importedSkylineSpecs.length = 0;

    for (let ti = 0; ti < extracted.length; ti++) {
      const { geom, mat } = extracted[ti];
      const im = new THREE.InstancedMesh(geom, mat, totalPerTemplate);
      im.castShadow = false;
      im.receiveShadow = false;
      im.frustumCulled = false;

      const specs: Array<{
        ang: number;
        isFar: boolean;
        randDist: number;
        rotJitter: number;
        sx: number;
        sy: number;
        sz: number;
      }> = [];
      for (let i = 0; i < totalPerTemplate; i++) {
        const slotIndex = i * extracted.length + ti;
        const totalSlots = totalPerTemplate * extracted.length;
        const ang = (slotIndex / totalSlots) * Math.PI * 2 + (rand() - 0.5) * 0.08;
        const isFar = i % 2 === 1;
        const randDist = rand();
        const sx = (isFar ? 1.15 : 0.85) + rand() * 0.65;
        const sy = (isFar ? 1.25 : 0.82) + rand() * 0.95;
        const sz = (isFar ? 1.15 : 0.85) + rand() * 0.65;
        const rotJitter = (rand() - 0.5) * 0.65;
        specs.push({ ang, isFar, randDist, rotJitter, sx, sy, sz });
      }
      im.userData.isSkyline = true;
      im.userData.skylineHidden = false;
      this.group.add(im);
      this.importedSkylineMeshes.push(im);
      this.importedSkylineSpecs.push(specs);
    }

    this._layoutImportedSkyline();

    // Hide legacy procedural box skyline AND its red aviation beacons once real ruined buildings are mounted!
    this.skylineMesh.visible = false;
    this.beaconsMesh.visible = false;
  }

  private _layoutImportedSkyline(): void {
    const dummy = new THREE.Object3D();
    const isExpanded = this._worldRadiusM > 160;
    const isOpenWorldTheater = this._worldRadiusM >= 220;
    const nearBase = Math.max(136, this._worldRadiusM + 48);
    const farBase = Math.max(168, this._worldRadiusM + 86);
    const scaleMult = isExpanded ? 1.38 : 1.0;

    for (let ti = 0; ti < this.importedSkylineMeshes.length; ti++) {
      const im = this.importedSkylineMeshes[ti];
      const specs = this.importedSkylineSpecs[ti];
      if (!specs) continue;
      for (let i = 0; i < specs.length; i++) {
        const s = specs[i];
        const dist = s.isFar ? farBase + s.randDist * 34 : nearBase + s.randDist * 24;
        dummy.position.set(Math.cos(s.ang) * dist, -3.5, Math.sin(s.ang) * dist);
        dummy.rotation.set(0, -s.ang + s.rotJitter, 0);
        dummy.scale.set(s.sx * scaleMult, s.sy * scaleMult, s.sz * scaleMult);
        dummy.updateMatrix();
        im.setMatrixAt(i, dummy.matrix);
      }
      im.count = specs.length;
      im.instanceMatrix.needsUpdate = true;
      im.userData.skylineHidden = isOpenWorldTheater || !this.skylineVisible;
      im.visible = !isOpenWorldTheater && this.skylineVisible && im.count > 0;
      im.userData.skylineLayoutVersion = ((im.userData.skylineLayoutVersion as number) || 0) + 1;
    }
  }

  private _updateHorizonMatteScale(): void {
    const desiredHorizonR = Math.max(210, this._worldRadiusM + 132);
    const maxSafeHorizonR =
      this.lastFarPlane > 0 ? Math.max(195, this.lastFarPlane * 0.84) : desiredHorizonR;
    const horizonR = Math.min(desiredHorizonR, maxSafeHorizonR);
    // Preserve true 16:9 panoramic aspect ratio at 4 mirrored wraps around 360° (no stretched buildings)
    const horizonH = horizonR * 0.78;
    this.horizonMatteY = horizonH * 0.5 - 6.0;
    this.horizonMatteMesh.scale.set(horizonR, horizonH, horizonR);
    this.horizonMatteMesh.position.y = this.horizonMatteY;
  }

  /**
   * Adapts sky dome radius and 360-degree skyline ring distance to fit either compact arenas (~136m)
   * or seamless open-world quarantine zones (~220m..420m) without skyline buildings intruding into districts
   * or skyMesh clipping against camera.far on Low/Compact tiers.
   */
  public setWorldRadius(worldRadiusM: number, farPlaneM?: number): void {
    if (this.disposed) return;
    const clamped = Math.max(136, worldRadiusM);
    const safeFar =
      typeof farPlaneM === 'number' && Number.isFinite(farPlaneM) && farPlaneM > 0 ? farPlaneM : 0;
    const radiusChanged = Math.abs(this._worldRadiusM - clamped) >= 1e-2;
    const farChanged = Math.abs(this.lastFarPlane - safeFar) >= 1e-2;
    if (!radiusChanged && !farChanged) return;

    this._worldRadiusM = clamped;
    this.lastWorldRadius = clamped;
    this.lastFarPlane = safeFar;

    // Base skyMesh sphere radius is 280m and tracks cameraPos every frame.
    // Keep skyRadius <= farPlaneM * 0.88 (fixes Low tier 420m far vs 465m skyMesh clip!) while keeping
    // the dome behind all distant skyline buildings on High/Ultra tiers.
    const desiredSkyR =
      safeFar > 0 ? Math.max(280, clamped + 245, safeFar * 0.8) : Math.max(280, clamped + 145);
    const maxSafeSkyR = safeFar > 0 ? Math.max(220, safeFar * 0.88) : desiredSkyR;
    const skyScale = Math.min(desiredSkyR, maxSafeSkyR) / 280;
    this.skyMesh.scale.setScalar(skyScale);
    this._updateHorizonMatteScale();

    if (radiusChanged) {
      const skylineScale = Math.max(1.0, (clamped + 52) / 148);
      this.skylineMesh.scale.set(skylineScale, 1.0, skylineScale);
      this.beaconsMesh.scale.set(skylineScale, 1.0, skylineScale);

      if (this.importedSkylineMeshes.length > 0) {
        this._layoutImportedSkyline();
      }
    }
  }

  /** Returns seamless day/night storm cloud textures and current night state for sky-reflecting water. */
  public getCloudTextures(): { day: THREE.Texture | null; night: THREE.Texture | null; isNight: boolean } {
    return {
      day: this.dayCloudTex ?? null,
      night: this.nightCloudTex ?? null,
      isNight: this.uSkyNight.value > 0.5
    };
  }

  /** Returns the mounted 360-degree instanced skyline meshes for per-instance camera frustum culling. */
  public getImportedSkylineMeshes(): THREE.InstancedMesh[] {
    return this.importedSkylineMeshes;
  }

  /**
   * Toggles distant skyline visibility cleanly (used indoors in solid-walled Ward 5 to draw 0 skyline tris
   * while automatically re-showing outdoors, near East Helipad, or during cutscenes).
   */
  public setSkylineVisible(visible: boolean): void {
    this.skylineVisible = visible;
    this.horizonMatteMesh.visible = visible && this.horizonMatteLoaded;
    const isOpenWorldTheater = this._worldRadiusM >= 220;
    const hidden = !visible || isOpenWorldTheater;
    if (this.importedSkylineMeshes.length > 0) {
      for (let i = 0; i < this.importedSkylineMeshes.length; i++) {
        const im = this.importedSkylineMeshes[i];
        im.userData.skylineHidden = hidden;
        if (hidden) {
          im.visible = false;
        } else if (im.count > 0) {
          im.visible = true;
        }
      }
      this.skylineMesh.visible = false;
      this.beaconsMesh.visible = false;
    } else {
      this.skylineMesh.visible = visible && !isOpenWorldTheater;
      this.beaconsMesh.visible = visible && !isOpenWorldTheater;
    }
  }

  public setNightMode(night: boolean, baseSunIntensity?: number): void {
    this.nightMode = night;
    if (baseSunIntensity !== undefined) {
      this.baseSunIntensity = baseSunIntensity;
    }
    const nightMix = night ? 1.0 : 0.0;
    this.glSkyUniforms.uNightMix.value = nightMix;
    this.uSkyNight.value = nightMix;
    this.glSkyUniforms.uLightningFlash.value = 0.0;
    this.uSkyLightning.value = 0.0;

    this.skylineMat.color.setHex(night ? 0x647892 : 0x8694a2);
    // Match photographic distant horizon matte luminance & color temperature to Day overcast vs Night slate-blue fog
    this.horizonMatteMat.color.setHex(night ? 0x2e415c : 0xb8c4cf);
    this.horizonMatteMat.opacity = night ? 0.86 : 0.9;
    const rainOp = night ? 0.30 : 0.19;
    this.rainMat.opacity = rainOp;
    this.glRainUniforms.uOpacity.value = rainOp;
    this.rainLines.visible = this.rainEnabled;
    this.lightningFlash = 0;
  }

  public update(
    dt: number,
    timeSec: number,
    cameraPos: THREE.Vector3,
    sunLight?: THREE.DirectionalLight,
    baseSunIntensity?: number
  ): void {
    if (this.disposed) return;

    // Keep sky dome & distant horizon matte centered on camera horizontally (zero allocations)
    this.skyMesh.position.set(cameraPos.x, 0, cameraPos.z);
    this.horizonMatteMesh.position.set(cameraPos.x, this.horizonMatteY, cameraPos.z);
    this.glSkyUniforms.uTime.value = timeSec;
    this.uSkyTime.value = timeSec;

    // Subtle aviation warning strobe pulse
    const strobe = Math.sin(timeSec * 3.4) > 0.55 ? 1.0 : 0.25;
    this.beaconMat.color.setRGB(strobe, 0.08 * strobe, 0.06 * strobe);

    // Storm lightning flash modulation (dramatic in Night Storm, subtle distant sheet lightning in Overcast Storm Day)
    if (this.nightMode || this.rainEnabled) {
      this.nextLightningTimer -= dt;
      if (this.nextLightningTimer <= 0) {
        this.lightningFlash = this.nightMode ? 0.85 + Math.random() * 0.40 : 0.45 + Math.random() * 0.28;
        this.nextLightningTimer = this.nightMode ? 6.0 + Math.random() * 8.0 : 11.0 + Math.random() * 12.0;
        this.onLightningFlash?.(this.lightningFlash);
      }
      if (this.lightningFlash > 0) {
        this.lightningFlash = Math.max(0, this.lightningFlash - dt * 3.6);
      }
      this.glSkyUniforms.uLightningFlash.value = this.lightningFlash;
      this.uSkyLightning.value = this.lightningFlash;

      if (baseSunIntensity !== undefined) {
        this.baseSunIntensity = baseSunIntensity;
      }
      if (sunLight) {
        const sunBoost = this.nightMode ? 2.5 : 1.05;
        sunLight.intensity = this.baseSunIntensity + this.lightningFlash * sunBoost;
      }
    } else {
      this.glSkyUniforms.uLightningFlash.value = 0.0;
      this.uSkyLightning.value = 0.0;
    }

    // Advance rain streaks wrapped around camera box (100% GPU vertex shader on WebGL2 -> 0 CPU uploads!)
    if (this.rainLines.visible) {
      if (!this.usingNodeMaterial) {
        this.glRainUniforms.uTime.value = timeSec;
        this.glRainUniforms.uCamPos.value.copy(cameraPos);
      } else {
        const fall = dt * 23.0;
        const windX = -dt * 3.4;
        const windZ = -dt * 1.8;
        const cx = cameraPos.x;
        const cz = cameraPos.z;
        const pos = this.rainPositions;
        for (let i = 0; i < this.rainCount; i++) {
          const idx = i * 6;
          let x = pos[idx] + windX;
          let y = pos[idx + 1] - fall;
          let z = pos[idx + 2] + windZ;
          if (y < 0.2) {
            y += 19.5;
            x = cx + (Math.random() - 0.5) * 42;
            z = cz + (Math.random() - 0.5) * 42;
          }
          if (Math.abs(x - cx) > 24) x = cx + (Math.random() - 0.5) * 42;
          if (Math.abs(z - cz) > 24) z = cz + (Math.random() - 0.5) * 42;

          pos[idx] = x;
          pos[idx + 1] = y;
          pos[idx + 2] = z;
          pos[idx + 3] = x - 0.032;
          pos[idx + 4] = y - 0.21;
          pos[idx + 5] = z - 0.016;
        }
        (this.rainLines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      }
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.onLightningFlash = undefined;
    this.group.removeFromParent();

    this.winTex.dispose();
    this.dayCloudTex.dispose();
    this.nightCloudTex.dispose();
    this.horizonMatteTex.dispose();
    this.horizonAlphaTex.dispose();

    for (let i = 0; i < this.importedSkylineMeshes.length; i++) {
      const im = this.importedSkylineMeshes[i];
      im.geometry.dispose();
      const mats = Array.isArray(im.material) ? im.material : [im.material];
      for (let m = 0; m < mats.length; m++) mats[m].dispose();
    }
    this.importedSkylineMeshes.length = 0;
    this.importedSkylineSpecs.length = 0;

    this.skyMesh.geometry.dispose();
    this.horizonMatteMesh.geometry.dispose();
    this.skylineMesh.geometry.dispose();
    this.beaconsMesh.geometry.dispose();
    this.rainLines.geometry.dispose();

    this.skyMat.dispose();
    this.horizonMatteMat.dispose();
    this.skylineMat.dispose();
    this.beaconMat.dispose();
    this.rainMat.dispose();
    this.rainGpuMat.dispose();
  }
}

/**
 * Soft-Fresnel Volumetric Light Beam Material.
 * Uses TSL `MeshBasicNodeMaterial` (`three/webgpu` + `three/tsl`) when `useNodeMaterials` is true (default),
 * with a legacy `THREE.ShaderMaterial` fallback strictly when `useNodeMaterials === false` (`WebGLRenderer`).
 * Smoothly fades grazing cylinder edges AND vertical distance so light beams look like real volumetric fog shafts.
 */
export function createVolumetricBeamMaterial(
  colorHex: number,
  opacity = 0.24,
  useNodeMaterials = true
): THREE.Material {
  if (useNodeMaterials) {
    const mat = new MeshBasicNodeMaterial({
      color: colorHex,
      opacity,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      fog: false
    });
    mat.opacityNode = volumetricBeamOpacityNode();
    return mat;
  }

  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uOpacity: { value: opacity }
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        // Grazing angle fade kills sharp geometric side edges completely!
        float ndotv = clamp(abs(dot(normalize(vNormalView), normalize(vViewDir))), 0.0001, 1.0);
        float fresnel = pow(ndotv, 2.15);
        // Smooth vertical falloff: brightest near lamp head (vUv.y = 1), fading softly to 0 at ground (vUv.y = 0)
        float bottomRamp = smoothstep(0.0, 0.92, vUv.y);
        float topCapFade = 1.0 - smoothstep(0.90, 1.0, vUv.y);
        float vertFade = pow(max(bottomRamp, 0.0001), 1.45) * smoothstep(0.0, 0.02, vUv.y) * topCapFade;
        float alpha = fresnel * vertFade * uOpacity;
        gl_FragColor = vec4(uColor, alpha);
      }
    `
  });
}

/**
 * Soft radial additive glow halo texture for lamp fixtures, beacons, and muzzle flashes.
 */
export function createRadialGlowTexture(innerHex: string, outerRgba: string): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 32);
  g.addColorStop(0.0, innerHex);
  g.addColorStop(0.28, innerHex);
  g.addColorStop(0.6, outerRgba);
  g.addColorStop(1.0, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
