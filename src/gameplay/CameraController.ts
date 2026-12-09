import * as THREE from 'three';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import { updateWallCutawayUniforms } from '../engine/TSLOcclusion';

export type CameraModeId = 'tps' | 'fps' | 'elevated' | 'ortho';

export const CAMERA_MODE_META: Record<CameraModeId, { label: string; spec: string }> = {
  tps: { label: 'TPP · THIRD-PERSON', spec: '62° FOV · Over-the-Shoulder' },
  fps: { label: 'FPP · FIRST-PERSON', spec: '75° FOV · Tactical Red-Dot ADS' },
  elevated: { label: '3D ELEVATED TELEPHOTO', spec: '30° FOV · 45° Pitch · 1.73×' },
  ortho: { label: 'TRUE ORTHO ISOMETRIC', spec: 'Parallel Frustum · 1.00×' }
};

/**
 * Competitive TPS / FPP Camera Controller (with optional Elevated/Ortho in Settings):
 * 1. Over-the-Shoulder Third-Person (Default: 62° FOV, crisp CODM/Free Fire shoulder framing + BVH spring-arm)
 * 2. First-Person Tactical (75° FOV, hides player body, realistic weapon viewmodel + holographic ADS)
 * 3. Optional 3D Elevated Telephoto & True Orthographic Isometric selectable in Pause Settings
 */
export class CameraController {
  public perspCamera: THREE.PerspectiveCamera;
  public orthoCamera: THREE.OrthographicCamera;
  public activeCamera: THREE.Camera;
  public mode: CameraModeId = 'tps';

  // Camera view angles (for TPS/FPS)
  public yaw = 0; // Radians; 0 looks along +Z, +PI/2 looks +X
  public pitch = -0.05;
  public recoilPitch = 0;
  public screenShake = 0;
  /** Survivor ADS speed multiplier (default 1.0; Marcus "Zero" = 1.45) */
  public adsSpeedMultiplier = 1.0;

  // FPS viewmodel mount attached directly to perspCamera
  public fpsViewmodelAnchor: THREE.Group;
  public fpsHipOffset = new THREE.Vector3(0.21, -0.2, -0.44);
  public fpsAdsOffset = new THREE.Vector3(0.0, -0.096, -0.26);

  private orthoHalfHeight = 9.2;
  private currentTpsDist = 3.4;
  private currentTpsShoulder = 0.66;
  private aspect = 16 / 9;

  // Dynamic tactical feel: subtle FOV punch & camera bank/roll on slide and heavy hit stagger
  private _fovPunch = 0;
  private _cameraRoll = 0;
  private _slideActive = false;
  private _slideTiltSign = 1;

  private readonly _desiredPos = new THREE.Vector3();
  private readonly _lookTarget = new THREE.Vector3();
  private readonly _pivot = new THREE.Vector3();
  private readonly _rayDir = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _smoothedPos = new THREE.Vector3(-76, 17, 17);

  constructor(aspect: number) {
    this.aspect = aspect;
    this.perspCamera = new THREE.PerspectiveCamera(62, aspect, 0.12, 380);
    this.orthoCamera = new THREE.OrthographicCamera(
      -this.orthoHalfHeight * aspect,
      this.orthoHalfHeight * aspect,
      this.orthoHalfHeight,
      -this.orthoHalfHeight,
      -80,
      240
    );
    this.activeCamera = this.perspCamera;

    // FPS weapon viewmodel anchor
    this.fpsViewmodelAnchor = new THREE.Group();
    this.fpsViewmodelAnchor.position.set(0.22, -0.22, -0.46);
    this.perspCamera.add(this.fpsViewmodelAnchor);
  }

  public setMode(next: CameraModeId): void {
    this.mode = next;
    if (next === 'ortho') {
      this.activeCamera = this.orthoCamera;
      this.updateOrthoFrustum();
    } else {
      this.activeCamera = this.perspCamera;
      if (next === 'elevated') this.perspCamera.fov = 30;
      else if (next === 'tps') this.perspCamera.fov = 62;
      else this.perspCamera.fov = 75;
      this.perspCamera.updateProjectionMatrix();
    }
    this.fpsViewmodelAnchor.visible = next === 'fps';
  }

  public cycleMode(): CameraModeId {
    // Competitive shooter toggle: instant TPP <-> FPP swap (just like COD Mobile / PUBG Mobile)
    const next: CameraModeId = this.mode === 'tps' ? 'fps' : 'tps';
    this.setMode(next);
    return next;
  }

  public onResize(width: number, height: number): void {
    this.aspect = Math.max(0.5, width / Math.max(1, height));
    this.perspCamera.aspect = this.aspect;
    this.perspCamera.updateProjectionMatrix();
    this.updateOrthoFrustum();
  }

  private updateOrthoFrustum(): void {
    const h = this.orthoHalfHeight;
    this.orthoCamera.left = -h * this.aspect;
    this.orthoCamera.right = h * this.aspect;
    this.orthoCamera.top = h;
    this.orthoCamera.bottom = -h;
    this.orthoCamera.updateProjectionMatrix();
  }

  public addRecoil(amount: number): void {
    this.recoilPitch = Math.min(0.24, this.recoilPitch + amount);
    this.screenShake = Math.min(0.25, this.screenShake + amount * 1.4);
  }

  public addShake(amount: number): void {
    this.screenShake = Math.min(0.42, this.screenShake + amount);
  }

  /**
   * Applies subtle tactical slide FOV boost & banking tilt.
   */
  public setSlideState(isSliding: boolean, tiltSign = 1): void {
    if (isSliding && !this._slideActive) {
      this._fovPunch = Math.max(this._fovPunch, 4.8);
      this._slideTiltSign = tiltSign >= 0 ? 1 : -1;
    }
    this._slideActive = isSliding;
  }

  /**
   * Punches subtle camera FOV jolt, dutch tilt, and recoil kick on Armored Brute / Specimen-0 heavy hit stagger!
   */
  public triggerStaggerKick(intensity: number, rollSign?: number): void {
    const k = THREE.MathUtils.clamp(intensity, 0.15, 1.5);
    const sign = rollSign !== undefined ? (rollSign >= 0 ? 1 : -1) : Math.random() > 0.5 ? 1 : -1;
    this._cameraRoll = THREE.MathUtils.clamp(this._cameraRoll + sign * 0.085 * k, -0.14, 0.14);
    this._fovPunch = THREE.MathUtils.clamp(this._fovPunch - 3.6 * k, -6.5, 8.0);
    this.recoilPitch = Math.min(0.24, this.recoilPitch + 0.045 * k);
    this.addShake(0.22 * k);
  }

  /**
   * Adds a smooth temporary FOV punch (degrees). Positive widens, negative narrows.
   */
  public addFovPunch(deltaDeg: number): void {
    this._fovPunch = THREE.MathUtils.clamp(this._fovPunch + deltaDeg, -6.5, 8.5);
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    playerYaw: number,
    isAds: boolean,
    adsFovMult: number,
    crouching: boolean,
    physics: PhysicsWorld,
    moveSpeedRatio: number,
    timeSec: number,
    adsSpeedMultOverride?: number
  ): void {
    const effAdsSpeed = Math.max(0.5, adsSpeedMultOverride ?? this.adsSpeedMultiplier);

    this.recoilPitch = THREE.MathUtils.lerp(this.recoilPitch, 0, Math.min(1, dt * 11));
    this.screenShake = Math.max(0, this.screenShake - dt * 1.4);

    // Smoothly maintain subtle slide FOV widening & roll tilt, otherwise spring cleanly back to 0
    const targetFovPunch = this._slideActive && !isAds ? 5.2 : 0;
    const targetRoll = this._slideActive ? this._slideTiltSign * 0.052 : 0;
    this._fovPunch = THREE.MathUtils.lerp(this._fovPunch, targetFovPunch, Math.min(1, dt * 8.5));
    this._cameraRoll = THREE.MathUtils.lerp(this._cameraRoll, targetRoll, Math.min(1, dt * 9.5));

    const shakeX = this.screenShake > 0.001 ? (Math.random() - 0.5) * this.screenShake * 0.25 : 0;
    const shakeY = this.screenShake > 0.001 ? (Math.random() - 0.5) * this.screenShake * 0.25 : 0;

    const eyeH = this._slideActive ? 0.94 : crouching ? 1.12 : 1.66;

    if (this.mode === 'elevated') {
      // 30° FOV telephoto, 45° pitch, 24m distance
      const targetFov = (isAds ? 26 : 30) + this._fovPunch * 0.25;
      if (Math.abs(this.perspCamera.fov - targetFov) > 0.05) {
        this.perspCamera.fov = THREE.MathUtils.lerp(this.perspCamera.fov, targetFov, Math.min(1, dt * 10 * effAdsSpeed));
        this.perspCamera.updateProjectionMatrix();
      }
      const leadDist = isAds ? 3.4 : 1.8;
      const leadX = Math.sin(playerYaw) * leadDist;
      const leadZ = Math.cos(playerYaw) * leadDist;

      this._desiredPos.set(
        playerPos.x + leadX - 12.0 + shakeX,
        playerPos.y + 16.97 + shakeY,
        playerPos.z + leadZ + 12.0
      );
      this._smoothedPos.lerp(this._desiredPos, Math.min(1, dt * 8.5));
      this.perspCamera.position.copy(this._smoothedPos);
      this._lookTarget.set(playerPos.x + leadX, playerPos.y + 0.9, playerPos.z + leadZ);
      this.perspCamera.lookAt(this._lookTarget);

      updateWallCutawayUniforms(playerPos, this.perspCamera.position, true);
    } else if (this.mode === 'ortho') {
      // True Orthographic Isometric
      const targetH = isAds ? 7.8 : 9.4;
      if (Math.abs(this.orthoHalfHeight - targetH) > 0.02) {
        this.orthoHalfHeight = THREE.MathUtils.lerp(this.orthoHalfHeight, targetH, Math.min(1, dt * 10 * effAdsSpeed));
        this.updateOrthoFrustum();
      }
      const leadX = Math.sin(playerYaw) * (isAds ? 2.6 : 1.4);
      const leadZ = Math.cos(playerYaw) * (isAds ? 2.6 : 1.4);
      const isoDist = 36;
      const isoElev = isoDist * Math.tan((35.26 * Math.PI) / 180);

      this._desiredPos.set(
        playerPos.x + leadX - isoDist * 0.707 + shakeX,
        playerPos.y + isoElev + shakeY,
        playerPos.z + leadZ + isoDist * 0.707
      );
      this._smoothedPos.lerp(this._desiredPos, Math.min(1, dt * 9.0));
      this.orthoCamera.position.copy(this._smoothedPos);
      this._lookTarget.set(playerPos.x + leadX, playerPos.y + 0.9, playerPos.z + leadZ);
      this.orthoCamera.lookAt(this._lookTarget);

      updateWallCutawayUniforms(playerPos, this.orthoCamera.position, true);
    } else if (this.mode === 'tps') {
      // Competitive Over-the-Shoulder TPP (COD Mobile / Free Fire framing, center reticle unobstructed)
      const baseFov = isAds ? Math.max(40, 62 * adsFovMult) : 62;
      const targetFov = THREE.MathUtils.clamp(baseFov + this._fovPunch, 34, 76);
      if (Math.abs(this.perspCamera.fov - targetFov) > 0.05) {
        this.perspCamera.fov = THREE.MathUtils.lerp(this.perspCamera.fov, targetFov, Math.min(1, dt * 14 * effAdsSpeed));
        this.perspCamera.updateProjectionMatrix();
      }

      const effPitch = THREE.MathUtils.clamp(this.pitch + this.recoilPitch, -0.78, 0.88);
      this._fwd.set(
        Math.sin(this.yaw) * Math.cos(effPitch),
        Math.sin(effPitch),
        Math.cos(this.yaw) * Math.cos(effPitch)
      );
      // Camera right vector (facing +Z when yaw=0 -> right is -X so character sits cleanly in lower-left)
      this._right.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));

      const desiredShoulder = isAds ? 0.6 : 0.66;
      this.currentTpsShoulder = THREE.MathUtils.lerp(
        this.currentTpsShoulder,
        desiredShoulder,
        Math.min(1, dt * 12 * effAdsSpeed)
      );
      const targetDist = isAds ? 2.25 : 3.45;
      this._pivot.set(
        playerPos.x + this._right.x * this.currentTpsShoulder,
        playerPos.y + eyeH + 0.18,
        playerPos.z + this._right.z * this.currentTpsShoulder
      );

      this._rayDir.copy(this._fwd).multiplyScalar(-1).normalize();
      const wallDist = physics.raycastStatic(this._pivot, this._rayDir, targetDist);
      const safeDist = Math.max(0.55, wallDist - 0.42);
      if (safeDist < this.currentTpsDist) {
        this.currentTpsDist = safeDist;
      } else {
        this.currentTpsDist = THREE.MathUtils.lerp(
          this.currentTpsDist,
          safeDist,
          Math.min(1, dt * 12 * effAdsSpeed)
        );
      }

      this._desiredPos.copy(this._pivot).addScaledVector(this._rayDir, this.currentTpsDist);
      this._desiredPos.x += shakeX;
      this._desiredPos.y += shakeY;
      this.perspCamera.position.copy(this._desiredPos);

      // Look straight downrange from the shoulder pivot -> center reticle aligns cleanly with aim axis
      this._lookTarget.copy(this._pivot).addScaledVector(this._fwd, 45);
      this.perspCamera.lookAt(this._lookTarget);
      if (Math.abs(this._cameraRoll) > 0.0005) {
        this.perspCamera.rotation.z += this._cameraRoll * 0.7;
      }

      updateWallCutawayUniforms(playerPos, this.perspCamera.position, false);
    } else {
      // First-Person Tactical (75° FOV, holographic ADS zoom, realistic viewmodel bob & recoil)
      const baseFov = isAds ? Math.max(44, 75 * adsFovMult) : 75;
      const targetFov = THREE.MathUtils.clamp(baseFov + this._fovPunch, 38, 86);
      if (Math.abs(this.perspCamera.fov - targetFov) > 0.05) {
        this.perspCamera.fov = THREE.MathUtils.lerp(this.perspCamera.fov, targetFov, Math.min(1, dt * 14 * effAdsSpeed));
        this.perspCamera.updateProjectionMatrix();
      }

      const effPitch = THREE.MathUtils.clamp(this.pitch + this.recoilPitch, -1.25, 1.25);
      const bobY = Math.sin(timeSec * 10.5) * 0.032 * moveSpeedRatio * (isAds ? 0.25 : 1.0);
      const bobX = Math.cos(timeSec * 5.25) * 0.02 * moveSpeedRatio * (isAds ? 0.25 : 1.0);

      this.perspCamera.position.set(
        playerPos.x + shakeX * 0.3,
        playerPos.y + eyeH + bobY + shakeY * 0.3,
        playerPos.z
      );

      this._fwd.set(
        Math.sin(this.yaw) * Math.cos(effPitch),
        Math.sin(effPitch),
        Math.cos(this.yaw) * Math.cos(effPitch)
      );
      this._lookTarget.copy(this.perspCamera.position).addScaledVector(this._fwd, 30);
      this.perspCamera.lookAt(this._lookTarget);
      if (Math.abs(this._cameraRoll) > 0.0005) {
        this.perspCamera.rotation.z += this._cameraRoll;
      }

      // Smooth ADS weapon alignment scaled by survivor's adsSpeedMultiplier!
      const vmRate = Math.min(1, dt * 16 * effAdsSpeed);
      const vmX = THREE.MathUtils.lerp(
        this.fpsViewmodelAnchor.position.x,
        isAds ? this.fpsAdsOffset.x : this.fpsHipOffset.x + bobX,
        vmRate
      );
      const vmY = THREE.MathUtils.lerp(
        this.fpsViewmodelAnchor.position.y,
        isAds ? this.fpsAdsOffset.y : this.fpsHipOffset.y + bobY * 0.65,
        vmRate
      );
      const vmZ = THREE.MathUtils.lerp(
        this.fpsViewmodelAnchor.position.z,
        isAds ? this.fpsAdsOffset.z + this.recoilPitch * 0.16 : this.fpsHipOffset.z + this.recoilPitch * 0.38,
        vmRate
      );
      this.fpsViewmodelAnchor.position.set(vmX, vmY, vmZ);
      this.fpsViewmodelAnchor.rotation.set(this.recoilPitch * 0.35, Math.PI, this._cameraRoll * 0.45);

      updateWallCutawayUniforms(playerPos, this.perspCamera.position, false);
    }
  }

  /**
   * Computes camera-basis ground forward/right vectors for intuitive WASD/Left-Stick movement
   * across all 4 camera perspectives!
   */
  public getMovementBasis(outForward: THREE.Vector3, outRight: THREE.Vector3): void {
    this.activeCamera.getWorldDirection(outForward);
    outForward.y = 0;
    if (outForward.lengthSq() < 0.001) {
      outForward.set(1, 0, -1);
    }
    outForward.normalize();
    outRight.set(-outForward.z, 0, outForward.x);
  }
}
