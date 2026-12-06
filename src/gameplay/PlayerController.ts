import * as THREE from 'three';
import { getSurvivorById, type SurvivorId, type SurvivorProfile } from '../config/characters';
import { WEAPONS, type WeaponId, type WeaponSpec } from '../config/weapons';
import type { AssetLoader, RiggedActorInstance } from '../engine/AssetLoader';
import type { AudioManager } from '../engine/AudioManager';
import type { VFXPool } from '../engine/ObjectPool';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import type { UnifiedInput } from '../input/UnifiedInput';
import type { CameraController } from './CameraController';
import type { CombatActor, FactionMatrix } from './FactionMatrix';
import { buildDetailedFpsViewmodel, type FpsWeaponRig } from './ViewmodelBuilder';

export interface WeaponRuntimeState {
  id: WeaponId;
  mag: number;
  reserve: number;
}

export class PlayerController {
  public profile: SurvivorProfile;
  public position = new THREE.Vector3(-62, 0, 0);
  public forward = new THREE.Vector3(1, 0, 0);
  public yaw = Math.PI / 2; // Facing East (+X) down Sector 7 switchyard
  public hp = 110;
  public maxHp = 110;
  public armor = 40;
  public maxArmor = 40;
  public stamina = 130;
  public maxStamina = 130;
  public antigenMeter = 18; // Symbiosis Surge immunity meter (0..100)
  public alive = true;

  public flares = 3;
  public medkits = 2;
  public flashlightOn = false;
  public nvgActive = false;
  public tacticalPulseTimer = 0;
  public steadyBreathTimer = 0;
  public biochemSurgeTimer = 0;
  public perkCooldown = 0;

  public weapons: [WeaponRuntimeState, WeaponRuntimeState];
  public activeSlot: 0 | 1 = 0;
  public reloadTimer = 0;
  public fireCooldown = 0;
  public meleeCooldown = 0;
  public hitMarkerTimer = 0;
  public hitMarkerHeadshot = false;
  public damageFlash = 0;
  public bioScannerFlash = 0;

  public actor: CombatActor;
  public rigged: RiggedActorInstance | null = null;
  public flashlight: THREE.SpotLight;

  private scene: THREE.Scene;
  private assets: AssetLoader;
  private audio: AudioManager;
  private vfx: VFXPool;
  private factions: FactionMatrix;
  private cameraCtrl: CameraController;

  private activeWeaponWorldModel: THREE.Group | null = null;
  private activeWeaponFpsRig: FpsWeaponRig | null = null;
  private currentAnim = 'Idle';
  private verticalVel = 0;
  private grounded = true;
  private slideTimer = 0;
  private prevCrouch = false;
  private readonly _slideDir = new THREE.Vector3();

  // Competitive shooter center-crosshair feedback
  public aimingAtEnemy = false;
  public crosshairSpread = 0;
  public get isSliding(): boolean {
    return this.slideTimer > 0;
  }

  // Zero-allocation scratch vectors
  private readonly _moveFwd = new THREE.Vector3();
  private readonly _moveRight = new THREE.Vector3();
  private readonly _moveDir = new THREE.Vector3();
  private readonly _aimOrigin = new THREE.Vector3();
  private readonly _aimDir = new THREE.Vector3();
  private readonly _muzzlePos = new THREE.Vector3();
  private readonly _ejectPos = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3(0, 1, 0);
  private readonly _camRight = new THREE.Vector3();
  private readonly _hitPoint = new THREE.Vector3();
  private readonly _flareVel = new THREE.Vector3();
  private readonly _groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -1.15);
  private readonly _mouseRaycaster = new THREE.Raycaster();
  private readonly _mousePlaneHit = new THREE.Vector3();
  private readonly _mouseNdc = new THREE.Vector2();
  private readonly _toActor = new THREE.Vector3();

  public onStatusToast: ((msg: string) => void) | null = null;
  public onNvgToggle: ((enabled: boolean) => void) | null = null;

  constructor(
    scene: THREE.Scene,
    assets: AssetLoader,
    audio: AudioManager,
    vfx: VFXPool,
    factions: FactionMatrix,
    cameraCtrl: CameraController,
    survivorId: SurvivorId = 'marcus'
  ) {
    this.scene = scene;
    this.assets = assets;
    this.audio = audio;
    this.vfx = vfx;
    this.factions = factions;
    this.cameraCtrl = cameraCtrl;
    this.profile = getSurvivorById(survivorId);

    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];

    // Tactical weapon-mounted flashlight (castShadow = false to honor 1-shadow-light thermal rule)
    this.flashlight = new THREE.SpotLight(0xeef6ff, 12.0, 34, Math.PI * 0.22, 0.55, 1.4);
    this.flashlight.castShadow = false;
    this.scene.add(this.flashlight);
    this.scene.add(this.flashlight.target);

    this.actor = {
      id: 'player_immune',
      name: this.profile.callsign,
      faction: 'PLAYER_IMMUNE',
      position: this.position,
      forward: this.forward,
      hp: this.hp,
      maxHp: this.maxHp,
      alive: true,
      height: 1.78,
      radius: 0.42,
      takeDamage: (amount, attackerFaction, attackerName, hitPos) => {
        this.applyDamage(amount, attackerFaction, attackerName, hitPos);
      }
    };
    this.factions.registerActor(this.actor);
  }

  private createWeaponState(id: WeaponId): WeaponRuntimeState {
    const spec = WEAPONS[id];
    return { id, mag: spec.magSize, reserve: spec.maxReserve };
  }

  public get currentWeaponState(): WeaponRuntimeState {
    return this.weapons[this.activeSlot];
  }

  public get currentWeaponSpec(): WeaponSpec {
    return WEAPONS[this.weapons[this.activeSlot].id];
  }

  /**
   * Blueprint VRAM Guardrail: Loads only the selected survivor on demand and explicitly disposes
   * the previous survivor's geometries & cloned materials on swap!
   */
  public async loadSurvivor(survivorId: SurvivorId, spawnPos?: THREE.Vector3): Promise<void> {
    if (this.rigged) {
      this.scene.remove(this.rigged.root);
      this.assets.disposeObjectHierarchy(this.rigged.root);
      this.rigged = null;
    }

    this.profile = getSurvivorById(survivorId);
    this.maxHp = this.profile.maxHp;
    this.hp = this.maxHp;
    this.maxArmor = this.profile.maxArmor;
    this.armor = this.maxArmor;
    this.maxStamina = this.profile.staminaMax;
    this.stamina = this.maxStamina;
    this.flares = this.profile.startingFlares;
    this.medkits = this.profile.startingMedkits;
    this.antigenMeter = 18;
    this.alive = true;
    this.reloadTimer = 0;
    this.perkCooldown = 0;
    this.tacticalPulseTimer = 0;
    this.steadyBreathTimer = 0;
    this.biochemSurgeTimer = 0;
    this.nvgActive = false;

    this.weapons = [
      this.createWeaponState(this.profile.primaryWeapon),
      this.createWeaponState(this.profile.secondaryWeapon)
    ];
    this.activeSlot = 0;

    if (spawnPos) {
      this.position.copy(spawnPos);
    }

    this.actor.name = this.profile.callsign;
    this.actor.hp = this.hp;
    this.actor.maxHp = this.maxHp;
    this.actor.alive = true;

    const gltf = await this.assets.loadGLTF(this.profile.modelUrl);
    this.rigged = this.assets.instantiateRiggedActor(gltf, {
      tint: this.profile.visual.armorTint,
      scale: 1.0,
      roughness: 0.88,
      metalness: 0.08,
      castShadow: true
    });
    this.assets.decorateSurvivorKit(this.rigged, this.profile);
    this.rigged.root.position.copy(this.position);
    this.scene.add(this.rigged.root);

    this.equipWeaponMeshes(this.currentWeaponState.id);
    this.syncVisibilityForCamera(this.cameraCtrl.mode);
  }

  private equipWeaponMeshes(weaponId: WeaponId): void {
    if (this.activeWeaponWorldModel && this.activeWeaponWorldModel.parent) {
      this.activeWeaponWorldModel.parent.remove(this.activeWeaponWorldModel);
      this.assets.disposeObjectHierarchy(this.activeWeaponWorldModel);
    }
    if (this.activeWeaponFpsRig && this.activeWeaponFpsRig.root.parent) {
      this.activeWeaponFpsRig.root.parent.remove(this.activeWeaponFpsRig.root);
      this.assets.disposeObjectHierarchy(this.activeWeaponFpsRig.root);
    }

    this.activeWeaponWorldModel = this.assets.buildWeaponModel(weaponId);
    if (this.rigged?.weaponSocket) {
      this.rigged.weaponSocket.add(this.activeWeaponWorldModel);
    }

    this.activeWeaponFpsRig = buildDetailedFpsViewmodel(weaponId, this.profile.visual.armorTint);
    this.cameraCtrl.fpsHipOffset.copy(this.activeWeaponFpsRig.hipOffset);
    this.cameraCtrl.fpsAdsOffset.copy(this.activeWeaponFpsRig.adsOffset);
    this.cameraCtrl.fpsViewmodelAnchor.add(this.activeWeaponFpsRig.root);
  }

  public syncVisibilityForCamera(mode: CameraController['mode']): void {
    if (!this.rigged) return;
    // Hide third-person survivor body in FPS Tactical mode so head/collar never clips camera
    this.rigged.root.visible = mode !== 'fps';
  }

  public applyDamage(
    amount: number,
    attackerFaction: 'PLAYER_IMMUNE' | 'INFECTED' | 'PURGE_CORPS',
    attackerName: string,
    hitPos: THREE.Vector3,
    isAcid = false
  ): void {
    if (!this.alive) return;
    let dmg = amount;
    if (isAcid) {
      dmg *= 1 - this.profile.acidResist;
    }

    // Symbiosis Surge: infected hits spike Antigen Meter instead of turning player!
    if (attackerFaction === 'INFECTED') {
      this.antigenMeter = Math.min(100, this.antigenMeter + 12);
    }

    if (this.armor > 0 && !isAcid) {
      const absorbed = Math.min(this.armor, dmg * 0.55);
      this.armor -= absorbed;
      dmg -= absorbed;
    }

    this.hp = Math.max(0, this.hp - dmg);
    this.actor.hp = this.hp;
    this.damageFlash = 1.0;
    this.cameraCtrl.addShake(0.18);
    this.vfx.spawnBurst(hitPos, 0xcc1818, 6, 3.8, 0.8);

    if (this.hp <= 0) {
      this.alive = false;
      this.actor.alive = false;
      this.factions.reportKill(attackerName, attackerFaction, this.profile.callsign, 'PLAYER_IMMUNE');
    }
  }

  public grantSupplyPack(): void {
    const mult = this.profile.ammoYieldMult;
    for (const w of this.weapons) {
      const spec = WEAPONS[w.id];
      const add = Math.round(spec.magSize * 2 * mult);
      w.reserve = Math.min(spec.maxReserve, w.reserve + add);
    }
    this.flares = Math.min(5, this.flares + 1);
    this.medkits = Math.min(4, this.medkits + 1);
    this.armor = Math.min(this.maxArmor, this.armor + 25);
    this.audio.playPickup();
    this.onStatusToast?.('SUPPLY CACHE ACQUIRED — AMMO, ARMOR, FLARE + MEDKIT');
  }

  public update(
    dt: number,
    input: UnifiedInput,
    physics: PhysicsWorld,
    symbiosisEnabled: boolean,
    timeSec: number
  ): void {
    if (!this.alive) return;
    const st = input.state;

    // Decay transient feedback timers
    this.fireCooldown = Math.max(0, this.fireCooldown - dt);
    this.meleeCooldown = Math.max(0, this.meleeCooldown - dt);
    this.perkCooldown = Math.max(0, this.perkCooldown - dt);
    this.hitMarkerTimer = Math.max(0, this.hitMarkerTimer - dt);
    this.damageFlash = Math.max(0, this.damageFlash - dt * 2.4);
    this.bioScannerFlash = Math.max(0, this.bioScannerFlash - dt * 1.4);
    this.tacticalPulseTimer = Math.max(0, this.tacticalPulseTimer - dt);
    this.steadyBreathTimer = Math.max(0, this.steadyBreathTimer - dt);
    this.biochemSurgeTimer = Math.max(0, this.biochemSurgeTimer - dt);

    // Slow Antigen decay
    this.antigenMeter = Math.max(12, this.antigenMeter - dt * 0.65);

    // 1. Camera Cycling (V / R3)
    if (st.cameraCycleJustPressed) {
      const next = this.cameraCtrl.cycleMode();
      this.syncVisibilityForCamera(next);
      this.onStatusToast?.(`CAMERA: ${next.toUpperCase()}`);
    }

    // 2. Flashlight Toggle (T / D-Pad Up)
    if (st.flashlightJustPressed) {
      this.flashlightOn = !this.flashlightOn;
    }

    // 3. Medkit Heal (H / D-Pad Down)
    if (st.healJustPressed && this.medkits > 0 && this.hp < this.maxHp) {
      this.medkits--;
      const healAmt = Math.round(45 * this.profile.healSpeedMult);
      this.hp = Math.min(this.maxHp, this.hp + healAmt);
      this.actor.hp = this.hp;
      this.audio.playPickup();
      this.onStatusToast?.(`TRAUMA KIT APPLIED (+${healAmt} HP)`);
    }

    // 4. Weapon Swap (1/2/Scroll/Y)
    if (st.swapJustPressed) {
      this.activeSlot = this.activeSlot === 0 ? 1 : 0;
      this.reloadTimer = 0;
      this.equipWeaponMeshes(this.currentWeaponState.id);
      this.audio.playReload();
    }

    // 5. Aiming & Orientation (Fixed Center Crosshair in TPP/FPP + CODM/Free Fire Aim Assist)
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      const isAssistDevice = input.activeDevice !== 'kbm';
      const frictionMult = isAssistDevice && this.aimingAtEnemy ? 0.56 : 1.0;
      const sensMult = (st.ads ? 0.58 : 1.0) * frictionMult;
      this.cameraCtrl.yaw -= st.aimDeltaX * sensMult;
      this.cameraCtrl.pitch = THREE.MathUtils.clamp(
        this.cameraCtrl.pitch - st.aimDeltaY * sensMult,
        -1.08,
        1.08
      );

      // Subtle COD Mobile / Free Fire aim magnetism when shooting, ADSing, or tracking on Touch/Gamepad
      if (isAssistDevice && (st.firing || st.ads || Math.abs(st.aimDeltaX) > 0.0005 || Math.abs(st.aimDeltaY) > 0.0005)) {
        this.applyCompetitiveAimAssist(dt, physics, st.firing || st.ads);
      }
      this.yaw = this.cameraCtrl.yaw;
    } else {
      // 3D Elevated Telephoto & True Orthographic Isometric
      if (Math.hypot(st.aimStickX, st.aimStickY) > 0.12) {
        this.cameraCtrl.getMovementBasis(this._moveFwd, this._moveRight);
        const ax = this._moveRight.x * st.aimStickX - this._moveFwd.x * st.aimStickY;
        const az = this._moveRight.z * st.aimStickX - this._moveFwd.z * st.aimStickY;
        this.yaw = Math.atan2(ax, az);
        this.cameraCtrl.yaw = this.yaw;
      } else if (!input.pointerLocked && input.activeDevice === 'kbm') {
        this._mouseNdc.set(st.mouseNdcX, st.mouseNdcY);
        this._mouseRaycaster.setFromCamera(this._mouseNdc, this.cameraCtrl.activeCamera);
        if (this._mouseRaycaster.ray.intersectPlane(this._groundPlane, this._mousePlaneHit)) {
          const dx = this._mousePlaneHit.x - this.position.x;
          const dz = this._mousePlaneHit.z - this.position.z;
          if (dx * dx + dz * dz > 0.1) {
            this.yaw = Math.atan2(dx, dz);
            this.cameraCtrl.yaw = this.yaw;
          }
        }
      } else if (Math.abs(st.aimDeltaX) > 0.0001 && input.activeDevice === 'kbm') {
        this.yaw -= st.aimDeltaX;
        this.cameraCtrl.yaw = this.yaw;
      }
      this.cameraCtrl.pitch = -0.04;
    }

    // 6. Locomotion (WASD / Left Stick / Touch Stick) + Sprint + Crouch / Tactical Slide + Vault/Jump
    this.cameraCtrl.getMovementBasis(this._moveFwd, this._moveRight);
    this._moveDir.set(0, 0, 0);
    this._moveDir.addScaledVector(this._moveFwd, -st.moveY);
    this._moveDir.addScaledVector(this._moveRight, st.moveX);
    const moveMag = Math.min(1, this._moveDir.length());
    if (moveMag > 0.001) this._moveDir.divideScalar(moveMag);

    // On touch twin-stick (Elevated/Iso), gently face movement direction when walking without right-thumb aim
    if (
      (this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho') &&
      input.activeDevice === 'touch' &&
      Math.hypot(st.aimStickX, st.aimStickY) <= 0.12 &&
      !st.firing &&
      !st.ads &&
      moveMag > 0.16
    ) {
      const desiredYaw = Math.atan2(this._moveDir.x, this._moveDir.z);
      let diff = desiredYaw - this.yaw;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      this.yaw += diff * Math.min(1, dt * 10);
      this.cameraCtrl.yaw = this.yaw;
    }

    this.forward.set(Math.sin(this.yaw), 0, Math.cos(this.yaw)).normalize();

    // CODM Tactical Slide: tapping Crouch while sprinting triggers a low-profile burst slide!
    const crouchJustEngaged = st.crouch && !this.prevCrouch;
    this.prevCrouch = st.crouch;
    const wantsSprint = st.sprint && moveMag > 0.25 && !st.ads && !st.crouch && this.stamina > 6 && this.slideTimer <= 0;

    if (crouchJustEngaged && st.sprint && moveMag > 0.35 && this.grounded && this.slideTimer <= 0 && this.stamina >= 12) {
      this.slideTimer = 0.52;
      this._slideDir.copy(this._moveDir);
      this.stamina = Math.max(0, this.stamina - 14);
    }

    if (this.slideTimer > 0) {
      this.slideTimer = Math.max(0, this.slideTimer - dt);
      if (st.jumpJustPressed) {
        // Slide-cancel jump (classic CODM movement tech!)
        this.slideTimer = 0;
      }
    }

    if (wantsSprint) {
      this.stamina = Math.max(0, this.stamina - 22 * dt);
    } else if (this.slideTimer <= 0) {
      this.stamina = Math.min(this.maxStamina, this.stamina + 18 * dt);
    }

    let speed = this.profile.moveSpeed;
    if (this.slideTimer > 0) speed *= this.profile.sprintMult * 1.18;
    else if (wantsSprint) speed *= this.profile.sprintMult;
    else if (st.crouch) speed *= 0.56;
    else if (st.ads) speed *= 0.68;

    // Jump / Vault waist-high cover
    if (st.jumpJustPressed && this.grounded) {
      this.verticalVel = 6.2;
      this.grounded = false;
    }
    if (!this.grounded) {
      this.verticalVel -= 18.0 * dt;
      this.position.y += this.verticalVel * dt;
      if (this.position.y <= 0) {
        this.position.y = 0;
        this.verticalVel = 0;
        this.grounded = true;
      }
    }

    const canVault = !this.grounded || this.position.y > 0.35;
    const moveVecX = this.slideTimer > 0 ? this._slideDir.x * speed : this._moveDir.x * speed * moveMag;
    const moveVecZ = this.slideTimer > 0 ? this._slideDir.z * speed : this._moveDir.z * speed * moveMag;
    physics.resolveCircleMovement(
      this.position,
      moveVecX * dt,
      moveVecZ * dt,
      0.42,
      canVault
    );
    physics.syncPlayerBody(this.position);

    // Dynamic competitive crosshair bloom (tightens on ADS/crouch, expands on sprint/recoil)
    const targetSpread = st.ads
      ? 0.15
      : (moveMag * (wantsSprint ? 0.85 : 0.45) + this.cameraCtrl.recoilPitch * 5.2 + (st.crouch ? -0.15 : 0));
    this.crosshairSpread = THREE.MathUtils.lerp(
      this.crosshairSpread,
      THREE.MathUtils.clamp(targetSpread, 0, 1.35),
      Math.min(1, dt * 14)
    );

    // Footstep acoustic emission when sprinting (suppressed during Leo's Steady Breath)
    if (wantsSprint && this.steadyBreathTimer <= 0 && Math.random() < dt * 2.4) {
      this.factions.emitSound(this.position, 14 * this.profile.noiseMult, 0.45, 'PLAYER_IMMUNE');
    }

    // 7. Acid Pool Hazard Check (Elena resists 50%)
    for (let i = 0; i < this.vfx.acidPools.length; i++) {
      const p = this.vfx.acidPools[i];
      if (!p.active) continue;
      const dx = this.position.x - p.pos.x;
      const dz = this.position.z - p.pos.z;
      if (dx * dx + dz * dz < p.radius * p.radius) {
        this.applyDamage(18 * dt, 'INFECTED', 'Bio-Spitter Acid', this.position, true);
      }
    }

    // 8. Reload Logic (Symbiosis Surge >= 60% grants +20% reload speed!)
    const wState = this.currentWeaponState;
    const wSpec = this.currentWeaponSpec;
    if (this.reloadTimer > 0) {
      let reloadRate = 1.0;
      if (symbiosisEnabled && this.antigenMeter >= 60) reloadRate *= 1.2;
      if (this.biochemSurgeTimer > 0) reloadRate *= 1.45;
      this.reloadTimer -= dt * reloadRate;
      if (this.reloadTimer <= 0) {
        const needed = wSpec.magSize - wState.mag;
        const load = Math.min(needed, wState.reserve);
        wState.mag += load;
        wState.reserve -= load;
        this.reloadTimer = 0;
      }
    } else if (st.reloadJustPressed && wState.mag < wSpec.magSize && wState.reserve > 0) {
      this.reloadTimer = wSpec.reloadTime;
      this.audio.playReload();
    }

    // 9. Center-Crosshair Target Detection & Aim Friction Probe
    this.aimingAtEnemy = this.checkAimOverEnemy(physics);
    input.adsFrictionActive = this.aimingAtEnemy;

    // 10. Firing Weapon (LMB / RT > 0.25 / Touch Fire)
    const triggerPulled = wSpec.automatic ? st.firing : st.fireJustPressed;
    if (triggerPulled && this.fireCooldown <= 0 && this.reloadTimer <= 0) {
      if (wState.mag > 0) {
        this.fireWeapon(wState, wSpec, st.ads, physics, input);
      } else if (wState.reserve > 0) {
        this.reloadTimer = wSpec.reloadTime;
        this.audio.playReload();
      }
    }

    // 11. Distraction Flare Throw (G / LB / Touch Flare)
    if (st.flareJustPressed && this.flares > 0) {
      this.flares--;
      this._muzzlePos.set(this.position.x, this.position.y + 1.45, this.position.z);
      this._flareVel.copy(this.forward).multiplyScalar(15.5);
      this._flareVel.y = 6.2;
      this.vfx.spawnFlare(this._muzzlePos, this._flareVel, false, true);
      this.audio.playFlareToss();
      this.onStatusToast?.('DISTRACTION FLARE THROWN (28m ACOUSTIC LURE)');
    }

    // 12. Melee Shove / Combat Knife (F / RB)
    if (st.meleeJustPressed && this.meleeCooldown <= 0) {
      this.performMelee(input);
    }

    // 13. Survivor Active Perk (Q / D-Pad Left / Touch Perk)
    if (st.perkJustPressed && this.perkCooldown <= 0) {
      this.activateSurvivorPerk(input);
    }

    // 14. Update Rigged Survivor Animation, Procedural TPP Shoulder-Aim & Flashlight
    if (this.rigged) {
      this.rigged.root.position.copy(this.position);
      this.rigged.root.rotation.y = this.yaw;

      const targetAnim = moveMag < 0.12 && this.slideTimer <= 0 ? 'Idle' : wantsSprint || this.slideTimer > 0 ? 'Run' : 'Walk';
      if (targetAnim !== this.currentAnim && this.rigged.actions[targetAnim]) {
        this.rigged.actions[this.currentAnim]?.fadeOut(0.16);
        this.rigged.actions[targetAnim].reset().fadeIn(0.16).play();
        this.currentAnim = targetAnim;
      }
      this.rigged.mixer.update(dt * (st.crouch || this.slideTimer > 0 ? 0.72 : 1.0));
      // Raise rifle cleanly to tactical shoulder-aim stance in TPP so gun points at target instead of the floor!
      this.assets.applyTacticalAimPose(
        this.rigged,
        this.cameraCtrl.pitch,
        this.cameraCtrl.recoilPitch,
        st.crouch || this.slideTimer > 0
      );
    }

    // Update detailed First-Person Viewmodel (recoil kick, reload mag tilt, muzzle flash star, sway)
    if (this.activeWeaponFpsRig) {
      const reloadRatio = this.reloadTimer > 0 ? THREE.MathUtils.clamp(this.reloadTimer / wSpec.reloadTime, 0, 1) : 0;
      this.activeWeaponFpsRig.update(
        dt,
        this.cameraCtrl.recoilPitch,
        reloadRatio,
        st.ads,
        moveMag,
        timeSec
      );
    }

    // Update weapon-mounted flashlight
    this.flashlight.visible = this.flashlightOn;
    if (this.flashlightOn) {
      this.flashlight.position.set(this.position.x, this.position.y + 1.48, this.position.z);
      this.flashlight.target.position.set(
        this.position.x + this.forward.x * 16,
        this.position.y + 1.0 + Math.sin(this.cameraCtrl.pitch) * 10,
        this.position.z + this.forward.z * 16
      );
      this.flashlight.target.updateMatrixWorld();
    }

    // 15. Update Active Camera
    this.cameraCtrl.update(
      dt,
      this.position,
      this.yaw,
      st.ads,
      wSpec.adsFovMult,
      st.crouch || this.slideTimer > 0,
      physics,
      moveMag,
      timeSec
    );
  }

  /**
   * Subtle COD Mobile / Free Fire Aim Assist: gently magnetizes the fixed center crosshair
   * onto visible enemies within a tight ~7° cone when aiming/shooting on Touch or Gamepad.
   */
  private applyCompetitiveAimAssist(dt: number, physics: PhysicsWorld, strongPull: boolean): void {
    this.cameraCtrl.perspCamera.getWorldPosition(this._aimOrigin);
    this.cameraCtrl.perspCamera.getWorldDirection(this._aimDir);

    const maxAngleCos = strongPull ? 0.991 : 0.994; // ~7.7° strong / ~6.3° passive tracking
    let bestDot = maxAngleCos;
    let bestTarget: CombatActor | null = null;
    let bestDist = 52;

    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;

      const tx = a.position.x;
      const ty = a.position.y + a.height * 0.66;
      const tz = a.position.z;
      this._toActor.set(tx - this._aimOrigin.x, ty - this._aimOrigin.y, tz - this._aimOrigin.z);
      const dist = this._toActor.length();
      if (dist < 1.6 || dist > 52) continue;
      this._toActor.divideScalar(dist);

      const dot = this._toActor.dot(this._aimDir);
      if (dot > bestDot) {
        // Verify clear line of sight (no pulling through brick walls or railcars!)
        const wallDist = physics.raycastStatic(this._aimOrigin, this._toActor, dist);
        if (wallDist >= dist - 0.5) {
          bestDot = dot;
          bestTarget = a;
          bestDist = dist;
        }
      }
    }

    if (!bestTarget) return;
    const dx = bestTarget.position.x - this._aimOrigin.x;
    const dy = bestTarget.position.y + bestTarget.height * 0.66 - this._aimOrigin.y;
    const dz = bestTarget.position.z - this._aimOrigin.z;
    const horiz = Math.max(0.001, Math.hypot(dx, dz));
    const desiredYaw = Math.atan2(dx, dz);
    const desiredPitch = Math.atan2(dy, horiz);

    let yawDiff = desiredYaw - this.cameraCtrl.yaw;
    while (yawDiff > Math.PI) yawDiff -= Math.PI * 2;
    while (yawDiff < -Math.PI) yawDiff += Math.PI * 2;
    const pitchDiff = desiredPitch - this.cameraCtrl.pitch;

    const strength = (strongPull ? 9.5 : 4.2) * (bestDist < 12 ? 1.15 : 1.0);
    const step = Math.min(1, dt * strength);
    this.cameraCtrl.yaw += yawDiff * step;
    this.cameraCtrl.pitch = THREE.MathUtils.clamp(this.cameraCtrl.pitch + pitchDiff * step, -1.08, 1.08);
  }

  private checkAimOverEnemy(physics: PhysicsWorld): boolean {
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      this.cameraCtrl.perspCamera.getWorldPosition(this._aimOrigin);
      this.cameraCtrl.perspCamera.getWorldDirection(this._aimDir);
      const minProj = this.cameraCtrl.mode === 'tps' ? 2.0 : 0.4;
      const wallDist = physics.raycastStatic(this._aimOrigin, this._aimDir, 55);

      for (let i = 0; i < this.factions.actors.length; i++) {
        const a = this.factions.actors[i];
        if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
        const cx = a.position.x;
        const cy = a.position.y + a.height * 0.55;
        const cz = a.position.z;
        const ox = cx - this._aimOrigin.x;
        const oy = cy - this._aimOrigin.y;
        const oz = cz - this._aimOrigin.z;
        const proj = ox * this._aimDir.x + oy * this._aimDir.y + oz * this._aimDir.z;
        if (proj < minProj || proj > wallDist + 0.35 || proj > 55) continue;

        const px = this._aimOrigin.x + this._aimDir.x * proj;
        const py = this._aimOrigin.y + this._aimDir.y * proj;
        const pz = this._aimOrigin.z + this._aimDir.z * proj;
        const horizDist = Math.hypot(px - cx, pz - cz);
        if (horizDist <= a.radius + 0.42 && py >= a.position.y - 0.15 && py <= a.position.y + a.height + 0.4) {
          return true;
        }
      }
      return false;
    }

    this._aimOrigin.set(this.position.x, this.position.y + 1.45, this.position.z);
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      this._toActor.subVectors(a.position, this.position);
      const dist = this._toActor.length();
      if (dist > 45 || dist < 0.5) continue;
      this._toActor.divideScalar(dist);
      if (this._toActor.dot(this.forward) > 0.965) return true;
    }
    return false;
  }

  private fireWeapon(
    wState: WeaponRuntimeState,
    wSpec: WeaponSpec,
    isAds: boolean,
    physics: PhysicsWorld,
    input: UnifiedInput
  ): void {
    wState.mag--;
    this.fireCooldown = 60 / wSpec.fireRateRpm;

    // Emit realistic weapon acoustic signature (Bow 6m, Suppressed Pistol 10m, Rifle 55m, Shotgun 62m)
    this.factions.emitSound(
      this.position,
      wSpec.noiseRadius * this.profile.noiseMult,
      wSpec.suppressed ? 0.4 : 1.0,
      'PLAYER_IMMUNE'
    );
    this.audio.playWeaponFire(wSpec.id, 1.0);
    this.cameraCtrl.addRecoil(wSpec.recoilKick * (this.profile.id === 'marcus' ? 0.78 : 1.0));
    input.triggerRumble(wSpec.category === 'shotgun' ? 115 : 55, 0.2, wSpec.category === 'shotgun' ? 0.65 : 0.35);

    // Compute ray origin & exact fixed center-screen aim direction
    if (this.cameraCtrl.mode === 'fps' || this.cameraCtrl.mode === 'tps') {
      this.cameraCtrl.perspCamera.getWorldPosition(this._aimOrigin);
      this.cameraCtrl.perspCamera.getWorldDirection(this._aimDir);
      if (this.cameraCtrl.mode === 'tps') {
        const toPlayer =
          (this.position.x - this._aimOrigin.x) * this._aimDir.x +
          (this.position.z - this._aimOrigin.z) * this._aimDir.z;
        const advance = Math.max(0, toPlayer - 0.15);
        this._aimOrigin.addScaledVector(this._aimDir, advance);
      }
    } else {
      this._aimOrigin.set(this.position.x, this.position.y + 1.38, this.position.z);
      this._aimDir.copy(this.forward);
    }

    // Exact visual tracer muzzle & brass shell ejection coordinates
    if (this.cameraCtrl.mode === 'fps' && this.activeWeaponFpsRig) {
      this.activeWeaponFpsRig.triggerFlash(1.0);
      this.activeWeaponFpsRig.muzzle.getWorldPosition(this._muzzlePos);
      if (wSpec.id !== 'compound_bow') {
        this.activeWeaponFpsRig.ejectionPort.getWorldPosition(this._ejectPos);
        this._camRight.crossVectors(this._aimDir, this._camUp).normalize();
        this.vfx.spawnShellCasing(this._ejectPos, this._camRight, this._camUp);
      }
    } else {
      const worldMuzzle = this.activeWeaponWorldModel?.getObjectByName('muzzle');
      if (worldMuzzle) {
        worldMuzzle.getWorldPosition(this._muzzlePos);
      } else {
        this._muzzlePos.set(
          this.position.x + this.forward.x * 0.78,
          this.position.y + 1.42,
          this.position.z + this.forward.z * 0.78
        );
      }
      if (wSpec.id !== 'compound_bow') {
        this._camRight.set(-Math.cos(this.yaw), 0, Math.sin(this.yaw));
        this.vfx.spawnShellCasing(this._muzzlePos, this._camRight, this._camUp);
      }
    }

    const baseSpread = (isAds ? wSpec.adsSpreadRad : wSpec.spreadRad) * (this.steadyBreathTimer > 0 ? 0.25 : 1.0);
    let anyHit = false;
    let anyHeadshot = false;

    for (let p = 0; p < wSpec.pellets; p++) {
      const dir = this._aimDir.clone();
      dir.x += (Math.random() - 0.5) * baseSpread * 2;
      dir.y += (Math.random() - 0.5) * baseSpread * (this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho' ? 0.35 : 2.0);
      dir.z += (Math.random() - 0.5) * baseSpread * 2;
      dir.normalize();

      // 1. BVH static environment hit test
      const wallDist = physics.raycastStatic(this._aimOrigin, dir, wSpec.range, this._hitPoint);
      let bestDist = wallDist;
      let hitActor: CombatActor | null = null;
      let isHeadshot = false;
      let blockedByShield = false;

      // 2. Test all hostile actors along the ray (cylindrical capsule + head sphere)
      for (let i = 0; i < this.factions.actors.length; i++) {
        const a = this.factions.actors[i];
        if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;

        const cx = a.position.x;
        const cy = a.position.y + a.height * 0.55;
        const cz = a.position.z;
        const ox = cx - this._aimOrigin.x;
        const oy = cy - this._aimOrigin.y;
        const oz = cz - this._aimOrigin.z;
        const proj = ox * dir.x + oy * dir.y + oz * dir.z;
        if (proj < 0.2 || proj > bestDist) continue;

        const px = this._aimOrigin.x + dir.x * proj;
        const py = this._aimOrigin.y + dir.y * proj;
        const pz = this._aimOrigin.z + dir.z * proj;

        const horizDist = Math.hypot(px - cx, pz - cz);
        const hitRadius = a.radius + (this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho' ? 0.42 : 0.28);
        const withinY = py >= a.position.y - 0.15 && py <= a.position.y + a.height + 0.35;

        if (horizDist <= hitRadius && withinY) {
          bestDist = proj;
          hitActor = a;
          const elevatedPrecision =
            (this.cameraCtrl.mode === 'elevated' || this.cameraCtrl.mode === 'ortho') &&
            isAds &&
            horizDist < a.radius * 0.58;
          isHeadshot = py >= a.position.y + a.height * 0.74 || elevatedPrecision;

          if (a.hasFrontalShield) {
            const incomingDot = -(dir.x * a.forward.x + dir.z * a.forward.z);
            blockedByShield = incomingDot > 0.45 && !isHeadshot && wSpec.category !== 'shotgun';
          } else {
            blockedByShield = false;
          }
        }
      }

      const endPoint = this._aimOrigin.clone().addScaledVector(dir, bestDist);
      const showWorldFlash = p === 0 && wSpec.muzzleFlash && this.cameraCtrl.mode !== 'fps';
      this.vfx.spawnTracer(this._muzzlePos, endPoint, wSpec.tracerColor, showWorldFlash);
      if (p === 0 && wSpec.muzzleFlash && this.cameraCtrl.mode === 'fps') {
        this.vfx.muzzleLight.position.copy(this._muzzlePos);
        this.vfx.muzzleLight.color.setHex(0xffbc58);
        this.vfx.muzzleLight.intensity = 8.5;
      }

      if (hitActor) {
        if (blockedByShield) {
          this.vfx.spawnBurst(endPoint, 0xffd266, 7, 6.2, 0.7);
          hitActor.takeDamage(wSpec.damage * 0.12, 'PLAYER_IMMUNE', this.profile.callsign, endPoint, false, wSpec.staggerPower * 0.3);
        } else {
          let dmg = wSpec.damage;
          if (isHeadshot) {
            dmg *= wSpec.headshotMult + this.profile.headshotBonus + (this.steadyBreathTimer > 0 ? 0.35 : 0);
          }
          hitActor.takeDamage(dmg, 'PLAYER_IMMUNE', this.profile.callsign, endPoint, isHeadshot, wSpec.staggerPower);
          anyHit = true;
          if (isHeadshot) anyHeadshot = true;
        }
      } else if (wallDist < wSpec.range) {
        this.vfx.spawnBurst(endPoint, 0xffc864, 5, 5.2, 0.65);
        if (p < 2) this.vfx.spawnImpactDecal(endPoint, dir);
      }
    }

    if (anyHit) {
      this.hitMarkerTimer = 0.18;
      this.hitMarkerHeadshot = anyHeadshot;
      this.audio.playHitMarker(anyHeadshot);
    }

    // Auto-reload on bow after shot
    if (wSpec.id === 'compound_bow' && wState.mag === 0 && wState.reserve > 0) {
      this.reloadTimer = wSpec.reloadTime;
    }
  }

  private performMelee(input: UnifiedInput): void {
    this.meleeCooldown = 0.75;
    this.audio.playHitMarker(false);
    input.triggerRumble(90, 0.35, 0.55);

    let hitAny = false;
    for (let i = 0; i < this.factions.actors.length; i++) {
      const a = this.factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const dx = a.position.x - this.position.x;
      const dz = a.position.z - this.position.z;
      const dist = Math.hypot(dx, dz);
      if (dist <= 2.65) {
        const dot = (dx * this.forward.x + dz * this.forward.z) / Math.max(0.01, dist);
        if (dot > 0.25) {
          a.takeDamage(55, 'PLAYER_IMMUNE', this.profile.callsign, a.position, false, 1.4);
          hitAny = true;
        }
      }
    }
    if (hitAny) {
      this.hitMarkerTimer = 0.18;
      this.hitMarkerHeadshot = false;
    }
  }

  private activateSurvivorPerk(input: UnifiedInput): void {
    this.perkCooldown = this.profile.activeCooldown;
    input.triggerRumble(110, 0.4, 0.4);

    switch (this.profile.activeId) {
      case 'tactical_pulse':
        this.tacticalPulseTimer = 8.5;
        this.audio.playPickup();
        this.onStatusToast?.('TACTICAL PULSE — ALL PURGE PATROLS & SPECIALS PINGED (8s)');
        break;
      case 'cbrn_visor_trap':
        this.nvgActive = !this.nvgActive;
        this.onNvgToggle?.(this.nvgActive);
        // Drop a proximity wire trap at feet that lures & blasts nearby rushers
        this.vfx.spawnFlare(
          new THREE.Vector3(this.position.x, 0.15, this.position.z),
          new THREE.Vector3(this.forward.x * 5, 2.2, this.forward.z * 5),
          true,
          true
        );
        this.audio.playFlareToss();
        this.onStatusToast?.(`CBRN VISOR ${this.nvgActive ? 'ON' : 'OFF'} + PROXIMITY TRAP DEPLOYED`);
        break;
      case 'steady_breath':
        this.steadyBreathTimer = 6.5;
        this.audio.playPickup();
        this.onStatusToast?.('STEADY BREATH — SILENT SPRINT & +35% HEADSHOT FOCUS');
        break;
      case 'biochem_surge':
        this.biochemSurgeTimer = 7.0;
        this.hp = Math.min(this.maxHp, this.hp + 35);
        this.actor.hp = this.hp;
        this.vfx.spawnBurst(this.position, 0x2ec4b6, 16, 4.5, 1.4);
        this.audio.playPickup();
        this.onStatusToast?.('BIO-CHEM SURGE — +35 HP & RAPID RELOAD');
        break;
      case 'shrapnel_lure':
        this._muzzlePos.set(this.position.x, this.position.y + 1.4, this.position.z);
        this._flareVel.copy(this.forward).multiplyScalar(14.0);
        this._flareVel.y = 5.8;
        this.vfx.spawnFlare(this._muzzlePos, this._flareVel, true, true);
        this.audio.playFlareToss();
        this.onStatusToast?.('NOISE-MAKER SHRAPNEL LURE DEPLOYED — 3s DETONATION');
        break;
    }
  }
}
