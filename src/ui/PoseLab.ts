import * as THREE from 'three';
import type { SurvivorId } from '../config/characters';
import type { AssetLoader, RiggedActorInstance, TacticalLocomotionPose } from '../engine/AssetLoader';

export type PoseLabPoseId =
  | 'idle'
  | 'walk'
  | 'sprint'
  | 'backpedal'
  | 'strafe_l'
  | 'strafe_r'
  | 'crouch'
  | 'crouch_walk'
  | 'slide'
  | 'roll'
  | 'prone'
  | 'prone_crawl'
  | 'jump'
  | 'vault'
  | 'ads'
  | 'fire'
  | 'reload'
  | 'stow'
  | 'stow_sprint'
  | 'heal'
  | 'melee';

export type PoseLabAngleId =
  | 'front'
  | 'three_quarter'
  | 'side_r'
  | 'side_l'
  | 'back'
  | 'feet'
  | 'hands'
  | 'face'
  | 'chest'
  | 'gear';

interface PoseDef {
  id: PoseLabPoseId;
  label: string;
  speed: number;
  crouched: boolean;
  sprinting: boolean;
  backpedaling: boolean;
  reloading?: boolean;
  ads?: boolean;
  isVaulting?: boolean;
  loopSec: number;
}

const POSE_DEFS: readonly PoseDef[] = [
  { id: 'idle', label: 'IDLE', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 2.0 },
  { id: 'walk', label: 'WALK', speed: 3.1, crouched: false, sprinting: false, backpedaling: false, loopSec: 1.0 },
  { id: 'sprint', label: 'SPRINT', speed: 6.2, crouched: false, sprinting: true, backpedaling: false, loopSec: 0.72 },
  { id: 'backpedal', label: 'BACK', speed: 2.8, crouched: false, sprinting: false, backpedaling: true, loopSec: 1.0 },
  { id: 'strafe_l', label: 'STRAFE L', speed: 3.4, crouched: false, sprinting: false, backpedaling: false, loopSec: 1.0 },
  { id: 'strafe_r', label: 'STRAFE R', speed: 3.4, crouched: false, sprinting: false, backpedaling: false, loopSec: 1.0 },
  { id: 'crouch', label: 'CROUCH', speed: 0, crouched: true, sprinting: false, backpedaling: false, loopSec: 2.0 },
  { id: 'crouch_walk', label: 'C-WALK', speed: 2.2, crouched: true, sprinting: false, backpedaling: false, loopSec: 1.1 },
  { id: 'slide', label: 'SLIDE', speed: 0, crouched: true, sprinting: false, backpedaling: false, loopSec: 1.2 },
  { id: 'roll', label: 'ROLL', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 0.9 },
  { id: 'prone', label: 'PRONE', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 2.0 },
  { id: 'prone_crawl', label: 'P-CRAWL', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 1.6 },
  { id: 'jump', label: 'JUMP', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 1.2 },
  { id: 'vault', label: 'VAULT', speed: 0, crouched: false, sprinting: false, backpedaling: false, isVaulting: true, loopSec: 0.95 },
  { id: 'ads', label: 'ADS AIM', speed: 0, crouched: false, sprinting: false, backpedaling: false, ads: true, loopSec: 2.0 },
  { id: 'fire', label: 'FIRE', speed: 0, crouched: false, sprinting: false, backpedaling: false, ads: true, loopSec: 0.45 },
  { id: 'reload', label: 'RELOAD', speed: 0, crouched: false, sprinting: false, backpedaling: false, reloading: true, loopSec: 2.0 },
  { id: 'stow', label: 'STOW', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 2.0 },
  { id: 'stow_sprint', label: 'STOW RUN', speed: 7.4, crouched: false, sprinting: true, backpedaling: false, loopSec: 0.7 },
  { id: 'heal', label: 'HEAL', speed: 0, crouched: true, sprinting: false, backpedaling: false, loopSec: 1.8 },
  { id: 'melee', label: 'MELEE', speed: 0, crouched: false, sprinting: false, backpedaling: false, loopSec: 0.75 }
];

const POSE_MAP = new Map<PoseLabPoseId, PoseDef>(POSE_DEFS.map((p) => [p.id, p]));

const ANGLE_PRESETS: Record<PoseLabAngleId, { yaw: number; pitch: number; dist: number; targetY: number }> = {
  front: { yaw: 0.0, pitch: 0.05, dist: 4.25, targetY: 0.72 },
  three_quarter: { yaw: 0.62, pitch: 0.08, dist: 4.1, targetY: 0.72 },
  side_r: { yaw: Math.PI * 0.5, pitch: 0.04, dist: 3.9, targetY: 0.7 },
  side_l: { yaw: -Math.PI * 0.5, pitch: 0.04, dist: 3.9, targetY: 0.7 },
  back: { yaw: Math.PI, pitch: 0.06, dist: 4.2, targetY: 0.74 },
  feet: { yaw: 0.52, pitch: 0.06, dist: 2.05, targetY: 0.22 },
  hands: { yaw: 0.72, pitch: 0.12, dist: 1.72, targetY: 1.18 },
  face: { yaw: 0.22, pitch: 0.04, dist: 1.0, targetY: 1.56 },
  chest: { yaw: 0.28, pitch: 0.06, dist: 1.52, targetY: 1.24 },
  gear: { yaw: 2.68, pitch: 0.08, dist: 1.82, targetY: 1.18 }
};

export interface PoseLabCallbacks {
  onSelectHero: (id: SurvivorId) => void;
  onClose: () => void;
}

/**
 * Interactive full-screen 3D Pose & Animation Lab reusing the live WebGL/WebGPU renderer,
 * hero GLB, LayeredAnimController, and applyTacticalAimPose() pipeline so every
 * angle, foot contact, knee bend, elbow, and finger grip matches real gameplay 1:1.
 */
export class PoseLab {
  public isOpen = false;
  public currentPose: PoseLabPoseId = 'idle';
  public currentAngle: PoseLabAngleId = 'front';
  public currentHero: SurvivorId = 'marcus';
  public playing = true;
  public timeScale = 1.0;

  private orbitYaw = ANGLE_PRESETS.front.yaw;
  private orbitPitch = ANGLE_PRESETS.front.pitch;
  private orbitDist = ANGLE_PRESETS.front.dist;
  private targetY = ANGLE_PRESETS.front.targetY;
  private targetZ = 0;
  private phaseSec = 0;
  private progressOverride: number | null = null;
  private lastPose: PoseLabPoseId = 'idle';
  private lastVaultP = 1;
  private lastRigged: RiggedActorInstance | null = null;
  private injectorWorldModel: THREE.Group | null = null;
  private ownsInjectorModel = false;
  private readonly healHiddenWeapons: THREE.Object3D[] = [];
  private readonly _macroTmp = new THREE.Vector3();

  private readonly overlayEl: HTMLElement | null;
  private readonly stageEl: HTMLElement | null;
  private readonly statsEl: HTMLElement | null;
  private readonly playBtn: HTMLButtonElement | null;
  private readonly heroBtns = new Map<SurvivorId, HTMLButtonElement>();
  private readonly poseBtns = new Map<PoseLabPoseId, HTMLButtonElement>();
  private readonly angleBtns = new Map<PoseLabAngleId, HTMLButtonElement>();
  private readonly speedBtns = new Map<number, HTMLButtonElement>();

  private readonly _locoPose: TacticalLocomotionPose = {};
  private dragging = false;
  private dragPointerId: number | null = null;
  private lastPx = 0;
  private lastPy = 0;

  constructor(private readonly cb: PoseLabCallbacks) {
    this.overlayEl = document.getElementById('pose-lab');
    this.stageEl = document.getElementById('pose-lab-stage');
    this.statsEl = document.getElementById('pose-lab-stats');
    this.playBtn = document.getElementById('pose-lab-play') as HTMLButtonElement | null;
    this.bindUI();
  }

  private bindUI(): void {
    document.getElementById('pose-lab-close')?.addEventListener('click', () => this.cb.onClose());

    this.overlayEl?.querySelectorAll<HTMLButtonElement>('[data-pl-hero]').forEach((btn) => {
      const id = btn.dataset.plHero as SurvivorId;
      this.heroBtns.set(id, btn);
      btn.addEventListener('click', () => {
        this.currentHero = id;
        this.syncHighlights();
        this.cb.onSelectHero(id);
      });
    });

    this.overlayEl?.querySelectorAll<HTMLButtonElement>('[data-pl-pose]').forEach((btn) => {
      const id = btn.dataset.plPose as PoseLabPoseId;
      this.poseBtns.set(id, btn);
      btn.addEventListener('click', () => this.setPose(id));
    });

    this.overlayEl?.querySelectorAll<HTMLButtonElement>('[data-pl-angle]').forEach((btn) => {
      const id = btn.dataset.plAngle as PoseLabAngleId;
      this.angleBtns.set(id, btn);
      btn.addEventListener('click', () => this.setAngle(id));
    });

    // Dynamically append FACE / CHEST / GEAR macro buttons into existing angle row (avoids touching index.html!)
    const firstAngleBtn = this.angleBtns.get('hands') ?? this.angleBtns.values().next().value;
    const angleRow = firstAngleBtn?.parentElement;
    if (firstAngleBtn && angleRow) {
      const extraAngles: ReadonlyArray<readonly [PoseLabAngleId, string]> = [
        ['face', 'FACE'],
        ['chest', 'CHEST'],
        ['gear', 'GEAR']
      ];
      for (const [aid, label] of extraAngles) {
        if (this.angleBtns.has(aid)) continue;
        const b = document.createElement('button');
        b.type = 'button';
        b.className = firstAngleBtn.className.replace(/\bactive\b/g, '').trim();
        b.dataset.plAngle = aid;
        b.textContent = label;
        b.addEventListener('click', () => this.setAngle(aid));
        angleRow.appendChild(b);
        this.angleBtns.set(aid, b);
      }
    }

    this.overlayEl?.querySelectorAll<HTMLButtonElement>('[data-pl-speed]').forEach((btn) => {
      const sp = Number(btn.dataset.plSpeed);
      this.speedBtns.set(sp, btn);
      btn.addEventListener('click', () => {
        this.timeScale = sp;
        this.syncHighlights();
      });
    });

    this.playBtn?.addEventListener('click', () => {
      this.playing = !this.playing;
      if (this.playBtn) this.playBtn.textContent = this.playing ? 'PAUSE' : 'PLAY';
    });

    if (this.stageEl) {
      this.stageEl.addEventListener('pointerdown', (e: PointerEvent) => {
        this.dragging = true;
        this.dragPointerId = e.pointerId;
        this.lastPx = e.clientX;
        this.lastPy = e.clientY;
        try {
          this.stageEl?.setPointerCapture(e.pointerId);
        } catch {
          // Safe fallback
        }
      });
      this.stageEl.addEventListener('pointermove', (e: PointerEvent) => {
        if (!this.dragging || this.dragPointerId !== e.pointerId) return;
        const dx = e.clientX - this.lastPx;
        const dy = e.clientY - this.lastPy;
        this.lastPx = e.clientX;
        this.lastPy = e.clientY;
        this.orbitYaw -= dx * 0.011;
        this.orbitPitch = THREE.MathUtils.clamp(this.orbitPitch + dy * 0.008, -0.25, 0.92);
      });
      const endDrag = (e: PointerEvent) => {
        if (this.dragPointerId !== e.pointerId) return;
        this.dragging = false;
        this.dragPointerId = null;
      };
      this.stageEl.addEventListener('pointerup', endDrag);
      this.stageEl.addEventListener('pointercancel', endDrag);
      this.stageEl.addEventListener(
        'wheel',
        (e: WheelEvent) => {
          e.preventDefault();
          this.orbitDist = THREE.MathUtils.clamp(this.orbitDist + e.deltaY * 0.0025, 0.65, 5.2);
        },
        { passive: false }
      );
    }

    this.syncHighlights();
  }

  public open(hero: SurvivorId): void {
    this.isOpen = true;
    this.currentHero = hero;
    this.phaseSec = 0;
    this.lastPose = 'idle';
    this.lastVaultP = 1;
    this.lastRigged = null;
    this.playing = true;
    if (this.playBtn) this.playBtn.textContent = 'PAUSE';
    this.setAngle(this.currentAngle);
    this.syncHighlights();
    if (this.overlayEl) {
      this.overlayEl.hidden = false;
      this.overlayEl.classList.add('visible');
    }
  }

  public close(): void {
    this.isOpen = false;
    this.dragging = false;
    this.dragPointerId = null;
    if (this.overlayEl) {
      this.overlayEl.classList.remove('visible');
      this.overlayEl.hidden = true;
    }
  }

  private resolveTargetY(angle: PoseLabAngleId, pose: PoseLabPoseId): number {
    if (angle === 'hands') {
      if (pose === 'prone' || pose === 'prone_crawl') return 0.43;
      if (pose === 'slide') return 0.72;
      if (pose === 'roll') return 0.58;
      if (pose === 'crouch' || pose === 'crouch_walk' || pose === 'heal') return 0.86;
      if (pose === 'stow' || pose === 'stow_sprint') return 1.05;
      return ANGLE_PRESETS.hands.targetY;
    }
    if (angle === 'feet') {
      if (pose === 'prone' || pose === 'prone_crawl') return 0.18;
      return ANGLE_PRESETS.feet.targetY;
    }
    return ANGLE_PRESETS[angle].targetY;
  }

  private resolveTargetZ(angle: PoseLabAngleId, pose: PoseLabPoseId): number {
    if (angle !== 'hands') return 0;
    if (pose === 'prone' || pose === 'prone_crawl') return 0.78;
    if (pose === 'slide') return 0.56;
    if (pose === 'crouch' || pose === 'crouch_walk' || pose === 'heal') return 0.36;
    if (pose === 'roll') return 0.24;
    if (pose === 'stow' || pose === 'stow_sprint') return 0.08;
    return 0.34;
  }

  public setPose(id: PoseLabPoseId): void {
    if (!POSE_MAP.has(id)) return;
    if (id !== 'vault') {
      this.lastVaultP = 1;
    }
    this.currentPose = id;
    this.phaseSec = 0;
    this.targetY = this.resolveTargetY(this.currentAngle, this.currentPose);
    this.targetZ = this.resolveTargetZ(this.currentAngle, this.currentPose);
    this.syncHighlights();
  }

  public setAngle(id: PoseLabAngleId): void {
    const preset = ANGLE_PRESETS[id];
    if (!preset) return;
    this.currentAngle = id;
    this.orbitYaw = preset.yaw;
    this.orbitPitch = preset.pitch;
    this.orbitDist = preset.dist;
    this.targetY = this.resolveTargetY(id, this.currentPose);
    this.targetZ = this.resolveTargetZ(id, this.currentPose);
    this.syncHighlights();
  }

  public setProgressOverride(p: number | null): void {
    this.progressOverride = p === null ? null : THREE.MathUtils.clamp(p, 0, 1);
  }

  public syncHero(id: SurvivorId): void {
    this.currentHero = id;
    this.syncHighlights();
  }

  private syncHighlights(): void {
    this.heroBtns.forEach((b, k) => b.classList.toggle('active', k === this.currentHero));
    this.poseBtns.forEach((b, k) => b.classList.toggle('active', k === this.currentPose));
    this.angleBtns.forEach((b, k) => b.classList.toggle('active', k === this.currentAngle));
    this.speedBtns.forEach((b, k) => b.classList.toggle('active', Math.abs(k - this.timeScale) < 0.01));
  }

  public updateShowcaseCamera(
    rigged: RiggedActorInstance | null,
    origin: THREE.Vector3,
    cam: THREE.PerspectiveCamera
  ): void {
    if (Math.abs(cam.fov - 38) > 0.01) {
      cam.fov = 38;
      cam.updateProjectionMatrix();
    }
    let tx = origin.x;
    let ty = origin.y + this.targetY;
    let tz = origin.z + this.targetZ;

    if (rigged && (this.currentAngle === 'face' || this.currentAngle === 'chest' || this.currentAngle === 'gear')) {
      rigged.root.updateMatrixWorld(true);
      const anchorBone = this.currentAngle === 'face' ? rigged.headBone : rigged.spine2Bone;
      if (anchorBone) {
        anchorBone.getWorldPosition(this._macroTmp);
        tx = this._macroTmp.x;
        ty = this._macroTmp.y + (this.currentAngle === 'face' ? 0.08 : 0.04);
        tz = this._macroTmp.z;
      } else {
        const sc = rigged.baseScale || 1.0;
        ty = origin.y + ANGLE_PRESETS[this.currentAngle].targetY * sc;
      }
    }

    const effDist =
      rigged && rigged.baseScale > 1.08 && (this.currentAngle === 'front' || this.currentAngle === 'three_quarter' || this.currentAngle === 'back')
        ? this.orbitDist * Math.min(1.3, rigged.baseScale)
        : this.orbitDist;
    const cosP = Math.cos(this.orbitPitch);
    const sinP = Math.sin(this.orbitPitch);
    const cx = tx + Math.sin(this.orbitYaw) * cosP * effDist;
    const cy = ty + sinP * effDist;
    const cz = tz + Math.cos(this.orbitYaw) * cosP * effDist;
    cam.position.set(cx, Math.max(origin.y + 0.14, cy), cz);
    cam.lookAt(tx, ty, tz);
  }

  public updatePoseAndCamera(
    dt: number,
    rigged: RiggedActorInstance | null,
    origin: THREE.Vector3,
    cam: THREE.PerspectiveCamera,
    assets: AssetLoader
  ): void {
    const def = POSE_MAP.get(this.currentPose) ?? POSE_DEFS[0];
    if (this.playing && dt > 0 && this.progressOverride === null) {
      this.phaseSec += dt * this.timeScale;
    }
    const animDt = this.playing && this.progressOverride === null ? Math.max(0.0001, dt * this.timeScale) : 0;
    const p = this.progressOverride !== null ? this.progressOverride : (this.phaseSec % def.loopSec) / def.loopSec;

    if (rigged) {
      rigged.root.visible = true;
      rigged.root.position.copy(origin);
      // Character faces +Z (toward the default FRONT camera at yaw = 0)
      rigged.root.rotation.set(0, 0, 0);

      assets.restorePreAimPose(rigged);
      const actorChanged = this.lastRigged !== rigged;
      const poseChanged = this.lastPose !== this.currentPose;
      if (actorChanged) {
        if (this.healHiddenWeapons.length > 0) {
          for (let hi = 0; hi < this.healHiddenWeapons.length; hi++) {
            this.healHiddenWeapons[hi].visible = true;
          }
          this.healHiddenWeapons.length = 0;
        }
        if (this.injectorWorldModel) {
          if (this.ownsInjectorModel) {
            this.injectorWorldModel.parent?.remove(this.injectorWorldModel);
            assets.disposeObjectHierarchy(this.injectorWorldModel);
          }
          this.injectorWorldModel = null;
          this.ownsInjectorModel = false;
        }
      }
      if (actorChanged || poseChanged) {
        rigged.layeredAnim?.revive();
      }
      this.lastRigged = rigged;
      if (this.currentPose === 'vault' && (actorChanged || poseChanged || p < this.lastVaultP)) {
        rigged.layeredAnim?.triggerVault();
      }
      this.lastPose = this.currentPose;
      this.lastVaultP = p;
      if (def.reloading && (actorChanged || poseChanged || (animDt > 0 && p < 0.06))) {
        rigged.layeredAnim?.triggerUpperOneShot('reload', 1.0);
      }

      // Mount trauma auto-injector during Pose 11 HEAL (reuse PlayerController's instance to avoid duplicates!)
      if (rigged.weaponSocket) {
        if (this.currentPose === 'heal') {
          if (!this.injectorWorldModel) {
            const existingInj = rigged.weaponSocket.getObjectByName('weapon_trauma_injector') as THREE.Group | undefined;
            if (existingInj) {
              this.injectorWorldModel = existingInj;
              this.ownsInjectorModel = false;
            } else {
              this.injectorWorldModel = assets.buildWeaponModel('trauma_injector');
              this.ownsInjectorModel = true;
            }
          }
          if (this.injectorWorldModel.parent !== rigged.weaponSocket) {
            rigged.weaponSocket.add(this.injectorWorldModel);
          }
          const sc = rigged.weaponSocket.children;
          for (let ci = 0; ci < sc.length; ci++) {
            const ch = sc[ci];
            if (ch !== this.injectorWorldModel && ch.visible) {
              ch.visible = false;
              this.healHiddenWeapons.push(ch);
            }
          }
          this.injectorWorldModel.visible = true;
          if (actorChanged || poseChanged) {
            assets.syncWeaponSocket(rigged, 'trauma_injector');
          }
        } else {
          if (this.injectorWorldModel) {
            this.injectorWorldModel.visible = false;
          }
          if (this.healHiddenWeapons.length > 0) {
            for (let hi = 0; hi < this.healHiddenWeapons.length; hi++) {
              this.healHiddenWeapons[hi].visible = true;
            }
            this.healHiddenWeapons.length = 0;
          }
        }
      }

      rigged.layeredAnim?.update(
        animDt > 0 ? animDt : 0.016,
        def.speed,
        def.crouched,
        def.sprinting,
        def.backpedaling,
        Boolean(def.reloading),
        0,
        def.ads ? 1 : 0,
        Boolean(def.isVaulting)
      );
      if (animDt > 0) {
        rigged.mixer.update(animDt);
      } else {
        rigged.mixer.update(0);
      }

      // Derive melee mode strictly from the equipped weapon (never force CROWBAR_SOCKET_ROT onto firearms!)
      let equippedWeaponName = '';
      const sockChildren = rigged.weaponSocket?.children;
      if (sockChildren && sockChildren.length > 0) {
        for (let ci = 0; ci < sockChildren.length; ci++) {
          if (sockChildren[ci].visible) {
            equippedWeaponName = sockChildren[ci].name;
            break;
          }
        }
        if (!equippedWeaponName) equippedWeaponName = sockChildren[0].name;
      }

      // Restore proper weapon socket orientation on exit from heal pose
      if (poseChanged && this.currentPose !== 'heal' && equippedWeaponName.startsWith('weapon_')) {
        const wId = equippedWeaponName.slice('weapon_'.length) as Parameters<AssetLoader['syncWeaponSocket']>[1];
        assets.syncWeaponSocket(rigged, wId);
      }

      // Reset reusable scratch pose struct (zero allocations!)
      const lp = this._locoPose;
      lp.slideBlend = this.currentPose === 'slide' ? 1 : 0;
      lp.slideTiltSign = 1;
      lp.airborneBlend = this.currentPose === 'jump' ? 1 : 0;
      lp.verticalVel = this.currentPose === 'jump' ? Math.cos(p * Math.PI * 2) * 4.5 : 0;
      lp.strafeHipYaw = this.currentPose === 'strafe_l' ? 0.52 : this.currentPose === 'strafe_r' ? -0.52 : 0;
      lp.sprintLeanBlend = this.currentPose === 'sprint' || this.currentPose === 'stow_sprint' ? 1 : 0;
      lp.dodgeRollProgress = this.currentPose === 'roll' ? Math.max(0.02, p) : 0;
      lp.dodgeRollDirX = 0;
      lp.vaultProgress = this.currentPose === 'vault' ? Math.max(0.02, p) : 0;
      lp.coverBlend = 0;
      lp.coverPeekDir = 0;
      lp.heavySmashProgress = this.currentPose === 'melee' ? Math.min(1, Math.max(0.01, p)) : 0;
      lp.proneBlend = this.currentPose === 'prone' || this.currentPose === 'prone_crawl' ? 1 : 0;
      lp.proneCrawlPhase = this.currentPose === 'prone_crawl' ? p * Math.PI * 2 : 0;
      lp.healProgress = this.currentPose === 'heal' ? Math.min(1, Math.max(0.02, p * 1.15)) : 0;
      lp.isMeleeWeapon = equippedWeaponName === 'weapon_barbed_crowbar';
      lp.isAiming = Boolean(def.ads);
      lp.bowDrawWeight = this.currentPose === 'fire' ? 1.0 : this.currentPose === 'ads' ? 0.85 : 0.0;
      lp.holsterBlend = this.currentPose === 'stow' || this.currentPose === 'stow_sprint' ? 1 : 0;
      lp.isReloading = Boolean(def.reloading);
      lp.reloadProgress = def.reloading ? p : 0;
      lp.isFiring = this.currentPose === 'fire' && p < 0.65;
      lp.weaponKickZ = this.currentPose === 'fire' && p < 0.25 ? 0.045 * (1 - p / 0.25) : 0;
      lp.weaponKickPitch = this.currentPose === 'fire' && p < 0.25 ? 0.09 * (1 - p / 0.25) : 0;
      lp.offHandIKWeight =
        def.reloading || this.currentPose === 'stow' || this.currentPose === 'stow_sprint' || this.currentPose === 'heal'
          ? 0
          : 1;

      assets.applyTacticalAimPose(rigged, 0, lp.weaponKickPitch, Boolean(def.ads), 0, lp);

      // Live ground contact readout
      if (this.statsEl) {
        rigged.root.updateMatrixWorld(true);
        const yOf = (b: THREE.Object3D | null) =>
          b ? b.matrixWorld.elements[13] - origin.y : null;
        const hY = yOf(rigged.hipsBone);
        const lF = yOf(rigged.leftFootBone);
        const rF = yOf(rigged.rightFootBone);
        const minF = lF !== null && rF !== null ? Math.min(lF, rF) : null;
        this.statsEl.textContent =
          `${def.label} · HIPS ${hY !== null ? hY.toFixed(2) : '-'}m · ` +
          `LF ${lF !== null ? lF.toFixed(2) : '-'} · RF ${rF !== null ? rF.toFixed(2) : '-'} · ` +
          `CLR ${minF !== null ? minF.toFixed(3) : '-'}m`;
      }
    }

    this.updateShowcaseCamera(rigged, origin, cam);
  }
}
