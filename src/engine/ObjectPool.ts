import * as THREE from 'three';

interface TracerSlot {
  active: boolean;
  life: number;
  maxLife: number;
  color: THREE.Color;
}

interface SparkSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  scale: number;
  stretch: number;
  color: THREE.Color;
}

interface ShellSlot {
  active: boolean;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  rot: THREE.Vector3;
  rotVel: THREE.Vector3;
}

interface WorldFlashSlot {
  active: boolean;
  life: number;
  pos: THREE.Vector3;
  scale: number;
  rotZ: number;
}

interface DecalSlot {
  active: boolean;
  life: number;
}

export interface AcidPoolSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  radius: number;
}

export interface FlareSlot {
  active: boolean;
  life: number;
  maxLife: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  emitTimer: number;
  isShrapnelLure: boolean;
  detonated: boolean;
  ownerIsPlayer: boolean;
}

function createAcidPoolTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);

  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 58);
  g.addColorStop(0.0, 'rgba(16, 36, 10, 0.88)');
  g.addColorStop(0.45, 'rgba(30, 68, 16, 0.78)');
  g.addColorStop(0.74, 'rgba(66, 130, 24, 0.56)');
  g.addColorStop(0.92, 'rgba(40, 82, 16, 0.16)');
  g.addColorStop(1.0, 'rgba(20, 40, 10, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(64, 64, 58, 0, Math.PI * 2);
  ctx.fill();

  // Subtle gritty organic mottling (no bright cartoon polka-dots)
  for (let i = 0; i < 14; i++) {
    const ang = i * 2.39996;
    const rad = 12 + (i % 4) * 10;
    const bx = 64 + Math.cos(ang) * rad;
    const by = 64 + Math.sin(ang) * rad;
    const br = 2.0 + (i % 3) * 1.4;
    ctx.fillStyle = 'rgba(120, 188, 52, 0.28)';
    ctx.beginPath();
    ctx.arc(bx, by, br, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScorchDecalTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 28);
  g.addColorStop(0.0, 'rgba(8, 8, 8, 0.96)');
  g.addColorStop(0.35, 'rgba(20, 18, 16, 0.82)');
  g.addColorStop(0.7, 'rgba(42, 38, 34, 0.35)');
  g.addColorStop(1.0, 'rgba(0, 0, 0, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createWorldMuzzleTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 96;
  c.height = 96;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(48, 48, 2, 48, 48, 44);
  g.addColorStop(0.0, 'rgba(255,255,240,1)');
  g.addColorStop(0.28, 'rgba(255,205,95,0.9)');
  g.addColorStop(0.65, 'rgba(255,105,25,0.38)');
  g.addColorStop(1.0, 'rgba(255,50,10,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 96, 96);
  ctx.save();
  ctx.translate(48, 48);
  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    ctx.fillStyle = 'rgba(255,235,165,0.8)';
    ctx.beginPath();
    ctx.moveTo(-5, 0);
    ctx.lineTo(0, -44);
    ctx.lineTo(5, 0);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * AAA Zero-Allocation VFX & Ballistic Pool:
 * - Razor-thin incandescent ballistic tracers
 * - Velocity-aligned glowing spark streaks & dark arterial blood mist (no chunky octagons!)
 * - Spinning ejected brass shell casings
 * - World-space 3D muzzle flashes for TPP & AI firefights
 * - Persistent bullet-hole impact scorch decals
 * - Organic bubbling corrosive acid pools & dynamic distraction flares
 */
export class VFXPool {
  private tracersMesh: THREE.InstancedMesh;
  private tracers: TracerSlot[] = [];
  private tracerCursor = 0;

  private sparksMesh: THREE.InstancedMesh;
  private sparks: SparkSlot[] = [];
  private sparkCursor = 0;

  private shellsMesh: THREE.InstancedMesh;
  private shells: ShellSlot[] = [];
  private shellCursor = 0;

  private worldFlashMesh: THREE.InstancedMesh;
  private worldFlashes: WorldFlashSlot[] = [];
  private worldFlashCursor = 0;

  private decalMesh: THREE.InstancedMesh;
  private decals: DecalSlot[] = [];
  private decalCursor = 0;

  private acidMesh: THREE.InstancedMesh;
  public acidPools: AcidPoolSlot[] = [];

  private flareMesh: THREE.InstancedMesh;
  public flares: FlareSlot[] = [];

  public muzzleLight: THREE.PointLight;
  private muzzleLightLife = 0;
  public flareLight: THREE.PointLight;

  private readonly _dummy = new THREE.Object3D();
  private readonly _up = new THREE.Vector3(0, 1, 0);
  private readonly _zAxis = new THREE.Vector3(0, 0, 1);
  private readonly _dir = new THREE.Vector3();
  private readonly _mid = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly _tmpColor = new THREE.Color();

  constructor(scene: THREE.Scene) {
    // 1. Sleek Tapered Incandescent Tracers (48 instances = 1 draw call)
    const tracerGeom = new THREE.CylinderGeometry(0.006, 0.011, 1.0, 5, 1, true);
    const tracerMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    this.tracersMesh = new THREE.InstancedMesh(tracerGeom, tracerMat, 48);
    this.tracersMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.tracersMesh.frustumCulled = false;
    for (let i = 0; i < 48; i++) {
      this.tracers.push({ active: false, life: 0, maxLife: 0.06, color: new THREE.Color(0xffd27a) });
      this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
      this.tracersMesh.setColorAt(i, this._tmpColor.setHex(0xffd27a));
    }
    scene.add(this.tracersMesh);

    // 2. Sharp Velocity-Stretched Sparks / Arterial Blood Droplets (220 instances = 1 draw call)
    const sparkGeom = new THREE.BoxGeometry(0.022, 0.09, 0.022);
    const sparkMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.9
    });
    this.sparksMesh = new THREE.InstancedMesh(sparkGeom, sparkMat, 220);
    this.sparksMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.sparksMesh.frustumCulled = false;
    for (let i = 0; i < 220; i++) {
      this.sparks.push({
        active: false,
        life: 0,
        maxLife: 0.35,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        scale: 1,
        stretch: 1,
        color: new THREE.Color(0xffffff)
      });
      this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
      this.sparksMesh.setColorAt(i, this._tmpColor.setHex(0xffffff));
    }
    scene.add(this.sparksMesh);

    // 3. Ejecting Spinning Brass Shell Casings (40 instances = 1 draw call)
    const shellGeom = new THREE.CylinderGeometry(0.006, 0.006, 0.032, 6);
    const shellMat = new THREE.MeshStandardMaterial({
      color: 0xd9a840,
      emissive: 0x3b2806,
      emissiveIntensity: 0.25,
      roughness: 0.28,
      metalness: 0.92
    });
    this.shellsMesh = new THREE.InstancedMesh(shellGeom, shellMat, 40);
    this.shellsMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.shellsMesh.frustumCulled = false;
    for (let i = 0; i < 40; i++) {
      this.shells.push({
        active: false,
        life: 0,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        rot: new THREE.Vector3(),
        rotVel: new THREE.Vector3()
      });
      this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.shellsMesh);

    // 4. World-Space Star Muzzle Flashes for TPP & Purge Corps rifles (16 instances = 1 draw call)
    const flashGeom = new THREE.PlaneGeometry(0.55, 0.55);
    const flashMat = new THREE.MeshBasicMaterial({
      map: createWorldMuzzleTexture(),
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide
    });
    this.worldFlashMesh = new THREE.InstancedMesh(flashGeom, flashMat, 16);
    this.worldFlashMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.worldFlashMesh.frustumCulled = false;
    for (let i = 0; i < 16; i++) {
      this.worldFlashes.push({ active: false, life: 0, pos: new THREE.Vector3(), scale: 1, rotZ: 0 });
      this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.worldFlashMesh);

    // 5. Bullet-Hole Impact Scorch Decals (60 instances = 1 draw call)
    const decalGeom = new THREE.PlaneGeometry(0.2, 0.2);
    const decalMat = new THREE.MeshBasicMaterial({
      map: createScorchDecalTexture(),
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      side: THREE.DoubleSide
    });
    this.decalMesh = new THREE.InstancedMesh(decalGeom, decalMat, 60);
    this.decalMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.decalMesh.frustumCulled = false;
    for (let i = 0; i < 60; i++) {
      this.decals.push({ active: false, life: 0 });
      this.decalMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.decalMesh);

    // 6. Organic Bubbling Corrosive Acid Pools (12 instances = 1 draw call)
    const acidGeom = new THREE.PlaneGeometry(2.2, 2.2);
    acidGeom.rotateX(-Math.PI / 2);
    const acidTex = createAcidPoolTexture();
    const acidMat = new THREE.MeshStandardMaterial({
      map: acidTex,
      emissive: 0x3b7a16,
      emissiveMap: acidTex,
      emissiveIntensity: 0.85,
      roughness: 0.16,
      metalness: 0.1,
      transparent: true,
      depthWrite: false
    });
    this.acidMesh = new THREE.InstancedMesh(acidGeom, acidMat, 12);
    this.acidMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.acidMesh.frustumCulled = false;
    for (let i = 0; i < 12; i++) {
      this.acidPools.push({ active: false, life: 0, maxLife: 6.0, pos: new THREE.Vector3(), radius: 2.3 });
      this.acidMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.acidMesh);

    // 7. Distraction Flares & Shrapnel Lures (8 instances = 1 draw call)
    const flareGeom = new THREE.CylinderGeometry(0.045, 0.045, 0.24, 8);
    const flareMat = new THREE.MeshStandardMaterial({
      color: 0xff3b2f,
      emissive: 0xff2a1a,
      emissiveIntensity: 2.6,
      roughness: 0.3
    });
    this.flareMesh = new THREE.InstancedMesh(flareGeom, flareMat, 8);
    this.flareMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.flareMesh.frustumCulled = false;
    for (let i = 0; i < 8; i++) {
      this.flares.push({
        active: false,
        life: 0,
        maxLife: 10.0,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        emitTimer: 0,
        isShrapnelLure: false,
        detonated: false,
        ownerIsPlayer: true
      });
      this.flareMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.flareMesh);

    this.muzzleLight = new THREE.PointLight(0xffb454, 0, 14, 1.8);
    this.muzzleLight.castShadow = false;
    scene.add(this.muzzleLight);

    this.flareLight = new THREE.PointLight(0xff3824, 0, 18, 1.8);
    this.flareLight.castShadow = false;
    scene.add(this.flareLight);
  }

  public spawnTracer(from: THREE.Vector3, to: THREE.Vector3, colorHex: number, showFlash = false): void {
    const idx = this.tracerCursor;
    this.tracerCursor = (this.tracerCursor + 1) % this.tracers.length;
    const slot = this.tracers[idx];
    slot.active = true;
    slot.life = 0.055;
    slot.maxLife = 0.055;
    slot.color.setHex(colorHex);

    this._dir.subVectors(to, from);
    const fullLen = Math.max(0.2, this._dir.length());
    this._dir.divideScalar(fullLen);
    // Render sleek flying tracer streak rather than a full-span rigid laser pole
    const startOffset = Math.min(fullLen * 0.15, 1.2);
    const streakLen = Math.min(fullLen - startOffset, Math.max(3.5, fullLen * 0.65));
    this._mid.copy(from).addScaledVector(this._dir, startOffset + streakLen * 0.5);
    this._quat.setFromUnitVectors(this._up, this._dir);

    this._dummy.position.copy(this._mid);
    this._dummy.quaternion.copy(this._quat);
    this._dummy.scale.set(1, Math.max(0.25, streakLen), 1);
    this._dummy.updateMatrix();
    this.tracersMesh.setMatrixAt(idx, this._dummy.matrix);
    this.tracersMesh.setColorAt(idx, slot.color);
    this.tracersMesh.instanceMatrix.needsUpdate = true;
    if (this.tracersMesh.instanceColor) this.tracersMesh.instanceColor.needsUpdate = true;

    if (showFlash) {
      this.muzzleLight.position.copy(from);
      this.muzzleLight.color.setHex(0xffb855);
      this.muzzleLight.intensity = 9.5;
      this.muzzleLightLife = 0.05;
      this.spawnWorldMuzzleFlash(from, 0.95);
    }
  }

  public spawnWorldMuzzleFlash(pos: THREE.Vector3, scale = 1.0): void {
    const idx = this.worldFlashCursor;
    this.worldFlashCursor = (this.worldFlashCursor + 1) % this.worldFlashes.length;
    const f = this.worldFlashes[idx];
    f.active = true;
    f.life = 0.048;
    f.pos.copy(pos);
    f.scale = scale * (0.85 + Math.random() * 0.35);
    f.rotZ = Math.random() * Math.PI * 2;
  }

  public spawnShellCasing(pos: THREE.Vector3, rightDir: THREE.Vector3, upDir: THREE.Vector3): void {
    const idx = this.shellCursor;
    this.shellCursor = (this.shellCursor + 1) % this.shells.length;
    const sh = this.shells[idx];
    sh.active = true;
    sh.life = 1.4;
    sh.pos.copy(pos);
    const ejectSpeed = 1.8 + Math.random() * 1.1;
    sh.vel
      .copy(rightDir)
      .multiplyScalar(ejectSpeed)
      .addScaledVector(upDir, 1.3 + Math.random() * 0.8);
    sh.rot.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
    sh.rotVel.set(12 + Math.random() * 10, 14 + Math.random() * 12, 8 + Math.random() * 8);
  }

  public spawnImpactDecal(pos: THREE.Vector3, shotDir: THREE.Vector3): void {
    const idx = this.decalCursor;
    this.decalCursor = (this.decalCursor + 1) % this.decals.length;
    this.decals[idx].active = true;
    this.decals[idx].life = 14.0;

    // Face back along shot direction slightly off wall surface
    this._dir.copy(shotDir).multiplyScalar(-1).normalize();
    this._dummy.position.copy(pos).addScaledVector(this._dir, 0.025);
    this._quat.setFromUnitVectors(this._zAxis, this._dir);
    this._dummy.quaternion.copy(this._quat);
    this._dummy.rotateZ(Math.random() * Math.PI * 2);
    const s = 0.75 + Math.random() * 0.55;
    this._dummy.scale.set(s, s, 1);
    this._dummy.updateMatrix();
    this.decalMesh.setMatrixAt(idx, this._dummy.matrix);
    this.decalMesh.instanceMatrix.needsUpdate = true;
  }

  public spawnBurst(pos: THREE.Vector3, colorHex: number, count = 8, speed = 5.5, scale = 1.0): void {
    const isBlood = colorHex === 0xcc1818 || colorHex === 0x7a1216 || colorHex === 0x5c0c10;
    const stretch = isBlood ? 0.9 : 2.1;
    for (let c = 0; c < count; c++) {
      const idx = this.sparkCursor;
      this.sparkCursor = (this.sparkCursor + 1) % this.sparks.length;
      const s = this.sparks[idx];
      s.active = true;
      s.life = 0.2 + Math.random() * 0.22;
      s.maxLife = s.life;
      s.pos.copy(pos);
      const a = Math.random() * Math.PI * 2;
      const up = 0.35 + Math.random() * 1.05;
      const r = (0.3 + Math.random() * 0.9) * speed;
      s.vel.set(Math.cos(a) * r, up * speed * 0.65, Math.sin(a) * r);
      s.scale = scale * (isBlood ? 0.72 : 0.62) * (0.65 + Math.random() * 0.7);
      s.stretch = stretch;
      s.color.setHex(isBlood ? 0x6b0b0f : colorHex);
      this.sparksMesh.setColorAt(idx, s.color);
    }
    if (this.sparksMesh.instanceColor) this.sparksMesh.instanceColor.needsUpdate = true;
  }

  public spawnAcidPool(x: number, z: number, radius = 2.4, duration = 6.0): void {
    let target = this.acidPools.find((p) => !p.active);
    if (!target) target = this.acidPools[0];
    target.active = true;
    target.life = duration;
    target.maxLife = duration;
    target.pos.set(x, 0.05, z);
    target.radius = radius;
  }

  public spawnFlare(
    origin: THREE.Vector3,
    velocity: THREE.Vector3,
    isShrapnelLure = false,
    ownerIsPlayer = true
  ): void {
    let slot = this.flares.find((f) => !f.active);
    if (!slot) slot = this.flares[0];
    slot.active = true;
    slot.life = isShrapnelLure ? 3.2 : 10.5;
    slot.maxLife = slot.life;
    slot.pos.copy(origin);
    slot.vel.copy(velocity);
    slot.emitTimer = 0.1;
    slot.isShrapnelLure = isShrapnelLure;
    slot.detonated = false;
    slot.ownerIsPlayer = ownerIsPlayer;
  }

  public update(
    dt: number,
    onFlarePulse: (pos: THREE.Vector3, radius: number, intensity: number) => void,
    onShrapnelDetonate: (pos: THREE.Vector3) => void,
    cameraPos?: THREE.Vector3
  ): void {
    // 1. Muzzle flash light decay
    if (this.muzzleLightLife > 0) {
      this.muzzleLightLife -= dt;
      if (this.muzzleLightLife <= 0) this.muzzleLight.intensity = 0;
    }

    // 2. World-space billboard muzzle flashes
    let wfDirty = false;
    for (let i = 0; i < this.worldFlashes.length; i++) {
      const f = this.worldFlashes[i];
      if (!f.active) continue;
      wfDirty = true;
      f.life -= dt;
      if (f.life <= 0) {
        f.active = false;
        this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      this._dummy.position.copy(f.pos);
      if (cameraPos) {
        this._dummy.lookAt(cameraPos);
      }
      this._dummy.rotateZ(f.rotZ);
      this._dummy.scale.setScalar(f.scale * (0.6 + (f.life / 0.048) * 0.5));
      this._dummy.updateMatrix();
      this.worldFlashMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (wfDirty) this.worldFlashMesh.instanceMatrix.needsUpdate = true;

    // 3. Tracers
    let tracerDirty = false;
    for (let i = 0; i < this.tracers.length; i++) {
      const t = this.tracers[i];
      if (!t.active) continue;
      t.life -= dt;
      if (t.life <= 0) {
        t.active = false;
        this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
        tracerDirty = true;
      }
    }
    if (tracerDirty) this.tracersMesh.instanceMatrix.needsUpdate = true;

    // 4. Velocity-aligned sparks / blood droplets
    let sparkDirty = false;
    for (let i = 0; i < this.sparks.length; i++) {
      const s = this.sparks[i];
      if (!s.active) continue;
      sparkDirty = true;
      s.life -= dt;
      if (s.life <= 0) {
        s.active = false;
        this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      s.vel.y -= 16.5 * dt;
      s.pos.addScaledVector(s.vel, dt);
      if (s.pos.y < 0.04) {
        s.pos.y = 0.04;
        s.vel.y *= -0.35;
        s.vel.x *= 0.55;
        s.vel.z *= 0.55;
      }
      const k = (s.life / s.maxLife) * s.scale;
      this._dummy.position.copy(s.pos);
      const spd = s.vel.length();
      if (spd > 0.2) {
        this._dir.copy(s.vel).divideScalar(spd);
        this._quat.setFromUnitVectors(this._up, this._dir);
        this._dummy.quaternion.copy(this._quat);
      }
      this._dummy.scale.set(k, k * s.stretch, k);
      this._dummy.updateMatrix();
      this.sparksMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (sparkDirty) this.sparksMesh.instanceMatrix.needsUpdate = true;

    // 5. Ejecting spinning brass shells
    let shellDirty = false;
    for (let i = 0; i < this.shells.length; i++) {
      const sh = this.shells[i];
      if (!sh.active) continue;
      shellDirty = true;
      sh.life -= dt;
      if (sh.life <= 0) {
        sh.active = false;
        this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      sh.vel.y -= 15.0 * dt;
      sh.pos.addScaledVector(sh.vel, dt);
      if (sh.pos.y < 0.03) {
        sh.pos.y = 0.03;
        sh.vel.y *= -0.32;
        sh.vel.x *= 0.5;
        sh.vel.z *= 0.5;
        sh.rotVel.multiplyScalar(0.5);
      }
      sh.rot.addScaledVector(sh.rotVel, dt);
      this._dummy.position.copy(sh.pos);
      this._dummy.rotation.set(sh.rot.x, sh.rot.y, sh.rot.z);
      this._dummy.scale.setScalar(1.0);
      this._dummy.updateMatrix();
      this.shellsMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (shellDirty) this.shellsMesh.instanceMatrix.needsUpdate = true;

    // 6. Bullet impact decals timeout
    let decalDirty = false;
    for (let i = 0; i < this.decals.length; i++) {
      const d = this.decals[i];
      if (!d.active) continue;
      d.life -= dt;
      if (d.life <= 0) {
        d.active = false;
        this.decalMesh.setMatrixAt(i, this._zeroMatrix);
        decalDirty = true;
      }
    }
    if (decalDirty) this.decalMesh.instanceMatrix.needsUpdate = true;

    // 7. Corrosive acid pools
    let acidDirty = false;
    for (let i = 0; i < this.acidPools.length; i++) {
      const p = this.acidPools[i];
      if (!p.active) continue;
      acidDirty = true;
      p.life -= dt;
      if (p.life <= 0) {
        p.active = false;
        this.acidMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }
      const fade = Math.min(1, p.life / 1.0);
      const r = p.radius * (0.92 + 0.08 * Math.sin(p.life * 4.5)) * fade;
      this._dummy.position.copy(p.pos);
      this._dummy.rotation.set(0, p.life * 0.25, 0);
      this._dummy.scale.set(r, 1, r);
      this._dummy.updateMatrix();
      this.acidMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (acidDirty) this.acidMesh.instanceMatrix.needsUpdate = true;

    // 8. Thrown flares & shrapnel lure mines
    let flareDirty = false;
    let activeFlareRef: FlareSlot | null = null;
    for (let i = 0; i < this.flares.length; i++) {
      const f = this.flares[i];
      if (!f.active) continue;
      flareDirty = true;
      f.life -= dt;

      if (f.pos.y > 0.12 || f.vel.y > 0) {
        f.vel.y -= 16.5 * dt;
        f.pos.addScaledVector(f.vel, dt);
        if (f.pos.y <= 0.12) {
          f.pos.y = 0.12;
          f.vel.y *= -0.25;
          f.vel.x *= 0.45;
          f.vel.z *= 0.45;
        }
      } else {
        f.vel.multiplyScalar(0.86);
        f.pos.addScaledVector(f.vel, dt);
      }

      f.emitTimer -= dt;
      if (f.emitTimer <= 0) {
        f.emitTimer = 0.75;
        onFlarePulse(f.pos, f.isShrapnelLure ? 34 : 28, f.isShrapnelLure ? 1.5 : 1.15);
        this.spawnBurst(f.pos, f.isShrapnelLure ? 0xff9922 : 0xff3b2f, 4, 2.8, 0.7);
      }

      if (f.life <= 0) {
        if (f.isShrapnelLure && !f.detonated) {
          f.detonated = true;
          this.spawnBurst(f.pos, 0xff9933, 28, 12.0, 1.8);
          onShrapnelDetonate(f.pos);
        }
        f.active = false;
        this.flareMesh.setMatrixAt(i, this._zeroMatrix);
        continue;
      }

      activeFlareRef = f;
      this._dummy.position.copy(f.pos);
      this._dummy.rotation.set(Math.PI / 2, f.life * 3, 0);
      this._dummy.scale.setScalar(f.isShrapnelLure ? 1.35 : 1.0);
      this._dummy.updateMatrix();
      this.flareMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (flareDirty) this.flareMesh.instanceMatrix.needsUpdate = true;

    if (activeFlareRef) {
      this.flareLight.position.set(activeFlareRef.pos.x, activeFlareRef.pos.y + 0.6, activeFlareRef.pos.z);
      this.flareLight.color.setHex(activeFlareRef.isShrapnelLure ? 0xff9922 : 0xff3222);
      this.flareLight.intensity = 6.5 + Math.sin(performance.now() * 0.028) * 2.2;
    } else {
      this.flareLight.intensity = 0;
    }
  }

  public clearAll(): void {
    for (let i = 0; i < this.tracers.length; i++) {
      this.tracers[i].active = false;
      this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.sparks.length; i++) {
      this.sparks[i].active = false;
      this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.shells.length; i++) {
      this.shells[i].active = false;
      this.shellsMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.worldFlashes.length; i++) {
      this.worldFlashes[i].active = false;
      this.worldFlashMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.decals.length; i++) {
      this.decals[i].active = false;
      this.decalMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.acidPools.length; i++) {
      this.acidPools[i].active = false;
      this.acidMesh.setMatrixAt(i, this._zeroMatrix);
    }
    for (let i = 0; i < this.flares.length; i++) {
      this.flares[i].active = false;
      this.flareMesh.setMatrixAt(i, this._zeroMatrix);
    }
    this.tracersMesh.instanceMatrix.needsUpdate = true;
    this.sparksMesh.instanceMatrix.needsUpdate = true;
    this.shellsMesh.instanceMatrix.needsUpdate = true;
    this.worldFlashMesh.instanceMatrix.needsUpdate = true;
    this.decalMesh.instanceMatrix.needsUpdate = true;
    this.acidMesh.instanceMatrix.needsUpdate = true;
    this.flareMesh.instanceMatrix.needsUpdate = true;
    this.muzzleLight.intensity = 0;
    this.flareLight.intensity = 0;
  }
}
