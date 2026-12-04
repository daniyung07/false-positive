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
  color: THREE.Color;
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

/**
 * Zero-allocation VFX & Projectile ObjectPool (6 total draw calls for all tracers, particles,
 * acid pools, flares, and decals — keeping full 27-actor firefights well under 100 draw calls).
 */
export class VFXPool {
  private tracersMesh: THREE.InstancedMesh;
  private tracers: TracerSlot[] = [];
  private tracerCursor = 0;

  private sparksMesh: THREE.InstancedMesh;
  private sparks: SparkSlot[] = [];
  private sparkCursor = 0;

  private acidMesh: THREE.InstancedMesh;
  public acidPools: AcidPoolSlot[] = [];

  private flareMesh: THREE.InstancedMesh;
  public flares: FlareSlot[] = [];

  // Single non-shadow PointLight for transient muzzle flashes & flare glow (Thermal Guardrail #4)
  public muzzleLight: THREE.PointLight;
  private muzzleLightLife = 0;
  public flareLight: THREE.PointLight;

  private readonly _dummy = new THREE.Object3D();
  private readonly _up = new THREE.Vector3(0, 1, 0);
  private readonly _dir = new THREE.Vector3();
  private readonly _mid = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  private readonly _tmpColor = new THREE.Color();

  constructor(scene: THREE.Scene) {
    // 1. Pooled Ballistic Tracers (48 instances = 1 draw call)
    const tracerGeom = new THREE.CylinderGeometry(0.022, 0.022, 1.0, 5, 1, true);
    const tracerMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    this.tracersMesh = new THREE.InstancedMesh(tracerGeom, tracerMat, 48);
    this.tracersMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.tracersMesh.frustumCulled = false;
    for (let i = 0; i < 48; i++) {
      this.tracers.push({ active: false, life: 0, maxLife: 0.09, color: new THREE.Color(0xffd27a) });
      this.tracersMesh.setMatrixAt(i, this._zeroMatrix);
      this.tracersMesh.setColorAt(i, this._tmpColor.setHex(0xffd27a));
    }
    scene.add(this.tracersMesh);

    // 2. Pooled Sparks / Blood / Acid Burst Particles (180 instances = 1 draw call)
    const sparkGeom = new THREE.DodecahedronGeometry(0.08, 0);
    const sparkMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92
    });
    this.sparksMesh = new THREE.InstancedMesh(sparkGeom, sparkMat, 180);
    this.sparksMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.sparksMesh.frustumCulled = false;
    for (let i = 0; i < 180; i++) {
      this.sparks.push({
        active: false,
        life: 0,
        maxLife: 0.4,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        scale: 1,
        color: new THREE.Color(0xffffff)
      });
      this.sparksMesh.setMatrixAt(i, this._zeroMatrix);
      this.sparksMesh.setColorAt(i, this._tmpColor.setHex(0xffffff));
    }
    scene.add(this.sparksMesh);

    // 3. Pooled Bio-Spitter Corrosive Acid Pools (12 instances = 1 draw call)
    const acidGeom = new THREE.CylinderGeometry(1.0, 1.08, 0.05, 16);
    const acidMat = new THREE.MeshStandardMaterial({
      color: 0x62ff2e,
      emissive: 0x4ae818,
      emissiveIntensity: 1.5,
      roughness: 0.2,
      transparent: true,
      opacity: 0.78
    });
    this.acidMesh = new THREE.InstancedMesh(acidGeom, acidMat, 12);
    this.acidMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.acidMesh.frustumCulled = false;
    for (let i = 0; i < 12; i++) {
      this.acidPools.push({ active: false, life: 0, maxLife: 6.0, pos: new THREE.Vector3(), radius: 2.3 });
      this.acidMesh.setMatrixAt(i, this._zeroMatrix);
    }
    scene.add(this.acidMesh);

    // 4. Pooled Distraction Flares & Shrapnel Lures (8 instances = 1 draw call)
    const flareGeom = new THREE.CylinderGeometry(0.06, 0.06, 0.28, 8);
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

    // Non-shadow transient PointLights (strictly castShadow = false)
    this.muzzleLight = new THREE.PointLight(0xffb454, 0, 12, 2);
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
    slot.life = 0.085;
    slot.maxLife = 0.085;
    slot.color.setHex(colorHex);

    this._dir.subVectors(to, from);
    const len = Math.max(0.2, this._dir.length());
    this._dir.divideScalar(len);
    this._mid.addVectors(from, to).multiplyScalar(0.5);
    this._quat.setFromUnitVectors(this._up, this._dir);

    this._dummy.position.copy(this._mid);
    this._dummy.quaternion.copy(this._quat);
    this._dummy.scale.set(1, len, 1);
    this._dummy.updateMatrix();
    this.tracersMesh.setMatrixAt(idx, this._dummy.matrix);
    this.tracersMesh.setColorAt(idx, slot.color);
    this.tracersMesh.instanceMatrix.needsUpdate = true;
    if (this.tracersMesh.instanceColor) this.tracersMesh.instanceColor.needsUpdate = true;

    if (showFlash) {
      this.muzzleLight.position.copy(from);
      this.muzzleLight.color.setHex(colorHex);
      this.muzzleLight.intensity = 7.5;
      this.muzzleLightLife = 0.055;
    }
  }

  public spawnBurst(pos: THREE.Vector3, colorHex: number, count = 8, speed = 5.5, scale = 1.0): void {
    for (let c = 0; c < count; c++) {
      const idx = this.sparkCursor;
      this.sparkCursor = (this.sparkCursor + 1) % this.sparks.length;
      const s = this.sparks[idx];
      s.active = true;
      s.life = 0.28 + Math.random() * 0.25;
      s.maxLife = s.life;
      s.pos.copy(pos);
      const a = Math.random() * Math.PI * 2;
      const up = 0.4 + Math.random() * 1.1;
      const r = (0.3 + Math.random() * 0.9) * speed;
      s.vel.set(Math.cos(a) * r, up * speed * 0.75, Math.sin(a) * r);
      s.scale = scale * (0.65 + Math.random() * 0.85);
      s.color.setHex(colorHex);
      this.sparksMesh.setColorAt(idx, s.color);
    }
    if (this.sparksMesh.instanceColor) this.sparksMesh.instanceColor.needsUpdate = true;
  }

  public spawnAcidPool(x: number, z: number, radius = 2.4, duration = 6.0): void {
    let target = this.acidPools.find((p) => !p.active);
    if (!target) {
      target = this.acidPools[0];
    }
    target.active = true;
    target.life = duration;
    target.maxLife = duration;
    target.pos.set(x, 0.04, z);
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
    onShrapnelDetonate: (pos: THREE.Vector3) => void
  ): void {
    // 1. Muzzle flash decay
    if (this.muzzleLightLife > 0) {
      this.muzzleLightLife -= dt;
      if (this.muzzleLightLife <= 0) {
        this.muzzleLight.intensity = 0;
      }
    }

    // 2. Update tracers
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

    // 3. Update sparks/blood bursts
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
      s.vel.y -= 14.5 * dt;
      s.pos.addScaledVector(s.vel, dt);
      if (s.pos.y < 0.05) {
        s.pos.y = 0.05;
        s.vel.y *= -0.3;
        s.vel.x *= 0.6;
        s.vel.z *= 0.6;
      }
      const k = (s.life / s.maxLife) * s.scale;
      this._dummy.position.copy(s.pos);
      this._dummy.rotation.set(s.life * 6, s.life * 4, 0);
      this._dummy.scale.setScalar(k);
      this._dummy.updateMatrix();
      this.sparksMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (sparkDirty) this.sparksMesh.instanceMatrix.needsUpdate = true;

    // 4. Update corrosive acid pools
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
      const r = p.radius * (0.85 + 0.15 * Math.sin(p.life * 4.5)) * fade;
      this._dummy.position.copy(p.pos);
      this._dummy.rotation.set(0, p.life * 0.5, 0);
      this._dummy.scale.set(r, 1, r);
      this._dummy.updateMatrix();
      this.acidMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (acidDirty) this.acidMesh.instanceMatrix.needsUpdate = true;

    // 5. Update thrown flares & shrapnel lure mines
    let flareDirty = false;
    let activeFlareRef: FlareSlot | null = null;
    for (let i = 0; i < this.flares.length; i++) {
      const f = this.flares[i];
      if (!f.active) continue;
      flareDirty = true;
      f.life -= dt;

      // Ballistic toss arc onto Sector 7 asphalt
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

      // Emit acoustic distraction pulse every 0.8s (28m radius per blueprint!)
      f.emitTimer -= dt;
      if (f.emitTimer <= 0) {
        f.emitTimer = 0.75;
        onFlarePulse(f.pos, f.isShrapnelLure ? 34 : 28, f.isShrapnelLure ? 1.5 : 1.15);
        this.spawnBurst(f.pos, f.isShrapnelLure ? 0xff9922 : 0xff3b2f, 4, 2.8, 0.7);
      }

      if (f.life <= 0) {
        if (f.isShrapnelLure && !f.detonated) {
          f.detonated = true;
          this.spawnBurst(f.pos, 0xff8822, 24, 11.0, 1.8);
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
      this.flareLight.intensity = 6.0 + Math.sin(performance.now() * 0.028) * 2.0;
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
    this.acidMesh.instanceMatrix.needsUpdate = true;
    this.flareMesh.instanceMatrix.needsUpdate = true;
    this.muzzleLight.intensity = 0;
    this.flareLight.intensity = 0;
  }
}
