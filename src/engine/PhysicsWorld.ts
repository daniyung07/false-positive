import * as THREE from 'three';
import RAPIER from '@dimforge/rapier3d-compat';
import { MeshBVH, acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';
import { DEFAULT_ARENA_BOUNDS, type ArenaBounds } from '../world/ArenaTypes';

// Patch Three.js BufferGeometry & Mesh prototypes once for three-mesh-bvh 300+ FPS raycasting
(THREE.BufferGeometry.prototype as unknown as { computeBoundsTree: typeof computeBoundsTree }).computeBoundsTree =
  computeBoundsTree;
(THREE.BufferGeometry.prototype as unknown as { disposeBoundsTree: typeof disposeBoundsTree }).disposeBoundsTree =
  disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

export interface StaticBoxCollider {
  cx: number;
  cy: number;
  cz: number;
  hx: number;
  hy: number;
  hz: number;
  /** Optional Y-axis rotation in radians (matches Three.js Object3D.rotation.y) for exact OBB collision. */
  yaw?: number;
  isWaistHigh?: boolean;
  disabled?: boolean;
  label?: string;
}

interface InternalStaticBox extends StaticBoxCollider {
  _hasYaw: boolean;
  _cosY: number;
  _sinY: number;
  _broadHx: number;
  _broadHz: number;
}

export type PlayerStance = 'stand' | 'crouch' | 'prone';

export interface CoverProbeResult {
  inCover: boolean;
  isWaistHigh: boolean;
  isFullWall: boolean;
  distance: number;
  coverNormal: THREE.Vector3;
  coverTangent: THREE.Vector3;
  hitPoint: THREE.Vector3;
  openCornerDir: -1 | 0 | 1;
}

export interface VaultCheckResult {
  vaulting: boolean;
  vaultHeight: number;
  barrierTopY: number;
  progress: number;
  colliderIndex: number;
}

export interface StaticRaycastHit {
  hit: boolean;
  distance: number;
  point: THREE.Vector3;
  normal: THREE.Vector3;
  mesh: THREE.Mesh | null;
}

type BVHBufferGeometry = THREE.BufferGeometry & {
  boundsTree?: MeshBVH;
  computeBoundsTree?: () => void;
  disposeBoundsTree?: () => void;
};

export class PhysicsWorld {
  public world!: RAPIER.World;
  public playerBody!: RAPIER.RigidBody;
  public playerCollider!: RAPIER.Collider;
  public bvhColliders: THREE.Mesh[] = [];
  public staticBoxes: StaticBoxCollider[] = [];

  private readonly _internalBoxes: InternalStaticBox[] = [];
  private readonly _rapierColliders: Array<RAPIER.Collider | null> = [];
  private readonly _bvhWorldSpheres: THREE.Sphere[] = [];
  private _groundCollider: RAPIER.Collider | null = null;
  private _rapierInitialized = false;
  private _rapierStepAccum = 0;
  private _playerStance: PlayerStance = 'stand';
  private _playerBodyOffsetY = 0.91;

  private readonly _bounds: ArenaBounds = {
    minX: DEFAULT_ARENA_BOUNDS.minX,
    maxX: DEFAULT_ARENA_BOUNDS.maxX,
    minZ: DEFAULT_ARENA_BOUNDS.minZ,
    maxZ: DEFAULT_ARENA_BOUNDS.maxZ
  };
  private _groundHeightFn: (x: number, z: number) => number = () => 0;

  private readonly _raycaster = new THREE.Raycaster();
  private readonly _dir = new THREE.Vector3();
  private readonly _hits: THREE.Intersection[] = [];
  private readonly _normalMat = new THREE.Matrix3();
  private readonly _upDir = new THREE.Vector3(0, 1, 0);
  private readonly _probeOrigin = new THREE.Vector3();
  private readonly _probeDir = new THREE.Vector3();
  private readonly _probeHitLow: StaticRaycastHit = {
    hit: false,
    distance: 0,
    point: new THREE.Vector3(),
    normal: new THREE.Vector3(0, 0, 1),
    mesh: null
  };
  private readonly _probeHitHigh: StaticRaycastHit = {
    hit: false,
    distance: 0,
    point: new THREE.Vector3(),
    normal: new THREE.Vector3(0, 0, 1),
    mesh: null
  };
  private readonly _probeHitCorner: StaticRaycastHit = {
    hit: false,
    distance: 0,
    point: new THREE.Vector3(),
    normal: new THREE.Vector3(0, 0, 1),
    mesh: null
  };

  public async init(): Promise<void> {
    if (!this._rapierInitialized) {
      await RAPIER.init();
      this._rapierInitialized = true;
    }
    this._raycaster.firstHitOnly = true;
    this._createRapierWorld();
  }

  private _createRapierWorld(): void {
    if (this.world) {
      this.world.free();
    }
    this.world = new RAPIER.World({ x: 0, y: -18.0, z: 0 });
    this._rebuildGroundCollider();
  }

  private _rebuildGroundCollider(): void {
    if (!this.world) return;
    if (this._groundCollider) {
      this.world.removeCollider(this._groundCollider, false);
      this._groundCollider = null;
    }
    const halfW = Math.max(100, (this._bounds.maxX - this._bounds.minX) * 0.65);
    const halfD = Math.max(80, (this._bounds.maxZ - this._bounds.minZ) * 0.65);
    const centerX = (this._bounds.minX + this._bounds.maxX) * 0.5;
    const centerZ = (this._bounds.minZ + this._bounds.maxZ) * 0.5;
    const groundDesc = RAPIER.ColliderDesc.cuboid(halfW, 0.5, halfD).setTranslation(centerX, -0.5, centerZ);
    this._groundCollider = this.world.createCollider(groundDesc);
  }

  /** Sets active arena horizontal clamp bounds (replaces hardcoded Sector 7 limits). */
  public setBounds(bounds: ArenaBounds): void {
    this._bounds.minX = bounds.minX;
    this._bounds.maxX = bounds.maxX;
    this._bounds.minZ = bounds.minZ;
    this._bounds.maxZ = bounds.maxZ;
    this._rebuildGroundCollider();
  }

  public getBounds(): Readonly<ArenaBounds> {
    return this._bounds;
  }

  /** Registers an arena-specific ground elevation callback for elevated pads, ramps, and catwalks. */
  public setGroundHeightFn(fn: ((x: number, z: number) => number) | null): void {
    this._groundHeightFn = fn ?? (() => 0);
  }

  public getGroundHeight(x: number, z: number): number {
    return this._groundHeightFn(x, z);
  }

  public createPlayerCapsule(x: number, y: number, z: number): void {
    if (!this.world) return;
    if (this.playerBody) {
      this.world.removeRigidBody(this.playerBody);
    }
    this._playerStance = 'stand';
    this._playerBodyOffsetY = 0.91;
    const bodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(x, y, z);
    this.playerBody = this.world.createRigidBody(bodyDesc);
    const colDesc = RAPIER.ColliderDesc.capsule(0.55, 0.36);
    this.playerCollider = this.world.createCollider(colDesc, this.playerBody);
  }

  /**
   * Adjusts Rapier player capsule height & center offset cleanly per stance without reallocating:
   * - `stand`: 1.82m total height (`halfHeight 0.55`, `radius 0.36`, `offsetY 0.91`)
   * - `crouch`: 1.08m total height (`halfHeight 0.18`, `radius 0.36`, `offsetY 0.54`)
   * - `prone`: 0.48m total height (`halfHeight 0.02`, `radius 0.22`, `offsetY 0.24`)
   */
  public setPlayerCapsuleStance(stance: PlayerStance): void {
    if (stance === this._playerStance && this.playerCollider) return;
    this._playerStance = stance;

    let halfHeight = 0.55;
    let radius = 0.36;
    let offsetY = 0.91;
    if (stance === 'crouch') {
      halfHeight = 0.18;
      radius = 0.36;
      offsetY = 0.54;
    } else if (stance === 'prone') {
      halfHeight = 0.02;
      radius = 0.22;
      offsetY = 0.24;
    }
    this._playerBodyOffsetY = offsetY;

    if (this.playerCollider) {
      this.playerCollider.setHalfHeight(halfHeight);
      this.playerCollider.setRadius(radius);
    }
  }

  private _createRapierBoxCollider(box: StaticBoxCollider): RAPIER.Collider | null {
    if (!this.world || box.disabled) return null;
    const colDesc = RAPIER.ColliderDesc.cuboid(box.hx, box.hy, box.hz).setTranslation(box.cx, box.cy, box.cz);
    if (box.yaw && Math.abs(box.yaw) > 1e-5) {
      const half = box.yaw * 0.5;
      colDesc.setRotation({ x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) });
    }
    return this.world.createCollider(colDesc);
  }

  /**
   * Registers a static AABB or Y-rotated OBB collider and returns its collider index.
   */
  public addStaticBox(box: StaticBoxCollider): number {
    const yaw = box.yaw ?? 0;
    const hasYaw = Math.abs(yaw) > 1e-5;
    const cosY = hasYaw ? Math.cos(yaw) : 1;
    const sinY = hasYaw ? Math.sin(yaw) : 0;
    const entry: InternalStaticBox = {
      ...box,
      yaw,
      disabled: Boolean(box.disabled),
      _hasYaw: hasYaw,
      _cosY: cosY,
      _sinY: sinY,
      _broadHx: hasYaw ? Math.abs(box.hx * cosY) + Math.abs(box.hz * sinY) : box.hx,
      _broadHz: hasYaw ? Math.abs(box.hx * sinY) + Math.abs(box.hz * cosY) : box.hz
    };

    const idx = this._internalBoxes.length;
    this._internalBoxes.push(entry);
    this.staticBoxes.push(entry);
    this._rapierColliders.push(this._createRapierBoxCollider(entry));
    return idx;
  }

  /** Alias for addStaticBox supporting rotated OBB colliders via `yaw`. */
  public addStaticBoxCollider(box: StaticBoxCollider): number {
    return this.addStaticBox(box);
  }

  /** Enables or disables a static box collider (e.g. when a destructible barrel or crate is destroyed). */
  public setStaticBoxDisabled(index: number, disabled: boolean): void {
    const entry = this._internalBoxes[index];
    if (!entry || Boolean(entry.disabled) === disabled) return;
    entry.disabled = disabled;

    if (disabled) {
      const col = this._rapierColliders[index];
      if (col && this.world) {
        this.world.removeCollider(col, false);
        this._rapierColliders[index] = null;
      }
    } else if (!this._rapierColliders[index]) {
      this._rapierColliders[index] = this._createRapierBoxCollider(entry);
    }
  }

  public registerBVHMesh(mesh: THREE.Mesh): void {
    const geom = mesh.geometry as BVHBufferGeometry;
    if (!geom.boundsTree && geom.computeBoundsTree) {
      geom.computeBoundsTree();
    }
    if (!this.bvhColliders.includes(mesh)) {
      if (!geom.boundingSphere) {
        geom.computeBoundingSphere();
      }
      const worldSphere = new THREE.Sphere();
      if (geom.boundingSphere) {
        worldSphere.copy(geom.boundingSphere).applyMatrix4(mesh.matrixWorld);
      } else {
        worldSphere.set(new THREE.Vector3(0, 0, 0), 1e5);
      }
      this.bvhColliders.push(mesh);
      this._bvhWorldSpheres.push(worldSphere);
    }
  }

  public unregisterBVHMesh(mesh: THREE.Mesh, disposeGeometry = false): void {
    const idx = this.bvhColliders.indexOf(mesh);
    if (idx !== -1) {
      this.bvhColliders.splice(idx, 1);
      this._bvhWorldSpheres.splice(idx, 1);
    }
    const geom = mesh.geometry as BVHBufferGeometry | undefined;
    if (geom) {
      if (geom.boundsTree && geom.disposeBoundsTree) {
        geom.disposeBoundsTree();
      }
      if (disposeGeometry) {
        geom.dispose();
      }
    }
  }

  /**
   * Checks whether a circle at `pos` overlaps any active waist-high cover box and computes
   * a smooth parabolic vault lift height (zero heap allocations).
   */
  public checkVaultBarrier(pos: THREE.Vector3, radius: number, outResult?: VaultCheckResult): boolean {
    if (outResult) {
      outResult.vaulting = false;
      outResult.vaultHeight = 0;
      outResult.barrierTopY = 0;
      outResult.progress = 0;
      outResult.colliderIndex = -1;
    }

    let found = false;
    const px = pos.x;
    const pz = pos.z;
    const py = pos.y;

    for (let i = 0; i < this._internalBoxes.length; i++) {
      const b = this._internalBoxes[i];
      if (b.disabled || !b.isWaistHigh) continue;
      if (py > b.cy + b.hy + 0.35 || py + 1.85 < b.cy - b.hy) continue;

      const relX = px - b.cx;
      const relZ = pz - b.cz;
      if (Math.abs(relX) > b._broadHx + radius || Math.abs(relZ) > b._broadHz + radius) continue;

      const lx = b._hasYaw ? relX * b._cosY - relZ * b._sinY : relX;
      const lz = b._hasYaw ? relX * b._sinY + relZ * b._cosY : relZ;

      const clx = lx < -b.hx ? -b.hx : lx > b.hx ? b.hx : lx;
      const clz = lz < -b.hz ? -b.hz : lz > b.hz ? b.hz : lz;
      const ox = lx - clx;
      const oz = lz - clz;
      if (ox * ox + oz * oz < radius * radius) {
        found = true;
        if (outResult) {
          const baseY = b.cy - b.hy;
          const topY = b.cy + b.hy;
          const thinAlongZ = b.hz <= b.hx;
          const halfThick = (thinAlongZ ? b.hz : b.hx) + radius;
          const localAcross = thinAlongZ ? lz : lx;
          const t = Math.max(0, Math.min(1, (localAcross + halfThick) / Math.max(0.01, halfThick * 2)));
          const height = baseY + Math.sin(t * Math.PI) * (topY - baseY + 0.16);
          if (!outResult.vaulting || height > outResult.vaultHeight) {
            outResult.vaulting = true;
            outResult.vaultHeight = height;
            outResult.barrierTopY = topY;
            outResult.progress = t;
            outResult.colliderIndex = i;
          }
        } else {
          return true;
        }
      }
    }

    return found;
  }

  /**
   * Zero-allocation occupancy check testing whether a horizontal circle at `(x, y, z)`
   * is outside arena bounds (inset by `radius`) or overlaps any active static collider.
   */
  public isCircleBlocked(
    x: number,
    y: number,
    z: number,
    radius: number,
    ignoreWaistHigh = false
  ): boolean {
    const bnd = this._bounds;
    if (
      x < bnd.minX + radius ||
      x > bnd.maxX - radius ||
      z < bnd.minZ + radius ||
      z > bnd.maxZ - radius
    ) {
      return true;
    }

    const rSq = radius * radius;
    const boxes = this._internalBoxes;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (b.disabled) continue;
      if (ignoreWaistHigh && b.isWaistHigh) continue;
      if (y > b.cy + b.hy + 0.1) continue;
      if (y + 1.85 < b.cy - b.hy) continue;

      const relX = x - b.cx;
      const relZ = z - b.cz;
      if (Math.abs(relX) > b._broadHx + radius || Math.abs(relZ) > b._broadHz + radius) continue;

      const lx = b._hasYaw ? relX * b._cosY - relZ * b._sinY : relX;
      const lz = b._hasYaw ? relX * b._sinY + relZ * b._cosY : relZ;

      const clx = lx < -b.hx ? -b.hx : lx > b.hx ? b.hx : lx;
      const clz = lz < -b.hz ? -b.hz : lz > b.hz ? b.hz : lz;
      const ox = lx - clx;
      const oz = lz - clz;
      if (ox * ox + oz * oz < rSq) {
        return true;
      }
    }

    return false;
  }

  /**
   * Resolves horizontal capsule collision cleanly against all static AABB + rotated OBB boxes
   * and dynamic arena bounds using 2 solver passes to prevent corner push-back. Zero heap allocations.
   * When `canVaultWaistHigh` is true and `outVaultInfo` is supplied, populates smooth parabolic
   * vault elevation data over waist-high cover.
   */
  public resolveCircleMovement(
    pos: THREE.Vector3,
    dx: number,
    dz: number,
    radius: number,
    canVaultWaistHigh = false,
    outVaultInfo?: VaultCheckResult
  ): void {
    let nx = pos.x + dx;
    let nz = pos.z + dz;

    if (outVaultInfo) {
      outVaultInfo.vaulting = false;
      outVaultInfo.vaultHeight = 0;
      outVaultInfo.barrierTopY = 0;
      outVaultInfo.progress = 0;
      outVaultInfo.colliderIndex = -1;
    }

    // Clamp against active arena bounds
    const bnd = this._bounds;
    if (nx < bnd.minX) nx = bnd.minX;
    if (nx > bnd.maxX) nx = bnd.maxX;
    if (nz < bnd.minZ) nz = bnd.minZ;
    if (nz > bnd.maxZ) nz = bnd.maxZ;

    const py = pos.y;
    const rSq = radius * radius;
    const boxes = this._internalBoxes;
    const boxCount = boxes.length;

    for (let pass = 0; pass < 2; pass++) {
      let anySolidHit = false;
      for (let i = 0; i < boxCount; i++) {
        const b = boxes[i];
        if (b.disabled) continue;
        // Standing above elevated platform / watchtower OR walking cleanly beneath overhead bridge/catwalk
        if (py > b.cy + b.hy + 0.1) continue;
        if (py + 1.85 < b.cy - b.hy) continue;

        // Fast broadphase AABB reject (zero trig!)
        const relX = nx - b.cx;
        const relZ = nz - b.cz;
        if (Math.abs(relX) > b._broadHx + radius || Math.abs(relZ) > b._broadHz + radius) continue;

        // Transform circle center into box local frame (identity for axis-aligned boxes)
        let lx = b._hasYaw ? relX * b._cosY - relZ * b._sinY : relX;
        let lz = b._hasYaw ? relX * b._sinY + relZ * b._cosY : relZ;

        const clx = lx < -b.hx ? -b.hx : lx > b.hx ? b.hx : lx;
        const clz = lz < -b.hz ? -b.hz : lz > b.hz ? b.hz : lz;
        const ox = lx - clx;
        const oz = lz - clz;
        const distSq = ox * ox + oz * oz;

        if (distSq >= rSq) continue;

        if (canVaultWaistHigh && b.isWaistHigh && b.cy + b.hy - py <= 1.38) {
          if (pass === 0 && outVaultInfo) {
            const baseY = b.cy - b.hy;
            const topY = b.cy + b.hy;
            const thinAlongZ = b.hz <= b.hx;
            const halfThick = (thinAlongZ ? b.hz : b.hx) + radius;
            const localAcross = thinAlongZ ? lz : lx;
            const t = Math.max(0, Math.min(1, (localAcross + halfThick) / Math.max(0.01, halfThick * 2)));
            const height = baseY + Math.sin(t * Math.PI) * (topY - baseY + 0.16);
            if (!outVaultInfo.vaulting || height > outVaultInfo.vaultHeight) {
              outVaultInfo.vaulting = true;
              outVaultInfo.vaultHeight = height;
              outVaultInfo.barrierTopY = topY;
              outVaultInfo.progress = t;
              outVaultInfo.colliderIndex = i;
            }
          }
          continue;
        }

        anySolidHit = true;
        if (distSq > 1e-8) {
          // Smooth radial push-out off edges & corners
          const invDist = radius / Math.sqrt(distSq);
          lx = clx + ox * invDist;
          lz = clz + oz * invDist;
        } else {
          // Circle center is inside the box: push to nearest face
          const penLeft = lx + b.hx + radius;
          const penRight = b.hx + radius - lx;
          const penBack = lz + b.hz + radius;
          const penFront = b.hz + radius - lz;
          const minPen = Math.min(penLeft, penRight, penBack, penFront);
          if (minPen === penLeft) lx = -b.hx - radius;
          else if (minPen === penRight) lx = b.hx + radius;
          else if (minPen === penBack) lz = -b.hz - radius;
          else lz = b.hz + radius;
        }

        // Transform resolved local coordinates back to world space
        if (b._hasYaw) {
          nx = b.cx + lx * b._cosY + lz * b._sinY;
          nz = b.cz - lx * b._sinY + lz * b._cosY;
        } else {
          nx = b.cx + lx;
          nz = b.cz + lz;
        }
      }
      if (!anySolidHit) break;
    }

    // Re-clamp final position inside arena boundaries
    if (nx < bnd.minX) nx = bnd.minX;
    if (nx > bnd.maxX) nx = bnd.maxX;
    if (nz < bnd.minZ) nz = bnd.minZ;
    if (nz > bnd.maxZ) nz = bnd.maxZ;

    pos.x = nx;
    pos.z = nz;
  }

  public syncPlayerBody(pos: THREE.Vector3): void {
    if (this.playerBody) {
      this.playerBody.setNextKinematicTranslation({
        x: pos.x,
        y: pos.y + this._playerBodyOffsetY,
        z: pos.z
      });
    }
  }

  public step(dt: number): void {
    if (!this.world) return;
    // All actor movement uses analytic OBB resolution and bullets/LOS use three-mesh-bvh;
    // when Rapier holds only kinematic/static colliders, step WASM cleanly at 20 Hz (~70% less bridge overhead).
    this._rapierStepAccum += Math.min(dt, 0.05);
    if (this._rapierStepAccum < 0.05) return;
    this.world.timestep = Math.min(this._rapierStepAccum, 0.06);
    this._rapierStepAccum = 0;
    this.world.step();
  }

  /**
   * Fast sphere-broadphase + BVH-accelerated static environment raycast (zero heap allocations).
   * Skips distant barrel/crate proxies in ~10ns and progressively shrinks raycaster.far as closer hits are found.
   */
  public raycastStatic(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    maxDistance: number,
    outPoint?: THREE.Vector3
  ): number {
    const raycaster = this._raycaster;
    raycaster.near = 0.05;
    raycaster.far = maxDistance;
    raycaster.set(origin, direction);

    const colliders = this.bvhColliders;
    const spheres = this._bvhWorldSpheres;
    const count = colliders.length;
    const ox = origin.x;
    const oy = origin.y;
    const oz = origin.z;
    const dx = direction.x;
    const dy = direction.y;
    const dz = direction.z;

    let bestDist = maxDistance;
    let bestHit: THREE.Intersection | null = null;
    this._hits.length = 0;

    for (let i = 0; i < count; i++) {
      const sph = spheres[i];
      if (sph) {
        const sc = sph.center;
        const sr = sph.radius;
        const ex = sc.x - ox;
        const ey = sc.y - oy;
        const ez = sc.z - oz;
        const proj = ex * dx + ey * dy + ez * dz;
        if (proj + sr < 0.05 || proj - sr > bestDist) continue;
        const perpSq = ex * ex + ey * ey + ez * ez - proj * proj;
        if (perpSq > sr * sr) continue;
      }

      const startLen = this._hits.length;
      colliders[i].raycast(raycaster, this._hits);
      for (let h = startLen; h < this._hits.length; h++) {
        const hit = this._hits[h];
        if (hit.distance < bestDist && hit.distance >= 0.05) {
          bestDist = hit.distance;
          bestHit = hit;
          raycaster.far = bestDist;
        }
      }
    }

    if (bestHit) {
      if (outPoint) outPoint.copy(bestHit.point);
      return bestDist;
    }
    return maxDistance;
  }

  /**
   * Zero-allocation detailed static BVH raycast populating hit point, world-space surface normal,
   * and hit mesh (for flare/mine wall bounces, surface decals, and destructible prop hits).
   */
  public raycastStaticDetailed(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    maxDistance: number,
    outHit: StaticRaycastHit
  ): boolean {
    const raycaster = this._raycaster;
    raycaster.near = 0.05;
    raycaster.far = maxDistance;
    raycaster.set(origin, direction);

    const colliders = this.bvhColliders;
    const spheres = this._bvhWorldSpheres;
    const count = colliders.length;
    const ox = origin.x;
    const oy = origin.y;
    const oz = origin.z;
    const dx = direction.x;
    const dy = direction.y;
    const dz = direction.z;

    let bestDist = maxDistance;
    let bestHit: THREE.Intersection | null = null;
    this._hits.length = 0;

    for (let i = 0; i < count; i++) {
      const sph = spheres[i];
      if (sph) {
        const sc = sph.center;
        const sr = sph.radius;
        const ex = sc.x - ox;
        const ey = sc.y - oy;
        const ez = sc.z - oz;
        const proj = ex * dx + ey * dy + ez * dz;
        if (proj + sr < 0.05 || proj - sr > bestDist) continue;
        const perpSq = ex * ex + ey * ey + ez * ez - proj * proj;
        if (perpSq > sr * sr) continue;
      }

      const startLen = this._hits.length;
      colliders[i].raycast(raycaster, this._hits);
      for (let h = startLen; h < this._hits.length; h++) {
        const hit = this._hits[h];
        if (hit.distance < bestDist && hit.distance >= 0.05) {
          bestDist = hit.distance;
          bestHit = hit;
          raycaster.far = bestDist;
        }
      }
    }

    if (bestHit) {
      outHit.hit = true;
      outHit.distance = bestDist;
      outHit.point.copy(bestHit.point);
      outHit.mesh = bestHit.object as THREE.Mesh;
      if (bestHit.face) {
        this._normalMat.getNormalMatrix(bestHit.object.matrixWorld);
        outHit.normal.copy(bestHit.face.normal).applyMatrix3(this._normalMat).normalize();
      } else {
        outHit.normal.set(0, 1, 0);
      }
      return true;
    }
    outHit.hit = false;
    outHit.distance = maxDistance;
    outHit.mesh = null;
    return false;
  }

  /**
   * Zero-allocation BVH + static collider ceiling clearance check before rising from prone or crouch.
   */
  public hasOverheadClearance(pos: THREE.Vector3, targetHeight: number): boolean {
    const startY = pos.y + 0.2;
    const neededDist = Math.max(0.1, targetHeight - 0.16);
    this._probeOrigin.set(pos.x, startY, pos.z);
    const hitDist = this.raycastStatic(this._probeOrigin, this._upDir, neededDist);
    if (hitDist < neededDist - 0.02) {
      return false;
    }

    const r = 0.26;
    const rSq = r * r;
    const minCeilY = pos.y + 0.26;
    const maxCeilY = pos.y + targetHeight - 0.04;
    const boxes = this._internalBoxes;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (b.disabled) continue;
      const boxBottom = b.cy - b.hy;
      if (boxBottom <= minCeilY || boxBottom >= maxCeilY) continue;
      if (b.cy + b.hy <= minCeilY) continue;

      const relX = pos.x - b.cx;
      const relZ = pos.z - b.cz;
      if (Math.abs(relX) > b._broadHx + r || Math.abs(relZ) > b._broadHz + r) continue;

      const lx = b._hasYaw ? relX * b._cosY - relZ * b._sinY : relX;
      const lz = b._hasYaw ? relX * b._sinY + relZ * b._cosY : relZ;
      const clx = lx < -b.hx ? -b.hx : lx > b.hx ? b.hx : lx;
      const clz = lz < -b.hz ? -b.hz : lz > b.hz ? b.hz : lz;
      const ox = lx - clx;
      const oz = lz - clz;
      if (ox * ox + oz * oz < rSq) {
        return false;
      }
    }
    return true;
  }

  /**
   * Zero-allocation check for a vaultable waist-high barrier right in front of the player.
   */
  public hasWaistHighBarrierAhead(
    pos: THREE.Vector3,
    dirX: number,
    dirZ: number,
    checkDist = 0.82,
    radius = 0.44
  ): boolean {
    const len = Math.hypot(dirX, dirZ);
    if (len < 1e-4) return false;
    const ux = dirX / len;
    const uz = dirZ / len;
    const nx = pos.x + ux * checkDist;
    const nz = pos.z + uz * checkDist;
    const py = pos.y;
    const rSq = radius * radius;
    const boxes = this._internalBoxes;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (b.disabled || !b.isWaistHigh) continue;
      const topY = b.cy + b.hy;
      const baseY = b.cy - b.hy;
      // Only vault railings/barriers whose top sits cleanly within jump/vault reach of the player's current elevation
      if (py > topY + 0.14 || py + 1.45 < baseY || topY - py > 1.38) continue;
      const relX = nx - b.cx;
      const relZ = nz - b.cz;
      if (Math.abs(relX) > b._broadHx + radius || Math.abs(relZ) > b._broadHz + radius) continue;
      const lx = b._hasYaw ? relX * b._cosY - relZ * b._sinY : relX;
      const lz = b._hasYaw ? relX * b._sinY + relZ * b._cosY : relZ;
      const clx = lx < -b.hx ? -b.hx : lx > b.hx ? b.hx : lx;
      const clz = lz < -b.hz ? -b.hz : lz > b.hz ? b.hz : lz;
      const ox = lx - clx;
      const oz = lz - clz;
      if (ox * ox + oz * oz < rSq) {
        return true;
      }
    }
    return false;
  }

  /**
   * Zero-allocation cover & corner-peek probe using `raycastStaticDetailed` at 0.65m and 1.20m
   * within 0.95m around the player. Populates `out` and returns `true` when cover is found.
   */
  public probeCoverState(
    pos: THREE.Vector3,
    forward: THREE.Vector3,
    right: THREE.Vector3,
    out: CoverProbeResult
  ): boolean {
    out.inCover = false;
    out.isWaistHigh = false;
    out.isFullWall = false;
    out.distance = 99;
    out.coverNormal.set(0, 0, 1);
    out.coverTangent.set(1, 0, 0);
    out.hitPoint.copy(pos);
    out.openCornerDir = 0;

    const fx = forward.x;
    const fz = forward.z;
    const fLen = Math.hypot(fx, fz);
    if (fLen < 1e-4) return false;
    const ufx = fx / fLen;
    const ufz = fz / fLen;

    const rx = right.x;
    const rz = right.z;
    const rLen = Math.hypot(rx, rz);
    const urx = rLen > 1e-4 ? rx / rLen : -ufz;
    const urz = rLen > 1e-4 ? rz / rLen : ufx;

    const maxProbeDist = 0.95;
    let bestScore = Infinity;
    let bestLowValid = false;
    let bestHighValid = false;
    let bestDist = maxProbeDist;
    let bestNx = 0;
    let bestNz = 1;
    let bestHitX = pos.x;
    let bestHitY = pos.y + 0.65;
    let bestHitZ = pos.z;

    for (let dirIdx = 0; dirIdx < 4; dirIdx++) {
      let dx = ufx;
      let dz = ufz;
      if (dirIdx === 1) {
        dx = -urx;
        dz = -urz;
      } else if (dirIdx === 2) {
        dx = urx;
        dz = urz;
      } else if (dirIdx === 3) {
        dx = -ufx;
        dz = -ufz;
      }
      this._probeDir.set(dx, 0, dz);

      this._probeOrigin.set(pos.x, pos.y + 0.65, pos.z);
      const lowHit = this.raycastStaticDetailed(this._probeOrigin, this._probeDir, maxProbeDist, this._probeHitLow);
      const lowValid = lowHit && Math.abs(this._probeHitLow.normal.y) <= 0.65;

      this._probeOrigin.set(pos.x, pos.y + 1.2, pos.z);
      const highHit = this.raycastStaticDetailed(this._probeOrigin, this._probeDir, maxProbeDist, this._probeHitHigh);
      const highValid = highHit && Math.abs(this._probeHitHigh.normal.y) <= 0.65;

      if (!lowValid && !highValid) continue;

      const useHigh =
        highValid && (!lowValid || this._probeHitHigh.distance <= this._probeHitLow.distance + 0.08);
      const chosen = useHigh ? this._probeHitHigh : this._probeHitLow;
      // Favor forward-facing cover slightly over side/rear walls
      const score = chosen.distance + (dirIdx === 0 ? 0 : dirIdx === 3 ? 0.14 : 0.08);
      if (score < bestScore) {
        bestScore = score;
        bestLowValid = lowValid;
        bestHighValid = highValid;
        bestDist = chosen.distance;
        bestHitX = chosen.point.x;
        bestHitY = chosen.point.y;
        bestHitZ = chosen.point.z;

        let nx = chosen.normal.x;
        let nz = chosen.normal.z;
        const nLen = Math.hypot(nx, nz);
        if (nLen > 1e-4) {
          nx /= nLen;
          nz /= nLen;
        } else {
          nx = -dx;
          nz = -dz;
        }
        // Ensure normal points FROM cover surface TOWARD player
        if (nx * dx + nz * dz > 0) {
          nx = -nx;
          nz = -nz;
        }
        bestNx = nx;
        bestNz = nz;
      }
    }

    if (bestScore === Infinity) {
      return false;
    }

    out.inCover = true;
    out.isFullWall = bestHighValid;
    out.isWaistHigh = bestLowValid && !bestHighValid;
    out.distance = bestDist;
    out.coverNormal.set(bestNx, 0, bestNz);
    out.hitPoint.set(bestHitX, bestHitY, bestHitZ);

    // Orient tangent along the wall so -1 = screen-left and +1 = screen-right
    let tx = -bestNz;
    let tz = bestNx;
    if (tx * urx + tz * urz < 0) {
      tx = -tx;
      tz = -tz;
    }
    out.coverTangent.set(tx, 0, tz);

    // Probe left & right corner edges along wall tangent to enable corner-peek assist
    const cornerY = pos.y + (bestHighValid ? 1.15 : 0.65);
    const cornerStep = 0.62;
    this._probeDir.set(-bestNx, 0, -bestNz);

    this._probeOrigin.set(pos.x - tx * cornerStep, cornerY, pos.z - tz * cornerStep);
    const leftBlocked =
      this.raycastStaticDetailed(this._probeOrigin, this._probeDir, 0.98, this._probeHitCorner) &&
      Math.abs(this._probeHitCorner.normal.y) <= 0.65;

    this._probeOrigin.set(pos.x + tx * cornerStep, cornerY, pos.z + tz * cornerStep);
    const rightBlocked =
      this.raycastStaticDetailed(this._probeOrigin, this._probeDir, 0.98, this._probeHitCorner) &&
      Math.abs(this._probeHitCorner.normal.y) <= 0.65;

    if (!leftBlocked && rightBlocked) {
      out.openCornerDir = -1;
    } else if (!rightBlocked && leftBlocked) {
      out.openCornerDir = 1;
    } else {
      out.openCornerDir = 0;
    }

    return true;
  }

  public hasLineOfSight(from: THREE.Vector3, to: THREE.Vector3): boolean {
    this._dir.subVectors(to, from);
    const dist = this._dir.length();
    if (dist < 0.25) return true;
    this._dir.divideScalar(dist);
    const hitDist = this.raycastStatic(from, this._dir, dist - 0.15);
    return hitDist >= dist - 0.25;
  }

  /**
   * Disposes all BVH boundsTrees, clears static colliders, resets bounds/height callbacks,
   * and cleanly recreates the Rapier WASM world for leak-free arena swaps.
   */
  public reset(): void {
    this._disposeAllBVHTrees();
    this.bvhColliders.length = 0;
    this._bvhWorldSpheres.length = 0;
    this.staticBoxes.length = 0;
    this._internalBoxes.length = 0;
    this._rapierColliders.length = 0;
    this._groundCollider = null;
    this._rapierStepAccum = 0;
    this._playerStance = 'stand';
    this._playerBodyOffsetY = 0.91;
    this.playerBody = undefined!;
    this.playerCollider = undefined!;

    this._bounds.minX = DEFAULT_ARENA_BOUNDS.minX;
    this._bounds.maxX = DEFAULT_ARENA_BOUNDS.maxX;
    this._bounds.minZ = DEFAULT_ARENA_BOUNDS.minZ;
    this._bounds.maxZ = DEFAULT_ARENA_BOUNDS.maxZ;
    this._groundHeightFn = () => 0;

    if (this._rapierInitialized) {
      this._createRapierWorld();
    }
  }

  /**
   * Permanently releases all BVH boundsTrees and frees the Rapier WASM world.
   */
  public dispose(): void {
    this._disposeAllBVHTrees();
    this.bvhColliders.length = 0;
    this._bvhWorldSpheres.length = 0;
    this.staticBoxes.length = 0;
    this._internalBoxes.length = 0;
    this._rapierColliders.length = 0;
    this._groundCollider = null;
    this._rapierStepAccum = 0;
    this.playerBody = undefined!;
    this.playerCollider = undefined!;
    if (this.world) {
      this.world.free();
      this.world = undefined!;
    }
  }

  private _disposeAllBVHTrees(): void {
    for (let i = 0; i < this.bvhColliders.length; i++) {
      const geom = this.bvhColliders[i]?.geometry as BVHBufferGeometry | undefined;
      if (geom?.boundsTree && geom.disposeBoundsTree) {
        geom.disposeBoundsTree();
      }
    }
  }
}
