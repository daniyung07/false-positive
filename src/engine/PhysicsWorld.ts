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

export interface SmokeCloudSlot {
  active: boolean;
  x: number;
  y: number;
  z: number;
  radius: number;
  remainingSec: number;
  durationSec: number;
}

type BVHBufferGeometry = THREE.BufferGeometry & {
  boundsTree?: MeshBVH;
  computeBoundsTree?: () => void;
  disposeBoundsTree?: () => void;
};

export class PhysicsWorld {
  private static readonly MAX_SMOKE_CLOUDS = 8;
  private static readonly SPATIAL_CELL_M = 24.0;
  private static readonly SPATIAL_HASH_THRESHOLD = 64;

  public world!: RAPIER.World;
  public playerBody!: RAPIER.RigidBody;
  public playerCollider!: RAPIER.Collider;
  public bvhColliders: THREE.Mesh[] = [];
  public staticBoxes: StaticBoxCollider[] = [];

  private readonly _internalBoxes: InternalStaticBox[] = [];
  private readonly _spatialGrid = new Map<number, number[]>();
  private _queryIndices = new Int32Array(256);
  private _queryStampArr = new Int32Array(512);
  private _queryStamp = 1;
  private readonly _rapierColliders: Array<RAPIER.Collider | null> = [];
  private readonly _bvhWorldSpheres: THREE.Sphere[] = [];
  private _groundCollider: RAPIER.Collider | null = null;
  private _heightfieldData: {
    nrows: number;
    ncols: number;
    heights: Float32Array;
    scale: { x: number; y: number; z: number };
    centerX: number;
    centerZ: number;
  } | null = null;
  private _rapierInitialized = false;
  private _rapierStepAccum = 0;
  private _playerStance: PlayerStance = 'stand';
  private _playerStanceHeightM = 1.82;
  private _playerBodyOffsetY = 0.91;
  private _lastPlayerX = 0;
  private _lastPlayerY = 0;
  private _lastPlayerZ = 0;
  private _hasPlayerPos = false;
  private readonly _kinematicTarget = { x: 0, y: 0, z: 0 };

  private readonly _smokeClouds: SmokeCloudSlot[] = Array.from(
    { length: PhysicsWorld.MAX_SMOKE_CLOUDS },
    () => ({
      active: false,
      x: 0,
      y: 0,
      z: 0,
      radius: 0,
      remainingSec: 0,
      durationSec: 0
    })
  );
  private _activeSmokeCloudCount = 0;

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
    if (this._heightfieldData) {
      const d = this._heightfieldData;
      const hfDesc = RAPIER.ColliderDesc.heightfield(
        d.nrows,
        d.ncols,
        d.heights,
        d.scale
      ).setTranslation(d.centerX, 0, d.centerZ);
      this._groundCollider = this.world.createCollider(hfDesc);
      return;
    }
    const halfW = Math.max(100, (this._bounds.maxX - this._bounds.minX) * 0.65);
    const halfD = Math.max(80, (this._bounds.maxZ - this._bounds.minZ) * 0.65);
    const centerX = (this._bounds.minX + this._bounds.maxX) * 0.5;
    const centerZ = (this._bounds.minZ + this._bounds.maxZ) * 0.5;
    const groundDesc = RAPIER.ColliderDesc.cuboid(halfW, 0.5, halfD).setTranslation(centerX, -0.5, centerZ);
    this._groundCollider = this.world.createCollider(groundDesc);
  }

  /**
   * Installs a column-major Rapier heightfield collider replacing the flat ground cuboid.
   * Note: in `@dimforge/rapier3d-compat`, `row` indexes local Z and `col` indexes local X:
   * `heights[row + col * (nrows + 1)]`.
   */
  public setHeightfieldCollider(data: {
    nrows: number;
    ncols: number;
    heights: Float32Array;
    scale: { x: number; y: number; z: number };
    centerX: number;
    centerZ: number;
  }): void {
    this._heightfieldData = {
      nrows: data.nrows,
      ncols: data.ncols,
      heights: new Float32Array(data.heights),
      scale: { x: data.scale.x, y: data.scale.y, z: data.scale.z },
      centerX: data.centerX,
      centerZ: data.centerZ
    };
    this._rebuildGroundCollider();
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
    this._playerStanceHeightM = 1.82;
    this._playerBodyOffsetY = 0.91;
    this._lastPlayerX = x;
    this._lastPlayerY = y - this._playerBodyOffsetY;
    this._lastPlayerZ = z;
    this._hasPlayerPos = true;
    const bodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(x, y, z);
    this.playerBody = this.world.createRigidBody(bodyDesc);
    const colDesc = RAPIER.ColliderDesc.capsule(0.55, 0.36);
    this.playerCollider = this.world.createCollider(colDesc, this.playerBody);
  }

  /**
   * Resizes the active Rapier player capsule & analytic collision height cleanly per stance
   * without teleporting the player through the floor:
   * - Standing `1.82m`: `halfHeight 0.55`, `radius 0.36`, `offsetY 0.91`
   * - Crouch   `1.08m`: `halfHeight 0.18`, `radius 0.36`, `offsetY 0.54`
   * - Prone    `0.48m`: `halfHeight 0.02`, `radius 0.22`, `offsetY 0.24`
   */
  public setPlayerStanceHeight(heightM: number): void {
    const clampedH = Math.max(0.42, Math.min(2.1, Number.isFinite(heightM) ? heightM : 1.82));
    if (Math.abs(clampedH - this._playerStanceHeightM) < 0.005 && this.playerCollider) {
      return;
    }

    let stance: PlayerStance = 'stand';
    let radius = 0.36;
    if (clampedH <= 0.65) {
      stance = 'prone';
      radius = Math.max(0.18, Math.min(0.24, clampedH * 0.458333));
    } else if (clampedH <= 1.35) {
      stance = 'crouch';
      radius = Math.min(0.36, clampedH * 0.44);
    } else {
      stance = 'stand';
      radius = 0.36;
    }
    const halfHeight = Math.max(0.01, clampedH * 0.5 - radius);
    const offsetY = halfHeight + radius;

    this._playerStance = stance;
    this._playerStanceHeightM = clampedH;
    this._playerBodyOffsetY = offsetY;

    if (this.playerCollider) {
      this.playerCollider.setHalfHeight(halfHeight);
      this.playerCollider.setRadius(radius);
    }
    if (this.playerBody && this._hasPlayerPos) {
      this._kinematicTarget.x = this._lastPlayerX;
      this._kinematicTarget.y = this._lastPlayerY + offsetY;
      this._kinematicTarget.z = this._lastPlayerZ;
      this.playerBody.setNextKinematicTranslation(this._kinematicTarget);
    }
  }

  public getPlayerStanceHeight(): number {
    return this._playerStanceHeightM;
  }

  /**
   * Adjusts Rapier player capsule height & center offset cleanly per stance without reallocating.
   */
  public setPlayerCapsuleStance(stance: PlayerStance): void {
    if (stance === this._playerStance && this.playerCollider) return;
    this.setPlayerStanceHeight(stance === 'prone' ? 0.48 : stance === 'crouch' ? 1.08 : 1.82);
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
    if (idx >= this._queryStampArr.length) {
      this._queryStampArr = new Int32Array(this._queryStampArr.length * 2);
      this._queryStamp = 1;
    }
    if (idx >= this._queryIndices.length && this._queryIndices.length < 4096) {
      this._queryIndices = new Int32Array(Math.min(4096, this._queryIndices.length * 2));
    }
    this._insertBoxIntoSpatialGrid(idx, entry);
    return idx;
  }

  private _insertBoxIntoSpatialGrid(idx: number, b: InternalStaticBox): void {
    const inv = 1 / PhysicsWorld.SPATIAL_CELL_M;
    const minCx = Math.floor((b.cx - b._broadHx) * inv);
    const maxCx = Math.floor((b.cx + b._broadHx) * inv);
    const minCz = Math.floor((b.cz - b._broadHz) * inv);
    const maxCz = Math.floor((b.cz + b._broadHz) * inv);
    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cz = minCz; cz <= maxCz; cz++) {
        const key = ((cx + 512) << 12) | ((cz + 512) & 0xfff);
        let cell = this._spatialGrid.get(key);
        if (!cell) {
          cell = [];
          this._spatialGrid.set(key, cell);
        }
        cell.push(idx);
      }
    }
  }

  /**
   * Zero-allocation 2D spatial hash broadphase query returning the count of unique candidate
   * static box indices written into `this._queryIndices`.
   */
  private _querySpatialBoxes(x: number, z: number, radius: number): number {
    let stamp = this._queryStamp + 1;
    if (stamp >= 0x3fffffff) {
      this._queryStampArr.fill(0);
      stamp = 1;
    }
    this._queryStamp = stamp;

    const inv = 1 / PhysicsWorld.SPATIAL_CELL_M;
    const minCx = Math.floor((x - radius) * inv);
    const maxCx = Math.floor((x + radius) * inv);
    const minCz = Math.floor((z - radius) * inv);
    const maxCz = Math.floor((z + radius) * inv);

    let count = 0;
    const stamps = this._queryStampArr;
    const out = this._queryIndices;
    const maxOut = out.length;

    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cz = minCz; cz <= maxCz; cz++) {
        const cell = this._spatialGrid.get(((cx + 512) << 12) | ((cz + 512) & 0xfff));
        if (!cell) continue;
        for (let k = 0; k < cell.length; k++) {
          const idx = cell[k];
          if (stamps[idx] !== stamp) {
            stamps[idx] = stamp;
            if (count < maxOut) {
              out[count++] = idx;
            }
          }
        }
      }
    }
    return count;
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
   * Checks whether a circle at `pos` overlaps the vaultable broad span of any active waist-high cover box
   * (rejecting narrow end-caps so brushing ends never triggers a vertical pop) and computes a smooth
   * surface-clamped parabolic vault lift height (zero heap allocations).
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

    const useSpatial = this._internalBoxes.length > PhysicsWorld.SPATIAL_HASH_THRESHOLD;
    const iterCount = useSpatial ? this._querySpatialBoxes(px, pz, radius + 0.25) : this._internalBoxes.length;
    const queryIdx = this._queryIndices;

    for (let qi = 0; qi < iterCount; qi++) {
      const i = useSpatial ? queryIdx[qi] : qi;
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
        const thinAlongZ = b.hz <= b.hx;
        const halfThin = thinAlongZ ? b.hz : b.hx;
        const halfLong = thinAlongZ ? b.hx : b.hz;
        const isElongated = halfLong > halfThin + 0.08;
        let useZAsAcross = thinAlongZ;
        if (isElongated) {
          const localAlong = thinAlongZ ? lx : lz;
          if (Math.abs(localAlong) > halfLong) continue;
        } else {
          useZAsAcross = Math.abs(lz) * b.hx >= Math.abs(lx) * b.hz;
          const localAlong = useZAsAcross ? lx : lz;
          const spanHalf = useZAsAcross ? b.hx : b.hz;
          if (Math.abs(localAlong) > spanHalf + radius * 0.15) continue;
        }

        found = true;
        if (outResult) {
          const baseY = b.cy - b.hy;
          const topY = b.cy + b.hy;
          const halfThick = (useZAsAcross ? b.hz : b.hx) + radius;
          const localAcross = useZAsAcross ? lz : lx;
          const t = Math.max(0, Math.min(1, (localAcross + halfThick) / Math.max(0.01, halfThick * 2)));
          const groundHere = this.getGroundHeight(px, pz);
          const smoothBaseY = Math.abs(baseY - groundHere) <= 0.45 ? groundHere : baseY;
          const arcPeak = Math.max(0.08, topY - smoothBaseY + 0.16);
          const height = Math.max(smoothBaseY, Math.min(topY + 0.16, smoothBaseY + Math.sin(t * Math.PI) * arcPeak));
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
    ignoreWaistHigh = false,
    actorHeightM = 1.85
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
    const useSpatial = boxes.length > PhysicsWorld.SPATIAL_HASH_THRESHOLD;
    const iterCount = useSpatial ? this._querySpatialBoxes(x, z, radius + 0.25) : boxes.length;
    const queryIdx = this._queryIndices;

    for (let qi = 0; qi < iterCount; qi++) {
      const i = useSpatial ? queryIdx[qi] : qi;
      const b = boxes[i];
      if (b.disabled) continue;
      if (ignoreWaistHigh && b.isWaistHigh) continue;
      if (y > b.cy + b.hy + 0.1) continue;
      if (y + actorHeightM < b.cy - b.hy) continue;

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
   * and dynamic arena bounds using up to 3 solver passes (early-breaking when clear) to prevent
   * corner push-back, vault end-cap vertical pops, and sideways wall teleports. Zero heap allocations.
   * When `canVaultWaistHigh` is true and `outVaultInfo` is supplied, populates smooth surface-clamped
   * parabolic vault elevation data over waist-high cover and uses the active player stance height.
   */
  public resolveCircleMovement(
    pos: THREE.Vector3,
    dx: number,
    dz: number,
    radius: number,
    canVaultWaistHigh = false,
    outVaultInfo?: VaultCheckResult,
    actorHeightM?: number
  ): void {
    const prevX = pos.x;
    const prevZ = pos.z;
    let nx = prevX + dx;
    let nz = prevZ + dz;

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
    const actorH = actorHeightM ?? (outVaultInfo !== undefined ? this._playerStanceHeightM : 1.85);
    const rSq = radius * radius;
    const boxes = this._internalBoxes;
    const boxCount = boxes.length;
    const useSpatial = boxCount > PhysicsWorld.SPATIAL_HASH_THRESHOLD;
    const queryIdx = this._queryIndices;

    for (let pass = 0; pass < 3; pass++) {
      let anySolidHit = false;
      const iterCount = useSpatial ? this._querySpatialBoxes(nx, nz, radius + 0.6) : boxCount;
      for (let qi = 0; qi < iterCount; qi++) {
        const i = useSpatial ? queryIdx[qi] : qi;
        const b = boxes[i];
        if (b.disabled) continue;
        // Standing above elevated platform / watchtower OR walking/crouching/crawling cleanly beneath overhead bridge/catwalk
        if (py > b.cy + b.hy + 0.1) continue;
        if (py + actorH < b.cy - b.hy) continue;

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
          const thinAlongZ = b.hz <= b.hx;
          const halfThin = thinAlongZ ? b.hz : b.hx;
          const halfLong = thinAlongZ ? b.hx : b.hz;
          const isElongated = halfLong > halfThin + 0.08;
          let allowVaultThisBox = true;
          let useZAsAcross = thinAlongZ;

          if (isElongated) {
            // Reject narrow end-cap contact: brushing past a barrier end resolves cleanly as solid slide,
            // eliminating the t=0.5 vertical teleport and end-cap sideways snap.
            const localAlong = thinAlongZ ? lx : lz;
            if (Math.abs(localAlong) > halfLong) {
              allowVaultThisBox = false;
            }
          } else {
            const prevRelX = prevX - b.cx;
            const prevRelZ = prevZ - b.cz;
            const prevLx = b._hasYaw ? prevRelX * b._cosY - prevRelZ * b._sinY : prevRelX;
            const prevLz = b._hasYaw ? prevRelX * b._sinY + prevRelZ * b._cosY : prevRelZ;
            const ldx = b._hasYaw ? dx * b._cosY - dz * b._sinY : dx;
            const ldz = b._hasYaw ? dx * b._sinY + dz * b._cosY : dz;
            if (Math.abs(prevLx) > b.hx || Math.abs(prevLz) > b.hz) {
              useZAsAcross = Math.abs(prevLz) * b.hx >= Math.abs(prevLx) * b.hz;
            } else {
              useZAsAcross = Math.abs(ldz) >= Math.abs(ldx);
            }
            const localAlong = useZAsAcross ? lx : lz;
            const spanHalf = useZAsAcross ? b.hx : b.hz;
            if (Math.abs(localAlong) > spanHalf + radius * 0.15) {
              allowVaultThisBox = false;
            }
          }

          if (allowVaultThisBox) {
            if (pass === 0 && outVaultInfo) {
              const baseY = b.cy - b.hy;
              const topY = b.cy + b.hy;
              const halfThick = (useZAsAcross ? b.hz : b.hx) + radius;
              const localAcross = useZAsAcross ? lz : lx;
              const t = Math.max(0, Math.min(1, (localAcross + halfThick) / Math.max(0.01, halfThick * 2)));
              const groundHere = this.getGroundHeight(nx, nz);
              const smoothBaseY = Math.abs(baseY - groundHere) <= 0.45 ? groundHere : baseY;
              const arcPeak = Math.max(0.08, topY - smoothBaseY + 0.16);
              const height = Math.max(
                smoothBaseY,
                Math.min(topY + 0.16, smoothBaseY + Math.sin(t * Math.PI) * arcPeak)
              );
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
        }

        anySolidHit = true;
        if (distSq > 1e-8) {
          // Smooth radial push-out off edges & corners
          const invDist = radius / Math.sqrt(distSq);
          lx = clx + ox * invDist;
          lz = clz + oz * invDist;
        } else {
          // Circle center is inside the box: bias exit toward entry side (prevX, prevZ) to prevent sideways snap
          const prevRelX = prevX - b.cx;
          const prevRelZ = prevZ - b.cz;
          const prevLx = b._hasYaw ? prevRelX * b._cosY - prevRelZ * b._sinY : prevRelX;
          const prevLz = b._hasYaw ? prevRelX * b._sinY + prevRelZ * b._cosY : prevRelZ;
          const penLeft = lx + b.hx + radius;
          const penRight = b.hx + radius - lx;
          const penBack = lz + b.hz + radius;
          const penFront = b.hz + radius - lz;
          const prevBias = 0.25;
          const costLeft = penLeft + (prevLx > 0 ? prevBias : 0);
          const costRight = penRight + (prevLx < 0 ? prevBias : 0);
          const costBack = penBack + (prevLz > 0 ? prevBias : 0);
          const costFront = penFront + (prevLz < 0 ? prevBias : 0);
          const minCost = Math.min(costLeft, costRight, costBack, costFront);
          if (minCost === costLeft) lx = -b.hx - radius;
          else if (minCost === costRight) lx = b.hx + radius;
          else if (minCost === costBack) lz = -b.hz - radius;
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

    // Anti-squeeze wall-teleport guard: never allow multi-box ejection to push horizontally into a solid wall
    const stepLen = Math.hypot(dx, dz);
    const dispFromTarget = Math.hypot(nx - (prevX + dx), nz - (prevZ + dz));
    if (dispFromTarget > radius * 1.15 + stepLen) {
      if (
        this.isCircleBlocked(nx, py, nz, radius * 0.85, canVaultWaistHigh, actorH) &&
        !this.isCircleBlocked(prevX, py, prevZ, radius * 0.85, canVaultWaistHigh, actorH)
      ) {
        nx = prevX;
        nz = prevZ;
      }
    }

    pos.x = nx;
    pos.z = nz;
  }

  public syncPlayerBody(pos: THREE.Vector3): void {
    this._lastPlayerX = pos.x;
    this._lastPlayerY = pos.y;
    this._lastPlayerZ = pos.z;
    this._hasPlayerPos = true;
    if (this.playerBody) {
      this._kinematicTarget.x = pos.x;
      this._kinematicTarget.y = pos.y + this._playerBodyOffsetY;
      this._kinematicTarget.z = pos.z;
      this.playerBody.setNextKinematicTranslation(this._kinematicTarget);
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
   * Zero-allocation ceiling clearance check before rising from prone or crouch:
   * checks static box overhead overlap + center & 4 shoulder-inset upward static BVH rays
   * so crouched/prone players never stand up inside low beams, ducts, or catwalk undersides.
   */
  public canStandUp(pos: THREE.Vector3, targetHeightM: number): boolean {
    const r = 0.26;
    const rSq = r * r;
    const minCeilY = pos.y + 0.26;
    const maxCeilY = pos.y + targetHeightM + 0.02;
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

    const startY = pos.y + 0.22;
    const neededDist = Math.max(0.1, targetHeightM - 0.2);
    const clearThreshold = neededDist - 0.02;

    this._probeOrigin.set(pos.x, startY, pos.z);
    if (this.raycastStatic(this._probeOrigin, this._upDir, neededDist) < clearThreshold) {
      return false;
    }

    // 4 shoulder-inset upward BVH probes catch beam/lintel overhangs overlapping the player's capsule rim
    const inset = 0.2;
    this._probeOrigin.set(pos.x + inset, startY, pos.z);
    if (this.raycastStatic(this._probeOrigin, this._upDir, neededDist) < clearThreshold) return false;
    this._probeOrigin.set(pos.x - inset, startY, pos.z);
    if (this.raycastStatic(this._probeOrigin, this._upDir, neededDist) < clearThreshold) return false;
    this._probeOrigin.set(pos.x, startY, pos.z + inset);
    if (this.raycastStatic(this._probeOrigin, this._upDir, neededDist) < clearThreshold) return false;
    this._probeOrigin.set(pos.x, startY, pos.z - inset);
    if (this.raycastStatic(this._probeOrigin, this._upDir, neededDist) < clearThreshold) return false;

    return true;
  }

  /**
   * Backward-compatible alias for `canStandUp` (zero allocations).
   */
  public hasOverheadClearance(pos: THREE.Vector3, targetHeight: number): boolean {
    return this.canStandUp(pos, targetHeight);
  }

  /**
   * Exact zero-allocation 3D sphere-expanded OBB boom sweep along `[from, to]` against all active
   * static colliders (light poles, pillars, walls, barriers, decks). Returns safe fraction `0..1`.
   */
  public sweepCameraBoom(from: THREE.Vector3, to: THREE.Vector3, radius: number): number {
    const segDx = to.x - from.x;
    const segDy = to.y - from.y;
    const segDz = to.z - from.z;
    if (segDx * segDx + segDy * segDy + segDz * segDz < 1e-8) return 1;

    const minX = (from.x < to.x ? from.x : to.x) - radius;
    const maxX = (from.x > to.x ? from.x : to.x) + radius;
    const minY = (from.y < to.y ? from.y : to.y) - radius;
    const maxY = (from.y > to.y ? from.y : to.y) + radius;
    const minZ = (from.z < to.z ? from.z : to.z) - radius;
    const maxZ = (from.z > to.z ? from.z : to.z) + radius;

    let bestT = 1.0;
    const boxes = this._internalBoxes;
    const count = boxes.length;

    for (let i = 0; i < count; i++) {
      const b = boxes[i];
      if (b.disabled) continue;

      // Fast world AABB broadphase reject
      if (b.cx + b._broadHx < minX || b.cx - b._broadHx > maxX) continue;
      if (b.cy + b.hy < minY || b.cy - b.hy > maxY) continue;
      if (b.cz + b._broadHz < minZ || b.cz - b._broadHz > maxZ) continue;

      // Transform segment into box local space
      const relFx = from.x - b.cx;
      const relFy = from.y - b.cy;
      const relFz = from.z - b.cz;
      const fx = b._hasYaw ? relFx * b._cosY - relFz * b._sinY : relFx;
      const fy = relFy;
      const fz = b._hasYaw ? relFx * b._sinY + relFz * b._cosY : relFz;

      // Skip if boom origin sits strictly inside unexpanded collider
      if (Math.abs(fx) < b.hx && Math.abs(fy) < b.hy && Math.abs(fz) < b.hz) continue;

      const dx = b._hasYaw ? segDx * b._cosY - segDz * b._sinY : segDx;
      const dy = segDy;
      const dz = b._hasYaw ? segDx * b._sinY + segDz * b._cosY : segDz;

      const ex = b.hx + radius;
      const ey = b.hy + radius;
      const ez = b.hz + radius;

      let tMin = 0.0;
      let tMax = bestT;

      // X slab
      if (Math.abs(dx) < 1e-7) {
        if (fx < -ex || fx > ex) continue;
      } else {
        const inv = 1 / dx;
        let t1 = (-ex - fx) * inv;
        let t2 = (ex - fx) * inv;
        if (t1 > t2) {
          const tmp = t1;
          t1 = t2;
          t2 = tmp;
        }
        if (t1 > tMin) tMin = t1;
        if (t2 < tMax) tMax = t2;
        if (tMin > tMax) continue;
      }

      // Y slab
      if (Math.abs(dy) < 1e-7) {
        if (fy < -ey || fy > ey) continue;
      } else {
        const inv = 1 / dy;
        let t1 = (-ey - fy) * inv;
        let t2 = (ey - fy) * inv;
        if (t1 > t2) {
          const tmp = t1;
          t1 = t2;
          t2 = tmp;
        }
        if (t1 > tMin) tMin = t1;
        if (t2 < tMax) tMax = t2;
        if (tMin > tMax) continue;
      }

      // Z slab
      if (Math.abs(dz) < 1e-7) {
        if (fz < -ez || fz > ez) continue;
      } else {
        const inv = 1 / dz;
        let t1 = (-ez - fz) * inv;
        let t2 = (ez - fz) * inv;
        if (t1 > t2) {
          const tmp = t1;
          t1 = t2;
          t2 = tmp;
        }
        if (t1 > tMin) tMin = t1;
        if (t2 < tMax) tMax = t2;
        if (tMin > tMax) continue;
      }

      if (tMax < 0 || tMin > bestT) continue;

      if (tMin > 1e-5) {
        bestT = tMin;
      } else {
        // Boom starts inside the radius cushion of this collider: only clamp if heading deeper into it
        const movingIntoX = Math.abs(fx) >= b.hx && fx * dx < 0;
        const movingIntoY = Math.abs(fy) >= b.hy && fy * dy < 0;
        const movingIntoZ = Math.abs(fz) >= b.hz && fz * dz < 0;
        if (movingIntoX || movingIntoY || movingIntoZ) {
          bestT = 0;
          break;
        }
      }
    }

    return bestT;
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
   * within 0.95m forward/left/right of the player (rear walls are excluded so walking away from
   * a wall never falsely snaps into cover). Populates `out` and returns `true` when cover is found.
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

    // Probe ONLY forward (0), left (1), and right (2) — never rear (3) so walking away from walls never snaps into cover
    for (let dirIdx = 0; dirIdx < 3; dirIdx++) {
      let dx = ufx;
      let dz = ufz;
      if (dirIdx === 1) {
        dx = -urx;
        dz = -urz;
      } else if (dirIdx === 2) {
        dx = urx;
        dz = urz;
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
      // Favor forward-facing cover slightly over side walls
      const score = chosen.distance + (dirIdx === 0 ? 0 : 0.08);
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
   * Registers an active tactical smoke cloud in the fixed 8-slot zero-allocation pool.
   * Recycles the soonest-expiring cloud if all 8 slots are occupied.
   */
  public registerSmokeCloud(pos: THREE.Vector3, radius: number, durationSec: number): void {
    if (!(radius > 0) || !(durationSec > 0)) return;
    let targetIdx = -1;
    let lowestRem = Infinity;
    for (let i = 0; i < PhysicsWorld.MAX_SMOKE_CLOUDS; i++) {
      const slot = this._smokeClouds[i];
      if (!slot.active) {
        targetIdx = i;
        break;
      }
      if (slot.remainingSec < lowestRem) {
        lowestRem = slot.remainingSec;
        targetIdx = i;
      }
    }
    if (targetIdx < 0) return;

    const slot = this._smokeClouds[targetIdx];
    const wasActive = slot.active;
    slot.active = true;
    slot.x = pos.x;
    slot.y = pos.y;
    slot.z = pos.z;
    slot.radius = radius;
    slot.remainingSec = durationSec;
    slot.durationSec = durationSec;
    if (!wasActive) {
      this._activeSmokeCloudCount++;
    }
  }

  /**
   * Advances tactical smoke cloud lifetimes (zero heap allocations).
   */
  public updateSmokeClouds(dt: number): void {
    if (this._activeSmokeCloudCount === 0 || dt <= 0) return;
    let activeCount = 0;
    for (let i = 0; i < PhysicsWorld.MAX_SMOKE_CLOUDS; i++) {
      const slot = this._smokeClouds[i];
      if (!slot.active) continue;
      slot.remainingSec -= dt;
      if (slot.remainingSec <= 0) {
        slot.active = false;
        slot.remainingSec = 0;
        slot.radius = 0;
      } else {
        activeCount++;
      }
    }
    this._activeSmokeCloudCount = activeCount;
  }

  /**
   * Clears all active tactical smoke clouds (zero allocations). Also invoked inside `reset()`.
   */
  public clearSmokeClouds(): void {
    for (let i = 0; i < PhysicsWorld.MAX_SMOKE_CLOUDS; i++) {
      const slot = this._smokeClouds[i];
      slot.active = false;
      slot.x = 0;
      slot.y = 0;
      slot.z = 0;
      slot.radius = 0;
      slot.remainingSec = 0;
      slot.durationSec = 0;
    }
    this._activeSmokeCloudCount = 0;
  }

  /**
   * Returns a read-only view of the fixed 8-slot smoke cloud pool (zero allocations, for radar minimap).
   */
  public getActiveSmokeClouds(): readonly SmokeCloudSlot[] {
    return this._smokeClouds;
  }

  /**
   * Exact zero-allocation 3D line-segment `[a, b]` vs sphere distance test across all active tactical
   * smoke clouds so Purge Soldiers and Watchmen immediately lose visual LOS through smoke.
   */
  public isSegmentBlockedBySmoke(a: THREE.Vector3, b: THREE.Vector3): boolean {
    if (this._activeSmokeCloudCount === 0) return false;
    const ax = a.x;
    const ay = a.y;
    const az = a.z;
    const abx = b.x - ax;
    const aby = b.y - ay;
    const abz = b.z - az;
    const abLenSq = abx * abx + aby * aby + abz * abz;

    for (let i = 0; i < PhysicsWorld.MAX_SMOKE_CLOUDS; i++) {
      const c = this._smokeClouds[i];
      if (!c.active) continue;
      let t = 0;
      if (abLenSq > 1e-8) {
        t = ((c.x - ax) * abx + (c.y - ay) * aby + (c.z - az) * abz) / abLenSq;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
      }
      const dx = ax + abx * t - c.x;
      const dy = ay + aby * t - c.y;
      const dz = az + abz * t - c.z;
      const r = c.radius;
      if (dx * dx + dy * dy + dz * dz <= r * r) {
        return true;
      }
    }
    return false;
  }

  /**
   * Disposes all BVH boundsTrees, clears static colliders and smoke clouds, resets bounds/height
   * callbacks, and cleanly recreates the Rapier WASM world for leak-free arena swaps.
   */
  public reset(): void {
    this._disposeAllBVHTrees();
    this.clearSmokeClouds();
    this.bvhColliders.length = 0;
    this._bvhWorldSpheres.length = 0;
    this.staticBoxes.length = 0;
    this._internalBoxes.length = 0;
    this._spatialGrid.clear();
    this._queryStamp = 1;
    this._queryStampArr.fill(0);
    this._rapierColliders.length = 0;
    this._groundCollider = null;
    this._heightfieldData = null;
    this._rapierStepAccum = 0;
    this._playerStance = 'stand';
    this._playerStanceHeightM = 1.82;
    this._playerBodyOffsetY = 0.91;
    this._hasPlayerPos = false;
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
   * Permanently releases all BVH boundsTrees, clears smoke clouds, and frees the Rapier WASM world.
   */
  public dispose(): void {
    this._disposeAllBVHTrees();
    this.clearSmokeClouds();
    this.bvhColliders.length = 0;
    this._bvhWorldSpheres.length = 0;
    this.staticBoxes.length = 0;
    this._internalBoxes.length = 0;
    this._spatialGrid.clear();
    this._queryStamp = 1;
    this._queryStampArr.fill(0);
    this._rapierColliders.length = 0;
    this._groundCollider = null;
    this._heightfieldData = null;
    this._rapierStepAccum = 0;
    this._hasPlayerPos = false;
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
