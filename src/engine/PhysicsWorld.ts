import * as THREE from 'three';
import RAPIER from '@dimforge/rapier3d-compat';
import { MeshBVH, acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';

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
  isWaistHigh?: boolean;
  label?: string;
}

export class PhysicsWorld {
  public world!: RAPIER.World;
  public playerBody!: RAPIER.RigidBody;
  public playerCollider!: RAPIER.Collider;
  public bvhColliders: THREE.Mesh[] = [];
  public staticBoxes: StaticBoxCollider[] = [];

  private readonly _raycaster = new THREE.Raycaster();
  private readonly _dir = new THREE.Vector3();
  private readonly _hits: THREE.Intersection[] = [];

  public async init(): Promise<void> {
    await RAPIER.init();
    this.world = new RAPIER.World({ x: 0, y: -18.0, z: 0 });
    this._raycaster.firstHitOnly = true;

    // Ground plane collider
    const groundDesc = RAPIER.ColliderDesc.cuboid(100, 0.5, 80).setTranslation(0, -0.5, 0);
    this.world.createCollider(groundDesc);
  }

  public createPlayerCapsule(x: number, y: number, z: number): void {
    const bodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(x, y, z);
    this.playerBody = this.world.createRigidBody(bodyDesc);
    const colDesc = RAPIER.ColliderDesc.capsule(0.55, 0.36);
    this.playerCollider = this.world.createCollider(colDesc, this.playerBody);
  }

  public addStaticBox(box: StaticBoxCollider): void {
    this.staticBoxes.push(box);
    const colDesc = RAPIER.ColliderDesc.cuboid(box.hx, box.hy, box.hz).setTranslation(box.cx, box.cy, box.cz);
    this.world.createCollider(colDesc);
  }

  public registerBVHMesh(mesh: THREE.Mesh): void {
    const geom = mesh.geometry as THREE.BufferGeometry & { boundsTree?: MeshBVH; computeBoundsTree?: () => void };
    if (!geom.boundsTree && geom.computeBoundsTree) {
      geom.computeBoundsTree();
    }
    this.bvhColliders.push(mesh);
  }

  /**
   * Resolves horizontal capsule collision cleanly against all Sector 7 static cover boxes + arena bounds.
   * Zero heap allocations inside frame loop.
   */
  public resolveCircleMovement(
    pos: THREE.Vector3,
    dx: number,
    dz: number,
    radius: number,
    canVaultWaistHigh = false
  ): void {
    let nx = pos.x + dx;
    let nz = pos.z + dz;

    // Sector 7 arena outer boundary (160m x 120m => x in [-78.5, 78.5], z in [-58.5, 58.5])
    if (nx < -78.2) nx = -78.2;
    if (nx > 78.2) nx = 78.2;
    if (nz < -58.2) nz = -58.2;
    if (nz > 58.2) nz = 58.2;

    for (let i = 0; i < this.staticBoxes.length; i++) {
      const b = this.staticBoxes[i];
      if (canVaultWaistHigh && b.isWaistHigh) continue;
      if (pos.y > b.cy + b.hy + 0.1) continue; // Standing on elevated platform / watchtower

      const minX = b.cx - b.hx - radius;
      const maxX = b.cx + b.hx + radius;
      const minZ = b.cz - b.hz - radius;
      const maxZ = b.cz + b.hz + radius;

      if (nx > minX && nx < maxX && nz > minZ && nz < maxZ) {
        const penLeft = nx - minX;
        const penRight = maxX - nx;
        const penBack = nz - minZ;
        const penFront = maxZ - nz;
        const minPen = Math.min(penLeft, penRight, penBack, penFront);
        if (minPen === penLeft) nx = minX;
        else if (minPen === penRight) nx = maxX;
        else if (minPen === penBack) nz = minZ;
        else nz = maxZ;
      }
    }

    pos.x = nx;
    pos.z = nz;
  }

  public syncPlayerBody(pos: THREE.Vector3): void {
    if (this.playerBody) {
      this.playerBody.setNextKinematicTranslation({ x: pos.x, y: pos.y + 0.91, z: pos.z });
    }
  }

  public step(dt: number): void {
    this.world.timestep = Math.min(dt, 0.05);
    this.world.step();
  }

  /**
   * Fast BVH-accelerated static environment raycast (for bullets, camera spring-arm, and 5 Hz AI sightlines).
   */
  public raycastStatic(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    maxDistance: number,
    outPoint?: THREE.Vector3
  ): number {
    this._raycaster.near = 0.05;
    this._raycaster.far = maxDistance;
    this._raycaster.set(origin, direction);
    this._hits.length = 0;
    this._raycaster.intersectObjects(this.bvhColliders, false, this._hits);
    if (this._hits.length > 0) {
      const hit = this._hits[0];
      if (outPoint) outPoint.copy(hit.point);
      return hit.distance;
    }
    return maxDistance;
  }

  public hasLineOfSight(from: THREE.Vector3, to: THREE.Vector3): boolean {
    this._dir.subVectors(to, from);
    const dist = this._dir.length();
    if (dist < 0.25) return true;
    this._dir.divideScalar(dist);
    const hitDist = this.raycastStatic(from, this._dir, dist - 0.15);
    return hitDist >= dist - 0.25;
  }
}
