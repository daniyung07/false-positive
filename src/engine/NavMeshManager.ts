import * as THREE from 'three';
import {
  DEFAULT_QUERY_FILTER,
  OffMeshConnectionDirection,
  addOffMeshConnection,
  findPath,
  type NavMesh
} from 'navcat';
import { generateSoloNavMesh } from 'navcat/blocks';
import { getPositionsAndIndices } from 'navcat/three';

/**
 * Pure-JS NavCat NavMesh Manager with Off-Mesh Vault/Climb Connections
 * for Sector 7 railcars, waist-high barricades, and multi-faction crowd routing.
 */
export class NavMeshManager {
  public navMesh: NavMesh | null = null;
  public ready = false;
  public offMeshLinkCount = 0;
  public buildTimeMs = 0;

  private readonly _halfExtents: [number, number, number] = [3.5, 4.0, 3.5];

  public buildFromMeshes(walkableAndObstacleMeshes: THREE.Mesh[], vaultLinks: Array<{ start: [number, number, number]; end: [number, number, number] }>): void {
    const t0 = performance.now();
    try {
      const [positions, indices] = getPositionsAndIndices(walkableAndObstacleMeshes);
      const cellSize = 0.65;
      const cellHeight = 0.3;
      const walkableRadiusWorld = 0.55;
      const walkableClimbWorld = 0.55;
      const walkableHeightWorld = 2.0;

      const result = generateSoloNavMesh(
        { positions, indices },
        {
          cellSize,
          cellHeight,
          walkableRadiusWorld,
          walkableRadiusVoxels: Math.ceil(walkableRadiusWorld / cellSize),
          walkableClimbWorld,
          walkableClimbVoxels: Math.floor(walkableClimbWorld / cellHeight),
          walkableHeightWorld,
          walkableHeightVoxels: Math.ceil(walkableHeightWorld / cellHeight),
          walkableSlopeAngleDegrees: 42,
          borderSize: 0,
          minRegionArea: 8,
          mergeRegionArea: 20,
          maxSimplificationError: 1.3,
          maxEdgeLength: 14,
          maxVerticesPerPoly: 6,
          detailSampleDistance: 6,
          detailSampleMaxError: 1
        }
      );

      this.navMesh = result.navMesh;

      // Register bidirectional off-mesh vault/climb connections across barricades & railcar gaps
      for (const link of vaultLinks) {
        addOffMeshConnection(this.navMesh, {
          start: link.start,
          end: link.end,
          radius: 0.9,
          direction: OffMeshConnectionDirection.BIDIRECTIONAL,
          area: 0,
          flags: 1
        });
        this.offMeshLinkCount++;
      }

      this.ready = true;
      this.buildTimeMs = Number((performance.now() - t0).toFixed(1));
    } catch (err) {
      console.warn('[NavMeshManager] NavMesh build fallback:', err);
      this.ready = false;
    }
  }

  /**
   * Computes next steering waypoint using navcat findPath (returns true if NavMesh path found).
   */
  public computeNextWaypoint(
    from: THREE.Vector3,
    to: THREE.Vector3,
    outWaypoint: THREE.Vector3
  ): boolean {
    if (!this.navMesh || !this.ready) {
      outWaypoint.copy(to);
      return false;
    }

    const res = findPath(
      this.navMesh,
      [from.x, from.y, from.z],
      [to.x, to.y, to.z],
      this._halfExtents,
      DEFAULT_QUERY_FILTER
    );

    if (res.success && res.path.length >= 2) {
      const next = res.path[1].position;
      outWaypoint.set(next[0], next[1], next[2]);
      return true;
    }

    outWaypoint.copy(to);
    return false;
  }
}
