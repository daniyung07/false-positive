import * as THREE from 'three';
import {
  OffMeshConnectionDirection,
  addOffMeshConnection,
  createDefaultQueryFilter,
  findPath,
  isOffMeshConnectionConnected,
  type DefaultQueryFilter,
  type NavMesh
} from 'navcat';
import { generateSoloNavMesh, generateTiledNavMesh } from 'navcat/blocks';
import { getPositionsAndIndices } from 'navcat/three';
import type { NavOffMeshLink } from '../world/ArenaTypes';

/** Walkable polygon flag assigned by navcat generateSoloNavMesh (area 0 -> flag 1). */
export const NAV_FLAG_WALK = 1;
/** Off-mesh waist-high barrier vault flag (traversable ONLY when canVault === true). */
export const NAV_FLAG_VAULT = 2;
/** Off-mesh ladder / stair / watchtower climb link flag (traversable by agile & humanoid actors). */
export const NAV_FLAG_CLIMB = 4;

const NAV_AREA_VAULT = 1;
const NAV_AREA_CLIMB = 2;

/** Reusable module-level scratch tuples so computeNextWaypoint performs zero array allocations. */
const _startTuple: [number, number, number] = [0, 0, 0];
const _endTuple: [number, number, number] = [0, 0, 0];

const PATH_CACHE_TTL_MS = 350;
const TARGET_DRIFT_SQ_THRESHOLD = 1.44; // 1.2m target movement invalidates cached waypoint
const WAYPOINT_REACHED_SQ_THRESHOLD = 0.56; // 0.75m arrival refreshes next leg

interface CachedWaypointEntry {
  toX: number;
  toZ: number;
  wpX: number;
  wpY: number;
  wpZ: number;
  canVault: boolean;
  found: boolean;
  timestampMs: number;
}

/**
 * Pure-JS NavCat NavMesh Manager with Flag-Filtered Off-Mesh Vault & Climb Connections
 * for multi-arena obstacle routing, barrier vaulting, and zero-GC crowd pathfinding.
 */
export class NavMeshManager {
  public navMesh: NavMesh | null = null;
  public ready = false;
  public offMeshLinkCount = 0;
  public buildTimeMs = 0;

  private readonly _halfExtents: [number, number, number] = [3.5, 4.5, 3.5];
  private readonly _walkOnlyFilter: DefaultQueryFilter;
  private readonly _vaultCapableFilter: DefaultQueryFilter;
  private readonly _pathCache = new Map<string | number, CachedWaypointEntry>();

  constructor() {
    // Non-vaulters (Shamblers, Spitters, Brutes, Purge Troopers) strictly exclude vault links
    // so navcat routes them AROUND waist-high jersey barriers instead of into them.
    this._walkOnlyFilter = createDefaultQueryFilter();
    this._walkOnlyFilter.includeFlags = NAV_FLAG_WALK | NAV_FLAG_CLIMB;
    this._walkOnlyFilter.excludeFlags = NAV_FLAG_VAULT;

    // Vaulters (Rabid Sprinters, Night Stalkers, Specimen-0) can traverse waist-high vault links.
    this._vaultCapableFilter = createDefaultQueryFilter();
    this._vaultCapableFilter.includeFlags = NAV_FLAG_WALK | NAV_FLAG_VAULT | NAV_FLAG_CLIMB;
    this._vaultCapableFilter.excludeFlags = 0;
  }

  public buildFromMeshes(
    walkableAndObstacleMeshes: THREE.Mesh[],
    vaultLinks: NavOffMeshLink[]
  ): void {
    this.reset();
    const t0 = performance.now();
    try {
      const [positions, indices] = getPositionsAndIndices(walkableAndObstacleMeshes);
      let minX = Infinity;
      let maxX = -Infinity;
      let minZ = Infinity;
      let maxZ = -Infinity;
      for (let i = 0; i < positions.length; i += 3) {
        const px = positions[i];
        const pz = positions[i + 2];
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (pz < minZ) minZ = pz;
        if (pz > maxZ) maxZ = pz;
      }
      const horizSpan = Math.max(maxX - minX, maxZ - minZ);
      const isLargeOpenWorld = Number.isFinite(horizSpan) && horizSpan > 210;

      const cellSize = horizSpan > 520 ? 1.2 : isLargeOpenWorld ? 0.9 : 0.65;
      const cellHeight = 0.3;
      const walkableRadiusWorld = 0.55;
      const walkableClimbWorld = 0.55;
      const walkableHeightWorld = 2.0;

      const result = isLargeOpenWorld
        ? generateTiledNavMesh(
            { positions, indices },
            {
              cellSize,
              cellHeight,
              tileSizeVoxels: 40,
              tileSizeWorld: 40 * cellSize,
              walkableRadiusWorld,
              walkableRadiusVoxels: Math.ceil(walkableRadiusWorld / cellSize),
              walkableClimbWorld,
              walkableClimbVoxels: Math.ceil(walkableClimbWorld / cellHeight),
              walkableHeightWorld,
              walkableHeightVoxels: Math.ceil(walkableHeightWorld / cellHeight),
              walkableSlopeAngleDegrees: 42,
              borderSize: 3,
              minRegionArea: 8,
              mergeRegionArea: 20,
              maxSimplificationError: 1.4,
              maxEdgeLength: 14,
              maxVerticesPerPoly: 6,
              detailSampleDistance: 6,
              detailSampleMaxError: 1
            }
          )
        : generateSoloNavMesh(
            { positions, indices },
            {
              cellSize,
              cellHeight,
              walkableRadiusWorld,
              walkableRadiusVoxels: Math.ceil(walkableRadiusWorld / cellSize),
              walkableClimbWorld,
              walkableClimbVoxels: Math.ceil(walkableClimbWorld / cellHeight),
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

      // Register flag-tagged off-mesh vault & climb connections
      for (let i = 0; i < vaultLinks.length; i++) {
        const link = vaultLinks[i];
        const isClimb = link.kind === 'climb';
        const connId = addOffMeshConnection(this.navMesh, {
          start: link.start,
          end: link.end,
          radius: link.radius ?? (isClimb ? 1.5 : 1.35),
          direction:
            link.bidirectional === false
              ? OffMeshConnectionDirection.START_TO_END
              : OffMeshConnectionDirection.BIDIRECTIONAL,
          area: isClimb ? NAV_AREA_CLIMB : NAV_AREA_VAULT,
          flags: isClimb ? NAV_FLAG_CLIMB : NAV_FLAG_VAULT
        });
        if (isOffMeshConnectionConnected(this.navMesh, connId)) {
          this.offMeshLinkCount++;
        }
      }

      this.ready = true;
      this.buildTimeMs = Number((performance.now() - t0).toFixed(1));
    } catch (err) {
      console.warn('[NavMeshManager] NavMesh build fallback:', err);
      this.ready = false;
    }
  }

  /**
   * Computes next steering waypoint using navcat findPath with zero per-call tuple allocations.
   * - `canVault`: when `false` (default), excludes waist-high vault links so agents route around barriers;
   *   when `true`, enables off-mesh vault links across jersey barriers.
   * - `actorKey`: optional actor identifier enabling a 0.35s zero-GC waypoint cache.
   */
  public computeNextWaypoint(
    from: THREE.Vector3,
    to: THREE.Vector3,
    outWaypoint: THREE.Vector3,
    canVault = false,
    actorKey?: string | number
  ): boolean {
    if (!this.navMesh || !this.ready) {
      outWaypoint.copy(to);
      return false;
    }

    let cacheEntry: CachedWaypointEntry | undefined;
    let nowMs = 0;

    if (actorKey !== undefined) {
      nowMs = performance.now();
      cacheEntry = this._pathCache.get(actorKey);
      if (cacheEntry && cacheEntry.canVault === canVault && nowMs - cacheEntry.timestampMs < PATH_CACHE_TTL_MS) {
        const dToX = to.x - cacheEntry.toX;
        const dToZ = to.z - cacheEntry.toZ;
        const dWpX = from.x - cacheEntry.wpX;
        const dWpZ = from.z - cacheEntry.wpZ;
        if (
          dToX * dToX + dToZ * dToZ < TARGET_DRIFT_SQ_THRESHOLD &&
          dWpX * dWpX + dWpZ * dWpZ > WAYPOINT_REACHED_SQ_THRESHOLD
        ) {
          outWaypoint.set(cacheEntry.wpX, cacheEntry.wpY, cacheEntry.wpZ);
          return cacheEntry.found;
        }
      }
    }

    _startTuple[0] = from.x;
    _startTuple[1] = from.y;
    _startTuple[2] = from.z;
    _endTuple[0] = to.x;
    _endTuple[1] = to.y;
    _endTuple[2] = to.z;

    const filter = canVault ? this._vaultCapableFilter : this._walkOnlyFilter;
    const res = findPath(this.navMesh, _startTuple, _endTuple, this._halfExtents, filter);

    let found = false;
    if (res.success && res.path.length >= 2) {
      let pickIdx = 1;
      if (res.path.length >= 3) {
        const p1 = res.path[1].position;
        const dx1 = p1[0] - from.x;
        const dz1 = p1[2] - from.z;
        if (dx1 * dx1 + dz1 * dz1 < 0.36) {
          pickIdx = 2;
        }
      }
      const next = res.path[pickIdx].position;
      outWaypoint.set(next[0], next[1], next[2]);
      found = true;
    } else {
      outWaypoint.copy(to);
    }

    if (actorKey !== undefined) {
      if (!cacheEntry) {
        cacheEntry = {
          toX: to.x,
          toZ: to.z,
          wpX: outWaypoint.x,
          wpY: outWaypoint.y,
          wpZ: outWaypoint.z,
          canVault,
          found,
          timestampMs: nowMs
        };
        this._pathCache.set(actorKey, cacheEntry);
      } else {
        cacheEntry.toX = to.x;
        cacheEntry.toZ = to.z;
        cacheEntry.wpX = outWaypoint.x;
        cacheEntry.wpY = outWaypoint.y;
        cacheEntry.wpZ = outWaypoint.z;
        cacheEntry.canVault = canVault;
        cacheEntry.found = found;
        cacheEntry.timestampMs = nowMs;
      }
    }

    return found;
  }

  public invalidateActorCache(actorKey: string | number): void {
    this._pathCache.delete(actorKey);
  }

  public clearPathCache(): void {
    this._pathCache.clear();
  }

  public reset(): void {
    this.navMesh = null;
    this.ready = false;
    this.offMeshLinkCount = 0;
    this.buildTimeMs = 0;
    this._pathCache.clear();
  }

  public dispose(): void {
    this.reset();
  }
}
