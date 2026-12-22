import * as THREE from 'three';

interface CulledInstancedEntry {
  mesh: THREE.InstancedMesh;
  /** Number of active (non-degenerate) static instances snapshotted from the mesh. */
  activeCount: number;
  /** Original full instance count (including any zeroed slots) for clean restoreAll(). */
  originalCount: number;
  /** Original 4x4 matrices for active instances (length = activeCount * 16). */
  matrices: Float32Array;
  /** Optional original RGB colors for active instances (length = activeCount * 3). */
  colors: Float32Array | null;
  /** Packed world-space bounding spheres [cx, cy, cz, radius] per active instance (length = activeCount * 4). */
  spheres: Float32Array;
  /** Full original raw matrices & colors for restoreAll(). */
  rawMatrices: Float32Array;
  rawColors: Float32Array | null;
  /** True for 360-degree distant skyline meshes (frustum-culled only; never distance-culled). */
  isSkyline: boolean;
  /** Cached last visible count to avoid redundant GPU buffer uploads when unchanged. */
  lastVisibleCount: number;
  /** Last snapshotted SkyDome layout version (`mesh.userData.skylineLayoutVersion ?? 0`). */
  lastSkylineLayoutVersion: number;
}

const SHADOW_KEEP_RADIUS = 36.0;
const PROP_SAFETY_MARGIN = 1.8;

/**
 * Zero-Allocation Per-Instance Camera Frustum + Distance Culler ("Rule of Blender": only draw what the camera sees).
 * Snapshots static InstancedMesh matrices & world-space bounding spheres once on arena mount, then compacts ONLY
 * visible instances into slots `0..visCount-1` whenever the camera moves > 0.25m or rotates (`dot < 0.9994`).
 * On shadow-rebake frames (`forceFullForShadow === true`), shadow-casting meshes keep instances within 36m
 * around the camera so shadows cast by props behind the player never disappear.
 */
export class CameraFrustumCuller {
  private entries: CulledInstancedEntry[] = [];
  private readonly registeredSet = new Set<THREE.InstancedMesh>();

  private lastCamX = Number.NaN;
  private lastCamY = Number.NaN;
  private lastCamZ = Number.NaN;
  private lastFwdX = Number.NaN;
  private lastFwdY = Number.NaN;
  private lastFwdZ = Number.NaN;
  private lastMaxPropDist = Number.NaN;
  private lastForceFullForShadow = false;
  private lastProjM00 = Number.NaN;
  private lastProjM11 = Number.NaN;
  private dirty = true;

  // Pre-allocated scratch objects (zero per-frame heap allocations!)
  private readonly _camFwd = new THREE.Vector3();
  private readonly _testSphere = new THREE.Sphere();
  private readonly _tmpMat = new THREE.Matrix4();
  private readonly _worldMat = new THREE.Matrix4();
  private readonly _tmpCenter = new THREE.Vector3();

  /**
   * Collects and snapshots all eligible static `THREE.InstancedMesh` nodes inside `arenaRoot`,
   * automatically skipping dynamic/animated/destructible meshes (`userData.dynamicInstances === true`,
   * `frustumCulled === false`, `count < 2`, or listed in `excludeMeshes`).
   */
  public registerArenaRoot(
    arenaRoot: THREE.Object3D,
    excludeMeshes?: ReadonlySet<THREE.InstancedMesh>
  ): number {
    arenaRoot.updateMatrixWorld(true);
    let added = 0;
    arenaRoot.traverse((obj) => {
      const im = obj as THREE.InstancedMesh;
      if (!im.isInstancedMesh) return;
      if (im.count < 2) return;
      if (im.userData?.dynamicInstances === true) return;
      if (im.frustumCulled === false && !im.userData?.isSkyline) return;
      if (excludeMeshes?.has(im)) return;
      if (this.registerMesh(im, false)) {
        added++;
      }
    });
    return added;
  }

  /**
   * Registers 360-degree distant skyline `InstancedMesh`es (strictly frustum-culled with no distance cutoff,
   * while respecting `mesh.userData.skylineHidden` for indoor Ward 5 occlusion).
   */
  public registerSkylineMeshes(meshes: readonly THREE.InstancedMesh[]): number {
    let added = 0;
    for (let i = 0; i < meshes.length; i++) {
      const im = meshes[i];
      if (!im || im.count < 2) continue;
      im.updateMatrixWorld(true);
      if (this.registerMesh(im, true)) {
        added++;
      }
    }
    return added;
  }

  /**
   * Refreshes cached matrices & world-space bounding spheres for registered skyline InstancedMeshes in place
   * after live `SkyDome.setWorldRadius()` updates (also registers any newly provided skyline meshes).
   */
  public refreshSkylineMeshes(meshes?: readonly THREE.InstancedMesh[]): void {
    const targets: THREE.InstancedMesh[] = [];
    if (meshes && meshes.length > 0) {
      for (let i = 0; i < meshes.length; i++) {
        const im = meshes[i];
        if (im) targets.push(im);
      }
    } else {
      for (let i = 0; i < this.entries.length; i++) {
        if (this.entries[i].isSkyline) {
          targets.push(this.entries[i].mesh);
        }
      }
    }

    for (let t = 0; t < targets.length; t++) {
      const mesh = targets[t];
      let entry: CulledInstancedEntry | null = null;
      for (let eIdx = 0; eIdx < this.entries.length; eIdx++) {
        if (this.entries[eIdx].mesh === mesh) {
          entry = this.entries[eIdx];
          break;
        }
      }
      if (!entry) {
        if (mesh.count >= 2) {
          mesh.updateMatrixWorld(true);
          this.registerMesh(mesh, true);
        }
        continue;
      }

      const meshLayoutVersion =
        typeof mesh.userData?.skylineLayoutVersion === 'number' ? mesh.userData.skylineLayoutVersion : 0;
      // Never re-snapshot when SkyDome skipped re-layout (no-op setWorldRadius) or when the mesh is still
      // frustum-compacted (`mesh.count < entry.originalCount`), which would overwrite unseen slots permanently.
      if (meshLayoutVersion === entry.lastSkylineLayoutVersion || mesh.count < entry.originalCount) {
        continue;
      }

      const geom = mesh.geometry;
      if (!geom.boundingSphere) {
        geom.computeBoundingSphere();
      }
      const localSphere = geom.boundingSphere;
      if (!localSphere) continue;

      const srcMatArr = mesh.instanceMatrix.array as Float32Array;
      const maxSlots = Math.floor(srcMatArr.length / 16);
      const origCount = Math.min(maxSlots, Math.max(mesh.count, entry.originalCount));
      if (origCount < 1) continue;

      if (entry.rawMatrices.length !== origCount * 16) {
        entry.rawMatrices = new Float32Array(origCount * 16);
      }
      entry.rawMatrices.set(srcMatArr.subarray(0, origCount * 16));
      entry.originalCount = origCount;

      const srcColArr = mesh.instanceColor ? (mesh.instanceColor.array as Float32Array) : null;
      if (srcColArr) {
        if (!entry.rawColors || entry.rawColors.length !== origCount * 3) {
          entry.rawColors = new Float32Array(origCount * 3);
        }
        entry.rawColors.set(srcColArr.subarray(0, origCount * 3));
      } else {
        entry.rawColors = null;
      }

      let activeCount = 0;
      for (let i = 0; i < origCount; i++) {
        const o = i * 16;
        const sxSq =
          entry.rawMatrices[o] * entry.rawMatrices[o] +
          entry.rawMatrices[o + 1] * entry.rawMatrices[o + 1] +
          entry.rawMatrices[o + 2] * entry.rawMatrices[o + 2];
        const sySq =
          entry.rawMatrices[o + 4] * entry.rawMatrices[o + 4] +
          entry.rawMatrices[o + 5] * entry.rawMatrices[o + 5] +
          entry.rawMatrices[o + 6] * entry.rawMatrices[o + 6];
        const szSq =
          entry.rawMatrices[o + 8] * entry.rawMatrices[o + 8] +
          entry.rawMatrices[o + 9] * entry.rawMatrices[o + 9] +
          entry.rawMatrices[o + 10] * entry.rawMatrices[o + 10];
        if (sxSq > 1e-8 || sySq > 1e-8 || szSq > 1e-8) {
          activeCount++;
        }
      }

      if (entry.matrices.length !== activeCount * 16) {
        entry.matrices = new Float32Array(activeCount * 16);
      }
      if (entry.spheres.length !== activeCount * 4) {
        entry.spheres = new Float32Array(activeCount * 4);
      }
      if (entry.rawColors) {
        if (!entry.colors || entry.colors.length !== activeCount * 3) {
          entry.colors = new Float32Array(activeCount * 3);
        }
      } else {
        entry.colors = null;
      }

      mesh.updateMatrixWorld(true);
      const meshWorld = mesh.matrixWorld;
      const baseRadius = localSphere.radius;
      const safetyMargin = 4.0;
      let k = 0;

      for (let i = 0; i < origCount; i++) {
        const o = i * 16;
        const sxSq =
          entry.rawMatrices[o] * entry.rawMatrices[o] +
          entry.rawMatrices[o + 1] * entry.rawMatrices[o + 1] +
          entry.rawMatrices[o + 2] * entry.rawMatrices[o + 2];
        const sySq =
          entry.rawMatrices[o + 4] * entry.rawMatrices[o + 4] +
          entry.rawMatrices[o + 5] * entry.rawMatrices[o + 5] +
          entry.rawMatrices[o + 6] * entry.rawMatrices[o + 6];
        const szSq =
          entry.rawMatrices[o + 8] * entry.rawMatrices[o + 8] +
          entry.rawMatrices[o + 9] * entry.rawMatrices[o + 9] +
          entry.rawMatrices[o + 10] * entry.rawMatrices[o + 10];
        if (!(sxSq > 1e-8 || sySq > 1e-8 || szSq > 1e-8)) continue;

        const dstOff = k * 16;
        for (let j = 0; j < 16; j++) {
          entry.matrices[dstOff + j] = entry.rawMatrices[o + j];
        }
        if (entry.colors && entry.rawColors) {
          const cSrc = i * 3;
          const cDst = k * 3;
          entry.colors[cDst] = entry.rawColors[cSrc];
          entry.colors[cDst + 1] = entry.rawColors[cSrc + 1];
          entry.colors[cDst + 2] = entry.rawColors[cSrc + 2];
        }

        this._tmpMat.fromArray(entry.matrices, dstOff);
        this._worldMat.multiplyMatrices(meshWorld, this._tmpMat);
        this._tmpCenter.copy(localSphere.center).applyMatrix4(this._worldMat);

        const e = this._worldMat.elements;
        const wx = Math.hypot(e[0], e[1], e[2]);
        const wy = Math.hypot(e[4], e[5], e[6]);
        const wz = Math.hypot(e[8], e[9], e[10]);
        const maxScale = Math.max(wx, wy, wz);

        const sOff = k * 4;
        entry.spheres[sOff] = this._tmpCenter.x;
        entry.spheres[sOff + 1] = this._tmpCenter.y;
        entry.spheres[sOff + 2] = this._tmpCenter.z;
        entry.spheres[sOff + 3] = baseRadius * maxScale + safetyMargin;
        k++;
      }

      entry.activeCount = activeCount;
      entry.lastVisibleCount = -1;
      entry.lastSkylineLayoutVersion = meshLayoutVersion;
      mesh.count = origCount;
    }

    this.lastCamX = Number.NaN;
    this.dirty = true;
  }

  private registerMesh(mesh: THREE.InstancedMesh, isSkyline: boolean): boolean {
    if (this.registeredSet.has(mesh)) return false;
    const origCount = mesh.count;
    if (origCount < 2) return false;

    const geom = mesh.geometry;
    if (!geom.boundingSphere) {
      geom.computeBoundingSphere();
    }
    const localSphere = geom.boundingSphere;
    if (!localSphere) return false;

    const srcMatArr = mesh.instanceMatrix.array as Float32Array;
    const rawMatrices = new Float32Array(origCount * 16);
    rawMatrices.set(srcMatArr.subarray(0, origCount * 16));

    const srcColArr = mesh.instanceColor ? (mesh.instanceColor.array as Float32Array) : null;
    const rawColors = srcColArr ? new Float32Array(origCount * 3) : null;
    if (rawColors && srcColArr) {
      rawColors.set(srcColArr.subarray(0, origCount * 3));
    }

    // First pass: filter out permanently zeroed/degenerate legacy slots (`_sZeroMat`) so they never draw
    const activeIndices: number[] = [];
    for (let i = 0; i < origCount; i++) {
      const o = i * 16;
      const sxSq = rawMatrices[o] * rawMatrices[o] + rawMatrices[o + 1] * rawMatrices[o + 1] + rawMatrices[o + 2] * rawMatrices[o + 2];
      const sySq = rawMatrices[o + 4] * rawMatrices[o + 4] + rawMatrices[o + 5] * rawMatrices[o + 5] + rawMatrices[o + 6] * rawMatrices[o + 6];
      const szSq = rawMatrices[o + 8] * rawMatrices[o + 8] + rawMatrices[o + 9] * rawMatrices[o + 9] + rawMatrices[o + 10] * rawMatrices[o + 10];
      if (sxSq > 1e-8 || sySq > 1e-8 || szSq > 1e-8) {
        activeIndices.push(i);
      }
    }

    const activeCount = activeIndices.length;
    if (activeCount < 1) return false;

    const matrices = new Float32Array(activeCount * 16);
    const colors = rawColors ? new Float32Array(activeCount * 3) : null;
    const spheres = new Float32Array(activeCount * 4);

    mesh.updateMatrixWorld(true);
    const meshWorld = mesh.matrixWorld;
    const baseRadius = localSphere.radius;
    const safetyMargin = isSkyline ? 4.0 : PROP_SAFETY_MARGIN;

    for (let k = 0; k < activeCount; k++) {
      const idx = activeIndices[k];
      const srcOff = idx * 16;
      const dstOff = k * 16;
      for (let j = 0; j < 16; j++) {
        matrices[dstOff + j] = rawMatrices[srcOff + j];
      }
      if (colors && rawColors) {
        const cSrc = idx * 3;
        const cDst = k * 3;
        colors[cDst] = rawColors[cSrc];
        colors[cDst + 1] = rawColors[cSrc + 1];
        colors[cDst + 2] = rawColors[cSrc + 2];
      }

      this._tmpMat.fromArray(matrices, dstOff);
      this._worldMat.multiplyMatrices(meshWorld, this._tmpMat);
      this._tmpCenter.copy(localSphere.center).applyMatrix4(this._worldMat);

      const e = this._worldMat.elements;
      const wx = Math.hypot(e[0], e[1], e[2]);
      const wy = Math.hypot(e[4], e[5], e[6]);
      const wz = Math.hypot(e[8], e[9], e[10]);
      const maxScale = Math.max(wx, wy, wz);

      const sOff = k * 4;
      spheres[sOff] = this._tmpCenter.x;
      spheres[sOff + 1] = this._tmpCenter.y;
      spheres[sOff + 2] = this._tmpCenter.z;
      spheres[sOff + 3] = baseRadius * maxScale + safetyMargin;
    }

    // Disable object-level frustum culling on managed InstancedMeshes (per-instance culling is authoritative!)
    mesh.frustumCulled = false;

    this.registeredSet.add(mesh);
    this.entries.push({
      mesh,
      activeCount,
      originalCount: origCount,
      matrices,
      colors,
      spheres,
      rawMatrices,
      rawColors,
      isSkyline,
      lastVisibleCount: -1,
      lastSkylineLayoutVersion:
        typeof mesh.userData?.skylineLayoutVersion === 'number' ? mesh.userData.skylineLayoutVersion : 0
    });
    this.dirty = true;
    return true;
  }

  /** Forces re-evaluation on the next `update()` call (e.g., after arena swap, skyline visibility toggle, or teleport). */
  public markDirty(): void {
    this.dirty = true;
  }

  /**
   * Compacts visible instances of all registered static `InstancedMesh`es into slots `0..visCount-1`
   * with zero per-frame allocations. Skips work unless camera moved > 0.25m, turned (`dot < 0.9994`),
   * shadow-bake state flipped, or `forceDirty` is true.
   */
  public update(
    camera: THREE.Camera,
    frustum: THREE.Frustum,
    maxPropDist: number,
    forceFullForShadow: boolean,
    forceDirty = false
  ): void {
    if (this.entries.length === 0) return;

    const camPos = camera.position;
    camera.getWorldDirection(this._camFwd);
    const fx = this._camFwd.x;
    const fy = this._camFwd.y;
    const fz = this._camFwd.z;

    const projEl = camera.projectionMatrix.elements;
    const p00 = projEl[0];
    const p11 = projEl[5];

    if (
      !forceDirty &&
      !this.dirty &&
      forceFullForShadow === this.lastForceFullForShadow &&
      maxPropDist === this.lastMaxPropDist &&
      Math.abs(p00 - this.lastProjM00) < 1e-4 &&
      Math.abs(p11 - this.lastProjM11) < 1e-4
    ) {
      const dx = camPos.x - this.lastCamX;
      const dy = camPos.y - this.lastCamY;
      const dz = camPos.z - this.lastCamZ;
      const movedSq = dx * dx + dy * dy + dz * dz;
      const fwdDot = fx * this.lastFwdX + fy * this.lastFwdY + fz * this.lastFwdZ;
      if (movedSq <= 0.0625 && fwdDot >= 0.9994) {
        return;
      }
    }

    this.lastCamX = camPos.x;
    this.lastCamY = camPos.y;
    this.lastCamZ = camPos.z;
    this.lastFwdX = fx;
    this.lastFwdY = fy;
    this.lastFwdZ = fz;
    this.lastMaxPropDist = maxPropDist;
    this.lastForceFullForShadow = forceFullForShadow;
    this.lastProjM00 = p00;
    this.lastProjM11 = p11;
    this.dirty = false;

    const cx = camPos.x;
    const cy = camPos.y;
    const cz = camPos.z;
    const shadowKeepR = SHADOW_KEEP_RADIUS;
    const testSphere = this._testSphere;

    for (let eIdx = 0; eIdx < this.entries.length; eIdx++) {
      const entry = this.entries[eIdx];
      const mesh = entry.mesh;

      // Respect indoor skyline occlusion flag cleanly (e.g., inside solid-walled Ward 5)
      if (entry.isSkyline && mesh.userData?.skylineHidden === true) {
        if (mesh.count !== 0 || mesh.visible) {
          mesh.count = 0;
          mesh.visible = false;
          entry.lastVisibleCount = 0;
        }
        continue;
      }

      const activeCount = entry.activeCount;
      const spheres = entry.spheres;
      const srcMat = entry.matrices;
      const dstMat = mesh.instanceMatrix.array as Float32Array;
      const srcCol = entry.colors;
      const dstCol = mesh.instanceColor ? (mesh.instanceColor.array as Float32Array) : null;
      const keepForShadow = forceFullForShadow && mesh.castShadow;
      const checkDist = !entry.isSkyline && Number.isFinite(maxPropDist);

      let visCount = 0;

      for (let i = 0; i < activeCount; i++) {
        const sOff = i * 4;
        const sx = spheres[sOff];
        const sy = spheres[sOff + 1];
        const sz = spheres[sOff + 2];
        const sr = spheres[sOff + 3];

        const ddx = sx - cx;
        const ddy = sy - cy;
        const ddz = sz - cz;
        const distSq = ddx * ddx + ddy * ddy + ddz * ddz;

        let visible = false;
        if (keepForShadow) {
          const shadowLim = shadowKeepR + sr;
          if (distSq <= shadowLim * shadowLim) {
            visible = true;
          }
        }

        if (!visible) {
          if (checkDist) {
            const distLim = maxPropDist + sr;
            if (distSq > distLim * distLim) continue;
          }
          testSphere.center.set(sx, sy, sz);
          testSphere.radius = sr;
          if (!frustum.intersectsSphere(testSphere)) continue;
          visible = true;
        }

        if (visible) {
          const sM = i * 16;
          const dM = visCount * 16;
          for (let j = 0; j < 16; j++) {
            dstMat[dM + j] = srcMat[sM + j];
          }
          if (srcCol && dstCol) {
            const sC = i * 3;
            const dC = visCount * 3;
            dstCol[dC] = srcCol[sC];
            dstCol[dC + 1] = srcCol[sC + 1];
            dstCol[dC + 2] = srcCol[sC + 2];
          }
          visCount++;
        }
      }

      mesh.count = visCount;
      mesh.visible = visCount > 0;
      if (visCount > 0) {
        mesh.instanceMatrix.needsUpdate = true;
        if (dstCol && mesh.instanceColor) {
          mesh.instanceColor.needsUpdate = true;
        }
      }
      entry.lastVisibleCount = visCount;
    }
  }

  /** Restores all registered meshes to their full original matrices, colors, and counts. */
  public restoreAll(): void {
    for (let i = 0; i < this.entries.length; i++) {
      const entry = this.entries[i];
      const mesh = entry.mesh;
      const dstMat = mesh.instanceMatrix.array as Float32Array;
      dstMat.set(entry.rawMatrices);
      mesh.instanceMatrix.needsUpdate = true;
      if (entry.rawColors && mesh.instanceColor) {
        const dstCol = mesh.instanceColor.array as Float32Array;
        dstCol.set(entry.rawColors);
        mesh.instanceColor.needsUpdate = true;
      }
      mesh.count = entry.originalCount;
      mesh.visible = !(entry.isSkyline && mesh.userData?.skylineHidden === true);
      entry.lastVisibleCount = entry.originalCount;
    }
    this.dirty = true;
  }

  /** Clears arena entries (preserving skyline entries if `keepSkyline === true`) for clean arena swaps. */
  public clear(keepSkyline = false): void {
    if (keepSkyline) {
      const kept: CulledInstancedEntry[] = [];
      for (let i = 0; i < this.entries.length; i++) {
        const entry = this.entries[i];
        if (entry.isSkyline) {
          kept.push(entry);
        } else {
          this.registeredSet.delete(entry.mesh);
        }
      }
      this.entries = kept;
    } else {
      this.entries.length = 0;
      this.registeredSet.clear();
    }
    this.lastCamX = Number.NaN;
    this.lastForceFullForShadow = false;
    this.lastProjM00 = Number.NaN;
    this.lastProjM11 = Number.NaN;
    this.dirty = true;
  }

  public dispose(): void {
    this.restoreAll();
    this.clear(false);
  }

  public getEntryCount(): number {
    return this.entries.length;
  }
}
