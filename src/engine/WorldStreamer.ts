import type * as THREE from 'three';

export interface StreamedDistrict {
  id: string;
  name: string;
  centerX: number;
  centerZ: number;
  /** Radius of district footprint used to compute edge-relative player distance. */
  radius: number;
  /** Full Always-On UHD interior/prop/light detail group (toggled visible near player). */
  detailGroup: THREE.Object3D;
  /** Lightweight 1-2 DC exterior landmark silhouette visible from afar in exponential fog. */
  horizonShell?: THREE.Object3D | null;
  /** Edge distance (m) at or below which full UHD detail activates (default 145m). */
  activateDist: number;
  /** Edge distance (m) above which detail hides and horizon shell takes over (default 168m). */
  deactivateDist: number;
  /** Live streamed state (true = full UHD detail visible). */
  active: boolean;
}

/**
 * Zero-Allocation Open-World District Streamer for Always-On UHD Mobile WebGL2 (<= 100 DC).
 * Keeps 1-2 DC Landmark Horizon Shells visible across the entire 460m x 300m open world while
 * streaming full UHD district detail groups cleanly around the player with 20m hysteresis.
 */
export class WorldStreamer {
  private readonly districts: StreamedDistrict[] = [];
  private lastPlayerX = Number.NaN;
  private lastPlayerZ = Number.NaN;
  private activeCount = 0;

  public registerDistrict(cfg: Omit<StreamedDistrict, 'active'> & { initialActive?: boolean }): void {
    const active = cfg.initialActive ?? false;
    cfg.detailGroup.visible = active;
    if (cfg.horizonShell) {
      cfg.horizonShell.visible = !active;
    }
    this.districts.push({
      id: cfg.id,
      name: cfg.name,
      centerX: cfg.centerX,
      centerZ: cfg.centerZ,
      radius: cfg.radius,
      detailGroup: cfg.detailGroup,
      horizonShell: cfg.horizonShell ?? null,
      activateDist: cfg.activateDist,
      deactivateDist: cfg.deactivateDist,
      active
    });
    this.lastPlayerX = Number.NaN;
    this.lastPlayerZ = Number.NaN;
  }

  /**
   * Updates streamed district visibility with zero heap allocations.
   * Returns true if any district toggled active state (so caller can mark CameraFrustumCuller/shadows dirty).
   */
  public update(playerX: number, playerZ: number, force = false): boolean {
    if (this.districts.length === 0) return false;
    if (!force && Number.isFinite(this.lastPlayerX)) {
      const dx = playerX - this.lastPlayerX;
      const dz = playerZ - this.lastPlayerZ;
      if (dx * dx + dz * dz < 4.0) return false; // 2.0m movement threshold
    }
    this.lastPlayerX = playerX;
    this.lastPlayerZ = playerZ;

    let changed = false;
    let activeNow = 0;

    for (let i = 0; i < this.districts.length; i++) {
      const d = this.districts[i];
      const distToCenter = Math.hypot(playerX - d.centerX, playerZ - d.centerZ);
      const edgeDist = Math.max(0, distToCenter - d.radius);

      let nextActive = d.active;
      if (force) {
        nextActive = edgeDist <= d.activateDist;
      } else if (!d.active && edgeDist <= d.activateDist) {
        nextActive = true;
      } else if (d.active && edgeDist >= d.deactivateDist) {
        nextActive = false;
      }

      if (nextActive !== d.active || force) {
        if (nextActive !== d.active) changed = true;
        d.active = nextActive;
        d.detailGroup.visible = nextActive;
        if (d.horizonShell) {
          d.horizonShell.visible = !nextActive;
        }
      }
      if (d.active) activeNow++;
    }

    this.activeCount = activeNow;
    return changed;
  }

  /**
   * Updates activation/deactivation hysteresis distances for all registered districts in place
   * (zero heap allocations). When player coordinates are provided, immediately refreshes district visibility.
   */
  public setStreamDistances(activateDist: number, deactivateDist: number, px?: number, pz?: number): boolean {
    const safeActivate = Math.max(20, activateDist);
    const safeDeactivate = Math.max(safeActivate + 10, deactivateDist);
    for (let i = 0; i < this.districts.length; i++) {
      const d = this.districts[i];
      d.activateDist = safeActivate;
      d.deactivateDist = safeDeactivate;
    }
    this.lastPlayerX = Number.NaN;
    this.lastPlayerZ = Number.NaN;
    if (typeof px === 'number' && typeof pz === 'number' && Number.isFinite(px) && Number.isFinite(pz)) {
      return this.update(px, pz, true);
    }
    return false;
  }

  public getActiveDistrictCount(): number {
    return this.activeCount;
  }

  public getDistrictCount(): number {
    return this.districts.length;
  }

  public isDistrictActive(id: string): boolean {
    for (let i = 0; i < this.districts.length; i++) {
      if (this.districts[i].id === id) return this.districts[i].active;
    }
    return false;
  }

  public getDistricts(): readonly StreamedDistrict[] {
    return this.districts;
  }

  public dispose(): void {
    this.districts.length = 0;
    this.activeCount = 0;
    this.lastPlayerX = Number.NaN;
    this.lastPlayerZ = Number.NaN;
  }
}
