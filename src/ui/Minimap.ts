import type { ArenaData, ArenaTheaterLzMeta, MinimapFeature, MinimapRect } from '../world/ArenaTypes';
import type { AIDirector } from '../gameplay/AIDirector';
import type { FactionMatrix } from '../gameplay/FactionMatrix';
import type { PlayerController } from '../gameplay/PlayerController';

export interface MinimapSmokeCloudLike {
  active?: boolean;
  x: number;
  z: number;
  radius: number;
  remainingSec?: number;
  durationSec?: number;
}

export interface MinimapOverlayOptions {
  smokeClouds?: readonly MinimapSmokeCloudLike[] | null;
  enemyGrenadePos?: { x: number; z: number } | null;
}

interface ExtendedDirectorMinimapFields {
  convoyEventActive?: boolean;
  convoyPos?: { x: number; z: number };
  helipadPos?: { x: number; z: number };
  customWaypoint?: { x: number; z: number } | null;
  smokeClouds?: readonly MinimapSmokeCloudLike[] | null;
  enemyGrenadePos?: { x: number; z: number } | null;
}

interface ExtendedDirectorViewMinimapFields {
  uplinkActive?: boolean;
  convoyEventActive?: boolean;
  convoyPos?: { x: number; z: number };
  contractsDone?: number;
  contractsTotal?: number;
  poisDiscovered?: number;
  poisTotal?: number;
}

interface MinimapTerminalLike {
  id?: string;
  kind?: string;
  position: { x: number; z: number };
  activated?: boolean;
}

interface MinimapTransitGateLike {
  position: { x: number; z: number };
  unlocked?: boolean;
}

interface ExtendedArenaMinimapFields {
  terminals?: readonly MinimapTerminalLike[];
  transitGate?: MinimapTransitGateLike | null;
}

const ALPHA_STEPS = 16;
function buildRgbaLut(r: number, g: number, b: number): readonly string[] {
  const lut: string[] = new Array(ALPHA_STEPS + 1);
  for (let i = 0; i <= ALPHA_STEPS; i++) {
    lut[i] = `rgba(${r}, ${g}, ${b}, ${(i / ALPHA_STEPS).toFixed(2)})`;
  }
  return lut;
}
function sampleRgbaLut(lut: readonly string[], alpha: number): string {
  const idx = Math.max(0, Math.min(ALPHA_STEPS, Math.round(alpha * ALPHA_STEPS)));
  return lut[idx];
}

const LUT_UPLINK_CYAN = buildRgbaLut(54, 215, 240);
const LUT_LZ_GREEN = buildRgbaLut(62, 232, 124);
const LUT_TERM_AMBER = buildRgbaLut(255, 192, 56);
const LUT_TERM_CYAN = buildRgbaLut(54, 224, 255);
const LUT_GATE_OPEN = buildRgbaLut(56, 248, 138);
const LUT_GATE_LOCKED = buildRgbaLut(236, 60, 52);
const LUT_CONVOY_GREEN = buildRgbaLut(116, 244, 134);
const LUT_FLARE_RED = buildRgbaLut(255, 84, 54);
const LUT_GUN_AMBER = buildRgbaLut(230, 180, 90);
const LUT_BOSS_PURGE = buildRgbaLut(255, 168, 52);
const LUT_BOSS_INFECTED = buildRgbaLut(255, 42, 86);
const LUT_SMOKE_FILL = buildRgbaLut(172, 186, 198);
const LUT_SMOKE_EDGE = buildRgbaLut(218, 230, 240);
const LUT_GRENADE_DANGER = buildRgbaLut(255, 58, 48);
const LUT_WAYPOINT_GOLD = buildRgbaLut(250, 204, 21);
const LUT_SAFEHOUSE_CYAN = buildRgbaLut(34, 211, 238);

/**
 * Zero-GPU-Overhead HTML5 Canvas 2D Circular Tactical Radar Minimap & Interactive Full Tactical World Map.
 * Dynamically pre-bakes any arena's static footprint ONCE into offscreen canvases via rebuild(arena):
 *  - Compact arenas (Ward 5, Sector 7, Sektor-9): 168x168 circular overview + 512x340 full map
 *  - Open World (New Meridian 460m x 300m): 512x340 full tactical map blitted as a zero-alloc 78m
 *    player-centered sliding radar viewport, plus interactive Full Map overlay with Custom Waypoint pinning.
 */
export class CircularMinimap {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private staticLayer: HTMLCanvasElement;
  private fullWorldLayer: HTMLCanvasElement;
  private topoBakeCanvas: HTMLCanvasElement | null = null;
  private hasTopoBaseLayer = false;
  private theaterPlateImg: HTMLImageElement | null = null;
  private theaterPlateLoaded = false;
  private theaterPlateLoading = false;
  private readonly labelRects = new Float32Array(160); // max 40 rects * [x0, y0, x1, y1]
  private labelRectCount = 0;
  private arena: ArenaData;

  private readonly size = 168;
  private readonly pad = 12;
  private readonly fullW = 512;
  private readonly fullH = 340;
  private readonly fullPad = 14;
  private readonly radarWorldRadius = 78; // 78m player-centered sliding radar on Open World
  private centerX = 0;
  private centerZ = 0;
  private scale = 1;
  private fullScale = 1;
  private isOpenWorld = false;
  // Live transform state updated at top of render() (zero per-frame heap allocations!)
  private viewCenterX = 0;
  private viewCenterZ = 0;
  private activeScale = 1;
  private primaryHelipadOrigX = 0;
  private primaryHelipadOrigZ = 0;

  constructor(canvas: HTMLCanvasElement, arena: ArenaData) {
    this.canvas = canvas;
    this.canvas.width = this.size;
    this.canvas.height = this.size;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D context unavailable for minimap');
    this.ctx = ctx;

    this.staticLayer = document.createElement('canvas');
    this.staticLayer.width = this.size;
    this.staticLayer.height = this.size;
    this.fullWorldLayer = document.createElement('canvas');
    this.fullWorldLayer.width = this.fullW;
    this.fullWorldLayer.height = this.fullH;
    this.arena = arena;
    this.rebuild(arena);
  }

  /**
   * Re-bakes the offscreen static radar and 512x340 full-world tactical layers whenever switching arenas.
   */
  public rebuild(arena: ArenaData): void {
    this.arena = arena;
    const b = arena.bounds;
    this.centerX = (b.minX + b.maxX) * 0.5;
    this.centerZ = (b.minZ + b.maxZ) * 0.5;
    if (arena.helipadCenter) {
      this.primaryHelipadOrigX = arena.helipadCenter.x;
      this.primaryHelipadOrigZ = arena.helipadCenter.z;
    }
    const spanX = Math.max(24, b.maxX - b.minX);
    const spanZ = Math.max(24, b.maxZ - b.minZ);
    const worldSpan = Math.max(spanX, spanZ) + 6;
    this.scale = (this.size - this.pad * 2) / worldSpan;
    this.isOpenWorld = Boolean(arena.isOpenWorld) || Math.max(spanX, spanZ) > 220;
    this.fullScale = Math.min(
      (this.fullW - this.fullPad * 2) / (spanX + 8),
      (this.fullH - this.fullPad * 2) / (spanZ + 8)
    );
    this.viewCenterX = this.centerX;
    this.viewCenterZ = this.centerZ;
    this.activeScale = this.scale;
    if (!this.isOpenWorld) {
      this.bakeStaticMap(arena);
    }
    this.bakeFullWorldMap(arena);
  }

  private worldToPxX(wx: number): number {
    return this.size * 0.5 + (wx - this.viewCenterX) * this.activeScale;
  }

  private worldToPxY(wz: number): number {
    return this.size * 0.5 + (wz - this.viewCenterZ) * this.activeScale;
  }

  private worldToFullX(wx: number): number {
    return this.fullW * 0.5 + (wx - this.centerX) * this.fullScale;
  }

  private worldToFullY(wz: number): number {
    return this.fullH * 0.5 + (wz - this.centerZ) * this.fullScale;
  }

  private drawLegacyRect(c: CanvasRenderingContext2D, rect: MinimapRect): void {
    const cx = this.worldToPxX(rect.x);
    const cy = this.worldToPxY(rect.z);
    const rw = rect.w * this.scale;
    const rh = rect.h * this.scale;

    c.save();
    c.translate(cx, cy);
    if (rect.angle) c.rotate(-rect.angle);

    if (rect.kind === 'zone_red') {
      c.fillStyle = 'rgba(215, 52, 42, 0.16)';
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
    } else if (rect.kind === 'zone_yellow') {
      c.fillStyle = 'rgba(232, 178, 48, 0.14)';
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
    } else if (rect.kind === 'helipad') {
      c.fillStyle = 'rgba(46, 214, 108, 0.18)';
      c.strokeStyle = 'rgba(65, 240, 128, 0.65)';
      c.lineWidth = 1.2;
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
      c.strokeRect(-rw / 2, -rh / 2, rw, rh);
      c.fillStyle = 'rgba(235, 200, 68, 0.85)';
      c.font = 'bold 9px monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText('H', 0, 0);
    } else if (rect.kind === 'railcar') {
      c.fillStyle = '#5e463b';
      c.strokeStyle = '#907060';
      c.lineWidth = 0.8;
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
      c.strokeRect(-rw / 2, -rh / 2, rw, rh);
    } else if (rect.kind === 'watchtower') {
      c.fillStyle = '#d49d35';
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
    } else if (rect.kind === 'building') {
      c.fillStyle = '#3d464f';
      c.fillRect(-rw / 2, -rh / 2, rw, rh);
    } else if (rect.kind === 'barrier') {
      c.fillStyle = '#737d85';
      c.fillRect(-rw / 2, -rh / 2, Math.max(2, rw), Math.max(1.5, rh));
    }
    c.restore();
  }

  private drawFeature(c: CanvasRenderingContext2D, feat: MinimapFeature): void {
    if (feat.type === 'line') {
      const x0 = this.worldToPxX(feat.x0);
      const y0 = this.worldToPxY(feat.z0);
      const x1 = this.worldToPxX(feat.x1);
      const y1 = this.worldToPxY(feat.z1);
      c.save();
      c.strokeStyle = feat.stroke ?? 'rgba(155, 175, 188, 0.3)';
      c.lineWidth = feat.lineWidth ?? 1;
      if (feat.dashed) c.setLineDash([4, 3]);
      c.beginPath();
      c.moveTo(x0, y0);
      c.lineTo(x1, y1);
      c.stroke();
      c.restore();
      return;
    }

    if (feat.type === 'circle') {
      const cx = this.worldToPxX(feat.x);
      const cy = this.worldToPxY(feat.z);
      const r = Math.max(1.8, feat.radius * this.scale);
      c.save();
      c.beginPath();
      c.arc(cx, cy, r, 0, Math.PI * 2);
      if (feat.fill) {
        c.fillStyle = feat.fill;
        c.fill();
      }
      if (feat.stroke) {
        c.strokeStyle = feat.stroke;
        c.lineWidth = feat.lineWidth ?? 1;
        c.stroke();
      }
      if (feat.label) {
        c.fillStyle = feat.labelColor ?? 'rgba(232, 240, 246, 0.85)';
        c.font = 'bold 8px monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.fillText(feat.label, cx, cy);
      }
      c.restore();
      return;
    }

    // feat.type === 'rect'
    const cx = this.worldToPxX(feat.x);
    const cy = this.worldToPxY(feat.z);
    const isThin = feat.kind === 'barrier' || feat.kind === 'prop';
    const rw = isThin ? Math.max(2, feat.w * this.scale) : Math.max(1.2, feat.w * this.scale);
    const rh = isThin ? Math.max(1.5, feat.h * this.scale) : Math.max(1.2, feat.h * this.scale);

    c.save();
    c.translate(cx, cy);
    if (feat.angle) c.rotate(-feat.angle);

    let fill = feat.fill;
    if (!fill) {
      if (feat.kind === 'zone_red') fill = 'rgba(215, 52, 42, 0.16)';
      else if (feat.kind === 'zone_yellow') fill = 'rgba(232, 178, 48, 0.14)';
      else if (feat.kind === 'helipad') fill = 'rgba(46, 214, 108, 0.18)';
      else if (feat.kind === 'catwalk') fill = 'rgba(212, 150, 74, 0.34)';
      else if (feat.kind === 'corridor') fill = 'rgba(72, 175, 196, 0.16)';
      else if (feat.kind === 'courtyard') fill = 'rgba(130, 155, 170, 0.12)';
      else if (feat.kind === 'railcar') fill = '#5e463b';
      else if (feat.kind === 'watchtower') fill = '#d49d35';
      else if (feat.kind === 'building') fill = '#3d464f';
      else if (feat.kind === 'barrier') fill = '#737d85';
      else fill = '#4d5863';
    }

    c.fillStyle = fill;
    c.fillRect(-rw / 2, -rh / 2, rw, rh);

    const stroke =
      feat.stroke ??
      (feat.kind === 'helipad'
        ? 'rgba(65, 240, 128, 0.68)'
        : feat.kind === 'catwalk'
        ? 'rgba(235, 178, 92, 0.58)'
        : undefined);
    if (stroke) {
      c.strokeStyle = stroke;
      c.lineWidth = feat.lineWidth ?? 1;
      c.strokeRect(-rw / 2, -rh / 2, rw, rh);
    }

    const label = feat.label ?? (feat.kind === 'helipad' ? 'H' : undefined);
    if (label) {
      c.fillStyle = feat.labelColor ?? (feat.kind === 'helipad' ? 'rgba(235, 200, 68, 0.88)' : 'rgba(220, 232, 242, 0.82)');
      c.font = 'bold 8.5px monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText(label, 0, 0);
    }
    c.restore();
  }

  private bakeStaticMap(arena: ArenaData): void {
    const c = this.staticLayer.getContext('2d');
    if (!c) return;
    const s = this.size;

    c.clearRect(0, 0, s, s);
    c.fillStyle = '#0d1216';
    c.fillRect(0, 0, s, s);

    // Subtle radar range rings & tactical axes
    c.strokeStyle = 'rgba(130, 165, 185, 0.13)';
    c.lineWidth = 1;
    for (const r of [28, 54, 78]) {
      c.beginPath();
      c.arc(s * 0.5, s * 0.5, r, 0, Math.PI * 2);
      c.stroke();
    }
    c.strokeStyle = 'rgba(130, 165, 185, 0.08)';
    c.beginPath();
    c.moveTo(s * 0.5, 8);
    c.lineTo(s * 0.5, s - 8);
    c.moveTo(8, s * 0.5);
    c.lineTo(s - 8, s * 0.5);
    c.stroke();

    // Arena boundary outline derived dynamically from arena.bounds
    const bx0 = this.worldToPxX(arena.bounds.minX);
    const by0 = this.worldToPxY(arena.bounds.minZ);
    const bw = (arena.bounds.maxX - arena.bounds.minX) * this.scale;
    const bh = (arena.bounds.maxZ - arena.bounds.minZ) * this.scale;
    c.strokeStyle = 'rgba(165, 192, 208, 0.22)';
    c.lineWidth = 1;
    c.strokeRect(bx0, by0, bw, bh);

    // Draw dynamic minimapFeatures (preferred) or fall back to legacy minimapRects
    let hasHelipadFeature = false;
    if (arena.minimapFeatures && arena.minimapFeatures.length > 0) {
      for (let i = 0; i < arena.minimapFeatures.length; i++) {
        const feat = arena.minimapFeatures[i];
        if (feat.type === 'rect' && feat.kind === 'helipad') {
          hasHelipadFeature = true;
        }
        this.drawFeature(c, feat);
      }
    } else if (arena.minimapRects && arena.minimapRects.length > 0) {
      for (let i = 0; i < arena.minimapRects.length; i++) {
        const rect = arena.minimapRects[i];
        if (rect.kind === 'helipad') hasHelipadFeature = true;
        this.drawLegacyRect(c, rect);
      }
    }

    // Subtle waist-high cover ticks derived from arena.coverNodes
    if (arena.coverNodes && arena.coverNodes.length > 0) {
      c.fillStyle = 'rgba(162, 188, 204, 0.28)';
      for (let i = 0; i < arena.coverNodes.length; i++) {
        const node = arena.coverNodes[i];
        if (!node.isWaistHigh) continue;
        const cx = this.worldToPxX(node.position.x);
        const cy = this.worldToPxY(node.position.z);
        c.fillRect(cx - 0.9, cy - 0.9, 1.8, 1.8);
      }
    }

    // Fallback Helipad LZ marker if arena features did not explicitly include one
    if (!hasHelipadFeature && arena.helipadCenter) {
      const hx = this.worldToPxX(arena.helipadCenter.x);
      const hy = this.worldToPxY(arena.helipadCenter.z);
      const hr = Math.max(7, 11 * this.scale);
      c.save();
      c.fillStyle = 'rgba(46, 214, 108, 0.18)';
      c.strokeStyle = 'rgba(65, 240, 128, 0.68)';
      c.lineWidth = 1.2;
      c.fillRect(hx - hr, hy - hr, hr * 2, hr * 2);
      c.strokeRect(hx - hr, hy - hr, hr * 2, hr * 2);
      c.fillStyle = 'rgba(235, 200, 68, 0.9)';
      c.font = 'bold 9px monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText('H', hx, hy);
      c.restore();
    }
  }

  private drawFullRect(c: CanvasRenderingContext2D, rect: MinimapRect): void {
    const cx = this.worldToFullX(rect.x);
    const cy = this.worldToFullY(rect.z);
    const rw = Math.max(1.5, rect.w * this.fullScale);
    const rh = Math.max(1.5, rect.h * this.fullScale);

    c.save();
    c.translate(cx, cy);
    if (rect.angle) c.rotate(-rect.angle);

    if (rect.kind === 'zone_red') {
      c.fillStyle = 'rgba(215, 52, 42, 0.16)';
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'zone_yellow') {
      c.fillStyle = 'rgba(232, 178, 48, 0.14)';
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'helipad') {
      c.fillStyle = 'rgba(46, 214, 108, 0.18)';
      c.strokeStyle = 'rgba(65, 240, 128, 0.72)';
      c.lineWidth = 1.4;
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
      c.strokeRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'railcar') {
      c.fillStyle = '#6b4f42';
      c.strokeStyle = '#9a7866';
      c.lineWidth = 0.8;
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
      c.strokeRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'watchtower') {
      c.fillStyle = '#d49d35';
      c.strokeStyle = '#f8d474';
      c.lineWidth = 0.9;
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
      c.strokeRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'building') {
      c.fillStyle = '#3d4956';
      c.strokeStyle = '#64748b';
      c.lineWidth = 0.7;
      c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
      c.strokeRect(-rw * 0.5, -rh * 0.5, rw, rh);
    } else if (rect.kind === 'barrier') {
      c.fillStyle = '#7f8c96';
      c.fillRect(-rw * 0.5, -rh * 0.5, Math.max(2.2, rw), Math.max(1.8, rh));
    }
    c.restore();
  }

  private drawFullFeature(
    c: CanvasRenderingContext2D,
    feat: MinimapFeature,
    drawLabels: boolean
  ): void {
    if (feat.type === 'line') {
      const x0 = this.worldToFullX(feat.x0);
      const y0 = this.worldToFullY(feat.z0);
      const x1 = this.worldToFullX(feat.x1);
      const y1 = this.worldToFullY(feat.z1);
      c.save();
      c.strokeStyle = feat.stroke ?? 'rgba(155, 175, 188, 0.36)';
      c.lineWidth = feat.lineWidth ?? 1.2;
      if (feat.dashed) c.setLineDash([5, 4]);
      c.beginPath();
      c.moveTo(x0, y0);
      c.lineTo(x1, y1);
      c.stroke();
      c.restore();
      return;
    }

    if (feat.type === 'circle') {
      const cx = this.worldToFullX(feat.x);
      const cy = this.worldToFullY(feat.z);
      const r = Math.max(3.5, feat.radius * this.fullScale);
      c.save();
      c.beginPath();
      c.arc(cx, cy, r, 0, Math.PI * 2);
      if (feat.fill) {
        c.fillStyle = feat.fill;
        c.fill();
      }
      if (feat.stroke) {
        c.strokeStyle = feat.stroke;
        c.lineWidth = feat.lineWidth ?? 1.5;
        c.stroke();
      }
      if (drawLabels && feat.label) {
        c.font = 'bold 9px monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.strokeStyle = 'rgba(6, 10, 15, 0.92)';
        c.lineWidth = 2.6;
        c.strokeText(feat.label, cx, cy);
        c.fillStyle = feat.labelColor ?? 'rgba(232, 240, 246, 0.92)';
        c.fillText(feat.label, cx, cy);
      }
      c.restore();
      return;
    }

    // feat.type === 'rect'
    const cx = this.worldToFullX(feat.x);
    const cy = this.worldToFullY(feat.z);
    const isThin = feat.kind === 'barrier' || feat.kind === 'prop';
    const rw = isThin ? Math.max(2.2, feat.w * this.fullScale) : Math.max(1.8, feat.w * this.fullScale);
    const rh = isThin ? Math.max(1.8, feat.h * this.fullScale) : Math.max(1.8, feat.h * this.fullScale);

    c.save();
    c.translate(cx, cy);
    if (feat.angle) c.rotate(-feat.angle);

    let fill = feat.fill;
    if (!fill) {
      if (feat.kind === 'zone_red') fill = 'rgba(215, 52, 42, 0.16)';
      else if (feat.kind === 'zone_yellow') fill = 'rgba(232, 178, 48, 0.14)';
      else if (feat.kind === 'helipad') fill = 'rgba(46, 214, 108, 0.18)';
      else if (feat.kind === 'catwalk') fill = 'rgba(212, 150, 74, 0.34)';
      else if (feat.kind === 'corridor') fill = 'rgba(72, 175, 196, 0.16)';
      else if (feat.kind === 'courtyard') fill = 'rgba(130, 155, 170, 0.12)';
      else if (feat.kind === 'railcar') fill = '#6b4f42';
      else if (feat.kind === 'watchtower') fill = '#d49d35';
      else if (feat.kind === 'building') fill = '#3d4956';
      else if (feat.kind === 'barrier') fill = '#7f8c96';
      else fill = '#4d5863';
    }

    c.fillStyle = fill;
    c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);

    const stroke =
      feat.stroke ??
      (feat.kind === 'helipad'
        ? 'rgba(65, 240, 128, 0.68)'
        : feat.kind === 'catwalk'
        ? 'rgba(235, 178, 92, 0.58)'
        : undefined);
    if (stroke) {
      c.strokeStyle = stroke;
      c.lineWidth = feat.lineWidth ?? 1.1;
      c.strokeRect(-rw * 0.5, -rh * 0.5, rw, rh);
    }

    if (drawLabels) {
      const label = feat.label ?? (feat.kind === 'helipad' ? 'H' : undefined);
      if (label) {
        c.font = 'bold 9.5px monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.strokeStyle = 'rgba(6, 10, 15, 0.92)';
        c.lineWidth = 2.8;
        c.strokeText(label, 0, 0);
        c.fillStyle = feat.labelColor ?? (feat.kind === 'helipad' ? '#facc15' : 'rgba(220, 232, 242, 0.88)');
        c.fillText(label, 0, 0);
      }
    }
    c.restore();
  }

  /**
   * Bakes the 512x340 full-world tactical layout ONCE on arena mount.
   * Draws underlays (roads/zones/rails) -> minimapRects structures -> cover ticks -> helipad circles & crisp haloed labels.
   */
  private ensureTheaterPlateLoaded(): boolean {
    if (this.theaterPlateLoaded && this.theaterPlateImg && this.theaterPlateImg.naturalWidth > 0) {
      return true;
    }
    const existing = document.querySelector<HTMLImageElement>('.world-map-plate-bg');
    if (existing && existing.complete && existing.naturalWidth > 0) {
      this.theaterPlateImg = existing;
      this.theaterPlateLoaded = true;
      return true;
    }
    if (!this.theaterPlateLoading) {
      this.theaterPlateLoading = true;
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        this.theaterPlateImg = img;
        this.theaterPlateLoaded = true;
        this.theaterPlateLoading = false;
        if (this.hasTopoBaseLayer) {
          this.bakeFullWorldMap(this.arena);
        }
      };
      img.onerror = () => {
        this.theaterPlateLoading = false;
      };
      img.src = existing?.getAttribute('src') || 'assets/textures/ui/theater_map_plate.jpg';
    }
    return false;
  }

  private bakeFullWorldMap(arena: ArenaData): void {
    const c = this.fullWorldLayer.getContext('2d');
    if (!c) return;
    const W = this.fullW;
    const H = this.fullH;

    c.clearRect(0, 0, W, H);
    c.fillStyle = '#0a0b0c';
    c.fillRect(0, 0, W, H);

    const b = arena.bounds;
    const hasTopo = typeof arena.bakeMapBaseLayer === 'function';
    this.hasTopoBaseLayer = hasTopo;

    if (hasTopo && arena.bakeMapBaseLayer) {
      const plateReady = this.ensureTheaterPlateLoaded();
      if (plateReady && this.theaterPlateImg) {
        // Cover-fit 16:9 theater_map_plate.jpg onto 512x340 cleanly with zero stretching
        const iw = this.theaterPlateImg.naturalWidth || 1280;
        const ih = this.theaterPlateImg.naturalHeight || 720;
        const imgAspect = iw / ih;
        const dstAspect = W / H;
        let sx = 0;
        let sy = 0;
        let sw = iw;
        let sh = ih;
        if (imgAspect > dstAspect) {
          sw = ih * dstAspect;
          sx = (iw - sw) * 0.5;
        } else {
          sh = iw / dstAspect;
          sy = (ih - sh) * 0.5;
        }
        c.save();
        c.globalAlpha = 0.66;
        c.drawImage(this.theaterPlateImg, sx, sy, sw, sh, 0, 0, W, H);
        c.globalAlpha = 1;
        c.restore();
      }

      // Compute exact world bounds mapped onto canvas (0..W, 0..H) so ImageData aligns 1:1 with worldToFullX/Y
      const mapBounds = {
        minX: this.centerX - (W * 0.5) / this.fullScale,
        maxX: this.centerX + (W * 0.5) / this.fullScale,
        minZ: this.centerZ - (H * 0.5) / this.fullScale,
        maxZ: this.centerZ + (H * 0.5) / this.fullScale
      };
      // Bake at 256x170 (~4x faster on mount) then smoothly upscale onto 512x340 offscreen cache (0 per-frame cost!)
      const bakeW = 256;
      const bakeH = 170;
      if (!this.topoBakeCanvas) {
        this.topoBakeCanvas = document.createElement('canvas');
        this.topoBakeCanvas.width = bakeW;
        this.topoBakeCanvas.height = bakeH;
      }
      const tc = this.topoBakeCanvas.getContext('2d');
      if (tc) {
        const img = arena.bakeMapBaseLayer(bakeW, bakeH, mapBounds);
        if (plateReady) {
          // Make flat urban concrete slab pixels (56,60,64) and terrain fills translucent so the satellite photo shines through,
          // while preserving crisp contour hairlines, roads/bridges, and subtle river/bay tint at 1:1 game coordinates!
          const d = img.data;
          for (let i = 0; i < d.length; i += 4) {
            const r = d[i];
            const g = d[i + 1];
            const bl = d[i + 2];
            const isFlatUrban =
              Math.abs(r - 56) <= 4 && Math.abs(g - 60) <= 4 && Math.abs(bl - 64) <= 4;
            const isUrbanGrid =
              Math.abs(r - 74) <= 4 && Math.abs(g - 78) <= 4 && Math.abs(bl - 82) <= 4;
            const isContour =
              r < 34 &&
              g < 36 &&
              bl < 34 &&
              Math.abs(r - g) <= 4 &&
              Math.abs(g - bl) <= 4;
            const isWater = bl > g && bl > r + 4 && bl <= 125;
            const isRoadOrBridge =
              (r >= 78 && r > bl + 12 && r >= g) ||
              (r >= 98 && Math.abs(r - g) <= 14 && Math.abs(g - bl) <= 16);
            if (isFlatUrban) {
              d[i + 3] = 42;
            } else if (isUrbanGrid) {
              d[i + 3] = 95;
            } else if (isContour) {
              d[i + 3] = 165;
            } else if (isRoadOrBridge) {
              d[i + 3] = 140;
            } else if (isWater) {
              d[i + 3] = 92;
            } else {
              d[i + 3] = 48;
            }
          }
        }
        tc.putImageData(img, 0, 0);
        c.save();
        c.imageSmoothingEnabled = true;
        c.imageSmoothingQuality = 'high';
        c.drawImage(this.topoBakeCanvas, 0, 0, W, H);
        // Subtle dark ops-table vignette for crisp bone-white / rust-red overlay legibility
        c.fillStyle = plateReady ? 'rgba(6, 8, 10, 0.16)' : 'rgba(6, 8, 9, 0.24)';
        c.fillRect(0, 0, W, H);
        c.restore();
      }
    }

    // Subtle tactical grid
    const gridStep = this.isOpenWorld ? 80 : 20;
    c.strokeStyle = hasTopo ? 'rgba(236, 234, 228, 0.10)' : 'rgba(120, 160, 185, 0.08)';
    c.lineWidth = 1;
    c.beginPath();
    const startX = Math.ceil(b.minX / gridStep) * gridStep;
    for (let wx = startX; wx <= b.maxX; wx += gridStep) {
      const gx = this.worldToFullX(wx);
      c.moveTo(gx, this.worldToFullY(b.minZ));
      c.lineTo(gx, this.worldToFullY(b.maxZ));
    }
    const startZ = Math.ceil(b.minZ / gridStep) * gridStep;
    for (let wz = startZ; wz <= b.maxZ; wz += gridStep) {
      const gy = this.worldToFullY(wz);
      c.moveTo(this.worldToFullX(b.minX), gy);
      c.lineTo(this.worldToFullX(b.maxX), gy);
    }
    c.stroke();

    // Arena boundary outline
    const bx0 = this.worldToFullX(b.minX);
    const by0 = this.worldToFullY(b.minZ);
    const bw = (b.maxX - b.minX) * this.fullScale;
    const bh = (b.maxZ - b.minZ) * this.fullScale;
    c.strokeStyle = hasTopo ? 'rgba(236, 234, 228, 0.30)' : 'rgba(165, 200, 220, 0.32)';
    c.lineWidth = 1.2;
    c.strokeRect(bx0, by0, bw, bh);

    if (hasTopo) {
      // Topographic satellite layer already depicts terrain, water, pine canopy, roads, pads & bridges at 1:1 parity.
      // Overlay only lightweight structure footprints & crisp biome labels (never bulky district rectangles!).
      if (arena.minimapRects && arena.minimapRects.length > 0) {
        c.save();
        for (let i = 0; i < arena.minimapRects.length; i++) {
          const rect = arena.minimapRects[i];
          if (rect.kind === 'zone_red' || rect.kind === 'zone_yellow' || rect.kind === 'helipad') continue;
          const rx = this.worldToFullX(rect.x);
          const ry = this.worldToFullY(rect.z);
          const rw = Math.max(1.2, rect.w * this.fullScale);
          const rh = Math.max(1.2, rect.h * this.fullScale);
          c.save();
          c.translate(rx, ry);
          if (rect.angle) c.rotate(-rect.angle);
          if (rect.kind === 'railcar') {
            c.fillStyle = 'rgba(116, 78, 58, 0.56)';
          } else if (rect.kind === 'watchtower') {
            c.fillStyle = 'rgba(181, 56, 46, 0.80)';
          } else if (rect.kind === 'building') {
            c.fillStyle = 'rgba(30, 34, 36, 0.42)';
          } else {
            c.fillStyle = 'rgba(190, 186, 174, 0.28)';
          }
          c.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
          c.restore();
        }
        c.restore();
      }

      // Subtle biome region captions matching exact theater coordinates
      const biomeLabels: ReadonlyArray<readonly [string, number, number]> = [
        ['FOB VANGUARD', -145, -318],
        ['TIMBER CAMP', 190, -296],
        ['RIVER VALLEY', 24, -166],
        ['WARD 5', -156, -86],
        ['SECTOR 7', 0, -86],
        ['SEKTOR-9', 158, 12],
        ['COASTAL PORT', 192, 148]
      ];
      c.save();
      c.font = 'bold 8.5px monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      for (let i = 0; i < biomeLabels.length; i++) {
        const [txt, wx, wz] = biomeLabels[i];
        const lx = this.worldToFullX(wx);
        const ly = this.worldToFullY(wz);
        if (lx < 16 || lx > W - 16 || ly < 10 || ly > H - 10) continue;
        c.strokeStyle = 'rgba(6, 7, 8, 0.88)';
        c.lineWidth = 2.6;
        c.strokeText(txt, lx, ly);
        c.fillStyle = 'rgba(236, 234, 228, 0.72)';
        c.fillText(txt, lx, ly);
      }
      c.restore();
      return;
    }

    // Pass 1: minimapFeatures underlays (roads, district tints, dashed rail lines — deferring circles & labels on Open World!)
    let hasHelipadFeature = false;
    const feats = arena.minimapFeatures;
    if (feats && feats.length > 0) {
      for (let i = 0; i < feats.length; i++) {
        const f = feats[i];
        if (f.type === 'circle' || (f.type === 'rect' && f.kind === 'helipad')) {
          hasHelipadFeature = true;
          if (this.isOpenWorld && f.type === 'circle') continue;
        }
        this.drawFullFeature(c, f, !this.isOpenWorld);
      }
    }

    // Pass 2: minimapRects structures (buildings, walls, railcars, watchtower, barriers!)
    if ((this.isOpenWorld || !feats || feats.length === 0) && arena.minimapRects && arena.minimapRects.length > 0) {
      for (let i = 0; i < arena.minimapRects.length; i++) {
        const rect = arena.minimapRects[i];
        if (rect.kind === 'helipad') hasHelipadFeature = true;
        this.drawFullRect(c, rect);
      }
    }

    // Pass 3: subtle waist-high cover micro-ticks
    if (arena.coverNodes && arena.coverNodes.length > 0) {
      c.fillStyle = 'rgba(162, 188, 204, 0.25)';
      for (let i = 0; i < arena.coverNodes.length; i++) {
        const node = arena.coverNodes[i];
        if (!node.isWaistHigh) continue;
        const cx = this.worldToFullX(node.position.x);
        const cy = this.worldToFullY(node.position.z);
        c.fillRect(cx - 1, cy - 1, 2, 2);
      }
    }

    // Pass 4: Open-World helipad circles + crisp haloed district & road labels painted cleanly ON TOP of walls
    if (this.isOpenWorld && feats && feats.length > 0) {
      for (let i = 0; i < feats.length; i++) {
        const f = feats[i];
        if (f.type === 'circle') {
          this.drawFullFeature(c, f, true);
        }
      }
      for (let i = 0; i < feats.length; i++) {
        const f = feats[i];
        if (f.type !== 'rect' || !f.label) continue;
        const isDistrict = f.kind !== 'corridor';
        const labelWorldX = f.label === 'MERIDIAN BLVD' ? -48 : f.x;
        const lx = this.worldToFullX(labelWorldX);
        // Position district titles cleanly just above their district top border so they never touch LZ icons or POIs
        const ly = isDistrict
          ? this.worldToFullY(f.z - f.h * 0.5 - 5.5)
          : this.worldToFullY(f.z);
        c.save();
        c.font = isDistrict ? 'bold 10px monospace' : 'bold 8.5px monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.strokeStyle = 'rgba(6, 10, 15, 0.94)';
        c.lineWidth = 3.0;
        c.strokeText(f.label, lx, ly);
        c.fillStyle = f.labelColor ?? 'rgba(220, 232, 242, 0.9)';
        c.fillText(f.label, lx, ly);
        c.restore();
      }
    }

    // Fallback Helipad LZ marker if arena features did not explicitly include one
    if (!hasHelipadFeature && arena.helipadCenter) {
      const hx = this.worldToFullX(arena.helipadCenter.x);
      const hy = this.worldToFullY(arena.helipadCenter.z);
      const hr = Math.max(8, 11 * this.fullScale);
      c.save();
      c.fillStyle = 'rgba(46, 214, 108, 0.18)';
      c.strokeStyle = 'rgba(65, 240, 128, 0.72)';
      c.lineWidth = 1.4;
      c.fillRect(hx - hr, hy - hr, hr * 2, hr * 2);
      c.strokeRect(hx - hr, hy - hr, hr * 2, hr * 2);
      c.fillStyle = '#facc15';
      c.font = 'bold 10px monospace';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.fillText('H', hx, hy);
      c.restore();
    }
  }

  public render(
    player: PlayerController,
    factions: FactionMatrix,
    director: AIDirector,
    timeSec: number,
    overlays?: MinimapOverlayOptions | null
  ): void {
    const ctx = this.ctx;
    const s = this.size;
    if (this.isOpenWorld) {
      this.viewCenterX = player.position.x;
      this.viewCenterZ = player.position.z;
      this.activeScale = (s * 0.5 - 4) / this.radarWorldRadius;
    } else {
      this.viewCenterX = this.centerX;
      this.viewCenterZ = this.centerZ;
      this.activeScale = this.scale;
    }
    const scale = this.activeScale;
    const v = director.view as typeof director.view & ExtendedDirectorViewMinimapFields;
    const dirExt = director as AIDirector & ExtendedDirectorMinimapFields;

    ctx.clearRect(0, 0, s, s);
    ctx.save();
    // Circular radar mask
    ctx.beginPath();
    ctx.arc(s * 0.5, s * 0.5, s * 0.5 - 2, 0, Math.PI * 2);
    ctx.clip();

    // 0. Blit pre-baked static overhead layout (zero-alloc 78m sliding player-centered viewport on Open World!)
    if (this.isOpenWorld) {
      ctx.fillStyle = '#090e13';
      ctx.fillRect(0, 0, s, s);
      const ratio = scale / this.fullScale;
      const dw = this.fullW * ratio;
      const dh = this.fullH * ratio;
      const dx = s * 0.5 - this.worldToFullX(player.position.x) * ratio;
      const dy = s * 0.5 - this.worldToFullY(player.position.z) * ratio;
      ctx.drawImage(this.fullWorldLayer, dx, dy, dw, dh);
      // Subtle sliding-scope range rings
      ctx.strokeStyle = 'rgba(130, 165, 185, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(s * 0.5, s * 0.5, 28, 0, Math.PI * 2);
      ctx.moveTo(s * 0.5 + 56, s * 0.5);
      ctx.arc(s * 0.5, s * 0.5, 56, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.drawImage(this.staticLayer, 0, 0);
    }

    // 1. Live Destructible Explosive Barrels (subtle orange tactical pips)
    const destructibles = this.arena.destructibles;
    if (destructibles && destructibles.length > 0) {
      ctx.fillStyle = 'rgba(244, 126, 46, 0.85)';
      for (let i = 0; i < destructibles.length; i++) {
        const prop = destructibles[i];
        if (!prop.alive || prop.kind !== 'barrel' || prop.explosive === false) continue;
        const bx = this.worldToPxX(prop.position.x);
        const by = this.worldToPxY(prop.position.z);
        if (this.isOpenWorld && (bx < -16 || bx > s + 16 || by < -16 || by > s + 16)) continue;
        ctx.beginPath();
        ctx.arc(bx, by, 1.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2. Extraction / Uplink / Helipad Beacons (supports all 3 Open-World district LZs!)
    const lzPos = dirExt.helipadPos ?? this.arena.helipadCenter;
    const modeStr = v.mode as string;
    const drivesReady =
      (modeStr === 'scavenge_extraction' || modeStr === 'story_escape' || modeStr === 'story_campaign') &&
      v.bioDrivesTotal > 0 &&
      v.bioDrivesCollected >= v.bioDrivesTotal;
    const owExtractReady = modeStr === 'open_world' && (v.contractsDone ?? 0) >= 2;
    if (lzPos && (v.extractionActive || v.uplinkActive || drivesReady || owExtractReady)) {
      const pulse = (timeSec * 1.45) % 1;
      const ringR = 5 + pulse * 14;
      ctx.strokeStyle = sampleRgbaLut(v.uplinkActive ? LUT_UPLINK_CYAN : LUT_LZ_GREEN, (1 - pulse) * 0.9);
      ctx.lineWidth = 1.6;
      if (this.isOpenWorld && owExtractReady && !v.extractionActive && this.arena.secondaryHelipads) {
        const px0 = this.worldToPxX(this.primaryHelipadOrigX);
        const py0 = this.worldToPxY(this.primaryHelipadOrigZ);
        if (px0 >= -24 && px0 <= s + 24 && py0 >= -24 && py0 <= s + 24) {
          ctx.beginPath();
          ctx.arc(px0, py0, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }
        const sec = this.arena.secondaryHelipads;
        for (let i = 0; i < sec.length; i++) {
          const sx = this.worldToPxX(sec[i].x);
          const sy = this.worldToPxY(sec[i].z);
          if (sx < -24 || sx > s + 24 || sy < -24 || sy > s + 24) continue;
          ctx.beginPath();
          ctx.arc(sx, sy, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }
      } else {
        const lx = this.worldToPxX(lzPos.x);
        const ly = this.worldToPxY(lzPos.z);
        if (!this.isOpenWorld || (lx >= -24 && lx <= s + 24 && ly >= -24 && ly <= s + 24)) {
          ctx.beginPath();
          ctx.arc(lx, ly, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }

    // 2b. Interactive Objective Terminals & Mercy St. Safehouse
    const arenaExt = this.arena as ArenaData & ExtendedArenaMinimapFields;
    const terminals = arenaExt.terminals;
    if (terminals && terminals.length > 0) {
      const termPulse = (timeSec * 1.6) % 1;
      const haloAlphaVal = (1 - termPulse) * 0.78;
      const haloR = 4.2 + termPulse * 5.8;
      for (let i = 0; i < terminals.length; i++) {
        const term = terminals[i];
        const tx = this.worldToPxX(term.position.x);
        const ty = this.worldToPxY(term.position.z);
        if (this.isOpenWorld && (tx < -16 || tx > s + 16 || ty < -16 || ty > s + 16)) continue;

        const isSafehouse =
          term.id === 'safehouse_mercy' ||
          Boolean(term.id && term.id.indexOf('safehouse') >= 0);

        if (isSafehouse) {
          // Reusable Mercy St. Safehouse — always bright cyan + white cross icon
          ctx.strokeStyle = sampleRgbaLut(LUT_SAFEHOUSE_CYAN, haloAlphaVal);
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.arc(tx, ty, haloR, 0, Math.PI * 2);
          ctx.stroke();

          ctx.fillStyle = '#22d3ee';
          ctx.strokeStyle = '#08202c';
          ctx.lineWidth = 1.15;
          ctx.fillRect(tx - 4.2, ty - 4.2, 8.4, 8.4);
          ctx.strokeRect(tx - 4.2, ty - 4.2, 8.4, 8.4);

          ctx.fillStyle = '#ffffff';
          ctx.fillRect(tx - 2.6, ty - 0.85, 5.2, 1.7);
          ctx.fillRect(tx - 0.85, ty - 2.6, 1.7, 5.2);
          continue;
        }

        if (term.activated) {
          const r = 2.8;
          ctx.fillStyle = 'rgba(60, 214, 124, 0.52)';
          ctx.strokeStyle = 'rgba(12, 24, 18, 0.75)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(tx, ty - r);
          ctx.lineTo(tx + r, ty);
          ctx.lineTo(tx, ty + r);
          ctx.lineTo(tx - r, ty);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else {
          const isAmber = term.kind === 'breaker' || term.kind === 'jammer' || term.kind === 'relay';
          ctx.strokeStyle = sampleRgbaLut(isAmber ? LUT_TERM_AMBER : LUT_TERM_CYAN, haloAlphaVal);
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.arc(tx, ty, haloR, 0, Math.PI * 2);
          ctx.stroke();

          const r = 3.8;
          ctx.fillStyle = isAmber ? '#ffbe38' : '#36e0ff';
          ctx.strokeStyle = '#0d1318';
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(tx, ty - r);
          ctx.lineTo(tx + r, ty);
          ctx.lineTo(tx, ty + r);
          ctx.lineTo(tx - r, ty);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(tx, ty, 1.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 2c. Sector Transit Gate (compact arenas only — Open World is seamless)
    const gate = arenaExt.transitGate;
    if (!this.isOpenWorld && gate && gate.position) {
      const gx = this.worldToPxX(gate.position.x);
      const gy = this.worldToPxY(gate.position.z);
      const gatePulse = (timeSec * 1.75) % 1;

      if (gate.unlocked) {
        ctx.strokeStyle = sampleRgbaLut(LUT_GATE_OPEN, (1 - gatePulse) * 0.92);
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(gx, gy, 5.5 + gatePulse * 11, 0, Math.PI * 2);
        ctx.stroke();

        const dirAng = Math.atan2(gy - s * 0.5, gx - s * 0.5);
        ctx.save();
        ctx.translate(gx, gy);
        ctx.rotate(dirAng);
        ctx.fillStyle = '#3ef88c';
        ctx.strokeStyle = '#08180e';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(6.2, 0);
        ctx.lineTo(-3.4, -4.6);
        ctx.lineTo(-1.4, 0);
        ctx.lineTo(-3.4, 4.6);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      } else {
        ctx.strokeStyle = sampleRgbaLut(LUT_GATE_LOCKED, (1 - gatePulse) * 0.72);
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(gx, gy, 4.8 + gatePulse * 5.2, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = '#e54038';
        ctx.strokeStyle = '#140c0c';
        ctx.lineWidth = 1.1;
        ctx.fillRect(gx - 3.2, gy - 3.2, 6.4, 6.4);
        ctx.strokeRect(gx - 3.2, gy - 3.2, 6.4, 6.4);
      }
    }

    const convoyActive = Boolean(dirExt.convoyEventActive || v.convoyEventActive);
    const convoyPos = dirExt.convoyPos ?? v.convoyPos;
    if (convoyActive && convoyPos) {
      const cx = this.worldToPxX(convoyPos.x);
      const cy = this.worldToPxY(convoyPos.z);
      if (!this.isOpenWorld || (cx >= -16 && cx <= s + 16 && cy >= -16 && cy <= s + 16)) {
        const pulse = (timeSec * 1.8) % 1;
        ctx.strokeStyle = sampleRgbaLut(LUT_CONVOY_GREEN, (1 - pulse) * 0.85);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cx, cy, 4 + pulse * 10, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#6cf482';
        ctx.beginPath();
        ctx.moveTo(cx, cy - 3.6);
        ctx.lineTo(cx + 3.6, cy);
        ctx.lineTo(cx, cy + 3.6);
        ctx.lineTo(cx - 3.6, cy);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 3. Expanding Acoustic Noise Rings (gunfire & flares)
    for (let i = 0; i < factions.stimuli.length; i++) {
      const stim = factions.stimuli[i];
      const sx = this.worldToPxX(stim.origin.x);
      const sy = this.worldToPxY(stim.origin.z);
      if (this.isOpenWorld && (sx < -40 || sx > s + 40 || sy < -40 || sy > s + 40)) continue;
      const t = stim.age / stim.maxAge;
      const rPx = Math.max(3, stim.radius * scale * (0.25 + 0.75 * t));
      ctx.strokeStyle = sampleRgbaLut(
        stim.isFlare ? LUT_FLARE_RED : LUT_GUN_AMBER,
        (1 - t) * (stim.isFlare ? 0.85 : 0.55)
      );
      ctx.lineWidth = stim.isFlare ? 1.8 : 1.0;
      ctx.beginPath();
      ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 4. Bio-Drives, Radio Logs, Supply Caches, Ammo & Medkit Drops
    for (let i = 0; i < director.pickups.length; i++) {
      const p = director.pickups[i];
      if (p.collected) continue;
      const px = this.worldToPxX(p.pos.x);
      const py = this.worldToPxY(p.pos.z);
      if (this.isOpenWorld && (px < -16 || px > s + 16 || py < -16 || py > s + 16)) continue;
      ctx.fillStyle =
        p.kind === 'biodrive'
          ? '#2ee8ff'
          : p.kind === 'radiolog'
          ? '#ffbb3b'
          : p.kind === 'ammo'
          ? '#e8cc5c'
          : p.kind === 'medkit'
          ? '#52ff9b'
          : '#4ce674';
      ctx.beginPath();
      ctx.arc(px, py, p.kind === 'biodrive' ? 3.4 : 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 5. Plot Non-Boss Infected (Red) & Purge Corps (Yellow + Vision Cones)
    const pulseReveal = player.tacticalPulseTimer > 0;
    for (let i = 0; i < factions.actors.length; i++) {
      const a = factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE' || a.isBoss) continue;
      const ax = this.worldToPxX(a.position.x);
      const ay = this.worldToPxY(a.position.z);
      if (this.isOpenWorld && (ax < -16 || ax > s + 16 || ay < -16 || ay > s + 16)) continue;

      if (a.faction === 'PURGE_CORPS') {
        const ang = Math.atan2(a.forward.z, a.forward.x);
        ctx.fillStyle = 'rgba(240, 190, 52, 0.16)';
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.arc(ax, ay, 18, ang - 0.42, ang + 0.42);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = '#f2c138';
        ctx.beginPath();
        ctx.arc(ax, ay, 2.8, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = '#e63932';
        ctx.beginPath();
        ctx.arc(ax, ay, pulseReveal ? 3.2 : 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 6. Active Bosses (Specimen-0 & Commander Vance) — Pulsing Crimson/Amber Skull Diamonds
    const bossPulse = 0.5 + 0.5 * Math.sin(timeSec * 6.5);
    for (let i = 0; i < factions.actors.length; i++) {
      const b = factions.actors[i];
      if (!b.alive || !b.isBoss) continue;
      const bx = this.worldToPxX(b.position.x);
      const by = this.worldToPxY(b.position.z);
      if (this.isOpenWorld && (bx < -20 || bx > s + 20 || by < -20 || by > s + 20)) continue;
      const isPurge = b.faction === 'PURGE_CORPS';

      if (isPurge) {
        const ang = Math.atan2(b.forward.z, b.forward.x);
        ctx.fillStyle = 'rgba(255, 138, 42, 0.22)';
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.arc(bx, by, 22, ang - 0.44, ang + 0.44);
        ctx.closePath();
        ctx.fill();
      }

      ctx.strokeStyle = sampleRgbaLut(isPurge ? LUT_BOSS_PURGE : LUT_BOSS_INFECTED, 0.4 + bossPulse * 0.5);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(bx, by, 6.2 + bossPulse * 2.8, 0, Math.PI * 2);
      ctx.stroke();

      const r = 5.0;
      ctx.fillStyle = isPurge ? '#ff8b24' : '#ff2352';
      ctx.strokeStyle = '#11161b';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(bx, by - r);
      ctx.lineTo(bx + r, by);
      ctx.lineTo(bx, by + r);
      ctx.lineTo(bx - r, by);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#fff5e6';
      ctx.beginPath();
      ctx.arc(bx, by, 1.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // 6b. Active Tactical Smoke Clouds (Subtle Translucent Cool-Grey Cover Circles, Zero Heap Allocations)
    const smokeClouds = overlays?.smokeClouds ?? dirExt.smokeClouds;
    if (smokeClouds && smokeClouds.length > 0) {
      for (let i = 0; i < smokeClouds.length; i++) {
        const sc = smokeClouds[i];
        if (!sc || sc.active === false) continue;
        const rem = sc.remainingSec;
        if (rem !== undefined && rem <= 0) continue;
        const dur = sc.durationSec && sc.durationSec > 0 ? sc.durationSec : 14;
        const fade = rem !== undefined ? Math.max(0.18, Math.min(1, rem / Math.min(3.0, dur))) : 1;
        const sx = this.worldToPxX(sc.x);
        const sy = this.worldToPxY(sc.z);
        if (this.isOpenWorld && (sx < -24 || sx > s + 24 || sy < -24 || sy > s + 24)) continue;
        const rPx = Math.max(4.5, sc.radius * scale);

        ctx.fillStyle = sampleRgbaLut(LUT_SMOKE_FILL, 0.28 * fade);
        ctx.beginPath();
        ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = sampleRgbaLut(LUT_SMOKE_FILL, 0.22 * fade);
        ctx.beginPath();
        ctx.arc(sx, sy, rPx * 0.62, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = sampleRgbaLut(LUT_SMOKE_EDGE, 0.42 * fade);
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // 6c. Incoming Enemy Frag Grenade Danger Pulse (Urgent Expanding Crimson Ring + Core Pip)
    const enemyGrenadePos = overlays?.enemyGrenadePos ?? dirExt.enemyGrenadePos;
    if (enemyGrenadePos) {
      const gx = this.worldToPxX(enemyGrenadePos.x);
      const gy = this.worldToPxY(enemyGrenadePos.z);
      if (!this.isOpenWorld || (gx >= -24 && gx <= s + 24 && gy >= -24 && gy <= s + 24)) {
        const gPulse = (timeSec * 3.4) % 1;
        const blastPx = Math.max(6.5, 6.5 * scale);

        ctx.fillStyle = sampleRgbaLut(LUT_GRENADE_DANGER, 0.16 + 0.12 * (1 - gPulse));
        ctx.beginPath();
        ctx.arc(gx, gy, blastPx, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = sampleRgbaLut(LUT_GRENADE_DANGER, (1 - gPulse) * 0.95);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(gx, gy, 3.0 + gPulse * (blastPx + 3.5), 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = '#ff3b30';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.arc(gx, gy, 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 6d. Custom Waypoint Pin (Gold Diamond on Radar OR Rotated Gold Perimeter Chevron Arrow When Off-Radar!)
    const cw = dirExt.customWaypoint;
    if (cw) {
      const wx = this.worldToPxX(cw.x);
      const wy = this.worldToPxY(cw.z);
      const dx = wx - s * 0.5;
      const dy = wy - s * 0.5;
      const d = Math.hypot(dx, dy);
      const edgeR = s * 0.5 - 10;
      const wpPulse = (timeSec * 1.9) % 1;

      if (d <= edgeR) {
        ctx.strokeStyle = sampleRgbaLut(LUT_WAYPOINT_GOLD, (1 - wpPulse) * 0.9);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(wx, wy, 4.5 + wpPulse * 7.5, 0, Math.PI * 2);
        ctx.stroke();

        const r = 4.4;
        ctx.fillStyle = '#facc15';
        ctx.strokeStyle = '#0d1318';
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(wx, wy - r);
        ctx.lineTo(wx + r, wy);
        ctx.lineTo(wx, wy + r);
        ctx.lineTo(wx - r, wy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#fffef0';
        ctx.beginPath();
        ctx.arc(wx, wy, 1.3, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const ang = Math.atan2(dy, dx);
        const ex = s * 0.5 + Math.cos(ang) * (s * 0.5 - 8.5);
        const ey = s * 0.5 + Math.sin(ang) * (s * 0.5 - 8.5);
        ctx.strokeStyle = sampleRgbaLut(LUT_WAYPOINT_GOLD, (1 - wpPulse) * 0.85);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(ex, ey, 4.2 + wpPulse * 4.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.save();
        ctx.translate(ex, ey);
        ctx.rotate(ang);
        ctx.fillStyle = '#facc15';
        ctx.strokeStyle = '#0b1015';
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(5.6, 0);
        ctx.lineTo(-3.4, -4.0);
        ctx.lineTo(-1.4, 0);
        ctx.lineTo(-3.4, 4.0);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    // 7. Player Directional Chevron Arrow & Forward Sight Cone
    const plX = this.worldToPxX(player.position.x);
    const plY = this.worldToPxY(player.position.z);
    const pAng = Math.atan2(player.forward.z, player.forward.x);
    ctx.fillStyle = 'rgba(130, 225, 255, 0.22)';
    ctx.beginPath();
    ctx.moveTo(plX, plY);
    ctx.arc(plX, plY, 22, pAng - 0.38, pAng + 0.38);
    ctx.closePath();
    ctx.fill();

    ctx.save();
    ctx.translate(plX, plY);
    ctx.rotate(pAng);
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#0f1720';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(5.4, 0);
    ctx.lineTo(-3.6, -3.6);
    ctx.lineTo(-1.8, 0);
    ctx.lineTo(-3.6, 3.6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // Tactical Pulse sweep ring if Marcus active perk is running
    if (pulseReveal) {
      const pr = ((timeSec * 65) % 80) + 6;
      ctx.strokeStyle = 'rgba(65, 225, 255, 0.65)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(plX, plY, pr, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Radar perimeter ring
    ctx.restore();
    ctx.strokeStyle = v.uplinkActive
      ? 'rgba(54, 215, 240, 0.85)'
      : v.extractionActive
      ? 'rgba(64, 240, 128, 0.78)'
      : 'rgba(190, 206, 218, 0.38)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(s * 0.5, s * 0.5, s * 0.5 - 1.5, 0, Math.PI * 2);
    ctx.stroke();

    // Cardinal North indicator
    ctx.fillStyle = 'rgba(220, 232, 240, 0.78)';
    ctx.font = 'bold 9px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('N', s * 0.5, 11);
  }

  /**
   * Renders the interactive Full Tactical World Map into `#world-map-canvas` (logical 512x340, DPR-scaled).
   * Displays active streamed districts, all 3 LZs, all POIs/contracts/Safehouse, live hostiles,
   * player directional arrow, Custom Waypoint Pin + dashed gold route + distance, compass & 50m scale bar.
   */
  private pushLabelRect(x0: number, y0: number, x1: number, y1: number): void {
    const idx = this.labelRectCount * 4;
    if (idx + 3 >= this.labelRects.length) return;
    this.labelRects[idx] = x0;
    this.labelRects[idx + 1] = y0;
    this.labelRects[idx + 2] = x1;
    this.labelRects[idx + 3] = y1;
    this.labelRectCount++;
  }

  private overlapsLabelRect(x0: number, y0: number, x1: number, y1: number): boolean {
    for (let i = 0; i < this.labelRectCount; i++) {
      const idx = i * 4;
      if (
        x0 < this.labelRects[idx + 2] &&
        x1 > this.labelRects[idx] &&
        y0 < this.labelRects[idx + 3] &&
        y1 > this.labelRects[idx + 1]
      ) {
        return true;
      }
    }
    return false;
  }

  public renderFullWorldMap(
    canvas: HTMLCanvasElement,
    player: PlayerController,
    factions: FactionMatrix,
    director: AIDirector,
    timeSec: number,
    hoveredLzId?: string | null,
    activeLzId?: string | null
  ): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.round(this.fullW * dpr);
    const targetH = Math.round(this.fullH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    this.labelRectCount = 0;
    const W = this.fullW;
    const H = this.fullH;
    const v = director.view as typeof director.view & ExtendedDirectorViewMinimapFields;
    const dirExt = director as AIDirector & ExtendedDirectorMinimapFields;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // 1. Pre-baked full-world base layer (1:1 topographic satellite base on Open World!)
    ctx.drawImage(this.fullWorldLayer, 0, 0, W, H);

    // 2. Active streamed UHD district outlines (subtle hairline on topo map)
    const districts = this.arena.worldStreamer?.getDistricts();
    if (districts && districts.length > 0 && !this.hasTopoBaseLayer) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      for (let i = 0; i < districts.length; i++) {
        const d = districts[i];
        if (!d.active) continue;
        const dx = this.worldToFullX(d.centerX);
        const dy = this.worldToFullY(d.centerZ);
        const r = Math.max(20, d.radius * this.fullScale);
        ctx.strokeStyle = 'rgba(236, 234, 228, 0.28)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(dx, dy, r, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 3. Dashed bone/rust UH-60 flight-route arcs (Open World theater)
    const theaterLzs = this.arena.theaterLzs;
    const flightRoutes = this.arena.flightRoutes;
    if (theaterLzs && theaterLzs.length > 0 && flightRoutes && flightRoutes.length > 0) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.25;
      for (let i = 0; i < flightRoutes.length; i++) {
        const [aId, bId] = flightRoutes[i];
        let lzA: ArenaTheaterLzMeta | null = null;
        let lzB: ArenaTheaterLzMeta | null = null;
        for (let j = 0; j < theaterLzs.length; j++) {
          const item = theaterLzs[j];
          if (item.id === aId) lzA = item;
          if (item.id === bId) lzB = item;
        }
        if (!lzA || !lzB) continue;
        const ax = this.worldToFullX(lzA.pos.x);
        const ay = this.worldToFullY(lzA.pos.z);
        const bx = this.worldToFullX(lzB.pos.x);
        const by = this.worldToFullY(lzB.pos.z);
        const mx = (ax + bx) * 0.5;
        const my = (ay + by) * 0.5;
        const dx = bx - ax;
        const dy = by - ay;
        const len = Math.max(1, Math.hypot(dx, dy));
        const arcOff = Math.min(18, len * 0.14) * ((i % 2 === 0 ? -1 : 1));
        const cx = mx + (-dy / len) * arcOff;
        const cy = my + (dx / len) * arcOff;
        const isLit = hoveredLzId === aId || hoveredLzId === bId || activeLzId === aId || activeLzId === bId;
        ctx.strokeStyle = isLit ? 'rgba(181, 56, 46, 0.85)' : 'rgba(236, 234, 228, 0.36)';
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.quadraticCurveTo(cx, cy, bx, by);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Helipad LZs (dynamic theaterLzs on Open World, fallback to legacy/primary LZ on compact arenas)
    const modeStr = v.mode as string;
    const owExtractReady = modeStr === 'open_world' && (v.contractsDone ?? 0) >= 2;
    const lzActive = Boolean(v.extractionActive || v.uplinkActive || owExtractReady);
    const lzPulse = (timeSec * 1.45) % 1;
    const primaryPad = this.arena.helipadCenter;
    if (theaterLzs && theaterLzs.length > 0) {
      for (let i = 0; i < theaterLzs.length; i++) {
        const lz = theaterLzs[i];
        const isHovered = hoveredLzId === lz.id;
        const isActive = activeLzId === lz.id;
        const labelPos: 'above' | 'below' | 'right' | 'left' =
          lz.id === 'lz_whiskey'
            ? 'above'
            : lz.id === 'lz_valkyrie' || lz.id === 'lz_alpha'
            ? 'right'
            : 'below';
        this.drawFullMapTheaterLzMarker(
          ctx,
          lz.pos.x,
          lz.pos.z,
          lz.code,
          labelPos,
          lzActive,
          isHovered,
          isActive,
          lzPulse
        );
      }
    } else if (this.isOpenWorld && this.arena.secondaryHelipads && this.arena.secondaryHelipads.length >= 2) {
      this.drawFullMapLzMarker(ctx, this.primaryHelipadOrigX, this.primaryHelipadOrigZ, 'WARD 5 LZ', false, lzActive, lzPulse);
      this.drawFullMapLzMarker(ctx, this.arena.secondaryHelipads[0].x, this.arena.secondaryHelipads[0].z, 'SECTOR 7 LZ', false, lzActive, lzPulse);
      this.drawFullMapLzMarker(ctx, this.arena.secondaryHelipads[1].x, this.arena.secondaryHelipads[1].z, 'SEKTOR-9 LZ', true, lzActive, lzPulse);
    } else if (primaryPad) {
      this.drawFullMapLzMarker(ctx, primaryPad.x, primaryPad.z, 'LZ', false, lzActive, lzPulse);
    }

    // 5. Open-World POIs (Safehouse, 4 Contracts, Landmarks)
    const pois = this.arena.pois;
    const poiPulse = (timeSec * 1.65) % 1;
    if (pois && pois.length > 0) {
      for (let i = 0; i < pois.length; i++) {
        const poi = pois[i];
        // FOB Vanguard already renders the LZ ALPHA helipad diamond + FOB VANGUARD caption;
        // Mercy St. is the Safehouse — avoid stamping a duplicate SAFEHOUSE box/label over LZ ALPHA.
        if (poi.id === 'poi_fob_vanguard') continue;
        const px = this.worldToFullX(poi.position.x);
        const py = this.worldToFullY(poi.position.z);

        if (poi.kind === 'safehouse') {
          ctx.strokeStyle = sampleRgbaLut(LUT_SAFEHOUSE_CYAN, (1 - poiPulse) * 0.72);
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.arc(px, py, 5.5 + poiPulse * 6.5, 0, Math.PI * 2);
          ctx.stroke();

          ctx.fillStyle = '#a8b2ab';
          ctx.strokeStyle = '#0a0b0c';
          ctx.lineWidth = 1.2;
          ctx.fillRect(px - 4.8, py - 4.8, 9.6, 9.6);
          ctx.strokeRect(px - 4.8, py - 4.8, 9.6, 9.6);
          ctx.fillStyle = '#eceae4';
          ctx.fillRect(px - 2.8, py - 0.9, 5.6, 1.8);
          ctx.fillRect(px - 0.9, py - 2.8, 1.8, 5.6);

          ctx.font = 'bold 7.5px monospace';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.strokeStyle = 'rgba(6, 7, 8, 0.94)';
          ctx.lineWidth = 2.6;
          ctx.strokeText('SAFEHOUSE', px, py + 7);
          ctx.fillStyle = '#eceae4';
          ctx.fillText('SAFEHOUSE', px, py + 7);
          this.pushLabelRect(px - 24, py - 6, px + 24, py + 16);
        } else if (poi.kind === 'contract') {
          if (poi.completed) {
            ctx.fillStyle = '#9ea69c';
            ctx.strokeStyle = '#0a0b0c';
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.moveTo(px, py - 4.5);
            ctx.lineTo(px + 4.5, py);
            ctx.lineTo(px, py + 4.5);
            ctx.lineTo(px - 4.5, py);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.strokeStyle = sampleRgbaLut(LUT_TERM_AMBER, (1 - poiPulse) * 0.68);
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.arc(px, py, 5 + poiPulse * 6, 0, Math.PI * 2);
            ctx.stroke();

            ctx.fillStyle = '#b5925b';
            ctx.strokeStyle = '#0a0b0c';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(px, py - 4.8);
            ctx.lineTo(px + 4.8, py);
            ctx.lineTo(px, py + 4.8);
            ctx.lineTo(px - 4.8, py);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }
          const shortTag =
            poi.terminalId === 'contract_ward5'
              ? 'WARD 5'
              : poi.terminalId === 'contract_pileup'
              ? 'PILEUP'
              : poi.terminalId === 'contract_checkpoint'
              ? 'CHECKPOINT'
              : poi.terminalId === 'contract_relay'
              ? 'RELAY'
              : poi.name;
          ctx.font = 'bold 7px monospace';
          let lblX = px;
          let lblY = py + 6.5;
          const tw = shortTag.length * 4.4;
          if (poi.terminalId === 'contract_pileup') {
            ctx.textAlign = 'left';
            ctx.textBaseline = 'bottom';
            lblX = px + 6;
            lblY = py - 5.5;
            this.pushLabelRect(lblX, lblY - 8, lblX + tw, lblY);
          } else if (poi.terminalId === 'contract_relay') {
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';
            lblX = px;
            lblY = py - 6.5;
            this.pushLabelRect(lblX - tw * 0.5, lblY - 8, lblX + tw * 0.5, lblY);
          } else {
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            this.pushLabelRect(lblX - tw * 0.5, lblY, lblX + tw * 0.5, lblY + 8);
          }
          this.pushLabelRect(px - 6, py - 6, px + 6, py + 6);
          ctx.strokeStyle = 'rgba(6, 7, 8, 0.94)';
          ctx.lineWidth = 2.4;
          ctx.strokeText(shortTag, lblX, lblY);
          ctx.fillStyle = poi.completed ? '#9c9990' : '#eceae4';
          ctx.fillText(shortTag, lblX, lblY);
        } else {
          // Landmark POI
          ctx.save();
          if (poi.discovered) {
            ctx.fillStyle = 'rgba(236, 234, 228, 0.16)';
            ctx.strokeStyle = 'rgba(236, 234, 228, 0.72)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.arc(px, py, 4.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.setLineDash([2.5, 2.5]);
            ctx.strokeStyle = 'rgba(156, 153, 144, 0.55)';
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.arc(px, py, 4.8, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = 'rgba(236, 234, 228, 0.75)';
            ctx.font = 'bold 7.5px monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('?', px, py + 0.5);
          }
          ctx.restore();
        }
      }
    }

    // 6. Live Enemies (Infected Rust-Red, Purge Ochre, Bosses Pulsing Diamonds)
    const bossPulse = 0.5 + 0.5 * Math.sin(timeSec * 6.5);
    for (let i = 0; i < factions.actors.length; i++) {
      const a = factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const ax = this.worldToFullX(a.position.x);
      const ay = this.worldToFullY(a.position.z);
      if (a.isBoss) {
        const isPurge = a.faction === 'PURGE_CORPS';
        ctx.strokeStyle = sampleRgbaLut(isPurge ? LUT_BOSS_PURGE : LUT_BOSS_INFECTED, 0.45 + bossPulse * 0.45);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(ax, ay, 6 + bossPulse * 3, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = isPurge ? '#d4863b' : '#cf3430';
        ctx.beginPath();
        ctx.moveTo(ax, ay - 4.8);
        ctx.lineTo(ax + 4.8, ay);
        ctx.lineTo(ax, ay + 4.8);
        ctx.lineTo(ax - 4.8, ay);
        ctx.closePath();
        ctx.fill();
      } else {
        ctx.fillStyle = a.faction === 'PURGE_CORPS' ? '#c9a65b' : '#c9433a';
        ctx.beginPath();
        ctx.arc(ax, ay, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 7. Player Position & Custom Waypoint Pin (with dashed bone route + distance tag!)
    const plX = this.worldToFullX(player.position.x);
    const plY = this.worldToFullY(player.position.z);
    const cw = dirExt.customWaypoint;
    if (cw) {
      const pinX = this.worldToFullX(cw.x);
      const pinY = this.worldToFullY(cw.z);
      const distM = Math.round(Math.hypot(cw.x - player.position.x, cw.z - player.position.z));
      const wpPulse = (timeSec * 1.9) % 1;

      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(236, 234, 228, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(plX, plY);
      ctx.lineTo(pinX, pinY);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = sampleRgbaLut(LUT_WAYPOINT_GOLD, (1 - wpPulse) * 0.75);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(pinX, pinY, 5.5 + wpPulse * 9.0, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#eceae4';
      ctx.strokeStyle = '#0a0b0c';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(pinX, pinY - 6);
      ctx.lineTo(pinX + 6, pinY);
      ctx.lineTo(pinX, pinY + 6);
      ctx.lineTo(pinX - 6, pinY);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#b5382e';
      ctx.beginPath();
      ctx.arc(pinX, pinY, 1.8, 0, Math.PI * 2);
      ctx.fill();

      const tag = `PIN · ${distM}m`;
      const halfTw = tag.length * 2.7 + 3;
      let tagX = Math.max(halfTw + 6, Math.min(W - halfTw - 6, pinX));
      let tagY = pinY > 24 ? pinY - 13 : pinY + 14;
      // Pick first collision-free offset around the pin (zero heap allocation per frame)
      for (let ci = 0; ci < 6; ci++) {
        let dx = 0;
        let dy = -14;
        if (ci === 1) {
          dy = 14;
        } else if (ci === 2) {
          dx = -(halfTw + 8);
          dy = -2;
        } else if (ci === 3) {
          dx = halfTw + 8;
          dy = -2;
        } else if (ci === 4) {
          dx = -22;
          dy = -13;
        } else if (ci === 5) {
          dx = 22;
          dy = 13;
        }
        const cx = Math.max(halfTw + 6, Math.min(W - halfTw - 6, pinX + dx));
        const cy = Math.max(10, Math.min(H - 10, pinY + dy));
        if (!this.overlapsLabelRect(cx - halfTw, cy - 5.5, cx + halfTw, cy + 5.5)) {
          tagX = cx;
          tagY = cy;
          break;
        }
      }
      ctx.font = 'bold 8.5px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.strokeStyle = 'rgba(6, 7, 8, 0.95)';
      ctx.lineWidth = 2.8;
      ctx.strokeText(tag, tagX, tagY);
      ctx.fillStyle = '#eceae4';
      ctx.fillText(tag, tagX, tagY);
    }

    // 8. Player FOV Cone + Bone-White Directional GPS Chevron Arrow + YOU label
    const pAng = Math.atan2(player.forward.z, player.forward.x);
    ctx.fillStyle = 'rgba(236, 234, 228, 0.20)';
    ctx.beginPath();
    ctx.moveTo(plX, plY);
    ctx.arc(plX, plY, 22, pAng - 0.38, pAng + 0.38);
    ctx.closePath();
    ctx.fill();

    ctx.save();
    ctx.translate(plX, plY);
    ctx.rotate(pAng);
    ctx.fillStyle = '#eceae4';
    ctx.strokeStyle = '#0a0b0c';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(7.2, 0);
    ctx.lineTo(-4.6, -4.6);
    ctx.lineTo(-2.1, 0);
    ctx.lineTo(-4.6, 4.6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    ctx.font = 'bold 7.5px monospace';
    let youX = plX;
    let youY = plY + 12;
    for (let yi = 0; yi < 4; yi++) {
      let ox = 0;
      let oy = 12;
      if (yi === 1) {
        ox = -15;
        oy = 0;
      } else if (yi === 2) {
        ox = 0;
        oy = -12;
      } else if (yi === 3) {
        ox = 15;
        oy = 0;
      }
      const cx = Math.max(12, Math.min(W - 12, plX + ox));
      const cy = Math.max(8, Math.min(H - 8, plY + oy));
      if (!this.overlapsLabelRect(cx - 10, cy - 4.5, cx + 10, cy + 4.5)) {
        youX = cx;
        youY = cy;
        break;
      }
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.strokeStyle = 'rgba(6, 7, 8, 0.94)';
    ctx.lineWidth = 2.4;
    ctx.strokeText('YOU', youX, youY);
    ctx.fillStyle = '#eceae4';
    ctx.fillText('YOU', youX, youY);

    // 9. Top-right Compass (`N ↑`) and Bottom-left Scale Bar
    ctx.font = 'bold 10px monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.strokeStyle = 'rgba(6, 7, 8, 0.9)';
    ctx.lineWidth = 2.6;
    ctx.strokeText('N ↑', W - 12, 10);
    ctx.fillStyle = '#eceae4';
    ctx.fillText('N ↑', W - 12, 10);

    const barMeters = this.hasTopoBaseLayer ? 100 : this.isOpenWorld ? 50 : 20;
    const barPx = Math.max(18, barMeters * this.fullScale);
    const barX = 16;
    const barY = H - 14;
    ctx.strokeStyle = '#eceae4';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(barX, barY - 4);
    ctx.lineTo(barX, barY);
    ctx.lineTo(barX + barPx, barY);
    ctx.lineTo(barX + barPx, barY - 4);
    ctx.stroke();
    ctx.font = 'bold 8.5px monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.strokeStyle = 'rgba(6, 7, 8, 0.92)';
    ctx.lineWidth = 2.4;
    ctx.strokeText(`${barMeters}m`, barX + 2, barY - 4);
    ctx.fillStyle = '#eceae4';
    ctx.fillText(`${barMeters}m`, barX + 2, barY - 4);

    ctx.restore();
  }

  private drawFullMapTheaterLzMarker(
    ctx: CanvasRenderingContext2D,
    wx: number,
    wz: number,
    code: string,
    labelPos: 'above' | 'below' | 'right' | 'left',
    lzActive: boolean,
    isHovered: boolean,
    isActive: boolean,
    lzPulse: number
  ): void {
    const lx = this.worldToFullX(wx);
    const ly = this.worldToFullY(wz);
    const emphasize = isHovered || isActive || lzActive;
    if (isHovered || isActive || lzActive) {
      ctx.strokeStyle = isHovered || isActive
        ? `rgba(181, 56, 46, ${(1 - lzPulse * 0.65).toFixed(2)})`
        : sampleRgbaLut(LUT_FLARE_RED, (1 - lzPulse) * 0.85);
      ctx.lineWidth = isHovered ? 2.0 : 1.5;
      ctx.beginPath();
      ctx.arc(lx, ly, 7.5 + lzPulse * 8.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Crisp bone-white / rust-red diamond LZ helipad marker
    const r = isHovered ? 7.6 : 6.4;
    ctx.fillStyle = emphasize ? 'rgba(181, 56, 46, 0.92)' : 'rgba(16, 17, 18, 0.88)';
    ctx.strokeStyle = isHovered ? '#ffffff' : isActive ? '#eceae4' : '#eceae4';
    ctx.lineWidth = isHovered ? 1.8 : 1.35;
    ctx.beginPath();
    ctx.moveTo(lx, ly - r);
    ctx.lineTo(lx + r, ly);
    ctx.lineTo(lx, ly + r);
    ctx.lineTo(lx - r, ly);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#eceae4';
    ctx.font = 'bold 6.5px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('H', lx, ly + 0.4);

    ctx.font = isHovered || isActive ? 'bold 8px monospace' : 'bold 7px monospace';
    const tw = code.length * (isHovered || isActive ? 5.0 : 4.4);
    let labelX = lx;
    let labelY = ly + 9.5;
    if (labelPos === 'above') {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      labelY = ly - 9.5;
      this.pushLabelRect(labelX - tw * 0.5, labelY - 8.5, labelX + tw * 0.5, labelY);
    } else if (labelPos === 'right') {
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      labelX = lx + 9.5;
      labelY = ly;
      this.pushLabelRect(labelX, labelY - 4.5, labelX + tw, labelY + 4.5);
    } else if (labelPos === 'left') {
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      labelX = lx - 9.5;
      labelY = ly;
      this.pushLabelRect(labelX - tw, labelY - 4.5, labelX, labelY + 4.5);
    } else {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      this.pushLabelRect(labelX - tw * 0.5, labelY, labelX + tw * 0.5, labelY + 8.5);
    }
    this.pushLabelRect(lx - 8, ly - 8, lx + 8, ly + 8);
    ctx.strokeStyle = 'rgba(6, 7, 8, 0.96)';
    ctx.lineWidth = 2.8;
    ctx.strokeText(code, labelX, labelY);
    ctx.fillStyle = isHovered ? '#ffffff' : isActive ? '#e37b71' : '#eceae4';
    ctx.fillText(code, labelX, labelY);
  }

  private drawFullMapLzMarker(
    ctx: CanvasRenderingContext2D,
    wx: number,
    wz: number,
    tag: string,
    labelAbove: boolean,
    lzActive: boolean,
    lzPulse: number
  ): void {
    const lx = this.worldToFullX(wx);
    const ly = this.worldToFullY(wz);
    if (lzActive) {
      ctx.strokeStyle = sampleRgbaLut(LUT_LZ_GREEN, (1 - lzPulse) * 0.92);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(lx, ly, 7 + lzPulse * 11, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = lzActive ? 'rgba(52, 211, 153, 0.25)' : 'rgba(250, 204, 21, 0.16)';
    ctx.strokeStyle = lzActive ? '#34d399' : '#facc15';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(lx, ly, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.font = 'bold 7.5px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = labelAbove ? 'bottom' : 'top';
    const labelY = labelAbove ? ly - 9 : ly + 9;
    ctx.strokeStyle = 'rgba(6, 10, 15, 0.92)';
    ctx.lineWidth = 2.4;
    ctx.strokeText(tag, lx, labelY);
    ctx.fillStyle = lzActive ? '#6ee7b7' : '#fde047';
    ctx.fillText(tag, lx, labelY);
  }

  /**
   * Hit-tests CSS-pixel offsets inside `#world-map-canvas` against `arena.theaterLzs`.
   * Returns the nearest LZ within `maxPx` logical pixels (512x340 space), or `null`.
   */
  public hitTestTheaterLz(
    canvas: HTMLCanvasElement,
    offsetX: number,
    offsetY: number,
    maxPx = 18
  ): ArenaTheaterLzMeta | null {
    const lzs = this.arena.theaterLzs;
    if (!lzs || lzs.length === 0) return null;
    const rect = canvas.getBoundingClientRect();
    const cssW = rect.width || this.fullW;
    const cssH = rect.height || this.fullH;
    const fx = (offsetX / cssW) * this.fullW;
    const fy = (offsetY / cssH) * this.fullH;
    let best: ArenaTheaterLzMeta | null = null;
    let bestDistSq = maxPx * maxPx;
    for (let i = 0; i < lzs.length; i++) {
      const lz = lzs[i];
      const lx = this.worldToFullX(lz.pos.x);
      const ly = this.worldToFullY(lz.pos.z);
      const dx = fx - lx;
      const dy = fy - ly;
      const dSq = dx * dx + dy * dy;
      if (dSq <= bestDistSq) {
        bestDistSq = dSq;
        best = lz;
      }
    }
    return best;
  }

  /**
   * Maps a CSS-pixel offset inside `#world-map-canvas` (using exact aspect-ratio 512/340 with zero letterboxing)
   * directly into clamped arena world `(x, z)` coordinates.
   */
  public fullMapCanvasToWorld(
    canvas: HTMLCanvasElement,
    offsetX: number,
    offsetY: number
  ): { x: number; z: number } {
    const rect = canvas.getBoundingClientRect();
    const cssW = rect.width || this.fullW;
    const cssH = rect.height || this.fullH;
    const fx = (offsetX / cssW) * this.fullW;
    const fy = (offsetY / cssH) * this.fullH;
    const rawX = this.centerX + (fx - this.fullW * 0.5) / this.fullScale;
    const rawZ = this.centerZ + (fy - this.fullH * 0.5) / this.fullScale;
    const b = this.arena.bounds;
    const x = Math.max(b.minX + 4, Math.min(b.maxX - 4, rawX));
    const z = Math.max(b.minZ + 4, Math.min(b.maxZ - 4, rawZ));
    return { x, z };
  }
}
