import type { ArenaData, MinimapFeature, MinimapRect } from '../world/ArenaTypes';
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
  smokeClouds?: readonly MinimapSmokeCloudLike[] | null;
  enemyGrenadePos?: { x: number; z: number } | null;
}

interface ExtendedDirectorViewMinimapFields {
  uplinkActive?: boolean;
  convoyEventActive?: boolean;
  convoyPos?: { x: number; z: number };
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

/**
 * Zero-GPU-Overhead HTML5 Canvas 2D Circular Tactical Radar Minimap.
 * Dynamically pre-bakes any arena's static footprint (Sector 7, Ward 5 Hospital, Sektor-9 Factory)
 * ONCE into an offscreen 168x168 canvas via rebuild(arena), then plots live barrels, terminals,
 * transit gates, tactical smoke clouds, incoming enemy frag danger pulses, acoustic rings, pickups,
 * beacons, Purge vision cones, Infected clusters, and pulsing Boss diamonds with ZERO per-frame
 * heap allocations (never spawns a second 3D camera pass!).
 */
export class CircularMinimap {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private staticLayer: HTMLCanvasElement;
  private arena: ArenaData;

  private readonly size = 168;
  private readonly pad = 12;
  private centerX = 0;
  private centerZ = 0;
  private scale = 1;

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
    this.arena = arena;
    this.rebuild(arena);
  }

  /**
   * Re-bakes the 168x168 offscreen static tactical layer whenever switching arenas.
   */
  public rebuild(arena: ArenaData): void {
    this.arena = arena;
    const b = arena.bounds;
    this.centerX = (b.minX + b.maxX) * 0.5;
    this.centerZ = (b.minZ + b.maxZ) * 0.5;
    const spanX = Math.max(24, b.maxX - b.minX);
    const spanZ = Math.max(24, b.maxZ - b.minZ);
    const worldSpan = Math.max(spanX, spanZ) + 6;
    this.scale = (this.size - this.pad * 2) / worldSpan;
    this.bakeStaticMap(arena);
  }

  private worldToPxX(wx: number): number {
    return this.size * 0.5 + (wx - this.centerX) * this.scale;
  }

  private worldToPxY(wz: number): number {
    return this.size * 0.5 + (wz - this.centerZ) * this.scale;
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

  public render(
    player: PlayerController,
    factions: FactionMatrix,
    director: AIDirector,
    timeSec: number,
    overlays?: MinimapOverlayOptions | null
  ): void {
    const ctx = this.ctx;
    const s = this.size;
    const scale = this.scale;
    const v = director.view as typeof director.view & ExtendedDirectorViewMinimapFields;
    const dirExt = director as AIDirector & ExtendedDirectorMinimapFields;

    ctx.clearRect(0, 0, s, s);
    ctx.save();
    // Circular radar mask
    ctx.beginPath();
    ctx.arc(s * 0.5, s * 0.5, s * 0.5 - 2, 0, Math.PI * 2);
    ctx.clip();

    // 0. Blit pre-baked static overhead layout (1 fast 2D drawImage)
    ctx.drawImage(this.staticLayer, 0, 0);

    // 1. Live Destructible Explosive Barrels (subtle orange tactical pips)
    const destructibles = this.arena.destructibles;
    if (destructibles && destructibles.length > 0) {
      ctx.fillStyle = 'rgba(244, 126, 46, 0.85)';
      for (let i = 0; i < destructibles.length; i++) {
        const prop = destructibles[i];
        if (!prop.alive || prop.kind !== 'barrel' || prop.explosive === false) continue;
        const bx = this.worldToPxX(prop.position.x);
        const by = this.worldToPxY(prop.position.z);
        ctx.beginPath();
        ctx.arc(bx, by, 1.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2. Extraction / Uplink / Helipad Beacon & Convoy Distress Beacon
    const lzPos = dirExt.helipadPos ?? this.arena.helipadCenter;
    const modeStr = v.mode as string;
    const drivesReady =
      (modeStr === 'scavenge_extraction' || modeStr === 'story_escape' || modeStr === 'story_campaign') &&
      v.bioDrivesTotal > 0 &&
      v.bioDrivesCollected >= v.bioDrivesTotal;
    if (lzPos && (v.extractionActive || v.uplinkActive || drivesReady)) {
      const lx = this.worldToPxX(lzPos.x);
      const ly = this.worldToPxY(lzPos.z);
      const pulse = (timeSec * 1.45) % 1;
      const ringR = 5 + pulse * 14;
      ctx.strokeStyle = sampleRgbaLut(v.uplinkActive ? LUT_UPLINK_CYAN : LUT_LZ_GREEN, (1 - pulse) * 0.9);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(lx, ly, ringR, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 2b. Interactive Objective Terminals (Pulsing Cyan/Amber Diamonds -> Dim Green When Hacked)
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
          const isAmber = term.kind === 'breaker' || term.kind === 'jammer';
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

    // 2c. Sector Transit Gate (Pulsing Red When Locked -> Bright Emerald Pulsing Gateway Arrow When Unlocked!)
    const gate = arenaExt.transitGate;
    if (gate && gate.position) {
      const gx = this.worldToPxX(gate.position.x);
      const gy = this.worldToPxY(gate.position.z);
      const gatePulse = (timeSec * 1.75) % 1;

      if (gate.unlocked) {
        ctx.strokeStyle = sampleRgbaLut(LUT_GATE_OPEN, (1 - gatePulse) * 0.92);
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(gx, gy, 5.5 + gatePulse * 11, 0, Math.PI * 2);
        ctx.stroke();

        // Pointing gateway arrow oriented outward from arena center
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

    // 3. Expanding Acoustic Noise Rings (gunfire & flares)
    for (let i = 0; i < factions.stimuli.length; i++) {
      const stim = factions.stimuli[i];
      const sx = this.worldToPxX(stim.origin.x);
      const sy = this.worldToPxY(stim.origin.z);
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
      const isPurge = b.faction === 'PURGE_CORPS';

      // Boss vision cone for Commander Vance
      if (isPurge) {
        const ang = Math.atan2(b.forward.z, b.forward.x);
        ctx.fillStyle = 'rgba(255, 138, 42, 0.22)';
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.arc(bx, by, 22, ang - 0.44, ang + 0.44);
        ctx.closePath();
        ctx.fill();
      }

      // Outer pulsing threat halo
      ctx.strokeStyle = sampleRgbaLut(isPurge ? LUT_BOSS_PURGE : LUT_BOSS_INFECTED, 0.4 + bossPulse * 0.5);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(bx, by, 6.2 + bossPulse * 2.8, 0, Math.PI * 2);
      ctx.stroke();

      // Solid diamond body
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

      // Inner bright core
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
        const rPx = Math.max(4.5, sc.radius * scale);

        // Soft outer billowing cover veil
        ctx.fillStyle = sampleRgbaLut(LUT_SMOKE_FILL, 0.28 * fade);
        ctx.beginPath();
        ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
        ctx.fill();

        // Denser inner smoke core
        ctx.fillStyle = sampleRgbaLut(LUT_SMOKE_FILL, 0.22 * fade);
        ctx.beginPath();
        ctx.arc(sx, sy, rPx * 0.62, 0, Math.PI * 2);
        ctx.fill();

        // Crisp subtle perimeter ring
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
      const gPulse = (timeSec * 3.4) % 1;
      const blastPx = Math.max(6.5, 6.5 * scale);

      // Subtle blast-radius fill
      ctx.fillStyle = sampleRgbaLut(LUT_GRENADE_DANGER, 0.16 + 0.12 * (1 - gPulse));
      ctx.beginPath();
      ctx.arc(gx, gy, blastPx, 0, Math.PI * 2);
      ctx.fill();

      // Rapid expanding danger shock ring
      ctx.strokeStyle = sampleRgbaLut(LUT_GRENADE_DANGER, (1 - gPulse) * 0.95);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(gx, gy, 3.0 + gPulse * (blastPx + 3.5), 0, Math.PI * 2);
      ctx.stroke();

      // Bright high-contrast frag core pip
      ctx.fillStyle = '#ff3b30';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.arc(gx, gy, 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // 7. Player Icon & Forward Sight Cone
    const plX = this.worldToPxX(player.position.x);
    const plY = this.worldToPxY(player.position.z);
    const pAng = Math.atan2(player.forward.z, player.forward.x);
    ctx.fillStyle = 'rgba(130, 225, 255, 0.22)';
    ctx.beginPath();
    ctx.moveTo(plX, plY);
    ctx.arc(plX, plY, 22, pAng - 0.38, pAng + 0.38);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#14191e';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(plX, plY, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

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
}
