import type { Sector7Data } from '../world/Sector7Builder';
import type { AIDirector } from '../gameplay/AIDirector';
import type { FactionMatrix } from '../gameplay/FactionMatrix';
import type { PlayerController } from '../gameplay/PlayerController';

/**
 * Zero-GPU-Overhead HTML5 Canvas 2D Circular Tactical Radar Minimap.
 * Pre-bakes the static 160m x 120m Sector 7 footprint ONCE into an offscreen canvas,
 * then plots live Red Infected clusters, Yellow Purge Corps vision cones, expanding acoustic rings,
 * Bio-Drives, and Extraction LZ at virtually zero GPU cost (never spawns a second 3D camera pass!).
 */
export class CircularMinimap {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private staticLayer: HTMLCanvasElement;
  private size = 168;
  private worldW = 164;
  private worldH = 124;

  constructor(canvas: HTMLCanvasElement, sector: Sector7Data) {
    this.canvas = canvas;
    this.canvas.width = this.size;
    this.canvas.height = this.size;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D context unavailable for minimap');
    this.ctx = ctx;

    this.staticLayer = document.createElement('canvas');
    this.staticLayer.width = this.size;
    this.staticLayer.height = this.size;
    this.bakeStaticMap(sector);
  }

  private worldToPx(wx: number, wz: number): [number, number] {
    const pad = 12;
    const drawW = this.size - pad * 2;
    const scale = drawW / this.worldW;
    const px = this.size / 2 + wx * scale;
    const py = this.size / 2 + wz * scale;
    return [px, py];
  }

  private bakeStaticMap(sector: Sector7Data): void {
    const c = this.staticLayer.getContext('2d');
    if (!c) return;
    const s = this.size;
    const scale = (s - 24) / this.worldW;

    c.clearRect(0, 0, s, s);
    c.fillStyle = '#0d1216';
    c.fillRect(0, 0, s, s);

    // Subtle radar range rings
    c.strokeStyle = 'rgba(130, 165, 185, 0.14)';
    c.lineWidth = 1;
    for (const r of [28, 54, 78]) {
      c.beginPath();
      c.arc(s / 2, s / 2, r, 0, Math.PI * 2);
      c.stroke();
    }

    // Rail lines
    c.strokeStyle = 'rgba(145, 160, 170, 0.25)';
    for (const rz of [-14, -4, 6, 15]) {
      const [x0, y0] = this.worldToPx(-64, rz);
      const [x1, y1] = this.worldToPx(60, rz);
      c.beginPath();
      c.moveTo(x0, y0);
      c.lineTo(x1, y1);
      c.stroke();
    }

    // Draw pre-baked static zones & cover geometry
    for (const rect of sector.minimapRects) {
      const [cx, cy] = this.worldToPx(rect.x, rect.z);
      const rw = rect.w * scale;
      const rh = rect.h * scale;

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
  }

  public render(
    player: PlayerController,
    factions: FactionMatrix,
    director: AIDirector,
    timeSec: number
  ): void {
    const ctx = this.ctx;
    const s = this.size;
    const scale = (s - 24) / this.worldW;

    ctx.clearRect(0, 0, s, s);
    ctx.save();
    // Circular radar mask
    ctx.beginPath();
    ctx.arc(s / 2, s / 2, s / 2 - 2, 0, Math.PI * 2);
    ctx.clip();

    // Blit pre-baked static overhead layout (1 fast 2D drawImage)
    ctx.drawImage(this.staticLayer, 0, 0);

    // 1. Expanding Acoustic Noise Rings (gunfire & flares)
    for (let i = 0; i < factions.stimuli.length; i++) {
      const stim = factions.stimuli[i];
      const [sx, sy] = this.worldToPx(stim.origin.x, stim.origin.z);
      const t = stim.age / stim.maxAge;
      const rPx = Math.max(3, stim.radius * scale * (0.25 + 0.75 * t));
      ctx.strokeStyle = stim.isFlare
        ? `rgba(255, 84, 54, ${(1 - t) * 0.85})`
        : `rgba(230, 180, 90, ${(1 - t) * 0.55})`;
      ctx.lineWidth = stim.isFlare ? 1.8 : 1.0;
      ctx.beginPath();
      ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 2. Bio-Drives, Radio Logs, and Supply Caches
    for (let i = 0; i < director.pickups.length; i++) {
      const p = director.pickups[i];
      if (p.collected) continue;
      const [px, py] = this.worldToPx(p.pos.x, p.pos.z);
      ctx.fillStyle = p.kind === 'biodrive' ? '#2ee8ff' : p.kind === 'radiolog' ? '#ffbb3b' : '#4ce674';
      ctx.beginPath();
      ctx.arc(px, py, p.kind === 'biodrive' ? 3.5 : 2.3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Plot Infected (Red) & Purge Corps (Yellow + Vision Cones)
    const pulseReveal = player.tacticalPulseTimer > 0;
    for (let i = 0; i < factions.actors.length; i++) {
      const a = factions.actors[i];
      if (!a.alive || a.faction === 'PLAYER_IMMUNE') continue;
      const [ax, ay] = this.worldToPx(a.position.x, a.position.z);

      if (a.faction === 'PURGE_CORPS') {
        // Vision cone
        const ang = Math.atan2(a.forward.z, a.forward.x);
        ctx.fillStyle = 'rgba(240, 190, 52, 0.16)';
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.arc(ax, ay, 18, ang - 0.42, ang + 0.42);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = a.isBoss ? '#ff7722' : '#f2c138';
        ctx.beginPath();
        ctx.arc(ax, ay, a.isBoss ? 4.4 : 2.9, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Infected cluster dot
        ctx.fillStyle = a.isBoss ? '#ff1f52' : '#e63932';
        ctx.beginPath();
        ctx.arc(ax, ay, a.isBoss ? 4.8 : pulseReveal ? 3.2 : 2.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 4. Player Icon & Forward Sight Cone
    const [plX, plY] = this.worldToPx(player.position.x, player.position.z);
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
    ctx.strokeStyle = director.view.extractionActive
      ? 'rgba(64, 240, 128, 0.75)'
      : 'rgba(190, 206, 218, 0.38)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(s / 2, s / 2, s / 2 - 1.5, 0, Math.PI * 2);
    ctx.stroke();

    // Cardinal North indicator
    ctx.fillStyle = 'rgba(220, 232, 240, 0.75)';
    ctx.font = 'bold 9px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('N', s / 2, 11);
  }
}
