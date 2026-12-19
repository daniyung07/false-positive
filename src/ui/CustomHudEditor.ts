export type HudPresetId = '2thumb' | '3finger' | '4claw';

export interface HudElementLayout {
  /** Center X in viewport percentage (0..100). */
  xPct: number;
  /** Center Y in viewport percentage (0..100). */
  yPct: number;
  /** Uniform scale multiplier (0.6 .. 1.6). */
  scale: number;
  /** Opacity multiplier (0.2 .. 1.0). */
  opacity: number;
  /** For flow-hosted widgets (#hud-weapon-tray, #minimap-wrap), true once detached to fixed %. */
  detached?: boolean;
}

export interface CustomHudConfig {
  version: 1;
  preset: HudPresetId | 'custom';
  elements: Record<string, HudElementLayout>;
}

interface EditableControlMeta {
  id: string;
  label: string;
  flowHosted?: boolean;
}

export const HUD_STORAGE_KEY = 'fp_custom_hud_v2';

export const EDITABLE_HUD_CONTROLS: readonly EditableControlMeta[] = [
  { id: 'tc-stick-zone', label: 'MOVE STICK' },
  { id: 'tc-fire', label: 'RIGHT FIRE (ADS)' },
  { id: 'tc-fire-left', label: 'LEFT HIP-FIRE' },
  { id: 'tc-ads', label: 'SCOPE / ADS' },
  { id: 'tc-jump', label: 'JUMP / VAULT' },
  { id: 'tc-crouch', label: 'CROUCH / SLIDE' },
  { id: 'tc-reload', label: 'RELOAD' },
  { id: 'tc-melee', label: 'MELEE KNIFE' },
  { id: 'tc-flare', label: 'FLARE' },
  { id: 'tc-heal', label: 'MEDKIT' },
  { id: 'tc-perk', label: 'ACTIVE PERK' },
  { id: 'tc-light', label: 'FLASHLIGHT / NVG' },
  { id: 'hud-core-bar', label: 'ZERO & WEAPON BAR', flowHosted: true },
  { id: 'minimap-wrap', label: 'RADAR MINIMAP', flowHosted: true }
];

const FLOW_HOSTED_IDS = new Set<string>(['hud-core-bar', 'minimap-wrap']);

/**
 * 1-Tap Pro Mobile Shooter Presets (COD Mobile / PUBG Mobile / Free Fire Ergonomics).
 * Every coordinate is a viewport-percentage center (xPct, yPct) so layouts scale gracefully
 * across 6-inch phones (844×390), tablets, and desktop preview windows.
 */
export const HUD_PRESETS: Record<HudPresetId, Record<string, HudElementLayout>> = {
  // 1. Classic 2-Thumb Natural Arc (Default — ZERO & Weapon Bar anchored top-right, clear of legs!)
  '2thumb': {
    'tc-stick-zone': { xPct: 10.5, yPct: 73.0, scale: 1.0, opacity: 0.85 },
    'tc-fire':       { xPct: 84.5, yPct: 73.5, scale: 1.0, opacity: 0.95 },
    'tc-fire-left':  { xPct: 7.2,  yPct: 47.0, scale: 1.0, opacity: 0.90 },
    'tc-ads':        { xPct: 92.8, yPct: 52.5, scale: 1.0, opacity: 0.90 },
    'tc-jump':       { xPct: 76.0, yPct: 57.0, scale: 1.0, opacity: 0.88 },
    'tc-crouch':     { xPct: 73.0, yPct: 79.0, scale: 1.0, opacity: 0.88 },
    'tc-reload':     { xPct: 85.2, yPct: 92.0, scale: 1.0, opacity: 0.88 },
    'tc-melee':      { xPct: 60.5, yPct: 78.5, scale: 1.0, opacity: 0.85 },
    'tc-flare':      { xPct: 19.2, yPct: 91.0, scale: 1.0, opacity: 0.88 },
    'tc-heal':       { xPct: 24.8, yPct: 91.0, scale: 1.0, opacity: 0.88 },
    'tc-perk':       { xPct: 30.4, yPct: 91.0, scale: 1.0, opacity: 0.92 },
    'tc-light':      { xPct: 36.0, yPct: 91.0, scale: 1.0, opacity: 0.88 },
    'hud-core-bar':  { xPct: 88.0, yPct: 22.0, scale: 1.0, opacity: 1.0, detached: false },
    'minimap-wrap':  { xPct: 7.0,  yPct: 14.0, scale: 1.0, opacity: 1.0, detached: false }
  },
  // 2. 3-Finger Hybrid (Left-Index Fire High-Left + Spacious Right-Thumb Aim & Movement Arc)
  '3finger': {
    'tc-stick-zone': { xPct: 11.0, yPct: 75.0, scale: 1.0, opacity: 0.78 },
    'tc-fire-left':  { xPct: 11.5, yPct: 31.0, scale: 1.30, opacity: 0.94 },
    'tc-fire':       { xPct: 89.5, yPct: 77.0, scale: 0.90, opacity: 0.82 },
    'tc-ads':        { xPct: 92.0, yPct: 48.0, scale: 1.05, opacity: 0.92 },
    'tc-jump':       { xPct: 80.0, yPct: 53.0, scale: 1.0, opacity: 0.88 },
    'tc-crouch':     { xPct: 77.0, yPct: 75.0, scale: 1.05, opacity: 0.88 },
    'tc-reload':     { xPct: 86.0, yPct: 92.0, scale: 0.95, opacity: 0.86 },
    'tc-melee':      { xPct: 61.5, yPct: 78.5, scale: 0.95, opacity: 0.84 },
    'tc-flare':      { xPct: 19.5, yPct: 91.0, scale: 0.95, opacity: 0.85 },
    'tc-heal':       { xPct: 25.0, yPct: 91.0, scale: 0.95, opacity: 0.85 },
    'tc-perk':       { xPct: 30.5, yPct: 91.0, scale: 0.95, opacity: 0.90 },
    'tc-light':      { xPct: 36.0, yPct: 91.0, scale: 0.95, opacity: 0.85 },
    'hud-core-bar':  { xPct: 88.0, yPct: 22.0, scale: 1.0, opacity: 1.0, detached: false },
    'minimap-wrap':  { xPct: 26.5, yPct: 14.0, scale: 0.92, opacity: 0.92, detached: true }
  },
  // 3. 4-Finger Pro Claw (Top-Left Fire, Top-Right ADS, hud-core-bar moves top-center to stay clear!)
  '4claw': {
    'tc-stick-zone': { xPct: 11.0, yPct: 76.0, scale: 1.08, opacity: 0.74 },
    'tc-fire':       { xPct: 10.5, yPct: 28.5, scale: 1.15, opacity: 0.94 },
    'tc-fire-left':  { xPct: 19.5, yPct: 24.5, scale: 0.95, opacity: 0.86 },
    'tc-ads':        { xPct: 89.0, yPct: 28.0, scale: 1.12, opacity: 0.94 },
    'tc-jump':       { xPct: 80.0, yPct: 41.0, scale: 1.02, opacity: 0.88 },
    'tc-crouch':     { xPct: 90.0, yPct: 50.0, scale: 1.02, opacity: 0.88 },
    'tc-melee':      { xPct: 72.0, yPct: 32.0, scale: 0.92, opacity: 0.84 },
    'tc-reload':     { xPct: 90.5, yPct: 77.0, scale: 0.98, opacity: 0.86 },
    'tc-flare':      { xPct: 20.0, yPct: 91.0, scale: 0.95, opacity: 0.84 },
    'tc-heal':       { xPct: 25.5, yPct: 91.0, scale: 0.95, opacity: 0.84 },
    'tc-perk':       { xPct: 31.0, yPct: 91.0, scale: 0.95, opacity: 0.90 },
    'tc-light':      { xPct: 36.5, yPct: 91.0, scale: 0.95, opacity: 0.84 },
    'hud-core-bar':  { xPct: 50.0, yPct: 13.0, scale: 0.90, opacity: 0.95, detached: true },
    'minimap-wrap':  { xPct: 30.0, yPct: 14.0, scale: 0.90, opacity: 0.90, detached: true }
  }
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function clonePreset(preset: HudPresetId): CustomHudConfig {
  const src = HUD_PRESETS[preset];
  const elements: Record<string, HudElementLayout> = {};
  for (const meta of EDITABLE_HUD_CONTROLS) {
    const e = src[meta.id];
    elements[meta.id] = {
      xPct: e.xPct,
      yPct: e.yPct,
      scale: e.scale,
      opacity: e.opacity,
      detached: Boolean(e.detached)
    };
  }
  return { version: 1, preset, elements };
}

/**
 * Interactive COD Mobile / PUBG Mobile style Custom HUD Layout Editor.
 * - Direct touch & mouse pointer dragging across all 14 movable HUD elements.
 * - Live Size / Scale (60%–160%) and Opacity (20%–100%) sliders.
 * - 1-Tap Pro Presets (2-THUMB, 3-FINGER, 4-FINGER CLAW), Reset, and persistent localStorage (`fp_custom_hud_v1`).
 * - Forces touch HUD visible cleanly via `body.hud-editing` even on desktop or Deploy Menu, then restores cleanly on exit.
 */
export class CustomHudEditor {
  public isOpen = false;
  public onOpenChange?: (open: boolean) => void;

  private config: CustomHudConfig;
  private selectedId: string = 'tc-fire';
  private elements = new Map<string, HTMLElement>();

  // Toolbar DOM refs
  private readonly barEl: HTMLElement | null;
  private readonly labelEl: HTMLElement | null;
  private readonly coordsEl: HTMLElement | null;
  private readonly scaleSlider: HTMLInputElement | null;
  private readonly scaleValEl: HTMLElement | null;
  private readonly opacitySlider: HTMLInputElement | null;
  private readonly opacityValEl: HTMLElement | null;
  private readonly presetBtns: Record<HudPresetId, HTMLElement | null>;
  private readonly dockBtn: HTMLElement | null;
  private readonly resetBtn: HTMLElement | null;
  private readonly saveBtn: HTMLElement | null;

  // Floating toolbar dock state (auto-docks bottom on 4-FINGER CLAW so top-left Fire & Minimap stay clear!)
  public dockBottom = false;

  // Active drag state
  private draggingId: string | null = null;
  private dragPointerId: number | null = null;
  private dragOffsetX = 0;
  private dragOffsetY = 0;

  constructor(onOpenChange?: (open: boolean) => void) {
    this.onOpenChange = onOpenChange;

    this.barEl = document.getElementById('hud-editor-bar');
    this.labelEl = document.getElementById('hud-edit-label');
    this.coordsEl = document.getElementById('hud-edit-coords');
    this.scaleSlider = document.getElementById('hud-edit-scale') as HTMLInputElement | null;
    this.scaleValEl = document.getElementById('hud-edit-scale-val');
    this.opacitySlider = document.getElementById('hud-edit-opacity') as HTMLInputElement | null;
    this.opacityValEl = document.getElementById('hud-edit-opacity-val');
    this.presetBtns = {
      '2thumb': document.getElementById('hud-preset-2thumb'),
      '3finger': document.getElementById('hud-preset-3finger'),
      '4claw': document.getElementById('hud-preset-4claw')
    };
    this.dockBtn = document.getElementById('hud-edit-dock');
    this.resetBtn = document.getElementById('hud-edit-reset');
    this.saveBtn = document.getElementById('hud-edit-save');

    for (const meta of EDITABLE_HUD_CONTROLS) {
      const el = document.getElementById(meta.id);
      if (el) {
        this.elements.set(meta.id, el);
        el.classList.add('hud-edit-target');
      }
    }

    this.config = this.loadFromStorage();
    this.bindToolbarEvents();
    this.bindDragEvents();
    this.applyAllLayouts();
    this.syncPresetHighlight();
    this.setToolbarDockBottom(this.config.preset === '4claw');

    // Re-clamp & adapt layouts cleanly if a phone rotates between portrait and landscape
    const onViewportChange = () => {
      this.applyAllLayouts();
    };
    window.addEventListener('resize', onViewportChange);
    window.addEventListener('orientationchange', onViewportChange);
  }

  private isPortraitGuardActive(): boolean {
    return window.innerHeight > window.innerWidth && window.innerWidth <= 680;
  }

  public setToolbarDockBottom(bottom: boolean): void {
    this.dockBottom = bottom;
    this.barEl?.classList.toggle('dock-bottom', bottom);
  }

  public open(): void {
    if (this.isOpen) return;
    this.isOpen = true;
    document.body.classList.add('hud-editing');
    this.applyAllLayouts();
    this.selectElement(this.selectedId || 'tc-fire');
    this.syncPresetHighlight();
    this.setToolbarDockBottom(this.config.preset === '4claw');
    this.onOpenChange?.(true);
  }

  public close(save = true): void {
    if (!this.isOpen) return;
    if (save) {
      this.saveToStorage();
    }
    this.isOpen = false;
    this.draggingId = null;
    this.dragPointerId = null;
    this.clearSelectionHighlight();
    document.body.classList.remove('hud-editing');
    this.onOpenChange?.(false);
  }

  public applyPreset(preset: HudPresetId, persist = false): void {
    this.config = clonePreset(preset);
    this.applyAllLayouts();
    this.syncPresetHighlight();
    this.setToolbarDockBottom(preset === '4claw');
    if (this.isOpen) {
      this.selectElement(this.selectedId || 'tc-fire');
    }
    if (persist) {
      this.saveToStorage();
    }
  }

  public resetToDefault(): void {
    this.applyPreset('2thumb', true);
  }

  public getConfig(): CustomHudConfig {
    return this.config;
  }

  public selectElement(id: string): void {
    if (!this.elements.has(id)) return;
    this.selectedId = id;
    this.clearSelectionHighlight();
    const el = this.elements.get(id);
    el?.classList.add('hud-edit-selected');

    const meta = EDITABLE_HUD_CONTROLS.find((m) => m.id === id);
    const entry = this.config.elements[id];
    if (this.labelEl) {
      this.labelEl.textContent = meta?.label ?? id.toUpperCase();
    }
    if (entry) {
      this.syncSlidersForEntry(entry);
    }
  }

  private clearSelectionHighlight(): void {
    this.elements.forEach((el) => el.classList.remove('hud-edit-selected'));
  }

  private syncSlidersForEntry(entry: HudElementLayout): void {
    const scalePct = Math.round(entry.scale * 100);
    const opPct = Math.round(entry.opacity * 100);
    if (this.scaleSlider) this.scaleSlider.value = String(scalePct);
    if (this.scaleValEl) this.scaleValEl.textContent = `${scalePct}%`;
    if (this.opacitySlider) this.opacitySlider.value = String(opPct);
    if (this.opacityValEl) this.opacityValEl.textContent = `${opPct}%`;
    if (this.coordsEl) {
      this.coordsEl.textContent = `${entry.xPct.toFixed(1)}%, ${entry.yPct.toFixed(1)}%`;
    }
  }

  private syncPresetHighlight(): void {
    (Object.keys(this.presetBtns) as HudPresetId[]).forEach((key) => {
      this.presetBtns[key]?.classList.toggle('active', this.config.preset === key);
    });
  }

  private applyAllLayouts(): void {
    for (const meta of EDITABLE_HUD_CONTROLS) {
      const entry = this.config.elements[meta.id];
      if (entry) {
        this.applyElementLayout(meta.id, entry);
      }
    }
  }

  /**
   * Non-destructive portrait fallback coordinates for narrow portrait phones so utility
   * buttons and edge controls never pile on top of each other or clip off-screen if the
   * player opens HUD Editor while briefly holding the phone vertically.
   */
  private getPortraitVisualFallback(id: string): { xPct: number; yPct: number } | null {
    switch (id) {
      case 'tc-stick-zone':
        return { xPct: 16.5, yPct: 71.0 };
      case 'tc-fire-left':
        return { xPct: 11.0, yPct: 48.0 };
      case 'tc-ads':
        return { xPct: 88.5, yPct: 52.0 };
      case 'tc-jump':
        return { xPct: 72.0, yPct: 58.0 };
      case 'tc-melee':
        return { xPct: 58.0, yPct: 68.0 };
      case 'tc-fire':
        return { xPct: 83.0, yPct: 72.0 };
      case 'tc-crouch':
        return { xPct: 68.0, yPct: 78.5 };
      case 'tc-reload':
        return { xPct: 86.0, yPct: 90.5 };
      case 'tc-flare':
        return { xPct: 11.0, yPct: 82.5 };
      case 'tc-heal':
        return { xPct: 24.5, yPct: 82.5 };
      case 'tc-perk':
        return { xPct: 38.0, yPct: 82.5 };
      case 'tc-light':
        return { xPct: 51.5, yPct: 82.5 };
      default:
        return null;
    }
  }

  private applyElementLayout(id: string, entry: HudElementLayout): void {
    const el = this.elements.get(id);
    if (!el) return;

    const scale = clamp(entry.scale, 0.6, 1.6);
    const opacity = clamp(entry.opacity, 0.2, 1.0);
    el.style.setProperty('--hud-scale', scale.toFixed(2));
    el.style.opacity = opacity.toFixed(2);

    const portrait = this.isPortraitGuardActive();
    let renderX = entry.xPct;
    let renderY = entry.yPct;

    if (portrait && this.config.preset !== 'custom') {
      const fb = this.getPortraitVisualFallback(id);
      if (fb) {
        renderX = fb.xPct;
        renderY = fb.yPct;
      }
    }

    if (FLOW_HOSTED_IDS.has(id)) {
      if (entry.detached) {
        el.classList.add('hud-custom-fixed');
        el.style.left = `${clamp(renderX, portrait ? 10 : 4, portrait ? 90 : 96).toFixed(2)}%`;
        el.style.top = `${clamp(renderY, portrait ? 14 : 6, portrait ? 92 : 94).toFixed(2)}%`;
        el.style.transform = '';
      } else {
        el.classList.remove('hud-custom-fixed');
        el.style.left = '';
        el.style.top = '';
        el.style.transform = scale !== 1 ? `scale(${scale.toFixed(2)})` : '';
      }
    } else {
      const minX = portrait ? (id === 'tc-stick-zone' ? 14 : 8) : 3;
      const maxX = portrait ? (id === 'tc-stick-zone' ? 86 : 92) : 97;
      const minY = portrait ? 18 : 5;
      const maxY = portrait ? 94 : 95;
      el.style.left = `${clamp(renderX, minX, maxX).toFixed(2)}%`;
      el.style.top = `${clamp(renderY, minY, maxY).toFixed(2)}%`;
      el.style.right = 'auto';
      el.style.bottom = 'auto';
    }
  }

  private bindToolbarEvents(): void {
    this.scaleSlider?.addEventListener('input', () => {
      const entry = this.config.elements[this.selectedId];
      if (!entry) return;
      const pct = clamp(Number(this.scaleSlider!.value), 60, 160);
      entry.scale = pct / 100;
      this.config.preset = 'custom';
      if (this.scaleValEl) this.scaleValEl.textContent = `${pct}%`;
      this.applyElementLayout(this.selectedId, entry);
      this.syncPresetHighlight();
    });

    this.opacitySlider?.addEventListener('input', () => {
      const entry = this.config.elements[this.selectedId];
      if (!entry) return;
      const pct = clamp(Number(this.opacitySlider!.value), 20, 100);
      entry.opacity = pct / 100;
      this.config.preset = 'custom';
      if (this.opacityValEl) this.opacityValEl.textContent = `${pct}%`;
      this.applyElementLayout(this.selectedId, entry);
      this.syncPresetHighlight();
    });

    this.presetBtns['2thumb']?.addEventListener('click', () => this.applyPreset('2thumb'));
    this.presetBtns['3finger']?.addEventListener('click', () => this.applyPreset('3finger'));
    this.presetBtns['4claw']?.addEventListener('click', () => this.applyPreset('4claw'));

    this.dockBtn?.addEventListener('click', () => {
      this.setToolbarDockBottom(!this.dockBottom);
    });

    this.resetBtn?.addEventListener('click', () => {
      this.applyPreset('2thumb');
    });

    this.saveBtn?.addEventListener('click', () => {
      this.close(true);
    });

    window.addEventListener('keydown', (e) => {
      if (this.isOpen && e.code === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        this.close(true);
      }
    });
  }

  private bindDragEvents(): void {
    this.elements.forEach((el, id) => {
      el.addEventListener(
        'pointerdown',
        (e: PointerEvent) => {
          if (!this.isOpen) return;
          e.preventDefault();
          e.stopPropagation();

          this.selectElement(id);
          const entry = this.config.elements[id];
          if (!entry) return;

          const rect = el.getBoundingClientRect();
          const cx = rect.left + rect.width * 0.5;
          const cy = rect.top + rect.height * 0.5;
          const vw = Math.max(1, window.innerWidth);
          const vh = Math.max(1, window.innerHeight);

          // If dragging a flow-hosted widget (#hud-weapon-tray or #minimap-wrap),
          // promote cleanly to fixed % at its exact visual position with zero jump!
          if (FLOW_HOSTED_IDS.has(id) && !entry.detached) {
            entry.detached = true;
            entry.xPct = (cx / vw) * 100;
            entry.yPct = (cy / vh) * 100;
            this.applyElementLayout(id, entry);
          }

          this.draggingId = id;
          this.dragPointerId = e.pointerId;
          this.dragOffsetX = cx - e.clientX;
          this.dragOffsetY = cy - e.clientY;

          try {
            el.setPointerCapture(e.pointerId);
          } catch {
            // Safe fallback if browser declines capture
          }
        },
        { passive: false }
      );

      el.addEventListener(
        'pointermove',
        (e: PointerEvent) => {
          if (!this.isOpen || this.draggingId !== id || this.dragPointerId !== e.pointerId) return;
          e.preventDefault();
          e.stopPropagation();

          const entry = this.config.elements[id];
          if (!entry) return;

          const vw = Math.max(1, window.innerWidth);
          const vh = Math.max(1, window.innerHeight);
          const rect = el.getBoundingClientRect();
          const padX = Math.max(20, rect.width * 0.5 + 6);
          const padY = Math.max(20, rect.height * 0.5 + 6);

          const targetCx = clamp(e.clientX + this.dragOffsetX, padX, Math.max(padX, vw - padX));
          const targetCy = clamp(e.clientY + this.dragOffsetY, padY, Math.max(padY, vh - padY));

          entry.xPct = Number(((targetCx / vw) * 100).toFixed(2));
          entry.yPct = Number(((targetCy / vh) * 100).toFixed(2));
          this.config.preset = 'custom';
          this.applyElementLayout(id, entry);
          this.syncSlidersForEntry(entry);
          this.syncPresetHighlight();
        },
        { passive: false }
      );

      const finishDrag = (e: PointerEvent) => {
        if (this.draggingId !== id || this.dragPointerId !== e.pointerId) return;
        this.draggingId = null;
        this.dragPointerId = null;
        try {
          if (el.hasPointerCapture(e.pointerId)) {
            el.releasePointerCapture(e.pointerId);
          }
        } catch {
          // Ignored
        }
      };

      el.addEventListener('pointerup', finishDrag);
      el.addEventListener('pointercancel', finishDrag);
    });

    // Live always-available drag handle on ZERO & WEAPON BAR (#hud-core-grip) so players can reposition mid-match!
    const gripEl = document.getElementById('hud-core-grip');
    const coreBar = this.elements.get('hud-core-bar');
    if (gripEl && coreBar) {
      let gripActive = false;
      let gripPid: number | null = null;
      let offX = 0;
      let offY = 0;

      gripEl.addEventListener(
        'pointerdown',
        (e: PointerEvent) => {
          if (this.isOpen) return; // Editor handles full-card drag itself
          e.preventDefault();
          e.stopPropagation();
          const entry = this.config.elements['hud-core-bar'];
          if (!entry) return;
          const rect = coreBar.getBoundingClientRect();
          const cx = rect.left + rect.width * 0.5;
          const cy = rect.top + rect.height * 0.5;
          const vw = Math.max(1, window.innerWidth);
          const vh = Math.max(1, window.innerHeight);
          if (!entry.detached) {
            entry.detached = true;
            entry.xPct = (cx / vw) * 100;
            entry.yPct = (cy / vh) * 100;
            this.applyElementLayout('hud-core-bar', entry);
          }
          gripActive = true;
          gripPid = e.pointerId;
          offX = cx - e.clientX;
          offY = cy - e.clientY;
          gripEl.classList.add('dragging');
          try {
            gripEl.setPointerCapture(e.pointerId);
          } catch {
            // Safe fallback
          }
        },
        { passive: false }
      );

      gripEl.addEventListener(
        'pointermove',
        (e: PointerEvent) => {
          if (!gripActive || gripPid !== e.pointerId) return;
          e.preventDefault();
          e.stopPropagation();
          const entry = this.config.elements['hud-core-bar'];
          if (!entry) return;
          const vw = Math.max(1, window.innerWidth);
          const vh = Math.max(1, window.innerHeight);
          const rect = coreBar.getBoundingClientRect();
          const padX = Math.max(24, rect.width * 0.5 + 4);
          const padY = Math.max(24, rect.height * 0.5 + 4);
          const targetCx = clamp(e.clientX + offX, padX, Math.max(padX, vw - padX));
          const targetCy = clamp(e.clientY + offY, padY, Math.max(padY, vh - padY));
          entry.xPct = Number(((targetCx / vw) * 100).toFixed(2));
          entry.yPct = Number(((targetCy / vh) * 100).toFixed(2));
          this.config.preset = 'custom';
          this.applyElementLayout('hud-core-bar', entry);
        },
        { passive: false }
      );

      const finishGrip = (e: PointerEvent) => {
        if (!gripActive || gripPid !== e.pointerId) return;
        gripActive = false;
        gripPid = null;
        gripEl.classList.remove('dragging');
        this.saveToStorage();
        try {
          if (gripEl.hasPointerCapture(e.pointerId)) {
            gripEl.releasePointerCapture(e.pointerId);
          }
        } catch {
          // Ignored
        }
      };
      gripEl.addEventListener('pointerup', finishGrip);
      gripEl.addEventListener('pointercancel', finishGrip);
    }
  }

  private loadFromStorage(): CustomHudConfig {
    const fallback = clonePreset('2thumb');
    try {
      const raw = window.localStorage.getItem(HUD_STORAGE_KEY);
      if (!raw) return fallback;
      const parsed = JSON.parse(raw) as Partial<CustomHudConfig> | null;
      if (!parsed || typeof parsed !== 'object' || !parsed.elements) return fallback;

      const validPreset =
        parsed.preset === '2thumb' ||
        parsed.preset === '3finger' ||
        parsed.preset === '4claw' ||
        parsed.preset === 'custom'
          ? parsed.preset
          : 'custom';

      const merged = clonePreset('2thumb');
      merged.preset = validPreset;
      for (const meta of EDITABLE_HUD_CONTROLS) {
        const saved = parsed.elements[meta.id];
        if (!saved || typeof saved !== 'object') continue;
        const xPct = Number(saved.xPct);
        const yPct = Number(saved.yPct);
        const scale = Number(saved.scale);
        const opacity = Number(saved.opacity);
        if (Number.isFinite(xPct) && Number.isFinite(yPct)) {
          merged.elements[meta.id] = {
            xPct: clamp(xPct, 3, 97),
            yPct: clamp(yPct, 5, 95),
            scale: Number.isFinite(scale) ? clamp(scale, 0.6, 1.6) : 1.0,
            opacity: Number.isFinite(opacity) ? clamp(opacity, 0.2, 1.0) : 0.9,
            detached: FLOW_HOSTED_IDS.has(meta.id) ? Boolean(saved.detached) : undefined
          };
        }
      }
      return merged;
    } catch {
      return fallback;
    }
  }

  private saveToStorage(): void {
    try {
      window.localStorage.setItem(HUD_STORAGE_KEY, JSON.stringify(this.config));
    } catch {
      // Safely ignored in private/restricted storage contexts
    }
  }
}
