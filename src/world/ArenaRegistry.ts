import type * as THREE from 'three';
import type { AssetLoader } from '../engine/AssetLoader';
import type { PhysicsWorld } from '../engine/PhysicsWorld';
import {
  ARENA_CATALOG,
  DEFAULT_ARENA_BOUNDS,
  type ArenaBounds,
  type ArenaChopper,
  type ArenaCinematicPoints,
  type ArenaData,
  type ArenaId,
  type ArenaMeta,
  type ArenaTerminal,
  type ArenaTransitGate,
  type ArenaZone,
  type CoverNode,
  type DestructibleProp,
  type GameModeId,
  type MinimapFeature,
  type MinimapRect,
  type NavOffMeshLink,
  type ShootableLight
} from './ArenaTypes';
import { buildSector7Arena } from './Sector7Builder';
import { buildWard5HospitalArena } from './Ward5HospitalBuilder';
import { buildSektor9FactoryArena } from './Sektor9FactoryBuilder';
import { buildNewMeridianOpenWorld } from './OpenWorldBuilder';

export {
  ARENA_CATALOG,
  DEFAULT_ARENA_BOUNDS,
  buildNewMeridianOpenWorld,
  buildSector7Arena,
  buildWard5HospitalArena,
  buildSektor9FactoryArena,
  type ArenaBounds,
  type ArenaChopper,
  type ArenaCinematicPoints,
  type ArenaData,
  type ArenaId,
  type ArenaMeta,
  type ArenaTerminal,
  type ArenaTransitGate,
  type ArenaZone,
  type CoverNode,
  type DestructibleProp,
  type GameModeId,
  type MinimapFeature,
  type MinimapRect,
  type NavOffMeshLink,
  type ShootableLight
};

/**
 * Looks up display metadata (name, subtitle, default lighting, accent color, chapter, signature mode) for an arena ID.
 */
export function getArenaMeta(id: ArenaId): ArenaMeta {
  return ARENA_CATALOG.find((meta) => meta.id === id) ?? ARENA_CATALOG[0];
}

/**
 * Resolves the canonical Story Campaign arena ID for Chapter 1 (Ward 5), Chapter 2 (Sector 7), or Chapter 3 (Sektor-9).
 */
export function getArenaForChapter(chapter: 1 | 2 | 3): ArenaId {
  return ARENA_CATALOG.find((meta) => meta.id !== 'new_meridian' && meta.chapterIndex === chapter)?.id ?? 'ward5';
}

/**
 * Unified multi-arena factory dispatching cleanly to New Meridian Open World, Sector 7, Ward 5 Quarantine Hospital,
 * or Sektor-9 Industrial Factory.
 * Optionally attaches `arena.group` directly to `scene` when provided.
 */
export function buildArena(
  id: ArenaId,
  assets: AssetLoader,
  physics: PhysicsWorld,
  useNodeMaterials = true,
  scene?: THREE.Scene
): ArenaData {
  let arena: ArenaData;
  switch (id) {
    case 'new_meridian':
      arena = buildNewMeridianOpenWorld(assets, physics, useNodeMaterials);
      break;
    case 'ward5':
      arena = buildWard5HospitalArena(assets, physics, useNodeMaterials);
      break;
    case 'sektor9':
      arena = buildSektor9FactoryArena(assets, physics, useNodeMaterials);
      break;
    case 'sector7':
    default:
      arena = buildSector7Arena(assets, physics, useNodeMaterials);
      break;
  }

  if (scene) {
    scene.add(arena.group);
  }
  return arena;
}
