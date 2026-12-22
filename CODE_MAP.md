# FALSE POSITIVE — Repo Code Map



> Auto-generated (0 LLM tokens) from `src/`, `scripts/`, `vite.config.ts` — **52 files, 88,689 lines**.

> Re-run `map_repo.py . --out CODE_MAP.md` after structural changes. Line numbers reflect current disk state.



### `vite.config.ts` (34 lines)

### `scripts/generate-sfx.py` (186 lines)
- **Top:** write_wav:L22, master_to_mp3:L36, synth_barbed_crowbar:L51, synth_tactical_pistol:L111, main:L175

### `scripts/generate-vo.py` (838 lines)
- **Top:** b:L98, validate_guardrails:L545, synth_clause_retry:L571, make_silence_wav:L587, trim_and_declick:L598, generate_one_clip:L628, analyze_metrics:L689, verify_all:L750, run_build:L787, main:L804

### `scripts/rsi/eval_scorecard.mjs` (9 lines)

### `scripts/rsi/eval_scorecard.py` (794 lines)
- **Top:** QuietHandler:L38, compute_pixel_metrics:L46, make_grid:L115, wait_for_debug_ready:L129, step_frames:L140, take_shot:L154, get_stats_snapshot:L159, keep_player_alive:L180, check_ui_overlaps:L189, check_deploy_buffs:L240, measure_rig_grounding:L278, audit_assets:L311, run_desktop:L334, run_mobile:L604, evaluate_gates:L666, main:L736
- **Methods:** __init__:L39, log_message:L42

### `scripts/rsi/record_receipt.mjs` (55 lines)

### `src/main.ts` (4710 lines)
- **Top:** FPDebugBossInfo:L66, FPDebugSightNdc:L76, FPDebugPlayerPoseDiag:L84, FPDebugZombieActivityDiag:L98, FPDebugHumanActivityDiag:L109, FPDebugAiActivityDiag:L119, FPDebugStepResult:L124, FPDebugAudioEvent:L136, FPDebugAmmoState:L142, FPDebugAimAssistDiag:L151, FPDebugMedalTestResult:L161, FPDebugEnemyHpEntry:L167, FPDebugDirectorView:L178, FPDebugStats:L184, FPDebugCutsceneState:L220, FPDebugHolsterState:L248, FPDebugOpenWorldStatus:L258, FPDebugAPI:L303, bootstrap:L380

### `src/vite-env.d.ts` (1 lines)

### `src/animation/FootPhaseTracker.ts` (143 lines)
- **Top:** FootSide:L9, FootPhaseTracker:L11, stanceWindowWeight:L134
- **Methods:** reset:L33, update:L51

### `src/animation/LayeredAnimController.ts` (656 lines)
- **Top:** isLowerBodyTrack:L17, SplitClipPair:L26, getOrSplitHumanClip:L39, LowerLocoSlot:L62, UpperActionSlot:L76, LayeredAnimController:L94
- **Methods:** getActiveUpperSlot:L286, triggerDeath:L290, resumeAll:L303, revive:L337, triggerRunStop:L357, triggerTurnInPlace:L370, triggerVault:L383, triggerUpperOneShot:L395, update:L410

### `src/animation/LocomotionKinematics.ts` (257 lines)
- **Top:** wrapAngleRad:L5, LocomotionKinematics:L21
- **Methods:** reset:L60, stepVelocity:L89, stepPosture:L166, getTurnStepLift:L252

### `src/animation/SecondarySpringSolver.ts` (102 lines)
- **Top:** Spring1D:L8, Spring3D:L53
- **Methods:** impulse:L20, kick:L24, reset:L29, update:L35, setParams:L64, setTarget:L73, impulse:L79, kick:L85, reset:L91, update:L97

### `src/animation/TwoBoneIK.ts` (386 lines)
- **Top:** FootIKOutput:L40, solveTwoBoneIK:L54, solveGroundFootIK:L240, alignFootToSlopeNormal:L350

### `src/animation/WeaponGripSolver.ts` (3256 lines)
- **Top:** ReloadCheckpointFractions:L5, setWeaponSocketManifest:L23, getReloadCheckpoints:L31, FingerChainRig:L60, HandFingerRig:L78, ActorWeaponRig:L88, FingerPresetId:L103, FingerAnglesDeg:L124, WeaponReloadAnchor:L648, resolveHeroSafeArmReach:L783, clampTargetToArmReach:L795, makeEmptyChain:L813, makeEmptyHandRig:L830, bindFingerBone:L841, matchHandFingerSuffix:L872, buildHandFingerRigs:L897, buildActorWeaponRig:L913, snapshotChain:L987, restoreChain:L993, snapshotPreAimFingers:L999, restorePreAimFingers:L1013, applyActorDeltaRot:L1031, setHandWorldBasis:L1056, applyForearmTwistSplitAndHandBasis:L1089, lockWeaponSocketWorld:L1144, applyChainCurl:L1161, applyThumbPose:L1191, applyHandFingerPreset:L1221, applyTriggerDisciplineIndex:L1239, applyBlendedHandFingerPresets:L1265, updateDynamicCompoundBowMesh:L1329, writeStringSegment:L1371, setTri:L1412, measureBoneActorYaw:L1428, alignSpineAndHeadYaw:L1445, solveFullWeaponPoseAndGrips:L1484 ...

### `src/config/buffs.ts` (178 lines)
- **Top:** GearBuffId:L1, GearBuffSelection:L3, GearBuffMeta:L5, GearBuffModifiers:L65, loadGearBuffs:L84, saveGearBuffs:L112, computeGearModifiers:L133, countActiveGearBuffs:L171

### `src/config/characters.ts` (565 lines)
- **Top:** SurvivorId:L3, ActivePerkId:L5, SurvivorProfile:L15, readStoredUnlockedIds:L488, getSurvivorById:L511, isSurvivorUnlocked:L519, unlockSurvivor:L533, getUnlockedSurvivorIds:L556

### `src/config/enemies.ts` (411 lines)
- **Top:** FactionId:L3, ZombieCategoryId:L5, HumanClassId:L13, ZombieSpec:L20, HumanSpec:L66, EnemyHitboxDims:L393, getEnemyHitboxByName:L409

### `src/config/thermalPresets.ts` (483 lines)
- **Top:** ThermalPresetId:L1, FpsCapOption:L2, ThermalPreset:L8, GpuDetectionInfo:L51, InitialQualityResolution:L61, createMobilePreset:L229, isValidThermalPresetId:L290, normalizeFpsCap:L296, normalizeThermalPresetId:L313, detectMobileDevice:L330, classifyGpuRenderer:L350, resolveInitialQualityTier:L399, saveQualityTierPreference:L452, getDefaultThermalPresetId:L462, getThermalPreset:L466

### `src/config/weapons.ts` (365 lines)
- **Top:** WeaponId:L1, WeaponSpec:L12, computeFalloffMultiplier:L360

### `src/data/voiceManifest.ts` (1367 lines)
- **Top:** VoiceFilterStyle:L1, SurvivorVoiceId:L3, SurvivorCalloutKind:L4, VoiceClipId:L6, VoiceManifestEntry:L112, normalizeVoiceText:L954, resolveVoiceClipId:L972, matchVoiceClipId:L988

### `src/engine/AssetLoader.ts` (6130 lines)
- **Top:** WorldWeaponModelId:L32, HitFlashVariant:L33, ActorArchetype:L34, WeaponGripFamily:L35, ActorActionName:L36, WeaponSocketManifest:L54, TacticalLocomotionPose:L147, PreAimQuatCache:L218, PreZombieQuatCache:L244, PBRTextureSet:L263, RiggedActorInstance:L269, RiggedActor:L356, restorePreAimPose:L362, restorePreZombiePose:L397, HumanDecorationResult:L421, applyActorSpaceBoneRot:L492, setActorSpaceBoneAbsRot:L516, setActorSpaceBoneTargetDir:L542, slingWeaponToSpine2:L578, xformGeom:L612, mergeAndDispose:L669, makeWorldChamferedBox:L684, makeWorldLathePart:L808, applyAnisotropyToTexture:L852, applyAnisotropyToMaterial:L887, applyAnisotropyToScene:L899, syncAoMapChannel:L919, disposeMaterialTextures:L952, dequantizeSkinnedGeometry:L968, getSkinnedAttrSignature:L1041, mergeSameMaterialSkinnedMeshes:L1055, createWeaponSurfaceTextures:L1137, basenameOf:L1266, normalizeActionKey:L1271, AssetLoader:L1287
- **Methods:** loadSharedAnimations:L1410, getWeaponSocketManifest:L1493, getOrAdaptSharedClip:L1504, getOrBuildGroundedZombieClawClip:L1568, getOrBuildMaskedCrouchWalkClip:L1708, getOrBuildTacticalChestReloadClip:L1797, getOrBakeTacticalAlbedoTexture:L1931, cloneAsLeanStandardMaterial:L2037, getOrCreateArchetypeMaterial:L2073, getOrCreateVisorMaterial:L2089, getOrCreateHitFlashMaterial:L2131, getOrCreateAttachmentMaterial:L2151, getOrCreateAttachmentGeometry:L2188, setActorHitFlash:L2206, setWardenVentOverheat:L2237, initMeshopt:L2253, getMaxAnisotropy:L2265, setMaxAnisotropy:L2273, resolveUrl:L2338, isStaticSetpieceGLB:L2346, loadGLTF:L2350, tryLoadOptionalGLTF:L2393, getCachedGLTF:L2447, instantiatePropFromCache:L2451, preloadSharedModels:L2485, getFppHandsMaster:L2514, ensureFppHandsLoaded:L2519, preloadArenaSetpieces:L2525, evictOtherArenaSetpieces:L2583, loadPBRSet:L2660, instantiateRiggedActor:L2734, attachLayeredAnimController:L3347, applyGroundFootIK:L3400, getMergedWeaponGeometry:L3443, buildWeaponModel:L3896, decorateSurvivorKit:L4056, decorateHumanEnemy:L4131, getOrCreateSpitterSacMaps:L4563, decorateZombie:L4743, restorePreAimPose:L4861 ...

### `src/engine/AudioManager.ts` (3900 lines)
- **Top:** AudioWeaponId:L17, FootstepSurface:L18, RadioChirpStyle:L19, KillMedalTier:L20, CinematicStingerKind:L21, VoiceRole:L27, SoldierBarkEvent:L43, ZombieVocalKind:L50, PlayVoiceClipOptions:L64, AudioLogEvent:L93, AudioManager:L196
- **Methods:** logEvent:L262, resetWallClock:L271, unlock:L277, loadWeaponSfxBuffer:L303, preloadWeaponSfx:L332, createRadioDriveCurve:L342, getAudioStream:L355, getCaptureStream:L369, isUnlocked:L373, setMuted:L377, setMasterVolume:L388, getMasterVolume:L402, setVoiceEnabled:L406, isVoiceEnabled:L413, setPaused:L420, setListenerPose:L446, computeSpatial:L466, getOutputDestination:L499, canPlayWorldAudio:L514, createNoiseBuffers:L518, startAmbientWind:L558, playWeaponFire:L592, playHitMarker:L1139, playKillConfirm:L1177, playReload:L1246, playBootScuff:L1311, playBowDraw:L1336, playBioScannerAlert:L1377, playFlareToss:L1400, playExplosion:L1422, playBarrelExplosion:L1450, playInfectedRoar:L1508, playZombieVocal:L1517, playAcidSplash:L1531, playStalkerClick:L1574, playGrenadePin:L1581, playGrenadeBounce:L1661, playSmokeHiss:L1728, playHolster:L1814, playThunder:L1881 ...

### `src/engine/CameraFrustumCuller.ts` (571 lines)
- **Top:** CameraFrustumCuller:L36
- **Methods:** registerArenaRoot:L64, registerSkylineMeshes:L88, refreshSkylineMeshes:L105, registerMesh:L269, markDirty:L370, update:L379, restoreAll:L520, clear:L540, dispose:L563, getEntryCount:L568

### `src/engine/NavMeshManager.ts` (293 lines)
- **Top:** NavMeshManager:L48
- **Methods:** buildFromMeshes:L72, computeNextWaypoint:L185, invalidateActorCache:L274, clearPathCache:L278, reset:L282, dispose:L290

### `src/engine/ObjectPool.ts` (2867 lines)
- **Top:** GroundHeightFn:L6, WallRaycastHit:L7, WallRaycastFn:L8, TacticalDeployableKind:L14, ThrownGrenadeKind:L15, ThrownGrenadeOwner:L16, AcidPoolSlot:L58, FlareSlot:L66, ChemCloudSlot:L92, ProximityTrapOptions:L120, createAcidPoolTexture:L129, createScorchDecalTexture:L253, createWorldMuzzleTexture:L311, createShockwaveRingTexture:L354, createChemCloudTexture:L377, createFlareGlowTexture:L408, createContactShadowTexture:L438, createDustMoteTexture:L460, ContactShadowActorLike:L479, VFXPool:L591
- **Methods:** registerInstancedPool:L1137, getOwnedMeshes:L1155, pushContactShadow:L1159, updateContactShadows:L1176, clearContactShadows:L1218, getGroundY:L1230, setGroundHeightFn:L1238, setWallRaycastFn:L1246, applyThermalPreset:L1253, setDynamicLightBudget:L1286, getActiveLightCount:L1313, triggerMuzzleLight:L1322, spawnTracer:L1335, spawnMuzzleSmokePuff:L1375, spawnWorldMuzzleFlash:L1402, spawnShellCasing:L1415, spawnImpactDecal:L1432, spawnBurst:L1461, spawnAcidPool:L1485, spawnFlare:L1506, spawnProximityTrap:L1555, triggerProximityTrap:L1575, checkProximityTraps:L1594, spawnShockwaveRing:L1630, spawnChemCloud:L1653, isPositionInChemCloud:L1690, spawnSpitProjectile:L1707, spawnTacticalSmokeCloud:L1739, spawnThrownGrenade:L1786, updateGrenadeArcPreview:L1889, updateThrownGrenades:L1962, getActiveEnemyGrenadePos:L2120, update:L2142, reset:L2734, clearAll:L2816, dispose:L2823

### `src/engine/PhysicsWorld.ts` (1509 lines)
- **Top:** StaticBoxCollider:L13, PlayerStance:L35, CoverProbeResult:L37, VaultCheckResult:L48, StaticRaycastHit:L56, SmokeCloudSlot:L64, PhysicsWorld:L80
- **Methods:** init:L161, _createRapierWorld:L170, _rebuildGroundCollider:L178, setBounds:L193, getBounds:L201, setGroundHeightFn:L206, getGroundHeight:L210, createPlayerCapsule:L214, setPlayerStanceHeight:L239, getPlayerStanceHeight:L276, setPlayerCapsuleStance:L283, _createRapierBoxCollider:L288, addStaticBox:L301, _insertBoxIntoSpatialGrid:L332, _querySpatialBoxes:L355, addStaticBoxCollider:L393, setStaticBoxDisabled:L398, registerBVHMesh:L414, unregisterBVHMesh:L434, checkVaultBarrier:L456, isCircleBlocked:L538, resolveCircleMovement:L596, syncPlayerBody:L784, step:L797, raycastStatic:L812, raycastStaticDetailed:L874, canStandUp:L949, hasOverheadClearance:L1003, sweepCameraBoom:L1011, hasWaistHighBarrierAhead:L1132, probeCoverState:L1176, hasLineOfSight:L1318, registerSmokeCloud:L1331, updateSmokeClouds:L1365, clearSmokeClouds:L1386, getActiveSmokeClouds:L1403, isSegmentBlockedBySmoke:L1411, reset:L1445, dispose:L1479, _disposeAllBVHTrees:L1501

### `src/engine/RendererManager.ts` (1618 lines)
- **Top:** RendererStats:L29, RendererDiagnostics:L87, SetPresetOptions:L123, RendererManager:L129
- **Methods:** recomputeLightBasis:L298, isStaticShadowCacheActive:L304, syncStaticShadowCacheMode:L309, resolveShadowMapSize:L320, resolveShadowDistance:L354, applyShadowFrustum:L359, probeLiveGpuInfo:L391, init:L518, getActivePreset:L666, isUsingNodeMaterials:L670, isNightMode:L674, getEffectiveBaseSunIntensity:L678, applyLightingRig:L688, setShowcaseShadowMode:L717, setDeployShowcaseBoost:L739, setNightMode:L750, applyFogAndExposure:L769, disposeEnvironmentTextures:L787, getHalfFloatScrubLuts:L808, resolveHdriUrl:L833, loadEnvironmentHDRI:L845, setNightVision:L933, isNightVision:L938, shouldEnablePostFx:L942, disposePostProcessing:L957, syncComposerSize:L995, syncPostProcessingForCamera:L1015, getGpuInfo:L1136, setActiveFarPlane:L1140, setPreset:L1146, markShadowDirty:L1214, isShadowUpdatePending:L1232, setFpsCap:L1243, onResize:L1250, prewarmShaders:L1271, updateSunTarget:L1298, shouldRenderFrame:L1371, setFastRecActive:L1418, syncFastRecMaterials:L1427, render:L1431 ...

### `src/engine/TSLOcclusion.ts` (203 lines)
- **Top:** setEnabled:L12, isCutawayEnabled:L18, updateWallCutawayUniforms:L22, clearTrackedMaterials:L30, dispose:L34, getTrackedCutawayMaterialCount:L40, CutawayMaterialParams:L44, createCutawayStandardMaterial:L65

### `src/engine/WorldStreamer.ts` (146 lines)
- **Top:** StreamedDistrict:L3, WorldStreamer:L27
- **Methods:** registerDistrict:L33, update:L59, setStreamDistances:L105, getActiveDistrictCount:L121, getDistrictCount:L125, isDistrictActive:L129, getDistricts:L136, dispose:L140

### `src/gameplay/AIDirector.ts` (5993 lines)
- **Top:** StoryModuleKey:L40, BranchingEndingId:L42, PickupKind:L44, CombatPowerUpKind:L46, KillMedalTier:L48, SurvivorCalloutKind:L50, PlayerKillInfo:L52, InteractablePrompt:L60, ActiveWaypoint:L67, normalizeSurvivorClipPrefix:L107, sanitizeRadioForSpeech:L117, resolveRadioVoiceRole:L126, resolveChirpStyle:L186, StoryModuleToggles:L224, RadioArchiveEntry:L232, PickupEntity:L238, DirectorStateView:L256, AIDirector:L394
- **Methods:** setThermalPresetCaps:L716, setActorPoolCaps:L728, chapterForArena:L747, isStoryCampaignMode:L753, getChapterData:L757, getCharacterNarrative:L762, createInitialView:L768, setPhysics:L840, syncArenaHelipadCache:L844, countOpenWorldContractTerminals:L856, findNearestHelipad:L866, setCustomWaypoint:L884, clearCustomWaypoint:L894, syncOpenWorldObjectiveView:L898, clearPendingSpawnReservations:L923, reservePendingSpawn:L927, releasePendingSpawn:L940, hasPendingSpawnConflict:L946, isValidOpenWorldSpawn:L965, sampleOpenWorldBubbleSpawn:L1032, setArena:L1089, completeEndingCutscene:L1113, getDirectorState:L1121, clampX:L1157, clampZ:L1161, isSpawnBlocked:L1165, sampleClearJitteredSpawn:L1180, sampleClearRadialSpawn:L1197, pickSafeZombieSpawn:L1221, pickSafeHumanSpawn:L1230, pickConvoyPosition:L1239, scheduleTimeout:L1257, clearAllTimers:L1269, clearPendingTimeouts:L1276, fireMilestoneBanner:L1280, emitRadio:L1284, isPlayerLowAmmo:L1327, topUpPlayerAmmo:L1340, recordPlayerKill:L1361, recordPlayerKillInternal:L1365 ...

### `src/gameplay/CameraController.ts` (1061 lines)
- **Top:** CameraModeId:L9, CameraStance:L10, CameraController:L22
- **Methods:** setFarPlane:L123, getPitchBounds:L156, getTpsHeadOrigin:L193, getAimPivotOrigin:L205, setAdsTargetFov:L238, getZoomSensitivityScale:L248, addLookInput:L258, setTargetAngles:L268, stepLookSmoothing:L278, snapFollowPosition:L303, getCameraToTargetDist:L316, resetTransientState:L323, setShowcaseMode:L358, setExternalCameraMode:L374, setMode:L392, cycleMode:L422, onResize:L428, addRecoil:L434, addShake:L444, setStrideBob:L452, setSlideState:L462, setStanceState:L476, triggerMeleeCameraMotion:L493, triggerStaggerKick:L506, addFovPunch:L518, update:L522, getMovementBasis:L1052

### `src/gameplay/CinematicDirector.ts` (2844 lines)
- **Top:** CinematicKind:L12, CinematicVariant:L14, CinematicState:L22, CinematicSceneContext:L49, CinematicDebugSnapshot:L58, StoryVoiceRole:L100, clamp01:L153, easeInOutCubic:L157, easeOutCubic:L162, easeInQuad:L167, segmentU:L172, sanitizeSpokenLine:L176, normalizeSurvivorClipPrefix:L185, resolveEndingClipId:L195, resolveSurvivorVoiceRole:L202, resolveBeatVoiceRole:L208, getCharacterEntry:L253, getChapterEntry:L260, CinematicDirector:L278
- **Methods:** setSceneContext:L379, setArena:L384, isActive:L388, getState:L392, isChopperUnderCutsceneControl:L396, isHeroUnderCutsceneControl:L400, getStuntActorCount:L404, getDebugSnapshot:L408, getLiveActorSuppressionSphere:L422, fireOnce:L428, addShake:L435, playStinger:L441, playCutsceneWeaponShot:L445, speakBeat:L461, stopVoice:L480, clearVisualState:L484, captureSnapshots:L507, refreshHeroBaselineToLivePlayer:L536, restoreSnapshots:L547, disposeStuntCast:L593, ensureStuntGroupAttached:L649, spawnStuntZombie:L656, spawnStuntHuman:L709, createWeatheredRedBarrelTexture:L763, createIndustrialDeckTexture:L823, createCautionStripeTexture:L873, spawnCutsceneFuelDrum:L909, spawnSkyhookCraneGantry:L929, prepareCutsceneStart:L1031, playChapterIntro:L1062, playGateTransition:L1206, playEndingFlyout:L1319, skip:L1373, cancel:L1400, applyCameraShot:L1416, applyFollowPathCamera:L1458, updateHeroRig:L1495, spinChopperVisuals:L1539, tickChopperAudio:L1547, triggerMidpointSwapIfReady:L1555 ...

### `src/gameplay/FactionMatrix.ts` (445 lines)
- **Top:** Faction:L4, CombatActor:L6, AcousticStimulus:L44, SoundStimulus:L55, SmokeZone:L57, SquadBlackboard:L67, KillFeedEntry:L75, FactionMatrix:L90
- **Methods:** areHostile:L143, registerActor:L148, unregisterActor:L154, getActiveBosses:L162, findNearestHostileOfFaction:L176, registerSmokeZone:L197, isPointInSmokeOrShroud:L227, isPointInHostileChemShroud:L244, segmentIntersectsSmokeOrShroud:L263, emitSound:L288, reportPurgeAlert:L325, reportKill:L345, findLoudestStimulus:L372, update:L400, reset:L427

### `src/gameplay/HumanSquadAI.ts` (3140 lines)
- **Top:** TacticalCoverNode:L12, HumanTacticalRole:L18, HumanAgent:L20, HumanSquadManager:L131
- **Methods:** setMaxActiveCap:L216, getMaxActiveCap:L220, setCrowdShadowCasting:L227, setCoverNodes:L245, spawn:L249, damageAgent:L461, notifySquadManDown:L649, triggerWardenSmokeAndReinforcements:L669, update:L734, stepVerticalGrounding:L1888, isLosBlockedBySmoke:L1915, hashCell:L1935, rebuildSpatialGrid:L1939, applyCrowdSeparation:L1956, findAliveShieldById:L2033, updateSquadCoordinator:L2041, launchFlushGrenade:L2266, triggerBehindCoverReload:L2288, findFlankOrSmokeBypassPoint:L2305, nudgeAllToward:L2424, pickClearPatrolPoint:L2474, pickClearSweepPoint:L2523, isPointNearAcid:L2564, isCircleBlocked:L2577, invalidateNavCache:L2588, updateWatchmanLaser:L2592, findTacticalCover:L2663, runPerception:L2733, fireBurstShot:L2894, faceDirection:L3062, tickMixersOnly:L3073, clearAll:L3083, recycleBeyondDistance:L3102, removeAgentAt:L3118

### `src/gameplay/PlayerController.ts` (5035 lines)
- **Top:** weaponIdToGripFamily:L42, WeaponRuntimeState:L61, DamageMarker:L69, HitMarkerKind:L78, AimAssistLevel:L79, TacticalStateId:L80, PlayerController:L109
- **Methods:** toggleFreeLook:L220, getLocomotionStateId:L444, getOverclockDamageMult:L657, getOverclockMagMult:L661, getOverclockRpmMult:L665, getEffectiveAdsSpeedMult:L669, syncActiveWeaponAdsFov:L673, getEffectiveMagSize:L684, getEffectiveMaxReserve:L690, getGearBuffs:L696, setGearBuffs:L705, upgradeActiveWeaponOverclock:L779, grantPowerUp:L796, refillGrenades:L829, toggleHolster:L844, saveAndCancelReload:L861, startOrResumeReload:L889, isThrowingGrenade:L922, grantArmorPlates:L926, emitCombatKill:L935, resetAimAssistDiag:L945, createWeaponState:L955, setArena:L976, selectWeaponSlot:L983, swapWeapon:L1013, setAimAssist:L1021, setOneTapAdsFire:L1031, setNvgActive:L1042, toggleElenaNvg:L1053, syncFlashlightState:L1066, getFlashlightPose:L1084, resetBowDrawState:L1102, cancelBowDrawForInterrupt:L1122, triggerSlideNow:L1137, playSurvivorAnim:L1167, clearDamageMarkers:L1245, recordDamageMarker:L1262, resetForMatch:L1324, loadSurvivor:L1484, equipWeaponMeshes:L1537 ...

### `src/gameplay/ViewmodelBuilder.ts` (6155 lines)
- **Top:** SurvivorFpsAppearance:L18, FpsWeaponRig:L24, getSurvivorFpsAppearance:L88, smootherstep01:L131, updateFpsBowStringMesh:L139, makeChamferedBox:L235, makeRoundedBox:L373, makeLathePart:L434, xf:L445, xfQuat:L490, mergeAndDispose:L525, mergeTaggedHands:L536, paintHandRoles:L606, createStarFlashTexture:L665, createHoloReticleTexture:L725, createMicroRedDotTexture:L772, createSniperMilDotTexture:L805, createGunmetalPBRMaps:L866, createDesktopHandZoneMaps:L1022, createFabricPBRMaps:L1157, disposeMapSet:L1290, disposeViewmodelProceduralTextures:L1303, applyFppHandPreset:L1511, applyFppAnglesDirect:L1524, applyBlendedFppHandPresets:L1532, extendSleeveGeometry:L1559, makeRoundedOpticHood:L1783, makeArchedReflexHood:L1837, resolveHeroHandScale:L2016, getNormalizedFppAlbedo:L2030, findBoneBySuffix:L2117, createFppHandsController:L2127, buildDetailedFpsViewmodel:L2732

### `src/gameplay/ZombieAI.ts` (2533 lines)
- **Top:** ZombieAgent:L13, ZombieManager:L109
- **Methods:** setMaxActiveCap:L194, getMaxActiveCap:L198, setCrowdShadowCasting:L205, setFlashlightState:L223, freePoolSlotsForSummon:L237, recycleBeyondDistance:L264, spawn:L280, damageAgent:L489, igniteSpecimen0DorsalSpines:L672, update:L695, stepVerticalGrounding:L1759, hashCell:L1783, rebuildSpatialGrid:L1787, applyCrowdSeparation:L1804, nudgeAllToward:L1886, pickInitialRoamPoint:L1935, pickClearRoamPoint:L1994, isCircleBlocked:L2088, invalidateNavCache:L2099, beginTelegraphedMelee:L2103, computeMeleeDamage:L2126, resolveMeleeStrikeApex:L2145, triggerBruteSlamShockwave:L2227, launchSpitProjectile:L2252, rallyNearbyPack:L2268, triggerSpecimen0Shockwave:L2288, isStalkerInFlashlightCone:L2314, runPerception:L2328, facePoint:L2486, faceDirection:L2492, tickMixersOnly:L2503, clearAll:L2514, removeAgentAt:L2521

### `src/input/TouchControls.ts` (1692 lines)
- **Top:** TouchVisibilityMode:L1, TouchInputSnapshot:L3, TouchControls:L53
- **Methods:** ensureOrdnanceButtons:L295, setHipSensitivity:L365, setAdsSensitivity:L369, setEditingMode:L373, isGameplayTouchBlocked:L381, setCameraMode:L385, setVisibilityMode:L395, setPointerLocked:L401, syncVisibility:L412, cancelAds:L449, cancelAutoSprint:L457, setLightLabel:L470, setAdsBlend:L483, setSlideHint:L491, applySlideHintVisual:L502, syncOrdnanceBadges:L519, syncBadges:L549, resetAllTouches:L607, poll:L660, accelerateDelta:L824, getStickRestCenter:L832, positionSprintLock:L856, hideSprintLockVisual:L870, bindEvents:L874, bindGrenadeHoldButton:L1346, requestMobileFullscreen:L1477, enterFullscreen:L1482, toggleFullscreen:L1498, bindTouchOnlyButton:L1510, bindTapButton:L1529, positionStick:L1599, resetMoveStickVisual:L1649, resetAimStickVisual:L1682

### `src/input/UnifiedInput.ts` (1136 lines)
- **Top:** InputDeviceKind:L4, UnifiedInputState:L6, InputState:L65, UnifiedInput:L80
- **Methods:** setSensitivity:L212, setAdsSensitivity:L222, setExternalAdsState:L229, setInteractPromptActive:L237, isInteractPromptActive:L241, triggerInteract:L249, setCrouch:L254, clearCrouch:L260, setHudEditing:L266, resetTransientStates:L273, setOnPointerUnlock:L317, requestPointerLockSafe:L321, exitPointerLock:L347, bindEvents:L354, detectGamepadVendor:L467, applyRadialStickCurve:L484, triggerRumble:L500, isPadButtonPressed:L519, isPadButtonEdge:L524, poll:L531, getPromptLabels:L1049

### `src/ui/CustomHudEditor.ts` (658 lines)
- **Top:** HudPresetId:L1, HudElementLayout:L3, CustomHudConfig:L16, clamp:L108, clonePreset:L112, CustomHudEditor:L135
- **Methods:** isPortraitGuardActive:L207, setToolbarDockBottom:L211, open:L216, close:L227, applyPreset:L240, resetToDefault:L253, getConfig:L257, selectElement:L261, clearSelectionHighlight:L278, syncSlidersForEntry:L282, syncPresetHighlight:L294, applyAllLayouts:L300, getPortraitVisualFallback:L314, applyElementLayout:L345, bindToolbarEvents:L390, bindDragEvents:L438, loadFromStorage:L610, saveToStorage:L651

### `src/ui/HUD.ts` (4148 lines)
- **Top:** AimAssistLevel:L40, GameModeMeta:L42, GAME_MODES:L72, HitMarkerKind:L87, DamageMarkerKind:L89, DamageRadarMarker:L91, WaypointKind:L100, WorldWaypointData:L102, CommsLogEntry:L112, CinematicOverlayState:L118, InteractPromptState:L138, CombatHUDUpdateOptions:L143, HUDCallbacks:L162, escapeHtml:L307, GameHUD:L315
- **Methods:** setCameraModeUI:L964, openHudEditor:L975, closeHudEditor:L979, isHudEditorOpen:L983, normalizeCardMode:L987, resolveEffectiveMode:L992, initStartGateParallax:L996, teardownStartGateParallax:L1026, bindStaticButtons:L1039, buildSurvivorCards:L1298, refreshSurvivorUnlockUI:L1323, updateDeployLockUI:L1346, setSelectedSurvivor:L1354, renderDossier:L1363, buildArenaCards:L1400, setArenaTooltip:L1434, setSelectedArena:L1452, buildModeCards:L1466, setModeTooltip:L1494, setSelectedMode:L1501, createGearBuffButton:L1511, buildGearBuffCards:L1543, toggleGearBuff:L1566, setGearBuffsUI:L1579, getGearBuffs:L1607, setStoryOptionsExpanded:L1616, updateStoryOptionsCount:L1627, buildStoryModuleToggles:L1637, setModuleTooltip:L1669, updateDeployNavHighlight:L1675, handleStartGateInput:L1695, handleCinematicInput:L1706, isCinematicActive:L1719, isOpeningVideoActive:L1723, stopOpeningVideo:L1727, tryPlayOpeningVideo:L1768, updateCinematic:L1880, showZoneBanner:L2056, hideZoneBanner:L2085, showMilestoneBanner:L2100 ...

### `src/ui/Minimap.ts` (1641 lines)
- **Top:** MinimapSmokeCloudLike:L6, MinimapOverlayOptions:L15, buildRgbaLut:L57, sampleRgbaLut:L64, CircularMinimap:L93
- **Methods:** rebuild:L139, worldToPxX:L166, worldToPxY:L170, worldToFullX:L174, worldToFullY:L178, drawLegacyRect:L182, drawFeature:L228, bakeStaticMap:L326, drawFullRect:L410, drawFullFeature:L457, bakeFullWorldMap:L571, render:L696, renderFullWorldMap:L1253, drawFullMapLzMarker:L1583, fullMapCanvasToWorld:L1624

### `src/ui/PoseLab.ts` (563 lines)
- **Top:** PoseLabPoseId:L5, PoseLabAngleId:L28, PoseLabCallbacks:L92, PoseLab:L102
- **Methods:** bindUI:L148, open:L250, close:L267, resolveTargetY:L277, resolveTargetZ:L293, setPose:L303, setAngle:L315, setProgressOverride:L327, syncHero:L331, syncHighlights:L336, updateShowcaseCamera:L343, updatePoseAndCamera:L383

### `src/world/ArenaMaterials.ts` (541 lines)
- **Top:** ArenaPBRMaterialParams:L22, updateArenaWetnessUniforms:L65, setArenaQualityUniforms:L80, clearTrackedArenaMaterials:L108, getTrackedPhysicalMaterialCount:L115, getMobilePuddleNoiseTexture:L193, createArenaPBRMaterial:L275

### `src/world/ArenaRegistry.ts` (101 lines)
- **Top:** getArenaMeta:L57, getArenaForChapter:L64, buildArena:L73

### `src/world/ArenaTypes.ts` (397 lines)
- **Top:** ArenaId:L4, GameModeId:L6, ArenaBounds:L15, ArenaZone:L29, ArenaTerminal:L40, ArenaTransitGate:L50, ArenaCinematicPoints:L61, DestructibleProp:L69, ShootableLight:L87, CoverNode:L96, ArenaMeta:L105, MinimapRect:L121, MinimapFeature:L130, NavOffMeshLink:L167, ArenaChopper:L176, OpenWorldPOI:L185, ArenaData:L199, ActiveGameModeId:L246, GameModeIdentity:L248

### `src/world/OpenWorldBuilder.ts` (2962 lines)
- **Top:** ensureUV1:L49, mergeAndDispose:L57, makePositionedBox:L107, makeWorldTiledRoadQuad:L124, makePositionedCylinder:L144, createPropContactAOTexture:L169, makePlanarFacadeWalls:L212, makeSlopedRampX:L257, makeSlopedRampZ:L290, buildNewMeridianOpenWorld:L331

### `src/world/PropGeometry.ts` (3785 lines)
- **Top:** mergePropParts:L27, paintVertexColor:L101, applyTriplanarUVs:L119, xformPart:L160, makeBox:L192, makeCyl:L207, makeChamferedBox:L227, makeTube:L271, makeFlatHoloRing:L288, buildRibbedSteelDrumGeometry:L328, buildFramedMilitaryCrateGeometry:L408, buildJerseyBarrierGeometry:L523, buildArmoredHumveeGeometry:L612, buildHospitalGurneyGeometry:L848, buildBioCanisterGeometry:L1030, createPickupSurfaceTexture:L1145, buildSupplyCachePickupGeometry:L1221, buildAmmoCanPickupGeometry:L1313, buildMedkitPickupGeometry:L1397, buildBioDrivePickupGeometry:L1470, buildRadioLogPickupGeometry:L1572, buildEncryptedIntelPackGeometry:L1668, buildColdVaultSafeGeometry:L1740, buildVaccineVialCryoPickupGeometry:L1799, buildWreckedAmbulanceGeometry:L1875, buildIndustrialTurbineParts:L1940, buildChemicalVatParts:L1980, createOrganicPuddleTexture:L2027, createPuddleRippleNormalTexture:L2122, createVehicleMetalNormalTexture:L2198, createClinicalCrtTexture:L2253, DetailedUH60Options:L2329, createRotorBlurDiscTexture:L2346, paintCleanUH60HullTexture:L2401, setChopperCabinLightBudget:L2508, buildDetailedUH60Helicopter:L2519 ...

### `src/world/Sector7Builder.ts` (3143 lines)
- **Top:** Sector7Data:L44, Sector7ArenaData:L45, ensureUV1:L59, mergeAndDispose:L71, makePositionedBox:L118, makePositionedCylinder:L134, makeDiagonalStrut:L158, makeSlopedRampX:L187, makeSlopedRampZ:L223, createIsotropicBillboardGeometry:L260, createSmokePuffTexture:L269, createRailcarTexture:L285, createBlackHawkTexture:L330, createHazardStripeTexture:L368, createQuarantineSignTexture:L393, buildSector7Arena:L428

### `src/world/Sektor9FactoryBuilder.ts` (3469 lines)
- **Top:** ensureUV1:L56, mergeAndDispose:L67, makePositionedBox:L114, makePositionedCylinder:L130, makeDiagonalStrut:L154, makeHazardCurbStrip:L183, makeSlopedRampX:L210, createIsotropicBillboardGeometry:L242, createGratedCatwalkTexture:L251, createContainerTexture:L297, createSektor9SignTexture:L337, createHazardStripeTexture:L365, createFactoryChopperTexture:L390, createSteamSmokeTexture:L428, createStormHelipadTextures:L452, createSkylineWindowTexture:L604, buildSektor9FactoryArena:L681

### `src/world/SkyDome.ts` (1330 lines)
- **Top:** createWebGLSkyMaterial:L47, tslSkyHash:L205, tslSkyNoise:L211, tslIgn:L222, createTSLSkyMaterial:L226, createHorizonAlphaFadeTexture:L405, QuarantineAtmosphere:L441, createVolumetricBeamMaterial:L1251, createRadialGlowTexture:L1315
- **Methods:** setUseNodeMaterials:L874, setBaseSunIntensity:L886, setRainEnabled:L890, isRainActive:L895, mountSkylineModels:L903, _layoutImportedSkyline:L999, _updateHorizonMatteScale:L1025, setWorldRadius:L1042, getImportedSkylineMeshes:L1077, setSkylineVisible:L1085, setNightMode:L1107, update:L1129, dispose:L1211

### `src/world/Ward5HospitalBuilder.ts` (3884 lines)
- **Top:** makeSlantedSunbeamPart:L58, ensureUV1:L81, mergeAndDispose:L92, makePositionedBox:L139, makeClinicalWallBox:L160, makePositionedCylinder:L188, makeSlopedRampX:L213, makeSlopedRampZ:L249, createIsotropicBillboardGeometry:L281, createClinicalWallTexture:L290, createWard5SignTexture:L422, createHazardStripeTexture:L450, createMedevacChopperTexture:L475, createCryoMistTexture:L521, buildWard5HospitalArena:L546
