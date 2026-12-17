import * as THREE from 'three';

// Module-level zero-allocation scratch math objects (never allocate inside requestAnimationFrame)
const _rootW = new THREE.Vector3();
const _midW = new THREE.Vector3();
const _endW = new THREE.Vector3();
const _targetW = new THREE.Vector3();
const _poleW = new THREE.Vector3();
const _toTarget = new THREE.Vector3();
const _toPole = new THREE.Vector3();
const _curDir1 = new THREE.Vector3();
const _curDir2 = new THREE.Vector3();
const _desMidW = new THREE.Vector3();
const _desDir1 = new THREE.Vector3();
const _desDir2 = new THREE.Vector3();
const _planeN = new THREE.Vector3();
const _bendDir = new THREE.Vector3();
const _parentQuatW = new THREE.Quaternion();
const _curWorldQ = new THREE.Quaternion();
const _deltaW = new THREE.Quaternion();
const _targetWorldQ = new THREE.Quaternion();
const _targetLocalQ = new THREE.Quaternion();
const _savedRootQ = new THREE.Quaternion();
const _savedMidQ = new THREE.Quaternion();
const _footPosL = new THREE.Vector3();
const _footPosR = new THREE.Vector3();
const _poleFootL = new THREE.Vector3();
const _poleFootR = new THREE.Vector3();
const _hipPosW = new THREE.Vector3();
const _fwdW = new THREE.Vector3();
const _rightW = new THREE.Vector3();
const _groundN = new THREE.Vector3();
const _upW = new THREE.Vector3(0, 1, 0);
const _slopeQ = new THREE.Quaternion();
const _footWorldQ = new THREE.Quaternion();
const _footParentQ = new THREE.Quaternion();
const _footLocalQ = new THREE.Quaternion();
const _savedFootQ = new THREE.Quaternion();

export interface FootIKOutput {
  pelvisOffsetY: number;
  leftGroundY: number;
  rightGroundY: number;
}

/**
 * Zero-allocation analytical 2-bone IK solver (Law of Cosines + Pole Plane) for Three.js Bones.
 * Works cleanly on Mixamo/Meshy skeletons regardless of bind-pose local bone axes because it computes
 * exact world-space delta rotations from the live bone segment vectors (root->mid, mid->end) and
 * converts back into parent-local space via parent world quaternion inverse.
 *
 * Enforces soft reach clamping (`0.994 * (len1 + len2)`) to prevent 180° knee/elbow pop singularities.
 */
export function solveTwoBoneIK(
  rootBone: THREE.Bone,
  midBone: THREE.Bone,
  endBone: THREE.Bone,
  targetWorldPos: THREE.Vector3,
  poleWorldPos: THREE.Vector3,
  weight: number,
  preBendZRad = 0,
  preBendXRad = 0
): boolean {
  if (weight <= 0.001) return false;
  const clampedW = weight >= 0.999 ? 1.0 : weight;

  // Save incoming animated pose for smooth weighted slerp
  _savedRootQ.copy(rootBone.quaternion);
  _savedMidQ.copy(midBone.quaternion);

  // Seed small anatomical pre-bend if joint is nearly colinear (prevents 180° T-pose lock, LL #52)
  if (preBendZRad !== 0 || preBendXRad !== 0) {
    rootBone.updateMatrixWorld(true);
    _rootW.setFromMatrixPosition(rootBone.matrixWorld);
    _midW.setFromMatrixPosition(midBone.matrixWorld);
    _endW.setFromMatrixPosition(endBone.matrixWorld);
    _curDir1.subVectors(_midW, _rootW);
    _curDir2.subVectors(_endW, _midW);
    const l1 = _curDir1.length();
    const l2 = _curDir2.length();
    if (l1 > 1e-4 && l2 > 1e-4) {
      const cosA = _curDir1.dot(_curDir2) / (l1 * l2);
      if (cosA > 0.975) {
        // Nearly straight: apply gentle anatomical hinge seed before measuring
        if (preBendZRad !== 0) {
          _deltaW.setFromAxisAngle(_upW.set(0, 0, 1), preBendZRad);
          midBone.quaternion.multiply(_deltaW);
        }
        if (preBendXRad !== 0) {
          _deltaW.setFromAxisAngle(_upW.set(1, 0, 0), preBendXRad);
          midBone.quaternion.multiply(_deltaW);
        }
        _upW.set(0, 1, 0);
      }
    }
  }

  // Ensure world matrices of the chain are current
  if (rootBone.parent) {
    rootBone.parent.updateMatrixWorld(false);
  }
  rootBone.updateMatrixWorld(true);

  _rootW.setFromMatrixPosition(rootBone.matrixWorld);
  _midW.setFromMatrixPosition(midBone.matrixWorld);
  _endW.setFromMatrixPosition(endBone.matrixWorld);

  const len1 = _rootW.distanceTo(_midW);
  const len2 = _midW.distanceTo(_endW);
  if (len1 < 1e-4 || len2 < 1e-4) return false;

  _targetW.copy(targetWorldPos);
  _poleW.copy(poleWorldPos);

  _toTarget.subVectors(_targetW, _rootW);
  let dist = _toTarget.length();
  if (dist < 1e-4) return false;

  // Soft reach clamp prevents sudden knee/elbow snapping at full extension
  const minDist = Math.abs(len1 - len2) + 0.015;
  const maxDist = (len1 + len2) * 0.994;
  if (dist > maxDist) {
    dist = maxDist;
    _toTarget.normalize().multiplyScalar(dist);
    _targetW.copy(_rootW).add(_toTarget);
  } else if (dist < minDist) {
    dist = minDist;
    _toTarget.normalize().multiplyScalar(dist);
    _targetW.copy(_rootW).add(_toTarget);
  }

  _desDir1.copy(_toTarget).divideScalar(dist); // unit vector root -> target

  // Build pole bend direction perpendicular to root -> target chord
  _toPole.subVectors(_poleW, _rootW);
  const poleProj = _toPole.dot(_desDir1);
  _bendDir.copy(_toPole).addScaledVector(_desDir1, -poleProj);
  if (_bendDir.lengthSq() < 1e-6) {
    // Fallback bend direction using current mid-joint offset
    _bendDir.subVectors(_midW, _rootW);
    const curProj = _bendDir.dot(_desDir1);
    _bendDir.addScaledVector(_desDir1, -curProj);
    if (_bendDir.lengthSq() < 1e-6) {
      // Final orthogonal fallback
      _planeN.set(0, 1, 0);
      if (Math.abs(_desDir1.y) > 0.9) _planeN.set(1, 0, 0);
      _bendDir.crossVectors(_desDir1, _planeN);
    }
  }
  _bendDir.normalize();

  // Law of Cosines for shoulder/hip angle alpha
  const cosAlpha = THREE.MathUtils.clamp(
    (len1 * len1 + dist * dist - len2 * len2) / (2 * len1 * dist),
    -1,
    1
  );
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  // Desired mid-joint world position & desired upper-segment direction
  _desMidW
    .copy(_rootW)
    .addScaledVector(_desDir1, len1 * cosAlpha)
    .addScaledVector(_bendDir, len1 * sinAlpha);

  _desDir1.subVectors(_desMidW, _rootW).normalize();
  _curDir1.subVectors(_midW, _rootW).normalize();

  // 1. Rotate rootBone in world space so curDir1 -> desDir1
  _deltaW.setFromUnitVectors(_curDir1, _desDir1);
  rootBone.getWorldQuaternion(_curWorldQ);
  _targetWorldQ.copy(_deltaW).multiply(_curWorldQ);

  // Align the twist plane around _desDir1 so the elbow/knee hinge faces the pole cleanly
  if (rootBone.parent) {
    rootBone.parent.getWorldQuaternion(_parentQuatW);
  } else {
    _parentQuatW.identity();
  }
  _targetLocalQ.copy(_parentQuatW).invert().multiply(_targetWorldQ);
  rootBone.quaternion.copy(_targetLocalQ);
  rootBone.updateMatrixWorld(true);

  // Re-evaluate mid & end world positions after root rotation
  _midW.setFromMatrixPosition(midBone.matrixWorld);
  _endW.setFromMatrixPosition(endBone.matrixWorld);

  // 2. Twist rootBone around _desDir1 so the limb plane aligns with _bendDir (fixes elbow/knee pole orientation)
  _curDir2.subVectors(_endW, _midW).normalize();
  _planeN.copy(_curDir2).addScaledVector(_desDir1, -_curDir2.dot(_desDir1));
  if (_planeN.lengthSq() > 1e-5) {
    _planeN.normalize();
    // Desired plane vector for lower segment relative to upper segment points toward (_targetW - _desMidW) projected perp to _desDir1
    _desDir2.subVectors(_targetW, _midW).normalize();
    _toPole.copy(_desDir2).addScaledVector(_desDir1, -_desDir2.dot(_desDir1));
    if (_toPole.lengthSq() > 1e-5) {
      _toPole.normalize();
      const cosTwist = THREE.MathUtils.clamp(_planeN.dot(_toPole), -1, 1);
      const crossY = _curDir1.crossVectors(_planeN, _toPole).dot(_desDir1);
      const twistAngle = Math.atan2(crossY, cosTwist);
      if (Math.abs(twistAngle) > 1e-4 && Math.abs(twistAngle) < 2.95) {
        _deltaW.setFromAxisAngle(_desDir1, twistAngle);
        rootBone.getWorldQuaternion(_curWorldQ);
        _targetWorldQ.copy(_deltaW).multiply(_curWorldQ);
        _targetLocalQ.copy(_parentQuatW).invert().multiply(_targetWorldQ);
        rootBone.quaternion.copy(_targetLocalQ);
        rootBone.updateMatrixWorld(true);
      }
    }
  }

  // 3. Rotate midBone in world space so (mid->end) points straight to targetWorldPos
  _midW.setFromMatrixPosition(midBone.matrixWorld);
  _endW.setFromMatrixPosition(endBone.matrixWorld);
  _curDir2.subVectors(_endW, _midW).normalize();
  _desDir2.subVectors(_targetW, _midW).normalize();

  _deltaW.setFromUnitVectors(_curDir2, _desDir2);
  midBone.getWorldQuaternion(_curWorldQ);
  _targetWorldQ.copy(_deltaW).multiply(_curWorldQ);
  rootBone.getWorldQuaternion(_parentQuatW);
  _targetLocalQ.copy(_parentQuatW).invert().multiply(_targetWorldQ);
  midBone.quaternion.copy(_targetLocalQ);

  // Blend smoothly with incoming animation if weight < 1
  if (clampedW < 1.0) {
    rootBone.quaternion.slerpQuaternions(_savedRootQ, rootBone.quaternion, clampedW);
    midBone.quaternion.slerpQuaternions(_savedMidQ, midBone.quaternion, clampedW);
  }
  rootBone.updateMatrixWorld(true);
  return true;
}

/**
 * O(1) Ground-Contact & Slope Foot IK for ramps (e.g. Sektor-9 17.2° ramps), curbs, and crouched stances.
 * Samples `getGroundHeight(x, z)` and central-difference ground normal under both boots, drops Hips Y so
 * the downhill boot reaches the slope cleanly without over-extension, solves both legs via TwoBoneIK, and
 * tilts planted boots to match the terrain slope normal. Zero heap allocations per frame.
 */
export function solveGroundFootIK(
  root: THREE.Object3D,
  hipsBone: THREE.Bone,
  leftUpLeg: THREE.Bone,
  leftLeg: THREE.Bone,
  leftFoot: THREE.Bone,
  rightUpLeg: THREE.Bone,
  rightLeg: THREE.Bone,
  rightFoot: THREE.Bone,
  getGroundHeight: (x: number, z: number) => number,
  ankleRestHeightY: number,
  leftPlantWeight: number,
  rightPlantWeight: number,
  overallWeight: number,
  out: FootIKOutput
): void {
  out.pelvisOffsetY = 0;
  if (overallWeight <= 0.01) return;

  root.updateMatrixWorld(true);
  _footPosL.setFromMatrixPosition(leftFoot.matrixWorld);
  _footPosR.setFromMatrixPosition(rightFoot.matrixWorld);
  _hipPosW.setFromMatrixPosition(hipsBone.matrixWorld);

  const rootGroundY = getGroundHeight(root.position.x, root.position.z);
  const groundL = getGroundHeight(_footPosL.x, _footPosL.z);
  const groundR = getGroundHeight(_footPosR.x, _footPosR.z);
  out.leftGroundY = groundL;
  out.rightGroundY = groundR;

  // Compute signed vertical ground deltas relative to the character's root ground plane
  const rawDeltaL = THREE.MathUtils.clamp(groundL - rootGroundY, -0.36, 0.36);
  const rawDeltaR = THREE.MathUtils.clamp(groundR - rootGroundY, -0.36, 0.36);

  // Also detect subterranean boot sink (e.g., Mixamo CrouchIdle dropping L_Foot 4cm below floor)
  const minAllowedAnkleL = groundL + ankleRestHeightY;
  const minAllowedAnkleR = groundR + ankleRestHeightY;
  const sinkFixL = Math.max(0, minAllowedAnkleL - _footPosL.y);
  const sinkFixR = Math.max(0, minAllowedAnkleR - _footPosR.y);

  // Pelvis drops to follow the lowest planted foot on slopes so downhill knee never locks straight
  const lowestDelta = Math.min(rawDeltaL, rawDeltaR);
  const pelvisDropWorld = THREE.MathUtils.clamp(lowestDelta, -0.26, 0.05) * overallWeight;
  out.pelvisOffsetY = pelvisDropWorld;

  if (Math.abs(pelvisDropWorld) > 0.002) {
    let scaleY = Math.max(0.25, root.scale.y);
    if (hipsBone.parent) {
      hipsBone.parent.updateWorldMatrix(true, false);
      const e = hipsBone.parent.matrixWorld.elements;
      const parentScaleY = Math.hypot(e[4], e[5], e[6]);
      if (parentScaleY > 0.2) scaleY = parentScaleY;
    }
    hipsBone.position.y += pelvisDropWorld / scaleY;
    hipsBone.updateMatrixWorld(true);
    // Re-read post-pelvis-drop animated foot positions
    _footPosL.setFromMatrixPosition(leftFoot.matrixWorld);
    _footPosR.setFromMatrixPosition(rightFoot.matrixWorld);
  }

  // Forward & right vectors of actor root for natural knee poles (Three.js +Z fwd, +Y up => RIGHT is -X!)
  const yaw = root.rotation.y;
  _fwdW.set(Math.sin(yaw), 0, Math.cos(yaw));
  _rightW.set(-Math.cos(yaw), 0, Math.sin(yaw));

  // Target ankle heights: on slopes/steps adapt cleanly to groundL/R; on flat floors ONLY prevent subterranean
  // sink (sinkFix > 0.004) so crouched ball-of-foot raised trailing heels stay crisp & natural!
  const animLiftL = Math.max(0, _footPosL.y - (rootGroundY + pelvisDropWorld + ankleRestHeightY));
  const animLiftR = Math.max(0, _footPosR.y - (rootGroundY + pelvisDropWorld + ankleRestHeightY));

  const onSlopeL = Math.abs(rawDeltaL) > 0.015;
  const onSlopeR = Math.abs(rawDeltaR) > 0.015;

  const targetYL = onSlopeL
    ? Math.max(minAllowedAnkleL, groundL + ankleRestHeightY + animLiftL * (1 - leftPlantWeight * 0.85))
    : minAllowedAnkleL;
  const targetYR = onSlopeR
    ? Math.max(minAllowedAnkleR, groundR + ankleRestHeightY + animLiftR * (1 - rightPlantWeight * 0.85))
    : minAllowedAnkleR;

  // Invoke leg IK ONLY when sinking below floor OR adapting to a real slope/step (never flatten raised crouch heels!)
  const needL = sinkFixL > 0.004 || (onSlopeL && Math.abs(targetYL - _footPosL.y) > 0.004);
  const needR = sinkFixR > 0.004 || (onSlopeR && Math.abs(targetYR - _footPosR.y) > 0.004);

  if (needL) {
    const wL = overallWeight * THREE.MathUtils.clamp(0.45 + leftPlantWeight * 0.55, 0, 1);
    _targetW.set(_footPosL.x, targetYL, _footPosL.z);
    _poleFootL
      .setFromMatrixPosition(leftLeg.matrixWorld)
      .addScaledVector(_fwdW, 0.55)
      .addScaledVector(_rightW, -0.08);
    solveTwoBoneIK(leftUpLeg, leftLeg, leftFoot, _targetW, _poleFootL, wL, 0, -0.18);
    alignFootToSlopeNormal(leftFoot, _footPosL.x, _footPosL.z, getGroundHeight, leftPlantWeight * overallWeight);
  }

  if (needR) {
    const wR = overallWeight * THREE.MathUtils.clamp(0.45 + rightPlantWeight * 0.55, 0, 1);
    _targetW.set(_footPosR.x, targetYR, _footPosR.z);
    _poleFootR
      .setFromMatrixPosition(rightLeg.matrixWorld)
      .addScaledVector(_fwdW, 0.55)
      .addScaledVector(_rightW, 0.08);
    solveTwoBoneIK(rightUpLeg, rightLeg, rightFoot, _targetW, _poleFootR, wR, 0, -0.18);
    alignFootToSlopeNormal(rightFoot, _footPosR.x, _footPosR.z, getGroundHeight, rightPlantWeight * overallWeight);
  }
}

/**
 * Tilts a planted boot bone gently to match the terrain surface normal computed via O(1) central differences.
 */
function alignFootToSlopeNormal(
  footBone: THREE.Bone,
  x: number,
  z: number,
  getGroundHeight: (gx: number, gz: number) => number,
  weight: number
): void {
  if (weight <= 0.05) return;
  const eps = 0.14;
  const hL = getGroundHeight(x - eps, z);
  const hR = getGroundHeight(x + eps, z);
  const hB = getGroundHeight(x, z - eps);
  const hF = getGroundHeight(x, z + eps);

  const dx = (hR - hL) / (2 * eps);
  const dz = (hF - hB) / (2 * eps);
  // Skip flat floors cleanly
  if (dx * dx + dz * dz < 0.0012) return;

  // Clamp slope tilt to realistic ankle flexibility (<= 24 deg)
  const clampedDx = THREE.MathUtils.clamp(dx, -0.44, 0.44);
  const clampedDz = THREE.MathUtils.clamp(dz, -0.44, 0.44);
  _groundN.set(-clampedDx, 1, -clampedDz).normalize();

  _slopeQ.setFromUnitVectors(_upW, _groundN);
  _savedFootQ.copy(footBone.quaternion);
  footBone.getWorldQuaternion(_footWorldQ);
  _targetWorldQ.copy(_slopeQ).multiply(_footWorldQ);
  if (footBone.parent) {
    footBone.parent.getWorldQuaternion(_footParentQ);
    _footLocalQ.copy(_footParentQ).invert().multiply(_targetWorldQ);
  } else {
    _footLocalQ.copy(_targetWorldQ);
  }
  footBone.quaternion.slerpQuaternions(_savedFootQ, _footLocalQ, THREE.MathUtils.clamp(weight, 0, 1));
  footBone.updateMatrixWorld(false);
}
