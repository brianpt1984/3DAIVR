import type { Vec3 } from './forceGraph';

export interface QuatLike {
  x: number;
  y: number;
  z: number;
  w: number;
}

export interface PinchSnapshot {
  isPinching: boolean;
  distance: number;
  midpoint: Vec3;
}

export const PINCH_START_THRESHOLD_M = 0.024;
export const PINCH_END_THRESHOLD_M = 0.038;

/**
 * Evaluates thumb-tip to index-finger-tip distance with hysteresis to prevent grab flicker.
 */
export function evaluatePinchState(
  thumbTip: Vec3,
  indexTip: Vec3,
  wasPinching: boolean,
): PinchSnapshot {
  const dx = indexTip.x - thumbTip.x;
  const dy = indexTip.y - thumbTip.y;
  const dz = indexTip.z - thumbTip.z;
  const distance = Math.hypot(dx, dy, dz);

  const isPinching = wasPinching
    ? distance < PINCH_END_THRESHOLD_M
    : distance <= PINCH_START_THRESHOLD_M;

  return {
    isPinching,
    distance,
    midpoint: {
      x: (thumbTip.x + indexTip.x) * 0.5,
      y: (thumbTip.y + indexTip.y) * 0.5,
      z: (thumbTip.z + indexTip.z) * 0.5,
    },
  };
}

/**
 * Clamps a user-moved memory node outside the Central AI Core exclusion sphere
 * and above the observatory floor pedestal so it remains comfortable and unclipped.
 */
export function clampSpatialNodePosition(
  pos: Vec3,
  minCoreRadius: number = 2.15,
  maxRadius: number = 6.2,
  minY: number = -0.75,
  maxY: number = 3.2,
): Vec3 {
  let x = pos.x;
  const y = Math.max(minY, Math.min(maxY, pos.y));
  let z = pos.z;

  const r = Math.hypot(x, y, z);
  if (r < minCoreRadius) {
    const requiredHoriz = Math.sqrt(Math.max(0.01, minCoreRadius * minCoreRadius - y * y));
    const horiz = Math.hypot(x, z);
    if (horiz < 0.0001) {
      x = requiredHoriz;
      z = 0;
    } else {
      const hScale = requiredHoriz / horiz;
      x *= hScale;
      z *= hScale;
    }
  } else if (r > maxRadius) {
    const scale = maxRadius / r;
    x *= scale;
    z *= scale;
  }
  return { x, y, z };
}

/**
 * Computes quaternion product a * b.
 */
export function multiplyQuat(a: QuatLike, b: QuatLike): QuatLike {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

/**
 * Computes conjugate (inverse for unit quaternions).
 */
export function conjugateQuat(q: QuatLike): QuatLike {
  return { x: -q.x, y: -q.y, z: -q.z, w: q.w };
}

/**
 * Rotates a 3D vector by a unit quaternion.
 */
export function rotateVecByQuat(v: Vec3, q: QuatLike): Vec3 {
  const ux = q.x;
  const uy = q.y;
  const uz = q.z;
  const s = q.w;

  const dotUV = ux * v.x + uy * v.y + uz * v.z;
  const dotUU = ux * ux + uy * uy + uz * uz;
  const cx = uy * v.z - uz * v.y;
  const cy = uz * v.x - ux * v.z;
  const cz = ux * v.y - uy * v.x;

  return {
    x: 2 * dotUV * ux + (s * s - dotUU) * v.x + 2 * s * cx,
    y: 2 * dotUV * uy + (s * s - dotUU) * v.y + 2 * s * cy,
    z: 2 * dotUV * uz + (s * s - dotUU) * v.z + 2 * s * cz,
  };
}

export interface NodeGrabAnchor {
  initialHandPos: Vec3;
  initialHandQuatInv: QuatLike;
  initialNodeOffset: Vec3; // nodePos - handPos in world space at grab start
  initialNodeQuat: QuatLike;
}

/**
 * Captures the grab anchor when a pinch begins on a constellation node.
 */
export function createNodeGrabAnchor(
  nodePos: Vec3,
  nodeQuat: QuatLike,
  handPos: Vec3,
  handQuat: QuatLike,
): NodeGrabAnchor {
  return {
    initialHandPos: { ...handPos },
    initialHandQuatInv: conjugateQuat(handQuat),
    initialNodeOffset: {
      x: nodePos.x - handPos.x,
      y: nodePos.y - handPos.y,
      z: nodePos.z - handPos.z,
    },
    initialNodeQuat: { ...nodeQuat },
  };
}

/**
 * Computes the updated world position and orientation of a pinched memory node
 * as the hand translates and rotates in 6DoF XR space.
 */
export function computeGrabbedNodeTransform(
  anchor: NodeGrabAnchor,
  currentHandPos: Vec3,
  currentHandQuat: QuatLike,
): { position: Vec3; quaternion: QuatLike } {
  const deltaQuat = multiplyQuat(currentHandQuat, anchor.initialHandQuatInv);
  const rotatedOffset = rotateVecByQuat(anchor.initialNodeOffset, deltaQuat);

  const rawPos: Vec3 = {
    x: currentHandPos.x + rotatedOffset.x,
    y: currentHandPos.y + rotatedOffset.y,
    z: currentHandPos.z + rotatedOffset.z,
  };

  return {
    position: clampSpatialNodePosition(rawPos),
    quaternion: multiplyQuat(deltaQuat, anchor.initialNodeQuat),
  };
}

/**
 * Computes incremental yaw rotation and scale factor from two simultaneous hand pinches
 * for bimanual manipulation of the entire spatial memory constellation.
 */
export function computeBimanualGestureDelta(
  prevLeft: Vec3,
  prevRight: Vec3,
  currLeft: Vec3,
  currRight: Vec3,
): { deltaYaw: number; deltaPitch: number; scaleRatio: number } {
  const prevDx = prevRight.x - prevLeft.x;
  const prevDy = prevRight.y - prevLeft.y;
  const prevDz = prevRight.z - prevLeft.z;

  const currDx = currRight.x - currLeft.x;
  const currDy = currRight.y - currLeft.y;
  const currDz = currRight.z - currLeft.z;

  const prevDist = Math.max(0.05, Math.hypot(prevDx, prevDy, prevDz));
  const currDist = Math.max(0.05, Math.hypot(currDx, currDy, currDz));
  const scaleRatio = Math.max(0.92, Math.min(1.08, currDist / prevDist));

  const prevYaw = Math.atan2(prevDz, prevDx);
  const currYaw = Math.atan2(currDz, currDx);
  let deltaYaw = currYaw - prevYaw;
  if (deltaYaw > Math.PI) deltaYaw -= Math.PI * 2;
  if (deltaYaw < -Math.PI) deltaYaw += Math.PI * 2;

  const prevPitch = Math.atan2(prevDy, Math.max(0.05, Math.hypot(prevDx, prevDz)));
  const currPitch = Math.atan2(currDy, Math.max(0.05, Math.hypot(currDx, currDz)));
  const deltaPitch = Math.max(-0.15, Math.min(0.15, currPitch - prevPitch));

  return {
    deltaYaw: Math.max(-0.25, Math.min(0.25, deltaYaw)),
    deltaPitch,
    scaleRatio,
  };
}
