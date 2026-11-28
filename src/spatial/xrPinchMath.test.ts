import test from 'node:test';
import assert from 'node:assert/strict';
import {
  evaluatePinchState,
  clampSpatialNodePosition,
  createNodeGrabAnchor,
  computeGrabbedNodeTransform,
  computeBimanualGestureDelta,
} from './xrPinchMath';

test('evaluatePinchState applies start/end hysteresis cleanly', () => {
  // Close enough to start pinch (1.8cm)
  const start = evaluatePinchState({ x: 0, y: 0, z: 0 }, { x: 0.018, y: 0, z: 0 }, false);
  assert.equal(start.isPinching, true);
  assert.ok(Math.abs(start.midpoint.x - 0.009) < 1e-6);

  // Within hysteresis band (3.0cm): stays pinching if already pinching, does not start fresh
  const hold = evaluatePinchState({ x: 0, y: 0, z: 0 }, { x: 0.03, y: 0, z: 0 }, true);
  assert.equal(hold.isPinching, true);
  const noStart = evaluatePinchState({ x: 0, y: 0, z: 0 }, { x: 0.03, y: 0, z: 0 }, false);
  assert.equal(noStart.isPinching, false);

  // Beyond release threshold (4.5cm): releases
  const release = evaluatePinchState({ x: 0, y: 0, z: 0 }, { x: 0.045, y: 0, z: 0 }, true);
  assert.equal(release.isPinching, false);
});

test('computeGrabbedNodeTransform translates and rotates node with hand 6DoF pose', () => {
  const identityQuat = { x: 0, y: 0, z: 0, w: 1 };
  const anchor = createNodeGrabAnchor(
    { x: 3.0, y: 1.0, z: 0 },
    identityQuat,
    { x: 2.5, y: 1.0, z: 0 },
    identityQuat,
  );

  // Rotate hand 90 deg around Y axis and translate +0.5 on X
  const rotY90 = { x: 0, y: Math.SQRT1_2, z: 0, w: Math.SQRT1_2 };
  const result = computeGrabbedNodeTransform(anchor, { x: 3.0, y: 1.0, z: 0 }, rotY90);

  // Offset (0.5, 0, 0) rotated +90 deg around Y becomes (0, 0, -0.5)
  assert.ok(Math.abs(result.position.x - 3.0) < 1e-4);
  assert.ok(Math.abs(result.position.z - -0.5) < 1e-4);
  assert.ok(Math.abs(result.quaternion.y - Math.SQRT1_2) < 1e-4);
  assert.ok(Math.abs(result.quaternion.w - Math.SQRT1_2) < 1e-4);
});

test('clampSpatialNodePosition enforces core exclusion sphere and floor clearance', () => {
  const clamped = clampSpatialNodePosition({ x: 0.5, y: -3.0, z: 0.2 }, 2.15, 6.2, -0.75, 3.2);
  const r = Math.hypot(clamped.x, clamped.y, clamped.z);
  assert.ok(r >= 2.14, `expected r >= 2.15, got ${r}`);
  assert.ok(clamped.y >= -0.75);
});

test('computeBimanualGestureDelta extracts yaw rotation and scale expansion', () => {
  const res = computeBimanualGestureDelta(
    { x: -0.2, y: 1, z: 0 },
    { x: 0.2, y: 1, z: 0 },
    { x: -0.22, y: 1, z: -0.05 },
    { x: 0.22, y: 1, z: 0.05 },
  );
  assert.ok(res.scaleRatio > 1.0);
  assert.ok(res.deltaYaw > 0.1);
});
