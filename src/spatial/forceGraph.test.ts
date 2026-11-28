import test from 'node:test';
import assert from 'node:assert/strict';
import {
  initializeConstellationPositions,
  stepForceLayout,
  computeTetherCurvePoints,
} from './forceGraph';
import type { MemoryNode } from '../shared/types';

function makeMemory(id: string, category: MemoryNode['category']): MemoryNode {
  const ts = '2026-11-28T12:00:00Z';
  return {
    id,
    content: `Memory ${id}`,
    summary: `Summary ${id}`,
    category,
    utilityScore: 0.8,
    accessCount: 1,
    createdAt: ts,
    lastAccessedAt: ts,
  };
}

test('initializeConstellationPositions places all nodes outside core exclusion radius', () => {
  const nodes = [
    makeMemory('n1', 'preference'),
    makeMemory('n2', 'fact'),
    makeMemory('n3', 'correction'),
    makeMemory('n4', 'insight'),
    makeMemory('n5', 'rule'),
  ];

  const positions = initializeConstellationPositions(nodes);
  assert.equal(positions.length, 5);
  for (const p of positions) {
    const r = Math.hypot(p.x, p.y, p.z);
    assert.ok(r >= 2.7, `expected radius >= 2.7, got ${r}`);
    assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
  }
});

test('stepForceLayout separates overlapping nodes and maintains shell boundaries', () => {
  const nodes = [makeMemory('a', 'fact'), makeMemory('b', 'fact'), makeMemory('c', 'insight')];
  const state = initializeConstellationPositions(nodes);
  // Force a collision between a and b
  state[1].x = state[0].x + 0.05;
  state[1].y = state[0].y;
  state[1].z = state[0].z;

  for (let i = 0; i < 40; i++) {
    stepForceLayout(state, [{ source: 'a', target: 'c', weight: 0.8 }], 0.016);
  }

  const distAB = Math.hypot(
    state[0].x - state[1].x,
    state[0].y - state[1].y,
    state[0].z - state[1].z,
  );
  assert.ok(distAB > 0.6, `expected overlapping nodes to separate, got ${distAB}`);

  for (const p of state) {
    const r = Math.hypot(p.x, p.y, p.z);
    assert.ok(r >= 2.74 && r <= 5.11, `expected radius in [2.75, 5.1], got ${r}`);
    assert.ok(p.y >= -0.76 && p.y <= 2.86, `expected y within vertical band, got ${p.y}`);
  }
});

test('computeTetherCurvePoints interpolates smoothly from origin to target', () => {
  const pts = computeTetherCurvePoints({ x: 0, y: 0, z: 0 }, { x: 3, y: 1, z: 0 }, 10, 1);
  assert.equal(pts.length, 11);
  assert.deepEqual(pts[0], { x: 0, y: 0, z: 0 });
  assert.ok(Math.abs(pts[10].x - 3) < 1e-6);
  assert.ok(Math.abs(pts[10].y - 1) < 1e-6);
  // Midpoint should arc above both endpoints
  assert.ok(pts[5].y > 1);
});
