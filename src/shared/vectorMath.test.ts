import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cosineSimilarity,
  deterministicTextEmbedding,
  rankMemoriesResponseAware,
  computeSemanticEdges,
} from './vectorMath';
import type { MemoryNode } from './types';

function makeNode(overrides: Partial<MemoryNode> & { id: string; content: string }): MemoryNode {
  const now = new Date('2026-11-28T12:00:00Z').toISOString();
  return {
    id: overrides.id,
    content: overrides.content,
    summary: overrides.summary ?? overrides.content.slice(0, 48),
    category: overrides.category ?? 'fact',
    utilityScore: overrides.utilityScore ?? 0.75,
    accessCount: overrides.accessCount ?? 1,
    createdAt: overrides.createdAt ?? now,
    lastAccessedAt: overrides.lastAccessedAt ?? now,
    embedding: overrides.embedding,
  };
}

test('cosineSimilarity returns 1 for identical vectors and 0 for orthogonal vectors', () => {
  assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [1, 2, 3]) - 1) < 1e-6);
  assert.equal(cosineSimilarity([1, 0, 0], [0, 1, 0]), 0);
  assert.equal(cosineSimilarity([], [1, 2]), 0);
});

test('deterministicTextEmbedding produces normalized, deterministic vectors', () => {
  const a = deterministicTextEmbedding('Prefer concise architectural diagrams');
  const b = deterministicTextEmbedding('Prefer concise architectural diagrams');
  assert.deepEqual(a, b);
  const norm = Math.sqrt(a.reduce((acc, v) => acc + v * v, 0));
  assert.ok(Math.abs(norm - 1) < 1e-5);
});

test('rankMemoriesResponseAware prioritizes relevant & high-utility memories and prunes duplicates', () => {
  const nowMs = Date.parse('2026-11-28T12:00:00Z');
  const memories: MemoryNode[] = [
    makeNode({
      id: 'm1',
      content: 'User prefers concise architectural breakdowns with latency metrics',
      category: 'preference',
      utilityScore: 0.9,
    }),
    makeNode({
      id: 'm2',
      content: 'User prefers concise architectural breakdowns with latency metrics',
      category: 'preference',
      utilityScore: 0.85,
    }),
    makeNode({
      id: 'm3',
      content: 'User enjoys gardening tomatoes in summer',
      category: 'fact',
      utilityScore: 0.4,
    }),
    makeNode({
      id: 'm4',
      content: 'Always verify WebXR passthrough fallback before enabling AR',
      category: 'correction',
      utilityScore: 0.92,
    }),
  ];

  const ranked = rankMemoriesResponseAware(
    'Give me an architectural breakdown with metrics',
    null,
    memories,
    { maxResults: 2, nowMs },
  );

  assert.equal(ranked.length, 2);
  assert.equal(ranked[0].node.id, 'm1');
  // Duplicate m2 must be pruned by diversity threshold
  assert.ok(!ranked.some((r) => r.node.id === 'm2'));
});

test('computeSemanticEdges generates unique undirected edges with valid weights', () => {
  const memories: MemoryNode[] = [
    makeNode({ id: 'a', content: 'WebXR headset hand tracking pinch interaction', category: 'fact' }),
    makeNode({ id: 'b', content: 'WebXR spatial controllers and hand tracking gestures', category: 'fact' }),
    makeNode({ id: 'c', content: 'SQLite vector embeddings memory persistence', category: 'insight' }),
  ];

  const edges = computeSemanticEdges(memories, 0.2, 3);
  assert.ok(edges.length >= 1);
  for (const e of edges) {
    assert.ok(e.weight >= 0.2 && e.weight <= 1);
    assert.notEqual(e.source, e.target);
  }
});
