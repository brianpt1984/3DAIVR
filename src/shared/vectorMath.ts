import type { MemoryEdge, MemoryNode } from './types';

export const FALLBACK_EMBEDDING_DIM = 64;

/**
 * Computes cosine similarity between two equal-length numeric vectors.
 * Returns a clamped value in [-1, 1], or 0 when vectors are empty/zero/mismatched.
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (!a.length || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/**
 * Deterministic hashed n-gram embedding fallback used for initial seed nodes
 * and offline/local semantic scoring when external embedding vectors differ in dimension.
 */
export function deterministicTextEmbedding(
  text: string,
  dim: number = FALLBACK_EMBEDDING_DIM,
): number[] {
  const vec = new Array<number>(dim).fill(0);
  const normalized = text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .trim();

  if (!normalized) return vec;

  const tokens = normalized.split(/\s+/).filter(Boolean);
  for (const token of tokens) {
    // Unigram + character trigrams for robust lexical similarity
    const features = [token];
    if (token.length >= 3) {
      for (let i = 0; i <= token.length - 3; i++) {
        features.push(token.slice(i, i + 3));
      }
    }
    for (const feat of features) {
      let hash = 2166136261;
      for (let i = 0; i < feat.length; i++) {
        hash ^= feat.charCodeAt(i);
        hash = Math.imul(hash, 16777619);
      }
      const index = Math.abs(hash) % dim;
      const sign = (hash & 1) === 0 ? 1 : -1;
      vec[index] += sign * (feat === token ? 1.5 : 0.6);
    }
  }

  let norm = 0;
  for (let i = 0; i < dim; i++) {
    norm += vec[i] * vec[i];
  }
  norm = Math.sqrt(norm);
  if (norm > 0) {
    for (let i = 0; i < dim; i++) {
      vec[i] = vec[i] / norm;
    }
  }
  return vec;
}

export interface ScoredMemory {
  node: MemoryNode;
  relevance: number;
  combinedScore: number;
}

export interface SelectionOptions {
  maxResults?: number;
  minRelevance?: number;
  diversityThreshold?: number;
  nowMs?: number;
}

/**
 * Response-Aware Memory Selection:
 * Filters memories by semantic relevance, intrinsic utility score, recency decay,
 * and MMR-style diversity pruning so the prompt context never bloats with redundant facts.
 */
export function rankMemoriesResponseAware(
  queryText: string,
  queryEmbedding: number[] | null,
  memories: MemoryNode[],
  options: SelectionOptions = {},
): ScoredMemory[] {
  const maxResults = options.maxResults ?? 5;
  const minRelevance = options.minRelevance ?? 0.08;
  const diversityThreshold = options.diversityThreshold ?? 0.92;
  const nowMs = options.nowMs ?? Date.now();

  const fallbackQueryVec = deterministicTextEmbedding(queryText);

  const candidates: Array<ScoredMemory & { vec: number[] }> = [];

  for (const node of memories) {
    let relevance = 0;
    let nodeVec: number[];

    if (
      queryEmbedding &&
      node.embedding &&
      node.embedding.length === queryEmbedding.length &&
      queryEmbedding.length > 0
    ) {
      relevance = Math.max(0, cosineSimilarity(queryEmbedding, node.embedding));
      nodeVec = node.embedding;
    } else {
      nodeVec = deterministicTextEmbedding(`${node.summary} ${node.content}`);
      relevance = Math.max(0, cosineSimilarity(fallbackQueryVec, nodeVec));
    }

    const ageHours = Math.max(
      0,
      (nowMs - Date.parse(node.lastAccessedAt || node.createdAt)) / 3_600_000,
    );
    const recencyBoost = 1 / (1 + ageHours / 168); // 7-day half-life
    const utility = Math.max(0, Math.min(1, node.utilityScore));

    // Corrections and preferences retain slightly higher base relevance weight
    const categoryBonus =
      node.category === 'correction' ? 0.12 : node.category === 'preference' ? 0.08 : 0.0;

    const combinedScore =
      relevance * 0.58 + utility * 0.26 + recencyBoost * 0.1 + categoryBonus;

    if (relevance >= minRelevance || utility >= 0.85 || node.category === 'correction') {
      candidates.push({ node, relevance, combinedScore, vec: nodeVec });
    }
  }

  candidates.sort((a, b) => b.combinedScore - a.combinedScore);

  const selected: Array<ScoredMemory & { vec: number[] }> = [];
  for (const cand of candidates) {
    if (selected.length >= maxResults) break;
    const isRedundant = selected.some(
      (existing) =>
        existing.vec.length === cand.vec.length &&
        cosineSimilarity(existing.vec, cand.vec) >= diversityThreshold,
    );
    if (!isRedundant) {
      selected.push(cand);
    }
  }

  return selected.map(({ node, relevance, combinedScore }) => ({
    node,
    relevance,
    combinedScore,
  }));
}

/**
 * Computes semantic similarity edges between memory nodes for the 3D Spatial Memory Constellation.
 */
export function computeSemanticEdges(
  memories: MemoryNode[],
  minWeight: number = 0.22,
  maxEdgesPerNode: number = 3,
): MemoryEdge[] {
  if (memories.length < 2) return [];

  const vectors = memories.map((m) =>
    m.embedding && m.embedding.length > 0
      ? m.embedding
      : deterministicTextEmbedding(`${m.summary} ${m.content}`),
  );

  const edges: MemoryEdge[] = [];
  const edgeKeys = new Set<string>();

  for (let i = 0; i < memories.length; i++) {
    const neighbors: Array<{ idx: number; weight: number }> = [];
    for (let j = 0; j < memories.length; j++) {
      if (i === j) continue;
      let sim = 0;
      if (vectors[i].length === vectors[j].length) {
        sim = cosineSimilarity(vectors[i], vectors[j]);
      } else {
        const va = deterministicTextEmbedding(`${memories[i].summary} ${memories[i].content}`);
        const vb = deterministicTextEmbedding(`${memories[j].summary} ${memories[j].content}`);
        sim = cosineSimilarity(va, vb);
      }
      // Mild bonus for shared category so constellations form legible semantic clusters
      const catBoost = memories[i].category === memories[j].category ? 0.16 : 0;
      const weight = Math.max(0, Math.min(1, sim + catBoost));
      if (weight >= minWeight) {
        neighbors.push({ idx: j, weight });
      }
    }

    neighbors.sort((a, b) => b.weight - a.weight);
    for (const n of neighbors.slice(0, maxEdgesPerNode)) {
      const aId = memories[i].id;
      const bId = memories[n.idx].id;
      const key = aId < bId ? `${aId}::${bId}` : `${bId}::${aId}`;
      if (!edgeKeys.has(key)) {
        edgeKeys.add(key);
        edges.push({ source: aId, target: bId, weight: Number(n.weight.toFixed(3)) });
      }
    }
  }

  return edges;
}
