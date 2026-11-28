import type { MemoryCategory, MemoryEdge, MemoryNode } from '../shared/types';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface ForceNodeState {
  id: string;
  category: MemoryCategory;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
}

const CATEGORY_SECTOR_ANGLE: Record<MemoryCategory, number> = {
  preference: -0.35,
  fact: -1.15,
  correction: -2.05,
  insight: -2.75,
  rule: 0.45,
};

/**
 * Deterministic hash in [0, 1) from a string ID so layouts never jitter randomly on reload.
 */
export function hashToUnit(str: string, salt: number = 0): number {
  let h = (2166136261 ^ salt) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return (h % 10000) / 10000;
}

/**
 * Places memory nodes in a balanced 3D spherical constellation around the Central AI Core,
 * keeping clear of the core exclusion zone (radius >= 2.75) and the ground pedestal (y >= -0.75).
 */
export function initializeConstellationPositions(
  nodes: MemoryNode[],
  existing?: Map<string, ForceNodeState>,
): ForceNodeState[] {
  return nodes.map((node, index) => {
    const prev = existing?.get(node.id);
    if (prev) {
      return { ...prev, category: node.category };
    }
    const baseAngle = CATEGORY_SECTOR_ANGLE[node.category] ?? 0;
    const spread = (hashToUnit(node.id, 11) - 0.5) * 1.15 + (index % 5) * 0.14;
    const theta = baseAngle + spread;
    const radius = 3.05 + hashToUnit(node.id, 29) * 1.55;
    const y = -0.35 + hashToUnit(node.id, 47) * 2.55;

    return {
      id: node.id,
      category: node.category,
      x: Math.cos(theta) * radius,
      y,
      z: Math.sin(theta) * radius,
      vx: 0,
      vy: 0,
      vz: 0,
    };
  });
}

/**
 * Runs one frame-rate independent 3D force-directed layout relaxation step.
 * Enforces mutual node repulsion, semantic edge attraction, spherical shell equilibrium,
 * and strict core exclusion so no memory node ever collides with the Central AI Core.
 */
export function stepForceLayout(
  states: ForceNodeState[],
  edges: MemoryEdge[],
  dt: number,
  options?: {
    minCoreRadius?: number;
    targetShellRadius?: number;
    maxShellRadius?: number;
    repulsion?: number;
    attraction?: number;
    damping?: number;
  },
): void {
  const clampedDt = Math.min(Math.max(dt, 0.001), 0.05);
  const minCoreRadius = options?.minCoreRadius ?? 2.75;
  const targetShellRadius = options?.targetShellRadius ?? 3.65;
  const maxShellRadius = options?.maxShellRadius ?? 5.1;
  const repulsion = options?.repulsion ?? 1.85;
  const attraction = options?.attraction ?? 0.42;
  const damping = options?.damping ?? 0.86;

  const byId = new Map<string, ForceNodeState>();
  for (const s of states) {
    byId.set(s.id, s);
  }

  // Pairwise Coulomb repulsion
  for (let i = 0; i < states.length; i++) {
    const a = states[i];
    for (let j = i + 1; j < states.length; j++) {
      const b = states[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const dz = a.z - b.z;
      const distSq = dx * dx + dy * dy + dz * dz + 0.06;
      const dist = Math.sqrt(distSq);
      const force = repulsion / distSq;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      const fz = (dz / dist) * force;

      a.vx += fx * clampedDt;
      a.vy += fy * clampedDt;
      a.vz += fz * clampedDt;
      b.vx -= fx * clampedDt;
      b.vy -= fy * clampedDt;
      b.vz -= fz * clampedDt;
    }
  }

  // Semantic spring attraction along edges
  for (const edge of edges) {
    const a = byId.get(edge.source);
    const b = byId.get(edge.target);
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dz = b.z - a.z;
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.001;
    const idealDist = 1.65 + (1 - edge.weight) * 1.1;
    const stretch = dist - idealDist;
    const f = stretch * attraction * (0.4 + edge.weight) * clampedDt;
    const fx = (dx / dist) * f;
    const fy = (dy / dist) * f;
    const fz = (dz / dist) * f;

    a.vx += fx;
    a.vy += fy;
    a.vz += fz;
    b.vx -= fx;
    b.vy -= fy;
    b.vz -= fz;
  }

  // Spherical shell confinement & integration
  for (const node of states) {
    const r = Math.sqrt(node.x * node.x + node.y * node.y + node.z * node.z) + 0.001;
    const radialError = targetShellRadius - r;
    const shellPull = radialError * 0.9 * clampedDt;
    node.vx += (node.x / r) * shellPull;
    node.vy += (node.y / r) * shellPull;
    node.vz += (node.z / r) * shellPull;

    // Gentle vertical band centering around y = 0.75
    node.vy += (0.75 - node.y) * 0.35 * clampedDt;

    node.vx *= damping;
    node.vy *= damping;
    node.vz *= damping;

    node.x += node.vx * clampedDt * 8;
    node.y += node.vy * clampedDt * 8;
    node.z += node.vz * clampedDt * 8;

    // Hard bounds: keep clear of floor pedestal and core sphere
    node.y = Math.max(-0.75, Math.min(2.85, node.y));

    const newR = Math.sqrt(node.x * node.x + node.y * node.y + node.z * node.z) + 0.0001;
    if (newR < minCoreRadius) {
      const scale = minCoreRadius / newR;
      node.x *= scale;
      node.y = Math.max(-0.75, node.y * scale);
      node.z *= scale;
    } else if (newR > maxShellRadius) {
      const scale = maxShellRadius / newR;
      node.x *= scale;
      node.y *= scale;
      node.z *= scale;
    }
  }
}

/**
 * Generates smooth quadratic Bezier points from the Central AI Core origin
 * to a newly materialized memory node, arcing upward gracefully for visual clarity.
 */
export function computeTetherCurvePoints(
  origin: Vec3,
  target: Vec3,
  segments: number = 20,
  progress: number = 1,
): Vec3[] {
  const clampedProgress = Math.max(0, Math.min(1, progress));
  const control: Vec3 = {
    x: (origin.x + target.x) * 0.5,
    y: Math.max(origin.y, target.y) + 0.95,
    z: (origin.z + target.z) * 0.5,
  };

  const points: Vec3[] = [];
  for (let i = 0; i <= segments; i++) {
    const t = (i / segments) * clampedProgress;
    const inv = 1 - t;
    points.push({
      x: inv * inv * origin.x + 2 * inv * t * control.x + t * t * target.x,
      y: inv * inv * origin.y + 2 * inv * t * control.y + t * t * target.y,
      z: inv * inv * origin.z + 2 * inv * t * control.z + t * t * target.z,
    });
  }
  return points;
}
