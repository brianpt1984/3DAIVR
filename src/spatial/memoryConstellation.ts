import * as THREE from 'three';
import type { MemoryCategory, MemoryEdge, MemoryNode } from '../shared/types';
import {
  computeTetherCurvePoints,
  initializeConstellationPositions,
  stepForceLayout,
  type ForceNodeState,
} from './forceGraph';
import { CATEGORY_HEX, createNodeLabelTexture } from './textures';
import {
  computeGrabbedNodeTransform,
  createNodeGrabAnchor,
  type NodeGrabAnchor,
} from './xrPinchMath';

interface NodeVisual {
  id: string;
  memory: MemoryNode;
  group: THREE.Group;
  crystalPivot: THREE.Group;
  crystal: THREE.Mesh;
  halo: THREE.Mesh;
  grabRing: THREE.Mesh;
  sprite: THREE.Sprite;
  hitProxy: THREE.Mesh;
  crystalMat: THREE.MeshStandardMaterial;
  haloMat: THREE.MeshBasicMaterial;
  grabRingMat: THREE.MeshBasicMaterial;
  spriteMat: THREE.SpriteMaterial;
  spawnProgress: number; // 0..1 spring materialization
  pinned: boolean;
  grabbedByHand: number | null;
  grabAnchor: NodeGrabAnchor | null;
}

interface ActiveTether {
  nodeId: string;
  line: THREE.Line;
  geometry: THREE.BufferGeometry;
  material: THREE.LineBasicMaterial;
  age: number;
  duration: number;
}

const CORE_ORIGIN = { x: 0, y: 0.48, z: 0 };
const _scratchWorldPos = new THREE.Vector3();
const _scratchLocalPos = new THREE.Vector3();
const _scratchInvGroupMat = new THREE.Matrix4();
const _scratchGroupQuatInv = new THREE.Quaternion();
const _scratchLocalQuat = new THREE.Quaternion();

export class SpatialMemoryConstellation {
  public readonly group = new THREE.Group();
  public readonly interactables: THREE.Object3D[] = [];

  private forceNodes: ForceNodeState[] = [];
  private forceMap = new Map<string, ForceNodeState>();
  private visuals = new Map<string, NodeVisual>();
  private edges: MemoryEdge[] = [];
  private tethers: ActiveTether[] = [];

  private selectedId: string | null = null;
  private hoveredId: string | null = null;
  private retrievedHighlightIds = new Set<string>();
  private targetConstellationScale = 1.0;

  // Shared geometries across all constellation beacons
  private crystalGeo: THREE.BufferGeometry;
  private haloGeo: THREE.BufferGeometry;
  private grabRingGeo: THREE.BufferGeometry;
  private hitProxyGeo: THREE.BufferGeometry;

  // Single batched LineSegments for semantic edges
  private edgeGeometry: THREE.BufferGeometry;
  private edgeMaterial: THREE.LineBasicMaterial;
  private edgeLines: THREE.LineSegments;

  constructor() {
    this.crystalGeo = new THREE.OctahedronGeometry(0.18, 0);
    this.haloGeo = new THREE.TorusGeometry(0.28, 0.012, 10, 32);
    this.grabRingGeo = new THREE.TorusGeometry(0.36, 0.014, 10, 36);
    this.hitProxyGeo = new THREE.SphereGeometry(0.38, 12, 12);

    this.edgeGeometry = new THREE.BufferGeometry();
    this.edgeGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(0), 3),
    );
    this.edgeMaterial = new THREE.LineBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });
    this.edgeLines = new THREE.LineSegments(this.edgeGeometry, this.edgeMaterial);
    this.edgeLines.frustumCulled = false;
    this.group.add(this.edgeLines);
  }

  public syncData(
    memories: MemoryNode[],
    edges: MemoryEdge[],
    animateNewNodes: boolean = true,
  ): void {
    this.edges = edges;
    const incomingIds = new Set(memories.map((m) => m.id));

    // Remove deleted nodes
    for (const [id, vis] of this.visuals.entries()) {
      if (!incomingIds.has(id)) {
        this.group.remove(vis.group);
        this.disposeNodeVisual(vis);
        this.visuals.delete(id);
        this.forceMap.delete(id);
      }
    }

    // Recompute force positions keeping existing positions stable
    this.forceNodes = initializeConstellationPositions(memories, this.forceMap);
    this.forceMap.clear();
    for (const fn of this.forceNodes) {
      this.forceMap.set(fn.id, fn);
    }

    // Preserve pinned coordinates before relaxing unpinned nodes
    const pinnedSnapshot = new Map<string, { x: number; y: number; z: number }>();
    for (const [id, vis] of this.visuals.entries()) {
      if (vis.pinned) {
        const fn = this.forceMap.get(id);
        if (fn) pinnedSnapshot.set(id, { x: fn.x, y: fn.y, z: fn.z });
      }
    }

    for (let i = 0; i < 16; i++) {
      stepForceLayout(this.forceNodes, this.edges, 0.025);
      for (const [id, pos] of pinnedSnapshot.entries()) {
        const fn = this.forceMap.get(id);
        if (fn) {
          fn.x = pos.x;
          fn.y = pos.y;
          fn.z = pos.z;
          fn.vx = 0;
          fn.vy = 0;
          fn.vz = 0;
        }
      }
    }

    for (const mem of memories) {
      const existing = this.visuals.get(mem.id);
      if (existing) {
        existing.memory = mem;
        continue;
      }

      const fn = this.forceMap.get(mem.id)!;
      const vis = this.createNodeVisual(mem, animateNewNodes ? 0.05 : 1.0);
      vis.group.position.set(fn.x, fn.y, fn.z);
      this.visuals.set(mem.id, vis);
      this.group.add(vis.group);

      if (animateNewNodes) {
        this.spawnTether(mem.id, mem.category, 3.4);
      }
    }

    this.rebuildInteractables();
    this.rebuildEdgePositions();
  }

  public setSelectedNode(id: string | null): void {
    const prev = this.selectedId;
    this.selectedId = id;
    if (prev && this.visuals.has(prev)) {
      this.refreshLabel(this.visuals.get(prev)!);
    }
    if (id && this.visuals.has(id)) {
      this.refreshLabel(this.visuals.get(id)!);
    }
  }

  public setHoveredNode(id: string | null): void {
    if (this.hoveredId === id) return;
    const prev = this.hoveredId;
    this.hoveredId = id;
    if (prev && this.visuals.has(prev)) {
      this.refreshLabel(this.visuals.get(prev)!);
    }
    if (id && this.visuals.has(id)) {
      this.refreshLabel(this.visuals.get(id)!);
    }
  }

  public pulseRetrievedMemories(ids: string[]): void {
    this.retrievedHighlightIds = new Set(ids);
    for (const id of ids) {
      const vis = this.visuals.get(id);
      if (vis) {
        this.spawnTether(id, vis.memory.category, 2.4);
      }
    }
  }

  public getNodeWorldPosition(id: string, out: THREE.Vector3): boolean {
    const vis = this.visuals.get(id);
    if (!vis) return false;
    vis.group.getWorldPosition(out);
    return true;
  }

  /**
   * Finds the nearest memory node within a direct near-field hand pinch grab sphere (meters).
   */
  public findClosestNode(worldPoint: THREE.Vector3, maxDistance: number = 0.48): string | null {
    let bestId: string | null = null;
    let bestDistSq = maxDistance * maxDistance;
    for (const vis of this.visuals.values()) {
      vis.group.getWorldPosition(_scratchWorldPos);
      const dSq = _scratchWorldPos.distanceToSquared(worldPoint);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestId = vis.id;
      }
    }
    return bestId;
  }

  /**
   * Begins a 6DoF XR pinch grab (move + rotate) on a constellation node.
   */
  public beginNodeGrab(
    memoryId: string,
    handIndex: number,
    handWorldPos: THREE.Vector3,
    handWorldQuat: THREE.Quaternion,
  ): boolean {
    const vis = this.visuals.get(memoryId);
    const fn = this.forceMap.get(memoryId);
    if (!vis || !fn) return false;

    // Convert world-space hand pose into constellation-local space so rotated constellations track cleanly
    this.group.updateMatrixWorld();
    _scratchInvGroupMat.copy(this.group.matrixWorld).invert();
    _scratchLocalPos.copy(handWorldPos).applyMatrix4(_scratchInvGroupMat);

    this.group.getWorldQuaternion(_scratchGroupQuatInv).invert();
    _scratchLocalQuat.copy(_scratchGroupQuatInv).multiply(handWorldQuat);

    vis.pinned = true;
    vis.grabbedByHand = handIndex;
    vis.grabRing.visible = true;
    vis.grabAnchor = createNodeGrabAnchor(
      { x: fn.x, y: fn.y, z: fn.z },
      {
        x: vis.crystalPivot.quaternion.x,
        y: vis.crystalPivot.quaternion.y,
        z: vis.crystalPivot.quaternion.z,
        w: vis.crystalPivot.quaternion.w,
      },
      { x: _scratchLocalPos.x, y: _scratchLocalPos.y, z: _scratchLocalPos.z },
      {
        x: _scratchLocalQuat.x,
        y: _scratchLocalQuat.y,
        z: _scratchLocalQuat.z,
        w: _scratchLocalQuat.w,
      },
    );

    this.setSelectedNode(memoryId);
    return true;
  }

  /**
   * Updates position and 6DoF quaternion orientation of a grabbed node on every XR frame.
   */
  public updateNodeGrab(
    memoryId: string,
    handWorldPos: THREE.Vector3,
    handWorldQuat: THREE.Quaternion,
  ): void {
    const vis = this.visuals.get(memoryId);
    const fn = this.forceMap.get(memoryId);
    if (!vis || !fn || !vis.grabAnchor) return;

    this.group.updateMatrixWorld();
    _scratchInvGroupMat.copy(this.group.matrixWorld).invert();
    _scratchLocalPos.copy(handWorldPos).applyMatrix4(_scratchInvGroupMat);

    this.group.getWorldQuaternion(_scratchGroupQuatInv).invert();
    _scratchLocalQuat.copy(_scratchGroupQuatInv).multiply(handWorldQuat);

    const next = computeGrabbedNodeTransform(
      vis.grabAnchor,
      { x: _scratchLocalPos.x, y: _scratchLocalPos.y, z: _scratchLocalPos.z },
      {
        x: _scratchLocalQuat.x,
        y: _scratchLocalQuat.y,
        z: _scratchLocalQuat.z,
        w: _scratchLocalQuat.w,
      },
    );

    fn.x = next.position.x;
    fn.y = next.position.y;
    fn.z = next.position.z;
    fn.vx = 0;
    fn.vy = 0;
    fn.vz = 0;

    vis.group.position.set(fn.x, fn.y, fn.z);
    vis.crystalPivot.quaternion
      .set(next.quaternion.x, next.quaternion.y, next.quaternion.z, next.quaternion.w)
      .normalize();
  }

  /**
   * Releases an active XR pinch grab while keeping the node pinned at its new spatial position/rotation.
   */
  public endNodeGrab(memoryId: string): void {
    const vis = this.visuals.get(memoryId);
    if (!vis) return;
    vis.grabbedByHand = null;
    vis.grabAnchor = null;
    vis.grabRing.visible = false;
  }

  /**
   * Applies bimanual two-hand pinch gesture rotation and scaling to the entire memory constellation.
   */
  public applyConstellationGesture(
    deltaYaw: number,
    deltaPitch: number,
    scaleRatio: number,
  ): void {
    this.group.rotation.y += deltaYaw;
    this.group.rotation.x = THREE.MathUtils.clamp(
      this.group.rotation.x + deltaPitch,
      -0.6,
      0.6,
    );
    this.targetConstellationScale = THREE.MathUtils.clamp(
      this.targetConstellationScale * scaleRatio,
      0.7,
      1.55,
    );
  }

  /**
   * Releases all user-pinned nodes back to force-directed equilibrium and resets constellation transform.
   */
  public resetSpatialArrangement(): void {
    for (const vis of this.visuals.values()) {
      vis.pinned = false;
      vis.grabbedByHand = null;
      vis.grabAnchor = null;
      vis.grabRing.visible = false;
      vis.crystalPivot.quaternion.identity();
    }
    this.group.rotation.set(0, 0, 0);
    this.targetConstellationScale = 1.0;
  }

  public getPinnedCount(): number {
    let count = 0;
    for (const vis of this.visuals.values()) {
      if (vis.pinned) count++;
    }
    return count;
  }

  private createNodeVisual(memory: MemoryNode, initialSpawn: number): NodeVisual {
    const group = new THREE.Group();
    const crystalPivot = new THREE.Group();
    group.add(crystalPivot);

    const hexColor = CATEGORY_HEX[memory.category] || '#38BDF8';
    const baseColor = new THREE.Color(hexColor);

    const crystalMat = new THREE.MeshStandardMaterial({
      color: baseColor,
      emissive: baseColor,
      emissiveIntensity: 0.42,
      metalness: 0.62,
      roughness: 0.22,
    });
    const crystal = new THREE.Mesh(this.crystalGeo, crystalMat);
    crystalPivot.add(crystal);

    const haloMat = new THREE.MeshBasicMaterial({
      color: baseColor,
      transparent: true,
      opacity: 0.55,
    });
    const halo = new THREE.Mesh(this.haloGeo, haloMat);
    halo.rotation.x = Math.PI * 0.42;
    crystalPivot.add(halo);

    // Secondary luminous ring visible while actively grabbed via XR pinch
    const grabRingMat = new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.85,
    });
    const grabRing = new THREE.Mesh(this.grabRingGeo, grabRingMat);
    grabRing.rotation.x = Math.PI * 0.5;
    grabRing.visible = false;
    crystalPivot.add(grabRing);

    const labelTex = createNodeLabelTexture(memory.summary, memory.category, false);
    const spriteMat = new THREE.SpriteMaterial({
      map: labelTex,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(spriteMat);
    sprite.scale.set(1.16, 0.26, 1);
    sprite.position.set(0, 0.36, 0);
    group.add(sprite);

    const hitProxy = new THREE.Mesh(
      this.hitProxyGeo,
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hitProxy.userData = { memoryId: memory.id };
    group.add(hitProxy);

    group.scale.setScalar(initialSpawn);

    return {
      id: memory.id,
      memory,
      group,
      crystalPivot,
      crystal,
      halo,
      grabRing,
      sprite,
      hitProxy,
      crystalMat,
      haloMat,
      grabRingMat,
      spriteMat,
      spawnProgress: initialSpawn,
      pinned: false,
      grabbedByHand: null,
      grabAnchor: null,
    };
  }

  private refreshLabel(vis: NodeVisual): void {
    const highlighted =
      vis.id === this.selectedId || vis.id === this.hoveredId || vis.grabbedByHand !== null;
    const oldMap = vis.spriteMat.map;
    vis.spriteMat.map = createNodeLabelTexture(
      vis.memory.summary,
      vis.memory.category,
      highlighted,
    );
    vis.spriteMat.needsUpdate = true;
    oldMap?.dispose();
  }

  private spawnTether(nodeId: string, category: MemoryCategory, duration: number): void {
    const segments = 24;
    const positions = new Float32Array((segments + 1) * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const material = new THREE.LineBasicMaterial({
      color: new THREE.Color(CATEGORY_HEX[category] || '#38BDF8'),
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const line = new THREE.Line(geometry, material);
    line.frustumCulled = false;
    this.group.add(line);

    this.tethers.push({
      nodeId,
      line,
      geometry,
      material,
      age: 0,
      duration,
    });
  }

  private rebuildInteractables(): void {
    this.interactables.length = 0;
    for (const vis of this.visuals.values()) {
      this.interactables.push(vis.hitProxy);
    }
  }

  private rebuildEdgePositions(): void {
    const positions = new Float32Array(this.edges.length * 6);
    let offset = 0;
    for (const edge of this.edges) {
      const a = this.forceMap.get(edge.source);
      const b = this.forceMap.get(edge.target);
      if (!a || !b) continue;
      positions[offset++] = a.x;
      positions[offset++] = a.y;
      positions[offset++] = a.z;
      positions[offset++] = b.x;
      positions[offset++] = b.y;
      positions[offset++] = b.z;
    }

    const existingAttr = this.edgeGeometry.getAttribute('position') as
      | THREE.BufferAttribute
      | undefined;
    if (existingAttr && existingAttr.array.length === positions.length) {
      (existingAttr.array as Float32Array).set(positions);
      existingAttr.needsUpdate = true;
    } else {
      this.edgeGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    }
    this.edgeGeometry.setDrawRange(0, offset / 3);
  }

  public update(elapsed: number, delta: number): void {
    // Smoothly damp bimanual constellation scale
    const nextGroupScale = THREE.MathUtils.damp(
      this.group.scale.x,
      this.targetConstellationScale,
      6.5,
      delta,
    );
    this.group.scale.setScalar(nextGroupScale);

    // Snapshot pinned coordinates before stepping force-directed simulation
    const pinnedCoords = new Map<string, { x: number; y: number; z: number }>();
    for (const [id, vis] of this.visuals.entries()) {
      if (vis.pinned) {
        const fn = this.forceMap.get(id);
        if (fn) pinnedCoords.set(id, { x: fn.x, y: fn.y, z: fn.z });
      }
    }

    if (this.forceNodes.length > 0) {
      stepForceLayout(this.forceNodes, this.edges, delta * 0.45);
      for (const [id, coord] of pinnedCoords.entries()) {
        const fn = this.forceMap.get(id);
        if (fn) {
          fn.x = coord.x;
          fn.y = coord.y;
          fn.z = coord.z;
          fn.vx = 0;
          fn.vy = 0;
          fn.vz = 0;
        }
      }
    }

    for (const fn of this.forceNodes) {
      const vis = this.visuals.get(fn.id);
      if (!vis) continue;

      const isGrabbed = vis.grabbedByHand !== null;
      const bob = isGrabbed ? 0 : Math.sin(elapsed * 1.15 + fn.x * 1.3 + fn.z) * 0.05;
      vis.group.position.set(fn.x, fn.y + bob, fn.z);

      // Spring materialization + highlight scale
      vis.spawnProgress = THREE.MathUtils.damp(vis.spawnProgress, 1, 5.2, delta);
      const isSelected = vis.id === this.selectedId;
      const isHovered = vis.id === this.hoveredId;
      const isRetrieved = this.retrievedHighlightIds.has(vis.id);
      const targetScale =
        vis.spawnProgress *
        (isGrabbed ? 1.42 : isSelected ? 1.32 : isHovered ? 1.18 : isRetrieved ? 1.14 : 1.0);
      const nextScale = THREE.MathUtils.damp(vis.group.scale.x, targetScale, 7.5, delta);
      vis.group.scale.setScalar(nextScale);

      // Only idle-spin crystal when not pinned/rotated manually by XR hand pinch
      if (!vis.pinned) {
        vis.crystal.rotation.y += delta * (isSelected ? 1.4 : 0.55);
        vis.crystal.rotation.x += delta * 0.28;
      }
      vis.halo.rotation.z -= delta * (isGrabbed ? 1.8 : 0.7);
      if (isGrabbed) {
        vis.grabRing.rotation.z += delta * 2.1;
      }

      const targetEmissive = isGrabbed
        ? 1.6
        : isSelected
          ? 1.25
          : isHovered
            ? 0.95
            : isRetrieved
              ? 0.85
              : 0.42;
      vis.crystalMat.emissiveIntensity = THREE.MathUtils.damp(
        vis.crystalMat.emissiveIntensity,
        targetEmissive,
        6,
        delta,
      );
      vis.haloMat.opacity = isGrabbed || isSelected || isHovered ? 0.9 : 0.45;
      const emphasized = isGrabbed || isSelected || isHovered;
      const targetSpriteW = emphasized ? 1.44 : 1.16;
      const targetSpriteH = emphasized ? 0.32 : 0.26;
      vis.sprite.scale.x = THREE.MathUtils.damp(vis.sprite.scale.x, targetSpriteW, 7.5, delta);
      vis.sprite.scale.y = THREE.MathUtils.damp(vis.sprite.scale.y, targetSpriteH, 7.5, delta);
      vis.spriteMat.opacity = THREE.MathUtils.damp(
        vis.spriteMat.opacity,
        emphasized ? 1.0 : 0.78,
        7.5,
        delta,
      );
    }

    this.rebuildEdgePositions();

    // Update animated assimilation tether beams
    for (let i = this.tethers.length - 1; i >= 0; i--) {
      const tether = this.tethers[i];
      tether.age += delta;
      const vis = this.visuals.get(tether.nodeId);
      if (!vis || tether.age >= tether.duration) {
        this.group.remove(tether.line);
        tether.geometry.dispose();
        tether.material.dispose();
        this.tethers.splice(i, 1);
        continue;
      }

      const drawProgress = Math.min(1, tether.age / 0.55);
      const fadeProgress =
        tether.age > tether.duration * 0.55
          ? 1 - (tether.age - tether.duration * 0.55) / (tether.duration * 0.45)
          : 1;
      tether.material.opacity = Math.max(0, fadeProgress * 0.92);

      const pts = computeTetherCurvePoints(
        CORE_ORIGIN,
        {
          x: vis.group.position.x,
          y: vis.group.position.y,
          z: vis.group.position.z,
        },
        24,
        drawProgress,
      );
      const attr = tether.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let p = 0; p < pts.length; p++) {
        attr.setXYZ(p, pts[p].x, pts[p].y, pts[p].z);
      }
      attr.needsUpdate = true;
    }
  }

  private disposeNodeVisual(vis: NodeVisual): void {
    vis.crystalMat.dispose();
    vis.haloMat.dispose();
    vis.grabRingMat.dispose();
    vis.spriteMat.map?.dispose();
    vis.spriteMat.dispose();
    (vis.hitProxy.material as THREE.Material).dispose();
  }

  public dispose(): void {
    for (const vis of this.visuals.values()) {
      this.disposeNodeVisual(vis);
    }
    this.visuals.clear();
    for (const t of this.tethers) {
      t.geometry.dispose();
      t.material.dispose();
    }
    this.tethers.length = 0;
    this.crystalGeo.dispose();
    this.haloGeo.dispose();
    this.grabRingGeo.dispose();
    this.hitProxyGeo.dispose();
    this.edgeGeometry.dispose();
    this.edgeMaterial.dispose();
  }
}
