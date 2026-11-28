import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { XRHandModelFactory } from 'three/addons/webxr/XRHandModelFactory.js';
import type {
  CameraPreset,
  ChatMessage,
  CognitiveState,
  EvolutionLogEntry,
  MemoryEdge,
  MemoryNode,
  PersonaRule,
  VoicePhase,
} from '../shared/types';
import { createCentralCoreRig, type CentralCoreRig } from './coreEntity';
import { SpatialMemoryConstellation } from './memoryConstellation';
import { renderEvolutionPanelCanvas, renderTranscriptPanelCanvas } from './textures';
import {
  computeBimanualGestureDelta,
  evaluatePinchState,
} from './xrPinchMath';

export interface SpatialCapabilities {
  rendererBackend: 'WebGL 2 (WebGPU Ready)' | 'WebGL 2' | 'Software WebGL';
  webgpuDetected: boolean;
  vrSupported: boolean;
  arSupported: boolean;
  isSoftwareGl: boolean;
}

export interface XRHandTelemetry {
  connectedHands: number;
  activePinches: number;
  grabbedMemoryId: string | null;
  bimanualActive: boolean;
  pinnedCount: number;
}

export interface SpatialSceneCallbacks {
  onSelectMemory: (memoryId: string | null) => void;
  onCapabilities: (caps: SpatialCapabilities) => void;
  onXrSessionChange: (mode: 'none' | 'immersive-vr' | 'immersive-ar') => void;
  onHandTelemetry?: (telemetry: XRHandTelemetry) => void;
}

interface XRHandSlot {
  index: number;
  controller: THREE.XRTargetRaySpace;
  hand: THREE.XRHandSpace;
  rayLine: THREE.Line;
  pinchCursor: THREE.Mesh;
  pinchCursorMat: THREE.MeshBasicMaterial;
  connected: boolean;
  hasHandJoints: boolean;
  isPinching: boolean;
  grabbedMemoryId: string | null;
  pinchWorldPos: THREE.Vector3;
  pinchWorldQuat: THREE.Quaternion;
  prevBimanualPos: THREE.Vector3;
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  overview: { pos: [0, 2.25, 7.65], target: [0, -0.05, 0] },
  core: { pos: [0, 0.95, 3.65], target: [0, 0.42, 0] },
  constellation: { pos: [0, 5.4, 7.8], target: [0, 0.35, 0] },
  console: { pos: [0, 1.35, 5.1], target: [0, 0.55, -0.4] },
};

// Reusable scratch math objects (zero GC churn inside animation loop)
const _scratchTargetPos = new THREE.Vector3();
const _scratchLookAt = new THREE.Vector3();
const _scratchNodePos = new THREE.Vector3();
const _scratchRayMatrix = new THREE.Matrix4();
const _scratchThumbPos = new THREE.Vector3();
const _scratchIndexPos = new THREE.Vector3();
const _scratchDragPlane = new THREE.Plane();
const _scratchPlaneHit = new THREE.Vector3();
const _scratchCamDir = new THREE.Vector3();
const _scratchDesktopQuat = new THREE.Quaternion();
const _scratchAxisY = new THREE.Vector3(0, 1, 0);
const _scratchAxisX = new THREE.Vector3(1, 0, 0);

function detectSoftwareWebGL(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export class SpatialSceneController {
  private container: HTMLElement;
  private callbacks: SpatialSceneCallbacks;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private coreRig: CentralCoreRig;
  private constellation: SpatialMemoryConstellation;

  private isSoftwareGl: boolean;
  private frameId: number = 0;
  private disposed: boolean = false;
  private lastFrameMs: number = performance.now();
  private elapsed: number = 0;
  private cognitiveState: CognitiveState = 'idle';
  private voicePhase: VoicePhase = 'silent';

  // Camera damping transition state
  private cameraTransitionActive = false;
  private desiredCamPos = new THREE.Vector3(0, 2.25, 7.65);
  private desiredCamTarget = new THREE.Vector3(0, -0.05, 0);

  // Raycasting & desktop node drag fallback (Shift+Drag moves/rotates a memory node on desktop)
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private lastHoverCheck = 0;
  private pointerDownPos = { x: 0, y: 0 };
  private desktopDraggedNodeId: string | null = null;
  private desktopDragAngleY = 0;
  private desktopDragAngleX = 0;

  // XR Hand-tracking controllers & bimanual state
  private handSlots: XRHandSlot[] = [];
  private bimanualActive = false;
  private lastTelemetryJson = '';

  // Floating curved 3D spatial console meshes
  private panelsGroup = new THREE.Group();
  private transcriptCanvas: HTMLCanvasElement;
  private transcriptTexture: THREE.CanvasTexture;
  private evolutionCanvas: HTMLCanvasElement;
  private evolutionTexture: THREE.CanvasTexture;
  private panelGeometries: THREE.BufferGeometry[] = [];
  private panelMaterials: THREE.Material[] = [];

  // WebXR state
  private activeXrSession: XRSession | null = null;
  private xrMode: 'none' | 'immersive-vr' | 'immersive-ar' = 'none';
  private bgColor = new THREE.Color('#07090e');
  private fog = new THREE.FogExp2(0x07090e, 0.032);
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;

  constructor(container: HTMLElement, callbacks: SpatialSceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.isSoftwareGl = detectSoftwareWebGL();

    this.scene = new THREE.Scene();
    this.scene.background = this.bgColor;
    this.scene.fog = this.fog;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);

    this.camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 80);
    this.camera.position.set(0, 2.25, 7.65);

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2),
    );
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.xr.enabled = true;

    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.setAttribute('data-testid', 'spatial-webgl-canvas');
    container.appendChild(this.renderer.domElement);

    // Mandatory studio environment map on every device
    const pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this.envRenderTarget = pmremGenerator.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    pmremGenerator.dispose();

    // Warm/Cool 3-point architectural lighting rig
    const hemiLight = new THREE.HemisphereLight(0x88b4f4, 0x0c1220, 0.85);
    this.scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffe7cc, 1.85);
    keyLight.position.set(5.5, 8.5, 5.2);
    if (!this.isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(1024, 1024);
      keyLight.shadow.camera.near = 1;
      keyLight.shadow.camera.far = 24;
      keyLight.shadow.camera.left = -6;
      keyLight.shadow.camera.right = 6;
      keyLight.shadow.camera.top = 6;
      keyLight.shadow.camera.bottom = -6;
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.02;
    }
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.95);
    rimLight.position.set(-6.0, 3.2, -5.5);
    this.scene.add(rimLight);

    // Desktop OrbitControls fallback
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, -0.05, 0);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 2.4;
    this.controls.maxDistance = 14.5;
    this.controls.maxPolarAngle = Math.PI * 0.56;
    this.controls.addEventListener('start', this.handleControlsStart);

    // Central AI Core & Pedestal
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.coreRig = createCentralCoreRig(maxAniso);
    this.scene.add(this.coreRig.pedestalGroup);
    this.scene.add(this.coreRig.group);

    // 3D Force-Directed Spatial Memory Constellation
    this.constellation = new SpatialMemoryConstellation();
    this.scene.add(this.constellation.group);

    // Floating Curved 3D Spatial Console Arc Panels (for immersive VR/AR & depth)
    this.transcriptCanvas = document.createElement('canvas');
    this.transcriptCanvas.width = 1024;
    this.transcriptCanvas.height = 640;
    this.transcriptTexture = new THREE.CanvasTexture(this.transcriptCanvas);
    this.transcriptTexture.colorSpace = THREE.SRGBColorSpace;
    this.transcriptTexture.anisotropy = Math.min(8, maxAniso);

    this.evolutionCanvas = document.createElement('canvas');
    this.evolutionCanvas.width = 1024;
    this.evolutionCanvas.height = 640;
    this.evolutionTexture = new THREE.CanvasTexture(this.evolutionCanvas);
    this.evolutionTexture.colorSpace = THREE.SRGBColorSpace;
    this.evolutionTexture.anisotropy = Math.min(8, maxAniso);

    this.buildCurvedSpatialPanels();
    this.scene.add(this.panelsGroup);

    // Subtle atmospheric observatory star/dust ring
    this.buildAmbientStarRing();

    // Native WebXR 6DoF Controllers & Hand-Tracking Pinch Gesture Setup
    this.setupWebXRHandControllers();

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    this.bindEvents();
    void this.probeCapabilities();
    this.startLoop();
  }

  private buildCurvedSpatialPanels(): void {
    const createArcPanel = (
      texture: THREE.CanvasTexture,
      angleY: number,
      posX: number,
      posZ: number,
    ): THREE.Group => {
      const holder = new THREE.Group();
      const radius = 5.4;
      const arcAngle = 0.44;
      const height = 1.52;
      const geo = new THREE.CylinderGeometry(
        radius,
        radius,
        height,
        24,
        1,
        true,
        Math.PI - arcAngle / 2,
        arcAngle,
      );
      geo.scale(-1, 1, 1);

      const mat = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        opacity: 0.92,
        side: THREE.DoubleSide,
        depthWrite: false,
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.z = radius;
      holder.add(mesh);

      holder.position.set(posX, 0.88, posZ);
      holder.rotation.y = angleY;

      this.panelGeometries.push(geo);
      this.panelMaterials.push(mat);
      return holder;
    };

    const leftTranscriptArc = createArcPanel(this.transcriptTexture, 0.58, -4.35, -1.35);
    const rightEvolutionArc = createArcPanel(this.evolutionTexture, -0.58, 4.35, -1.35);
    this.panelsGroup.add(leftTranscriptArc, rightEvolutionArc);
  }

  private buildAmbientStarRing(): void {
    const count = 180;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2;
      const radius = 9.5 + ((i * 29) % 100) * 0.08;
      const y = -1.2 + ((i * 53) % 100) * 0.095;
      positions[i * 3] = Math.cos(angle) * radius;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = Math.sin(angle) * radius;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x94a3b8,
      size: 0.055,
      transparent: true,
      opacity: 0.35,
      depthWrite: false,
    });
    const points = new THREE.Points(geo, mat);
    this.scene.add(points);
    this.panelGeometries.push(geo);
    this.panelMaterials.push(mat);
  }

  /**
   * Configures both 6DoF WebXR controllers and XR hand-tracking controllers with
   * full connected/disconnected, pinchstart/pinchend, and selectstart/selectend event listeners
   * for selecting, moving, and rotating constellation memory nodes.
   */
  private setupWebXRHandControllers(): void {
    const handModelFactory = new XRHandModelFactory();
    const rayGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, -6),
    ]);
    const cursorGeo = new THREE.SphereGeometry(0.018, 12, 12);
    this.panelGeometries.push(rayGeo, cursorGeo);

    for (let i = 0; i < 2; i++) {
      const controller = this.renderer.xr.getController(i);
      const rayMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.65,
      });
      const rayLine = new THREE.Line(rayGeo, rayMat);
      rayLine.visible = false;
      controller.add(rayLine);
      this.scene.add(controller);

      const hand = this.renderer.xr.getHand(i);
      hand.add(handModelFactory.createHandModel(hand, 'mesh'));
      this.scene.add(hand);

      const pinchCursorMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.85,
      });
      const pinchCursor = new THREE.Mesh(cursorGeo, pinchCursorMat);
      pinchCursor.visible = false;
      this.scene.add(pinchCursor);

      this.panelMaterials.push(rayMat, pinchCursorMat);

      const slot: XRHandSlot = {
        index: i,
        controller,
        hand,
        rayLine,
        pinchCursor,
        pinchCursorMat,
        connected: false,
        hasHandJoints: false,
        isPinching: false,
        grabbedMemoryId: null,
        pinchWorldPos: new THREE.Vector3(),
        pinchWorldQuat: new THREE.Quaternion(),
        prevBimanualPos: new THREE.Vector3(),
      };
      this.handSlots.push(slot);

      // XR Hand & Controller connection listeners
      const onConnected = (event: { data?: XRInputSource }) => {
        slot.connected = true;
        slot.hasHandJoints = Boolean(event.data?.hand);
        slot.rayLine.visible = true;
        this.emitHandTelemetry();
      };
      const onDisconnected = () => {
        slot.connected = false;
        slot.hasHandJoints = false;
        slot.rayLine.visible = false;
        slot.pinchCursor.visible = false;
        this.handlePinchEnd(slot);
        this.emitHandTelemetry();
      };

      controller.addEventListener('connected', onConnected as THREE.EventListener<unknown, 'connected', THREE.XRTargetRaySpace>);
      controller.addEventListener('disconnected', onDisconnected);
      hand.addEventListener('connected', onConnected as THREE.EventListener<unknown, 'connected', THREE.XRHandSpace>);
      hand.addEventListener('disconnected', onDisconnected);

      // Native XR Hand-Tracking pinchstart / pinchend gesture listeners
      hand.addEventListener('pinchstart', () => {
        this.updateHandSlotPose(slot);
        this.handlePinchStart(slot);
      });
      hand.addEventListener('pinchend', () => {
        this.handlePinchEnd(slot);
      });

      // 6DoF XR Controller trigger selectstart / selectend listeners (unified grab/move/rotate)
      controller.addEventListener('selectstart', () => {
        this.updateHandSlotPose(slot);
        this.handlePinchStart(slot);
      });
      controller.addEventListener('selectend', () => {
        this.handlePinchEnd(slot);
      });
    }
  }

  /**
   * Reads thumb-tip / index-finger-tip XR hand joints (or controller world pose) to update
   * pinch position, orientation, visual reticle, and joint-distance pinch hysteresis.
   */
  private updateHandSlotPose(slot: XRHandSlot): void {
    const joints = slot.hand.joints as Record<string, THREE.Object3D | undefined> | undefined;
    const thumbTip = joints?.['thumb-tip'];
    const indexTip = joints?.['index-finger-tip'];
    const wrist = joints?.['wrist'];

    if (thumbTip && indexTip && thumbTip.visible && indexTip.visible) {
      thumbTip.getWorldPosition(_scratchThumbPos);
      indexTip.getWorldPosition(_scratchIndexPos);

      const snapshot = evaluatePinchState(
        { x: _scratchThumbPos.x, y: _scratchThumbPos.y, z: _scratchThumbPos.z },
        { x: _scratchIndexPos.x, y: _scratchIndexPos.y, z: _scratchIndexPos.z },
        slot.isPinching,
      );

      slot.pinchWorldPos.set(snapshot.midpoint.x, snapshot.midpoint.y, snapshot.midpoint.z);
      if (wrist && wrist.visible) {
        wrist.getWorldQuaternion(slot.pinchWorldQuat);
      } else {
        indexTip.getWorldQuaternion(slot.pinchWorldQuat);
      }

      slot.pinchCursor.visible = true;
      slot.pinchCursor.position.copy(slot.pinchWorldPos);
      slot.pinchCursor.scale.setScalar(snapshot.isPinching ? 0.65 : 1.0);
      slot.pinchCursorMat.color.setHex(snapshot.isPinching ? 0xf59e0b : 0x38bdf8);

      // Joint-level hysteresis trigger in case runtime doesn't emit synthetic pinchstart/pinchend
      if (snapshot.isPinching && !slot.isPinching) {
        this.handlePinchStart(slot);
      } else if (!snapshot.isPinching && slot.isPinching) {
        this.handlePinchEnd(slot);
      }
      return;
    }

    // Fallback to 6DoF controller target ray pose
    slot.controller.getWorldPosition(slot.pinchWorldPos);
    slot.controller.getWorldQuaternion(slot.pinchWorldQuat);
  }

  /**
   * Selects and grabs a memory node via direct near-field hand pinch OR far-field raycast pinch.
   * When both hands pinch without individual node holds, engages bimanual constellation rotation/scale.
   */
  private handlePinchStart(slot: XRHandSlot): void {
    if (slot.isPinching) return;
    slot.isPinching = true;

    // 1. Try direct near-field hand pinch grab first (within 0.48m of node crystal)
    let pickedMemoryId = this.constellation.findClosestNode(slot.pinchWorldPos, 0.48);

    // 2. Fallback to far-field raycast along controller/hand target ray
    if (!pickedMemoryId) {
      const raySource = slot.controller;
      _scratchRayMatrix.identity().extractRotation(raySource.matrixWorld);
      this.raycaster.ray.origin.setFromMatrixPosition(raySource.matrixWorld);
      this.raycaster.ray.direction.set(0, 0, -1).applyMatrix4(_scratchRayMatrix);

      const hits = this.raycaster.intersectObjects(this.constellation.interactables, false);
      if (hits.length > 0) {
        pickedMemoryId = (hits[0].object.userData.memoryId as string | undefined) ?? null;
      }
    }

    if (pickedMemoryId) {
      const grabbed = this.constellation.beginNodeGrab(
        pickedMemoryId,
        slot.index,
        slot.pinchWorldPos,
        slot.pinchWorldQuat,
      );
      if (grabbed) {
        slot.grabbedMemoryId = pickedMemoryId;
        this.callbacks.onSelectMemory(pickedMemoryId);
      }
    }

    // Check for bimanual two-hand pinch gesture
    const [left, right] = this.handSlots;
    if (left && right && left.isPinching && right.isPinching) {
      if (!left.grabbedMemoryId && !right.grabbedMemoryId) {
        this.bimanualActive = true;
        left.prevBimanualPos.copy(left.pinchWorldPos);
        right.prevBimanualPos.copy(right.pinchWorldPos);
      }
    }

    this.emitHandTelemetry();
  }

  private handlePinchEnd(slot: XRHandSlot): void {
    if (!slot.isPinching && !slot.grabbedMemoryId) return;
    slot.isPinching = false;

    if (slot.grabbedMemoryId) {
      this.constellation.endNodeGrab(slot.grabbedMemoryId);
      slot.grabbedMemoryId = null;
    }

    this.bimanualActive = false;
    this.emitHandTelemetry();
  }

  private updateXRHandInteractions(): void {
    if (this.xrMode === 'none') return;

    for (const slot of this.handSlots) {
      if (!slot.connected) continue;
      this.updateHandSlotPose(slot);

      if (slot.isPinching && slot.grabbedMemoryId) {
        this.constellation.updateNodeGrab(
          slot.grabbedMemoryId,
          slot.pinchWorldPos,
          slot.pinchWorldQuat,
        );
      }
    }

    // Two-hand pinch constellation rotation & scaling
    const [left, right] = this.handSlots;
    if (this.bimanualActive && left?.isPinching && right?.isPinching) {
      const delta = computeBimanualGestureDelta(
        { x: left.prevBimanualPos.x, y: left.prevBimanualPos.y, z: left.prevBimanualPos.z },
        { x: right.prevBimanualPos.x, y: right.prevBimanualPos.y, z: right.prevBimanualPos.z },
        { x: left.pinchWorldPos.x, y: left.pinchWorldPos.y, z: left.pinchWorldPos.z },
        { x: right.pinchWorldPos.x, y: right.pinchWorldPos.y, z: right.pinchWorldPos.z },
      );
      this.constellation.applyConstellationGesture(
        delta.deltaYaw,
        delta.deltaPitch,
        delta.scaleRatio,
      );
      left.prevBimanualPos.copy(left.pinchWorldPos);
      right.prevBimanualPos.copy(right.pinchWorldPos);
    }
  }

  private emitHandTelemetry(): void {
    if (!this.callbacks.onHandTelemetry) return;
    const connectedHands = this.handSlots.filter((s) => s.connected).length;
    const activePinches = this.handSlots.filter((s) => s.isPinching).length;
    const grabbedMemoryId =
      this.handSlots.find((s) => s.grabbedMemoryId)?.grabbedMemoryId ??
      this.desktopDraggedNodeId;
    const telemetry: XRHandTelemetry = {
      connectedHands,
      activePinches,
      grabbedMemoryId,
      bimanualActive: this.bimanualActive,
      pinnedCount: this.constellation.getPinnedCount(),
    };
    const serialized = JSON.stringify(telemetry);
    if (serialized !== this.lastTelemetryJson) {
      this.lastTelemetryJson = serialized;
      this.callbacks.onHandTelemetry(telemetry);
    }
  }

  private async probeCapabilities(): Promise<void> {
    const webgpuDetected = typeof navigator !== 'undefined' && 'gpu' in navigator;
    let vrSupported = false;
    let arSupported = false;

    const xr = (navigator as Navigator & { xr?: XRSystem }).xr;
    if (xr && typeof xr.isSessionSupported === 'function') {
      try {
        vrSupported = await xr.isSessionSupported('immersive-vr');
      } catch {
        vrSupported = false;
      }
      try {
        arSupported = await xr.isSessionSupported('immersive-ar');
      } catch {
        arSupported = false;
      }
    }

    const rendererBackend: SpatialCapabilities['rendererBackend'] = this.isSoftwareGl
      ? 'Software WebGL'
      : webgpuDetected
        ? 'WebGL 2 (WebGPU Ready)'
        : 'WebGL 2';

    this.callbacks.onCapabilities({
      rendererBackend,
      webgpuDetected,
      vrSupported,
      arSupported,
      isSoftwareGl: this.isSoftwareGl,
    });
  }

  public async toggleXRSession(mode: 'immersive-vr' | 'immersive-ar'): Promise<string | null> {
    if (this.activeXrSession) {
      await this.activeXrSession.end();
      return null;
    }

    const xr = (navigator as Navigator & { xr?: XRSystem }).xr;
    if (!xr) {
      return 'WebXR headset API is not available in this desktop browser. Use OrbitControls or Shift+Drag any node to move and rotate it.';
    }

    try {
      const supported = await xr.isSessionSupported(mode);
      if (!supported) {
        return `${mode === 'immersive-ar' ? 'AR passthrough' : 'VR'} session is not supported on this device. Desktop Shift+Drag node manipulation remains active.`;
      }

      const session = await xr.requestSession(mode, {
        optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'],
      });
      this.activeXrSession = session;
      this.xrMode = mode;

      if (mode === 'immersive-ar') {
        this.scene.background = null;
        this.scene.fog = null;
        this.renderer.setClearAlpha(0);
      }

      session.addEventListener('end', () => {
        this.activeXrSession = null;
        this.xrMode = 'none';
        this.scene.background = this.bgColor;
        this.scene.fog = this.fog;
        this.renderer.setClearAlpha(1);
        for (const slot of this.handSlots) {
          this.handlePinchEnd(slot);
          slot.connected = false;
          slot.rayLine.visible = false;
          slot.pinchCursor.visible = false;
        }
        this.callbacks.onXrSessionChange('none');
        this.emitHandTelemetry();
      });

      await this.renderer.xr.setSession(session);
      this.callbacks.onXrSessionChange(mode);
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : 'Unable to start WebXR session.';
    }
  }

  public resetConstellationLayout(): void {
    this.constellation.resetSpatialArrangement();
    this.emitHandTelemetry();
  }

  public setCognitiveState(state: CognitiveState): void {
    this.cognitiveState = state;
  }

  public setVoicePhase(phase: VoicePhase): void {
    this.voicePhase = phase;
  }

  public pulseSpeechBoundary(): void {
    this.coreRig.triggerSpeechImpulse();
  }

  public syncConstellation(
    memories: MemoryNode[],
    edges: MemoryEdge[],
    animateNew: boolean = true,
  ): void {
    this.constellation.syncData(memories, edges, animateNew);
  }

  public pulseRetrievedMemories(ids: string[]): void {
    this.constellation.pulseRetrievedMemories(ids);
  }

  public setSelectedMemory(memoryId: string | null, focusCamera: boolean = false): void {
    this.constellation.setSelectedNode(memoryId);
    if (
      focusCamera &&
      memoryId &&
      this.constellation.getNodeWorldPosition(memoryId, _scratchNodePos)
    ) {
      _scratchLookAt.copy(_scratchNodePos);
      const radial = _scratchTargetPos.copy(_scratchNodePos).normalize();
      if (radial.lengthSq() < 0.01) radial.set(0, 0, 1);
      this.desiredCamTarget.copy(_scratchLookAt);
      this.desiredCamPos.copy(_scratchLookAt).addScaledVector(radial, 2.85);
      this.desiredCamPos.y = Math.max(0.4, this.desiredCamPos.y + 0.45);
      this.cameraTransitionActive = true;
    }
  }

  public setCameraPreset(preset: CameraPreset): void {
    const cfg = CAMERA_PRESETS[preset];
    if (!cfg) return;
    this.desiredCamPos.set(...cfg.pos);
    this.desiredCamTarget.set(...cfg.target);
    this.cameraTransitionActive = true;
  }

  public setSpatialPanelsVisible(visible: boolean): void {
    this.panelsGroup.visible = visible;
  }

  public updateSpatialPanels(
    messages: ChatMessage[],
    streamingText: string,
    cognitiveState: CognitiveState,
    evolutionLog: EvolutionLogEntry[],
    rules: PersonaRule[],
  ): void {
    renderTranscriptPanelCanvas(
      this.transcriptCanvas,
      messages,
      streamingText,
      cognitiveState,
    );
    this.transcriptTexture.needsUpdate = true;

    renderEvolutionPanelCanvas(this.evolutionCanvas, evolutionLog, rules);
    this.evolutionTexture.needsUpdate = true;
  }

  private handleControlsStart = (): void => {
    this.cameraTransitionActive = false;
  };

  private handleResize = (): void => {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 320);
    const height = Math.max(this.container.clientHeight, 240);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  };

  private updatePointerFromEvent(e: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private handlePointerMove = (e: PointerEvent): void => {
    // Desktop Shift+Drag simulated pinch move + rotate fallback
    if (this.desktopDraggedNodeId) {
      this.updatePointerFromEvent(e);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      if (this.raycaster.ray.intersectPlane(_scratchDragPlane, _scratchPlaneHit)) {
        this.desktopDragAngleY += e.movementX * 0.012;
        this.desktopDragAngleX += e.movementY * 0.012;
        _scratchDesktopQuat
          .setFromAxisAngle(_scratchAxisY, this.desktopDragAngleY)
          .multiply(
            new THREE.Quaternion().setFromAxisAngle(_scratchAxisX, this.desktopDragAngleX),
          );
        this.constellation.updateNodeGrab(
          this.desktopDraggedNodeId,
          _scratchPlaneHit,
          _scratchDesktopQuat,
        );
      }
      return;
    }

    const now = performance.now();
    if (now - this.lastHoverCheck < 55) return;
    this.lastHoverCheck = now;

    this.updatePointerFromEvent(e);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.constellation.interactables, false);
    if (hits.length > 0) {
      const memoryId = hits[0].object.userData.memoryId as string | undefined;
      this.constellation.setHoveredNode(memoryId ?? null);
      this.renderer.domElement.style.cursor = e.shiftKey ? 'grabbing' : 'pointer';
    } else {
      this.constellation.setHoveredNode(null);
      this.renderer.domElement.style.cursor = 'grab';
    }
  };

  private handlePointerDown = (e: PointerEvent): void => {
    this.pointerDownPos.x = e.clientX;
    this.pointerDownPos.y = e.clientY;

    // Desktop pinch-grab simulation when holding Shift over a memory node
    if (e.shiftKey) {
      this.updatePointerFromEvent(e);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.constellation.interactables, false);
      if (hits.length > 0) {
        const memoryId = hits[0].object.userData.memoryId as string | undefined;
        if (memoryId && this.constellation.getNodeWorldPosition(memoryId, _scratchNodePos)) {
          this.camera.getWorldDirection(_scratchCamDir);
          _scratchDragPlane.setFromNormalAndCoplanarPoint(_scratchCamDir, _scratchNodePos);
          this.desktopDragAngleY = 0;
          this.desktopDragAngleX = 0;
          _scratchDesktopQuat.identity();
          this.constellation.beginNodeGrab(memoryId, -1, _scratchNodePos, _scratchDesktopQuat);
          this.desktopDraggedNodeId = memoryId;
          this.controls.enabled = false;
          this.callbacks.onSelectMemory(memoryId);
          this.emitHandTelemetry();
        }
      }
    }
  };

  private handlePointerUp = (e: PointerEvent): void => {
    if (this.desktopDraggedNodeId) {
      this.constellation.endNodeGrab(this.desktopDraggedNodeId);
      this.desktopDraggedNodeId = null;
      this.controls.enabled = true;
      this.emitHandTelemetry();
      return;
    }

    const dist = Math.hypot(
      e.clientX - this.pointerDownPos.x,
      e.clientY - this.pointerDownPos.y,
    );
    if (dist > 6) return;

    this.updatePointerFromEvent(e);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.constellation.interactables, false);
    if (hits.length > 0) {
      const memoryId = hits[0].object.userData.memoryId as string | undefined;
      if (memoryId) {
        this.callbacks.onSelectMemory(memoryId);
      }
    }
  };

  private handleContextLost = (e: Event): void => {
    e.preventDefault();
    cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);
  };

  private handleContextRestored = (): void => {
    if (!this.disposed) {
      this.startLoop();
    }
  };

  private bindEvents(): void {
    window.addEventListener('resize', this.handleResize);
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointermove', this.handlePointerMove);
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('pointerup', this.handlePointerUp);
    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
  }

  private renderFrame(): void {
    const now = performance.now();
    const rawDelta = (now - this.lastFrameMs) / 1000;
    this.lastFrameMs = now;
    const delta = Math.min(Math.max(rawDelta, 0.001), 0.1);
    this.elapsed += delta;

    if (this.cameraTransitionActive && this.xrMode === 'none') {
      const factor = 1 - Math.exp(-4.8 * delta);
      this.camera.position.lerp(this.desiredCamPos, factor);
      this.controls.target.lerp(this.desiredCamTarget, factor);
      if (
        this.camera.position.distanceToSquared(this.desiredCamPos) < 0.0008 &&
        this.controls.target.distanceToSquared(this.desiredCamTarget) < 0.0008
      ) {
        this.camera.position.copy(this.desiredCamPos);
        this.controls.target.copy(this.desiredCamTarget);
        this.cameraTransitionActive = false;
      }
    }

    if (this.xrMode === 'none') {
      this.controls.update();
    } else {
      this.updateXRHandInteractions();
    }

    this.coreRig.update(this.elapsed, delta, this.cognitiveState, this.voicePhase);
    this.constellation.update(this.elapsed, delta);
    this.renderer.render(this.scene, this.camera);
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (!gl || typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 85);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const status = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (status === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 80);
      }
    };
    this.frameId = window.setTimeout(poll, 5);
  }

  private startLoop(): void {
    if (this.isSoftwareGl) {
      const tickSoftware = () => {
        if (this.disposed) return;
        this.renderFrame();
        this.afterDraw(tickSoftware);
      };
      tickSoftware();
    } else {
      this.renderer.setAnimationLoop(() => {
        if (this.disposed) return;
        this.renderFrame();
      });
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    cancelAnimationFrame(this.frameId);
    window.clearTimeout(this.frameId);

    window.removeEventListener('resize', this.handleResize);
    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointermove', this.handlePointerMove);
    canvas.removeEventListener('pointerdown', this.handlePointerDown);
    canvas.removeEventListener('pointerup', this.handlePointerUp);
    canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);

    this.controls.removeEventListener('start', this.handleControlsStart);
    this.controls.dispose();
    this.coreRig.dispose();
    this.constellation.dispose();
    this.transcriptTexture.dispose();
    this.evolutionTexture.dispose();
    this.envRenderTarget?.dispose();
    for (const g of this.panelGeometries) g.dispose();
    for (const m of this.panelMaterials) m.dispose();

    this.renderer.dispose();
    if (canvas.parentElement === this.container) {
      this.container.removeChild(canvas);
    }
  }
}
