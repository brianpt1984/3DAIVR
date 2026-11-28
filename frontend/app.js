/**
 * Standalone Three.js r187+ WebXR/WebGPU spatial client for the FastAPI + LangGraph backend.
 * Features: Reactive AI Core, 3D Spatial Memory Constellation, Curved 3D Console Panels,
 * WebXR VR/AR passthrough, and 6DoF XR Hand-Tracking pinch gestures to select, move, and rotate nodes.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { XRHandModelFactory } from 'three/addons/webxr/XRHandModelFactory.js';

const CATEGORY_COLORS = {
  preference: 0x38bdf8,
  fact: 0x818cf8,
  correction: 0xf43f5e,
  insight: 0x10b981,
  rule: 0xf59e0b,
};

const STATE_COLORS = {
  idle: 0x38bdf8,
  retrieving_memory: 0x818cf8,
  generating: 0xf59e0b,
  evaluating: 0x10b981,
  self_improving: 0xf43f5e,
};

const container = document.getElementById('viewport');
const statusMeta = document.getElementById('status-meta');
const transcriptEl = document.getElementById('transcript');
const promptForm = document.getElementById('prompt-form');
const promptInput = document.getElementById('prompt-input');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07090e);
scene.fog = new THREE.FogExp2(0x07090e, 0.032);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 80);
camera.position.set(0, 2.2, 6.8);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.xr.enabled = true;
container.appendChild(renderer.domElement);

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
pmrem.dispose();

scene.add(new THREE.HemisphereLight(0x88b4f4, 0x0c1220, 0.85));
const keyLight = new THREE.DirectionalLight(0xffe7cc, 1.8);
keyLight.position.set(5, 8, 5);
scene.add(keyLight);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0.4, 0);

// Central AI Core
const coreGroup = new THREE.Group();
coreGroup.position.set(0, 0.5, 0);
const coreMat = new THREE.MeshStandardMaterial({
  color: 0x0e3b5e,
  emissive: new THREE.Color(0x38bdf8),
  emissiveIntensity: 0.9,
  metalness: 0.65,
  roughness: 0.22,
});
const coreMesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.72, 3), coreMat);
coreGroup.add(coreMesh);
const gimbalRing = new THREE.Mesh(
  new THREE.TorusGeometry(1.32, 0.03, 14, 64),
  new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.9, roughness: 0.22 }),
);
gimbalRing.rotation.x = Math.PI * 0.5;
coreGroup.add(gimbalRing);
scene.add(coreGroup);

// Spatial Memory Constellation
const constellationGroup = new THREE.Group();
scene.add(constellationGroup);
const nodeVisuals = new Map();
const interactables = [];

function syncConstellation(memories) {
  memories.forEach((mem, idx) => {
    if (nodeVisuals.has(mem.id)) return;
    const angle = (idx / Math.max(1, memories.length)) * Math.PI * 2;
    const radius = 3.2 + (idx % 3) * 0.45;
    const group = new THREE.Group();
    group.position.set(Math.cos(angle) * radius, 0.2 + (idx % 4) * 0.45, Math.sin(angle) * radius);

    const pivot = new THREE.Group();
    const color = CATEGORY_COLORS[mem.category] || 0x38bdf8;
    const crystal = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.18, 0),
      new THREE.MeshStandardMaterial({
        color,
        emissive: new THREE.Color(color),
        emissiveIntensity: 0.55,
        metalness: 0.6,
        roughness: 0.24,
      }),
    );
    const hitProxy = new THREE.Mesh(
      new THREE.SphereGeometry(0.36, 12, 12),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hitProxy.userData.memoryId = mem.id;

    pivot.add(crystal);
    group.add(pivot, hitProxy);
    constellationGroup.add(group);
    interactables.push(hitProxy);
    nodeVisuals.set(mem.id, { group, pivot, memory: mem, pinned: false, anchor: null });
  });
}

// XR Hand-Tracking Controllers & Pinch Manipulation (Select, Move, Rotate)
const raycaster = new THREE.Raycaster();
const handModelFactory = new XRHandModelFactory();
const handSlots = [];
let bimanualActive = false;

const _tmpMatrix = new THREE.Matrix4();
const _tmpThumb = new THREE.Vector3();
const _tmpIndex = new THREE.Vector3();
const _tmpPos = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();
const _invGroup = new THREE.Matrix4();
const _invGroupQuat = new THREE.Quaternion();

for (let i = 0; i < 2; i++) {
  const controller = renderer.xr.getController(i);
  const hand = renderer.xr.getHand(i);
  hand.add(handModelFactory.createHandModel(hand, 'mesh'));
  scene.add(controller, hand);

  const slot = {
    index: i,
    controller,
    hand,
    connected: false,
    isPinching: false,
    grabbedId: null,
    pinchPos: new THREE.Vector3(),
    pinchQuat: new THREE.Quaternion(),
    prevPos: new THREE.Vector3(),
  };
  handSlots.push(slot);

  const onConnect = () => { slot.connected = true; };
  const onDisconnect = () => { slot.connected = false; endPinch(slot); };

  controller.addEventListener('connected', onConnect);
  controller.addEventListener('disconnected', onDisconnect);
  hand.addEventListener('connected', onConnect);
  hand.addEventListener('disconnected', onDisconnect);

  hand.addEventListener('pinchstart', () => { updateHandPose(slot); startPinch(slot); });
  hand.addEventListener('pinchend', () => endPinch(slot));
  controller.addEventListener('selectstart', () => { updateHandPose(slot); startPinch(slot); });
  controller.addEventListener('selectend', () => endPinch(slot));
}

function updateHandPose(slot) {
  const thumb = slot.hand.joints?.['thumb-tip'];
  const index = slot.hand.joints?.['index-finger-tip'];
  const wrist = slot.hand.joints?.['wrist'];
  if (thumb && index && thumb.visible && index.visible) {
    thumb.getWorldPosition(_tmpThumb);
    index.getWorldPosition(_tmpIndex);
    slot.pinchPos.copy(_tmpThumb).add(_tmpIndex).multiplyScalar(0.5);
    (wrist && wrist.visible ? wrist : index).getWorldQuaternion(slot.pinchQuat);
    const dist = _tmpThumb.distanceTo(_tmpIndex);
    if (!slot.isPinching && dist <= 0.024) startPinch(slot);
    if (slot.isPinching && dist >= 0.038) endPinch(slot);
    return;
  }
  slot.controller.getWorldPosition(slot.pinchPos);
  slot.controller.getWorldQuaternion(slot.pinchQuat);
}

function startPinch(slot) {
  if (slot.isPinching) return;
  slot.isPinching = true;

  // Near-field direct grab first
  let pickedId = null;
  let minD = 0.48;
  for (const [id, vis] of nodeVisuals.entries()) {
    vis.group.getWorldPosition(_tmpPos);
    const d = _tmpPos.distanceTo(slot.pinchPos);
    if (d < minD) { minD = d; pickedId = id; }
  }

  // Far-field raycast fallback
  if (!pickedId) {
    _tmpMatrix.identity().extractRotation(slot.controller.matrixWorld);
    raycaster.ray.origin.setFromMatrixPosition(slot.controller.matrixWorld);
    raycaster.ray.direction.set(0, 0, -1).applyMatrix4(_tmpMatrix);
    const hits = raycaster.intersectObjects(interactables, false);
    if (hits.length > 0) pickedId = hits[0].object.userData.memoryId;
  }

  if (pickedId && nodeVisuals.has(pickedId)) {
    const vis = nodeVisuals.get(pickedId);
    constellationGroup.updateMatrixWorld();
    _invGroup.copy(constellationGroup.matrixWorld).invert();
    const localHandPos = slot.pinchPos.clone().applyMatrix4(_invGroup);
    constellationGroup.getWorldQuaternion(_invGroupQuat).invert();
    const localHandQuat = _invGroupQuat.clone().multiply(slot.pinchQuat);

    vis.pinned = true;
    vis.anchor = {
      offset: vis.group.position.clone().sub(localHandPos),
      handQuatInv: localHandQuat.clone().invert(),
      nodeQuat: vis.pivot.quaternion.clone(),
    };
    slot.grabbedId = pickedId;
  } else if (handSlots[0].isPinching && handSlots[1].isPinching) {
    bimanualActive = true;
    handSlots[0].prevPos.copy(handSlots[0].pinchPos);
    handSlots[1].prevPos.copy(handSlots[1].pinchPos);
  }
}

function endPinch(slot) {
  slot.isPinching = false;
  if (slot.grabbedId && nodeVisuals.has(slot.grabbedId)) {
    nodeVisuals.get(slot.grabbedId).anchor = null;
  }
  slot.grabbedId = null;
  bimanualActive = false;
}

// WebXR VR / AR Launchers
let activeSession = null;
async function toggleXR(mode) {
  if (activeSession) { await activeSession.end(); return; }
  if (!navigator.xr) { statusMeta.textContent = 'WebXR unavailable · Desktop OrbitControls active'; return; }
  const session = await navigator.xr.requestSession(mode, {
    optionalFeatures: ['local-floor', 'hand-tracking'],
  });
  activeSession = session;
  if (mode === 'immersive-ar') { scene.background = null; scene.fog = null; renderer.setClearAlpha(0); }
  session.addEventListener('end', () => {
    activeSession = null;
    scene.background = new THREE.Color(0x07090e);
    scene.fog = new THREE.FogExp2(0x07090e, 0.032);
    renderer.setClearAlpha(1);
  });
  await renderer.xr.setSession(session);
}

document.getElementById('btn-vr').addEventListener('click', () => toggleXR('immersive-vr'));
document.getElementById('btn-ar').addEventListener('click', () => toggleXR('immersive-ar'));
document.getElementById('btn-reset').addEventListener('click', () => {
  constellationGroup.rotation.set(0, 0, 0);
  constellationGroup.scale.setScalar(1);
  for (const vis of nodeVisuals.values()) { vis.pinned = false; vis.pivot.quaternion.identity(); }
});

// WebSocket Sync
const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
const ws = new WebSocket(`${proto}//${location.host}/ws/chat`);
let streamingDiv = null;

function appendLine(role, text) {
  const div = document.createElement('div');
  div.textContent = `${role}: ${text}`;
  transcriptEl.appendChild(div);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  return div;
}

// Web Speech API (Voice-to-Text & Text-to-Speech synced with 3D Core)
const micBtn = document.getElementById('btn-mic');
const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition;
let voicePhase = 'silent'; // 'silent' | 'listening' | 'speaking'
let speechPulse = 0;
let activeRecognition = null;

function speakCompanionReply(text) {
  if (!('speechSynthesis' in window) || !text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text.slice(0, 800));
  utterance.rate = 1.03;
  utterance.onstart = () => {
    voicePhase = 'speaking';
    speechPulse = 1.0;
    coreMat.emissive.setHex(0x60a5fa);
  };
  utterance.onboundary = () => {
    speechPulse = 1.0;
  };
  utterance.onend = () => {
    voicePhase = 'silent';
    coreMat.emissive.setHex(STATE_COLORS.idle);
  };
  utterance.onerror = () => {
    voicePhase = 'silent';
  };
  window.speechSynthesis.speak(utterance);
}

if (micBtn) {
  micBtn.addEventListener('click', () => {
    if (!SpeechRecognitionAPI) {
      statusMeta.textContent = 'Web Speech API recognition unavailable in this browser';
      return;
    }
    if (voicePhase === 'listening' && activeRecognition) {
      activeRecognition.stop();
      return;
    }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    const rec = new SpeechRecognitionAPI();
    rec.lang = 'en-US';
    rec.interimResults = true;
    rec.onstart = () => {
      voicePhase = 'listening';
      micBtn.textContent = 'Stop';
      coreMat.emissive.setHex(0x22d3ee);
      statusMeta.textContent = 'Listening via Web Speech API...';
    };
    rec.onresult = (event) => {
      let transcript = '';
      let isFinal = false;
      for (let i = event.resultIndex || 0; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
        if (event.results[i].isFinal) isFinal = true;
      }
      promptInput.value = transcript.trim();
      if (isFinal && transcript.trim()) {
        appendLine('You', transcript.trim());
        ws.send(JSON.stringify({ type: 'user_message', content: transcript.trim() }));
        promptInput.value = '';
      }
    };
    rec.onend = () => {
      voicePhase = 'silent';
      micBtn.textContent = 'Voice';
      coreMat.emissive.setHex(STATE_COLORS.idle);
    };
    activeRecognition = rec;
    rec.start();
  });
}

ws.onmessage = (evt) => {
  const msg = JSON.parse(evt.data);
  if (msg.type === 'init') {
    syncConstellation(msg.payload.memories || []);
    transcriptEl.textContent = '';
    (msg.payload.messages || []).slice(-4).forEach((m) => appendLine(m.role === 'user' ? 'You' : 'Aetheris', m.content));
    statusMeta.textContent = `Standby · ${(msg.payload.memories || []).length} memories`;
  } else if (msg.type === 'cognitive_state') {
    if (voicePhase === 'silent') coreMat.emissive.setHex(STATE_COLORS[msg.state] || 0x38bdf8);
    statusMeta.textContent = `${msg.state} · ${msg.detail}`;
  } else if (msg.type === 'token') {
    if (!streamingDiv) streamingDiv = appendLine('Aetheris', '');
    streamingDiv.textContent += msg.delta;
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  } else if (msg.type === 'assistant_complete') {
    streamingDiv = null;
    if (msg.message?.content) speakCompanionReply(msg.message.content);
  } else if (msg.type === 'memory_node_added') {
    syncConstellation([msg.node]);
  }
};

promptForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = promptInput.value.trim();
  if (!text) return;
  appendLine('You', text);
  ws.send(JSON.stringify({ type: 'user_message', content: text }));
  promptInput.value = '';
});

// Render Loop
let lastMs = performance.now();
let elapsedSec = 0;
renderer.setAnimationLoop(() => {
  const now = performance.now();
  const dt = Math.min(Math.max((now - lastMs) / 1000, 0.001), 0.05);
  lastMs = now;
  elapsedSec += dt;
  const t = elapsedSec;
  speechPulse = THREE.MathUtils.damp(speechPulse, 0, 7.0, dt);

  const voiceScale =
    voicePhase === 'listening'
      ? 1 + 0.045 * Math.sin(t * 6.0)
      : voicePhase === 'speaking'
        ? 1 + 0.065 * speechPulse
        : 1;
  coreMesh.scale.setScalar(voiceScale);
  coreMat.emissiveIntensity =
    voicePhase === 'speaking' ? 1.1 + speechPulse * 0.7 : voicePhase === 'listening' ? 1.35 : 0.9;

  coreMesh.rotation.y += dt * (voicePhase === 'silent' ? 0.35 : 0.75);
  gimbalRing.rotation.z += dt * (voicePhase === 'silent' ? 0.25 : 0.65);

  if (activeSession) {
    for (const slot of handSlots) {
      if (!slot.connected) continue;
      updateHandPose(slot);
      if (slot.isPinching && slot.grabbedId && nodeVisuals.has(slot.grabbedId)) {
        const vis = nodeVisuals.get(slot.grabbedId);
        if (vis.anchor) {
          constellationGroup.updateMatrixWorld();
          _invGroup.copy(constellationGroup.matrixWorld).invert();
          const localPos = slot.pinchPos.clone().applyMatrix4(_invGroup);
          constellationGroup.getWorldQuaternion(_invGroupQuat).invert();
          const localQuat = _invGroupQuat.clone().multiply(slot.pinchQuat);
          const deltaQ = localQuat.multiply(vis.anchor.handQuatInv);
          const nextPos = localPos.add(vis.anchor.offset.clone().applyQuaternion(deltaQ));
          if (nextPos.length() < 2.15) nextPos.setLength(2.15);
          vis.group.position.copy(nextPos);
          vis.pivot.quaternion.copy(deltaQ.multiply(vis.anchor.nodeQuat)).normalize();
        }
      }
    }
    if (bimanualActive && handSlots[0].isPinching && handSlots[1].isPinching) {
      const prevA = Math.atan2(handSlots[1].prevPos.z - handSlots[0].prevPos.z, handSlots[1].prevPos.x - handSlots[0].prevPos.x);
      const currA = Math.atan2(handSlots[1].pinchPos.z - handSlots[0].pinchPos.z, handSlots[1].pinchPos.x - handSlots[0].pinchPos.x);
      constellationGroup.rotation.y += currA - prevA;
      handSlots[0].prevPos.copy(handSlots[0].pinchPos);
      handSlots[1].prevPos.copy(handSlots[1].pinchPos);
    }
  } else {
    controls.update();
  }

  renderer.render(scene, camera);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
