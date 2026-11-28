import * as THREE from 'three';
import type { CognitiveState, VoicePhase } from '../shared/types';
import { createContactShadowTexture, createFloorGridTexture } from './textures';

interface CoreStateProfile {
  colorA: THREE.Color;
  colorB: THREE.Color;
  pulseFreq: number;
  morphAmp: number;
  ringSpeed: number;
  particleSpeed: number;
  emissiveIntensity: number;
}

const STATE_PROFILES: Record<CognitiveState, CoreStateProfile> = {
  idle: {
    colorA: new THREE.Color('#0E3B5E'),
    colorB: new THREE.Color('#38BDF8'),
    pulseFreq: 1.15,
    morphAmp: 0.06,
    ringSpeed: 0.24,
    particleSpeed: 0.16,
    emissiveIntensity: 0.85,
  },
  retrieving_memory: {
    colorA: new THREE.Color('#312E81'),
    colorB: new THREE.Color('#818CF8'),
    pulseFreq: 2.8,
    morphAmp: 0.12,
    ringSpeed: 0.72,
    particleSpeed: 0.52,
    emissiveIntensity: 1.35,
  },
  generating: {
    colorA: new THREE.Color('#78350F'),
    colorB: new THREE.Color('#F59E0B'),
    pulseFreq: 3.4,
    morphAmp: 0.16,
    ringSpeed: 0.95,
    particleSpeed: 0.68,
    emissiveIntensity: 1.55,
  },
  evaluating: {
    colorA: new THREE.Color('#064E3B'),
    colorB: new THREE.Color('#10B981'),
    pulseFreq: 2.3,
    morphAmp: 0.1,
    ringSpeed: 0.58,
    particleSpeed: 0.42,
    emissiveIntensity: 1.25,
  },
  self_improving: {
    colorA: new THREE.Color('#881337'),
    colorB: new THREE.Color('#F43F5E'),
    pulseFreq: 4.1,
    morphAmp: 0.2,
    ringSpeed: 1.25,
    particleSpeed: 0.92,
    emissiveIntensity: 1.75,
  },
};

const VOICE_LISTENING_COLOR_A = new THREE.Color('#0E4A5C');
const VOICE_LISTENING_COLOR_B = new THREE.Color('#22D3EE');
const VOICE_SPEAKING_COLOR_A = new THREE.Color('#1E3A5F');
const VOICE_SPEAKING_COLOR_B = new THREE.Color('#60A5FA');

const CORE_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uPulseFreq;
  uniform float uMorphAmp;
  uniform float uVoiceAmp;

  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDisplacement;

  float harmonicField(vec3 p, float t) {
    float w1 = sin(p.x * 3.4 + t * 1.3) * cos(p.y * 3.2 - t * 1.1);
    float w2 = sin(p.z * 3.8 + t * 0.9) * cos((p.x + p.y) * 2.5 + t * 1.4);
    float w3 = sin(length(p) * 5.0 - t * uPulseFreq);
    float acoustic = sin(p.y * 9.0 - t * 8.5) * uVoiceAmp * 0.45;
    return (w1 * 0.45 + w2 * 0.35 + w3 * 0.20 + acoustic);
  }

  void main() {
    float field = harmonicField(position, uTime);
    float disp = field * (uMorphAmp + uVoiceAmp * 0.14);
    vec3 displaced = position + normal * disp;

    vDisplacement = field;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
    vWorldPos = worldPosition.xyz;

    gl_Position = projectionMatrix * viewMatrix * worldPosition;
  }
`;

const CORE_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  uniform float uTime;
  uniform float uPulseFreq;
  uniform float uVoiceAmp;

  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDisplacement;

  void main() {
    vec3 viewDir = normalize(cameraPosition - vWorldPos);
    float fresnel = pow(1.0 - max(0.0, dot(viewDir, normalize(vNormal))), 2.6);
    float pulse = 0.5 + 0.5 * sin(uTime * uPulseFreq + vDisplacement * 3.0);

    vec3 baseCol = mix(uColorA, uColorB, clamp(vDisplacement * 0.5 + 0.48, 0.0, 1.0));
    vec3 rimCol = mix(uColorB, vec3(0.96, 0.98, 1.0), 0.35 + uVoiceAmp * 0.35);
    vec3 finalCol = baseCol * (0.72 + pulse * 0.28 + uVoiceAmp * 0.22) + rimCol * fresnel * (1.15 + uVoiceAmp * 0.65);

    gl_FragColor = vec4(finalCol, 0.96);
  }
`;

export interface CentralCoreRig {
  group: THREE.Group;
  pedestalGroup: THREE.Group;
  update: (
    elapsed: number,
    delta: number,
    targetState: CognitiveState,
    voicePhase: VoicePhase,
  ) => void;
  triggerSpeechImpulse: () => void;
  dispose: () => void;
}

/**
 * Builds the composite 9-part procedural Central AI Core and grounded observatory pedestal.
 */
export function createCentralCoreRig(maxAnisotropy: number): CentralCoreRig {
  const group = new THREE.Group();
  group.position.set(0, 0.45, 0);

  const initial = STATE_PROFILES.idle;
  const currentColorA = initial.colorA.clone();
  const currentColorB = initial.colorB.clone();
  let currentPulseFreq = initial.pulseFreq;
  let currentMorphAmp = initial.morphAmp;
  let currentRingSpeed = initial.ringSpeed;
  let currentParticleSpeed = initial.particleSpeed;
  let currentEmissive = initial.emissiveIntensity;
  let currentVoiceAmp = 0;
  let speechImpulse = 0;

  // Part 1: Morphing custom-shader icosahedron energy nucleus
  const coreGeo = new THREE.IcosahedronGeometry(0.72, 4);
  const coreShaderMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uPulseFreq: { value: initial.pulseFreq },
      uMorphAmp: { value: initial.morphAmp },
      uVoiceAmp: { value: 0 },
      uColorA: { value: currentColorA.clone() },
      uColorB: { value: currentColorB.clone() },
    },
    vertexShader: CORE_VERTEX_SHADER,
    fragmentShader: CORE_FRAGMENT_SHADER,
    transparent: true,
  });
  const nucleusMesh = new THREE.Mesh(coreGeo, coreShaderMat);
  group.add(nucleusMesh);

  // Part 2: Faceted geodesic architectural lattice cage
  const latticeBaseGeo = new THREE.IcosahedronGeometry(0.98, 1);
  const latticeEdgesGeo = new THREE.EdgesGeometry(latticeBaseGeo);
  latticeBaseGeo.dispose();
  const latticeMat = new THREE.LineBasicMaterial({
    color: initial.colorB.clone(),
    transparent: true,
    opacity: 0.45,
  });
  const latticeLines = new THREE.LineSegments(latticeEdgesGeo, latticeMat);
  group.add(latticeLines);

  // Part 3: Primary Equatorial Brushed Titanium Gyroscopic Ring + 6 machined calibration lugs
  const titaniumMat = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    metalness: 0.92,
    roughness: 0.22,
  });
  const primaryRingGroup = new THREE.Group();
  const primaryRingGeo = new THREE.TorusGeometry(1.32, 0.032, 16, 72);
  const primaryRingMesh = new THREE.Mesh(primaryRingGeo, titaniumMat);
  primaryRingMesh.rotation.x = Math.PI * 0.5;
  primaryRingGroup.add(primaryRingMesh);

  const lugGeo = new THREE.BoxGeometry(0.08, 0.06, 0.14);
  for (let i = 0; i < 6; i++) {
    const angle = (i / 6) * Math.PI * 2;
    const lug = new THREE.Mesh(lugGeo, titaniumMat);
    lug.position.set(Math.cos(angle) * 1.32, 0, Math.sin(angle) * 1.32);
    lug.rotation.y = -angle;
    primaryRingGroup.add(lug);
  }
  primaryRingGroup.rotation.z = 0.24;
  group.add(primaryRingGroup);

  // Part 4: Secondary Inclined Anodized Slate Gimbal Ring (contrasting matte-metallic roughness)
  const slateMetalMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    metalness: 0.65,
    roughness: 0.48,
  });
  const secondaryRingGroup = new THREE.Group();
  const secondaryRingGeo = new THREE.TorusGeometry(1.58, 0.022, 14, 72);
  const secondaryRingMesh = new THREE.Mesh(secondaryRingGeo, slateMetalMat);
  secondaryRingGroup.add(secondaryRingMesh);

  const accentEmitterMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    emissive: initial.colorB.clone(),
    emissiveIntensity: initial.emissiveIntensity,
    metalness: 0.4,
    roughness: 0.25,
  });
  const sensorNodeGeo = new THREE.OctahedronGeometry(0.065, 0);
  for (let i = 0; i < 4; i++) {
    const angle = (i / 4) * Math.PI * 2;
    const sensor = new THREE.Mesh(sensorNodeGeo, accentEmitterMat);
    sensor.position.set(Math.cos(angle) * 1.58, Math.sin(angle) * 1.58, 0);
    secondaryRingGroup.add(sensor);
  }
  secondaryRingGroup.rotation.set(0.68, 0.42, 0.2);
  group.add(secondaryRingGroup);

  // Part 5: Lathe-turned Polar Stabilization Crowns (top & bottom)
  const crownProfile = [
    new THREE.Vector2(0.01, 0.0),
    new THREE.Vector2(0.24, 0.0),
    new THREE.Vector2(0.32, 0.06),
    new THREE.Vector2(0.26, 0.14),
    new THREE.Vector2(0.14, 0.18),
    new THREE.Vector2(0.05, 0.24),
  ];
  const crownGeo = new THREE.LatheGeometry(crownProfile, 28);
  const topCrown = new THREE.Mesh(crownGeo, titaniumMat);
  topCrown.position.y = 1.12;
  group.add(topCrown);

  const bottomCrown = new THREE.Mesh(crownGeo, titaniumMat);
  bottomCrown.position.y = -1.12;
  bottomCrown.rotation.x = Math.PI;
  group.add(bottomCrown);

  const crownRingGeo = new THREE.TorusGeometry(0.29, 0.014, 12, 40);
  const topCrownRing = new THREE.Mesh(crownRingGeo, accentEmitterMat);
  topCrownRing.rotation.x = Math.PI / 2;
  topCrownRing.position.y = 1.18;
  group.add(topCrownRing);

  const bottomCrownRing = new THREE.Mesh(crownRingGeo, accentEmitterMat);
  bottomCrownRing.rotation.x = Math.PI / 2;
  bottomCrownRing.position.y = -1.18;
  group.add(bottomCrownRing);

  // Part 6: Orbital Synaptic Particle Field (320 points in 3 harmonic shells)
  const particleCount = 320;
  const particlePositions = new Float32Array(particleCount * 3);
  const particleBaseMeta = new Float32Array(particleCount * 3); // radius, theta, phi
  for (let i = 0; i < particleCount; i++) {
    const shell = i % 3;
    const radius = 1.18 + shell * 0.34 + ((i * 73) % 100) * 0.0022;
    const theta = (i / particleCount) * Math.PI * 2 * 5.0;
    const phi = Math.acos(1 - (2 * ((i * 37) % particleCount)) / particleCount);
    particleBaseMeta[i * 3] = radius;
    particleBaseMeta[i * 3 + 1] = theta;
    particleBaseMeta[i * 3 + 2] = phi;

    particlePositions[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
    particlePositions[i * 3 + 1] = radius * Math.cos(phi);
    particlePositions[i * 3 + 2] = radius * Math.sin(phi) * Math.sin(theta);
  }
  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));
  const particleMat = new THREE.PointsMaterial({
    color: initial.colorB.clone(),
    size: 0.042,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const particleField = new THREE.Points(particleGeo, particleMat);
  group.add(particleField);

  // Part 7–9: Grounded Architectural Observatory Pedestal & Radial Floor Disc
  const pedestalGroup = new THREE.Group();
  const floorY = -2.2;

  const floorTex = createFloorGridTexture(maxAnisotropy);
  const floorGeo = new THREE.PlaneGeometry(18, 18);
  const floorMat = new THREE.MeshBasicMaterial({
    map: floorTex,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const floorDisc = new THREE.Mesh(floorGeo, floorMat);
  floorDisc.rotation.x = -Math.PI / 2;
  floorDisc.position.y = floorY;
  pedestalGroup.add(floorDisc);

  // Contact shadow grounding plane directly above floor (+0.015 offset prevents Z-fighting)
  const contactShadowTex = createContactShadowTexture();
  const contactGeo = new THREE.CircleGeometry(2.15, 48);
  const contactMat = new THREE.MeshBasicMaterial({
    map: contactShadowTex,
    transparent: true,
    opacity: 0.55,
    depthWrite: false,
  });
  const contactShadow = new THREE.Mesh(contactGeo, contactMat);
  contactShadow.rotation.x = -Math.PI / 2;
  contactShadow.position.y = floorY + 0.015;
  pedestalGroup.add(contactShadow);

  // Architectural stepped dark plinth anchored flush at floorY
  const plinthMat = new THREE.MeshStandardMaterial({
    color: 0x111827,
    metalness: 0.55,
    roughness: 0.62,
  });
  const plinthBaseGeo = new THREE.CylinderGeometry(1.42, 1.62, 0.14, 48);
  const plinthBase = new THREE.Mesh(plinthBaseGeo, plinthMat);
  plinthBase.position.y = floorY + 0.07;
  plinthBase.receiveShadow = true;
  pedestalGroup.add(plinthBase);

  const plinthBezelGeo = new THREE.TorusGeometry(1.42, 0.025, 12, 64);
  const plinthBezel = new THREE.Mesh(plinthBezelGeo, titaniumMat);
  plinthBezel.rotation.x = Math.PI / 2;
  plinthBezel.position.y = floorY + 0.145;
  pedestalGroup.add(plinthBezel);

  const plinthGlowRingGeo = new THREE.TorusGeometry(1.12, 0.016, 12, 64);
  const plinthGlowRing = new THREE.Mesh(plinthGlowRingGeo, accentEmitterMat);
  plinthGlowRing.rotation.x = Math.PI / 2;
  plinthGlowRing.position.y = floorY + 0.155;
  pedestalGroup.add(plinthGlowRing);

  const triggerSpeechImpulse = (): void => {
    speechImpulse = 1.0;
  };

  const update = (
    elapsed: number,
    delta: number,
    targetState: CognitiveState,
    voicePhase: VoicePhase,
  ): void => {
    const profile = STATE_PROFILES[targetState] ?? STATE_PROFILES.idle;
    const dampAlpha = 1 - Math.exp(-3.5 * delta);

    // Decay speech syllable boundary impulse smoothly
    speechImpulse = THREE.MathUtils.damp(speechImpulse, 0, 7.5, delta);

    // Compute target visual voice amplitude & tint overrides when Web Speech is active
    const targetVoiceAmp =
      voicePhase === 'listening'
        ? 0.42 + 0.18 * Math.sin(elapsed * 5.2)
        : voicePhase === 'speaking'
          ? 0.32 + speechImpulse * 0.68
          : 0;

    currentVoiceAmp = THREE.MathUtils.damp(currentVoiceAmp, targetVoiceAmp, 8.5, delta);

    const targetColA =
      voicePhase === 'listening'
        ? VOICE_LISTENING_COLOR_A
        : voicePhase === 'speaking' && targetState === 'idle'
          ? VOICE_SPEAKING_COLOR_A
          : profile.colorA;

    const targetColB =
      voicePhase === 'listening'
        ? VOICE_LISTENING_COLOR_B
        : voicePhase === 'speaking' && targetState === 'idle'
          ? VOICE_SPEAKING_COLOR_B
          : profile.colorB;

    const targetPulse =
      voicePhase === 'listening'
        ? Math.max(profile.pulseFreq, 3.1)
        : voicePhase === 'speaking'
          ? Math.max(profile.pulseFreq, 3.8)
          : profile.pulseFreq;

    const targetRingSpeed =
      voicePhase === 'listening'
        ? Math.max(profile.ringSpeed, 0.65)
        : voicePhase === 'speaking'
          ? Math.max(profile.ringSpeed, 0.85)
          : profile.ringSpeed;

    currentColorA.lerp(targetColA, dampAlpha);
    currentColorB.lerp(targetColB, dampAlpha);
    currentPulseFreq = THREE.MathUtils.damp(currentPulseFreq, targetPulse, 3.6, delta);
    currentMorphAmp = THREE.MathUtils.damp(currentMorphAmp, profile.morphAmp, 3.6, delta);
    currentRingSpeed = THREE.MathUtils.damp(currentRingSpeed, targetRingSpeed, 3.6, delta);
    currentParticleSpeed = THREE.MathUtils.damp(
      currentParticleSpeed,
      profile.particleSpeed + currentVoiceAmp * 0.4,
      3.6,
      delta,
    );
    currentEmissive = THREE.MathUtils.damp(
      currentEmissive,
      profile.emissiveIntensity + currentVoiceAmp * 0.75,
      5.0,
      delta,
    );

    coreShaderMat.uniforms.uTime.value = elapsed;
    coreShaderMat.uniforms.uPulseFreq.value = currentPulseFreq;
    coreShaderMat.uniforms.uMorphAmp.value = currentMorphAmp;
    coreShaderMat.uniforms.uVoiceAmp.value = currentVoiceAmp;
    (coreShaderMat.uniforms.uColorA.value as THREE.Color).copy(currentColorA);
    (coreShaderMat.uniforms.uColorB.value as THREE.Color).copy(currentColorB);

    latticeMat.color.copy(currentColorB);
    particleMat.color.copy(currentColorB);
    accentEmitterMat.emissive.copy(currentColorB);
    accentEmitterMat.emissiveIntensity = currentEmissive;

    // Gentle levitation + subtle acoustic scale breath synced with voice
    group.position.y = 0.48 + Math.sin(elapsed * 0.9) * 0.06;
    const acousticScale = 1 + currentVoiceAmp * 0.045;
    nucleusMesh.scale.setScalar(acousticScale);

    nucleusMesh.rotation.y += delta * (0.18 + currentRingSpeed * 0.3);
    latticeLines.rotation.y -= delta * (0.14 + currentRingSpeed * 0.25);
    latticeLines.rotation.x += delta * 0.08;

    primaryRingGroup.rotation.y += delta * currentRingSpeed;
    secondaryRingGroup.rotation.x -= delta * currentRingSpeed * 0.72;
    secondaryRingGroup.rotation.z += delta * currentRingSpeed * 0.45;

    particleField.rotation.y += delta * currentParticleSpeed;
    particleField.rotation.x = Math.sin(elapsed * 0.35) * 0.16;
  };

  const dispose = (): void => {
    coreGeo.dispose();
    coreShaderMat.dispose();
    latticeEdgesGeo.dispose();
    latticeMat.dispose();
    titaniumMat.dispose();
    primaryRingGeo.dispose();
    lugGeo.dispose();
    slateMetalMat.dispose();
    secondaryRingGeo.dispose();
    accentEmitterMat.dispose();
    sensorNodeGeo.dispose();
    crownGeo.dispose();
    crownRingGeo.dispose();
    particleGeo.dispose();
    particleMat.dispose();
    floorTex.dispose();
    floorGeo.dispose();
    floorMat.dispose();
    contactShadowTex.dispose();
    contactGeo.dispose();
    contactMat.dispose();
    plinthMat.dispose();
    plinthBaseGeo.dispose();
    plinthBezelGeo.dispose();
    plinthGlowRingGeo.dispose();
  };

  return { group, pedestalGroup, update, triggerSpeechImpulse, dispose };
}
