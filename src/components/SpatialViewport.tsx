import { useEffect, useRef, useState } from 'react';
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
import {
  SpatialSceneController,
  type SpatialCapabilities,
  type XRHandTelemetry,
} from '../spatial/spatialScene';

export interface SpatialViewportHandle {
  setCameraPreset: (preset: CameraPreset) => void;
  focusMemoryNode: (id: string | null) => void;
  toggleXR: (mode: 'immersive-vr' | 'immersive-ar') => Promise<string | null>;
  resetConstellationLayout: () => void;
  pulseSpeechBoundary: () => void;
}

interface SpatialViewportProps {
  cognitiveState: CognitiveState;
  voicePhase: VoicePhase;
  memories: MemoryNode[];
  edges: MemoryEdge[];
  rules: PersonaRule[];
  evolutionLog: EvolutionLogEntry[];
  messages: ChatMessage[];
  streamingText: string;
  activeRetrievedIds: string[];
  selectedMemoryId: string | null;
  showSpatialPanels: boolean;
  onSelectMemory: (memoryId: string | null) => void;
  onCapabilities: (caps: SpatialCapabilities) => void;
  onXrSessionChange: (mode: 'none' | 'immersive-vr' | 'immersive-ar') => void;
  onHandTelemetry: (telemetry: XRHandTelemetry) => void;
  controllerHandleRef: React.MutableRefObject<SpatialViewportHandle | null>;
}

export function SpatialViewport({
  cognitiveState,
  voicePhase,
  memories,
  edges,
  rules,
  evolutionLog,
  messages,
  streamingText,
  activeRetrievedIds,
  selectedMemoryId,
  showSpatialPanels,
  onSelectMemory,
  onCapabilities,
  onXrSessionChange,
  onHandTelemetry,
  controllerHandleRef,
}: SpatialViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SpatialSceneController | null>(null);
  const initialSyncedRef = useRef(false);
  const [webglFailed, setWebglFailed] = useState(false);

  const callbacksRef = useRef({
    onSelectMemory,
    onCapabilities,
    onXrSessionChange,
    onHandTelemetry,
  });
  callbacksRef.current = {
    onSelectMemory,
    onCapabilities,
    onXrSessionChange,
    onHandTelemetry,
  };

  // Mount Three.js WebGLRenderer once in an isolated container
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    try {
      const controller = new SpatialSceneController(container, {
        onSelectMemory: (id) => callbacksRef.current.onSelectMemory(id),
        onCapabilities: (caps) => callbacksRef.current.onCapabilities(caps),
        onXrSessionChange: (mode) => callbacksRef.current.onXrSessionChange(mode),
        onHandTelemetry: (t) => callbacksRef.current.onHandTelemetry(t),
      });
      sceneRef.current = controller;

      controllerHandleRef.current = {
        setCameraPreset: (preset) => controller.setCameraPreset(preset),
        focusMemoryNode: (id) => controller.setSelectedMemory(id, Boolean(id)),
        toggleXR: (mode) => controller.toggleXRSession(mode),
        resetConstellationLayout: () => controller.resetConstellationLayout(),
        pulseSpeechBoundary: () => controller.pulseSpeechBoundary(),
      };

      return () => {
        controllerHandleRef.current = null;
        sceneRef.current = null;
        controller.dispose();
      };
    } catch {
      setWebglFailed(true);
      return undefined;
    }
  }, [controllerHandleRef]);

  useEffect(() => {
    sceneRef.current?.setCognitiveState(cognitiveState);
  }, [cognitiveState]);

  useEffect(() => {
    sceneRef.current?.setVoicePhase(voicePhase);
  }, [voicePhase]);

  useEffect(() => {
    if (!sceneRef.current || memories.length === 0) return;
    sceneRef.current.syncConstellation(memories, edges, initialSyncedRef.current);
    initialSyncedRef.current = true;
  }, [memories, edges]);

  useEffect(() => {
    if (activeRetrievedIds.length > 0) {
      sceneRef.current?.pulseRetrievedMemories(activeRetrievedIds);
    }
  }, [activeRetrievedIds]);

  useEffect(() => {
    sceneRef.current?.setSelectedMemory(selectedMemoryId, false);
  }, [selectedMemoryId]);

  useEffect(() => {
    sceneRef.current?.setSpatialPanelsVisible(showSpatialPanels);
  }, [showSpatialPanels]);

  useEffect(() => {
    sceneRef.current?.updateSpatialPanels(
      messages,
      streamingText,
      cognitiveState,
      evolutionLog,
      rules,
    );
  }, [messages, streamingText, cognitiveState, evolutionLog, rules]);

  if (webglFailed) {
    return (
      <div
        className="fixed inset-0 flex items-center justify-center bg-[#07090E] p-8 text-center"
        role="region"
        aria-label="3D Spatial Viewport Fallback"
      >
        <div className="max-w-md space-y-3 border border-white/10 bg-[#0D1320] p-6 rounded-xl">
          <h2 className="font-display text-lg font-semibold text-slate-100">
            3D WebGL Context Unavailable
          </h2>
          <p className="text-sm text-slate-400 leading-relaxed">
            Your browser could not initialize a WebGL 2 context. You can still use the Spatial Console,
            Memory Constellation explorer, Persona Rules, and Self-Evolution Log below.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div
      ref={mountRef}
      className="fixed inset-0 w-full h-full overflow-hidden"
      aria-label="3D Spatial AI Companion Scene"
      data-testid="spatial-viewport-mount"
    />
  );
}
