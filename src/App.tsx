import { useCallback, useEffect, useRef, useState } from 'react';
import { SelectedNodeBanner } from './components/SelectedNodeBanner';
import { SpatialDock, type DockTab } from './components/SpatialDock';
import { SpatialViewport, type SpatialViewportHandle } from './components/SpatialViewport';
import { TopSpatialBar } from './components/TopSpatialBar';
import { useCompanionSocket } from './hooks/useCompanionSocket';
import { useVoiceIO } from './hooks/useVoiceIO';
import type { CameraPreset } from './shared/types';
import type { SpatialCapabilities, XRHandTelemetry } from './spatial/spatialScene';

export default function App() {
  const viewportHandleRef = useRef<SpatialViewportHandle | null>(null);
  const voice = useVoiceIO({
    onSpeechBoundary: () => viewportHandleRef.current?.pulseSpeechBoundary(),
  });
  const companion = useCompanionSocket((text) => voice.speakText(text));
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [activeTab, setActiveTab] = useState<DockTab>('console');
  const [selectedMemoryId, setSelectedMemoryId] = useState<string | null>(null);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('overview');
  const [showSpatialPanels, setShowSpatialPanels] = useState(true);
  const [capabilities, setCapabilities] = useState<SpatialCapabilities | null>(null);
  const [handTelemetry, setHandTelemetry] = useState<XRHandTelemetry>({
    connectedHands: 0,
    activePinches: 0,
    grabbedMemoryId: null,
    bimanualActive: false,
    pinnedCount: 0,
  });
  const [xrMode, setXrMode] = useState<'none' | 'immersive-vr' | 'immersive-ar'>('none');
  const [xrNotice, setXrNotice] = useState<string | null>(null);

  // Sync cognitive & voice state attributes on body for deterministic inspection
  useEffect(() => {
    document.body.dataset.cognitiveState = companion.cognitiveState;
    document.body.dataset.voicePhase = voice.voicePhase;
  }, [companion.cognitiveState, voice.voicePhase]);

  // Keyboard shortcut 'H' toggles Zen / Cinema mode when not typing in an input
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((prev) => !prev);
      } else if (e.key === 'Escape') {
        setSelectedMemoryId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleSelectMemory = useCallback((id: string | null, focusCamera: boolean = false) => {
    setSelectedMemoryId(id);
    if (focusCamera && id) {
      viewportHandleRef.current?.focusMemoryNode(id);
    }
  }, []);

  const handleCameraPreset = useCallback((preset: CameraPreset) => {
    setCameraPreset(preset);
    viewportHandleRef.current?.setCameraPreset(preset);
  }, []);

  const handleTriggerXR = useCallback(async (mode: 'immersive-vr' | 'immersive-ar') => {
    setXrNotice(null);
    const notice = await viewportHandleRef.current?.toggleXR(mode);
    if (notice) {
      setXrNotice(notice);
      setDockCollapsed(false);
    }
  }, []);

  const selectedMemory =
    selectedMemoryId
      ? companion.memories.find((m) => m.id === selectedMemoryId) ?? null
      : null;

  return (
    <main className="relative w-full h-full overflow-hidden bg-[#07090E] select-none">
      <SpatialViewport
        cognitiveState={companion.cognitiveState}
        voicePhase={voice.voicePhase}
        memories={companion.memories}
        edges={companion.edges}
        rules={companion.rules}
        evolutionLog={companion.evolutionLog}
        messages={companion.messages}
        streamingText={companion.streamingText}
        activeRetrievedIds={companion.activeRetrievedIds}
        selectedMemoryId={selectedMemoryId}
        showSpatialPanels={showSpatialPanels}
        onSelectMemory={(id) => handleSelectMemory(id, false)}
        onCapabilities={setCapabilities}
        onXrSessionChange={setXrMode}
        onHandTelemetry={setHandTelemetry}
        controllerHandleRef={viewportHandleRef}
      />

      <TopSpatialBar
        cognitiveState={companion.cognitiveState}
        voicePhase={voice.voicePhase}
        cognitiveDetail={companion.cognitiveDetail}
        connected={companion.connected}
        memoryCount={companion.memories.length}
        activeRulesCount={companion.rules.filter((r) => r.active).length}
        capabilities={capabilities}
        xrMode={xrMode}
        onTriggerXR={handleTriggerXR}
      />

      <SelectedNodeBanner
        memory={selectedMemory}
        edges={companion.edges}
        allMemories={companion.memories}
        dockCollapsed={dockCollapsed}
        onFocusNode={(id) => viewportHandleRef.current?.focusMemoryNode(id)}
        onSelectMemory={(id) => handleSelectMemory(id, true)}
        onDeleteMemory={companion.deleteMemory}
      />

      <SpatialDock
        collapsed={dockCollapsed}
        onToggleCollapsed={() => setDockCollapsed((v) => !v)}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        cognitiveState={companion.cognitiveState}
        messages={companion.messages}
        streamingText={companion.streamingText}
        lastEvaluation={companion.lastEvaluation}
        memories={companion.memories}
        selectedMemoryId={selectedMemoryId}
        onSelectMemory={handleSelectMemory}
        evolutionLog={companion.evolutionLog}
        rules={companion.rules}
        capabilities={capabilities}
        handTelemetry={handTelemetry}
        onResetConstellationLayout={() => viewportHandleRef.current?.resetConstellationLayout()}
        cameraPreset={cameraPreset}
        onCameraPreset={handleCameraPreset}
        showSpatialPanels={showSpatialPanels}
        onToggleSpatialPanels={() => setShowSpatialPanels((v) => !v)}
        xrNotice={xrNotice}
        errorMessage={companion.errorMessage}
        onClearError={companion.clearError}
        onSendMessage={companion.sendMessage}
        onAddMemory={companion.addMemory}
        onDeleteMemory={companion.deleteMemory}
        onAddRule={companion.addRule}
        onToggleRuleActive={companion.toggleRuleActive}
        onDeleteRule={companion.deleteRule}
        voice={voice}
      />
    </main>
  );
}
