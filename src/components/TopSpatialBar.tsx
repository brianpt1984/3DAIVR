import { Glasses, Monitor, ScanEye } from 'lucide-react';
import type { CognitiveState, VoicePhase } from '../shared/types';
import type { SpatialCapabilities } from '../spatial/spatialScene';
import { COGNITIVE_LABELS } from '../spatial/textures';

interface TopSpatialBarProps {
  cognitiveState: CognitiveState;
  voicePhase: VoicePhase;
  cognitiveDetail: string;
  connected: boolean;
  memoryCount: number;
  activeRulesCount: number;
  capabilities: SpatialCapabilities | null;
  xrMode: 'none' | 'immersive-vr' | 'immersive-ar';
  onTriggerXR: (mode: 'immersive-vr' | 'immersive-ar') => void;
}

const STATE_TEXT_COLORS: Record<CognitiveState, string> = {
  idle: 'text-sky-300',
  retrieving_memory: 'text-indigo-300',
  generating: 'text-amber-300',
  evaluating: 'text-emerald-300',
  self_improving: 'text-rose-300',
};

export function TopSpatialBar({
  cognitiveState,
  voicePhase,
  cognitiveDetail,
  connected,
  memoryCount,
  activeRulesCount,
  capabilities,
  xrMode,
  onTriggerXR,
}: TopSpatialBarProps) {
  return (
    <header className="pointer-events-none fixed top-0 left-0 right-0 z-20 flex items-center justify-between gap-6 px-5 py-4 sm:px-7">
      {/* Zone 1: Brand Wordmark & quiet unboxed telemetry separator */}
      <div className="pointer-events-auto flex items-baseline gap-4 min-w-0">
        <h1 className="font-display text-lg font-semibold tracking-tight text-slate-50 whitespace-nowrap shrink-0">
          Aetheris
        </h1>
        <div
          className="hidden sm:flex items-center gap-2 text-xs text-slate-400 truncate"
          data-testid="cognitive-status-bar"
          data-cognitive-state={cognitiveState}
          data-voice-phase={voicePhase}
        >
          <span className={`font-medium ${STATE_TEXT_COLORS[cognitiveState]}`}>
            {COGNITIVE_LABELS[cognitiveState]}
          </span>
          {voicePhase !== 'silent' && (
            <>
              <span aria-hidden="true" className="text-slate-600">
                ·
              </span>
              <span
                className={
                  voicePhase === 'listening'
                    ? 'font-medium text-cyan-300'
                    : 'font-medium text-sky-300'
                }
              >
                {voicePhase === 'listening' ? 'Listening' : 'Speaking'}
              </span>
            </>
          )}
          <span aria-hidden="true" className="text-slate-600">
            ·
          </span>
          <span className="truncate max-w-[240px]">{cognitiveDetail}</span>
          <span aria-hidden="true" className="text-slate-600">
            ·
          </span>
          <span className="font-mono tabular-nums text-slate-300">
            {memoryCount} memories
          </span>
          <span aria-hidden="true" className="text-slate-600">
            ·
          </span>
          <span className="font-mono tabular-nums text-slate-300">
            {activeRulesCount} rules
          </span>
          {!connected && (
            <>
              <span aria-hidden="true" className="text-slate-600">
                ·
              </span>
              <span className="text-amber-400">Reconnecting</span>
            </>
          )}
        </div>
      </div>

      {/* Zone 2: Minimal WebXR action controls */}
      <div className="pointer-events-auto flex items-center gap-2 shrink-0">
        {xrMode !== 'none' ? (
          <button
            type="button"
            onClick={() => onTriggerXR(xrMode)}
            className="inline-flex items-center gap-2 rounded-lg border border-rose-400/40 bg-[#1A0D14]/92 px-3.5 py-2 text-xs font-medium text-rose-200 hover:bg-rose-950/90 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 cursor-pointer"
          >
            <Monitor className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Exit {xrMode === 'immersive-ar' ? 'AR' : 'VR'}</span>
          </button>
        ) : (
          <>
            <button
              type="button"
              onClick={() => onTriggerXR('immersive-vr')}
              title={
                capabilities?.vrSupported
                  ? 'Launch immersive WebXR VR session'
                  : 'Check WebXR VR headset availability'
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-[#0C121E]/90 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-[#151F33] hover:text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 cursor-pointer"
            >
              <Glasses className="w-3.5 h-3.5 text-sky-300" aria-hidden="true" />
              <span>Enter VR</span>
            </button>
            <button
              type="button"
              onClick={() => onTriggerXR('immersive-ar')}
              title={
                capabilities?.arSupported
                  ? 'Launch WebXR AR passthrough session'
                  : 'Check WebXR AR passthrough availability'
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-[#0C121E]/90 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-[#151F33] hover:text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 cursor-pointer"
            >
              <ScanEye className="w-3.5 h-3.5 text-amber-300" aria-hidden="true" />
              <span>AR Passthrough</span>
            </button>
          </>
        )}
      </div>
    </header>
  );
}
