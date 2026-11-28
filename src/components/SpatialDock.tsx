import { useEffect, useRef, useState } from 'react';
import {
  Camera,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  History,
  MessageSquare,
  Mic,
  MicOff,
  Network,
  Plus,
  Send,
  SlidersHorizontal,
  Square,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type {
  CameraPreset,
  ChatMessage,
  CognitiveState,
  EvolutionLogEntry,
  MemoryCategory,
  MemoryNode,
  PersonaRule,
} from '../shared/types';
import type { SpatialCapabilities, XRHandTelemetry } from '../spatial/spatialScene';
import { CATEGORY_HEX } from '../spatial/textures';
import type { VoiceIOState } from '../hooks/useVoiceIO';

export type DockTab = 'console' | 'memories' | 'evolution' | 'rules' | 'spatial';

interface SpatialDockProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  activeTab: DockTab;
  onTabChange: (tab: DockTab) => void;
  cognitiveState: CognitiveState;
  messages: ChatMessage[];
  streamingText: string;
  lastEvaluation: { score: number; passed: boolean; feedback: string; cycle: number } | null;
  memories: MemoryNode[];
  selectedMemoryId: string | null;
  onSelectMemory: (id: string | null, focusCamera?: boolean) => void;
  evolutionLog: EvolutionLogEntry[];
  rules: PersonaRule[];
  capabilities: SpatialCapabilities | null;
  handTelemetry: XRHandTelemetry;
  onResetConstellationLayout: () => void;
  cameraPreset: CameraPreset;
  onCameraPreset: (preset: CameraPreset) => void;
  showSpatialPanels: boolean;
  onToggleSpatialPanels: () => void;
  xrNotice: string | null;
  errorMessage: string | null;
  onClearError: () => void;
  onSendMessage: (content: string) => Promise<void>;
  onAddMemory: (input: {
    summary: string;
    content: string;
    category: MemoryCategory;
  }) => Promise<string | null>;
  onDeleteMemory: (id: string) => Promise<void>;
  onAddRule: (input: {
    title: string;
    directive: string;
    category: PersonaRule['category'];
    priority: number;
  }) => Promise<string | null>;
  onToggleRuleActive: (id: string, active: boolean) => Promise<void>;
  onDeleteRule: (id: string) => Promise<void>;
  voice: VoiceIOState;
}

const QUICK_PROMPTS = [
  'Remember I prefer direct benchmarks over theory.',
  'How do you prevent memory bloat?',
  'Summarize your evaluator loop in 3 points.',
];

export function SpatialDock({
  collapsed,
  onToggleCollapsed,
  activeTab,
  onTabChange,
  cognitiveState,
  messages,
  streamingText,
  lastEvaluation,
  memories,
  selectedMemoryId,
  onSelectMemory,
  evolutionLog,
  rules,
  capabilities,
  handTelemetry,
  onResetConstellationLayout,
  cameraPreset,
  onCameraPreset,
  showSpatialPanels,
  onToggleSpatialPanels,
  xrNotice,
  errorMessage,
  onClearError,
  onSendMessage,
  onAddMemory,
  onDeleteMemory,
  onAddRule,
  onToggleRuleActive,
  onDeleteRule,
  voice,
}: SpatialDockProps) {
  const [promptInput, setPromptInput] = useState('');
  const [promptValidation, setPromptValidation] = useState<string | null>(null);

  const [memoryFilter, setMemoryFilter] = useState<'all' | MemoryCategory>('all');
  const [newMemSummary, setNewMemSummary] = useState('');
  const [newMemContent, setNewMemContent] = useState('');
  const [newMemCategory, setNewMemCategory] = useState<MemoryCategory>('preference');
  const [memFormError, setMemFormError] = useState<string | null>(null);
  const [showAddMemory, setShowAddMemory] = useState(false);

  const [newRuleTitle, setNewRuleTitle] = useState('');
  const [newRuleDirective, setNewRuleDirective] = useState('');
  const [newRuleCategory, setNewRuleCategory] = useState<PersonaRule['category']>('structure');
  const [newRulePriority, setNewRulePriority] = useState(8);
  const [ruleFormError, setRuleFormError] = useState<string | null>(null);
  const [showAddRule, setShowAddRule] = useState(false);

  const transcriptEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (activeTab === 'console' && !collapsed) {
      transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages.length, streamingText, activeTab, collapsed]);

  const isBusy = cognitiveState !== 'idle' && cognitiveState !== 'self_improving';

  const handleSubmitPrompt = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = promptInput.trim();
    if (!trimmed) {
      setPromptValidation('Enter a message or use voice input before sending.');
      return;
    }
    setPromptValidation(null);
    setPromptInput('');
    await onSendMessage(trimmed);
  };

  const handleCreateMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newMemSummary.trim() || !newMemContent.trim()) {
      setMemFormError('Provide both a short summary and detailed memory insight.');
      return;
    }
    setMemFormError(null);
    const err = await onAddMemory({
      summary: newMemSummary.trim(),
      content: newMemContent.trim(),
      category: newMemCategory,
    });
    if (err) {
      setMemFormError(err);
    } else {
      setNewMemSummary('');
      setNewMemContent('');
      setShowAddMemory(false);
    }
  };

  const handleCreateRule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newRuleTitle.trim() || !newRuleDirective.trim()) {
      setRuleFormError('Provide both a rule title and behavioral directive.');
      return;
    }
    setRuleFormError(null);
    const err = await onAddRule({
      title: newRuleTitle.trim(),
      directive: newRuleDirective.trim(),
      category: newRuleCategory,
      priority: newRulePriority,
    });
    if (err) {
      setRuleFormError(err);
    } else {
      setNewRuleTitle('');
      setNewRuleDirective('');
      setShowAddRule(false);
    }
  };

  const filteredMemories =
    memoryFilter === 'all'
      ? memories
      : memories.filter((m) => m.category === memoryFilter);

  const tabs: Array<{ id: DockTab; label: string; count?: number; icon: typeof MessageSquare }> = [
    { id: 'console', label: 'Console', icon: MessageSquare },
    { id: 'memories', label: 'Memories', count: memories.length, icon: Network },
    { id: 'evolution', label: 'Evolution Log', count: evolutionLog.length, icon: History },
    {
      id: 'rules',
      label: 'Persona Rules',
      count: rules.filter((r) => r.active).length,
      icon: SlidersHorizontal,
    },
    { id: 'spatial', label: 'Spatial & XR', icon: Camera },
  ];

  return (
    <section
      aria-label="Spatial Control Dock"
      className="fixed bottom-4 left-1/2 -translate-x-1/2 z-30 w-[min(940px,94vw)] flex flex-col items-center pointer-events-none"
    >
      {/* Collapse / Expand Handle (Zen / Cinema Mode) */}
      <button
        type="button"
        onClick={onToggleCollapsed}
        aria-expanded={!collapsed}
        className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-[#0B101A]/92 px-3.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white hover:bg-[#131C2E] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 cursor-pointer"
      >
        {collapsed ? (
          <>
            <ChevronUp className="w-3.5 h-3.5 text-sky-300" aria-hidden="true" />
            <span>Show Controls</span>
          </>
        ) : (
          <>
            <ChevronDown className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
            <span>Hide Controls</span>
          </>
        )}
      </button>

      {/* Unified Bottom Dock Container */}
      {!collapsed && (
        <div className="pointer-events-auto w-full rounded-2xl border border-white/12 bg-[#0B101A]/93 shadow-2xl overflow-hidden">
          {/* Tab Bar */}
          <div className="flex items-center justify-between gap-3 border-b border-white/8 px-3 py-2 overflow-x-auto spatial-scroll">
            <div role="tablist" aria-label="Companion Sections" className="flex items-center gap-1">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => onTabChange(tab.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-sky-400 cursor-pointer ${
                      active
                        ? 'bg-slate-800/95 text-white'
                        : 'text-slate-400 hover:text-slate-200 hover:bg-white/5'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{tab.label}</span>
                    {typeof tab.count === 'number' && (
                      <span className="font-mono tabular-nums text-[11px] text-slate-400">
                        {tab.count}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="hidden md:flex items-center gap-2 text-xs text-slate-400 shrink-0 pr-1">
              {lastEvaluation ? (
                <span className="font-mono tabular-nums text-emerald-300">
                  Last Eval {Math.round(lastEvaluation.score * 100)}% · Cycle {lastEvaluation.cycle}
                </span>
              ) : (
                <span>Press H for Zen view</span>
              )}
            </div>
          </div>

          {/* Inline Error, Voice Error, or XR Notice */}
          {(errorMessage || voice.voiceError || xrNotice) && (
            <div className="flex items-center justify-between gap-3 border-b border-white/8 bg-[#1A1216] px-4 py-2 text-xs">
              <span className={errorMessage || voice.voiceError ? 'text-rose-300' : 'text-amber-200'}>
                {errorMessage || voice.voiceError || xrNotice}
              </span>
              {(errorMessage || voice.voiceError) && (
                <button
                  type="button"
                  onClick={() => {
                    onClearError();
                    voice.clearVoiceError();
                  }}
                  className="text-slate-400 hover:text-white whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Dismiss
                </button>
              )}
            </div>
          )}

          {/* TAB 1: SPATIAL CONSOLE */}
          {activeTab === 'console' && (
            <div className="flex flex-col h-[228px]">
              <div
                className="flex-1 overflow-y-auto px-4 py-3 space-y-3 spatial-scroll"
                aria-live="polite"
              >
                {messages.map((msg) => (
                  <div key={msg.id} className="space-y-1">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-slate-400">
                      <span
                        className={`font-mono font-semibold whitespace-nowrap ${
                          msg.role === 'user' ? 'text-sky-300' : 'text-amber-300'
                        }`}
                      >
                        {msg.role === 'user' ? 'You' : 'Aetheris'}
                      </span>
                      {typeof msg.evaluationScore === 'number' && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums text-emerald-300 whitespace-nowrap">
                            Eval {Math.round(msg.evaluationScore * 100)}%
                          </span>
                        </>
                      )}
                      {msg.retrievedMemoryIds && msg.retrievedMemoryIds.length > 0 && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums whitespace-nowrap">
                            {msg.retrievedMemoryIds.length} memories retrieved
                          </span>
                        </>
                      )}
                      {msg.role === 'assistant' && voice.speechOutputSupported && (
                        <>
                          <span aria-hidden="true">·</span>
                          <button
                            type="button"
                            onClick={() => voice.speakText(msg.content, true)}
                            className="text-sky-300 hover:text-sky-200 underline underline-offset-2 whitespace-nowrap cursor-pointer"
                          >
                            Read aloud
                          </button>
                        </>
                      )}
                    </div>
                    <p className="text-[13px] text-slate-200 leading-relaxed whitespace-pre-wrap">
                      {msg.content}
                    </p>
                  </div>
                ))}

                {streamingText && (
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-[11px] text-amber-300 font-mono font-semibold">
                      <span>Aetheris</span>
                      <span aria-hidden="true">·</span>
                      <span className="text-slate-400 font-normal">Streaming</span>
                    </div>
                    <p className="text-[13px] text-white leading-relaxed whitespace-pre-wrap">
                      {streamingText}
                    </p>
                  </div>
                )}
                <div ref={transcriptEndRef} />
              </div>

              {/* Prompt Input + Voice I/O Bar */}
              <div className="border-t border-white/8 px-3.5 py-2.5 space-y-1.5">
                {promptValidation && (
                  <p role="alert" className="text-xs text-rose-300 px-1">
                    {promptValidation}
                  </p>
                )}
                <form onSubmit={handleSubmitPrompt} className="flex items-center gap-2">
                  <label htmlFor="companion-prompt" className="sr-only">
                    Message Aetheris
                  </label>
                  <input
                    id="companion-prompt"
                    type="text"
                    value={promptInput}
                    onChange={(e) => {
                      setPromptInput(e.target.value);
                      if (promptValidation) setPromptValidation(null);
                    }}
                    placeholder="Ask Aetheris or share a preference to evolve its memory constellation..."
                    className="flex-1 min-w-0 rounded-lg border border-white/10 bg-[#070B12] px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                  />

                  <button
                    type="button"
                    onClick={() =>
                      voice.toggleListening(
                        (interim) => {
                          setPromptInput(interim);
                          setPromptValidation(null);
                        },
                        (finalText) => {
                          setPromptValidation(null);
                          if (voice.autoSendVoice) {
                            setPromptInput('');
                            void onSendMessage(finalText);
                          } else {
                            setPromptInput(finalText);
                          }
                        },
                      )
                    }
                    disabled={!voice.speechInputSupported}
                    aria-label={voice.listening ? 'Stop voice input' : 'Start voice input'}
                    title={
                      voice.speechInputSupported
                        ? voice.listening
                          ? 'Stop listening'
                          : 'Speak prompt via Web Speech API'
                        : 'Web Speech recognition unavailable in this browser'
                    }
                    className={`p-2.5 rounded-lg border transition-colors shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                      voice.listening
                        ? 'border-cyan-400/60 bg-cyan-950/70 text-cyan-200'
                        : 'border-white/10 bg-[#101725] text-slate-300 hover:text-white'
                    }`}
                  >
                    {voice.listening ? (
                      <MicOff className="w-4 h-4" aria-hidden="true" />
                    ) : (
                      <Mic className="w-4 h-4" aria-hidden="true" />
                    )}
                  </button>

                  {voice.speaking ? (
                    <button
                      type="button"
                      onClick={voice.stopSpeaking}
                      aria-label="Stop speaking"
                      title="Stop speech playback"
                      className="p-2.5 rounded-lg border border-amber-400/50 bg-amber-950/60 text-amber-200 hover:bg-amber-900/60 transition-colors shrink-0 cursor-pointer"
                    >
                      <Square className="w-4 h-4" aria-hidden="true" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => voice.setSpeakReplies(!voice.speakReplies)}
                      disabled={!voice.speechOutputSupported}
                      aria-label={
                        voice.speakReplies ? 'Mute spoken replies' : 'Enable spoken replies'
                      }
                      title={
                        voice.speakReplies
                          ? 'Spoken replies enabled (synced to 3D core)'
                          : 'Enable spoken companion responses'
                      }
                      className={`p-2.5 rounded-lg border transition-colors shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                        voice.speakReplies
                          ? 'border-sky-400/50 bg-sky-950/60 text-sky-200'
                          : 'border-white/10 bg-[#101725] text-slate-300 hover:text-white'
                      }`}
                    >
                      {voice.speakReplies ? (
                        <Volume2 className="w-4 h-4" aria-hidden="true" />
                      ) : (
                        <VolumeX className="w-4 h-4" aria-hidden="true" />
                      )}
                    </button>
                  )}

                  <button
                    type="submit"
                    disabled={isBusy}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 cursor-pointer"
                  >
                    <Send className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{isBusy ? 'Thinking' : 'Send'}</span>
                  </button>
                </form>

                <div className="hidden sm:flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5 text-[11px] text-slate-400">
                  <span className="shrink-0 text-slate-500">Try:</span>
                  {QUICK_PROMPTS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => {
                        setPromptInput(q);
                        setPromptValidation(null);
                      }}
                      className="text-slate-400 hover:text-sky-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: SPATIAL MEMORY CONSTELLATION EXPLORER */}
          {activeTab === 'memories' && (
            <div className="flex flex-col h-[228px]">
              <div className="flex items-center justify-between gap-2 border-b border-white/8 px-4 py-2 overflow-x-auto">
                <div className="flex items-center gap-1">
                  {(['all', 'preference', 'fact', 'correction', 'insight', 'rule'] as const).map(
                    (cat) => (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setMemoryFilter(cat)}
                        className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          memoryFilter === cat
                            ? 'bg-slate-800 text-white'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {cat}
                      </button>
                    ),
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => setShowAddMemory((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-[#121A2B] px-2.5 py-1 text-xs font-medium text-sky-300 hover:bg-slate-800 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{showAddMemory ? 'Cancel' : 'Anchor Memory'}</span>
                </button>
              </div>

              <div className="flex-1 overflow-y-auto px-4 py-2.5 space-y-2 spatial-scroll">
                {showAddMemory && (
                  <form
                    onSubmit={handleCreateMemory}
                    className="rounded-xl border border-white/10 bg-[#080D16] p-3 space-y-2 mb-2"
                  >
                    {memFormError && (
                      <p role="alert" className="text-xs text-rose-300">
                        {memFormError}
                      </p>
                    )}
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                      <input
                        type="text"
                        aria-label="Memory summary"
                        placeholder="Short node label (e.g. Prefers Rust benchmarks)"
                        value={newMemSummary}
                        onChange={(e) => setNewMemSummary(e.target.value)}
                        className="sm:col-span-2 rounded-lg border border-white/10 bg-[#0E1525] px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                      />
                      <select
                        aria-label="Memory category"
                        value={newMemCategory}
                        onChange={(e) => setNewMemCategory(e.target.value as MemoryCategory)}
                        className="rounded-lg border border-white/10 bg-[#0E1525] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400/60 focus:outline-none"
                      >
                        <option value="preference">Preference</option>
                        <option value="fact">Fact</option>
                        <option value="correction">Correction</option>
                        <option value="insight">Insight</option>
                        <option value="rule">Rule</option>
                      </select>
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        aria-label="Memory details"
                        placeholder="Distilled insight stored in SQLite vector memory..."
                        value={newMemContent}
                        onChange={(e) => setNewMemContent(e.target.value)}
                        className="flex-1 rounded-lg border border-white/10 bg-[#0E1525] px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                      />
                      <button
                        type="submit"
                        className="rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Save Node
                      </button>
                    </div>
                  </form>
                )}

                {filteredMemories.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-400">
                    No memories match this category yet.
                  </p>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {filteredMemories.map((mem) => {
                      const isSelected = mem.id === selectedMemoryId;
                      return (
                        <div
                          key={mem.id}
                          className={`flex items-start justify-between gap-2 rounded-xl border px-3 py-2.5 transition-colors ${
                            isSelected
                              ? 'border-sky-400/50 bg-[#121D31]'
                              : 'border-white/8 bg-[#0E1523] hover:border-white/18'
                          }`}
                        >
                          <button
                            type="button"
                            data-memory-id={mem.id}
                            onClick={() => onSelectMemory(mem.id, true)}
                            className="text-left min-w-0 flex-1 space-y-0.5 cursor-pointer"
                          >
                            <div className="flex items-center gap-2 text-[11px] text-slate-400">
                              <span
                                className="font-mono font-semibold uppercase"
                                style={{ color: CATEGORY_HEX[mem.category] }}
                              >
                                {mem.category}
                              </span>
                              <span aria-hidden="true">·</span>
                              <span className="font-mono tabular-nums">
                                {Math.round(mem.utilityScore * 100)}% utility
                              </span>
                            </div>
                            <div className="text-xs font-semibold text-slate-100 truncate">
                              {mem.summary}
                            </div>
                            <div className="text-[11px] text-slate-400 line-clamp-2">
                              {mem.content}
                            </div>
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteMemory(mem.id)}
                            aria-label={`Delete memory ${mem.summary}`}
                            className="p-1.5 rounded-md text-slate-500 hover:text-rose-300 hover:bg-rose-500/10 shrink-0 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 3: LIVE SELF-EVOLUTION LOG */}
          {activeTab === 'evolution' && (
            <div className="h-[228px] overflow-y-auto px-4 py-3 space-y-2.5 spatial-scroll">
              {evolutionLog.length === 0 ? (
                <p className="py-10 text-center text-xs text-slate-400">
                  Self-evolution mutations will appear here after your next interaction.
                </p>
              ) : (
                evolutionLog.map((entry) => (
                  <div
                    key={entry.id}
                    className="rounded-xl border border-white/8 bg-[#0E1523] px-3.5 py-2.5 space-y-1.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                      <div className="flex items-center gap-2">
                        <span
                          className={`font-mono font-semibold uppercase ${
                            entry.action === 'rule_added' || entry.action === 'rule_updated'
                              ? 'text-rose-300'
                              : 'text-emerald-300'
                          }`}
                        >
                          {entry.action.replace('_', ' ')}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums text-slate-300">
                          Signal {Math.round(entry.signalScore * 100)}%
                        </span>
                      </div>
                      <time className="font-mono tabular-nums text-slate-500">
                        {new Date(entry.timestamp).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </time>
                    </div>
                    <p className="text-xs font-medium text-slate-100">{entry.signalSummary}</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-0.5 text-[11px]">
                      <div className="rounded-lg bg-[#080C14] px-2.5 py-1.5 text-slate-400">
                        <span className="font-mono text-slate-500 mr-1.5">Before:</span>
                        {entry.beforeText}
                      </div>
                      <div className="rounded-lg bg-[#0D1A22] px-2.5 py-1.5 text-slate-200">
                        <span className="font-mono text-sky-300 mr-1.5">After:</span>
                        {entry.afterText}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {/* TAB 4: DYNAMIC PERSONA RULESET */}
          {activeTab === 'rules' && (
            <div className="flex flex-col h-[228px]">
              <div className="flex items-center justify-between gap-2 border-b border-white/8 px-4 py-2">
                <span className="text-xs text-slate-400">
                  Injected dynamically into Gemini 2.5 Pro system instructions on every turn
                </span>
                <button
                  type="button"
                  onClick={() => setShowAddRule((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-[#121A2B] px-2.5 py-1 text-xs font-medium text-sky-300 hover:bg-slate-800 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{showAddRule ? 'Cancel' : 'Add Rule'}</span>
                </button>
              </div>

              <div className="flex-1 overflow-y-auto px-4 py-2.5 space-y-2 spatial-scroll">
                {showAddRule && (
                  <form
                    onSubmit={handleCreateRule}
                    className="rounded-xl border border-white/10 bg-[#080D16] p-3 space-y-2 mb-2"
                  >
                    {ruleFormError && (
                      <p role="alert" className="text-xs text-rose-300">
                        {ruleFormError}
                      </p>
                    )}
                    <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
                      <input
                        type="text"
                        aria-label="Rule title"
                        placeholder="Rule title (e.g. Include Complexity Bounds)"
                        value={newRuleTitle}
                        onChange={(e) => setNewRuleTitle(e.target.value)}
                        className="sm:col-span-2 rounded-lg border border-white/10 bg-[#0E1525] px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                      />
                      <select
                        aria-label="Rule category"
                        value={newRuleCategory}
                        onChange={(e) =>
                          setNewRuleCategory(e.target.value as PersonaRule['category'])
                        }
                        className="rounded-lg border border-white/10 bg-[#0E1525] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400/60 focus:outline-none"
                      >
                        <option value="structure">Structure</option>
                        <option value="tone">Tone</option>
                        <option value="domain">Domain</option>
                        <option value="constraint">Constraint</option>
                      </select>
                      <input
                        type="number"
                        aria-label="Rule priority"
                        min={1}
                        max={10}
                        value={newRulePriority}
                        onChange={(e) => setNewRulePriority(Number(e.target.value))}
                        className="rounded-lg border border-white/10 bg-[#0E1525] px-3 py-1.5 text-xs font-mono tabular-nums text-slate-100 focus:border-sky-400/60 focus:outline-none"
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        aria-label="Rule directive"
                        placeholder="Directive injected into the companion's system prompt..."
                        value={newRuleDirective}
                        onChange={(e) => setNewRuleDirective(e.target.value)}
                        className="flex-1 rounded-lg border border-white/10 bg-[#0E1525] px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                      />
                      <button
                        type="submit"
                        className="rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Save Rule
                      </button>
                    </div>
                  </form>
                )}

                {rules.map((rule) => (
                  <div
                    key={rule.id}
                    className={`flex items-start justify-between gap-3 rounded-xl border px-3.5 py-2.5 transition-colors ${
                      rule.active
                        ? 'border-white/10 bg-[#0E1523]'
                        : 'border-white/5 bg-[#090D15] opacity-60'
                    }`}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-2 text-[11px] text-slate-400">
                        <span className="font-mono tabular-nums text-amber-300">
                          P{rule.priority}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span className="capitalize">{rule.category}</span>
                        <span aria-hidden="true">·</span>
                        <span className="capitalize">
                          {rule.origin === 'autonomous'
                            ? 'Learned autonomously'
                            : rule.origin === 'user'
                              ? 'User-defined'
                              : 'Baseline'}
                        </span>
                      </div>
                      <div className="text-xs font-semibold text-slate-100">{rule.title}</div>
                      <p className="text-[11px] text-slate-300 leading-relaxed">
                        {rule.directive}
                      </p>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => onToggleRuleActive(rule.id, !rule.active)}
                        aria-label={`${rule.active ? 'Pause' : 'Enable'} rule ${rule.title}`}
                        className={`rounded-md border px-2.5 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer ${
                          rule.active
                            ? 'border-emerald-400/30 bg-emerald-950/50 text-emerald-200'
                            : 'border-white/10 bg-slate-900 text-slate-400'
                        }`}
                      >
                        {rule.active ? 'Active' : 'Paused'}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteRule(rule.id)}
                        aria-label={`Delete rule ${rule.title}`}
                        className="p-1.5 rounded-md text-slate-500 hover:text-rose-300 hover:bg-rose-500/10 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 5: SPATIAL CAMERA & WEBXR CONTROLS */}
          {activeTab === 'spatial' && (
            <div className="h-[228px] overflow-y-auto px-4 py-3.5 space-y-4 spatial-scroll">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="text-xs font-semibold text-slate-200">Camera Vantage</div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        { id: 'overview', label: 'Observatory Overview' },
                        { id: 'core', label: 'AI Core Close-Up' },
                        { id: 'constellation', label: 'Constellation Top' },
                        { id: 'console', label: '3D Console Arc' },
                      ] as const
                    ).map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => onCameraPreset(preset.id)}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          cameraPreset === preset.id
                            ? 'border-sky-400/50 bg-sky-950/60 text-sky-200'
                            : 'border-white/10 bg-[#0E1523] text-slate-300 hover:text-white'
                        }`}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="text-xs font-semibold text-slate-200">In-Scene 3D Panels</div>
                  <button
                    type="button"
                    onClick={onToggleSpatialPanels}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#0E1523] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {showSpatialPanels ? (
                      <>
                        <Eye className="w-3.5 h-3.5 text-sky-300" aria-hidden="true" />
                        <span>3D Arcs Visible</span>
                      </>
                    ) : (
                      <>
                        <EyeOff className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
                        <span>3D Arcs Hidden</span>
                      </>
                    )}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2 border-t border-white/8 text-xs">
                <div className="space-y-0.5">
                  <div className="text-slate-500">Graphics Backend</div>
                  <div className="font-mono text-slate-200">
                    {capabilities?.rendererBackend || 'Initializing...'}
                  </div>
                </div>
                <div className="space-y-0.5">
                  <div className="text-slate-500">WebXR Hand Tracking</div>
                  <div className="font-mono text-slate-200">
                    {handTelemetry.connectedHands > 0
                      ? `${handTelemetry.connectedHands} hands · ${handTelemetry.activePinches} pinch`
                      : 'Pinch ready (Shift+Drag on desktop)'}
                  </div>
                </div>
                <div className="space-y-0.5">
                  <div className="text-slate-500">Constellation Placement</div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono tabular-nums text-slate-200">
                      {handTelemetry.pinnedCount} pinned
                    </span>
                    <button
                      type="button"
                      onClick={onResetConstellationLayout}
                      className="text-sky-300 hover:text-sky-200 underline underline-offset-2 whitespace-nowrap cursor-pointer"
                    >
                      Reset Layout
                    </button>
                  </div>
                </div>
                <div className="space-y-0.5">
                  <div className="text-slate-500">Gestures</div>
                  <div className="text-slate-300">
                    Pinch node to move & rotate · Two-hand pinch to orbit graph
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
