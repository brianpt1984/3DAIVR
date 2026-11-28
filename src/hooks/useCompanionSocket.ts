import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ChatMessage,
  CognitiveState,
  EvolutionLogEntry,
  MemoryCategory,
  MemoryEdge,
  MemoryNode,
  PersonaRule,
  SpatialSnapshot,
  WsClientEvent,
  WsServerEvent,
} from '../shared/types';

export interface CompanionSocketState {
  connected: boolean;
  loading: boolean;
  cognitiveState: CognitiveState;
  cognitiveDetail: string;
  memories: MemoryNode[];
  edges: MemoryEdge[];
  rules: PersonaRule[];
  evolutionLog: EvolutionLogEntry[];
  messages: ChatMessage[];
  streamingText: string;
  activeRetrievedIds: string[];
  lastEvaluation: { score: number; passed: boolean; feedback: string; cycle: number } | null;
  errorMessage: string | null;
  sendMessage: (content: string) => Promise<void>;
  addMemory: (input: {
    summary: string;
    content: string;
    category: MemoryCategory;
  }) => Promise<string | null>;
  deleteMemory: (id: string) => Promise<void>;
  addRule: (input: {
    title: string;
    directive: string;
    category: PersonaRule['category'];
    priority: number;
  }) => Promise<string | null>;
  toggleRuleActive: (id: string, active: boolean) => Promise<void>;
  deleteRule: (id: string) => Promise<void>;
  clearError: () => void;
}

export function useCompanionSocket(
  onAssistantReply?: (text: string) => void,
): CompanionSocketState {
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const [cognitiveState, setCognitiveState] = useState<CognitiveState>('idle');
  const [cognitiveDetail, setCognitiveDetail] = useState('Ready');
  const [memories, setMemories] = useState<MemoryNode[]>([]);
  const [edges, setEdges] = useState<MemoryEdge[]>([]);
  const [rules, setRules] = useState<PersonaRule[]>([]);
  const [evolutionLog, setEvolutionLog] = useState<EvolutionLogEntry[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streamingText, setStreamingText] = useState('');
  const [activeRetrievedIds, setActiveRetrievedIds] = useState<string[]>([]);
  const [lastEvaluation, setLastEvaluation] = useState<{
    score: number;
    passed: boolean;
    feedback: string;
    cycle: number;
  } | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const currentCycleRef = useRef<number>(1);
  const replyCallbackRef = useRef(onAssistantReply);
  replyCallbackRef.current = onAssistantReply;

  const applySnapshot = useCallback((snap: SpatialSnapshot) => {
    setCognitiveState(snap.cognitiveState);
    setMemories(snap.memories);
    setEdges(snap.edges);
    setRules(snap.rules);
    setEvolutionLog(snap.evolutionLog);
    setMessages(snap.messages);
    setLoading(false);
  }, []);

  const handleServerEvent = useCallback(
    (event: WsServerEvent) => {
      switch (event.type) {
        case 'init':
          applySnapshot(event.payload);
          break;
        case 'cognitive_state':
          setCognitiveState(event.state);
          setCognitiveDetail(event.detail);
          break;
        case 'retrieved_memories':
          setActiveRetrievedIds(event.memoryIds);
          break;
        case 'token':
          if (event.cycle !== currentCycleRef.current) {
            currentCycleRef.current = event.cycle;
            setStreamingText(event.delta);
          } else {
            setStreamingText((prev) => prev + event.delta);
          }
          break;
        case 'evaluation':
          setLastEvaluation({
            score: event.score,
            passed: event.passed,
            feedback: event.feedback,
            cycle: event.cycle,
          });
          break;
        case 'assistant_complete':
          setStreamingText('');
          currentCycleRef.current = 1;
          setMessages((prev) => {
            if (prev.some((m) => m.id === event.message.id)) return prev;
            return [...prev, event.message];
          });
          replyCallbackRef.current?.(event.message.content);
          break;
        case 'memory_node_added':
          setMemories((prev) => {
            if (prev.some((m) => m.id === event.node.id)) return prev;
            return [event.node, ...prev];
          });
          setEdges(event.edges);
          break;
        case 'memory_node_removed':
          setMemories((prev) => prev.filter((m) => m.id !== event.id));
          setEdges(event.edges);
          break;
        case 'persona_evolved':
          setRules((prev) => {
            const exists = prev.some((r) => r.id === event.rule.id);
            const next = exists
              ? prev.map((r) => (r.id === event.rule.id ? event.rule : r))
              : [event.rule, ...prev];
            return [...next].sort((a, b) => b.priority - a.priority);
          });
          setEvolutionLog((prev) => {
            if (prev.some((e) => e.id === event.logEntry.id)) return prev;
            return [event.logEntry, ...prev];
          });
          break;
        case 'rule_removed':
          setRules((prev) => prev.filter((r) => r.id !== event.id));
          break;
        case 'evolution_logged':
          setEvolutionLog((prev) => {
            if (prev.some((e) => e.id === event.logEntry.id)) return prev;
            return [event.logEntry, ...prev];
          });
          break;
        case 'error':
          setStreamingText('');
          setErrorMessage(event.message);
          break;
      }
    },
    [applySnapshot],
  );

  useEffect(() => {
    let active = true;

    // Initial REST hydration for instant first paint even before WebSocket handshake
    fetch('/api/state')
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error('Failed to load state'))))
      .then((snap: SpatialSnapshot) => {
        if (active) applySnapshot(snap);
      })
      .catch(() => {
        if (active) setLoading(false);
      });

    const connect = () => {
      if (!active) return;
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/chat`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!active) return;
        setConnected(true);
      };

      ws.onmessage = (evt) => {
        if (!active) return;
        try {
          const parsed = JSON.parse(String(evt.data)) as WsServerEvent;
          handleServerEvent(parsed);
        } catch {
          // Ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setConnected(false);
        reconnectTimerRef.current = window.setTimeout(connect, 2400);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();

    return () => {
      active = false;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      wsRef.current?.close();
    };
  }, [applySnapshot, handleServerEvent]);

  const sendMessage = useCallback(async (rawContent: string) => {
    const content = rawContent.trim();
    if (!content) return;
    setErrorMessage(null);
    setStreamingText('');
    currentCycleRef.current = 1;

    const optimisticUserMsg: ChatMessage = {
      id: `local_${Date.now()}`,
      role: 'user',
      content,
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUserMsg]);

    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      const payload: WsClientEvent = { type: 'user_message', content };
      ws.send(JSON.stringify(payload));
      return;
    }

    // REST fallback if WebSocket is reconnecting
    try {
      const res = await fetch('/api/interact', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content }),
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorMessage(data.error || 'Interaction failed.');
        return;
      }
      if (data.snapshot) {
        applySnapshot(data.snapshot as SpatialSnapshot);
      }
    } catch {
      setErrorMessage('Network error communicating with the companion backend.');
    }
  }, [applySnapshot]);

  const addMemory = useCallback(
    async (input: { summary: string; content: string; category: MemoryCategory }) => {
      try {
        const res = await fetch('/api/memories', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(input),
        });
        const data = await res.json();
        if (!res.ok) {
          return data.error || 'Could not anchor memory.';
        }
        return null;
      } catch {
        return 'Network error while anchoring memory.';
      }
    },
    [],
  );

  const deleteMemory = useCallback(async (id: string) => {
    try {
      const res = await fetch(`/api/memories/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (res.ok) {
        const data = await res.json();
        setMemories((prev) => prev.filter((m) => m.id !== id));
        if (data.edges) setEdges(data.edges);
      }
    } catch {
      setErrorMessage('Could not delete memory node.');
    }
  }, []);

  const addRule = useCallback(
    async (input: {
      title: string;
      directive: string;
      category: PersonaRule['category'];
      priority: number;
    }) => {
      try {
        const res = await fetch('/api/rules', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(input),
        });
        const data = await res.json();
        if (!res.ok) {
          return data.error || 'Could not save persona rule.';
        }
        return null;
      } catch {
        return 'Network error while saving persona rule.';
      }
    },
    [],
  );

  const toggleRuleActive = useCallback(async (id: string, active: boolean) => {
    try {
      const res = await fetch(`/api/rules/${encodeURIComponent(id)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.rule) {
          setRules((prev) => prev.map((r) => (r.id === id ? data.rule : r)));
        }
      }
    } catch {
      setErrorMessage('Could not update persona rule.');
    }
  }, []);

  const deleteRule = useCallback(async (id: string) => {
    try {
      const res = await fetch(`/api/rules/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (res.ok) {
        setRules((prev) => prev.filter((r) => r.id !== id));
      }
    } catch {
      setErrorMessage('Could not delete persona rule.');
    }
  }, []);

  const clearError = useCallback(() => setErrorMessage(null), []);

  return {
    connected,
    loading,
    cognitiveState,
    cognitiveDetail,
    memories,
    edges,
    rules,
    evolutionLog,
    messages,
    streamingText,
    activeRetrievedIds,
    lastEvaluation,
    errorMessage,
    sendMessage,
    addMemory,
    deleteMemory,
    addRule,
    toggleRuleActive,
    deleteRule,
    clearError,
  };
}
