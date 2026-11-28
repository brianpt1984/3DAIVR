export type CognitiveState =
  | 'idle'
  | 'retrieving_memory'
  | 'generating'
  | 'evaluating'
  | 'self_improving';

export type VoicePhase = 'silent' | 'listening' | 'speaking';

export type MemoryCategory = 'preference' | 'fact' | 'correction' | 'insight' | 'rule';

export interface MemoryNode {
  id: string;
  content: string;
  summary: string;
  category: MemoryCategory;
  utilityScore: number; // 0..1
  accessCount: number;
  createdAt: string;
  lastAccessedAt: string;
  embedding?: number[];
  sourceTurnId?: string;
}

export interface MemoryEdge {
  source: string;
  target: string;
  weight: number; // 0..1 semantic cosine similarity
}

export interface PersonaRule {
  id: string;
  title: string;
  directive: string;
  category: 'tone' | 'structure' | 'domain' | 'constraint';
  priority: number; // 1..10
  active: boolean;
  origin: 'seed' | 'autonomous' | 'user';
  updatedAt: string;
}

export interface EvolutionLogEntry {
  id: string;
  turnId: string;
  timestamp: string;
  signalScore: number; // 0..1 implicit user signal score
  signalSummary: string;
  action: 'rule_added' | 'rule_updated' | 'memory_assimilated' | 'memory_pruned' | 'baseline';
  beforeText: string;
  afterText: string;
  relatedMemoryId?: string;
  relatedRuleId?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  evaluationScore?: number;
  evaluationNote?: string;
  retrievedMemoryIds?: string[];
  cycleCount?: number;
  modelUsed?: string;
}

export interface SpatialSnapshot {
  cognitiveState: CognitiveState;
  memories: MemoryNode[];
  edges: MemoryEdge[];
  rules: PersonaRule[];
  evolutionLog: EvolutionLogEntry[];
  messages: ChatMessage[];
  stats: {
    totalInteractions: number;
    avgEvaluationScore: number;
    activeRulesCount: number;
    memoryCount: number;
  };
}

export type CameraPreset = 'overview' | 'core' | 'constellation' | 'console';

export type WsServerEvent =
  | { type: 'init'; payload: SpatialSnapshot }
  | { type: 'cognitive_state'; state: CognitiveState; detail: string; turnId?: string }
  | { type: 'retrieved_memories'; turnId: string; memoryIds: string[] }
  | { type: 'token'; turnId: string; delta: string; cycle: number }
  | {
      type: 'evaluation';
      turnId: string;
      score: number;
      passed: boolean;
      feedback: string;
      cycle: number;
    }
  | { type: 'assistant_complete'; message: ChatMessage }
  | { type: 'memory_node_added'; node: MemoryNode; edges: MemoryEdge[] }
  | { type: 'memory_node_removed'; id: string; edges: MemoryEdge[] }
  | { type: 'persona_evolved'; rule: PersonaRule; logEntry: EvolutionLogEntry }
  | { type: 'rule_removed'; id: string }
  | { type: 'evolution_logged'; logEntry: EvolutionLogEntry }
  | { type: 'error'; message: string; turnId?: string };

export type WsClientEvent =
  | { type: 'user_message'; content: string; sessionId?: string }
  | { type: 'sync_request' }
  | { type: 'ping' };
