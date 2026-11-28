import Database from 'better-sqlite3';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type {
  ChatMessage,
  CognitiveState,
  EvolutionLogEntry,
  MemoryCategory,
  MemoryEdge,
  MemoryNode,
  PersonaRule,
  SpatialSnapshot,
} from '../src/shared/types';
import {
  computeSemanticEdges,
  deterministicTextEmbedding,
  rankMemoriesResponseAware,
} from '../src/shared/vectorMath';

function floatArrayToBuffer(vec: number[]): Buffer {
  const f32 = new Float32Array(vec);
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
}

function bufferToFloatArray(buf: Buffer | null | undefined): number[] | undefined {
  if (!buf || buf.byteLength === 0 || buf.byteLength % 4 !== 0) return undefined;
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  return Array.from(f32);
}

export class MemoryStore {
  private db: Database.Database;
  private cognitiveState: CognitiveState = 'idle';

  constructor(dbPath?: string) {
    const rawPath = dbPath || process.env.SQLITE_DB_PATH || './data/aetheris_memory.db';
    const resolved = path.resolve(process.cwd(), rawPath);
    fs.mkdirSync(path.dirname(resolved), { recursive: true });

    this.db = new Database(resolved);
    this.db.pragma('journal_mode = WAL');
    this.db.pragma('foreign_keys = ON');
    this.initSchema();
    this.seedIfEmpty();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        content TEXT NOT NULL,
        summary TEXT NOT NULL,
        category TEXT NOT NULL,
        utility_score REAL NOT NULL DEFAULT 0.75,
        access_count INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        last_accessed_at TEXT NOT NULL,
        embedding_blob BLOB,
        source_turn_id TEXT
      );

      CREATE TABLE IF NOT EXISTS persona_rules (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        directive TEXT NOT NULL,
        category TEXT NOT NULL,
        priority INTEGER NOT NULL DEFAULT 5,
        active INTEGER NOT NULL DEFAULT 1,
        origin TEXT NOT NULL DEFAULT 'seed',
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS evolution_logs (
        id TEXT PRIMARY KEY,
        turn_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        signal_score REAL NOT NULL,
        signal_summary TEXT NOT NULL,
        action TEXT NOT NULL,
        before_text TEXT NOT NULL,
        after_text TEXT NOT NULL,
        related_memory_id TEXT,
        related_rule_id TEXT
      );

      CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        evaluation_score REAL,
        evaluation_note TEXT,
        retrieved_memory_ids TEXT,
        cycle_count INTEGER,
        model_used TEXT
      );

      CREATE TABLE IF NOT EXISTS graph_checkpoints (
        turn_id TEXT PRIMARY KEY,
        state_json TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
    `);
  }

  private seedIfEmpty(): void {
    const memCountRow = this.db
      .prepare('SELECT COUNT(*) as count FROM memories')
      .get() as { count: number };

    if (memCountRow.count > 0) return;

    const now = Date.now();
    const isoOffset = (minsAgo: number) => new Date(now - minsAgo * 60_000).toISOString();

    const seedMemories: Array<{
      id: string;
      summary: string;
      content: string;
      category: MemoryCategory;
      utilityScore: number;
      minsAgo: number;
    }> = [
      {
        id: 'mem_arch_precision',
        summary: 'Prefers concise systems diagrams & metrics',
        content:
          'User prefers direct, structured architectural answers backed by concrete latency budgets and memory footprints rather than lengthy prose.',
        category: 'preference',
        utilityScore: 0.94,
        minsAgo: 420,
      },
      {
        id: 'mem_webxr_passthrough',
        summary: 'WebXR headset passthrough & 6DoF gestures',
        content:
          'Target spatial hardware includes standalone WebXR headsets supporting immersive-vr, immersive-ar passthrough, and 6DoF hand-tracking pinch selection.',
        category: 'fact',
        utilityScore: 0.88,
        minsAgo: 310,
      },
      {
        id: 'mem_memory_selection',
        summary: 'Response-aware pruning prevents context bloat',
        content:
          'Distilled memories must be ranked by semantic relevance, utility weight, and diversity similarity so retrieval stays sharp under 5 nodes per turn.',
        category: 'insight',
        utilityScore: 0.91,
        minsAgo: 215,
      },
      {
        id: 'mem_correction_jargon',
        summary: 'Avoid speculative filler; state trade-offs plainly',
        content:
          'Correction from earlier session: never pad technical explanations with generic hype or rhetorical openers—lead immediately with the mechanism and trade-offs.',
        category: 'correction',
        utilityScore: 0.96,
        minsAgo: 145,
      },
      {
        id: 'mem_spatial_comfort',
        summary: 'Keep curved 3D console within 1.8m–3.5m focal arc',
        content:
          'Ergonomic spatial UX insight: floating curved panels should stay outside the core collision radius with high-DPI contrast typography for vergence comfort.',
        category: 'insight',
        utilityScore: 0.85,
        minsAgo: 90,
      },
      {
        id: 'mem_async_reflection',
        summary: 'Non-blocking post-turn assimilation loop',
        content:
          'Self-improvement reflection runs asynchronously after token streaming finishes so persona rule updates and vector persistence add zero perceived latency.',
        category: 'rule',
        utilityScore: 0.9,
        minsAgo: 45,
      },
    ];

    const insertMem = this.db.prepare(`
      INSERT INTO memories (id, content, summary, category, utility_score, access_count, created_at, last_accessed_at, embedding_blob, source_turn_id)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    for (const m of seedMemories) {
      const vec = deterministicTextEmbedding(`${m.summary} ${m.content}`);
      const ts = isoOffset(m.minsAgo);
      insertMem.run(
        m.id,
        m.content,
        m.summary,
        m.category,
        m.utilityScore,
        2,
        ts,
        ts,
        floatArrayToBuffer(vec),
        'seed_boot',
      );
    }

    const seedRules: Array<Omit<PersonaRule, 'updatedAt'> & { minsAgo: number }> = [
      {
        id: 'rule_concise_arch',
        title: 'Lead with Architectural Clarity',
        directive:
          'Answer with structured reasoning, concrete constraints, and clear next steps; omit filler introductions.',
        category: 'structure',
        priority: 9,
        active: true,
        origin: 'autonomous',
        minsAgo: 380,
      },
      {
        id: 'rule_spatial_awareness',
        title: 'Spatial & Multimodal Grounding',
        directive:
          'When discussing 3D interfaces or WebXR workflows, consider depth ergonomics, frame budgets, and graceful desktop fallbacks.',
        category: 'domain',
        priority: 8,
        active: true,
        origin: 'seed',
        minsAgo: 300,
      },
      {
        id: 'rule_implicit_adaptation',
        title: 'Honor User Corrections Immediately',
        directive:
          'Treat any user correction or preference signal as a high-priority constraint across future turns without asking for manual confirmation.',
        category: 'constraint',
        priority: 10,
        active: true,
        origin: 'autonomous',
        minsAgo: 145,
      },
      {
        id: 'rule_calm_tone',
        title: 'Measured Technical Voice',
        directive:
          'Maintain a calm, collaborative, studio-grade engineering tone—crisp, transparent about uncertainty, and concise for voice readback.',
        category: 'tone',
        priority: 7,
        active: true,
        origin: 'seed',
        minsAgo: 95,
      },
    ];

    const insertRule = this.db.prepare(`
      INSERT INTO persona_rules (id, title, directive, category, priority, active, origin, updated_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `);

    for (const r of seedRules) {
      insertRule.run(
        r.id,
        r.title,
        r.directive,
        r.category,
        r.priority,
        r.active ? 1 : 0,
        r.origin,
        isoOffset(r.minsAgo),
      );
    }

    const seedLogs: Array<Omit<EvolutionLogEntry, 'timestamp'> & { minsAgo: number }> = [
      {
        id: 'evo_1',
        turnId: 'turn_seed_1',
        signalScore: 0.91,
        signalSummary: 'Implicit preference detected: direct systems answers over verbose summaries',
        action: 'rule_added',
        beforeText: 'Default conversational style without length or structure constraints.',
        afterText:
          'Lead with Architectural Clarity — structured reasoning, concrete constraints, zero filler openers.',
        relatedRuleId: 'rule_concise_arch',
        relatedMemoryId: 'mem_arch_precision',
        minsAgo: 380,
      },
      {
        id: 'evo_2',
        turnId: 'turn_seed_2',
        signalScore: 0.87,
        signalSummary: 'Correction signal assimilated: state trade-offs directly without hype',
        action: 'rule_updated',
        beforeText: 'Prioritize helpfulness and thorough coverage of alternative ideas.',
        afterText:
          'Honor User Corrections Immediately — elevate user style deltas and surface engineering trade-offs upfront.',
        relatedRuleId: 'rule_implicit_adaptation',
        relatedMemoryId: 'mem_correction_jargon',
        minsAgo: 145,
      },
      {
        id: 'evo_3',
        turnId: 'turn_seed_3',
        signalScore: 0.93,
        signalSummary: 'Memory constellation calibrated for response-aware retrieval under 5 nodes',
        action: 'memory_assimilated',
        beforeText: 'Unfiltered top-k similarity retrieval risked repetitive prompt context.',
        afterText:
          'Assimilated diversity-pruned memory node weighting relevance (0.58), utility (0.26), and recency (0.10).',
        relatedMemoryId: 'mem_memory_selection',
        minsAgo: 45,
      },
    ];

    const insertLog = this.db.prepare(`
      INSERT INTO evolution_logs (id, turn_id, timestamp, signal_score, signal_summary, action, before_text, after_text, related_memory_id, related_rule_id)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    for (const l of seedLogs) {
      insertLog.run(
        l.id,
        l.turnId,
        isoOffset(l.minsAgo),
        l.signalScore,
        l.signalSummary,
        l.action,
        l.beforeText,
        l.afterText,
        l.relatedMemoryId ?? null,
        l.relatedRuleId ?? null,
      );
    }

    const insertMsg = this.db.prepare(`
      INSERT INTO messages (id, role, content, timestamp, evaluation_score, evaluation_note, retrieved_memory_ids, cycle_count, model_used)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    insertMsg.run(
      'msg_seed_1',
      'user',
      'Initialize the spatial memory constellation and summarize how your autonomous reflection loop operates.',
      isoOffset(18),
      null,
      null,
      null,
      null,
      null,
    );

    insertMsg.run(
      'msg_seed_2',
      'assistant',
      'Spatial memory constellation initialized with 6 anchored nodes and 4 active persona rules. On every turn, I retrieve the highest-utility relevant memories, synthesize a response with Gemini 2.5 Pro, run a rapid Gemini 2.5 Flash evaluation pass to refine clarity before delivery, and then trigger an asynchronous assimilation loop that distills new preferences or corrections into persistent vector nodes without blocking you.',
      isoOffset(17),
      0.93,
      'Concise, grounded in active persona rules, and directly addresses the reflection architecture.',
      JSON.stringify(['mem_arch_precision', 'mem_memory_selection', 'mem_async_reflection']),
      1,
      'gemini-2.5-pro',
    );
  }

  public setCognitiveState(state: CognitiveState): void {
    this.cognitiveState = state;
  }

  public getCognitiveState(): CognitiveState {
    return this.cognitiveState;
  }

  public listMemories(includeEmbeddings: boolean = false): MemoryNode[] {
    const rows = this.db
      .prepare(
        `SELECT id, content, summary, category, utility_score, access_count, created_at, last_accessed_at, embedding_blob, source_turn_id
         FROM memories
         ORDER BY created_at DESC`,
      )
      .all() as Array<{
      id: string;
      content: string;
      summary: string;
      category: MemoryCategory;
      utility_score: number;
      access_count: number;
      created_at: string;
      last_accessed_at: string;
      embedding_blob: Buffer | null;
      source_turn_id: string | null;
    }>;

    return rows.map((r) => ({
      id: r.id,
      content: r.content,
      summary: r.summary,
      category: r.category,
      utilityScore: r.utility_score,
      accessCount: r.access_count,
      createdAt: r.created_at,
      lastAccessedAt: r.last_accessed_at,
      embedding: includeEmbeddings ? bufferToFloatArray(r.embedding_blob) : undefined,
      sourceTurnId: r.source_turn_id ?? undefined,
    }));
  }

  public addMemory(input: {
    content: string;
    summary: string;
    category: MemoryCategory;
    utilityScore: number;
    embedding?: number[];
    sourceTurnId?: string;
  }): MemoryNode {
    const id = `mem_${crypto.randomBytes(5).toString('hex')}`;
    const now = new Date().toISOString();
    const vec =
      input.embedding && input.embedding.length > 0
        ? input.embedding
        : deterministicTextEmbedding(`${input.summary} ${input.content}`);

    const utility = Math.max(0.1, Math.min(1, Number(input.utilityScore) || 0.75));

    this.db
      .prepare(
        `INSERT INTO memories (id, content, summary, category, utility_score, access_count, created_at, last_accessed_at, embedding_blob, source_turn_id)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        input.content.trim(),
        input.summary.trim().slice(0, 96),
        input.category,
        utility,
        1,
        now,
        now,
        floatArrayToBuffer(vec),
        input.sourceTurnId ?? null,
      );

    return {
      id,
      content: input.content.trim(),
      summary: input.summary.trim().slice(0, 96),
      category: input.category,
      utilityScore: utility,
      accessCount: 1,
      createdAt: now,
      lastAccessedAt: now,
      sourceTurnId: input.sourceTurnId,
    };
  }

  public deleteMemory(id: string): boolean {
    const res = this.db.prepare('DELETE FROM memories WHERE id = ?').run(id);
    return res.changes > 0;
  }

  public touchMemories(ids: string[]): void {
    if (!ids.length) return;
    const now = new Date().toISOString();
    const stmt = this.db.prepare(
      'UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?',
    );
    const tx = this.db.transaction((targetIds: string[]) => {
      for (const id of targetIds) {
        stmt.run(now, id);
      }
    });
    tx(ids);
  }

  public selectMemoriesForQuery(
    queryText: string,
    queryEmbedding: number[] | null,
    maxResults: number = 5,
  ): MemoryNode[] {
    const all = this.listMemories(true);
    const ranked = rankMemoriesResponseAware(queryText, queryEmbedding, all, {
      maxResults,
    });
    const ids = ranked.map((r) => r.node.id);
    this.touchMemories(ids);
    return ranked.map(({ node }) => ({
      ...node,
      embedding: undefined,
    }));
  }

  public computeEdges(): MemoryEdge[] {
    const all = this.listMemories(true);
    return computeSemanticEdges(all, 0.22, 3);
  }

  public listRules(): PersonaRule[] {
    const rows = this.db
      .prepare(
        `SELECT id, title, directive, category, priority, active, origin, updated_at
         FROM persona_rules
         ORDER BY priority DESC, updated_at DESC`,
      )
      .all() as Array<{
      id: string;
      title: string;
      directive: string;
      category: PersonaRule['category'];
      priority: number;
      active: number;
      origin: PersonaRule['origin'];
      updated_at: string;
    }>;

    return rows.map((r) => ({
      id: r.id,
      title: r.title,
      directive: r.directive,
      category: r.category,
      priority: r.priority,
      active: r.active === 1,
      origin: r.origin,
      updatedAt: r.updated_at,
    }));
  }

  public upsertRule(input: {
    id?: string;
    title: string;
    directive: string;
    category: PersonaRule['category'];
    priority: number;
    active?: boolean;
    origin: PersonaRule['origin'];
  }): { rule: PersonaRule; previousDirective: string | null; isNew: boolean } {
    const now = new Date().toISOString();
    const priority = Math.max(1, Math.min(10, Math.round(input.priority)));
    const active = input.active ?? true;

    const existing = input.id
      ? (this.db
          .prepare('SELECT id, directive FROM persona_rules WHERE id = ?')
          .get(input.id) as { id: string; directive: string } | undefined)
      : (this.db
          .prepare('SELECT id, directive FROM persona_rules WHERE lower(title) = lower(?)')
          .get(input.title.trim()) as { id: string; directive: string } | undefined);

    if (existing) {
      this.db
        .prepare(
          `UPDATE persona_rules
           SET title = ?, directive = ?, category = ?, priority = ?, active = ?, origin = ?, updated_at = ?
           WHERE id = ?`,
        )
        .run(
          input.title.trim().slice(0, 80),
          input.directive.trim().slice(0, 420),
          input.category,
          priority,
          active ? 1 : 0,
          input.origin,
          now,
          existing.id,
        );

      return {
        rule: {
          id: existing.id,
          title: input.title.trim().slice(0, 80),
          directive: input.directive.trim().slice(0, 420),
          category: input.category,
          priority,
          active,
          origin: input.origin,
          updatedAt: now,
        },
        previousDirective: existing.directive,
        isNew: false,
      };
    }

    const id = `rule_${crypto.randomBytes(5).toString('hex')}`;
    this.db
      .prepare(
        `INSERT INTO persona_rules (id, title, directive, category, priority, active, origin, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        input.title.trim().slice(0, 80),
        input.directive.trim().slice(0, 420),
        input.category,
        priority,
        active ? 1 : 0,
        input.origin,
        now,
      );

    return {
      rule: {
        id,
        title: input.title.trim().slice(0, 80),
        directive: input.directive.trim().slice(0, 420),
        category: input.category,
        priority,
        active,
        origin: input.origin,
        updatedAt: now,
      },
      previousDirective: null,
      isNew: true,
    };
  }

  public setRuleActive(id: string, active: boolean): PersonaRule | null {
    const now = new Date().toISOString();
    const res = this.db
      .prepare('UPDATE persona_rules SET active = ?, updated_at = ? WHERE id = ?')
      .run(active ? 1 : 0, now, id);
    if (res.changes === 0) return null;
    const row = this.db
      .prepare(
        'SELECT id, title, directive, category, priority, active, origin, updated_at FROM persona_rules WHERE id = ?',
      )
      .get(id) as {
      id: string;
      title: string;
      directive: string;
      category: PersonaRule['category'];
      priority: number;
      active: number;
      origin: PersonaRule['origin'];
      updated_at: string;
    };
    return {
      id: row.id,
      title: row.title,
      directive: row.directive,
      category: row.category,
      priority: row.priority,
      active: row.active === 1,
      origin: row.origin,
      updatedAt: row.updated_at,
    };
  }

  public deleteRule(id: string): boolean {
    const res = this.db.prepare('DELETE FROM persona_rules WHERE id = ?').run(id);
    return res.changes > 0;
  }

  public addEvolutionLog(input: Omit<EvolutionLogEntry, 'id' | 'timestamp'>): EvolutionLogEntry {
    const id = `evo_${crypto.randomBytes(5).toString('hex')}`;
    const timestamp = new Date().toISOString();
    const signalScore = Math.max(0, Math.min(1, Number(input.signalScore) || 0.75));

    this.db
      .prepare(
        `INSERT INTO evolution_logs (id, turn_id, timestamp, signal_score, signal_summary, action, before_text, after_text, related_memory_id, related_rule_id)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        input.turnId,
        timestamp,
        signalScore,
        input.signalSummary.trim(),
        input.action,
        input.beforeText.trim(),
        input.afterText.trim(),
        input.relatedMemoryId ?? null,
        input.relatedRuleId ?? null,
      );

    return {
      id,
      turnId: input.turnId,
      timestamp,
      signalScore,
      signalSummary: input.signalSummary.trim(),
      action: input.action,
      beforeText: input.beforeText.trim(),
      afterText: input.afterText.trim(),
      relatedMemoryId: input.relatedMemoryId,
      relatedRuleId: input.relatedRuleId,
    };
  }

  public listEvolutionLogs(limit: number = 40): EvolutionLogEntry[] {
    const rows = this.db
      .prepare(
        `SELECT id, turn_id, timestamp, signal_score, signal_summary, action, before_text, after_text, related_memory_id, related_rule_id
         FROM evolution_logs
         ORDER BY timestamp DESC
         LIMIT ?`,
      )
      .all(limit) as Array<{
      id: string;
      turn_id: string;
      timestamp: string;
      signal_score: number;
      signal_summary: string;
      action: EvolutionLogEntry['action'];
      before_text: string;
      after_text: string;
      related_memory_id: string | null;
      related_rule_id: string | null;
    }>;

    return rows.map((r) => ({
      id: r.id,
      turnId: r.turn_id,
      timestamp: r.timestamp,
      signalScore: r.signal_score,
      signalSummary: r.signal_summary,
      action: r.action,
      beforeText: r.before_text,
      afterText: r.after_text,
      relatedMemoryId: r.related_memory_id ?? undefined,
      relatedRuleId: r.related_rule_id ?? undefined,
    }));
  }

  public addMessage(msg: Omit<ChatMessage, 'id' | 'timestamp'> & { id?: string }): ChatMessage {
    const id = msg.id || `msg_${crypto.randomBytes(5).toString('hex')}`;
    const timestamp = new Date().toISOString();

    this.db
      .prepare(
        `INSERT INTO messages (id, role, content, timestamp, evaluation_score, evaluation_note, retrieved_memory_ids, cycle_count, model_used)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        msg.role,
        msg.content,
        timestamp,
        msg.evaluationScore ?? null,
        msg.evaluationNote ?? null,
        msg.retrievedMemoryIds ? JSON.stringify(msg.retrievedMemoryIds) : null,
        msg.cycleCount ?? null,
        msg.modelUsed ?? null,
      );

    return {
      ...msg,
      id,
      timestamp,
    };
  }

  public listMessages(limit: number = 40): ChatMessage[] {
    const rows = this.db
      .prepare(
        `SELECT id, role, content, timestamp, evaluation_score, evaluation_note, retrieved_memory_ids, cycle_count, model_used
         FROM (
           SELECT * FROM messages ORDER BY timestamp DESC LIMIT ?
         )
         ORDER BY timestamp ASC`,
      )
      .all(limit) as Array<{
      id: string;
      role: 'user' | 'assistant';
      content: string;
      timestamp: string;
      evaluation_score: number | null;
      evaluation_note: string | null;
      retrieved_memory_ids: string | null;
      cycle_count: number | null;
      model_used: string | null;
    }>;

    return rows.map((r) => ({
      id: r.id,
      role: r.role,
      content: r.content,
      timestamp: r.timestamp,
      evaluationScore: r.evaluation_score ?? undefined,
      evaluationNote: r.evaluation_note ?? undefined,
      retrievedMemoryIds: r.retrieved_memory_ids
        ? (JSON.parse(r.retrieved_memory_ids) as string[])
        : undefined,
      cycleCount: r.cycle_count ?? undefined,
      modelUsed: r.model_used ?? undefined,
    }));
  }

  public saveCheckpoint(turnId: string, state: Record<string, unknown>): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO graph_checkpoints (turn_id, state_json, created_at)
         VALUES (?, ?, ?)`,
      )
      .run(turnId, JSON.stringify(state), new Date().toISOString());
  }

  public getSnapshot(): SpatialSnapshot {
    const memories = this.listMemories(false);
    const edges = this.computeEdges();
    const rules = this.listRules();
    const evolutionLog = this.listEvolutionLogs(40);
    const messages = this.listMessages(40);

    const evalScores = messages
      .map((m) => m.evaluationScore)
      .filter((s): s is number => typeof s === 'number');
    const avgEvaluationScore =
      evalScores.length > 0
        ? Number((evalScores.reduce((a, b) => a + b, 0) / evalScores.length).toFixed(2))
        : 0.92;

    return {
      cognitiveState: this.cognitiveState,
      memories,
      edges,
      rules,
      evolutionLog,
      messages,
      stats: {
        totalInteractions: messages.filter((m) => m.role === 'user').length,
        avgEvaluationScore,
        activeRulesCount: rules.filter((r) => r.active).length,
        memoryCount: memories.length,
      },
    };
  }
}
