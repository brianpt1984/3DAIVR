import { GoogleGenAI, Type } from '@google/genai';
import crypto from 'node:crypto';
import type {
  ChatMessage,
  MemoryCategory,
  PersonaRule,
  WsServerEvent,
} from '../src/shared/types';
import { MemoryStore } from './memoryStore';

const REASONING_MODEL = 'gemini-2.5-pro';
const FAST_EVAL_MODEL = 'gemini-2.5-flash';
const EMBEDDING_MODEL = 'gemini-embedding-2';

interface EvalResult {
  score: number;
  passed: boolean;
  feedback: string;
}

interface AssimilationPayload {
  implicitSignalScore: number;
  signalSummary: string;
  shouldStoreMemory: boolean;
  memorySummary: string;
  memoryContent: string;
  memoryCategory: MemoryCategory;
  memoryUtility: number;
  shouldEvolvePersona: boolean;
  ruleTitle: string;
  ruleDirective: string;
  ruleCategory: PersonaRule['category'];
  rulePriority: number;
}

export type EventEmitterFn = (event: WsServerEvent) => void;

export class SelfImprovingAgentGraph {
  private store: MemoryStore;
  private broadcast: EventEmitterFn;

  constructor(store: MemoryStore, broadcast: EventEmitterFn) {
    this.store = store;
    this.broadcast = broadcast;
  }

  private getClient(): GoogleGenAI {
    const apiKey = process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;
    if (!apiKey || apiKey === 'MY_GEMINI_API_KEY' || apiKey === 'MY_GOOGLE_API_KEY') {
      throw new Error(
        'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets to enable live reasoning and autonomous self-evolution.',
      );
    }
    return new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }

  private emitState(state: ReturnType<MemoryStore['getCognitiveState']>, detail: string, turnId?: string): void {
    this.store.setCognitiveState(state);
    this.broadcast({ type: 'cognitive_state', state, detail, turnId });
  }

  private async embedText(ai: GoogleGenAI, text: string): Promise<number[] | null> {
    try {
      const res = await ai.models.embedContent({
        model: EMBEDDING_MODEL,
        contents: [text],
      });
      const values = res.embeddings?.[0]?.values;
      if (Array.isArray(values) && values.length > 0) {
        return values;
      }
      return null;
    } catch {
      // Fallback to local deterministic embedding in MemoryStore if embedding endpoint is unavailable
      return null;
    }
  }

  private buildSystemInstruction(
    rules: PersonaRule[],
    retrievedMemories: Array<{ summary: string; content: string; category: string }>,
    refinementCritique?: string,
  ): string {
    const activeRules = rules
      .filter((r) => r.active)
      .sort((a, b) => b.priority - a.priority)
      .map((r, idx) => `${idx + 1}. [Priority ${r.priority} · ${r.category}] ${r.title}: ${r.directive}`)
      .join('\n');

    const memoryBlock =
      retrievedMemories.length > 0
        ? retrievedMemories
            .map((m) => `- (${m.category}) ${m.summary}: ${m.content}`)
            .join('\n')
        : '- No prior memories matched this query.';

    const critiqueBlock = refinementCritique
      ? `\n\nEVALUATOR REFINEMENT FEEDBACK (apply on this cycle):\n${refinementCritique}`
      : '';

    return `You are Aetheris, a self-improving 3D spatial AI companion operating inside a WebXR observatory.
Keep responses crisp, directly actionable, and clear enough to read on a curved 3D spatial display or hear via speech synthesis (typically 2-4 focused paragraphs or concise bullets unless asked for deep code).

ACTIVE DYNAMIC PERSONA RULESET:
${activeRules || '1. Be accurate, clear, and concise.'}

RESPONSE-AWARE RETRIEVED MEMORIES:
${memoryBlock}${critiqueBlock}`;
  }

  /**
   * Executes the cyclic Evaluator-Optimizer graph:
   * retrieve_memory -> synthesize_response (gemini-2.5-pro) -> evaluate_draft (gemini-2.5-flash)
   * [-> refine loop if score < 0.72] -> persist -> async assimilate_interaction
   */
  public async runInteraction(userText: string): Promise<ChatMessage> {
    const turnId = `turn_${crypto.randomBytes(5).toString('hex')}`;
    const ai = this.getClient();

    const recentBefore = this.store.listMessages(8);
    const previousAssistantMsg = [...recentBefore]
      .reverse()
      .find((m) => m.role === 'assistant');

    // Persist user message immediately
    this.store.addMessage({ role: 'user', content: userText });

    try {
      // NODE 1: Retrieve Memory
      this.emitState('retrieving_memory', 'Selecting relevant vector memories', turnId);
      const queryVec = await this.embedText(ai, userText);
      const selectedMemories = this.store.selectMemoriesForQuery(userText, queryVec, 5);
      const retrievedIds = selectedMemories.map((m) => m.id);
      this.broadcast({ type: 'retrieved_memories', turnId, memoryIds: retrievedIds });

      const activeRules = this.store.listRules();
      const historyPrompt = recentBefore
        .slice(-6)
        .map((m) => `${m.role === 'user' ? 'User' : 'Aetheris'}: ${m.content}`)
        .join('\n\n');

      const baseContents = historyPrompt
        ? `Recent conversation:\n${historyPrompt}\n\nLatest user message:\n${userText}`
        : userText;

      let finalDraft = '';
      let finalEval: EvalResult = {
        score: 0.88,
        passed: true,
        feedback: 'Aligned with active persona ruleset.',
      };
      let cycleCount = 1;
      let critique: string | undefined;

      // CYCLIC EVALUATOR-OPTIMIZER LOOP (max 2 cycles)
      for (let cycle = 1; cycle <= 2; cycle++) {
        cycleCount = cycle;
        this.emitState(
          'generating',
          cycle === 1
            ? 'Synthesizing response with Gemini 2.5 Pro'
            : 'Optimizing response from evaluator critique',
          turnId,
        );

        const systemInstruction = this.buildSystemInstruction(
          activeRules,
          selectedMemories,
          critique,
        );

        let draft = '';
        const stream = await ai.models.generateContentStream({
          model: REASONING_MODEL,
          contents: baseContents,
          config: {
            systemInstruction,
          },
        });

        for await (const chunk of stream) {
          const piece = chunk.text ?? '';
          if (piece) {
            draft += piece;
            this.broadcast({ type: 'token', turnId, delta: piece, cycle });
          }
        }

        finalDraft = draft.trim() || 'I processed your request, though no text output was returned.';

        // NODE 3: Rapid Evaluator (gemini-2.5-flash)
        this.emitState('evaluating', 'Scoring persona alignment & accuracy', turnId);
        finalEval = await this.evaluateDraft(ai, userText, finalDraft, activeRules);
        this.broadcast({
          type: 'evaluation',
          turnId,
          score: finalEval.score,
          passed: finalEval.passed,
          feedback: finalEval.feedback,
          cycle,
        });

        if (finalEval.passed || finalEval.score >= 0.72) {
          break;
        }
        critique = finalEval.feedback;
      }

      const assistantMessage = this.store.addMessage({
        role: 'assistant',
        content: finalDraft,
        evaluationScore: finalEval.score,
        evaluationNote: finalEval.feedback,
        retrievedMemoryIds: retrievedIds,
        cycleCount,
        modelUsed: REASONING_MODEL,
      });

      this.store.saveCheckpoint(turnId, {
        turnId,
        userText,
        retrievedIds,
        cycleCount,
        evaluation: finalEval,
      });

      this.broadcast({ type: 'assistant_complete', message: assistantMessage });

      // NODE 4: Autonomous Background Reflection (Non-blocking!)
      void this.assimilateInteraction(
        ai,
        turnId,
        userText,
        finalDraft,
        previousAssistantMsg?.content ?? '',
      );

      return assistantMessage;
    } catch (err) {
      this.emitState('idle', 'Ready', turnId);
      const msg = err instanceof Error ? err.message : 'Unexpected reasoning error.';
      this.broadcast({ type: 'error', message: msg, turnId });
      throw err;
    }
  }

  private async evaluateDraft(
    ai: GoogleGenAI,
    userText: string,
    draft: string,
    rules: PersonaRule[],
  ): Promise<EvalResult> {
    try {
      const ruleSummary = rules
        .filter((r) => r.active)
        .map((r) => `- ${r.title}: ${r.directive}`)
        .join('\n');

      const res = await ai.models.generateContent({
        model: FAST_EVAL_MODEL,
        contents: `Evaluate the assistant draft against the user request and active persona rules.
USER REQUEST:
${userText}

ACTIVE PERSONA RULES:
${ruleSummary}

ASSISTANT DRAFT:
${draft}

Score from 0.0 to 1.0. Pass if score >= 0.72 and rules are respected. Provide one concise sentence of feedback.`,
        config: {
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              score: { type: Type.NUMBER },
              passed: { type: Type.BOOLEAN },
              feedback: { type: Type.STRING },
            },
            required: ['score', 'passed', 'feedback'],
          },
        },
      });

      const parsed = JSON.parse((res.text ?? '{}').trim()) as Partial<EvalResult>;
      const score = Math.max(0, Math.min(1, Number(parsed.score ?? 0.85)));
      return {
        score: Number(score.toFixed(2)),
        passed: Boolean(parsed.passed ?? score >= 0.72),
        feedback: String(parsed.feedback ?? 'Draft passed alignment evaluation.').slice(0, 220),
      };
    } catch {
      return {
        score: 0.85,
        passed: true,
        feedback: 'Evaluator completed with default alignment pass.',
      };
    }
  }

  /**
   * Asynchronous background reflection node:
   * Extracts user preferences/facts/corrections/style deltas, evaluates implicit user signals,
   * updates the dynamic Persona Ruleset in SQLite, stores vector embeddings, and broadcasts
   * real-time 3D constellation & evolution log events.
   */
  private async assimilateInteraction(
    ai: GoogleGenAI,
    turnId: string,
    userText: string,
    assistantText: string,
    previousAssistantText: string,
  ): Promise<void> {
    try {
      this.emitState('self_improving', 'Assimilating interaction & evolving ruleset', turnId);

      const currentRules = this.store
        .listRules()
        .map((r) => `- ${r.title} (${r.category}, P${r.priority}): ${r.directive}`)
        .join('\n');

      const prompt = `Analyze this user interaction to extract durable learning for the AI companion.
PREVIOUS ASSISTANT MESSAGE (for detecting implicit user corrections or satisfaction):
${previousAssistantText || '(none)'}

NEW USER MESSAGE:
${userText}

NEW ASSISTANT RESPONSE:
${assistantText}

CURRENT PERSONA RULES:
${currentRules}

Tasks:
1. Score implicit user satisfaction/alignment signal (0.0 to 1.0) and summarize it briefly.
2. Decide if this turn reveals a durable user preference, fact, correction, or reusable insight worth storing in the 3D memory constellation. Keep memorySummary <= 52 chars.
3. Decide if a persona rule should be created or refined based on user preferences, corrections, or communication style deltas.
Return structured JSON.`;

      const res = await ai.models.generateContent({
        model: FAST_EVAL_MODEL,
        contents: prompt,
        config: {
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              implicitSignalScore: { type: Type.NUMBER },
              signalSummary: { type: Type.STRING },
              shouldStoreMemory: { type: Type.BOOLEAN },
              memorySummary: { type: Type.STRING },
              memoryContent: { type: Type.STRING },
              memoryCategory: { type: Type.STRING },
              memoryUtility: { type: Type.NUMBER },
              shouldEvolvePersona: { type: Type.BOOLEAN },
              ruleTitle: { type: Type.STRING },
              ruleDirective: { type: Type.STRING },
              ruleCategory: { type: Type.STRING },
              rulePriority: { type: Type.INTEGER },
            },
            required: [
              'implicitSignalScore',
              'signalSummary',
              'shouldStoreMemory',
              'memorySummary',
              'memoryContent',
              'memoryCategory',
              'memoryUtility',
              'shouldEvolvePersona',
              'ruleTitle',
              'ruleDirective',
              'ruleCategory',
              'rulePriority',
            ],
          },
        },
      });

      const payload = JSON.parse((res.text ?? '{}').trim()) as Partial<AssimilationPayload>;

      const validMemCategories: MemoryCategory[] = [
        'preference',
        'fact',
        'correction',
        'insight',
        'rule',
      ];
      const memCat: MemoryCategory = validMemCategories.includes(
        payload.memoryCategory as MemoryCategory,
      )
        ? (payload.memoryCategory as MemoryCategory)
        : 'insight';

      let addedMemoryId: string | undefined;

      if (payload.shouldStoreMemory && payload.memoryContent?.trim()) {
        const summary = (payload.memorySummary || payload.memoryContent).trim().slice(0, 64);
        const content = payload.memoryContent.trim();
        const emb = await this.embedText(ai, `${summary} ${content}`);

        const node = this.store.addMemory({
          summary,
          content,
          category: memCat,
          utilityScore: Number(payload.memoryUtility ?? 0.82),
          embedding: emb ?? undefined,
          sourceTurnId: turnId,
        });
        addedMemoryId = node.id;

        const edges = this.store.computeEdges();
        this.broadcast({ type: 'memory_node_added', node, edges });
      }

      const validRuleCategories: Array<PersonaRule['category']> = [
        'tone',
        'structure',
        'domain',
        'constraint',
      ];
      const ruleCat: PersonaRule['category'] = validRuleCategories.includes(
        payload.ruleCategory as PersonaRule['category'],
      )
        ? (payload.ruleCategory as PersonaRule['category'])
        : 'structure';

      if (
        payload.shouldEvolvePersona &&
        payload.ruleTitle?.trim() &&
        payload.ruleDirective?.trim()
      ) {
        const { rule, previousDirective, isNew } = this.store.upsertRule({
          title: payload.ruleTitle,
          directive: payload.ruleDirective,
          category: ruleCat,
          priority: Number(payload.rulePriority ?? 7),
          origin: 'autonomous',
        });

        const logEntry = this.store.addEvolutionLog({
          turnId,
          signalScore: Number(payload.implicitSignalScore ?? 0.85),
          signalSummary: payload.signalSummary || 'Autonomous persona calibration from interaction.',
          action: isNew ? 'rule_added' : 'rule_updated',
          beforeText: previousDirective || 'No prior rule covering this preference or behavior.',
          afterText: `${rule.title}: ${rule.directive}`,
          relatedMemoryId: addedMemoryId,
          relatedRuleId: rule.id,
        });

        this.broadcast({ type: 'persona_evolved', rule, logEntry });
      } else if (addedMemoryId) {
        const logEntry = this.store.addEvolutionLog({
          turnId,
          signalScore: Number(payload.implicitSignalScore ?? 0.86),
          signalSummary: payload.signalSummary || 'Assimilated new distilled memory node.',
          action: 'memory_assimilated',
          beforeText: 'Constellation had no anchored vector node for this insight.',
          afterText: `${payload.memorySummary}: ${payload.memoryContent}`,
          relatedMemoryId: addedMemoryId,
        });
        this.broadcast({ type: 'evolution_logged', logEntry });
      }
    } catch (err) {
      console.error('[Aetheris] Background assimilation error:', err);
    } finally {
      this.emitState('idle', 'Ready', turnId);
    }
  }
}
