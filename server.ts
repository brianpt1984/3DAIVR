import 'dotenv/config';
import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { createServer as createViteServer } from 'vite';
import { WebSocket, WebSocketServer } from 'ws';
import type { MemoryCategory, PersonaRule, WsClientEvent, WsServerEvent } from './src/shared/types';
import { SelfImprovingAgentGraph } from './server/agentGraph';
import { MemoryStore } from './server/memoryStore';

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const VALID_MEMORY_CATEGORIES = new Set<MemoryCategory>([
  'preference',
  'fact',
  'correction',
  'insight',
  'rule',
]);

const VALID_RULE_CATEGORIES = new Set<PersonaRule['category']>([
  'tone',
  'structure',
  'domain',
  'constraint',
]);

async function bootstrap(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '64kb' }));

  const server = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });
  const clients = new Set<WebSocket>();

  const broadcast = (event: WsServerEvent): void => {
    const serialized = JSON.stringify(event);
    for (const ws of clients) {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(serialized);
      }
    }
  };

  const store = new MemoryStore();
  const agent = new SelfImprovingAgentGraph(store, broadcast);

  // Upgrade only /ws/chat to WebSocket
  server.on('upgrade', (request, socket, head) => {
    const urlPath = (request.url || '').split('?')[0];
    if (urlPath === '/ws/chat') {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit('connection', ws, request);
      });
    } else {
      socket.destroy();
    }
  });

  wss.on('connection', (ws) => {
    clients.add(ws);
    const initEvent: WsServerEvent = { type: 'init', payload: store.getSnapshot() };
    ws.send(JSON.stringify(initEvent));

    ws.on('message', async (raw) => {
      try {
        const parsed = JSON.parse(raw.toString()) as Partial<WsClientEvent>;
        if (parsed.type === 'ping') {
          return;
        }
        if (parsed.type === 'sync_request') {
          ws.send(JSON.stringify({ type: 'init', payload: store.getSnapshot() } satisfies WsServerEvent));
          return;
        }
        if (parsed.type === 'user_message') {
          const content = typeof parsed.content === 'string' ? parsed.content.trim() : '';
          if (!content) {
            ws.send(
              JSON.stringify({
                type: 'error',
                message: 'Message content cannot be empty.',
              } satisfies WsServerEvent),
            );
            return;
          }
          if (content.length > 4000) {
            ws.send(
              JSON.stringify({
                type: 'error',
                message: 'Message exceeds the 4,000 character limit.',
              } satisfies WsServerEvent),
            );
            return;
          }
          await agent.runInteraction(content);
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unable to process WebSocket message.';
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'error', message } satisfies WsServerEvent));
        }
      }
    });

    ws.on('close', () => {
      clients.delete(ws);
    });
  });

  // REST API endpoints
  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      cognitiveState: store.getCognitiveState(),
      geminiConfigured: Boolean(
        (process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY') ||
          (process.env.GOOGLE_API_KEY && process.env.GOOGLE_API_KEY !== 'MY_GOOGLE_API_KEY'),
      ),
    });
  });

  app.get('/api/state', (_req, res) => {
    res.json(store.getSnapshot());
  });

  app.post('/api/interact', async (req, res) => {
    const content = typeof req.body?.content === 'string' ? req.body.content.trim() : '';
    if (!content) {
      res.status(400).json({ error: 'Prompt content is required.' });
      return;
    }
    if (content.length > 4000) {
      res.status(400).json({ error: 'Prompt content exceeds 4,000 characters.' });
      return;
    }
    try {
      const assistantMessage = await agent.runInteraction(content);
      res.json({ message: assistantMessage, snapshot: store.getSnapshot() });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to process interaction.';
      res.status(502).json({ error: message });
    }
  });

  app.post('/api/memories', (req, res) => {
    const summary = typeof req.body?.summary === 'string' ? req.body.summary.trim() : '';
    const content = typeof req.body?.content === 'string' ? req.body.content.trim() : '';
    const category = req.body?.category as MemoryCategory;
    const utilityScore = Number(req.body?.utilityScore ?? 0.85);

    if (!summary || !content) {
      res.status(400).json({ error: 'Both memory summary and content are required.' });
      return;
    }
    if (summary.length > 96 || content.length > 1000) {
      res.status(400).json({ error: 'Memory fields exceed allowed length.' });
      return;
    }
    if (!VALID_MEMORY_CATEGORIES.has(category)) {
      res.status(400).json({ error: 'Invalid memory category.' });
      return;
    }

    const node = store.addMemory({
      summary,
      content,
      category,
      utilityScore,
      sourceTurnId: 'manual_anchor',
    });
    const edges = store.computeEdges();
    const logEntry = store.addEvolutionLog({
      turnId: 'manual_anchor',
      signalScore: 1.0,
      signalSummary: 'User manually anchored a spatial memory node.',
      action: 'memory_assimilated',
      beforeText: 'Memory was not yet anchored in the constellation.',
      afterText: `${node.summary}: ${node.content}`,
      relatedMemoryId: node.id,
    });

    broadcast({ type: 'memory_node_added', node, edges });
    broadcast({ type: 'evolution_logged', logEntry });
    res.status(201).json({ node, edges, logEntry });
  });

  app.delete('/api/memories/:id', (req, res) => {
    const id = String(req.params.id || '').trim();
    if (!id || id.length > 64) {
      res.status(400).json({ error: 'Invalid memory id.' });
      return;
    }
    const deleted = store.deleteMemory(id);
    if (!deleted) {
      res.status(404).json({ error: 'Memory node not found.' });
      return;
    }
    const edges = store.computeEdges();
    broadcast({ type: 'memory_node_removed', id, edges });
    res.json({ deleted: true, id, edges });
  });

  app.post('/api/rules', (req, res) => {
    const title = typeof req.body?.title === 'string' ? req.body.title.trim() : '';
    const directive = typeof req.body?.directive === 'string' ? req.body.directive.trim() : '';
    const category = req.body?.category as PersonaRule['category'];
    const priority = Number(req.body?.priority ?? 7);

    if (!title || !directive) {
      res.status(400).json({ error: 'Both rule title and directive are required.' });
      return;
    }
    if (!VALID_RULE_CATEGORIES.has(category)) {
      res.status(400).json({ error: 'Invalid persona rule category.' });
      return;
    }
    if (!Number.isFinite(priority) || priority < 1 || priority > 10) {
      res.status(400).json({ error: 'Priority must be between 1 and 10.' });
      return;
    }

    const { rule, previousDirective, isNew } = store.upsertRule({
      title,
      directive,
      category,
      priority,
      origin: 'user',
    });

    const logEntry = store.addEvolutionLog({
      turnId: 'manual_rule',
      signalScore: 1.0,
      signalSummary: isNew ? 'User added a persona rule.' : 'User refined an existing persona rule.',
      action: isNew ? 'rule_added' : 'rule_updated',
      beforeText: previousDirective || 'No prior directive with this title.',
      afterText: `${rule.title}: ${rule.directive}`,
      relatedRuleId: rule.id,
    });

    broadcast({ type: 'persona_evolved', rule, logEntry });
    res.status(isNew ? 201 : 200).json({ rule, logEntry });
  });

  app.patch('/api/rules/:id', (req, res) => {
    const id = String(req.params.id || '').trim();
    const active = req.body?.active;
    if (typeof active !== 'boolean') {
      res.status(400).json({ error: 'Boolean active flag is required.' });
      return;
    }
    const updated = store.setRuleActive(id, active);
    if (!updated) {
      res.status(404).json({ error: 'Persona rule not found.' });
      return;
    }
    const logEntry = store.addEvolutionLog({
      turnId: 'toggle_rule',
      signalScore: 1.0,
      signalSummary: active ? `Enabled rule: ${updated.title}` : `Paused rule: ${updated.title}`,
      action: 'rule_updated',
      beforeText: `${updated.title} (${active ? 'Paused' : 'Active'})`,
      afterText: `${updated.title} (${active ? 'Active' : 'Paused'})`,
      relatedRuleId: updated.id,
    });
    broadcast({ type: 'persona_evolved', rule: updated, logEntry });
    res.json({ rule: updated, logEntry });
  });

  app.delete('/api/rules/:id', (req, res) => {
    const id = String(req.params.id || '').trim();
    const deleted = store.deleteRule(id);
    if (!deleted) {
      res.status(404).json({ error: 'Persona rule not found.' });
      return;
    }
    broadcast({ type: 'rule_removed', id });
    res.json({ deleted: true, id });
  });

  if (IS_PROD) {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`[Aetheris] Spatial AI server listening on http://0.0.0.0:${PORT}`);
  });
}

bootstrap().catch((err) => {
  console.error('[Aetheris] Fatal startup error:', err);
  process.exit(1);
});
