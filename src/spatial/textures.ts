import * as THREE from 'three';
import type {
  ChatMessage,
  CognitiveState,
  EvolutionLogEntry,
  MemoryCategory,
  PersonaRule,
} from '../shared/types';

export const CATEGORY_HEX: Record<MemoryCategory, string> = {
  preference: '#38BDF8',
  fact: '#818CF8',
  correction: '#F43F5E',
  insight: '#10B981',
  rule: '#F59E0B',
};

export const COGNITIVE_LABELS: Record<CognitiveState, string> = {
  idle: 'Standby',
  retrieving_memory: 'Retrieving Memory',
  generating: 'Synthesizing',
  evaluating: 'Evaluating Draft',
  self_improving: 'Self-Improving',
};

/**
 * Generates a high-DPI procedural radial observatory coordinate grid texture for the floor.
 */
export function createFloorGridTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, size, size);
  const cx = size / 2;
  const cy = size / 2;

  // Radial vignette backdrop
  const bgGrad = ctx.createRadialGradient(cx, cy, 24, cx, cy, size * 0.49);
  bgGrad.addColorStop(0, 'rgba(30, 48, 78, 0.34)');
  bgGrad.addColorStop(0.45, 'rgba(15, 23, 42, 0.22)');
  bgGrad.addColorStop(0.85, 'rgba(7, 9, 14, 0.08)');
  bgGrad.addColorStop(1, 'rgba(7, 9, 14, 0.0)');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, size, size);

  // Concentric calibration rings
  const radii = [86, 172, 258, 344, 430, 485];
  radii.forEach((r, idx) => {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle =
      idx === 1 || idx === 3
        ? 'rgba(148, 184, 232, 0.26)'
        : 'rgba(100, 116, 139, 0.14)';
    ctx.lineWidth = idx === 1 ? 1.8 : 1;
    ctx.stroke();
  });

  // Radial degree spokes every 15 degrees
  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const inner = deg % 45 === 0 ? 86 : 172;
    const outer = 485;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(rad) * inner, cy + Math.sin(rad) * inner);
    ctx.lineTo(cx + Math.cos(rad) * outer, cy + Math.sin(rad) * outer);
    ctx.strokeStyle =
      deg % 90 === 0
        ? 'rgba(148, 184, 232, 0.22)'
        : 'rgba(100, 116, 139, 0.09)';
    ctx.lineWidth = deg % 90 === 0 ? 1.3 : 0.8;
    ctx.stroke();
  }

  // Subtle compass tick marks on outer ring
  for (let deg = 0; deg < 360; deg += 5) {
    const rad = (deg * Math.PI) / 180;
    const len = deg % 30 === 0 ? 14 : 6;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(rad) * (430 - len), cy + Math.sin(rad) * (430 - len));
    ctx.lineTo(cx + Math.cos(rad) * 430, cy + Math.sin(rad) * 430);
    ctx.strokeStyle = 'rgba(186, 214, 248, 0.25)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = Math.min(8, maxAnisotropy);
  texture.needsUpdate = true;
  return texture;
}

/**
 * Generates a soft radial contact shadow disc for grounding the central pedestal.
 */
export function createContactShadowTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const cx = size / 2;

  const grad = ctx.createRadialGradient(cx, cx, 12, cx, cx, cx);
  grad.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
  grad.addColorStop(0.55, 'rgba(0, 0, 0, 0.28)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Generates a crisp floating sprite label texture for a 3D constellation node.
 */
export function createNodeLabelTexture(
  summary: string,
  category: MemoryCategory,
  highlighted: boolean = false,
): THREE.CanvasTexture {
  const width = 512;
  const height = 112;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, width, height);

  const accent = CATEGORY_HEX[category] || '#38BDF8';
  const radius = 16;

  // Panel backing
  ctx.beginPath();
  ctx.roundRect(8, 12, width - 16, height - 24, radius);
  ctx.fillStyle = highlighted ? 'rgba(15, 23, 38, 0.94)' : 'rgba(9, 13, 22, 0.84)';
  ctx.fill();
  ctx.strokeStyle = highlighted ? accent : 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = highlighted ? 2.5 : 1.25;
  ctx.stroke();

  // Category label
  ctx.font = '600 18px "JetBrains Mono", monospace';
  ctx.fillStyle = accent;
  ctx.fillText(category.toUpperCase(), 28, 45);

  // Summary text (truncated cleanly)
  ctx.font = '600 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillStyle = '#F1F5F9';
  const truncated = summary.length > 34 ? `${summary.slice(0, 33)}…` : summary;
  ctx.fillText(truncated, 28, 79);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function drawWrappedLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight: number,
  maxLines: number,
): number {
  const words = text.replace(/\s+/g, ' ').trim().split(' ');
  let line = '';
  let drawn = 0;
  let curY = y;

  for (let i = 0; i < words.length; i++) {
    const testLine = line ? `${line} ${words[i]}` : words[i];
    if (ctx.measureText(testLine).width > maxWidth && line) {
      drawn++;
      if (drawn >= maxLines) {
        ctx.fillText(`${line.slice(0, Math.max(0, line.length - 1))}…`, x, curY);
        return curY + lineHeight;
      }
      ctx.fillText(line, x, curY);
      line = words[i];
      curY += lineHeight;
    } else {
      line = testLine;
    }
  }
  if (line && drawn < maxLines) {
    ctx.fillText(line, x, curY);
    curY += lineHeight;
  }
  return curY;
}

/**
 * Renders the left curved 3D Spatial Console panel (Live Companion Transcript) onto a canvas texture.
 */
export function renderTranscriptPanelCanvas(
  canvas: HTMLCanvasElement,
  messages: ChatMessage[],
  streamingText: string,
  cognitiveState: CognitiveState,
): void {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, w, h);

  // Architectural glass panel surface
  ctx.beginPath();
  ctx.roundRect(12, 12, w - 24, h - 24, 26);
  ctx.fillStyle = 'rgba(10, 14, 24, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Header
  ctx.font = '600 28px "Outfit", sans-serif';
  ctx.fillStyle = '#F8FAFC';
  ctx.fillText('Spatial Transcript', 44, 68);

  ctx.font = '500 20px "JetBrains Mono", monospace';
  ctx.fillStyle = '#94A3B8';
  const stateLabel = COGNITIVE_LABELS[cognitiveState] || 'Standby';
  ctx.textAlign = 'right';
  ctx.fillText(stateLabel, w - 44, 66);
  ctx.textAlign = 'left';

  // Hairline divider
  ctx.beginPath();
  ctx.moveTo(44, 92);
  ctx.lineTo(w - 44, 92);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const recent = messages.slice(-3);
  let cursorY = 136;

  for (const msg of recent) {
    if (cursorY > h - 140) break;
    ctx.font = '600 18px "JetBrains Mono", monospace';
    ctx.fillStyle = msg.role === 'user' ? '#38BDF8' : '#F59E0B';
    const scoreSuffix =
      typeof msg.evaluationScore === 'number'
        ? ` · Eval ${Math.round(msg.evaluationScore * 100)}%`
        : '';
    ctx.fillText(
      msg.role === 'user' ? 'USER' : `AETHERIS${scoreSuffix}`,
      44,
      cursorY,
    );
    cursorY += 32;

    ctx.font = '400 23px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = msg.role === 'user' ? '#CBD5E1' : '#F1F5F9';
    cursorY = drawWrappedLines(ctx, msg.content, 44, cursorY, w - 88, 32, 4);
    cursorY += 24;
  }

  if (streamingText.trim()) {
    ctx.font = '600 18px "JetBrains Mono", monospace';
    ctx.fillStyle = '#F59E0B';
    ctx.fillText('AETHERIS · STREAMING', 44, Math.min(cursorY, h - 130));
    ctx.font = '400 23px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = '#FFFFFF';
    drawWrappedLines(
      ctx,
      streamingText,
      44,
      Math.min(cursorY + 32, h - 96),
      w - 88,
      32,
      3,
    );
  }
}

/**
 * Renders the right curved 3D Spatial Console panel (Live Self-Evolution Log & Active Rules).
 */
export function renderEvolutionPanelCanvas(
  canvas: HTMLCanvasElement,
  evolutionLog: EvolutionLogEntry[],
  rules: PersonaRule[],
): void {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, w, h);

  ctx.beginPath();
  ctx.roundRect(12, 12, w - 24, h - 24, 26);
  ctx.fillStyle = 'rgba(10, 14, 24, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.font = '600 28px "Outfit", sans-serif';
  ctx.fillStyle = '#F8FAFC';
  ctx.fillText('Self-Evolution Log', 44, 68);

  const activeCount = rules.filter((r) => r.active).length;
  ctx.font = '500 20px "JetBrains Mono", monospace';
  ctx.fillStyle = '#94A3B8';
  ctx.textAlign = 'right';
  ctx.fillText(`${activeCount} Active Rules`, w - 44, 66);
  ctx.textAlign = 'left';

  ctx.beginPath();
  ctx.moveTo(44, 92);
  ctx.lineTo(w - 44, 92);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  let cursorY = 136;
  const entries = evolutionLog.slice(0, 3);

  for (const entry of entries) {
    if (cursorY > h - 110) break;
    ctx.font = '600 18px "JetBrains Mono", monospace';
    ctx.fillStyle =
      entry.action === 'rule_added' || entry.action === 'rule_updated'
        ? '#F43F5E'
        : '#10B981';
    const actionLabel = entry.action.replace('_', ' ').toUpperCase();
    ctx.fillText(
      `${actionLabel} · Signal ${Math.round(entry.signalScore * 100)}%`,
      44,
      cursorY,
    );
    cursorY += 30;

    ctx.font = '500 22px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = '#F1F5F9';
    cursorY = drawWrappedLines(ctx, entry.signalSummary, 44, cursorY, w - 88, 30, 2);

    ctx.font = '400 19px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = '#94A3B8';
    cursorY = drawWrappedLines(ctx, `After: ${entry.afterText}`, 44, cursorY + 4, w - 88, 26, 2);
    cursorY += 22;
  }
}
