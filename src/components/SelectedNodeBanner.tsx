import { Crosshair, Trash2, X } from 'lucide-react';
import type { MemoryEdge, MemoryNode } from '../shared/types';
import { CATEGORY_HEX } from '../spatial/textures';

interface SelectedNodeBannerProps {
  memory: MemoryNode | null;
  edges: MemoryEdge[];
  allMemories: MemoryNode[];
  dockCollapsed: boolean;
  onFocusNode: (id: string) => void;
  onSelectMemory: (id: string | null) => void;
  onDeleteMemory: (id: string) => void;
}

export function SelectedNodeBanner({
  memory,
  edges,
  allMemories,
  dockCollapsed,
  onFocusNode,
  onSelectMemory,
  onDeleteMemory,
}: SelectedNodeBannerProps) {
  if (!memory) return null;

  const connectedIds = edges
    .filter((e) => e.source === memory.id || e.target === memory.id)
    .map((e) => ({
      id: e.source === memory.id ? e.target : e.source,
      weight: e.weight,
    }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3);

  const memLookup = new Map(allMemories.map((m) => [m.id, m]));
  const accentHex = CATEGORY_HEX[memory.category] || '#38BDF8';

  return (
    <aside
      aria-label="Selected Memory Node Details"
      className={`fixed left-1/2 -translate-x-1/2 z-20 w-[min(680px,92vw)] rounded-xl border border-white/12 bg-[#0B101A]/94 px-4 py-3.5 shadow-2xl transition-all duration-200 ${
        dockCollapsed ? 'bottom-16' : 'bottom-[318px] sm:bottom-[308px]'
      }`}
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span className="font-mono font-semibold uppercase" style={{ color: accentHex }}>
              {memory.category}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">
              Utility {Math.round(memory.utilityScore * 100)}%
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">
              Accessed {memory.accessCount}x
            </span>
          </div>
          <h2 className="font-display text-sm font-semibold text-slate-100">
            {memory.summary}
          </h2>
          <p className="text-xs text-slate-300 leading-relaxed">{memory.content}</p>
          {connectedIds.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-slate-400">
              <span>Linked:</span>
              {connectedIds.map((link) => {
                const target = memLookup.get(link.id);
                if (!target) return null;
                return (
                  <button
                    key={link.id}
                    type="button"
                    onClick={() => onSelectMemory(link.id)}
                    className="text-sky-300 hover:text-sky-200 underline underline-offset-2 truncate max-w-[200px] cursor-pointer"
                  >
                    {target.summary}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => onFocusNode(memory.id)}
            aria-label={`Focus camera on ${memory.summary}`}
            title="Focus 3D Camera on Node"
            className="p-2 rounded-lg text-slate-300 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <Crosshair className="w-4 h-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => {
              onDeleteMemory(memory.id);
              onSelectMemory(null);
            }}
            aria-label={`Delete memory ${memory.summary}`}
            title="Prune Memory Node"
            className="p-2 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-rose-500/10 transition-colors cursor-pointer"
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => onSelectMemory(null)}
            aria-label="Close memory details"
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      </div>
    </aside>
  );
}
