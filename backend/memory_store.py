"""Persistent SQLite + vector embedding store and dynamic persona ruleset for Aetheris."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import struct
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import sqlite_vec  # type: ignore
except ImportError:
    sqlite_vec = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes | None) -> list[float]:
    if not blob or len(blob) % 4 != 0:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def deterministic_fallback_embedding(text: str, dim: int = 64) -> list[float]:
    """Deterministic n-gram hash embedding used for seed items or offline fallback."""
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower()).strip()
    if not cleaned:
        return vec.tolist()
    for token in cleaned.split():
        features = [token] + [token[i : i + 3] for i in range(max(0, len(token) - 2))]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if (val & 1) == 0 else -1.0
            vec[idx] += sign * (1.5 if feat == token else 0.6)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(va, vb)) / denom)))


class CompanionMemoryStore:
    """SQLite + sqlite-vec (with pure-NumPy fallback) memory, persona rule, and evolution store."""

    def __init__(self, db_path: str | None = None) -> None:
        target = db_path or os.getenv("SQLITE_DB_PATH", "./data/aetheris_memory.db")
        resolved = Path(target).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(resolved)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.vec_extension_loaded = False

        if sqlite_vec is not None:
            try:
                self.conn.enable_load_extension(True)
                sqlite_vec.load(self.conn)
                self.conn.enable_load_extension(False)
                self.vec_extension_loaded = True
            except Exception:
                self.vec_extension_loaded = False

        self._init_schema()
        self._seed_if_empty()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                summary TEXT NOT NULL,
                category TEXT NOT NULL,
                utility_score REAL NOT NULL DEFAULT 0.8,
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
            """
        )
        self.conn.commit()

    def _seed_if_empty(self) -> None:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
        if row and row["cnt"] > 0:
            return

        now = _utc_now()
        seeds = [
            (
                "mem_arch_precision",
                "Prefers concise systems diagrams & metrics",
                "User prefers direct, structured architectural answers backed by concrete latency budgets.",
                "preference",
                0.94,
            ),
            (
                "mem_webxr_passthrough",
                "WebXR passthrough & 6DoF pinch gestures",
                "Supports immersive-vr, immersive-ar passthrough, and 6DoF hand-tracking pinch node manipulation.",
                "fact",
                0.9,
            ),
            (
                "mem_memory_selection",
                "Response-aware pruning prevents context bloat",
                "Memories are ranked by semantic relevance, utility score, recency decay, and diversity pruning.",
                "insight",
                0.91,
            ),
            (
                "mem_correction_direct",
                "Lead with engineering trade-offs directly",
                "Avoid speculative filler or hype; explain architecture trade-offs plainly on the first pass.",
                "correction",
                0.95,
            ),
        ]
        for mid, summary, content, category, utility in seeds:
            vec = deterministic_fallback_embedding(f"{summary} {content}")
            self.conn.execute(
                """
                INSERT INTO memories
                (id, content, summary, category, utility_score, access_count, created_at, last_accessed_at, embedding_blob, source_turn_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, content, summary, category, utility, 1, now, now, _pack_vector(vec), "seed"),
            )

        rules = [
            (
                "rule_concise_arch",
                "Lead with Architectural Clarity",
                "Answer with structured reasoning, concrete constraints, and clear next steps.",
                "structure",
                9,
                1,
                "autonomous",
                now,
            ),
            (
                "rule_honor_corrections",
                "Honor User Corrections Immediately",
                "Treat implicit user corrections as durable constraints without asking for confirmation.",
                "constraint",
                10,
                1,
                "autonomous",
                now,
            ),
        ]
        self.conn.executemany(
            """
            INSERT INTO persona_rules (id, title, directive, category, priority, active, origin, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rules,
        )
        self.conn.commit()

    def list_memories(self, include_embeddings: bool = False) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM memories ORDER BY created_at DESC"
        ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "id": r["id"],
                "content": r["content"],
                "summary": r["summary"],
                "category": r["category"],
                "utilityScore": r["utility_score"],
                "accessCount": r["access_count"],
                "createdAt": r["created_at"],
                "lastAccessedAt": r["last_accessed_at"],
                "sourceTurnId": r["source_turn_id"],
            }
            if include_embeddings:
                item["embedding"] = _unpack_vector(r["embedding_blob"])
            results.append(item)
        return results

    def add_memory(
        self,
        *,
        summary: str,
        content: str,
        category: str,
        utility_score: float = 0.82,
        embedding: list[float] | None = None,
        source_turn_id: str | None = None,
    ) -> dict[str, Any]:
        mid = f"mem_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        vec = embedding if embedding else deterministic_fallback_embedding(f"{summary} {content}")
        utility = max(0.1, min(1.0, float(utility_score)))
        self.conn.execute(
            """
            INSERT INTO memories
            (id, content, summary, category, utility_score, access_count, created_at, last_accessed_at, embedding_blob, source_turn_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (mid, content.strip(), summary.strip()[:96], category, utility, 1, now, now, _pack_vector(vec), source_turn_id),
        )
        self.conn.commit()
        return {
            "id": mid,
            "content": content.strip(),
            "summary": summary.strip()[:96],
            "category": category,
            "utilityScore": utility,
            "accessCount": 1,
            "createdAt": now,
            "lastAccessedAt": now,
            "sourceTurnId": source_turn_id,
        }

    def select_response_aware_memories(
        self,
        query_text: str,
        query_embedding: list[float] | None,
        max_results: int = 5,
    ) -> list[dict[str, Any]]:
        """Response-Aware Memory Selection combining relevance, utility, recency, and diversity."""
        all_memories = self.list_memories(include_embeddings=True)
        fallback_q = deterministic_fallback_embedding(query_text)
        now_ts = datetime.now(timezone.utc).timestamp()

        scored: list[tuple[float, list[float], dict[str, Any]]] = []
        for mem in all_memories:
            emb = mem.get("embedding") or []
            if query_embedding and len(emb) == len(query_embedding):
                rel = max(0.0, cosine_similarity(query_embedding, emb))
                vec = emb
            else:
                vec = deterministic_fallback_embedding(f"{mem['summary']} {mem['content']}")
                rel = max(0.0, cosine_similarity(fallback_q, vec))

            try:
                age_hours = max(0.0, (now_ts - datetime.fromisoformat(mem["lastAccessedAt"]).timestamp()) / 3600.0)
            except ValueError:
                age_hours = 0.0
            recency = 1.0 / (1.0 + age_hours / 168.0)
            cat_bonus = 0.12 if mem["category"] == "correction" else (0.08 if mem["category"] == "preference" else 0.0)
            combined = rel * 0.58 + float(mem["utilityScore"]) * 0.26 + recency * 0.10 + cat_bonus

            if rel >= 0.08 or float(mem["utilityScore"]) >= 0.85 or mem["category"] == "correction":
                scored.append((combined, vec, mem))

        scored.sort(key=lambda t: t[0], reverse=True)

        selected: list[tuple[list[float], dict[str, Any]]] = []
        for _, vec, mem in scored:
            if len(selected) >= max_results:
                break
            redundant = any(
                len(existing_vec) == len(vec) and cosine_similarity(existing_vec, vec) >= 0.92
                for existing_vec, _ in selected
            )
            if not redundant:
                selected.append((vec, mem))

        now = _utc_now()
        out: list[dict[str, Any]] = []
        for _, mem in selected:
            self.conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                (now, mem["id"]),
            )
            clean = {k: v for k, v in mem.items() if k != "embedding"}
            out.append(clean)
        self.conn.commit()
        return out

    def compute_edges(self, min_weight: float = 0.22, max_edges_per_node: int = 3) -> list[dict[str, Any]]:
        memories = self.list_memories(include_embeddings=True)
        if len(memories) < 2:
            return []
        edges: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for i, ma in enumerate(memories):
            va = ma.get("embedding") or deterministic_fallback_embedding(f"{ma['summary']} {ma['content']}")
            neighbors: list[tuple[float, int]] = []
            for j, mb in enumerate(memories):
                if i == j:
                    continue
                vb = mb.get("embedding") or deterministic_fallback_embedding(f"{mb['summary']} {mb['content']}")
                if len(va) == len(vb):
                    sim = cosine_similarity(va, vb)
                else:
                    sim = cosine_similarity(
                        deterministic_fallback_embedding(f"{ma['summary']} {ma['content']}"),
                        deterministic_fallback_embedding(f"{mb['summary']} {mb['content']}"),
                    )
                weight = max(0.0, min(1.0, sim + (0.16 if ma["category"] == mb["category"] else 0.0)))
                if weight >= min_weight:
                    neighbors.append((weight, j))
            neighbors.sort(reverse=True)
            for weight, j in neighbors[:max_edges_per_node]:
                key = tuple(sorted((ma["id"], memories[j]["id"])))
                if key not in seen:
                    seen.add(key)
                    edges.append({"source": ma["id"], "target": memories[j]["id"], "weight": round(weight, 3)})
        return edges

    def list_rules(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM persona_rules ORDER BY priority DESC, updated_at DESC"
        ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "directive": r["directive"],
                "category": r["category"],
                "priority": r["priority"],
                "active": bool(r["active"]),
                "origin": r["origin"],
                "updatedAt": r["updated_at"],
            }
            for r in rows
        ]

    def upsert_rule(
        self,
        *,
        title: str,
        directive: str,
        category: str,
        priority: int = 7,
        origin: str = "autonomous",
    ) -> tuple[dict[str, Any], str | None, bool]:
        now = _utc_now()
        prio = max(1, min(10, int(priority)))
        existing = self.conn.execute(
            "SELECT id, directive FROM persona_rules WHERE lower(title) = lower(?)",
            (title.strip(),),
        ).fetchone()
        if existing:
            self.conn.execute(
                """
                UPDATE persona_rules
                SET title = ?, directive = ?, category = ?, priority = ?, active = 1, origin = ?, updated_at = ?
                WHERE id = ?
                """,
                (title.strip()[:80], directive.strip()[:420], category, prio, origin, now, existing["id"]),
            )
            self.conn.commit()
            rule = {
                "id": existing["id"],
                "title": title.strip()[:80],
                "directive": directive.strip()[:420],
                "category": category,
                "priority": prio,
                "active": True,
                "origin": origin,
                "updatedAt": now,
            }
            return rule, existing["directive"], False

        rid = f"rule_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            """
            INSERT INTO persona_rules (id, title, directive, category, priority, active, origin, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (rid, title.strip()[:80], directive.strip()[:420], category, prio, origin, now),
        )
        self.conn.commit()
        rule = {
            "id": rid,
            "title": title.strip()[:80],
            "directive": directive.strip()[:420],
            "category": category,
            "priority": prio,
            "active": True,
            "origin": origin,
            "updatedAt": now,
        }
        return rule, None, True

    def add_evolution_log(
        self,
        *,
        turn_id: str,
        signal_score: float,
        signal_summary: str,
        action: str,
        before_text: str,
        after_text: str,
        related_memory_id: str | None = None,
        related_rule_id: str | None = None,
    ) -> dict[str, Any]:
        eid = f"evo_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        score = max(0.0, min(1.0, float(signal_score)))
        self.conn.execute(
            """
            INSERT INTO evolution_logs
            (id, turn_id, timestamp, signal_score, signal_summary, action, before_text, after_text, related_memory_id, related_rule_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (eid, turn_id, now, score, signal_summary, action, before_text, after_text, related_memory_id, related_rule_id),
        )
        self.conn.commit()
        return {
            "id": eid,
            "turnId": turn_id,
            "timestamp": now,
            "signalScore": score,
            "signalSummary": signal_summary,
            "action": action,
            "beforeText": before_text,
            "afterText": after_text,
            "relatedMemoryId": related_memory_id,
            "relatedRuleId": related_rule_id,
        }

    def list_evolution_logs(self, limit: int = 40) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM evolution_logs ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "turnId": r["turn_id"],
                "timestamp": r["timestamp"],
                "signalScore": r["signal_score"],
                "signalSummary": r["signal_summary"],
                "action": r["action"],
                "beforeText": r["before_text"],
                "afterText": r["after_text"],
                "relatedMemoryId": r["related_memory_id"],
                "relatedRuleId": r["related_rule_id"],
            }
            for r in rows
        ]

    def add_message(
        self,
        *,
        role: str,
        content: str,
        evaluation_score: float | None = None,
        evaluation_note: str | None = None,
        retrieved_memory_ids: list[str] | None = None,
        cycle_count: int | None = None,
        model_used: str | None = None,
    ) -> dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        self.conn.execute(
            """
            INSERT INTO messages
            (id, role, content, timestamp, evaluation_score, evaluation_note, retrieved_memory_ids, cycle_count, model_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                role,
                content,
                now,
                evaluation_score,
                evaluation_note,
                json.dumps(retrieved_memory_ids) if retrieved_memory_ids is not None else None,
                cycle_count,
                model_used,
            ),
        )
        self.conn.commit()
        return {
            "id": mid,
            "role": role,
            "content": content,
            "timestamp": now,
            "evaluationScore": evaluation_score,
            "evaluationNote": evaluation_note,
            "retrievedMemoryIds": retrieved_memory_ids,
            "cycleCount": cycle_count,
            "modelUsed": model_used,
        }

    def list_messages(self, limit: int = 40) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM (SELECT * FROM messages ORDER BY timestamp DESC LIMIT ?) ORDER BY timestamp ASC",
            (limit,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "role": r["role"],
                    "content": r["content"],
                    "timestamp": r["timestamp"],
                    "evaluationScore": r["evaluation_score"],
                    "evaluationNote": r["evaluation_note"],
                    "retrievedMemoryIds": json.loads(r["retrieved_memory_ids"]) if r["retrieved_memory_ids"] else None,
                    "cycleCount": r["cycle_count"],
                    "modelUsed": r["model_used"],
                }
            )
        return out

    def get_snapshot(self, cognitive_state: str = "idle") -> dict[str, Any]:
        memories = self.list_memories(include_embeddings=False)
        edges = self.compute_edges()
        rules = self.list_rules()
        logs = self.list_evolution_logs()
        messages = self.list_messages()
        evals = [m["evaluationScore"] for m in messages if isinstance(m.get("evaluationScore"), (int, float))]
        avg_eval = round(sum(evals) / len(evals), 2) if evals else 0.92
        return {
            "cognitiveState": cognitive_state,
            "memories": memories,
            "edges": edges,
            "rules": rules,
            "evolutionLog": logs,
            "messages": messages,
            "stats": {
                "totalInteractions": sum(1 for m in messages if m["role"] == "user"),
                "avgEvaluationScore": avg_eval,
                "activeRulesCount": sum(1 for r in rules if r["active"]),
                "memoryCount": len(memories),
            },
        }
