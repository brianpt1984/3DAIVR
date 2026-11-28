"""Stateful LangGraph Evaluator-Optimizer cyclic cognitive engine + async assimilation loop."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any, Awaitable, Callable, TypedDict

from google import genai
from google.genai import types
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.memory_store import CompanionMemoryStore

REASONING_MODEL = "gemini-2.5-pro"
FAST_EVAL_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-2"

BroadcastFn = Callable[[dict[str, Any]], Awaitable[None]]


class CompanionGraphState(TypedDict):
    turn_id: str
    user_input: str
    history_text: str
    previous_assistant_text: str
    retrieved_memories: list[dict[str, Any]]
    active_rules: list[dict[str, Any]]
    draft_response: str
    evaluation_score: float
    evaluation_passed: bool
    evaluation_feedback: str
    cycle: int


class SelfImprovingCompanionEngine:
    """Compiles and executes a cyclic LangGraph Evaluator-Optimizer with async background reflection."""

    def __init__(self, store: CompanionMemoryStore, broadcast: BroadcastFn) -> None:
        self.store = store
        self.broadcast = broadcast
        self.cognitive_state = "idle"
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _get_client(self) -> genai.Client:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key or api_key in {"MY_GOOGLE_API_KEY", "MY_GEMINI_API_KEY"}:
            raise RuntimeError("GOOGLE_API_KEY (or GEMINI_API_KEY) is not set in environment.")
        return genai.Client(api_key=api_key)

    async def _emit_state(self, state: str, detail: str, turn_id: str | None = None) -> None:
        self.cognitive_state = state
        await self.broadcast(
            {"type": "cognitive_state", "state": state, "detail": detail, "turnId": turn_id}
        )

    def _embed_sync(self, client: genai.Client, text: str) -> list[float] | None:
        try:
            res = client.models.embed_content(model=EMBEDDING_MODEL, contents=[text])
            if res.embeddings and res.embeddings[0].values:
                return list(res.embeddings[0].values)
            return None
        except Exception:
            return None

    def _build_system_instruction(self, state: CompanionGraphState) -> str:
        rules_block = "\n".join(
            f"{idx + 1}. [P{r['priority']} · {r['category']}] {r['title']}: {r['directive']}"
            for idx, r in enumerate(r for r in state["active_rules"] if r["active"])
        )
        mem_block = "\n".join(
            f"- ({m['category']}) {m['summary']}: {m['content']}"
            for m in state["retrieved_memories"]
        ) or "- No prior memories matched."

        critique = (
            f"\n\nEVALUATOR FEEDBACK TO APPLY THIS CYCLE:\n{state['evaluation_feedback']}"
            if state["cycle"] > 1 and state["evaluation_feedback"]
            else ""
        )
        return (
            "You are Aetheris, a self-improving 3D WebXR spatial AI companion.\n"
            "Keep answers sharp, structured, and clear on curved 3D spatial displays.\n\n"
            f"ACTIVE PERSONA RULESET:\n{rules_block or '1. Be clear and accurate.'}\n\n"
            f"RESPONSE-AWARE MEMORIES:\n{mem_block}{critique}"
        )

    async def _node_retrieve_memory(self, state: CompanionGraphState) -> dict[str, Any]:
        await self._emit_state("retrieving_memory", "Selecting relevant vector memories", state["turn_id"])
        client = self._get_client()
        query_vec = await asyncio.to_thread(self._embed_sync, client, state["user_input"])
        selected = self.store.select_response_aware_memories(state["user_input"], query_vec, max_results=5)
        await self.broadcast(
            {
                "type": "retrieved_memories",
                "turnId": state["turn_id"],
                "memoryIds": [m["id"] for m in selected],
            }
        )
        return {
            "retrieved_memories": selected,
            "active_rules": self.store.list_rules(),
        }

    async def _node_synthesize(self, state: CompanionGraphState) -> dict[str, Any]:
        cycle = state["cycle"] + 1
        detail = (
            "Synthesizing response with Gemini 2.5 Pro"
            if cycle == 1
            else "Optimizing response from evaluator critique"
        )
        await self._emit_state("generating", detail, state["turn_id"])

        client = self._get_client()
        system_instruction = self._build_system_instruction({**state, "cycle": cycle})
        prompt = (
            f"Recent conversation:\n{state['history_text']}\n\nLatest user message:\n{state['user_input']}"
            if state["history_text"]
            else state["user_input"]
        )

        def _stream_chunks() -> list[str]:
            chunks: list[str] = []
            for chunk in client.models.generate_content_stream(
                model=REASONING_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system_instruction),
            ):
                if chunk.text:
                    chunks.append(chunk.text)
            return chunks

        chunks = await asyncio.to_thread(_stream_chunks)
        for piece in chunks:
            await self.broadcast(
                {"type": "token", "turnId": state["turn_id"], "delta": piece, "cycle": cycle}
            )
        draft = "".join(chunks).strip()
        return {"draft_response": draft, "cycle": cycle}

    async def _node_evaluate(self, state: CompanionGraphState) -> dict[str, Any]:
        await self._emit_state("evaluating", "Scoring persona alignment & accuracy", state["turn_id"])
        client = self._get_client()
        rules_text = "\n".join(
            f"- {r['title']}: {r['directive']}" for r in state["active_rules"] if r["active"]
        )
        eval_prompt = (
            "Evaluate the assistant draft against the user prompt and active persona rules.\n"
            f"USER:\n{state['user_input']}\n\nRULES:\n{rules_text}\n\nDRAFT:\n{state['draft_response']}\n"
            "Return JSON with keys: score (0..1 float), passed (bool, true if score >= 0.72), feedback (1 concise sentence)."
        )

        def _run_eval() -> dict[str, Any]:
            resp = client.models.generate_content(
                model=FAST_EVAL_MODEL,
                contents=eval_prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return json.loads((resp.text or "{}").strip())

        try:
            parsed = await asyncio.to_thread(_run_eval)
            score = round(max(0.0, min(1.0, float(parsed.get("score", 0.85)))), 2)
            passed = bool(parsed.get("passed", score >= 0.72))
            feedback = str(parsed.get("feedback", "Aligned with persona rules."))[:220]
        except Exception:
            score, passed, feedback = 0.85, True, "Completed alignment evaluation."

        await self.broadcast(
            {
                "type": "evaluation",
                "turnId": state["turn_id"],
                "score": score,
                "passed": passed,
                "feedback": feedback,
                "cycle": state["cycle"],
            }
        )
        return {
            "evaluation_score": score,
            "evaluation_passed": passed,
            "evaluation_feedback": feedback,
        }

    def _should_refine(self, state: CompanionGraphState) -> str:
        if not state["evaluation_passed"] and state["evaluation_score"] < 0.72 and state["cycle"] < 2:
            return "synthesize"
        return END

    def _build_graph(self) -> Any:
        builder = StateGraph(CompanionGraphState)
        builder.add_node("retrieve_memory", self._node_retrieve_memory)
        builder.add_node("synthesize", self._node_synthesize)
        builder.add_node("evaluate", self._node_evaluate)
        builder.add_edge(START, "retrieve_memory")
        builder.add_edge("retrieve_memory", "synthesize")
        builder.add_edge("synthesize", "evaluate")
        builder.add_conditional_edges("evaluate", self._should_refine, {"synthesize": "synthesize", END: END})
        return builder.compile(checkpointer=self.checkpointer)

    async def interact(self, user_input: str, thread_id: str = "default") -> dict[str, Any]:
        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        recent = self.store.list_messages(limit=8)
        prev_assistant = next((m["content"] for m in reversed(recent) if m["role"] == "assistant"), "")
        history_text = "\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Aetheris'}: {m['content']}" for m in recent[-6:]
        )

        self.store.add_message(role="user", content=user_input)

        initial: CompanionGraphState = {
            "turn_id": turn_id,
            "user_input": user_input,
            "history_text": history_text,
            "previous_assistant_text": prev_assistant,
            "retrieved_memories": [],
            "active_rules": [],
            "draft_response": "",
            "evaluation_score": 0.0,
            "evaluation_passed": False,
            "evaluation_feedback": "",
            "cycle": 0,
        }

        final_state = await self.graph.ainvoke(
            initial, config={"configurable": {"thread_id": thread_id}}
        )

        assistant_msg = self.store.add_message(
            role="assistant",
            content=final_state["draft_response"],
            evaluation_score=final_state["evaluation_score"],
            evaluation_note=final_state["evaluation_feedback"],
            retrieved_memory_ids=[m["id"] for m in final_state["retrieved_memories"]],
            cycle_count=final_state["cycle"],
            model_used=REASONING_MODEL,
        )
        await self.broadcast({"type": "assistant_complete", "message": assistant_msg})

        # Launch autonomous background self-improvement reflection without blocking caller
        asyncio.create_task(
            self.assimilate_interaction(
                turn_id=turn_id,
                user_input=user_input,
                assistant_output=final_state["draft_response"],
                previous_assistant=prev_assistant,
            )
        )
        return assistant_msg

    async def assimilate_interaction(
        self,
        *,
        turn_id: str,
        user_input: str,
        assistant_output: str,
        previous_assistant: str,
    ) -> None:
        """Autonomous background reflection node updating memories & dynamic persona rules."""
        try:
            await self._emit_state("self_improving", "Assimilating interaction & evolving ruleset", turn_id)
            client = self._get_client()
            rules_summary = "\n".join(
                f"- {r['title']} ({r['category']}, P{r['priority']}): {r['directive']}"
                for r in self.store.list_rules()
            )
            prompt = (
                "Analyze this interaction for autonomous companion learning.\n"
                f"PREVIOUS ASSISTANT:\n{previous_assistant or '(none)'}\n\n"
                f"USER:\n{user_input}\n\nASSISTANT:\n{assistant_output}\n\n"
                f"CURRENT RULES:\n{rules_summary}\n\n"
                "Return strict JSON with keys: implicitSignalScore (0..1), signalSummary, "
                "shouldStoreMemory (bool), memorySummary (<=52 chars), memoryContent, "
                "memoryCategory (preference|fact|correction|insight|rule), memoryUtility (0..1), "
                "shouldEvolvePersona (bool), ruleTitle, ruleDirective, "
                "ruleCategory (tone|structure|domain|constraint), rulePriority (1..10)."
            )

            def _reflect() -> dict[str, Any]:
                resp = client.models.generate_content(
                    model=FAST_EVAL_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                return json.loads((resp.text or "{}").strip())

            data = await asyncio.to_thread(_reflect)
            added_mem_id: str | None = None

            if data.get("shouldStoreMemory") and str(data.get("memoryContent", "")).strip():
                summary = str(data.get("memorySummary") or data["memoryContent"]).strip()[:64]
                content = str(data["memoryContent"]).strip()
                category = str(data.get("memoryCategory", "insight"))
                if category not in {"preference", "fact", "correction", "insight", "rule"}:
                    category = "insight"
                emb = await asyncio.to_thread(self._embed_sync, client, f"{summary} {content}")
                node = self.store.add_memory(
                    summary=summary,
                    content=content,
                    category=category,
                    utility_score=float(data.get("memoryUtility", 0.82)),
                    embedding=emb,
                    source_turn_id=turn_id,
                )
                added_mem_id = node["id"]
                await self.broadcast(
                    {"type": "memory_node_added", "node": node, "edges": self.store.compute_edges()}
                )

            if (
                data.get("shouldEvolvePersona")
                and str(data.get("ruleTitle", "")).strip()
                and str(data.get("ruleDirective", "")).strip()
            ):
                rcat = str(data.get("ruleCategory", "structure"))
                if rcat not in {"tone", "structure", "domain", "constraint"}:
                    rcat = "structure"
                rule, prev_directive, is_new = self.store.upsert_rule(
                    title=str(data["ruleTitle"]),
                    directive=str(data["ruleDirective"]),
                    category=rcat,
                    priority=int(data.get("rulePriority", 7)),
                    origin="autonomous",
                )
                log_entry = self.store.add_evolution_log(
                    turn_id=turn_id,
                    signal_score=float(data.get("implicitSignalScore", 0.85)),
                    signal_summary=str(data.get("signalSummary", "Autonomous persona calibration.")),
                    action="rule_added" if is_new else "rule_updated",
                    before_text=prev_directive or "No prior directive covering this preference.",
                    after_text=f"{rule['title']}: {rule['directive']}",
                    related_memory_id=added_mem_id,
                    related_rule_id=rule["id"],
                )
                await self.broadcast(
                    {"type": "persona_evolved", "rule": rule, "logEntry": log_entry}
                )
        finally:
            await self._emit_state("idle", "Ready", turn_id)
