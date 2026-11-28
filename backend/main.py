"""FastAPI server exposing /ws/chat WebSocket, /api/interact REST API, CORS, and static WebXR frontend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.agent_graph import SelfImprovingCompanionEngine
from backend.memory_store import CompanionMemoryStore

load_dotenv()

app = FastAPI(title="Aetheris — Self-Improving 3D WebXR AI Companion")

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8000,https://localhost:8443").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


class ConnectionHub:
    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event)
        stale: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.active.discard(ws)


hub = ConnectionHub()
store = CompanionMemoryStore()
engine = SelfImprovingCompanionEngine(store, hub.broadcast)


class InteractRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="default", max_length=64)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "cognitiveState": engine.cognitive_state}


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    return store.get_snapshot(engine.cognitive_state)


@app.post("/api/interact")
async def interact(req: InteractRequest) -> dict[str, Any]:
    try:
        message = await engine.interact(req.content.strip(), thread_id=req.session_id)
        return {"message": message, "snapshot": store.get_snapshot(engine.cognitive_state)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket) -> None:
    await hub.connect(ws)
    await ws.send_text(
        json.dumps({"type": "init", "payload": store.get_snapshot(engine.cognitive_state)})
    )
    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type")
            if msg_type == "sync_request":
                await ws.send_text(
                    json.dumps({"type": "init", "payload": store.get_snapshot(engine.cognitive_state)})
                )
            elif msg_type == "user_message":
                content = str(data.get("content", "")).strip()
                if not content or len(content) > 4000:
                    await ws.send_text(
                        json.dumps({"type": "error", "message": "Message must be between 1 and 4,000 characters."})
                    )
                    continue
                try:
                    await engine.interact(content, thread_id=str(data.get("sessionId") or "default"))
                except Exception as exc:
                    await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
    except WebSocketDisconnect:
        hub.disconnect(ws)


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
