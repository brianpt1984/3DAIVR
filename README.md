# Aetheris — Self-Improving 3D WebXR AI Companion

Aetheris is a full-stack spatial AI companion featuring an Evaluator-Optimizer cyclic cognitive loop, autonomous post-turn self-evolution (`assimilate_interaction`), persistent SQLite vector memory with Response-Aware Memory Selection, and a Three.js r187+ WebXR spatial observatory with 6DoF hand-tracking pinch manipulation.

---

## 1. Live Full-Stack App (Node.js / Express / React / Three.js r187+)

Runs directly on port `3000` with WebSockets (`/ws/chat`), REST (`/api/interact`, `/api/state`, `/api/memories`, `/api/rules`), persistent SQLite (`better-sqlite3`), and `@google/genai`:

```bash
npm install
cp .env.example .env
# Set GEMINI_API_KEY in .env (or via AI Studio Settings > Secrets)
npm run dev
```

Production build & start:

```bash
npm run build
NODE_ENV=production npm start
```

---

## 2. Optional Python / FastAPI / LangGraph Backend + HTTPS for WebXR Headsets

WebXR sessions (`immersive-vr`, `immersive-ar`, and `hand-tracking`) require a secure HTTPS origin when accessed from a standalone headset (e.g., Meta Quest 3, Apple Vision Pro, Pico) over a local LAN.

### Install Python Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GOOGLE_API_KEY="your-key" to .env
```

### Generate Local HTTPS Certificates for WebXR Testing

```bash
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout key.pem -out cert.pem -days 365 \
  -subj "/CN=localhost"
```

### Launch FastAPI + WebSockets over HTTPS

```bash
uvicorn backend.main:app \
  --host 0.0.0.0 \
  --port 8443 \
  --ssl-keyfile key.pem \
  --ssl-certfile cert.pem
```

Open `https://<your-lan-ip>:8443` inside your WebXR headset browser and tap **Enter VR** or **AR Passthrough**.

---

## 3. Spatial & Hand-Tracking Controls

- **Single-Hand Pinch (WebXR)**: Pinch near a constellation memory node (or point with the hand/controller ray and pinch) to **select, move, and rotate** the node in 6DoF space. Released nodes remain pinned where you place them.
- **Two-Hand Pinch (WebXR)**: Pinch with both hands in open space and twist or pull apart to **orbit and scale** the entire spatial memory constellation.
- **Desktop Fallback**: Drag to orbit (`OrbitControls`), click any node to inspect its links, hold **`Shift + Drag`** on a memory node to move and rotate it, or press **`H`** to toggle Zen mode.
