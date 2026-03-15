# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Frontend
```bash
npm install          # Install dependencies
npm run dev          # Dev server at http://localhost:3003
npm run build        # Production build → dist/
npm run preview      # Preview production build
```

### Backend
```bash
cd backend
python -m venv venv && source venv/bin/activate  # Required on macOS (PEP 668)
pip install -r requirements.txt
python precompute.py          # Migrate images → Elasticsearch (one-time)
python precompute.py --enrich # Re-geocode metadata
python precompute.py --reindex # Delete index + re-process all images
python server.py              # FastAPI server at http://localhost:8100
```

**Important**: Run `precompute.py` to index images into Elasticsearch before starting the backend.

## Architecture

**Voice-controlled 3D photo visualization** — React/Three.js frontend + Python FastAPI backend, powered by Elasticsearch Serverless + Google Gemini (Vertex AI).

### Frontend (React + Three.js)
- **App.jsx** — Main orchestrator: voice agent WebSocket, UI controls, auto-tour
- **PhotoViz.jsx** — Three.js scene (react-three-fiber): renders images in 3D, camera animation, hand gesture rotation/zoom
- **PhotoNode.jsx** — Individual image sprite in 3D space
- **HandGestures.jsx** — MediaPipe gesture recognition (6 gestures → rotate, zoom, select)
- **store.js** — Zustand + Immer state (images, layout, highlights, music, gestures, tour)
- **actions.js** — Backend API integration: init, search, layout switching
- **layouts.js** — 11 layout algorithms (sphere, grid, helix, vortex, etc.) returning `{[imageId]: [x, y, z]}` in 0-1 range
- **music.js** — Web Audio mood music player with crossfade (8 moods)
- **config.js** — Backend URL config

### Backend (FastAPI)
- **server.py** — REST + WebSocket endpoints. Elasticsearch for data/search, Gemini Live API for voice.
- **precompute.py** — One-time migration: source images → Vertex AI embeddings → Gemini descriptions → Elasticsearch index

### Tech Stack
- **Elasticsearch Serverless**: Image storage (thumbnails + metadata), `semantic_text` for auto-embedded text search, `dense_vector` for image kNN search, RRF hybrid retriever
- **Vertex AI `multimodalembedding@001`**: Multimodal embeddings (1408-dim) for images — text/image in same vector space
- **Gemini Live API**: Voice agent with native ASR + LLM + TTS in one streaming session, with function calling for search/layout/music tools
- **Gemini Flash**: Image descriptions, mood classification, search commentary

### Data Flow
1. Images stored in Elasticsearch with embeddings, descriptions, thumbnails, and metadata
2. Frontend fetches images via `GET /api/images`, computes initial sphere layout client-side
3. Search: query text → Vertex AI text embedding → Elasticsearch RRF retriever (kNN + semantic) → results + Gemini commentary
4. Voice: WebSocket `/ws/voice` → Gemini Live API session (audio in → native ASR → LLM with tools → tool calls hit Elasticsearch → TTS audio out)

### Key Conventions
- **Layout positions**: Always normalized 0-1 range, stored as `{[imageId]: [x, y, z]}` dict. PhotoViz scales to 600 units in world space.
- **Zustand selectors**: Use `useStore.use.fieldName()` (auto-generated selectors via auto-zustand-selectors-hook)
- **WebSocket voice protocol**: Client sends binary PCM frames (16kHz, 16-bit, mono) then text `"END"`. Server responds with JSON commands + binary WAV audio.
- **Elasticsearch index**: `reminiscence-vault-images` with `semantic_text` fields (description, location) + `dense_vector` (1408-dim, cosine) for image embeddings
- **Auth**: All Google services use Vertex AI mode with a single service account (no separate API keys)

## Environment Variables

### Frontend (.env.local)
`BACKEND_URL` (default `http://localhost:8100`)

### Backend (.env)
- **Elasticsearch**: `ELASTIC_URL`, `ELASTIC_API_KEY`, `ES_INDEX`
- **Google Cloud**: `GOOGLE_APPLICATION_CREDENTIALS` (service account JSON path), `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`
- **Gemini models**: `GEMINI_LIVE_MODEL`, `GEMINI_FLASH_MODEL`
- **Server**: `BACKEND_PORT`
