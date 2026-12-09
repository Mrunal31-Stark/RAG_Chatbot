# RAG GenAI Assistant

Production-grade starter structure for building a Retrieval-Augmented Generation (RAG) assistant with a FastAPI backend and a React + Vite frontend.

## 6. Similarity Search Explanation
The system uses **cosine similarity** to compare the query vector with stored chunk vectors.

Why cosine similarity:
- Measures directional similarity in high-dimensional space
- Scale-invariant and widely used for semantic retrieval

Threshold filtering is applied to remove low-relevance matches before selecting top chunks.

Example:
- A query about **overfitting** retrieves chunks discussing generalization, regularization, validation, and model complexity.

## 7. Prompt Design Reasoning
The prompt is designed for strict grounding:
- **Context has highest priority**
- **Chat history is secondary** and only for continuity
- If context is insufficient, the model must return: **"I don't know"**

This structure reduces hallucination and enforces traceable responses.

Example prompt snippet:

```text
backend/
  data/
  scripts/
  utils/
  routes/
  main.py
  requirements.txt
frontend/
  public/
  src/
  package.json
  vite.config.js
README.md
```

## Backend (FastAPI)

### Setup

No API key required — embeddings and chat generation both run locally
(`sentence-transformers/all-MiniLM-L6-v2` for embeddings, `Qwen2.5-1.5B-Instruct` GGUF via
`llama-cpp-python` for generation). The chat model (~1GB) downloads to `backend/models/` the first
time it's loaded.

```bash
cd backend
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python scripts/ingest.py
```

### Run

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend
```bash
cd frontend
npm install
copy .env.example .env
```

Set in `frontend/.env`:
```env
VITE_API_URL=http://localhost:8000
```

Run frontend:
```bash
npm run dev
```

Frontend defaults to `http://localhost:5173` and checks backend health at `<VITE_API_URL>/health`
(shown as the status pill in the chat header). Set `VITE_API_URL` in `.env` to point to a different backend.

## Deployment

GitHub Pages only serves static files, so the app is split:

| Part | Host | How |
|------|------|-----|
| React frontend | GitHub Pages | `.github/workflows/deploy-pages.yml`, on every push to `main` touching `frontend/` |
| FastAPI backend + models | Hugging Face Space (Docker, free CPU) | `git subtree push --prefix backend` |

### 1. Backend on a Hugging Face Space

1. Create a Space at https://huggingface.co/new-space: **SDK = Docker**, template **Blank**, hardware **CPU basic (free)**.
2. Create an access token with **write** scope at https://huggingface.co/settings/tokens.
3. From the repo root, push the `backend/` folder as the Space's root:
   ```bash
   git remote add hf https://<hf-username>:<hf-token>@huggingface.co/spaces/<hf-username>/<space-name>
   git subtree push --prefix backend hf main
   ```
4. Wait for the build (about 10 minutes: it compiles `llama-cpp-python` and bakes in ~1GB of models).
5. Check `https://<hf-username>-<space-name>.hf.space/health` returns `{"status":"ok"}`.

Redeploy the backend after changes with the same `git subtree push` command.

### 2. Frontend on GitHub Pages

1. Repo **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. Repo **Settings → Secrets and variables → Actions → Variables → New repository variable**:
   `VITE_API_URL = https://<hf-username>-<space-name>.hf.space` (no trailing slash).
3. Push to `main` (or run the workflow from the **Actions** tab). The site is published at
   `https://<github-username>.github.io/RAG_Chatbot/`.

### Known limitations of the free setup

- The Space sleeps after inactivity; the first request after that takes a minute or more. The frontend
  pings `/health` on load to start waking it.
- Accounts and login sessions are kept in memory, and uploaded documents on the Space's ephemeral disk,
  so a restart or sleep wipes them. Users have to register again after the backend restarts.

## Next Steps for RAG

- Add document ingestion scripts under `backend/scripts/`
- Store source data and vector artifacts under `backend/data/`
- Implement retrieval and generation routes under `backend/routes/`
- Add retrieval, reranking, and LLM orchestration modules in `backend/utils/`
- Add evaluation and observability for answer quality, latency, and cost
