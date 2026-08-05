---
title: RAG GenAI Assistant Backend
emoji: 📚
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# RAG GenAI Assistant — Backend

FastAPI backend for the RAG chatbot. Runs fully locally — no API key required:

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Chat generation**: `Qwen2.5-1.5B-Instruct` (GGUF, via `llama-cpp-python`)

Both models are downloaded and baked into the Docker image at build time (see `Dockerfile`), so the
Space doesn't need to fetch anything at request time beyond the first cold start after it sleeps.

## Deploying this folder as a Hugging Face Space

1. Create a new Space at huggingface.co/new-space with **SDK: Docker** (free CPU tier).
2. Add the Space as a git remote from the repo root and push this subfolder as the Space's root:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-username>/<space-name>
   git subtree push --prefix backend hf main
   ```
3. No secrets/env vars are required. The Space will build the Docker image (a few minutes the first
   time — it compiles `llama-cpp-python` and downloads ~1GB of model weights) and serve on port 7860.
4. Once live, the API is reachable at `https://<your-username>-<space-name>.hf.space`.

Note: free Spaces sleep after a period of inactivity. The first request after sleeping will be slow
(container cold start + model load into RAM) — subsequent requests are fast.
