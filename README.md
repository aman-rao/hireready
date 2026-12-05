# HireReady

Personalized mock interviews from your resume and a job description, powered by LLMs, RAG, and encoder models.

Upload a resume, paste a job description and choose an interview type. HireReady extracts your
skills, predicts the role you fit best, finds the gaps against the job, then runs an adaptive mock
interview with questions retrieved from a knowledge base. It ends with a scored report and a prep plan.

| Course topic | Where it is |
|---|---|
| RAG | ChromaDB knowledge base of 362 interview questions and 25 explainer docs; retrieval per skill gap (`backend/app/rag/`) |
| LLM (decoder transformer) | Claude Haiku writes questions and follow-ups, grades answers, writes the report (`backend/app/agent/`) |
| Encoder transformers | Sentence-transformer embeddings and a cross-encoder reranker (`backend/app/encoders/`) |
| Feedforward network | PyTorch MLP that predicts the closest role from a resume embedding (`backend/app/fnn/`) |
| Traditional GenAI (VAE) | Variational autoencoder over resume embeddings; flags resumes unlike the training data so the role prediction is shown with a caution (`backend/app/vae/`) |

## Run it

Requires Python 3.13, Node.js 22 and an Anthropic API key: every interview step runs on Claude.
Copy `.env.example` to `.env` in the repo root and set `ANTHROPIC_API_KEY`.

**Backend** (from `backend/`):

```
python -m venv .venv
source .venv/Scripts/activate       # Git Bash on Windows
# .venv\Scripts\Activate.ps1        # PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
python scripts/ingest.py            # builds the local search index (backend/chroma/)
uvicorn app.main:app --port 8000
```

The first install downloads PyTorch and the first run downloads the encoder models, so both take
a few minutes.

**Frontend** (from `frontend/`, in a second terminal):

```
npm ci
npm run dev
```

Open http://localhost:3000.

### Settings (`.env` in the repo root)

| Setting | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | Required. Your key from console.anthropic.com |
| `LLM_MODEL` | Defaults to `claude-haiku-5-5` |
| `MOCK_A`, `MOCK_B` | `0` runs the real app. `1` uses developer mocks for frontend-only work (the UI shows a "Mock mode" banner) |

Copy `.env.example` to `.env` to start. Never commit `.env`.

### If the API key is missing or invalid

The backend checks the key when it starts (a free lookup, no tokens used) and logs any problem.
The app then shows a banner explaining what's wrong and won't start an interview until it's fixed.
If Claude becomes unreachable mid-interview, the app says so and lets you retry the same step;
nothing is lost or recorded with a placeholder.

## Demo

Sample files for the demo are in [docs/demo/](docs/demo/): a resume (`sample_resume.pdf`, a
fictional candidate) and an ML Engineer job description (`sample_jd.txt`).

1. Upload the resume, paste the job description, choose **Mixed**.
2. Dashboard: the FNN's role prediction and the skill gaps. (For an out-of-scope resume, the VAE adds a caution under the prediction.)
3. Answer question 1 well, then open **Why this question?** to see the retrieved and reranked chunks.
4. Answer question 2 briefly or weakly to trigger an adaptive follow-up.
5. Report: overall score, per-question feedback and the prep plan.

## Tests and evaluation

From `backend/` with the virtual environment active:

```
pytest                                   # unit and API tests
python scripts/validate_kb.py            # check the knowledge base
python scripts/try_interview.py          # a mock interview in the terminal
```

The reranker evaluation (20 hand-labelled queries), FNN training and the VAE evaluation
(`vae_ood.ipynb`: held-out roles vs. the FNN's confidence) are in `backend/notebooks/`.
Retrain the VAE with `python -m app.vae.train`.

## Repo structure

```
frontend/                 # C: Next.js (app/, components/, lib/api.ts)
backend/
  app/
    main.py               # C: FastAPI app + routes
    services.py           # C: real or mock implementations
    schemas.py            # shared contracts (spec 6.1)
    mocks.py              # shared mock implementations
    parsing/              # A: resume/JD parsing, skills, skill gap
    encoders/             # A: embeddings, reranker
    fnn/                  # A: role classifier
    vae/                  # A: resume VAE (unusual-resume check)
    rag/                  # B: knowledge base format, chunking, retriever
    agent/                # B: LangGraph interview agent, prompts, rubric
  data/kb/                # B: knowledge-base sources (JSONL)
  data/eval/              # A: reranker evaluation queries
  models/                 # A: fnn.pt, label_map.json, vae.pt, vae_meta.json
  scripts/                # B: ingest, validate_kb, try_interview
  notebooks/              # A: FNN training, reranker eval, VAE eval
  tests/
docs/demo/                # demo resume and job description
```
