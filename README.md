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

## Results

**FNN role classifier.** ResuméAtlas, 13,389 resumes cleaned and de-duplicated to 10,675 across 43 roles
(80/10/10 split). On the test set: accuracy 0.72, macro-F1 0.72, **top-3 accuracy 0.88**, calibration
error (ECE) 0.045. It ties a tuned logistic-regression baseline (macro-F1 difference +0.001, 95% bootstrap
interval −0.017 to +0.022): frozen MiniLM embeddings are close to linearly separable. Tech roles score
best (F1 about 0.9); generic business roles (Management, Consultant, Sales) worst.

**VAE.** A 384→128→16 VAE trained on the same embeddings; the threshold flags 5% of normal resumes.
It flags 100% of non-resume text (knowledge-base articles, a job description), where the FNN's own
confidence catches about half and misses the job description. It is weaker on resumes from unseen
roles that are close to seen ones (AUROC 0.61 vs 0.78 for the FNN's confidence, 5 roles held out,
3 draws). In the app it catches resumes far from all 43 roles: a marine biologist's resume gets
"Data Science, 67%" from the FNN, and the VAE adds the caution.

**Reranker.** On 20 hand-labelled queries, the cross-encoder raises hit@5 from 0.95 to 1.00 and
precision@5 on job-description queries from 0.40 to 0.70, but slightly lowers it on short single-topic
queries (overall P@5 0.78 → 0.76, within noise). It costs about 19 ms per query, so it stays on.

**Retraining.** The saved models in `backend/models/` are used as is. To retrain, from `backend/`:
`python -m app.fnn.train` and `python -m app.vae.train` (the first run downloads the dataset and
embeds it, which takes several minutes).

## Repo structure

```
frontend/                 # C: Next.js (app/, components/, lib/api.ts)
backend/
  app/
    main.py               # C: FastAPI app + routes
    schemas.py            # shared contracts (spec 6.1)
    parsing/              # A: resume/JD parsing, skills, skill gap
    encoders/             # A: embeddings, reranker
    fnn/                  # A: role classifier
    vae/                  # A: resume VAE (unusual-resume check)
    rag/                  # B: knowledge base format, chunking, retriever
    agent/                # B: LangGraph interview agent, prompts, rubric
  data/kb/                # B: knowledge-base sources (JSONL)
  models/                 # A: fnn.pt, label_map.json, vae.pt, vae_meta.json
  scripts/ingest.py       # B: builds the Chroma index
docs/demo/                # demo resume and job description
```
