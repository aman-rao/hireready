"""FastAPI app and routes (spec 6.3, owner: C).

Run from backend/:  uvicorn app.main:app --reload
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import services as svc
from app.schemas import (
    CandidateProfile, Chunk, Feedback, FitPrediction, InterviewReport,
    InterviewType, JobProfile, Question, SkillGap,
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the encoder models, the FNN and the VAE now, so the first user doesn't wait for them.
    if not (svc.MOCK_A and svc.MOCK_B):
        from app.encoders import warm_up

        await run_in_threadpool(warm_up)
    if not svc.MOCK_A:
        from app.fnn import load_fit_model
        from app.vae import load_vae

        await run_in_threadpool(load_fit_model)
        await run_in_threadpool(load_vae)
    # Check Claude now so a missing or bad API key shows up in the log at startup.
    llm = await run_in_threadpool(svc.check_llm)
    if not llm["ready"]:
        log.error("AI interviewer NOT READY: %s Interviews can't start until this is fixed.", llm["reason"])
    yield


app = FastAPI(title="HireReady API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=(os.getenv("CORS_ORIGINS") or "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory sessions (spec 6.3). Lost on restart; SQLite only if time allows.
SESSIONS: dict[str, dict] = {}

MAX_UPLOAD = 5 * 1024 * 1024
MAX_ANSWER_CHARS = 6000  # about 1,000 words, far more than a spoken answer; bounds LLM cost
ALLOWED = (".pdf", ".docx", ".txt")


# ---- API-only response models (not part of the shared contracts) ----

class SessionCreated(BaseModel):
    session_id: str
    candidate: CandidateProfile
    job: JobProfile
    fit: FitPrediction
    skill_gap: SkillGap


class QuestionResponse(BaseModel):
    done: bool                     # true -> the UI moves to the report
    question: Question | None = None
    context: list[Chunk] = []      # retrieved + reranked chunks ("Why this question?")
    number: int = 0                # 1-based position, for the progress bar
    total: int = 0


class AnswerIn(BaseModel):
    question_id: str
    answer: str


SETUP_HINT = "Add a valid ANTHROPIC_API_KEY to the .env file in the project root and restart the backend."


@app.exception_handler(svc.LLMConfigError)
async def llm_config_error(_: Request, exc: Exception):
    # Retrying won't help: the key or model is wrong. Say so, and how to fix it.
    log.error("LLM not configured: %s", exc)
    svc.check_llm(force=True)  # refresh /api/health so the UI shows the problem
    return JSONResponse(status_code=503, content={
        "detail": f"The AI interviewer isn't set up: {exc} {SETUP_HINT}", "code": "llm_not_configured"})


@app.exception_handler(svc.LLMError)
async def llm_error(_: Request, exc: Exception):
    log.exception("LLM call failed")
    return JSONResponse(status_code=503, content={
        "detail": "The interviewer is temporarily unavailable. Please try again in a moment.",
        "code": "llm_unavailable"})


@app.exception_handler(svc.DocumentError)
async def document_error(_: Request, exc: Exception):
    # A's parser writes these messages for the user (e.g. "This PDF has no selectable text...").
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _get(session_id: str) -> dict:
    state = SESSIONS.get(session_id)
    if state is None:
        raise HTTPException(404, "This session has expired. Please start a new interview.")
    return state


@app.get("/api/health")
def health():
    # llm.ready false: Claude can't run interviews (llm.reason says why); the UI shows a banner.
    # llm.provider "mock": developer mock mode, no models or AI; the UI shows a banner for it too.
    return {"status": "ok", "mock_a": svc.MOCK_A, "mock_b": svc.MOCK_B, "llm": svc.check_llm()}


@app.post("/api/session", response_model=SessionCreated)
async def create_session(
    jd_text: str = Form(...),
    interview_type: InterviewType = Form("mixed"),
    num_questions: int = Form(5),
    resume: UploadFile | None = File(None),
    resume_text: str | None = Form(None),  # paste-text fallback (spec 7.1)
):
    if not jd_text.strip():
        raise HTTPException(422, "Please paste a job description.")
    if not 1 <= num_questions <= 10:
        raise HTTPException(422, "Choose between 1 and 10 questions.")

    if resume is not None and resume.filename:
        if not resume.filename.lower().endswith(ALLOWED):
            raise HTTPException(415, "Your resume must be a PDF, DOCX or TXT file.")
        data = await resume.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Your resume file is larger than 5 MB.")
        filename = resume.filename
    elif resume_text and resume_text.strip():
        data, filename = resume_text.encode("utf-8"), "pasted.txt"
    else:
        raise HTTPException(422, "Upload your resume or paste its text.")

    # Refuse up front if the interview can't run, rather than failing on question 1.
    llm = await run_in_threadpool(svc.check_llm)
    if not llm["ready"]:
        if llm["kind"] == "config":
            detail, code = f"The AI interviewer isn't set up: {llm['reason']} {SETUP_HINT}", "llm_not_configured"
        else:
            detail, code = f"The AI interviewer is unavailable right now: {llm['reason']}", "llm_unavailable"
        return JSONResponse(status_code=503, content={"detail": detail, "code": code})

    # Parsing (LLM calls) and the FNN are slow and blocking; run them off the event loop
    # so other requests aren't frozen meanwhile.
    candidate, job = await run_in_threadpool(svc.parse_documents, data, filename, jd_text)
    fit = await run_in_threadpool(svc.predict_fit, candidate)
    gap = svc.compute_skill_gap(candidate, job)

    sid = uuid.uuid4().hex
    SESSIONS[sid] = svc.new_interview_state(
        sid, candidate, job, gap, fit,
        interview_type=interview_type, max_questions=num_questions,
    )
    return SessionCreated(session_id=sid, candidate=candidate, job=job, fit=fit, skill_gap=gap)


@app.get("/api/session/{session_id}/question", response_model=QuestionResponse)
def get_question(session_id: str):
    state = _get(session_id)
    # next_question is idempotent: before an answer it returns the same question.
    q = svc.next_question(state)
    total = state["max_questions"]
    if q is None:
        return QuestionResponse(done=True, number=len(state["asked"]), total=total)
    return QuestionResponse(done=False, question=q, context=state["context"].get(q.id, []),
                            number=len(state["asked"]), total=total)


@app.post("/api/session/{session_id}/answer", response_model=Feedback)
def post_answer(session_id: str, body: AnswerIn):
    state = _get(session_id)
    if not body.answer.strip():
        raise HTTPException(422, "Type an answer before submitting. A partial answer still earns credit.")
    if len(body.answer) > MAX_ANSWER_CHARS:
        raise HTTPException(422, f"Your answer is too long. Keep it under {MAX_ANSWER_CHARS:,} characters, "
                                 "about what you'd say in a few minutes.")
    try:
        return svc.submit_answer(state, body.question_id, body.answer)
    except ValueError as e:
        raise HTTPException(409, "That question is no longer current. Refresh to continue.") from e


@app.get("/api/session/{session_id}/report", response_model=InterviewReport)
def get_report(session_id: str):
    state = _get(session_id)
    if not state["feedback"]:
        raise HTTPException(409, "Answer at least one question to see your report.")
    return svc.build_report(state)
