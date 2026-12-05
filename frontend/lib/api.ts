// Typed API client for the FastAPI backend (owner: C). Mirrors backend/app/schemas.py and main.py.
export type InterviewType = "technical" | "behavioral" | "mixed";
export type Difficulty = "easy" | "medium" | "hard";

export interface Experience { title: string; company: string; duration?: string | null; highlights: string[] }
export interface CandidateProfile { name?: string | null; skills: string[]; experience: Experience[]; education: string[]; raw_text: string }
export interface JobProfile { title: string; required_skills: string[]; nice_to_have: string[]; raw_text: string }
export interface FitPrediction { predicted_role: string; confidence: number; top_roles: [string, number][]; unusual?: boolean }
export interface SkillGap { matched: string[]; missing: string[]; extra: string[] }
export interface Chunk {
  id: string; text: string; source: string; score: number;
  // score is a cross-encoder logit (can be negative), not 0-1.
  // pre_rerank_rank / rank: 1-based position in its search before / after reranking.
  metadata: { kind?: "question" | "doc"; skill?: string; pre_rerank_rank?: number; rank?: number; [k: string]: unknown };
}
export interface Question {
  id: string; text: string; type: InterviewType; skill?: string | null;
  difficulty: Difficulty; is_follow_up: boolean; context_chunk_ids: string[];
}
export interface Feedback { question_id: string; score: number; strengths: string[]; improvements: string[]; model_answer_outline: string }
export interface InterviewReport {
  session_id: string; overall_score: number; per_question: Feedback[];
  skill_gap: SkillGap; fit: FitPrediction; prep_plan: string[];
}
export interface LlmStatus {
  provider: "anthropic" | "mock" | string;
  model: string | null;
  ready: boolean;
  kind: "ok" | "config" | "unavailable" | "mock";
  reason: string | null;
}
export interface Health { status: string; mock_a: boolean; mock_b: boolean; llm: LlmStatus }
export interface SessionCreated { session_id: string; candidate: CandidateProfile; job: JobProfile; fit: FitPrediction; skill_gap: SkillGap }
export interface QuestionResponse { done: boolean; question: Question | null; context: Chunk[]; number: number; total: number }

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.");
  }
  if (!res.ok) {
    let msg = `Something went wrong (${res.status}).`;
    try { const body = await res.json(); if (typeof body.detail === "string") msg = body.detail; } catch {}
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export function createSession(input: {
  jdText: string; interviewType: InterviewType; numQuestions: number;
  resume?: File | null; resumeText?: string;
}): Promise<SessionCreated> {
  const form = new FormData();
  form.append("jd_text", input.jdText);
  form.append("interview_type", input.interviewType);
  form.append("num_questions", String(input.numQuestions));
  if (input.resume) form.append("resume", input.resume);
  else if (input.resumeText) form.append("resume_text", input.resumeText);
  return request("/api/session", { method: "POST", body: form });
}

export const getHealth = () => request<Health>("/api/health");

export const getQuestion = (id: string) =>
  request<QuestionResponse>(`/api/session/${id}/question`);

export const submitAnswer = (id: string, questionId: string, answer: string) =>
  request<Feedback>(`/api/session/${id}/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: questionId, answer }),
  });

export const getReport = (id: string) =>
  request<InterviewReport>(`/api/session/${id}/report`);
