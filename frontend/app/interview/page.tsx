"use client";

// Screens 3 + 4: the interview loop. Shows a question with its RAG context,
// then the feedback for the answer, then the next question.
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import Header from "@/components/Header";
import ModelTag from "@/components/ModelTag";
import WhyPanel from "@/components/WhyPanel";
import { Card, ErrorBox, Loading, Pill, ProgressBar, ScoreBadge, Spinner, btnPrimary, btnSecondary } from "@/components/ui";
import { ApiError, getQuestion, submitAnswer, type Feedback, type QuestionResponse } from "@/lib/api";
import { useRequireSession } from "@/lib/useRequireSession";

type Phase = "loading" | "question" | "submitting" | "feedback";

const message = (e: unknown) => (e instanceof ApiError ? e.message : "Something went wrong. Please try again.");
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export default function InterviewPage() {
  const router = useRouter();
  const { ready, session, addAnswer } = useRequireSession();
  const sessionId = session?.session_id;

  const [phase, setPhase] = useState<Phase>("loading");
  const [current, setCurrent] = useState<QuestionResponse | null>(null);
  const [answer, setAnswer] = useState("");
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nextInfo, setNextInfo] = useState<string | null>(null);
  const prefetch = useRef<Promise<QuestionResponse> | null>(null);
  const started = useRef(false);

  const loadQuestion = useCallback(async () => {
    if (!sessionId) return;
    setPhase("loading");
    setError(null);
    try {
      const res = await (prefetch.current ?? getQuestion(sessionId));
      prefetch.current = null;
      if (res.done) {
        router.push("/report");
        return;
      }
      setCurrent(res);
      setAnswer("");
      setFeedback(null);
      setNextInfo(null);
      setPhase("question");
    } catch (e) {
      prefetch.current = null;
      setError(message(e));
    }
  }, [sessionId, router]);

  useEffect(() => {
    if (ready && sessionId && !started.current) {
      started.current = true;
      void loadQuestion();
    }
  }, [ready, sessionId, loadQuestion]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!sessionId || !current?.question) return;
    if (!answer.trim()) {
      setError("Type an answer before submitting. A partial answer still earns credit.");
      return;
    }
    setPhase("submitting");
    setError(null);
    try {
      const fb = await submitAnswer(sessionId, current.question.id, answer);
      addAnswer({ question: current.question, feedback: fb });
      setFeedback(fb);
      setPhase("feedback");
      window.scrollTo({ top: 0 });
      // Start generating the next question while the user reads their feedback.
      const p = getQuestion(sessionId);
      prefetch.current = p;
      p.then((next) => {
        if (next.done || !next.question) setNextInfo("That was the last question. Your report is next.");
        else if (next.question.is_follow_up) setNextInfo(`Next up: a follow-up on ${next.question.skill ?? "this topic"}.`);
        else setNextInfo(`Next up: a ${next.question.type} question on ${next.question.skill ?? "a new topic"}.`);
      }).catch(() => { /* loadQuestion will retry and show the error */ });
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        void loadQuestion(); // the question changed under us (e.g. another tab); resync
        return;
      }
      setError(message(err));
      setPhase("question");
    }
  }

  if (!session) return null;
  const history = session.history;
  const q = current?.question ?? null;
  const total = current?.total ?? session.numQuestions;

  // ---- Feedback view (screen 4) ----
  if (phase === "feedback" && feedback && q) {
    const prev = history.length >= 2 ? history[history.length - 2] : null;
    const isLast = (current?.number ?? 0) >= total;
    return (
      <>
        <Header step={3} />
        <main className="mx-auto flex max-w-[880px] flex-col gap-5 px-6 pb-16 pt-8">
          <div className="flex flex-col gap-2.5">
            <span className="text-sm font-semibold">Question {current?.number} of {total} answered</span>
            <ProgressBar value={current?.number ?? 0} max={total} label="Questions answered" />
          </div>

          <Card aria-labelledby="fb-h" className="flex flex-col gap-6 p-7">
            <div className="flex flex-wrap items-center gap-6">
              <div role="img" aria-label={`Score ${feedback.score} out of 5`}
                   className="flex h-28 w-28 flex-none items-center justify-center rounded-full font-display"
                   style={{ background: `conic-gradient(#2457D6 ${feedback.score * 20}%, #E3E6EB 0)` }}>
                <span className="flex h-[92px] w-[92px] items-center justify-center rounded-full bg-white">
                  <span className="text-4xl font-bold">{feedback.score}</span>
                  <span className="ml-0.5 text-lg text-muted">/5</span>
                </span>
              </div>
              <div className="flex min-w-0 flex-[1_1_300px] flex-col gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  {q.is_follow_up && <Pill tone="gap">Follow-up</Pill>}
                  {q.skill && <Pill>{q.skill}</Pill>}
                  <ModelTag>LLM · rubric scoring</ModelTag>
                </div>
                <h1 id="fb-h" className="m-0 font-display text-[28px] font-bold tracking-tight">
                  {feedback.score >= 4 ? "Strong answer." : feedback.score === 3 ? "Solid, with room to sharpen." : "Let’s build on this."}
                </h1>
                <p className="m-0 text-[15px] text-muted">
                  {q.is_follow_up && prev
                    ? `${prev.feedback.score}/5 on the original question. `
                    : ""}
                  Scored on {q.type === "behavioral" ? "STAR completeness, specificity, impact and clarity" : "correctness, depth, clarity and examples"}.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-[repeat(auto-fit,minmax(280px,1fr))] gap-4">
              <div className="flex flex-col gap-2.5 rounded-[12px] bg-[#f3f6fe] px-5 py-4">
                <h2 className="m-0 text-base font-semibold text-brand-dark">What worked</h2>
                {feedback.strengths.length ? (
                  <ul className="m-0 flex list-disc flex-col gap-2 pl-5 text-[15px] leading-normal">
                    {feedback.strengths.map((s) => <li key={s}>{s}</li>)}
                  </ul>
                ) : <p className="m-0 text-[15px] text-body">Nothing to highlight yet. Start with the points under “To improve”.</p>}
              </div>
              <div className="flex flex-col gap-2.5 rounded-[12px] bg-[#fff7f0] px-5 py-4">
                <h2 className="m-0 text-base font-semibold text-gap">To improve</h2>
                <ul className="m-0 flex list-disc flex-col gap-2 pl-5 text-[15px] leading-normal">
                  {feedback.improvements.map((s) => <li key={s}>{s}</li>)}
                </ul>
              </div>
            </div>

            {feedback.model_answer_outline && (
              <details className="group border-t border-line pt-4" open>
                <summary className="min-h-11 cursor-pointer list-none text-[15px] font-semibold text-brand-dark">
                  What a strong answer covers
                </summary>
                <p className="m-0 mt-2 whitespace-pre-line text-[15px] leading-relaxed text-body">{feedback.model_answer_outline}</p>
              </details>
            )}
          </Card>

          {error && <ErrorBox message={error} onRetry={() => void loadQuestion()} />}

          <div className="flex flex-wrap items-center gap-3">
            {isLast ? (
              <Link href="/report" className={btnPrimary}>See my report</Link>
            ) : (
              <>
                <button type="button" onClick={() => void loadQuestion()} className={btnPrimary}>Next question</button>
                <Link href="/report" className={btnSecondary}>End and see report</Link>
              </>
            )}
            {nextInfo && !isLast && <span className="text-sm text-muted">{nextInfo}</span>}
          </div>
        </main>
      </>
    );
  }

  // ---- Question view (screen 3) ----
  return (
    <>
      <Header step={3} />
      <main className="mx-auto flex max-w-[1200px] flex-col gap-5 px-6 pb-16 pt-7">
        <div className="flex flex-col gap-2.5">
          <div className="flex flex-wrap justify-between gap-2 text-sm">
            <span className="font-semibold">{current ? `Question ${current.number} of ${total}` : "Starting your interview"}</span>
            {history.length > 0 && <Link href="/report" className="text-brand-dark underline">End interview early</Link>}
          </div>
          <ProgressBar value={history.length} max={total} label="Questions answered" />
        </div>

        {phase === "loading" && !error && (
          <Loading label={history.length ? "Preparing your next question…" : "Choosing your first question from your skill gaps…"} />
        )}
        {phase === "loading" && error && <ErrorBox message={error} onRetry={() => void loadQuestion()} />}

        {q && phase !== "loading" && (
          <div className="flex flex-wrap items-start gap-5">
            <section aria-label="Conversation" className="flex min-w-0 flex-[999_1_560px] flex-col gap-4">
              {history.map((h, i) => (
                <div key={h.question.id} className="flex flex-wrap items-center justify-between gap-2.5 rounded-[14px] border border-line bg-white px-5 py-4">
                  <p className="m-0 min-w-0 flex-1 truncate text-[15px] text-body">
                    <span className="font-semibold text-ink">Q{i + 1} · {h.question.skill ?? cap(h.question.type)}</span> · {h.question.text}
                  </p>
                  <ScoreBadge score={h.feedback.score} />
                </div>
              ))}

              <form onSubmit={submit} aria-labelledby="q-current"
                    className="flex flex-col gap-4 rounded-2xl border-2 border-brand bg-white p-6">
                <div className="flex items-start gap-3.5">
                  <div aria-hidden="true" className="flex h-12 w-12 flex-none items-center justify-center rounded-full bg-brand-soft">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1E4FC2" strokeWidth="1.8" strokeLinecap="round">
                      <circle cx="12" cy="8" r="4" /><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6" />
                    </svg>
                  </div>
                  <div className="flex min-w-0 flex-col gap-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      {q.is_follow_up && history.length > 0 && (
                        <Pill tone="gap">Follow-up · your last answer scored {history[history.length - 1].feedback.score}/5</Pill>
                      )}
                      <Pill>{cap(q.type)}</Pill>
                      {q.skill && <Pill>{q.skill}</Pill>}
                      <Pill>{cap(q.difficulty)}</Pill>
                      <ModelTag>LLM · decoder generated</ModelTag>
                    </div>
                    <h1 id="q-current" className="m-0 font-display text-2xl leading-snug font-semibold">{q.text}</h1>
                  </div>
                </div>
                <div className="flex flex-col gap-2">
                  <label htmlFor="answer" className="text-[15px] font-semibold">Your answer</label>
                  <textarea id="answer" rows={7} value={answer} onChange={(e) => setAnswer(e.target.value)}
                            disabled={phase === "submitting"}
                            placeholder="Type your answer as you would say it out loud…"
                            className="resize-y rounded-[10px] border border-field p-3.5 text-base leading-relaxed disabled:bg-subtle" />
                  <p className="m-0 text-sm text-muted">
                    {q.type === "behavioral"
                      ? "Tip: use Situation, Task, Action, Result, and end with a measurable outcome."
                      : "Tip: explain how it works, give a concrete example, and mention a trade-off."}
                  </p>
                </div>
                {error && <ErrorBox message={error} />}
                <div className="flex flex-wrap items-center gap-3">
                  <button type="submit" disabled={phase === "submitting"} className={btnPrimary}>
                    {phase === "submitting" && <Spinner />}
                    {phase === "submitting" ? "Scoring your answer…" : "Submit answer"}
                  </button>
                  <span className="text-sm text-muted">You’ll get a score and feedback right away.</span>
                </div>
              </form>
            </section>

            <WhyPanel chunks={current?.context ?? []} />
          </div>
        )}
      </main>
    </>
  );
}
