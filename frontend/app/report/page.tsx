"use client";

// Screen 5: final report. Overall score, per-question breakdown, prep plan, skill gap recap.
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import Header from "@/components/Header";
import ModelTag from "@/components/ModelTag";
import SkillChips from "@/components/SkillChips";
import { Card, ErrorBox, LinkButton, Loading, ScoreBadge, btnPrimary, btnSecondary } from "@/components/ui";
import { ApiError, getReport, type InterviewReport } from "@/lib/api";
import { useRequireSession } from "@/lib/useRequireSession";

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export default function ReportPage() {
  const router = useRouter();
  const { session, clear } = useRequireSession();
  const sessionId = session?.session_id;
  const [report, setReport] = useState<InterviewReport | null>(null);
  const [error, setError] = useState<{ text: string; status: number } | null>(null);

  const load = useCallback(async () => {
    if (!sessionId) return;
    setError(null);
    try {
      setReport(await getReport(sessionId));
    } catch (e) {
      setError(e instanceof ApiError ? { text: e.message, status: e.status } : { text: "Something went wrong. Please try again.", status: 0 });
    }
  }, [sessionId]);

  useEffect(() => { void load(); }, [load]);

  function practiceAgain() {
    clear();
    router.push("/");
  }

  if (!session) return null;

  if (!report) {
    return (
      <>
        <Header step={4} />
        <main className="mx-auto flex max-w-[1100px] flex-col gap-4 px-6 pt-9">
          {error ? (
            <>
              <ErrorBox message={error.text} onRetry={error.status === 409 ? undefined : () => void load()} />
              {error.status === 409 && <div><LinkButton href="/interview">Back to the interview</LinkButton></div>}
              {error.status === 404 && <div><button type="button" onClick={practiceAgain} className={btnPrimary}>Start a new interview</button></div>}
            </>
          ) : <Loading label="Writing your report and prep plan…" />}
        </main>
      </>
    );
  }

  const byId = new Map(session.history.map((h) => [h.question.id, h.question]));
  const followUps = session.history.filter((h) => h.question.is_follow_up).length;
  const fit = report.fit;
  const second = fit.top_roles[1];

  return (
    <>
      <Header step={4} />
      <main className="mx-auto flex max-w-[1100px] flex-col gap-6 px-6 pb-16 pt-9">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-1.5">
            <p className="m-0 text-sm font-medium text-muted">Interview report for {session.job.title}</p>
            <h1 className="m-0 font-display text-4xl font-bold tracking-tight">
              {report.overall_score >= 4 ? "Strong interview." : report.overall_score >= 3 ? "A solid base to build on." : "A clear plan for what to practise."}
            </h1>
          </div>
          <div className="no-print flex flex-wrap gap-3">
            <button type="button" onClick={() => window.print()} className={btnSecondary}>Print or save as PDF</button>
            <button type="button" onClick={practiceAgain} className={btnPrimary}>Practice again</button>
          </div>
        </div>

        <div className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-4">
          <Card className="flex flex-col gap-1.5 p-5">
            <span className="text-sm text-muted">Overall score</span>
            <span className="font-display text-[40px] font-bold">{report.overall_score.toFixed(1)}<span className="text-xl text-muted"> / 5</span></span>
          </Card>
          <Card className="flex flex-col gap-1.5 p-5">
            <span className="text-sm text-muted">Questions answered</span>
            <span className="font-display text-[40px] font-bold">
              {report.per_question.length}
              {followUps > 0 && <span className="font-sans text-base font-medium text-muted"> incl. {followUps} follow-up{followUps > 1 ? "s" : ""}</span>}
            </span>
          </Card>
          <Card className="flex flex-col gap-1.5 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-sm text-muted">Closest role today</span>
              <ModelTag>FNN</ModelTag>
            </div>
            <span className="font-display text-[26px] font-bold">{fit.predicted_role}</span>
            {second && <span className="text-sm text-muted">{second[0]} is second ({Math.round(second[1] * 100)}%)</span>}
          </Card>
        </div>

        <Card aria-labelledby="pq-h" className="flex flex-col gap-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <h2 id="pq-h" className="m-0 text-lg font-semibold">Question by question</h2>
            <ModelTag>LLM · rubric scoring</ModelTag>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-[15px]">
              <thead>
                <tr className="text-left text-[13px] text-muted">
                  <th scope="col" className="border-b border-line px-3 py-2.5 font-semibold">#</th>
                  <th scope="col" className="border-b border-line px-3 py-2.5 font-semibold">Question</th>
                  <th scope="col" className="border-b border-line px-3 py-2.5 font-semibold">Score</th>
                  <th scope="col" className="border-b border-line px-3 py-2.5 font-semibold">Top thing to improve</th>
                </tr>
              </thead>
              <tbody>
                {report.per_question.map((fb, i) => {
                  const q = byId.get(fb.question_id);
                  return (
                    <tr key={fb.question_id} className="align-top">
                      <td className="border-b border-[#eef0f3] px-3 py-3.5 font-semibold">{i + 1}</td>
                      <td className="border-b border-[#eef0f3] px-3 py-3.5">
                        {q ? (q.skill ?? cap(q.type)) + (q.is_follow_up ? " (follow-up)" : "") : `Question ${i + 1}`}
                        {q && <span className="block text-[13px] text-muted">{cap(q.type)}, {q.difficulty}</span>}
                      </td>
                      <td className="border-b border-[#eef0f3] px-3 py-3.5"><ScoreBadge score={fb.score} /></td>
                      <td className="border-b border-[#eef0f3] px-3 py-3.5 text-body">{fb.improvements[0] ?? "Nothing major."}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <div className="grid grid-cols-[repeat(auto-fit,minmax(340px,1fr))] gap-5">
          <Card aria-labelledby="plan-h" className="flex flex-col gap-3.5">
            <h2 id="plan-h" className="m-0 text-lg font-semibold">Your prep plan</h2>
            <ol className="m-0 flex list-decimal flex-col gap-2.5 pl-6 text-[15px] leading-normal">
              {report.prep_plan.map((step) => <li key={step}>{step}</li>)}
            </ol>
          </Card>
          <Card aria-labelledby="gap-h" className="flex flex-col gap-3.5">
            <h2 id="gap-h" className="m-0 text-lg font-semibold">Skill gap recap</h2>
            <div className="flex flex-col gap-2">
              <h3 className="m-0 text-sm font-semibold text-gap">Missing from your resume</h3>
              <SkillChips skills={report.skill_gap.missing} kind="missing" />
            </div>
            <div className="flex flex-col gap-2">
              <h3 className="m-0 text-sm font-semibold text-brand-dark">Matched</h3>
              <SkillChips skills={report.skill_gap.matched} kind="matched" />
            </div>
          </Card>
        </div>
      </main>
    </>
  );
}
