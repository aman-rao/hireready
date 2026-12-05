"use client";

// Screen 2: profile dashboard. Role fit (FNN), skill gap, and what was parsed.
import Link from "next/link";
import Header from "@/components/Header";
import ModelTag from "@/components/ModelTag";
import SkillChips from "@/components/SkillChips";
import { Card, LinkButton, Loading } from "@/components/ui";
import { useRequireSession } from "@/lib/useRequireSession";

export default function ProfilePage() {
  const { session } = useRequireSession();

  if (!session) {
    return (<><Header step={2} /><main className="mx-auto max-w-[1200px] px-6 pt-9"><Loading label="Loading your profile…" /></main></>);
  }

  const { candidate, job, fit, skill_gap: gap } = session;

  return (
    <>
      <Header step={2} />
      <main className="mx-auto flex max-w-[1200px] flex-col gap-6 px-6 pb-16 pt-9">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-1.5">
            <p className="m-0 text-sm font-medium text-muted">Target role</p>
            <h1 className="m-0 font-display text-[34px] font-bold tracking-tight">{job.title}</h1>
          </div>
          <LinkButton href="/interview">Start {session.numQuestions}-question interview</LinkButton>
        </div>

        <div className="grid grid-cols-[repeat(auto-fit,minmax(340px,1fr))] gap-5">
          <Card aria-labelledby="h-fit" className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <h2 id="h-fit" className="m-0 text-lg font-semibold">Your resume reads most like</h2>
              <ModelTag>Encoder → FNN classifier</ModelTag>
            </div>
            <p className="m-0 font-display text-3xl font-bold">
              {fit.predicted_role}{" "}
              <span className="font-sans text-base font-medium text-muted">{Math.round(fit.confidence * 100)}% confidence</span>
            </p>
            <div role="img"
                 aria-label={`Top predicted roles: ${fit.top_roles.map(([r, p]) => `${r} ${Math.round(p * 100)}%`).join(", ")}`}
                 className="flex flex-col gap-3">
              {fit.top_roles.slice(0, 3).map(([role, p], i) => (
                <div key={role} className="grid grid-cols-[150px_1fr_48px] items-center gap-3 text-sm">
                  <span>{role}</span>
                  <span className="block h-3 overflow-hidden rounded-md bg-[#edf0f4]">
                    <span className={`block h-full rounded-md ${i === 0 ? "bg-brand" : "bg-[#7c9be6]"}`}
                          style={{ width: `${Math.round(p * 100)}%` }} />
                  </span>
                  <span className="text-right font-semibold">{Math.round(p * 100)}%</span>
                </div>
              ))}
            </div>
            {fit.unusual && (
              <p role="note" className="m-0 text-sm leading-normal text-muted">
                Your resume is unlike the resumes this model was trained on, so treat the role prediction with caution.
              </p>
            )}
            <p className="m-0 text-sm leading-normal text-muted">
              Predicted from your resume alone. The interview tests you against the role you’re applying for.
            </p>
          </Card>

          <Card aria-labelledby="h-gap" className="flex flex-col gap-4">
            <h2 id="h-gap" className="m-0 text-lg font-semibold">Skills vs. the job description</h2>
            <div className="flex flex-col gap-2">
              <h3 className="m-0 text-sm font-semibold text-gap">
                Missing ({gap.missing.length}){gap.missing.length > 0 ? ": questions start here" : ""}
              </h3>
              <SkillChips skills={gap.missing} kind="missing" />
            </div>
            <div className="flex flex-col gap-2">
              <h3 className="m-0 text-sm font-semibold text-brand-dark">Matched ({gap.matched.length})</h3>
              <SkillChips skills={gap.matched} kind="matched" />
            </div>
            {gap.extra.length > 0 && (
              <div className="flex flex-col gap-2">
                <h3 className="m-0 text-sm font-semibold text-muted">Also on your resume</h3>
                <SkillChips skills={gap.extra} kind="extra" />
              </div>
            )}
          </Card>

          <Card aria-labelledby="h-you" className="flex flex-col gap-3.5">
            <h2 id="h-you" className="m-0 text-lg font-semibold">What we read from your resume</h2>
            <dl className="m-0 grid grid-cols-[110px_1fr] gap-x-4 gap-y-2.5 text-[15px] leading-snug">
              {candidate.name && (<><dt className="text-muted">Name</dt><dd className="m-0">{candidate.name}</dd></>)}
              <dt className="text-muted">Experience</dt>
              <dd className="m-0">
                {candidate.experience.length === 0 ? "None found" : candidate.experience.map((e) => (
                  <span key={`${e.title}-${e.company}`} className="block">
                    {e.title}, {e.company}{e.duration ? ` · ${e.duration}` : ""}
                  </span>
                ))}
              </dd>
              {candidate.education.length > 0 && (<><dt className="text-muted">Education</dt><dd className="m-0">{candidate.education.join("; ")}</dd></>)}
            </dl>
            <p className="m-0 text-sm text-muted">Something wrong? <Link href="/" className="text-brand-dark underline">Go back and edit</Link></p>
          </Card>
        </div>
      </main>
    </>
  );
}
