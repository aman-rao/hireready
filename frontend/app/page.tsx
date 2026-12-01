"use client";

// Screen 1: setup. Upload or paste a resume, paste the JD, pick interview settings.
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import Header from "@/components/Header";
import { Card, ErrorBox, Spinner, btnPrimary } from "@/components/ui";
import { ApiError, createSession, type InterviewType } from "@/lib/api";
import { useSession } from "@/lib/session";
import { useBackendStatus } from "@/lib/useBackendStatus";

const TYPES: { id: InterviewType; label: string; hint: string }[] = [
  { id: "technical", label: "Technical", hint: "Skills from the job description" },
  { id: "behavioral", label: "Behavioral", hint: "Teamwork, conflict, failure" },
  { id: "mixed", label: "Mixed", hint: "Alternates both (recommended)" },
];
const ACCEPT = [".pdf", ".docx", ".txt"];
const MAX_BYTES = 5 * 1024 * 1024;

export default function SetupPage() {
  const router = useRouter();
  const { start } = useSession();
  const fileInput = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [pasteMode, setPasteMode] = useState(false);
  const [resumeText, setResumeText] = useState("");
  const [jd, setJd] = useState("");
  const [type, setType] = useState<InterviewType>("mixed");
  const [num, setNum] = useState(5);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function pickFile(f: File | undefined | null) {
    if (!f) return;
    if (!ACCEPT.some((ext) => f.name.toLowerCase().endsWith(ext))) {
      setError("Your resume must be a PDF, DOCX or TXT file.");
      return;
    }
    if (f.size > MAX_BYTES) {
      setError("Your resume file is larger than 5 MB.");
      return;
    }
    setError(null);
    setFile(f);
  }

  const hasResume = pasteMode ? resumeText.trim().length > 0 : file !== null;
  const { mode } = useBackendStatus();
  // Don't start an interview the backend can't run; the banner above says why.
  const backendBlocked = mode === "not_ready" || mode === "unreachable";
  const canSubmit = hasResume && jd.trim().length > 0 && !loading && !backendBlocked;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!hasResume) return setError(pasteMode ? "Paste your resume text." : "Add your resume to continue.");
    if (!jd.trim()) return setError("Paste the job description to continue.");
    setLoading(true);
    setError(null);
    try {
      const created = await createSession({
        jdText: jd,
        interviewType: type,
        numQuestions: num,
        resume: pasteMode ? null : file,
        resumeText: pasteMode ? resumeText : undefined,
      });
      start({ ...created, interviewType: type, numQuestions: num, history: [] });
      router.push("/profile");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong. Please try again.");
      setLoading(false);
    }
  }

  return (
    <>
      <Header step={1} />
      <main className="mx-auto flex max-w-[760px] flex-col gap-7 px-6 pb-16 pt-12">
        <div className="flex flex-col gap-2.5">
          <h1 className="m-0 font-display text-[40px] leading-[1.1] font-bold tracking-tight">
            Practice the interview for this exact job.
          </h1>
          <p className="m-0 text-[17px] leading-relaxed text-muted">
            Upload your resume and paste the job description. We’ll find the gaps between them and run a mock
            interview that focuses on what this role needs.
          </p>
        </div>

        <form onSubmit={submit} className="flex flex-col gap-7" noValidate>
          <Card aria-labelledby="s-resume" className="flex flex-col gap-3.5">
            <h2 id="s-resume" className="m-0 text-[17px] font-semibold">1. Your resume</h2>
            {pasteMode ? (
              <>
                <label htmlFor="resume-text" className="text-sm text-muted">Paste the text of your resume</label>
                <textarea id="resume-text" rows={8} value={resumeText} onChange={(e) => setResumeText(e.target.value)}
                          className="resize-y rounded-[10px] border border-field p-3.5 text-[15px] leading-normal" />
              </>
            ) : (
              <label
                htmlFor="resume-file"
                onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => { e.preventDefault(); setDragging(false); pickFile(e.dataTransfer.files[0]); }}
                className={`flex min-h-[140px] cursor-pointer flex-col items-center justify-center gap-2 rounded-[12px] border-2 border-dashed p-5 text-center ${
                  dragging ? "border-brand bg-brand-soft" : "border-field bg-[#fafbfc]"
                }`}
              >
                <svg aria-hidden="true" width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#2457D6" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 16V4" /><path d="M7 9l5-5 5 5" /><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
                </svg>
                {file ? (
                  <>
                    <span className="font-semibold">{file.name}</span>
                    <span className="text-sm text-muted">Click to choose a different file</span>
                  </>
                ) : (
                  <>
                    <span className="font-semibold">Drop your resume here, or browse</span>
                    <span className="text-sm text-muted">PDF, DOCX or TXT, up to 5 MB</span>
                  </>
                )}
                <input id="resume-file" ref={fileInput} type="file" accept={ACCEPT.join(",")} className="sr-only"
                       onChange={(e) => pickFile(e.target.files?.[0])} />
              </label>
            )}
            <button type="button" onClick={() => { setPasteMode(!pasteMode); setError(null); }}
                    className="min-h-11 self-start text-[15px] text-brand-dark underline hover:text-brand">
              {pasteMode ? "Upload a file instead" : "Paste resume text instead"}
            </button>
          </Card>

          <Card aria-labelledby="s-jd" className="flex flex-col gap-2.5">
            <h2 id="s-jd" className="m-0 text-[17px] font-semibold">2. The job description</h2>
            <label htmlFor="jd" className="text-sm text-muted">Paste the full posting, including requirements</label>
            <textarea id="jd" rows={7} value={jd} onChange={(e) => setJd(e.target.value)}
                      placeholder="e.g. Machine Learning Engineer. We’re looking for someone with Python, PyTorch and Docker experience…"
                      className="resize-y rounded-[10px] border border-field p-3.5 text-[15px] leading-normal" />
          </Card>

          <Card aria-labelledby="s-type" className="flex flex-col gap-3.5">
            <h2 id="s-type" className="m-0 text-[17px] font-semibold">3. Interview settings</h2>
            <div role="radiogroup" aria-labelledby="s-type" className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              {TYPES.map((t) => {
                const on = t.id === type;
                return (
                  <button key={t.id} type="button" role="radio" aria-checked={on} onClick={() => setType(t.id)}
                          className={`min-h-[72px] rounded-[10px] px-4 py-3.5 text-left ${
                            on ? "border-2 border-brand bg-[#eef3fd]" : "border border-field bg-white hover:bg-subtle"
                          }`}>
                    <span className="block text-[15px] font-semibold">{t.label}</span>
                    <span className="mt-1 block text-[13px] text-muted">{t.hint}</span>
                  </button>
                );
              })}
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <label htmlFor="nq" className="text-[15px] font-medium">Number of questions</label>
              <select id="nq" value={num} onChange={(e) => setNum(Number(e.target.value))}
                      className="min-h-11 rounded-[10px] border border-field bg-white px-3 text-[15px]">
                {[3, 5, 8].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
              <span className="text-sm text-muted">Follow-up questions count toward this number.</span>
            </div>
          </Card>

          {error && <ErrorBox message={error} />}

          <div className="flex flex-wrap items-center gap-4">
            <button type="submit" disabled={!canSubmit} className={btnPrimary}>
              {loading && <Spinner />}
              {loading ? "Analyzing your resume…" : "Analyze my resume"}
            </button>
            <span className="text-sm text-muted">
              {backendBlocked
                ? "The interviewer isn't available. See the message at the top of the page."
                : "Takes a few seconds. Your resume is only used for this practice session."}
            </span>
          </div>
        </form>
      </main>
    </>
  );
}
