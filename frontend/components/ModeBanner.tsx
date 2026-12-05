"use client";

// A banner on every page whenever the app can't run real interviews with Claude:
// the API key is missing or invalid, Claude is unreachable, or the backend is down.
import { useBackendStatus } from "@/lib/useBackendStatus";

const SETUP = "Add a valid ANTHROPIC_API_KEY to the .env file in the project root, then restart the backend.";
const ERROR_TONE = "border-[#e0a0a0] bg-[#fdf1f1] text-[#7a1f1f]";

export default function ModeBanner() {
  const { health, mode, refresh } = useBackendStatus();
  if (mode === "loading" || mode === "live") return null;

  const unavailable = health?.llm.kind === "unavailable";
  const content = {
    not_ready: {
      tone: ERROR_TONE,
      title: unavailable ? "The AI interviewer is unavailable right now." : "The AI interviewer isn't set up.",
      body: `${health?.llm.reason ?? ""} ${unavailable ? "Try again in a moment." : SETUP}`,
    },
    unreachable: {
      tone: ERROR_TONE,
      title: "Can't reach the backend.",
      body: "Start it from backend/ with: uvicorn app.main:app --port 8000",
    },
  }[mode];

  return (
    <div role="status" className={`border-b ${content.tone}`}>
      <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-x-3 gap-y-1 px-6 py-2.5 text-sm">
        <strong className="font-semibold">{content.title}</strong>
        <span>{content.body}</span>
        <button type="button" onClick={() => void refresh()} className="ml-auto min-h-9 rounded-[8px] border border-current px-3 font-medium">
          Check again
        </button>
      </div>
    </div>
  );
}
