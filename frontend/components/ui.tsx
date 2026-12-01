// Small shared building blocks. Keep styling here so every screen matches.
import Link from "next/link";

export const btnPrimary =
  "inline-flex min-h-12 items-center justify-center gap-2 rounded-[10px] bg-brand px-7 text-base font-semibold text-white hover:bg-brand-dark disabled:cursor-not-allowed disabled:opacity-60";
export const btnSecondary =
  "inline-flex min-h-12 items-center justify-center gap-2 rounded-[10px] border border-field bg-white px-5 text-base font-medium text-ink hover:bg-subtle disabled:cursor-not-allowed disabled:opacity-60";

export function Card({ children, className = "", ...rest }: React.HTMLAttributes<HTMLElement>) {
  return (
    <section {...rest} className={`rounded-[14px] border border-line bg-white p-6 ${className}`}>
      {children}
    </section>
  );
}

export function LinkButton({ href, children, secondary = false }: { href: string; children: React.ReactNode; secondary?: boolean }) {
  return <Link href={href} className={secondary ? btnSecondary : btnPrimary}>{children}</Link>;
}

export function Spinner({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className={`animate-spin ${className}`} fill="none">
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="3" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

/** Full-area loading message for an LLM call or page load. */
export function Loading({ label }: { label: string }) {
  return (
    <div role="status" className="flex items-center gap-3 rounded-[14px] border border-line bg-white p-6 text-muted">
      <Spinner className="h-6 w-6 text-brand" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-[12px] border border-gap-line bg-gap-soft px-5 py-4 text-gap">
      <p className="m-0 font-medium">{message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className="min-h-11 rounded-[8px] border border-gap-line bg-white px-4 font-semibold text-gap hover:bg-gap-soft">
          Try again
        </button>
      )}
    </div>
  );
}

export function ProgressBar({ value, max, label }: { value: number; max: number; label: string }) {
  const pct = max > 0 ? Math.round((value / max) * 100) : 0;
  return (
    <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={value}
         className="h-2 overflow-hidden rounded bg-line">
      <div className="h-full rounded bg-brand transition-[width] duration-500" style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Pill({ children, tone = "neutral" }: { children: React.ReactNode; tone?: "neutral" | "brand" | "gap" }) {
  const tones = {
    neutral: "bg-subtle text-body",
    brand: "bg-brand-soft text-brand-dark font-semibold",
    gap: "border border-[#f3c9a6] bg-gap-soft text-gap font-semibold",
  };
  return <span className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[13px] ${tones[tone]}`}>{children}</span>;
}

export function ScoreBadge({ score }: { score: number }) {
  const tone = score >= 4 ? "brand" : score <= 2 ? "gap" : "neutral";
  return <Pill tone={tone}><span className="font-bold">{score} / 5</span></Pill>;
}
