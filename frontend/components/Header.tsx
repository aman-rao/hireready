"use client";

import Link from "next/link";
import ModeBanner from "@/components/ModeBanner";
import { useSession } from "@/lib/session";

const STEPS = ["Setup", "Profile", "Interview", "Report"] as const;

export default function Header({ step }: { step: 1 | 2 | 3 | 4 }) {
  const { showTags, setShowTags } = useSession();
  return (
    <header className="border-b border-line bg-white">
      <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-4 px-6 py-3.5">
        <Link href="/" className="flex items-center gap-2.5 font-display text-xl font-bold text-ink no-underline">
          <svg aria-hidden="true" width="28" height="28" viewBox="0 0 28 28" fill="none">
            <rect x="1.5" y="1.5" width="25" height="25" rx="7" stroke="#2457D6" strokeWidth="2" />
            <path d="M8 14.5l4 4 8-9" stroke="#2457D6" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          HireReady
        </Link>
        <nav aria-label="Progress">
          <ol className="m-0 flex list-none flex-wrap gap-x-5 gap-y-1.5 p-0 text-sm">
            {STEPS.map((name, i) => {
              const n = i + 1;
              const current = n === step;
              return (
                <li key={name} aria-current={current ? "step" : undefined}
                    className={current ? "font-semibold text-brand-dark" : "text-muted"}>
                  {n} {name}{n < step ? " ✓" : ""}
                </li>
              );
            })}
          </ol>
        </nav>
        {step > 1 ? (
          <button type="button" aria-pressed={showTags} onClick={() => setShowTags(!showTags)}
                  className="min-h-10 rounded-full border border-field bg-white px-3.5 text-sm font-medium hover:bg-subtle">
            How it works: {showTags ? "on" : "off"}
          </button>
        ) : <span aria-hidden="true" />}
      </div>
      <ModeBanner />
    </header>
  );
}
