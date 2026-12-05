"use client";

// Dark "under the hood" labels that show which course topic powers each part.
// Toggled from the header's "How it works" button; off by default.
import { useSession } from "@/lib/session";

export default function ModelTag({ children }: { children: React.ReactNode }) {
  const { showTags } = useSession();
  if (!showTags) return null;
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-tag px-3 py-1 text-xs font-semibold tracking-wide text-white">
      <svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <circle cx="5" cy="6" r="2" /><circle cx="5" cy="18" r="2" /><circle cx="19" cy="12" r="2" /><path d="M7 6l10 5M7 18l10-5" />
      </svg>
      {children}
    </span>
  );
}
