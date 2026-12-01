"use client";

// "Why this question?": the retrieved + reranked chunks behind the current question.
// Shows how far the cross-encoder moved each chunk when metadata.pre_rerank_rank is present.
import { useState } from "react";
import type { Chunk } from "@/lib/api";
import ModelTag from "@/components/ModelTag";

function movement(now: number, pre?: number) {
  if (typeof pre !== "number") return null;
  if (pre === now) return { text: "no change", up: false };
  return { text: pre > now ? `up from #${pre}` : `down from #${pre}`, up: pre > now };
}

export default function WhyPanel({ chunks }: { chunks: Chunk[] }) {
  const [open, setOpen] = useState(true);
  return (
    <aside aria-labelledby="why-h" className="flex min-w-0 flex-[1_1_340px] flex-col gap-3.5 rounded-[14px] border border-line bg-white p-5">
      <div className="flex items-center justify-between gap-2.5">
        <h2 id="why-h" className="m-0 text-[17px] font-semibold">Why this question?</h2>
        <button type="button" aria-expanded={open} aria-controls="why-body" onClick={() => setOpen(!open)}
                className="min-h-10 rounded-[8px] border border-field bg-white px-3 text-sm hover:bg-subtle">
          {open ? "Hide" : "Show"}
        </button>
      </div>
      {open && (
        <div id="why-body" className="flex flex-col gap-3">
          <p className="m-0 text-sm leading-relaxed text-muted">
            The interviewer used these passages from the knowledge base. They were found by meaning, then
            re-ordered by a second model that reads each one against the topic.
          </p>
          <div className="flex flex-wrap gap-1.5">
            <ModelTag>RAG · ChromaDB</ModelTag>
            <ModelTag>Encoder · cross-encoder rerank</ModelTag>
          </div>
          {chunks.length === 0 ? (
            <p className="m-0 text-sm text-muted">No reference material was found for this question, so the interviewer wrote it from the role and your profile.</p>
          ) : (
            <ol className="m-0 flex list-none flex-col gap-2.5 p-0">
              {chunks.map((c, i) => {
                const now = i + 1;
                // Movement compares positions within the chunk's own search (questions and docs are
                // searched separately): metadata.rank after reranking vs pre_rerank_rank before.
                const rank = typeof c.metadata.rank === "number" ? c.metadata.rank : now;
                const move = movement(rank, c.metadata.pre_rerank_rank as number | undefined);
                return (
                  <li key={c.id} className="flex flex-col gap-1.5 rounded-[10px] border border-line px-3.5 py-3">
                    <div className="flex flex-wrap items-center gap-2 text-[13px]">
                      <span className="font-bold">#{now}</span>
                      {move && (
                        <span className={`rounded-md px-2 py-0.5 font-semibold ${move.up ? "bg-brand-soft text-brand-dark" : "bg-subtle text-muted"}`}>
                          {move.text}
                        </span>
                      )}
                      <span className="rounded-md bg-subtle px-2 py-0.5 text-body">
                        {c.metadata.kind === "doc" ? "Reference doc" : "Question bank"}
                      </span>
                      <span className="ml-auto text-muted">score {c.score.toFixed(2)}</span>
                    </div>
                    <p className="m-0 line-clamp-4 text-sm leading-snug">{c.text}</p>
                    <p className="m-0 text-xs text-muted">{c.source}{c.metadata.skill ? ` · ${String(c.metadata.skill)}` : ""}</p>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      )}
    </aside>
  );
}
