"use client";

// Holds the current session across pages. Saved in sessionStorage so a page
// refresh keeps you in the interview (the backend keeps the rest in memory).
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import type { Feedback, InterviewType, Question, SessionCreated } from "@/lib/api";

export interface Answered { question: Question; feedback: Feedback }

export interface Session extends SessionCreated {
  interviewType: InterviewType;
  numQuestions: number;
  history: Answered[];
}

interface Ctx {
  ready: boolean; // false until sessionStorage has been read (avoids a redirect flash)
  session: Session | null;
  start: (s: Session) => void;
  addAnswer: (a: Answered) => void;
  clear: () => void;
  showTags: boolean;
  setShowTags: (v: boolean) => void;
}

const KEY = "hireready.session";
const TAGS_KEY = "hireready.showTags";
const SessionContext = createContext<Ctx | null>(null);

function save(key: string, value: unknown) {
  try { sessionStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode: keep in memory only */ }
}

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [ready, setReady] = useState(false);
  const [session, setSession] = useState<Session | null>(null);
  const [showTags, setShowTagsState] = useState(false);

  useEffect(() => {
    try {
      const s = sessionStorage.getItem(KEY);
      if (s) setSession(JSON.parse(s) as Session);
      const t = sessionStorage.getItem(TAGS_KEY);
      if (t) setShowTagsState(JSON.parse(t) as boolean);
    } catch { /* ignore unreadable storage */ }
    setReady(true);
  }, []);

  const start = useCallback((s: Session) => { setSession(s); save(KEY, s); }, []);

  const addAnswer = useCallback((a: Answered) => {
    setSession((prev) => {
      if (!prev || prev.history.some((h) => h.question.id === a.question.id)) return prev;
      const next = { ...prev, history: [...prev.history, a] };
      save(KEY, next);
      return next;
    });
  }, []);

  const clear = useCallback(() => {
    setSession(null);
    try { sessionStorage.removeItem(KEY); } catch { /* ignore */ }
  }, []);

  const setShowTags = useCallback((v: boolean) => { setShowTagsState(v); save(TAGS_KEY, v); }, []);

  return (
    <SessionContext.Provider value={{ ready, session, start, addAnswer, clear, showTags, setShowTags }}>
      {children}
    </SessionContext.Provider>
  );
}

export function useSession(): Ctx {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside <SessionProvider>");
  return ctx;
}
