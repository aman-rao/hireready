"use client";

// Whether the backend can run interviews: Claude ready, Claude not set up or unreachable,
// developer mocks, or the backend itself unreachable. One shared store, so the banner and
// the setup page's "Analyze" button always agree, including after "Check again".
import { useCallback, useSyncExternalStore } from "react";
import { getHealth, type Health } from "@/lib/api";

export type Mode = "loading" | "unreachable" | "live" | "mock" | "not_ready";

interface Snapshot { health: Health | null; failed: boolean }

let snapshot: Snapshot = { health: null, failed: false };
let inFlight: Promise<void> | null = null;
let loaded = false;
const listeners = new Set<() => void>();
const SERVER_SNAPSHOT: Snapshot = { health: null, failed: false };

function set(next: Snapshot) {
  snapshot = next;
  listeners.forEach((l) => l());
}

function load(): Promise<void> {
  if (!inFlight) {
    inFlight = getHealth()
      .then((health) => set({ health, failed: false }))
      .catch(() => set({ health: snapshot.health, failed: true }))
      .finally(() => { inFlight = null; });
  }
  return inFlight;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (!loaded) {
    loaded = true;
    void load();
  }
  return () => { listeners.delete(listener); };
}

export function modeOf({ health, failed }: Snapshot): Mode {
  if (failed) return "unreachable";
  if (!health) return "loading";
  if (health.mock_a || health.mock_b || health.llm.provider === "mock") return "mock";
  return health.llm.ready ? "live" : "not_ready";
}

export function useBackendStatus() {
  const snap = useSyncExternalStore(subscribe, () => snapshot, () => SERVER_SNAPSHOT);
  const refresh = useCallback(() => load(), []);
  return { health: snap.health, mode: modeOf(snap), refresh };
}
