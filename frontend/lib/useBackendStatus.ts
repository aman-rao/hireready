"use client";

// Shared readiness store (backend + Claude), so the banner and the Analyze button always agree.
import { useCallback, useSyncExternalStore } from "react";
import { getHealth, type Health } from "@/lib/api";

export type Mode = "loading" | "unreachable" | "live" | "not_ready";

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
  return health.llm.ready ? "live" : "not_ready";
}

export function useBackendStatus() {
  const snap = useSyncExternalStore(subscribe, () => snapshot, () => SERVER_SNAPSHOT);
  const refresh = useCallback(() => load(), []);
  return { health: snap.health, mode: modeOf(snap), refresh };
}
