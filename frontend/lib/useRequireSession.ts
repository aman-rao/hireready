"use client";

// Sends the user back to setup if there is no session (e.g. they opened /interview directly).
import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { useSession } from "@/lib/session";

export function useRequireSession() {
  const ctx = useSession();
  const router = useRouter();
  useEffect(() => {
    if (ctx.ready && !ctx.session) router.replace("/");
  }, [ctx.ready, ctx.session, router]);
  return ctx;
}
