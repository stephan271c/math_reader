"use client";

/* eslint-disable react-refresh/only-export-components -- the cleanup port and its provider form one boundary. */

import { createContext, use, type ReactNode } from "react";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { chatDraftStore } from "@/lib/chat/drafts";

export type SessionChatRuntimeTarget = Readonly<{
  projectId: string;
  threadId: CanonicalThreadId;
}>;

export type SessionChatProjectTarget = Readonly<{
  projectId: string;
}>;

export interface SessionCleanupActions {
  detachProjectReaders(target: SessionChatProjectTarget): void;
  detachThreadReader(target: SessionChatRuntimeTarget): void;
}

type RegisteredRuntime = Readonly<{
  detach: () => void;
  target: SessionChatRuntimeTarget;
}>;

function runtimeKey(target: SessionChatRuntimeTarget): string {
  return JSON.stringify([target.projectId, target.threadId]);
}

export class SessionCleanupRegistry implements SessionCleanupActions {
  readonly #runtimes = new Map<string, RegisteredRuntime>();

  register(target: SessionChatRuntimeTarget, detach: () => void): () => void {
    const key = runtimeKey(target);
    const registered = { detach, target };
    this.#runtimes.set(key, registered);

    return () => {
      if (this.#runtimes.get(key) === registered) {
        this.#runtimes.delete(key);
      }
    };
  }

  detachThreadReader = (target: SessionChatRuntimeTarget): void => {
    chatDraftStore.deleteThread(target.projectId, target.threadId);
    const key = runtimeKey(target);
    const registered = this.#runtimes.get(key);
    if (!registered) return;
    try {
      registered.detach();
    } catch (error) {
      logApiError("Failed to detach the deleted chat thread reader", error);
    } finally {
      if (this.#runtimes.get(key) === registered) this.#runtimes.delete(key);
    }
  };

  detachProjectReaders = (target: SessionChatProjectTarget): void => {
    chatDraftStore.deleteProject(target.projectId);
    const matches = [...this.#runtimes.values()].filter(
      (entry) => entry.target.projectId === target.projectId,
    );
    for (const registered of matches) {
      try {
        registered.detach();
      } catch (error) {
        logApiError("Failed to detach a deleted project chat reader", error);
      } finally {
        const key = runtimeKey(registered.target);
        if (this.#runtimes.get(key) === registered) this.#runtimes.delete(key);
      }
    }
  };
}

const SessionCleanupContext = createContext<SessionCleanupActions | undefined>(
  undefined,
);

export function SessionCleanupProvider({
  actions,
  children,
}: {
  actions: SessionCleanupActions;
  children?: ReactNode;
}) {
  return (
    <SessionCleanupContext.Provider value={actions}>
      {children}
    </SessionCleanupContext.Provider>
  );
}

export function useSessionCleanup(): SessionCleanupActions {
  const actions = use(SessionCleanupContext);
  if (!actions) {
    throw new Error("Session cleanup requires ChatRuntimeProvider.");
  }
  return actions;
}
