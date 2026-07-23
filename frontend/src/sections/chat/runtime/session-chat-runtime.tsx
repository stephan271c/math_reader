"use client";

/* eslint-disable react-refresh/only-export-components -- the destructive-action port and its provider form one boundary. */

import { createContext, use, type ReactNode } from "react";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";

export type SessionChatRuntimeTarget = Readonly<{
  apiUrl: string;
  projectId: string;
  threadId: CanonicalThreadId;
}>;

export type SessionChatProjectTarget = Readonly<{
  apiUrl: string;
  projectId: string;
}>;

export interface SessionChatRuntimeDestructiveActions {
  detachProjectReaders(target: SessionChatProjectTarget): void;
  detachThreadReader(target: SessionChatRuntimeTarget): void;
}

type RegisteredRuntime = Readonly<{
  detach: () => void;
  target: SessionChatRuntimeTarget;
}>;

function runtimeKey(target: SessionChatRuntimeTarget): string {
  return JSON.stringify([target.apiUrl, target.projectId, target.threadId]);
}

export class SessionChatRuntimeCleanupIndex implements SessionChatRuntimeDestructiveActions {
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
    const matches = [...this.#runtimes.values()].filter(
      (entry) => runtimeKey(entry.target) === runtimeKey(target),
    );
    for (const registered of matches) {
      try {
        registered.detach();
      } catch (error) {
        logApiError("Failed to detach the deleted chat thread reader", error);
      } finally {
        const key = runtimeKey(registered.target);
        if (this.#runtimes.get(key) === registered) this.#runtimes.delete(key);
      }
    }
  };

  detachProjectReaders = (target: SessionChatProjectTarget): void => {
    const matches = [...this.#runtimes.values()].filter(
      (entry) =>
        entry.target.apiUrl === target.apiUrl &&
        entry.target.projectId === target.projectId,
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

const SessionChatRuntimeDestructiveActionsContext = createContext<
  SessionChatRuntimeDestructiveActions | undefined
>(undefined);

export function SessionChatRuntimeDestructiveActionsProvider({
  actions,
  children,
}: {
  actions: SessionChatRuntimeDestructiveActions;
  children?: ReactNode;
}) {
  return (
    <SessionChatRuntimeDestructiveActionsContext.Provider value={actions}>
      {children}
    </SessionChatRuntimeDestructiveActionsContext.Provider>
  );
}

export function useSessionChatRuntimeDestructiveActions(): SessionChatRuntimeDestructiveActions {
  const actions = use(SessionChatRuntimeDestructiveActionsContext);
  if (!actions) {
    throw new Error(
      "Session chat runtime actions require ChatRuntimeProvider.",
    );
  }
  return actions;
}
