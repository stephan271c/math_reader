"use client";

/* eslint-disable react-refresh/only-export-components -- the destructive-action port and its provider form one boundary. */

import type { ThreadRuntime } from "@assistant-ui/react";
import { createContext, use, type ReactNode } from "react";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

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
  cancelProjectRuns(target: SessionChatProjectTarget): void;
  cancelThreadRun(target: SessionChatRuntimeTarget): void;
}

type RegisteredRuntime = Readonly<{
  runtime: ThreadRuntime;
  target: SessionChatRuntimeTarget;
}>;

function runtimeKey(target: SessionChatRuntimeTarget): string {
  return JSON.stringify([target.apiUrl, target.projectId, target.threadId]);
}

export class SessionChatCancellationIndex implements SessionChatRuntimeDestructiveActions {
  readonly #runtimes = new Map<string, RegisteredRuntime>();

  register(
    target: SessionChatRuntimeTarget,
    runtime: ThreadRuntime,
  ): () => void {
    const key = runtimeKey(target);
    const registered = { runtime, target };
    this.#runtimes.set(key, registered);

    return () => {
      if (this.#runtimes.get(key) === registered) {
        this.#runtimes.delete(key);
      }
    };
  }

  cancelThreadRun = (target: SessionChatRuntimeTarget): void => {
    const matches = [...this.#runtimes.values()].filter(
      (entry) => runtimeKey(entry.target) === runtimeKey(target),
    );
    for (const { runtime } of matches) runtime.cancelRun();
  };

  cancelProjectRuns = (target: SessionChatProjectTarget): void => {
    const matches = [...this.#runtimes.values()].filter(
      (entry) =>
        entry.target.apiUrl === target.apiUrl &&
        entry.target.projectId === target.projectId,
    );
    for (const { runtime } of matches) runtime.cancelRun();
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
