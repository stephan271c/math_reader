"use client";

import { useCallback, useMemo, useRef, useState } from "react";

export type ChatRunScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export type ThreadChatRunScope = ChatRunScope & { threadId: string };

export type ActiveThreadChatRun = {
  scope: ThreadChatRunScope;
  controller: AbortController;
  error: Error | null;
  stopNavigatesToNoThread?: boolean;
  stopRestoreText?: string;
};

type StartChatRunOptions = {
  stopNavigatesToNoThread?: boolean;
  stopRestoreText?: string;
};

export function sameChatRunScope(
  left: ChatRunScope,
  right: ChatRunScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

export function useActiveChatRun({
  visibleScope,
}: {
  visibleScope: ChatRunScope;
}) {
  const [activeRun, setActiveRun] = useState<ActiveThreadChatRun | null>(null);
  const activeRunRef = useRef<ActiveThreadChatRun | null>(null);

  const writeActiveRun = useCallback((nextRun: ActiveThreadChatRun | null) => {
    activeRunRef.current = nextRun;
    setActiveRun(nextRun);
  }, []);

  const visibleRun = useMemo(
    () =>
      activeRun && sameChatRunScope(activeRun.scope, visibleScope)
        ? activeRun
        : null,
    [activeRun, visibleScope],
  );

  const isRunCurrent = useCallback((run: ActiveThreadChatRun) => {
    const currentRun = activeRunRef.current;
    if (!currentRun) {
      return false;
    }
    return (
      currentRun.controller === run.controller &&
      sameChatRunScope(currentRun.scope, run.scope)
    );
  }, []);

  const abortRunForScope = useCallback(
    (scope: ChatRunScope) => {
      const currentRun = activeRunRef.current;
      if (!currentRun || !sameChatRunScope(currentRun.scope, scope)) {
        return;
      }
      currentRun.controller.abort();
      writeActiveRun(null);
    },
    [writeActiveRun],
  );

  const abortCurrentRunUnlessScope = useCallback(
    (scope: ChatRunScope) => {
      const currentRun = activeRunRef.current;
      if (!currentRun || sameChatRunScope(currentRun.scope, scope)) {
        return;
      }
      currentRun.controller.abort();
      writeActiveRun(null);
    },
    [writeActiveRun],
  );

  const startRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ActiveThreadChatRun => {
      const currentRun = activeRunRef.current;
      if (currentRun) {
        currentRun.controller.abort();
      }

      const run: ActiveThreadChatRun = {
        controller: new AbortController(),
        error: null,
        scope,
        ...(options.stopNavigatesToNoThread !== undefined
          ? { stopNavigatesToNoThread: options.stopNavigatesToNoThread }
          : {}),
        ...(options.stopRestoreText !== undefined
          ? { stopRestoreText: options.stopRestoreText }
          : {}),
      };
      writeActiveRun(run);
      return run;
    },
    [writeActiveRun],
  );

  const finishRun = useCallback(
    (run: ActiveThreadChatRun) => {
      if (!isRunCurrent(run)) {
        return;
      }
      writeActiveRun(null);
    },
    [isRunCurrent, writeActiveRun],
  );

  const failRun = useCallback(
    (run: ActiveThreadChatRun, error: Error) => {
      if (!isRunCurrent(run)) {
        return;
      }
      writeActiveRun({ ...run, error });
    },
    [isRunCurrent, writeActiveRun],
  );

  return {
    activeRun,
    abortCurrentRunUnlessScope,
    abortRunForScope,
    failRun,
    finishRun,
    isRunCurrent,
    startRun,
    visibleRun,
  };
}
