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
};

export type StartChatRunResult = {
  run: ActiveThreadChatRun;
  supersededRun: ActiveThreadChatRun | null;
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

  const abortRun = useCallback(
    (run: ActiveThreadChatRun): ActiveThreadChatRun | null => {
      if (!isRunCurrent(run)) {
        return null;
      }
      run.controller.abort();
      writeActiveRun(null);
      return run;
    },
    [isRunCurrent, writeActiveRun],
  );

  const abortCurrentRunUnlessScope = useCallback(
    (scope: ChatRunScope): ActiveThreadChatRun | null => {
      const currentRun = activeRunRef.current;
      if (!currentRun || sameChatRunScope(currentRun.scope, scope)) {
        return null;
      }
      currentRun.controller.abort();
      writeActiveRun(null);
      return currentRun;
    },
    [writeActiveRun],
  );

  const startRun = useCallback(
    (scope: ThreadChatRunScope): StartChatRunResult => {
      const supersededRun = activeRunRef.current;
      if (supersededRun) {
        supersededRun.controller.abort();
      }

      const run: ActiveThreadChatRun = {
        controller: new AbortController(),
        error: null,
        scope,
      };
      writeActiveRun(run);
      return { run, supersededRun };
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
    abortRun,
    abortRunForScope,
    failRun,
    finishRun,
    isRunCurrent,
    startRun,
    visibleRun,
  };
}
