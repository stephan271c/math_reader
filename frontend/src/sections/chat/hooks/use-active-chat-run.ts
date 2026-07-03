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
  onRelease?: () => void;
  onUserStop?: () => void;
};

export type StartChatRunOptions = Pick<
  ActiveThreadChatRun,
  "onRelease" | "onUserStop"
>;

export type AbortChatRunOptions = {
  userStop?: boolean;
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
      currentRun.onRelease?.();
    },
    [writeActiveRun],
  );

  const abortRun = useCallback(
    (
      run: ActiveThreadChatRun,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      if (!isRunCurrent(run)) {
        return null;
      }
      run.controller.abort();
      writeActiveRun(null);
      if (options.userStop) {
        run.onUserStop?.();
      }
      run.onRelease?.();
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
      currentRun.onRelease?.();
      return currentRun;
    },
    [writeActiveRun],
  );

  const startRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ActiveThreadChatRun => {
      const previousRun = activeRunRef.current;
      if (previousRun) {
        previousRun.controller.abort();
        previousRun.onRelease?.();
      }

      const run: ActiveThreadChatRun = {
        controller: new AbortController(),
        error: null,
        onRelease: options.onRelease,
        onUserStop: options.onUserStop,
        scope,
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
    abortRun,
    abortRunForScope,
    failRun,
    finishRun,
    isRunCurrent,
    startRun,
    visibleRun,
  };
}
