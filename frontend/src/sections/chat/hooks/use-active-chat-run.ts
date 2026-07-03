"use client";

import { useCallback, useMemo, useRef, useState } from "react";

export type ChatRunScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export type ThreadChatRunScope = ChatRunScope & { threadId: string };

export type ChatRunReleaseReason =
  | "abort"
  | "failure"
  | "finish"
  | "scope-cleanup"
  | "supersede"
  | "user-stop";

type ChatRunReleaseState = {
  failureDismissed: boolean;
  released: boolean;
};

export type ActiveThreadChatRun = {
  scope: ThreadChatRunScope;
  controller: AbortController;
  error: Error | null;
  onFailureDismissed?: () => void;
  onRelease?: (reason: ChatRunReleaseReason) => void;
  onUserStop?: () => void;
  releaseState: ChatRunReleaseState;
};

export type StartChatRunOptions = Pick<
  ActiveThreadChatRun,
  "onFailureDismissed" | "onRelease" | "onUserStop"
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

  const releaseRun = useCallback(
    (run: ActiveThreadChatRun, reason: ChatRunReleaseReason) => {
      if (run.releaseState.released) {
        return false;
      }
      run.releaseState.released = true;
      run.onRelease?.(reason);
      return true;
    },
    [],
  );

  const dismissFailedRun = useCallback((run: ActiveThreadChatRun) => {
    if (
      run.error === null ||
      !run.releaseState.released ||
      run.releaseState.failureDismissed
    ) {
      return false;
    }
    run.releaseState.failureDismissed = true;
    run.onFailureDismissed?.();
    return true;
  }, []);

  const abortRunForScope = useCallback(
    (scope: ChatRunScope) => {
      const currentRun = activeRunRef.current;
      if (!currentRun || !sameChatRunScope(currentRun.scope, scope)) {
        return;
      }
      if (!currentRun.releaseState.released) {
        currentRun.controller.abort();
      }
      writeActiveRun(null);
      releaseRun(currentRun, "scope-cleanup");
      dismissFailedRun(currentRun);
    },
    [dismissFailedRun, releaseRun, writeActiveRun],
  );

  const abortRun = useCallback(
    (
      run: ActiveThreadChatRun,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      if (!isRunCurrent(run)) {
        return null;
      }
      const releaseReason = options.userStop ? "user-stop" : "abort";
      const released = releaseRun(run, releaseReason);
      if (!released) {
        if (dismissFailedRun(run)) {
          writeActiveRun(null);
          return run;
        }
        return null;
      }
      run.controller.abort();
      writeActiveRun(null);
      if (options.userStop) {
        run.onUserStop?.();
      }
      return run;
    },
    [dismissFailedRun, isRunCurrent, releaseRun, writeActiveRun],
  );

  const abortCurrentRunUnlessScope = useCallback(
    (scope: ChatRunScope): ActiveThreadChatRun | null => {
      const currentRun = activeRunRef.current;
      if (!currentRun || sameChatRunScope(currentRun.scope, scope)) {
        return null;
      }
      if (!currentRun.releaseState.released) {
        currentRun.controller.abort();
      }
      writeActiveRun(null);
      releaseRun(currentRun, "scope-cleanup");
      dismissFailedRun(currentRun);
      return currentRun;
    },
    [dismissFailedRun, releaseRun, writeActiveRun],
  );

  const startRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ActiveThreadChatRun => {
      const previousRun = activeRunRef.current;
      if (previousRun) {
        if (!previousRun.releaseState.released) {
          previousRun.controller.abort();
        }
        releaseRun(previousRun, "supersede");
        dismissFailedRun(previousRun);
      }

      const run: ActiveThreadChatRun = {
        controller: new AbortController(),
        error: null,
        onFailureDismissed: options.onFailureDismissed,
        onRelease: options.onRelease,
        onUserStop: options.onUserStop,
        releaseState: { failureDismissed: false, released: false },
        scope,
      };
      writeActiveRun(run);
      return run;
    },
    [dismissFailedRun, releaseRun, writeActiveRun],
  );

  const finishRun = useCallback(
    (run: ActiveThreadChatRun) => {
      if (!isRunCurrent(run)) {
        return;
      }
      releaseRun(run, "finish");
      writeActiveRun(null);
    },
    [isRunCurrent, releaseRun, writeActiveRun],
  );

  const failRun = useCallback(
    (run: ActiveThreadChatRun, error: Error) => {
      if (!isRunCurrent(run)) {
        return;
      }
      releaseRun(run, "failure");
      writeActiveRun({ ...run, error });
    },
    [isRunCurrent, releaseRun, writeActiveRun],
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
