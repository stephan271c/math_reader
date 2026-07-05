"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  chatRunScopeKey,
  sameChatRunScope,
  type AbortChatRunOptions,
  type ActiveChatRunStreamOwnership,
  type ActiveThreadChatRun,
  type ChatRunId,
  type ChatRunResultOwnership,
  type ChatRunReleaseReason,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import {
  subscribeChatRunRetirement,
  type ChatRunRetirementEvent,
} from "@/sections/chat/run/chat-run-retirement";
import { createRetainedChatRunResultOwnership } from "@/sections/chat/run/retained-chat-run-result-ownership";

type ProjectScope = {
  apiUrl: string;
  projectId: string;
};

let nextRunId = 0;

function createChatRunId(): ChatRunId {
  nextRunId += 1;
  return String(nextRunId);
}

function scopeMatchesProject(
  scope: ThreadChatRunScope,
  projectScope: ProjectScope,
): boolean {
  return (
    scope.apiUrl === projectScope.apiUrl &&
    scope.projectId === projectScope.projectId
  );
}

function eventMatchesRun(
  event: ChatRunRetirementEvent,
  run: ActiveThreadChatRun,
): boolean {
  if (!scopeMatchesProject(run.scope, event)) {
    return false;
  }
  return event.type === "project" || run.scope.threadId === event.threadId;
}

function releaseReasonRetiresResults(reason: ChatRunReleaseReason): boolean {
  return (
    reason === "abort" ||
    reason === "scope-cleanup" ||
    reason === "supersede" ||
    reason === "user-stop"
  );
}

export function useChatRunRegistry() {
  const [runs, setRuns] = useState<ActiveThreadChatRun[]>([]);
  const runsByScopeRef = useRef<Map<string, ActiveThreadChatRun>>(new Map());

  const publishRuns = useCallback(() => {
    setRuns([...runsByScopeRef.current.values()]);
  }, []);

  const releaseRun = useCallback(
    (run: ActiveThreadChatRun, reason: ChatRunReleaseReason) => {
      if (run.releaseState.released) {
        return false;
      }
      run.releaseState.released = true;
      if (releaseReasonRetiresResults(reason)) {
        run.releaseState.resultRetired = true;
      }
      run.onRelease?.(reason);
      return true;
    },
    [],
  );

  const dismissRunFailure = useCallback((run: ActiveThreadChatRun) => {
    if (
      run.error === null ||
      !run.releaseState.released ||
      run.releaseState.failureDismissed
    ) {
      return false;
    }
    run.releaseState.failureDismissed = true;
    run.releaseState.resultRetired = true;
    run.onFailureDismissed?.();
    return true;
  }, []);

  const currentRunFor = useCallback((run: ActiveThreadChatRun) => {
    const currentRun = runsByScopeRef.current.get(chatRunScopeKey(run.scope));
    if (
      currentRun?.id !== run.id ||
      !sameChatRunScope(currentRun.scope, run.scope)
    ) {
      return null;
    }
    return currentRun;
  }, []);

  const isRunCurrent = useCallback(
    (run: ActiveThreadChatRun) => currentRunFor(run) !== null,
    [currentRunFor],
  );

  const canRunApplyStreamResult = useCallback(
    (run: ActiveThreadChatRun) => currentRunFor(run)?.status === "streaming",
    [currentRunFor],
  );

  const createRunStreamOwnership = useCallback(
    (run: ActiveThreadChatRun): ActiveChatRunStreamOwnership => ({
      canApplyResult: () => canRunApplyStreamResult(run),
      run,
      scope: run.scope,
      signal: run.controller.signal,
    }),
    [canRunApplyStreamResult],
  );

  const createRunResultOwnership = useCallback(
    (run: ActiveThreadChatRun): ChatRunResultOwnership =>
      createRetainedChatRunResultOwnership({
        canApplyResult: () => !run.releaseState.resultRetired,
        scope: run.scope,
        signal: run.controller.signal,
      }),
    [],
  );

  const removeRun = useCallback(
    (run: ActiveThreadChatRun) => {
      const scopeKey = chatRunScopeKey(run.scope);
      const currentRun = runsByScopeRef.current.get(scopeKey);
      if (currentRun?.id !== run.id) {
        return false;
      }
      runsByScopeRef.current.delete(scopeKey);
      publishRuns();
      return true;
    },
    [publishRuns],
  );

  const replaceRun = useCallback(
    (run: ActiveThreadChatRun) => {
      runsByScopeRef.current.set(chatRunScopeKey(run.scope), run);
      publishRuns();
    },
    [publishRuns],
  );

  const abortRun = useCallback(
    (
      run: ActiveThreadChatRun,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      if (!isRunCurrent(run)) {
        return null;
      }
      if (run.status === "failed") {
        if (dismissRunFailure(run)) {
          removeRun(run);
          return run;
        }
        return null;
      }

      const releaseReason = options.userStop ? "user-stop" : "abort";
      const released = releaseRun(run, releaseReason);
      if (!released) {
        return null;
      }
      run.status = "aborted";
      run.controller.abort();
      removeRun(run);
      if (options.userStop) {
        run.onUserStop?.();
      }
      return run;
    },
    [dismissRunFailure, isRunCurrent, releaseRun, removeRun],
  );

  const abortRunForScope = useCallback(
    (
      scope: ChatRunScope,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      if (!scope.threadId) {
        return null;
      }
      const currentRun = runsByScopeRef.current.get(
        chatRunScopeKey(scope as ThreadChatRunScope),
      );
      return currentRun ? abortRun(currentRun, options) : null;
    },
    [abortRun],
  );

  const abortRunsForProject = useCallback(
    (projectScope: ProjectScope): ActiveThreadChatRun[] => {
      const abortedRuns: ActiveThreadChatRun[] = [];
      for (const run of [...runsByScopeRef.current.values()]) {
        if (scopeMatchesProject(run.scope, projectScope)) {
          const abortedRun = abortRun(run);
          if (abortedRun) {
            abortedRuns.push(abortedRun);
          }
        }
      }
      return abortedRuns;
    },
    [abortRun],
  );

  const retireRun = useCallback(
    (run: ActiveThreadChatRun) => {
      if (!isRunCurrent(run)) {
        return false;
      }
      if (!run.releaseState.released) {
        run.status = "aborted";
        run.controller.abort();
        releaseRun(run, "scope-cleanup");
      }
      dismissRunFailure(run);
      return removeRun(run);
    },
    [dismissRunFailure, isRunCurrent, releaseRun, removeRun],
  );

  const retireRunsForEvent = useCallback(
    (event: ChatRunRetirementEvent) => {
      for (const run of [...runsByScopeRef.current.values()]) {
        if (eventMatchesRun(event, run)) {
          retireRun(run);
        }
      }
    },
    [retireRun],
  );

  useEffect(
    () => subscribeChatRunRetirement(retireRunsForEvent),
    [retireRunsForEvent],
  );

  const startThreadRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ActiveThreadChatRun => {
      const previousRun = runsByScopeRef.current.get(chatRunScopeKey(scope));
      if (previousRun) {
        if (!previousRun.releaseState.released) {
          previousRun.status = "aborted";
          previousRun.controller.abort();
          releaseRun(previousRun, "supersede");
        }
        dismissRunFailure(previousRun);
      }

      const run: ActiveThreadChatRun = {
        blocksSameThreadSubmit: options.blocksSameThreadSubmit ?? false,
        controller: new AbortController(),
        error: null,
        humanMessageId: options.humanMessageId ?? null,
        id: createChatRunId(),
        onFailureDismissed: options.onFailureDismissed,
        onRelease: options.onRelease,
        onUserStop: options.onUserStop,
        releaseState: {
          failureDismissed: false,
          released: false,
          resultRetired: false,
        },
        scope,
        status: "streaming",
      };
      replaceRun(run);
      return run;
    },
    [dismissRunFailure, releaseRun, replaceRun],
  );

  const finishRun = useCallback(
    (run: ActiveThreadChatRun) => {
      if (!isRunCurrent(run) || run.status !== "streaming") {
        return;
      }
      run.status = "completed";
      releaseRun(run, "finish");
      removeRun(run);
    },
    [isRunCurrent, releaseRun, removeRun],
  );

  const failRun = useCallback(
    (run: ActiveThreadChatRun, error: Error) => {
      if (!isRunCurrent(run) || run.status !== "streaming") {
        return;
      }
      releaseRun(run, "failure");
      replaceRun({
        ...run,
        error,
        releaseState: run.releaseState,
        status: "failed",
      });
    },
    [isRunCurrent, releaseRun, replaceRun],
  );

  const visibleRunForScope = useCallback(
    (scope: ChatRunScope): ActiveThreadChatRun | null => {
      if (!scope.threadId) {
        return null;
      }
      return runs.find((run) => sameChatRunScope(run.scope, scope)) ?? null;
    },
    [runs],
  );

  return {
    abortRun,
    abortRunForScope,
    abortRunsForProject,
    createRunResultOwnership,
    createRunStreamOwnership,
    dismissRunFailure,
    failRun,
    finishRun,
    runningRunsByThreadId: runs.filter((run) => run.status === "streaming"),
    runs,
    startThreadRun,
    visibleRunForScope,
  };
}
