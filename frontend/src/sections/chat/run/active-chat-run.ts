"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import {
  chatRunScopeKey,
  sameChatRunScope,
  type AbortChatRunOptions,
  type ActiveChatRunStreamOwnership,
  type ActiveThreadChatRun,
  type ChatRunId,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type ChatRunReleaseReason,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import { createRetainedChatRunResultOwnership } from "@/sections/chat/run/retained-chat-run-result-ownership";

type ProjectScope = {
  apiUrl: string;
  projectId: string;
};

type ChatRunRegistryState = Readonly<{
  retainedResultsByRunId: ReadonlyMap<ChatRunId, ActiveThreadChatRun>;
  runsByScope: ReadonlyMap<string, ActiveThreadChatRun>;
}>;

type ChatRunRegistryAction =
  | { run: ActiveThreadChatRun; type: "complete" }
  | { run: ActiveThreadChatRun; type: "remove" }
  | { run: ActiveThreadChatRun; type: "replace" }
  | { scope: ProjectScope; type: "retire-retained-for-project" }
  | { scope: ThreadChatRunScope; type: "retire-retained-for-thread" };

export type ChatRunRegistry = {
  abortRun: (
    run: ActiveThreadChatRun,
    options?: AbortChatRunOptions,
  ) => ActiveThreadChatRun | null;
  abortRunForScope: (
    scope: ChatRunScope,
    options?: AbortChatRunOptions,
  ) => ActiveThreadChatRun | null;
  abortRunsForProject: (projectScope: ProjectScope) => ActiveThreadChatRun[];
  createRunResultOwnership: (
    run: ActiveThreadChatRun,
  ) => ChatRunResultOwnership;
  createRunStreamOwnership: (
    run: ActiveThreadChatRun,
  ) => ActiveChatRunStreamOwnership;
  dismissRunFailure: (run: ActiveThreadChatRun) => boolean;
  failRun: (run: ActiveThreadChatRun, error: Error) => void;
  finishRun: (run: ActiveThreadChatRun) => void;
  retireRunsForProject: (projectScope: ProjectScope) => ActiveThreadChatRun[];
  retireRunsForThread: (scope: ThreadChatRunScope) => ActiveThreadChatRun[];
  runningRunsByThreadId: ActiveThreadChatRun[];
  runs: ActiveThreadChatRun[];
  startThreadRun: (
    scope: ThreadChatRunScope,
    options?: StartChatRunOptions,
  ) => ActiveThreadChatRun;
  visibleRunForScope: (scope: ChatRunScope) => ActiveThreadChatRun | null;
};

const INITIAL_STATE: ChatRunRegistryState = {
  retainedResultsByRunId: new Map(),
  runsByScope: new Map(),
};

const ChatRunRegistryContext = createContext<ChatRunRegistry | undefined>(
  undefined,
);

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

function isStreaming(run: ActiveThreadChatRun): boolean {
  return run.lifecycle === "streaming";
}

function chatRunRegistryReducer(
  state: ChatRunRegistryState,
  action: ChatRunRegistryAction,
): ChatRunRegistryState {
  if (action.type === "retire-retained-for-thread") {
    const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
    let changed = false;
    for (const run of retainedResultsByRunId.values()) {
      if (sameChatRunScope(run.scope, action.scope)) {
        retainedResultsByRunId.delete(run.id);
        changed = true;
      }
    }
    return changed ? { ...state, retainedResultsByRunId } : state;
  }

  if (action.type === "retire-retained-for-project") {
    const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
    let changed = false;
    for (const run of retainedResultsByRunId.values()) {
      if (scopeMatchesProject(run.scope, action.scope)) {
        retainedResultsByRunId.delete(run.id);
        changed = true;
      }
    }
    return changed ? { ...state, retainedResultsByRunId } : state;
  }

  const scopeKey = chatRunScopeKey(action.run.scope);
  const currentRun = state.runsByScope.get(scopeKey);

  if (action.type === "remove") {
    if (currentRun?.id !== action.run.id) {
      return state;
    }
    const runsByScope = new Map(state.runsByScope);
    runsByScope.delete(scopeKey);
    const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
    retainedResultsByRunId.delete(action.run.id);
    return { retainedResultsByRunId, runsByScope };
  }

  if (action.type === "complete") {
    if (currentRun?.id !== action.run.id) {
      return state;
    }
    const runsByScope = new Map(state.runsByScope);
    runsByScope.delete(scopeKey);
    const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
    retainedResultsByRunId.set(action.run.id, action.run);
    return { retainedResultsByRunId, runsByScope };
  }

  const runsByScope = new Map(state.runsByScope);
  runsByScope.set(scopeKey, action.run);
  return {
    retainedResultsByRunId: state.retainedResultsByRunId,
    runsByScope,
  };
}

function createThreadRun(
  scope: ThreadChatRunScope,
  options: StartChatRunOptions,
): ActiveThreadChatRun {
  return {
    blocksSameThreadSubmit: options.blocksSameThreadSubmit ?? false,
    controller: new AbortController(),
    error: null,
    humanMessageId: options.humanMessageId ?? null,
    id: createChatRunId(),
    lifecycle: "streaming",
    onFailureDismissed: options.onFailureDismissed,
    onRelease: options.onRelease,
    onUserStop: options.onUserStop,
    scope,
  };
}

export function ChatRunRegistryProvider({ children }: { children: ReactNode }) {
  const registry = useChatRunRegistryController();

  return createElement(
    ChatRunRegistryContext.Provider,
    { value: registry },
    children,
  );
}

export function useChatRunRegistry(): ChatRunRegistry {
  const registry = use(ChatRunRegistryContext);
  if (!registry) {
    throw new Error(
      "useChatRunRegistry must be used within a ChatRunRegistryProvider",
    );
  }
  return registry;
}

function useChatRunRegistryController(): ChatRunRegistry {
  const [state, setState] = useState<ChatRunRegistryState>(INITIAL_STATE);
  const stateRef = useRef<ChatRunRegistryState>(INITIAL_STATE);

  const dispatch = useCallback((action: ChatRunRegistryAction) => {
    const nextState = chatRunRegistryReducer(stateRef.current, action);
    if (nextState === stateRef.current) {
      return false;
    }
    stateRef.current = nextState;
    setState(nextState);
    return true;
  }, []);

  const currentRunForScope = useCallback(
    (scope: ThreadChatRunScope): ActiveThreadChatRun | null =>
      stateRef.current.runsByScope.get(chatRunScopeKey(scope)) ?? null,
    [],
  );

  const currentRunFor = useCallback(
    (run: ActiveThreadChatRun): ActiveThreadChatRun | null => {
      const currentRun = currentRunForScope(run.scope);
      if (
        currentRun?.id !== run.id ||
        !sameChatRunScope(currentRun.scope, run.scope)
      ) {
        return null;
      }
      return currentRun;
    },
    [currentRunForScope],
  );

  const removeRun = useCallback(
    (run: ActiveThreadChatRun) => dispatch({ run, type: "remove" }),
    [dispatch],
  );

  const replaceRun = useCallback(
    (run: ActiveThreadChatRun) => dispatch({ run, type: "replace" }),
    [dispatch],
  );

  const completeRun = useCallback(
    (run: ActiveThreadChatRun) => dispatch({ run, type: "complete" }),
    [dispatch],
  );

  const releaseRun = useCallback(
    (run: ActiveThreadChatRun, reason: ChatRunReleaseReason) => {
      run.onRelease?.(reason);
    },
    [],
  );

  const dismissRunFailure = useCallback(
    (run: ActiveThreadChatRun) => {
      const currentRun = currentRunFor(run);
      if (!currentRun || currentRun.lifecycle !== "failed") {
        return false;
      }
      currentRun.onFailureDismissed?.();
      removeRun(currentRun);
      return true;
    },
    [currentRunFor, removeRun],
  );

  const abortRun = useCallback(
    (
      run: ActiveThreadChatRun,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      const currentRun = currentRunFor(run);
      if (!currentRun) {
        return null;
      }
      if (currentRun.lifecycle === "failed") {
        return dismissRunFailure(currentRun) ? currentRun : null;
      }
      if (!isStreaming(currentRun)) {
        return null;
      }

      const releaseReason = options.userStop ? "user-stop" : "abort";
      const abortedRun: ActiveThreadChatRun = {
        ...currentRun,
        lifecycle: "aborted",
      };
      releaseRun(currentRun, releaseReason);
      currentRun.controller.abort();
      removeRun(abortedRun);
      if (options.userStop) {
        currentRun.onUserStop?.();
      }
      return abortedRun;
    },
    [currentRunFor, dismissRunFailure, releaseRun, removeRun],
  );

  const abortRunForScope = useCallback(
    (
      scope: ChatRunScope,
      options: AbortChatRunOptions = {},
    ): ActiveThreadChatRun | null => {
      if (!scope.threadId) {
        return null;
      }
      const currentRun = currentRunForScope(scope as ThreadChatRunScope);
      return currentRun ? abortRun(currentRun, options) : null;
    },
    [abortRun, currentRunForScope],
  );

  const abortRunsForProject = useCallback(
    (projectScope: ProjectScope): ActiveThreadChatRun[] => {
      const abortedRuns: ActiveThreadChatRun[] = [];
      for (const run of [...stateRef.current.runsByScope.values()]) {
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
    (run: ActiveThreadChatRun): ActiveThreadChatRun | null => {
      const currentRun = currentRunFor(run);
      if (!currentRun) {
        return null;
      }
      const retiredRun: ActiveThreadChatRun = {
        ...currentRun,
        lifecycle: "retired",
      };

      if (isStreaming(currentRun)) {
        currentRun.controller.abort();
        releaseRun(currentRun, "scope-cleanup");
      }
      if (currentRun.lifecycle === "failed") {
        currentRun.onFailureDismissed?.();
      }
      removeRun(retiredRun);
      return retiredRun;
    },
    [currentRunFor, releaseRun, removeRun],
  );

  const retireRunsForThread = useCallback(
    (scope: ThreadChatRunScope): ActiveThreadChatRun[] => {
      const retiredRuns: ActiveThreadChatRun[] = [];
      const currentRun = currentRunForScope(scope);
      if (currentRun) {
        const retiredRun = retireRun(currentRun);
        if (retiredRun) {
          retiredRuns.push(retiredRun);
        }
      }
      for (const run of stateRef.current.retainedResultsByRunId.values()) {
        if (sameChatRunScope(run.scope, scope)) {
          retiredRuns.push({ ...run, lifecycle: "retired" });
        }
      }
      dispatch({ scope, type: "retire-retained-for-thread" });
      return retiredRuns;
    },
    [currentRunForScope, dispatch, retireRun],
  );

  const retireRunsForProject = useCallback(
    (projectScope: ProjectScope): ActiveThreadChatRun[] => {
      const retiredRuns: ActiveThreadChatRun[] = [];
      for (const run of [...stateRef.current.runsByScope.values()]) {
        if (scopeMatchesProject(run.scope, projectScope)) {
          const retiredRun = retireRun(run);
          if (retiredRun) {
            retiredRuns.push(retiredRun);
          }
        }
      }
      for (const run of stateRef.current.retainedResultsByRunId.values()) {
        if (scopeMatchesProject(run.scope, projectScope)) {
          retiredRuns.push({ ...run, lifecycle: "retired" });
        }
      }
      dispatch({ scope: projectScope, type: "retire-retained-for-project" });
      return retiredRuns;
    },
    [dispatch, retireRun],
  );

  const startThreadRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ActiveThreadChatRun => {
      const previousRun = currentRunForScope(scope);
      if (previousRun) {
        if (isStreaming(previousRun)) {
          previousRun.controller.abort();
          releaseRun(previousRun, "supersede");
        }
        if (previousRun.lifecycle === "failed") {
          previousRun.onFailureDismissed?.();
        }
      }

      const run = createThreadRun(scope, options);
      replaceRun(run);
      return run;
    },
    [currentRunForScope, releaseRun, replaceRun],
  );

  const finishRun = useCallback(
    (run: ActiveThreadChatRun) => {
      const currentRun = currentRunFor(run);
      if (!currentRun || currentRun.lifecycle !== "streaming") {
        return;
      }
      const completedRun: ActiveThreadChatRun = {
        ...currentRun,
        lifecycle: "completed",
      };
      releaseRun(currentRun, "finish");
      completeRun(completedRun);
    },
    [completeRun, currentRunFor, releaseRun],
  );

  const failRun = useCallback(
    (run: ActiveThreadChatRun, error: Error) => {
      const currentRun = currentRunFor(run);
      if (!currentRun || currentRun.lifecycle !== "streaming") {
        return;
      }
      const failedRun: ActiveThreadChatRun = {
        ...currentRun,
        error,
        lifecycle: "failed",
      };
      releaseRun(currentRun, "failure");
      replaceRun(failedRun);
    },
    [currentRunFor, releaseRun, replaceRun],
  );

  const canRunApplyStreamResult = useCallback(
    (run: ActiveThreadChatRun) => currentRunFor(run)?.lifecycle === "streaming",
    [currentRunFor],
  );

  const canRunApplyRetainedResult = useCallback(
    (run: ActiveThreadChatRun) => {
      const currentRun = currentRunFor(run);
      const retainedRun = stateRef.current.retainedResultsByRunId.get(run.id);
      if (retainedRun && sameChatRunScope(retainedRun.scope, run.scope)) {
        return true;
      }
      return (
        currentRun !== null &&
        (currentRun.lifecycle === "streaming" ||
          currentRun.lifecycle === "failed" ||
          currentRun.lifecycle === "completed")
      );
    },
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
        canApplyResult: () => canRunApplyRetainedResult(run),
        scope: run.scope,
        signal: run.controller.signal,
      }),
    [canRunApplyRetainedResult],
  );

  const visibleRunForScope = useCallback(
    (scope: ChatRunScope): ActiveThreadChatRun | null => {
      if (!scope.threadId) {
        return null;
      }
      return (
        [...state.runsByScope.values()].find((run) =>
          sameChatRunScope(run.scope, scope),
        ) ?? null
      );
    },
    [state],
  );

  const runs = useMemo(
    () => [...state.runsByScope.values()],
    [state.runsByScope],
  );
  const runningRunsByThreadId = useMemo(
    () => runs.filter((run) => run.lifecycle === "streaming"),
    [runs],
  );

  return useMemo(
    () => ({
      abortRun,
      abortRunForScope,
      abortRunsForProject,
      createRunResultOwnership,
      createRunStreamOwnership,
      dismissRunFailure,
      failRun,
      finishRun,
      retireRunsForProject,
      retireRunsForThread,
      runningRunsByThreadId,
      runs,
      startThreadRun,
      visibleRunForScope,
    }),
    [
      abortRun,
      abortRunForScope,
      abortRunsForProject,
      createRunResultOwnership,
      createRunStreamOwnership,
      dismissRunFailure,
      failRun,
      finishRun,
      retireRunsForProject,
      retireRunsForThread,
      runningRunsByThreadId,
      runs,
      startThreadRun,
      visibleRunForScope,
    ],
  );
}
