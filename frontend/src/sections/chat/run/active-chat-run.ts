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
  type ChatRunAdmission,
  type ChatRunId,
  type ChatRunLifecycle,
  type ChatRunReleaseReason,
  type ChatRunResultOwnership,
  type ChatRunRetirement,
  type ChatRunScope,
  type ChatRunStreamOwnership,
  type StartChatRunOptions,
  type ThreadChatRunScope,
  type VisibleChatRunState,
} from "@/sections/chat/run/chat-run-lifecycle";
import { createRetainedChatRunResultOwnership } from "@/sections/chat/run/retained-chat-run-result-ownership";

export type ProjectScope = {
  apiUrl: string;
  projectId: string;
};

type ActiveThreadChatRun = Readonly<{
  assistantMessageId?: string;
  blocksSameThreadSubmit: boolean;
  controller: AbortController;
  error: Error | null;
  humanMessageId?: string;
  id: ChatRunId;
  lifecycle: ChatRunLifecycle;
  onFailureDismissed?: () => void;
  onRelease?: (reason: ChatRunReleaseReason) => void;
  onUserStop?: () => void;
  scope: ThreadChatRunScope;
}>;

type ChatRunRegistryState = Readonly<{
  retainedResultsByRunId: ReadonlyMap<ChatRunId, ActiveThreadChatRun>;
  runsByScope: ReadonlyMap<string, ActiveThreadChatRun>;
}>;

type ChatRunRegistryAction =
  | { run: ActiveThreadChatRun; type: "start" }
  | { admission: ChatRunAdmission; type: "finish" }
  | { admission: ChatRunAdmission; error: Error; type: "fail" }
  | { options: AbortChatRunOptions; runId: ChatRunId; type: "abort" }
  | { runId: ChatRunId; type: "dismissFailure" }
  | { scope: ThreadChatRunScope; type: "retireThread" }
  | { scope: ProjectScope; type: "retireProject" };

type ChatRunTransitionEffect =
  | { run: ActiveThreadChatRun; type: "abortController" }
  | { reason: ChatRunReleaseReason; run: ActiveThreadChatRun; type: "release" }
  | { run: ActiveThreadChatRun; type: "dismissFailure" }
  | { run: ActiveThreadChatRun; type: "userStop" };

type ChatRunRegistryTransition = Readonly<{
  changed: boolean;
  effects: ChatRunTransitionEffect[];
  retirements: ChatRunRetirement[];
  state: ChatRunRegistryState;
}>;

export type ChatRunRegistry = {
  abortRun: (runId: ChatRunId, options?: AbortChatRunOptions) => boolean;
  abortRunForScope: (
    scope: ChatRunScope,
    options?: AbortChatRunOptions,
  ) => boolean;
  admitThreadRun: (
    scope: ThreadChatRunScope,
    options?: StartChatRunOptions,
  ) => ChatRunAdmission;
  createRunResultOwnership: (
    admission: ChatRunAdmission,
  ) => ChatRunResultOwnership;
  createRunStreamOwnership: (
    admission: ChatRunAdmission,
  ) => ChatRunStreamOwnership;
  dismissRunFailure: (runId: ChatRunId) => boolean;
  failRun: (admission: ChatRunAdmission, error: Error) => boolean;
  finishRun: (admission: ChatRunAdmission) => boolean;
  retireRunsForProject: (projectScope: ProjectScope) => ChatRunRetirement[];
  retireRunsForThread: (scope: ThreadChatRunScope) => ChatRunRetirement[];
  runningRunsByThreadId: VisibleChatRunState[];
  runs: VisibleChatRunState[];
  visibleRunForScope: (scope: ChatRunScope) => VisibleChatRunState | null;
};

const INITIAL_STATE: ChatRunRegistryState = {
  retainedResultsByRunId: new Map(),
  runsByScope: new Map(),
};

const ChatRunRegistryContext = createContext<ChatRunRegistry | undefined>(
  undefined,
);

const ABORTED_SIGNAL = (() => {
  const controller = new AbortController();
  controller.abort();
  return controller.signal;
})();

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

function freezeThreadChatRunScope(
  scope: ThreadChatRunScope,
): ThreadChatRunScope {
  return Object.freeze({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
    threadId: scope.threadId,
  });
}

function isStreaming(run: ActiveThreadChatRun): boolean {
  return run.lifecycle === "streaming";
}

function createAdmission(run: ActiveThreadChatRun): ChatRunAdmission {
  return Object.freeze({
    ...(run.assistantMessageId
      ? { assistantMessageId: run.assistantMessageId }
      : {}),
    ...(run.humanMessageId ? { humanMessageId: run.humanMessageId } : {}),
    runId: run.id,
    scope: run.scope,
  });
}

function createVisibleRunState(
  run: ActiveThreadChatRun,
): VisibleChatRunState {
  return {
    ...(run.assistantMessageId
      ? { assistantMessageId: run.assistantMessageId }
      : {}),
    blocksSameThreadSubmit: run.blocksSameThreadSubmit,
    error: run.error,
    ...(run.humanMessageId ? { humanMessageId: run.humanMessageId } : {}),
    lifecycle: run.lifecycle,
    runId: run.id,
    scope: run.scope,
  };
}

function createRunRetirement(run: ActiveThreadChatRun): ChatRunRetirement {
  return {
    ...(run.assistantMessageId
      ? { assistantMessageId: run.assistantMessageId }
      : {}),
    ...(run.humanMessageId ? { humanMessageId: run.humanMessageId } : {}),
    lifecycle: "retired",
    runId: run.id,
    scope: run.scope,
  };
}

function emptyTransition(state: ChatRunRegistryState): ChatRunRegistryTransition {
  return {
    changed: false,
    effects: [],
    retirements: [],
    state,
  };
}

function findActiveRunById(
  state: ChatRunRegistryState,
  runId: ChatRunId,
): ActiveThreadChatRun | null {
  for (const run of state.runsByScope.values()) {
    if (run.id === runId) {
      return run;
    }
  }
  return null;
}

function currentRunForAdmission(
  state: ChatRunRegistryState,
  admission: ChatRunAdmission,
): ActiveThreadChatRun | null {
  const currentRun = state.runsByScope.get(chatRunScopeKey(admission.scope));
  if (
    currentRun?.id !== admission.runId ||
    !sameChatRunScope(currentRun.scope, admission.scope)
  ) {
    return null;
  }
  return currentRun;
}

function removeActiveRun(
  state: ChatRunRegistryState,
  run: ActiveThreadChatRun,
): ChatRunRegistryState {
  const runsByScope = new Map(state.runsByScope);
  runsByScope.delete(chatRunScopeKey(run.scope));
  return {
    retainedResultsByRunId: state.retainedResultsByRunId,
    runsByScope,
  };
}

function effectsForRetiredRun(
  run: ActiveThreadChatRun,
): ChatRunTransitionEffect[] {
  if (isStreaming(run)) {
    return [
      { run, type: "abortController" },
      { reason: "scope-cleanup", run, type: "release" },
    ];
  }
  if (run.lifecycle === "failed") {
    return [{ run, type: "dismissFailure" }];
  }
  return [];
}

function chatRunRegistryReducer(
  state: ChatRunRegistryState,
  action: ChatRunRegistryAction,
): ChatRunRegistryTransition {
  if (action.type === "start") {
    const scopeKey = chatRunScopeKey(action.run.scope);
    const previousRun = state.runsByScope.get(scopeKey);
    const effects: ChatRunTransitionEffect[] = [];
    if (previousRun) {
      if (isStreaming(previousRun)) {
        effects.push(
          { run: previousRun, type: "abortController" },
          { reason: "supersede", run: previousRun, type: "release" },
        );
      }
      if (previousRun.lifecycle === "failed") {
        effects.push({ run: previousRun, type: "dismissFailure" });
      }
    }

    const runsByScope = new Map(state.runsByScope);
    runsByScope.set(scopeKey, action.run);
    return {
      changed: true,
      effects,
      retirements: [],
      state: {
        retainedResultsByRunId: state.retainedResultsByRunId,
        runsByScope,
      },
    };
  }

  if (action.type === "finish") {
    const currentRun = currentRunForAdmission(state, action.admission);
    if (!currentRun || currentRun.lifecycle !== "streaming") {
      return emptyTransition(state);
    }
    const completedRun: ActiveThreadChatRun = {
      ...currentRun,
      lifecycle: "completed",
    };
    const runsByScope = new Map(state.runsByScope);
    runsByScope.delete(chatRunScopeKey(currentRun.scope));
    const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
    retainedResultsByRunId.set(currentRun.id, completedRun);
    return {
      changed: true,
      effects: [{ reason: "finish", run: currentRun, type: "release" }],
      retirements: [],
      state: { retainedResultsByRunId, runsByScope },
    };
  }

  if (action.type === "fail") {
    const currentRun = currentRunForAdmission(state, action.admission);
    if (!currentRun || currentRun.lifecycle !== "streaming") {
      return emptyTransition(state);
    }
    const failedRun: ActiveThreadChatRun = {
      ...currentRun,
      error: action.error,
      lifecycle: "failed",
    };
    const runsByScope = new Map(state.runsByScope);
    runsByScope.set(chatRunScopeKey(currentRun.scope), failedRun);
    return {
      changed: true,
      effects: [{ reason: "failure", run: currentRun, type: "release" }],
      retirements: [],
      state: {
        retainedResultsByRunId: state.retainedResultsByRunId,
        runsByScope,
      },
    };
  }

  if (action.type === "abort") {
    const currentRun = findActiveRunById(state, action.runId);
    if (!currentRun) {
      return emptyTransition(state);
    }
    if (currentRun.lifecycle === "failed") {
      return {
        changed: true,
        effects: [{ run: currentRun, type: "dismissFailure" }],
        retirements: [],
        state: removeActiveRun(state, currentRun),
      };
    }
    if (!isStreaming(currentRun)) {
      return emptyTransition(state);
    }
    const effects: ChatRunTransitionEffect[] = [
      {
        reason: action.options.userStop ? "user-stop" : "abort",
        run: currentRun,
        type: "release",
      },
      { run: currentRun, type: "abortController" },
    ];
    if (action.options.userStop) {
      effects.push({ run: currentRun, type: "userStop" });
    }
    return {
      changed: true,
      effects,
      retirements: [],
      state: removeActiveRun(state, currentRun),
    };
  }

  if (action.type === "dismissFailure") {
    const currentRun = findActiveRunById(state, action.runId);
    if (!currentRun || currentRun.lifecycle !== "failed") {
      return emptyTransition(state);
    }
    return {
      changed: true,
      effects: [{ run: currentRun, type: "dismissFailure" }],
      retirements: [],
      state: removeActiveRun(state, currentRun),
    };
  }

  const retireActiveRun = (run: ActiveThreadChatRun) =>
    action.type === "retireThread"
      ? sameChatRunScope(run.scope, action.scope)
      : scopeMatchesProject(run.scope, action.scope);

  const runsByScope = new Map(state.runsByScope);
  const retainedResultsByRunId = new Map(state.retainedResultsByRunId);
  const effects: ChatRunTransitionEffect[] = [];
  const retirements: ChatRunRetirement[] = [];

  for (const [scopeKey, run] of state.runsByScope) {
    if (!retireActiveRun(run)) {
      continue;
    }
    runsByScope.delete(scopeKey);
    retirements.push(createRunRetirement(run));
    effects.push(...effectsForRetiredRun(run));
  }

  for (const [runId, run] of state.retainedResultsByRunId) {
    if (!retireActiveRun(run)) {
      continue;
    }
    retainedResultsByRunId.delete(runId);
    retirements.push(createRunRetirement(run));
  }

  if (retirements.length === 0) {
    return emptyTransition(state);
  }

  return {
    changed: true,
    effects,
    retirements,
    state: { retainedResultsByRunId, runsByScope },
  };
}

function createThreadRun(
  scope: ThreadChatRunScope,
  options: StartChatRunOptions,
): ActiveThreadChatRun {
  return {
    ...(options.assistantMessageId
      ? { assistantMessageId: options.assistantMessageId }
      : {}),
    blocksSameThreadSubmit: options.blocksSameThreadSubmit ?? false,
    controller: new AbortController(),
    error: null,
    ...(options.humanMessageId
      ? { humanMessageId: options.humanMessageId }
      : {}),
    id: createChatRunId(),
    lifecycle: "streaming",
    onFailureDismissed: options.onFailureDismissed,
    onRelease: options.onRelease,
    onUserStop: options.onUserStop,
    scope: freezeThreadChatRunScope(scope),
  };
}

function runTransitionEffects(effects: ChatRunTransitionEffect[]): void {
  for (const effect of effects) {
    if (effect.type === "abortController") {
      effect.run.controller.abort();
      continue;
    }
    if (effect.type === "release") {
      effect.run.onRelease?.(effect.reason);
      continue;
    }
    if (effect.type === "dismissFailure") {
      effect.run.onFailureDismissed?.();
      continue;
    }
    effect.run.onUserStop?.();
  }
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

  const applyTransition = useCallback((action: ChatRunRegistryAction) => {
    const transition = chatRunRegistryReducer(stateRef.current, action);
    if (!transition.changed) {
      return transition;
    }
    stateRef.current = transition.state;
    setState(transition.state);
    runTransitionEffects(transition.effects);
    return transition;
  }, []);

  const currentRunForScope = useCallback(
    (scope: ThreadChatRunScope): ActiveThreadChatRun | null =>
      stateRef.current.runsByScope.get(chatRunScopeKey(scope)) ?? null,
    [],
  );

  const currentRunForAdmissionRef = useCallback(
    (admission: ChatRunAdmission): ActiveThreadChatRun | null =>
      currentRunForAdmission(stateRef.current, admission),
    [],
  );

  const dismissRunFailure = useCallback(
    (runId: ChatRunId) =>
      applyTransition({ runId, type: "dismissFailure" }).changed,
    [applyTransition],
  );

  const abortRun = useCallback(
    (runId: ChatRunId, options: AbortChatRunOptions = {}): boolean =>
      applyTransition({ options, runId, type: "abort" }).changed,
    [applyTransition],
  );

  const abortRunForScope = useCallback(
    (scope: ChatRunScope, options: AbortChatRunOptions = {}): boolean => {
      if (!scope.threadId) {
        return false;
      }
      const currentRun = currentRunForScope(scope as ThreadChatRunScope);
      return currentRun ? abortRun(currentRun.id, options) : false;
    },
    [abortRun, currentRunForScope],
  );

  const retireRunsForThread = useCallback(
    (scope: ThreadChatRunScope): ChatRunRetirement[] =>
      applyTransition({ scope, type: "retireThread" }).retirements,
    [applyTransition],
  );

  const retireRunsForProject = useCallback(
    (scope: ProjectScope): ChatRunRetirement[] =>
      applyTransition({ scope, type: "retireProject" }).retirements,
    [applyTransition],
  );

  const admitThreadRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ChatRunAdmission => {
      const run = createThreadRun(scope, options);
      applyTransition({ run, type: "start" });
      return createAdmission(run);
    },
    [applyTransition],
  );

  const finishRun = useCallback(
    (admission: ChatRunAdmission): boolean =>
      applyTransition({ admission, type: "finish" }).changed,
    [applyTransition],
  );

  const failRun = useCallback(
    (admission: ChatRunAdmission, error: Error): boolean =>
      applyTransition({ admission, error, type: "fail" }).changed,
    [applyTransition],
  );

  const canRunApplyStreamResult = useCallback(
    (admission: ChatRunAdmission) =>
      currentRunForAdmissionRef(admission)?.lifecycle === "streaming",
    [currentRunForAdmissionRef],
  );

  const canRunApplyRetainedResult = useCallback(
    (admission: ChatRunAdmission) => {
      const currentRun = currentRunForAdmissionRef(admission);
      const retainedRun = stateRef.current.retainedResultsByRunId.get(
        admission.runId,
      );
      if (
        retainedRun &&
        sameChatRunScope(retainedRun.scope, admission.scope)
      ) {
        return true;
      }
      return (
        currentRun !== null &&
        (currentRun.lifecycle === "streaming" ||
          currentRun.lifecycle === "failed" ||
          currentRun.lifecycle === "completed")
      );
    },
    [currentRunForAdmissionRef],
  );

  const createRunStreamOwnership = useCallback(
    (admission: ChatRunAdmission): ChatRunStreamOwnership => ({
      canApplyResult: () => canRunApplyStreamResult(admission),
      scope: admission.scope,
      signal:
        currentRunForAdmissionRef(admission)?.controller.signal ??
        ABORTED_SIGNAL,
    }),
    [canRunApplyStreamResult, currentRunForAdmissionRef],
  );

  const createRunResultOwnership = useCallback(
    (admission: ChatRunAdmission): ChatRunResultOwnership =>
      createRetainedChatRunResultOwnership({
        canApplyResult: () => canRunApplyRetainedResult(admission),
        scope: admission.scope,
        signal:
          currentRunForAdmissionRef(admission)?.controller.signal ??
          stateRef.current.retainedResultsByRunId.get(admission.runId)
            ?.controller.signal ??
          ABORTED_SIGNAL,
      }),
    [canRunApplyRetainedResult, currentRunForAdmissionRef],
  );

  const visibleRunForScope = useCallback(
    (scope: ChatRunScope): VisibleChatRunState | null => {
      if (!scope.threadId) {
        return null;
      }
      const run = state.runsByScope.get(
        chatRunScopeKey(scope as ThreadChatRunScope),
      );
      return run ? createVisibleRunState(run) : null;
    },
    [state],
  );

  const runs = useMemo(
    () => [...state.runsByScope.values()].map(createVisibleRunState),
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
      admitThreadRun,
      createRunResultOwnership,
      createRunStreamOwnership,
      dismissRunFailure,
      failRun,
      finishRun,
      retireRunsForProject,
      retireRunsForThread,
      runningRunsByThreadId,
      runs,
      visibleRunForScope,
    }),
    [
      abortRun,
      abortRunForScope,
      admitThreadRun,
      createRunResultOwnership,
      createRunStreamOwnership,
      dismissRunFailure,
      failRun,
      finishRun,
      retireRunsForProject,
      retireRunsForThread,
      runningRunsByThreadId,
      runs,
      visibleRunForScope,
    ],
  );
}
