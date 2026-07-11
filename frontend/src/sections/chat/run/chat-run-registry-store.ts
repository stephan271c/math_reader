import {
  sameChatRunScope,
  type ChatRunHandle,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";

export type ProjectScope = Readonly<{
  apiUrl: string;
  projectId: string;
}>;

export type ChatRunRegistrySnapshot = Readonly<{
  activeThreadIds: readonly string[];
}>;

export type ChatRunRegistryCommands = Pick<
  ChatRunRegistryStore,
  | "retireRunsForApi"
  | "retireRunsForProject"
  | "retireRunsForThread"
  | "settleThreadRun"
  | "stopThreadRun"
  | "tryStartThreadRun"
>;

export type ChatRunRegistryStore = {
  dispose: () => void;
  getSnapshot: () => ChatRunRegistrySnapshot;
  retireRunsForApi: (apiUrl: string) => void;
  retireRunsForProject: (scope: ProjectScope) => void;
  retireRunsForThread: (scope: ThreadChatRunScope) => void;
  settleThreadRun: (handle: ChatRunHandle) => boolean;
  stopThreadRun: (threadId: string) => boolean;
  subscribe: (listener: () => void) => () => void;
  tryStartThreadRun: (
    scope: ThreadChatRunScope,
    options?: StartChatRunOptions,
  ) => ChatRunHandle | null;
};

type ActiveThreadRun = ChatRunHandle &
  Readonly<{
    controller: AbortController;
    onUserStop?: () => void;
  }>;

const EMPTY_ACTIVE_THREAD_IDS: readonly string[] = Object.freeze([]);

export const EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT: ChatRunRegistrySnapshot =
  Object.freeze({ activeThreadIds: EMPTY_ACTIVE_THREAD_IDS });

function scopeMatchesProject(
  scope: ThreadChatRunScope,
  projectScope: ProjectScope,
): boolean {
  return (
    scope.apiUrl === projectScope.apiUrl &&
    scope.projectId === projectScope.projectId
  );
}

function copyThreadChatRunScope(scope: ThreadChatRunScope): ThreadChatRunScope {
  return {
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
    threadId: scope.threadId,
  };
}

export function createChatRunRegistryStore(): ChatRunRegistryStore {
  let disposed = false;
  let runsByThreadId = new Map<string, ActiveThreadRun>();
  let snapshot = EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT;
  const listeners = new Set<() => void>();

  const commitRuns = (nextRuns: Map<string, ActiveThreadRun>): void => {
    runsByThreadId = nextRuns;
    snapshot =
      nextRuns.size === 0
        ? EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT
        : Object.freeze({
            activeThreadIds: Object.freeze([...nextRuns.keys()]),
          });
    [...listeners].forEach((listener) => listener());
  };

  const retireMatchingRuns = (
    matches: (run: ActiveThreadRun) => boolean,
  ): void => {
    if (disposed) {
      return;
    }

    const retiredRuns: ActiveThreadRun[] = [];
    const nextRuns = new Map(runsByThreadId);
    for (const [threadId, run] of runsByThreadId) {
      if (!matches(run)) {
        continue;
      }
      nextRuns.delete(threadId);
      retiredRuns.push(run);
    }
    if (retiredRuns.length === 0) {
      return;
    }

    commitRuns(nextRuns);
    retiredRuns.forEach((run) => run.controller.abort());
  };

  const store: ChatRunRegistryStore = {
    dispose: () => {
      if (disposed) {
        return;
      }

      disposed = true;
      const retiredRuns = [...runsByThreadId.values()];
      if (retiredRuns.length > 0) {
        commitRuns(new Map());
      }
      listeners.clear();
      retiredRuns.forEach((run) => run.controller.abort());
    },
    getSnapshot: () => snapshot,
    retireRunsForApi: (apiUrl) => {
      retireMatchingRuns((run) => run.scope.apiUrl === apiUrl);
    },
    retireRunsForProject: (projectScope) => {
      retireMatchingRuns((run) => scopeMatchesProject(run.scope, projectScope));
    },
    retireRunsForThread: (scope) => {
      if (disposed) {
        return;
      }
      const currentRun = runsByThreadId.get(scope.threadId);
      if (!currentRun || !sameChatRunScope(currentRun.scope, scope)) {
        return;
      }

      const nextRuns = new Map(runsByThreadId);
      nextRuns.delete(scope.threadId);
      commitRuns(nextRuns);
      currentRun.controller.abort();
    },
    settleThreadRun: (handle) => {
      if (disposed || runsByThreadId.get(handle.scope.threadId) !== handle) {
        return false;
      }

      const nextRuns = new Map(runsByThreadId);
      nextRuns.delete(handle.scope.threadId);
      commitRuns(nextRuns);
      return true;
    },
    stopThreadRun: (threadId) => {
      if (disposed) {
        return false;
      }
      const currentRun = runsByThreadId.get(threadId);
      if (!currentRun) {
        return false;
      }

      const nextRuns = new Map(runsByThreadId);
      nextRuns.delete(threadId);
      commitRuns(nextRuns);
      currentRun.controller.abort();
      currentRun.onUserStop?.();
      return true;
    },
    subscribe: (listener) => {
      if (disposed) {
        return () => undefined;
      }
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    tryStartThreadRun: (scope, options = {}) => {
      if (disposed || runsByThreadId.has(scope.threadId)) {
        return null;
      }

      const runScope = copyThreadChatRunScope(scope);
      const controller = new AbortController();
      const run: ActiveThreadRun = {
        canApplyResult: () =>
          runsByThreadId.get(runScope.threadId) === run &&
          !controller.signal.aborted,
        controller,
        onUserStop: options.onUserStop,
        scope: runScope,
        signal: controller.signal,
      };
      const nextRuns = new Map(runsByThreadId);
      nextRuns.set(runScope.threadId, run);
      commitRuns(nextRuns);
      return run;
    },
  };

  return store;
}
