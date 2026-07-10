"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";

import {
  sameChatRunScope,
  type ChatRunHandle,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";

export type ProjectScope = {
  apiUrl: string;
  projectId: string;
};

type ActiveThreadRun = ChatRunHandle &
  Readonly<{
    controller: AbortController;
    onUserStop?: () => void;
  }>;

type ChatRunRegistryState = Readonly<{
  runsByThreadId: ReadonlyMap<string, ActiveThreadRun>;
}>;

export type ChatRunRegistry = {
  isThreadRunActive: (threadId: string) => boolean;
  retireRunsForApi: (apiUrl: string) => void;
  retireRunsForProject: (projectScope: ProjectScope) => void;
  retireRunsForThread: (scope: ThreadChatRunScope) => void;
  settleThreadRun: (handle: ChatRunHandle) => boolean;
  stopThreadRun: (threadId: string) => boolean;
  tryStartThreadRun: (
    scope: ThreadChatRunScope,
    options?: StartChatRunOptions,
  ) => ChatRunHandle | null;
};

const INITIAL_STATE: ChatRunRegistryState = {
  runsByThreadId: new Map(),
};

const ChatRunRegistryContext = createContext<ChatRunRegistry | undefined>(
  undefined,
);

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

export function ChatRunRegistryProvider({ children }: { children: ReactNode }) {
  const registry = useChatRunRegistryController();

  return createElement(
    ChatRunRegistryContext.Provider,
    { value: registry },
    children,
  );
}

export function ChatRunBackendTransitionBoundary({
  apiUrl,
  children,
}: {
  apiUrl: string;
  children?: ReactNode;
}) {
  const { retireRunsForApi } = useChatRunRegistry();
  const previousApiUrlRef = useRef(apiUrl);

  useLayoutEffect(() => {
    const previousApiUrl = previousApiUrlRef.current;
    if (previousApiUrl === apiUrl) {
      return;
    }

    previousApiUrlRef.current = apiUrl;
    retireRunsForApi(previousApiUrl);
  }, [apiUrl, retireRunsForApi]);

  return children;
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
  const [, setState] = useState<ChatRunRegistryState>(INITIAL_STATE);
  const stateRef = useRef<ChatRunRegistryState>(INITIAL_STATE);

  const publishRuns = useCallback(
    (runsByThreadId: ReadonlyMap<string, ActiveThreadRun>) => {
      const nextState = { runsByThreadId };
      stateRef.current = nextState;
      setState(nextState);
    },
    [],
  );

  const tryStartThreadRun = useCallback(
    (
      scope: ThreadChatRunScope,
      options: StartChatRunOptions = {},
    ): ChatRunHandle | null => {
      if (stateRef.current.runsByThreadId.has(scope.threadId)) {
        return null;
      }

      const runScope = copyThreadChatRunScope(scope);
      const controller = new AbortController();
      const run: ActiveThreadRun = {
        canApplyResult: () =>
          stateRef.current.runsByThreadId.get(runScope.threadId) === run &&
          !controller.signal.aborted,
        controller,
        onUserStop: options.onUserStop,
        scope: runScope,
        signal: controller.signal,
      };
      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      runsByThreadId.set(runScope.threadId, run);
      publishRuns(runsByThreadId);
      return run;
    },
    [publishRuns],
  );

  const settleThreadRun = useCallback(
    (handle: ChatRunHandle): boolean => {
      const currentRun = stateRef.current.runsByThreadId.get(
        handle.scope.threadId,
      );
      if (currentRun !== handle) {
        return false;
      }

      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      runsByThreadId.delete(handle.scope.threadId);
      publishRuns(runsByThreadId);
      return true;
    },
    [publishRuns],
  );

  const stopThreadRun = useCallback(
    (threadId: string): boolean => {
      const currentRun = stateRef.current.runsByThreadId.get(threadId);
      if (!currentRun) {
        return false;
      }

      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      runsByThreadId.delete(threadId);
      publishRuns(runsByThreadId);
      currentRun.controller.abort();
      currentRun.onUserStop?.();
      return true;
    },
    [publishRuns],
  );

  const retireRunsForThread = useCallback(
    (scope: ThreadChatRunScope): void => {
      const currentRun = stateRef.current.runsByThreadId.get(scope.threadId);
      if (!currentRun || !sameChatRunScope(currentRun.scope, scope)) {
        return;
      }

      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      runsByThreadId.delete(scope.threadId);
      publishRuns(runsByThreadId);
      currentRun.controller.abort();
    },
    [publishRuns],
  );

  const retireRunsForProject = useCallback(
    (projectScope: ProjectScope): void => {
      const retiredRuns: ActiveThreadRun[] = [];
      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      for (const [threadId, run] of stateRef.current.runsByThreadId) {
        if (!scopeMatchesProject(run.scope, projectScope)) {
          continue;
        }
        runsByThreadId.delete(threadId);
        retiredRuns.push(run);
      }
      if (retiredRuns.length === 0) {
        return;
      }

      publishRuns(runsByThreadId);
      retiredRuns.forEach((run) => run.controller.abort());
    },
    [publishRuns],
  );

  const retireRunsForApi = useCallback(
    (apiUrl: string): void => {
      const retiredRuns: ActiveThreadRun[] = [];
      const runsByThreadId = new Map(stateRef.current.runsByThreadId);
      for (const [threadId, run] of stateRef.current.runsByThreadId) {
        if (run.scope.apiUrl !== apiUrl) {
          continue;
        }
        runsByThreadId.delete(threadId);
        retiredRuns.push(run);
      }
      if (retiredRuns.length === 0) {
        return;
      }

      publishRuns(runsByThreadId);
      retiredRuns.forEach((run) => run.controller.abort());
    },
    [publishRuns],
  );

  const isThreadRunActive = useCallback(
    (threadId: string): boolean =>
      stateRef.current.runsByThreadId.has(threadId),
    [],
  );

  return {
    isThreadRunActive,
    retireRunsForApi,
    retireRunsForProject,
    retireRunsForThread,
    settleThreadRun,
    stopThreadRun,
    tryStartThreadRun,
  };
}
