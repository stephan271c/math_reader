import {
  createContext,
  useContext,
  ReactNode,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useReducer,
  useRef,
} from "react";

import { listProjectChatThreadsForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { useProject } from "./Project";
import {
  projectTokenOwnsProject,
  projectTokensEqual,
  type ProjectOwnershipToken,
} from "./project-transition";

interface ThreadContextType {
  loadThreads: () => Promise<ChatThread[]>;
  removeThread: (
    threadId: string,
    projectToken?: ProjectOwnershipToken,
  ) => void;
  threads: ChatThread[];
  threadsLoading: boolean;
  upsertThreadAtTop: (
    thread: ChatThread,
    projectToken?: ProjectOwnershipToken,
  ) => void;
}

const ThreadContext = createContext<ThreadContextType | undefined>(undefined);

type ThreadState = {
  activeProjectId: string;
  activeProjectToken: ProjectOwnershipToken | null;
  loading: boolean;
  threads: ChatThread[];
};

type ThreadAction =
  | {
      force?: boolean;
      projectId: string;
      projectToken: ProjectOwnershipToken;
      type: "activeProjectChanged";
    }
  | {
      projectId: string;
      projectToken: ProjectOwnershipToken;
      type: "loadStarted";
    }
  | {
      projectId: string;
      projectToken: ProjectOwnershipToken;
      threads: ChatThread[];
      type: "loaded";
    }
  | {
      projectId: string;
      projectToken: ProjectOwnershipToken;
      type: "loadFailed";
    }
  | {
      projectId: string;
      projectToken: ProjectOwnershipToken;
      thread: ChatThread;
      type: "upsertThreadAtTop";
    }
  | {
      projectId: string;
      projectToken: ProjectOwnershipToken;
      threadId: string;
      type: "removeThread";
    };

function upsertThreadAtTopInList(
  threads: ChatThread[],
  thread: ChatThread,
): ChatThread[] {
  return [thread, ...threads.filter((item) => item.id !== thread.id)];
}

function threadLoadMatches(
  state: ThreadState,
  action: Extract<
    ThreadAction,
    { type: "loadFailed" | "loadStarted" | "loaded" }
  >,
): boolean {
  return (
    projectTokenOwnsProject(action.projectToken, action.projectId) &&
    state.activeProjectId === action.projectId &&
    projectTokensEqual(state.activeProjectToken, action.projectToken)
  );
}

function threadMutationMatches(
  state: ThreadState,
  action: Extract<ThreadAction, { type: "removeThread" | "upsertThreadAtTop" }>,
): boolean {
  return (
    Boolean(action.projectId) &&
    projectTokenOwnsProject(action.projectToken, action.projectId) &&
    state.activeProjectId === action.projectId &&
    projectTokensEqual(state.activeProjectToken, action.projectToken)
  );
}

export function threadReducer(
  state: ThreadState,
  action: ThreadAction,
): ThreadState {
  switch (action.type) {
    case "activeProjectChanged":
      if (!projectTokenOwnsProject(action.projectToken, action.projectId)) {
        return state;
      }
      if (
        state.activeProjectId === action.projectId &&
        projectTokensEqual(state.activeProjectToken, action.projectToken) &&
        !action.force
      ) {
        return state;
      }
      return {
        activeProjectId: action.projectId,
        activeProjectToken: action.projectToken,
        loading: false,
        threads: [],
      };
    case "loadStarted":
      if (!threadLoadMatches(state, action)) {
        return state;
      }
      return { ...state, loading: true };
    case "loaded":
      if (
        !threadLoadMatches(state, action) ||
        (!action.projectId && action.threads.length > 0)
      ) {
        return state;
      }
      return { ...state, loading: false, threads: action.threads };
    case "loadFailed":
      if (!threadLoadMatches(state, action)) {
        return state;
      }
      return { ...state, loading: false };
    case "upsertThreadAtTop":
      if (
        !threadMutationMatches(state, action) ||
        action.thread.project_id !== action.projectId
      ) {
        return state;
      }
      return {
        ...state,
        threads: upsertThreadAtTopInList(state.threads, action.thread),
      };
    case "removeThread":
      if (!threadMutationMatches(state, action)) {
        return state;
      }
      return {
        ...state,
        threads: state.threads.filter(
          (thread) => thread.id !== action.threadId,
        ),
      };
  }
}

export function initialDataMatchesThreadSeed(
  initialData: InitialWorkspaceData | null | undefined,
  apiUrl: string,
  projectId: string,
): initialData is InitialWorkspaceData & { threads: ChatThread[] } {
  return Boolean(
    initialData &&
      initialData.apiUrl === apiUrl &&
      initialData.activeProjectId === projectId &&
      initialData.threads,
  );
}

export function createInitialThreadState({
  apiUrl,
  initialData,
  initialProjectToken,
  projectId,
}: {
  apiUrl: string;
  initialData: InitialWorkspaceData | null | undefined;
  initialProjectToken: ProjectOwnershipToken;
  projectId: string;
}): ThreadState {
  const ownsProject = projectTokenOwnsProject(initialProjectToken, projectId);
  const seededThreads = initialDataMatchesThreadSeed(
    initialData,
    apiUrl,
    projectId,
  )
    ? initialData.threads
    : [];

  return {
    activeProjectId: projectId,
    activeProjectToken: ownsProject ? initialProjectToken : null,
    loading: false,
    threads: ownsProject ? seededThreads : [],
  };
}

export function ThreadProvider({
  children,
  initialData,
}: {
  children: ReactNode;
  initialData?: InitialWorkspaceData | null;
}) {
  const {
    apiUrl,
    getProjectOwnershipToken,
    projectId,
    registerProjectTransitionResetHandler,
  } = useProject();
  const initialProjectToken = getProjectOwnershipToken();
  const initialThreadStateRef = useRef<ThreadState>(
    createInitialThreadState({
      apiUrl,
      initialData,
      initialProjectToken,
      projectId,
    }),
  );
  const skipSeededInitialLoadRef = useRef(
    initialDataMatchesThreadSeed(initialData, apiUrl, projectId),
  );
  const [state, dispatch] = useReducer(
    threadReducer,
    initialThreadStateRef.current,
  );

  useLayoutEffect(() => {
    return registerProjectTransitionResetHandler(
      "threadState",
      (transition) => {
        dispatch({
          type: "activeProjectChanged",
          force: transition.projectSourceChanged,
          projectId: transition.nextProjectId,
          projectToken: transition.projectToken,
        });
      },
    );
  }, [registerProjectTransitionResetHandler]);

  const loadThreads = useCallback(async (): Promise<ChatThread[]> => {
    const targetProjectId = projectId;
    const targetProjectToken = getProjectOwnershipToken();
    dispatch({
      type: "loadStarted",
      projectId: targetProjectId,
      projectToken: targetProjectToken,
    });
    if (!apiUrl || !targetProjectId) {
      dispatch({
        type: "loaded",
        projectId: targetProjectId,
        projectToken: targetProjectToken,
        threads: [],
      });
      return [];
    }
    try {
      const threads = await listProjectChatThreadsForApi(
        apiUrl,
        targetProjectId,
      );
      dispatch({
        type: "loaded",
        projectId: targetProjectId,
        projectToken: targetProjectToken,
        threads,
      });
      return threads;
    } catch (error) {
      dispatch({
        type: "loadFailed",
        projectId: targetProjectId,
        projectToken: targetProjectToken,
      });
      throw error;
    }
  }, [apiUrl, getProjectOwnershipToken, projectId]);

  useEffect(() => {
    if (state.activeProjectId !== projectId) {
      return;
    }
    if (!projectId) {
      return;
    }
    if (
      skipSeededInitialLoadRef.current &&
      initialDataMatchesThreadSeed(initialData, apiUrl, projectId)
    ) {
      skipSeededInitialLoadRef.current = false;
      return;
    }

    loadThreads().catch((error) => {
      logApiError("Failed to load threads", error);
    });
  }, [apiUrl, initialData, loadThreads, projectId, state.activeProjectId]);

  const removeThread = useCallback(
    (threadId: string, projectToken = getProjectOwnershipToken()) => {
      dispatch({
        type: "removeThread",
        projectId: projectToken.projectId,
        projectToken,
        threadId,
      });
    },
    [getProjectOwnershipToken],
  );

  const upsertThreadAtTop = useCallback(
    (thread: ChatThread, projectToken = getProjectOwnershipToken()) => {
      dispatch({
        type: "upsertThreadAtTop",
        projectId: projectToken.projectId,
        projectToken,
        thread,
      });
    },
    [getProjectOwnershipToken],
  );

  const value = useMemo<ThreadContextType>(
    () => ({
      loadThreads,
      removeThread,
      threads: state.threads,
      threadsLoading: state.loading,
      upsertThreadAtTop,
    }),
    [
      loadThreads,
      removeThread,
      state.loading,
      state.threads,
      upsertThreadAtTop,
    ],
  );

  return (
    <ThreadContext.Provider value={value}>{children}</ThreadContext.Provider>
  );
}

export function useThreads() {
  const context = useContext(ThreadContext);
  if (context === undefined) {
    throw new Error("useThreads must be used within a ThreadProvider");
  }
  return context;
}
