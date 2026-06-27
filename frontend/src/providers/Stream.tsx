import React, {
  createContext,
  useCallback,
  useContext,
  ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryState } from "nuqs";

import { listChatThreadMessagesForApi } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { useProject } from "./Project";
import { useThreads } from "./Thread";
import { usePdfViewerActions } from "./PdfViewer";
import {
  requireSubmitHumanMessage,
  type StateType,
  type SubmitOptions,
  type SubmitPayload,
} from "./stream-contracts";
import {
  commitChatRunControllerThread,
  createChatMutationRunner,
  stopChatRunControllers,
  type ChatRunControllerStore,
} from "./stream-provider-actions";
import {
  chatSessionReducer,
  initialChatSessionState,
  type ChatSessionAction,
} from "./chat-session-state";

export type {
  StateType,
  SubmitOptions,
  SubmitPayload,
} from "./stream-contracts";

export {
  chatSessionReducer,
  initialChatSessionState,
} from "./chat-session-state";

interface StreamContextType {
  messages: Message[];
  values: StateType;
  isLoading: boolean;
  error: Error | null;
  interrupt: undefined;
  submit: (payload: SubmitPayload, options: SubmitOptions) => void;
  rerun: (assistantMessageId: string, context: ChatRunContext) => void;
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
  ) => void;
  stop: () => void;
  getMessagesMetadata: () => undefined;
  setBranch: () => void;
}

const StreamContext = createContext<StreamContextType | undefined>(undefined);

const EMPTY_MESSAGES: Message[] = [];
const getMessagesMetadata = () => undefined;
const setBranch = () => undefined;

export const StreamProvider: React.FC<{ children: ReactNode }> = ({
  children,
}) => {
  const [threadId, setThreadId] = useQueryState("threadId");
  const {
    apiUrl,
    getProjectOwnershipToken,
    isProjectOwnershipTokenCurrent,
    projectId,
    registerProjectTransitionResetHandler,
  } = useProject();
  const { loadThreads, upsertThreadAtTop } = useThreads();
  const { refreshBackendDocumentChatAnchors } = usePdfViewerActions();
  const [session, setSession] = useState(initialChatSessionState);
  const sessionRef = useRef(initialChatSessionState);
  const abortControllersByRunId = useRef<Map<string, AbortController>>(
    new Map(),
  );
  const pendingRunIds = useRef<Set<string>>(new Set());
  const runIdsByThread = useRef<Map<string, string>>(new Map());
  const nextChatRunSequence = useRef(0);
  const skipInitialFetchForThreadId = useRef<string | null>(null);
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const controllerStore = useMemo<ChatRunControllerStore>(
    () => ({
      abortControllersByRunId: abortControllersByRunId.current,
      pendingRunIds: pendingRunIds.current,
      runIdsByThread: runIdsByThread.current,
    }),
    [],
  );

  const messages = useMemo(
    () =>
      threadId
        ? (session.messagesByThread[threadId] ?? EMPTY_MESSAGES)
        : session.pendingProjectId === projectId
          ? session.pendingMessages
          : EMPTY_MESSAGES,
    [
      projectId,
      session.messagesByThread,
      session.pendingMessages,
      session.pendingProjectId,
      threadId,
    ],
  );
  const error = threadId ? (session.errorByThread[threadId] ?? null) : null;
  const runState = threadId
    ? (session.runStateByThread[threadId] ?? "idle")
    : session.pendingProjectId === projectId
      ? session.pendingRunState
      : "idle";
  const isLoading = runState === "creatingThread" || runState === "streaming";

  const createChatRunId = useCallback(() => {
    nextChatRunSequence.current += 1;
    return `chat-run-${nextChatRunSequence.current}`;
  }, []);

  const dispatch = useCallback((action: ChatSessionAction) => {
    const previousSession = sessionRef.current;
    const nextSession = chatSessionReducer(previousSession, action);
    sessionRef.current = nextSession;
    setSession(nextSession);
    return nextSession !== previousSession;
  }, []);

  useEffect(() => {
    const projectOwnershipToken = getProjectOwnershipToken();
    const actionProjectId = projectOwnershipToken.projectId;
    dispatch({
      type: "activeThreadChanged",
      projectId: actionProjectId,
      projectToken: projectOwnershipToken,
      threadId: threadId ?? null,
    });
    if (!threadId) {
      return;
    }
    commitChatRunControllerThread(controllerStore, threadId);
    if (skipInitialFetchForThreadId.current === threadId) {
      skipInitialFetchForThreadId.current = null;
      return;
    }
    let cancelled = false;
    listChatThreadMessagesForApi(apiUrl, threadId)
      .then((items) => {
        if (!cancelled) {
          dispatch({
            type: "messagesLoaded",
            projectId: actionProjectId,
            projectToken: projectOwnershipToken,
            threadId,
            messages: items,
          });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          logApiError("Failed to load chat messages", err);
          dispatch({
            type: "messagesLoadFailed",
            projectId: actionProjectId,
            projectToken: projectOwnershipToken,
            threadId,
            error: err instanceof Error ? err : new Error(String(err)),
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    apiUrl,
    controllerStore,
    dispatch,
    getProjectOwnershipToken,
    projectId,
    threadId,
  ]);

  const stop = useCallback(() => {
    const targetThreadId = threadId ?? null;
    const runId = targetThreadId
      ? session.runIdByThread[targetThreadId]
      : session.pendingRunId;
    if (runId) {
      const projectOwnershipToken = getProjectOwnershipToken();
      dispatch({
        type: "runStopped",
        projectId: projectOwnershipToken.projectId,
        projectToken: projectOwnershipToken,
        runId,
        threadId: targetThreadId,
      });
    }
    stopChatRunControllers(controllerStore, targetThreadId);
  }, [
    controllerStore,
    getProjectOwnershipToken,
    dispatch,
    session.pendingRunId,
    session.runIdByThread,
    threadId,
  ]);

  useLayoutEffect(() => {
    return registerProjectTransitionResetHandler("chatState", (transition) => {
      for (const runId of pendingRunIds.current) {
        const controller = abortControllersByRunId.current.get(runId);
        if (controller) {
          controller.abort();
        }
      }
      pendingRunIds.current.clear();
      for (const controller of abortControllersByRunId.current.values()) {
        controller.abort();
      }
      abortControllersByRunId.current.clear();
      runIdsByThread.current.clear();
      dispatch({
        type: "activeProjectChanged",
        projectId: transition.nextProjectId,
        projectToken: transition.projectToken,
      });
      lastSentPdfContextByThread.current.clear();
    });
  }, [dispatch, registerProjectTransitionResetHandler]);

  const chatMutationRunner = useMemo(
    () =>
      createChatMutationRunner({
        apiUrl,
        controllerStore,
        dispatch,
        isProjectCurrent: isProjectOwnershipTokenCurrent,
        lastSentPdfContextByThread: lastSentPdfContextByThread.current,
        loadThreads,
        markThreadMessagesPreloaded: (activeThreadId) => {
          skipInitialFetchForThreadId.current = activeThreadId;
        },
        refreshBackendDocumentChatAnchors,
        selectThread: setThreadId,
        upsertThreadAtTop,
      }),
    [
      apiUrl,
      controllerStore,
      dispatch,
      isProjectOwnershipTokenCurrent,
      loadThreads,
      refreshBackendDocumentChatAnchors,
      setThreadId,
      upsertThreadAtTop,
    ],
  );

  const submit = useCallback(
    (payload: SubmitPayload, options: SubmitOptions) => {
      const humanMessage = requireSubmitHumanMessage(payload);
      const context = options.context;
      const projectOwnershipToken = getProjectOwnershipToken();
      if (!projectOwnershipToken.projectId) {
        throw new Error("Cannot submit chat run: active project is required.");
      }

      const runId = createChatRunId();
      chatMutationRunner.submit({
        context,
        humanMessage,
        messages,
        optimisticValues: options.optimisticValues,
        projectId: projectOwnershipToken.projectId,
        projectToken: projectOwnershipToken,
        runId,
        threadId: threadId ?? null,
      });
    },
    [
      chatMutationRunner,
      createChatRunId,
      getProjectOwnershipToken,
      messages,
      threadId,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const runId = createChatRunId();
      const projectOwnershipToken = getProjectOwnershipToken();
      chatMutationRunner.rerun({
        assistantMessageId,
        context,
        messages,
        projectId: projectOwnershipToken.projectId,
        projectToken: projectOwnershipToken,
        runId,
        threadId,
      });
    },
    [
      chatMutationRunner,
      createChatRunId,
      getProjectOwnershipToken,
      isLoading,
      messages,
      threadId,
    ],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const trimmedMessage = message.trim();
      if (!trimmedMessage) return;
      const runId = createChatRunId();
      const projectOwnershipToken = getProjectOwnershipToken();
      chatMutationRunner.edit({
        context,
        humanMessageId,
        message: trimmedMessage,
        messages,
        projectId: projectOwnershipToken.projectId,
        projectToken: projectOwnershipToken,
        runId,
        threadId,
      });
    },
    [
      chatMutationRunner,
      createChatRunId,
      getProjectOwnershipToken,
      isLoading,
      messages,
      threadId,
    ],
  );

  const values = useMemo<StateType>(() => ({ messages }), [messages]);

  const value = useMemo<StreamContextType>(
    () => ({
      messages,
      values,
      isLoading,
      error,
      interrupt: undefined,
      submit,
      rerun,
      edit,
      stop,
      getMessagesMetadata,
      setBranch,
    }),
    [messages, values, isLoading, error, submit, rerun, edit, stop],
  );

  return (
    <StreamContext.Provider value={value}>{children}</StreamContext.Provider>
  );
};

export const useStreamContext = (): StreamContextType => {
  const context = useContext(StreamContext);
  if (context === undefined) {
    throw new Error("useStreamContext must be used within a StreamProvider");
  }
  return context;
};

export default StreamContext;
