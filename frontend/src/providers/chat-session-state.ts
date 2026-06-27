import type { SetStateAction } from "react";

import type { Message } from "@/lib/chat-types";
import { upsertStreamingAssistantMessage } from "@/lib/chat-stream-state";
import {
  projectTokenOwnsProject,
  projectTokensEqual,
  type ProjectOwnershipToken,
} from "./project-transition";

type ChatRunState = "idle" | "creatingThread" | "streaming" | "error";

type PendingProjectToken = ProjectOwnershipToken;

export type ChatSessionState = {
  activeProjectId: string;
  activeProjectToken: PendingProjectToken | null;
  activeThreadId: string | null;
  errorByThread: Record<string, Error | undefined>;
  messagesByThread: Record<string, Message[] | undefined>;
  pendingMessages: Message[];
  pendingProjectId: string | null;
  pendingProjectToken: PendingProjectToken | null;
  pendingRunId: string | null;
  pendingRunState: ChatRunState;
  runIdByThread: Record<string, string | undefined>;
  runStateByThread: Record<string, ChatRunState | undefined>;
};

export type ChatSessionAction =
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      threadId: string | null;
      type: "activeThreadChanged";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      threadId: string;
      error: Error;
      type: "messagesLoadFailed";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      threadId: string;
      messages: Message[];
      type: "messagesLoaded";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      next: SetStateAction<Message[]>;
      type: "runMessagesUpdated";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      next: SetStateAction<Message[]>;
      type: "runMessagesRolledBack";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      assistant: Message;
      type: "streamChunk";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      type: "activeProjectChanged";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      messages: Message[];
      type: "threadCreationStarted";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      type: "threadCreationCancelled";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      messages: Message[];
      type: "threadCreationResolved";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      runState: Exclude<ChatRunState, "idle" | "error">;
      type: "runStarted";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string;
      type: "runStreaming";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string | null;
      error: Error;
      type: "runFailed";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string | null;
      type: "runFinished";
    }
  | {
      projectId: string;
      projectToken: PendingProjectToken;
      runId: string;
      threadId: string | null;
      type: "runStopped";
    };

export const initialChatSessionState: ChatSessionState = {
  activeProjectId: "",
  activeProjectToken: null,
  activeThreadId: null,
  errorByThread: {},
  messagesByThread: {},
  pendingMessages: [],
  pendingProjectId: null,
  pendingProjectToken: null,
  pendingRunId: null,
  pendingRunState: "idle",
  runIdByThread: {},
  runStateByThread: {},
};

function setThreadRunStateForRun(
  state: ChatSessionState,
  runId: string,
  threadId: string,
  runState: ChatRunState,
): ChatSessionState {
  return {
    ...state,
    runIdByThread: {
      ...state.runIdByThread,
      [threadId]:
        runState === "idle" || runState === "error" ? undefined : runId,
    },
    runStateByThread: {
      ...state.runStateByThread,
      [threadId]: runState,
    },
  };
}

function clearPendingThreadCreation(state: ChatSessionState): ChatSessionState {
  return {
    ...state,
    pendingMessages: [],
    pendingProjectId: null,
    pendingProjectToken: null,
    pendingRunId: null,
    pendingRunState: "idle",
  };
}

function projectActionOwnsProject(
  projectId: string,
  projectToken: PendingProjectToken,
  options: { allowEmptyProject?: boolean } = {},
): boolean {
  return (
    (options.allowEmptyProject || Boolean(projectId)) &&
    projectTokenOwnsProject(projectToken, projectId)
  );
}

function activeProjectMatches(
  state: ChatSessionState,
  projectId: string,
  projectToken: PendingProjectToken,
): boolean {
  return (
    projectActionOwnsProject(projectId, projectToken) &&
    state.activeProjectId === projectId &&
    projectTokensEqual(state.activeProjectToken, projectToken)
  );
}

function pendingProjectTokenMatches(
  state: ChatSessionState,
  projectId: string,
  projectToken: PendingProjectToken,
): boolean {
  return (
    projectActionOwnsProject(projectId, projectToken) &&
    state.pendingProjectId === projectId &&
    projectTokensEqual(state.pendingProjectToken, projectToken)
  );
}

function pendingRunMatches(state: ChatSessionState, runId: string): boolean {
  return state.pendingRunId === runId;
}

function threadRunMatches(
  state: ChatSessionState,
  runId: string,
  threadId: string,
): boolean {
  return state.runIdByThread[threadId] === runId;
}

function setMessagesForThreadRun(
  state: ChatSessionState,
  runId: string,
  threadId: string,
  next: SetStateAction<Message[]>,
): ChatSessionState {
  const currentMessages = state.messagesByThread[threadId] ?? [];
  return {
    ...state,
    errorByThread: {
      ...state.errorByThread,
      [threadId]: undefined,
    },
    messagesByThread: {
      ...state.messagesByThread,
      [threadId]: typeof next === "function" ? next(currentMessages) : next,
    },
    runIdByThread: {
      ...state.runIdByThread,
      [threadId]: runId,
    },
  };
}

export function chatSessionReducer(
  state: ChatSessionState,
  action: ChatSessionAction,
): ChatSessionState {
  switch (action.type) {
    case "activeThreadChanged":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      return { ...state, activeThreadId: action.threadId };
    case "messagesLoaded":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      return {
        ...state,
        errorByThread: {
          ...state.errorByThread,
          [action.threadId]: undefined,
        },
        messagesByThread: {
          ...state.messagesByThread,
          [action.threadId]: action.messages,
        },
      };
    case "messagesLoadFailed":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      return {
        ...state,
        errorByThread: {
          ...state.errorByThread,
          [action.threadId]: action.error,
        },
      };
    case "runMessagesUpdated":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      return setMessagesForThreadRun(
        state,
        action.runId,
        action.threadId,
        action.next,
      );
    case "runMessagesRolledBack":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !threadRunMatches(state, action.runId, action.threadId)
      ) {
        return state;
      }
      return setMessagesForThreadRun(
        state,
        action.runId,
        action.threadId,
        action.next,
      );
    case "streamChunk":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !threadRunMatches(state, action.runId, action.threadId)
      ) {
        return state;
      }
      return {
        ...state,
        messagesByThread: {
          ...state.messagesByThread,
          [action.threadId]: upsertStreamingAssistantMessage(
            state.messagesByThread[action.threadId] ?? [],
            action.assistant,
          ),
        },
      };
    case "activeProjectChanged":
      if (
        !projectActionOwnsProject(action.projectId, action.projectToken, {
          allowEmptyProject: true,
        })
      ) {
        return state;
      }
      return {
        ...state,
        activeProjectId: action.projectId,
        activeProjectToken: action.projectToken,
        activeThreadId: null,
        errorByThread: {},
        messagesByThread: {},
        pendingMessages: [],
        pendingProjectId: null,
        pendingProjectToken: null,
        pendingRunId: null,
        pendingRunState: "idle",
        runIdByThread: {},
        runStateByThread: {},
      };
    case "threadCreationStarted":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      return {
        ...state,
        pendingMessages: action.messages,
        pendingProjectId: action.projectId,
        pendingProjectToken: action.projectToken,
        pendingRunId: action.runId,
        pendingRunState: "creatingThread",
      };
    case "threadCreationCancelled":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !pendingRunMatches(state, action.runId) ||
        !pendingProjectTokenMatches(
          state,
          action.projectId,
          action.projectToken,
        )
      ) {
        return state;
      }
      return clearPendingThreadCreation(state);
    case "threadCreationResolved":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !pendingRunMatches(state, action.runId) ||
        !pendingProjectTokenMatches(
          state,
          action.projectId,
          action.projectToken,
        )
      ) {
        return state;
      }
      return {
        ...state,
        messagesByThread: {
          ...state.messagesByThread,
          [action.threadId]: action.messages,
        },
        pendingMessages: [],
        pendingProjectId: null,
        pendingProjectToken: null,
        pendingRunId: null,
        pendingRunState: "idle",
        runIdByThread: {
          ...state.runIdByThread,
          [action.threadId]: action.runId,
        },
        runStateByThread: {
          ...state.runStateByThread,
          [action.threadId]: "creatingThread",
        },
      };
    case "runStarted":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !threadRunMatches(state, action.runId, action.threadId)
      ) {
        return state;
      }
      return {
        ...setThreadRunStateForRun(
          state,
          action.runId,
          action.threadId,
          action.runState,
        ),
        errorByThread: {
          ...state.errorByThread,
          [action.threadId]: undefined,
        },
      };
    case "runStreaming":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken) ||
        !threadRunMatches(state, action.runId, action.threadId)
      ) {
        return state;
      }
      return setThreadRunStateForRun(
        state,
        action.runId,
        action.threadId,
        "streaming",
      );
    case "runFailed":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      if (!action.threadId) {
        if (!pendingRunMatches(state, action.runId)) {
          return state;
        }
        return {
          ...state,
          pendingRunId: null,
          pendingRunState: "error",
        };
      }
      if (!threadRunMatches(state, action.runId, action.threadId)) {
        return state;
      }
      return {
        ...setThreadRunStateForRun(
          state,
          action.runId,
          action.threadId,
          "error",
        ),
        errorByThread: {
          ...state.errorByThread,
          [action.threadId]: action.error,
        },
      };
    case "runFinished":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      if (!action.threadId) {
        if (!pendingRunMatches(state, action.runId)) {
          return state;
        }
        return {
          ...state,
          pendingRunId: null,
          pendingRunState: state.pendingRunState === "error" ? "error" : "idle",
        };
      }
      if (!threadRunMatches(state, action.runId, action.threadId)) {
        return state;
      }
      return {
        ...setThreadRunStateForRun(
          state,
          action.runId,
          action.threadId,
          state.runStateByThread[action.threadId] === "error"
            ? "error"
            : "idle",
        ),
      };
    case "runStopped":
      if (
        !activeProjectMatches(state, action.projectId, action.projectToken)
      ) {
        return state;
      }
      if (!action.threadId) {
        if (!pendingRunMatches(state, action.runId)) {
          return state;
        }
        return {
          ...state,
          pendingRunId: null,
          pendingRunState: "idle",
        };
      }
      if (!threadRunMatches(state, action.runId, action.threadId)) {
        return state;
      }
      return setThreadRunStateForRun(
        state,
        action.runId,
        action.threadId,
        "idle",
      );
  }
}
