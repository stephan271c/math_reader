import type { PdfChatSubmittedMessageRequest } from "@/lib/api-client/types.gen";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { getChatThreadForApi } from "@/lib/api/chat";
import { queryKeys } from "@/lib/query-keys";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import type { QueryClient } from "@tanstack/react-query";
import { prepareMathReaderStreamRequest } from "./stream-request";
import type {
  AgentSettingsInput,
  MathReaderStreamAction,
} from "./stream-request";
import {
  beginThreadInitialization,
  claimThreadOwnership,
  type ThreadOwnershipLifecycle,
} from "./thread-ownership";
import { SessionChatRuntimeCleanupIndex } from "./session-chat-runtime";

declare const queryClient: QueryClient;

const message: PdfChatSubmittedMessageRequest = {
  id: "message-id",
  parts: [{ text: "Question", type: "text" }],
  role: "user",
};
const settings: AgentSettingsInput = {};
const workspaceState = {
  activeDocumentId: null,
  openDocumentIds: [],
  pageByDocumentId: {},
};

function assertLifecycleNarrowing(lifecycle: ThreadOwnershipLifecycle) {
  if (lifecycle.state === "initializing") {
    lifecycle.candidateRemoteId satisfies CanonicalThreadId;
    // @ts-expect-error Initializing state has no ready canonical identity.
    void lifecycle.canonicalThreadId;
  }
  if (lifecycle.state === "ready") {
    lifecycle.canonicalThreadId satisfies CanonicalThreadId;
    // @ts-expect-error Ready state has no active initialization candidate.
    void lifecycle.candidateRemoteId;
  }
}

if (false) {
  const admittedThreadId = canonicalThreadId("canonical-thread-id");
  const owner = { apiUrl: "http://api.test", projectId: "project-id" };
  const draft = claimThreadOwnership("__LOCALID_0", owner, null);
  const initializing = beginThreadInitialization(
    draft,
    admittedThreadId,
    { generation: 1, visibleThreadId: null },
    "Title",
  );
  const cancellation = new SessionChatRuntimeCleanupIndex();

  void getChatThreadForApi(owner.apiUrl, admittedThreadId);
  void queryKeys.chatThread(owner.apiUrl, admittedThreadId);
  removeDeletedThreadFromCache(queryClient, {
    ...owner,
    threadId: admittedThreadId,
  });
  cancellation.detachThreadReader({ ...owner, threadId: admittedThreadId });
  prepareMathReaderStreamRequest({
    action: {
      kind: "submit",
      message,
      selections: [],
      settings,
      workspaceState,
    },
    apiUrl: owner.apiUrl,
    canonicalThreadId: admittedThreadId,
  });
  initializing.lifecycle satisfies ThreadOwnershipLifecycle;

  beginThreadInitialization(
    draft,
    admittedThreadId,
    {
      // @ts-expect-error Navigation intent cannot duplicate owner API identity.
      apiUrl: owner.apiUrl,
      generation: 1,
      visibleThreadId: null,
    },
    "Title",
  );

  // @ts-expect-error Canonical thread API rejects an ordinary/local string.
  void getChatThreadForApi(owner.apiUrl, "__LOCALID_0");
  // @ts-expect-error Canonical query keys reject an ordinary/local string.
  void queryKeys.threadMessages(owner.apiUrl, "__LOCALID_0");
  removeDeletedThreadFromCache(queryClient, {
    ...owner,
    // @ts-expect-error Canonical cache operations reject ordinary/local strings.
    threadId: "__LOCALID_0",
  });
  // @ts-expect-error Canonical cancellation rejects an ordinary/local string.
  cancellation.detachThreadReader({ ...owner, threadId: "__LOCALID_0" });

  // @ts-expect-error Submit requires a captured workspace context.
  const submitWithoutWorkspace: MathReaderStreamAction = {
    kind: "submit",
    message,
    selections: [],
    settings,
  };
  // @ts-expect-error Edit requires a captured workspace context.
  const editWithoutWorkspace: MathReaderStreamAction = {
    kind: "edit",
    message,
    settings,
    targetMessageId: "source-user-id",
  };
  const regenerateWithSelections: MathReaderStreamAction = {
    kind: "regenerate",
    settings,
    targetMessageId: "assistant-id",
    // @ts-expect-error Regenerate cannot carry Submit selections.
    selections: [],
  };
  const regenerateWithEditTarget: MathReaderStreamAction = {
    kind: "regenerate",
    settings,
    targetMessageId: "assistant-id",
    // @ts-expect-error Regenerate cannot carry Edit metadata.
    editTargetMessageId: "user-id",
  };

  prepareMathReaderStreamRequest({
    action: {
      kind: "submit",
      message,
      selections: [],
      settings,
      workspaceState,
    },
    apiUrl: "http://api.test",
    // @ts-expect-error Canonical-only operations reject ordinary/local strings.
    canonicalThreadId: "__LOCALID_0",
  });

  void submitWithoutWorkspace;
  void editWithoutWorkspace;
  void regenerateWithSelections;
  void regenerateWithEditTarget;
}

void assertLifecycleNarrowing;

export {};
