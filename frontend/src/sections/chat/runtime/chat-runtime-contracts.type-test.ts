import type { PdfChatSubmittedMessageRequest } from "@/lib/api-client/types.gen";
import type { AgentSettingsInput } from "@/lib/chat/scope";
import type { CanonicalThreadId } from "./canonical-thread-id";
import { prepareMathReaderStreamRequest } from "./stream-request";
import type { MathReaderStreamAction } from "./stream-request";
import type { ThreadOwnershipLifecycle } from "./thread-ownership";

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
