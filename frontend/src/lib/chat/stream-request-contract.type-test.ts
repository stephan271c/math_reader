import type {
  ChatStreamRequest,
  ChatThreadWorkspaceStateUpdate,
  PdfChatSubmittedMessageRequest,
} from "@/lib/api-client/types.gen";

function assertDiscriminatedContract(request: ChatStreamRequest) {
  if (request.trigger === "regenerate-message") {
    const stableTarget: string = request.messageId;
    // @ts-expect-error regenerate requests exclude submitted messages.
    void request.message;
    // @ts-expect-error regenerate requests exclude Edit actions.
    void request.action;
    // @ts-expect-error regenerate requests exclude workspace replacement.
    void request.workspaceState;
    // @ts-expect-error regenerate requests exclude selection replacement.
    void request.selections;
    void stableTarget;
    return;
  }

  const submittedMessage: PdfChatSubmittedMessageRequest = request.message;
  const workspaceState: ChatThreadWorkspaceStateUpdate = request.workspaceState;
  // @ts-expect-error submit and Edit requests exclude native regeneration targets.
  void request.messageId;
  void submittedMessage;
  void workspaceState;
}

if (false) {
  // @ts-expect-error regenerate requests require a stable message target.
  const missingTarget: ChatStreamRequest = {
    id: "00000000-0000-0000-0000-000000000001",
    trigger: "regenerate-message",
  };
  assertDiscriminatedContract(missingTarget);

  // @ts-expect-error submit requests require a submitted message.
  const missingMessage: ChatStreamRequest = {
    id: "00000000-0000-0000-0000-000000000001",
    trigger: "submit-message",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
  // @ts-expect-error submit requests require workspace state.
  const missingWorkspace: ChatStreamRequest = {
    id: "00000000-0000-0000-0000-000000000001",
    trigger: "submit-message",
    message: {
      id: "00000000-0000-0000-0000-000000000002",
      parts: [{ text: "Question", type: "text" }],
      role: "user",
    },
  };
  assertDiscriminatedContract(missingMessage);
  assertDiscriminatedContract(missingWorkspace);
}

export {};
