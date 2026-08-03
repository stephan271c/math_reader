import type {
  ChatStreamEditRequest,
  ChatStreamRegenerateRequest,
  ChatStreamRequest,
  ChatStreamSubmitRequest,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";

function assertDiscriminatedContract(request: ChatStreamRequest) {
  if (request.command === "regenerate") {
    request satisfies ChatStreamRegenerateRequest;
    const stableTarget: string = request.targetMessageId;
    // @ts-expect-error Regenerate excludes human text.
    void request.text;
    // @ts-expect-error Regenerate excludes workspace replacement.
    void request.workspaceState;
    // @ts-expect-error Regenerate excludes selection replacement.
    void request.selections;
    void stableTarget;
    return;
  }

  const humanText: string = request.text;
  const workspaceState: ChatThreadWorkspaceStateUpdate = request.workspaceState;
  if (request.command === "edit") {
    request satisfies ChatStreamEditRequest;
    const stableTarget: string = request.targetMessageId;
    // @ts-expect-error Edit excludes Submit selections.
    void request.selections;
    void stableTarget;
  } else {
    request satisfies ChatStreamSubmitRequest;
    // @ts-expect-error Submit excludes a mutation target.
    void request.targetMessageId;
  }
  void humanText;
  void workspaceState;
}

const workspaceState: ChatThreadWorkspaceStateUpdate = {
  activeDocumentId: null,
  openDocumentIds: [],
  pageByDocumentId: {},
};

if (false) {
  // @ts-expect-error Regenerate requires one stable target.
  const missingTarget: ChatStreamRequest = {
    command: "regenerate",
  };
  // @ts-expect-error Submit requires bounded human text.
  const missingText: ChatStreamRequest = {
    command: "submit",
    selections: [],
    workspaceState,
  };
  // @ts-expect-error Edit requires a workspace replacement.
  const missingWorkspace: ChatStreamRequest = {
    command: "edit",
    targetMessageId: "human-id",
    text: "Edited question",
  };
  const legacyWrapper: ChatStreamRequest = {
    command: "submit",
    text: "Question",
    selections: [],
    workspaceState,
    // @ts-expect-error Route identity cannot be duplicated in the body.
    id: "thread-id",
  };
  const legacyMessage: ChatStreamRequest = {
    command: "submit",
    text: "Question",
    selections: [],
    workspaceState,
    // @ts-expect-error A submitted UIMessage wrapper is not part of the command.
    message: { id: "human-id", parts: [], role: "user" },
  };

  assertDiscriminatedContract(missingTarget);
  assertDiscriminatedContract(missingText);
  assertDiscriminatedContract(missingWorkspace);
  assertDiscriminatedContract(legacyWrapper);
  assertDiscriminatedContract(legacyMessage);
}

export {};
