"use client";

import { useAuiState } from "@assistant-ui/react";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";

import { setChatThreadDetailCache } from "@/hooks/use-server-state";
import { useLatestRef } from "@/hooks/use-latest-ref";
import { forkChatThreadAtMessageForApi } from "@/lib/api/chat";
import { upsertProjectThread } from "@/lib/chat/threads/list-cache";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import { ChatComposer } from "@/sections/chat/chat-composer";
import {
  ChatContextDetails,
  ChatContextIndicator,
} from "@/sections/chat/chat-context";
import { useChatContextQuery } from "@/sections/chat/chat-context-query";
import { ChatHeader } from "@/sections/chat/chat-header";
import { MessageList } from "@/sections/chat/messages/message-list";
import {
  ChatAnnotationsProvider,
  PendingChatAnnotationBadge,
} from "@/sections/chat/annotations/chat-annotations";
import { PendingPdfAttachmentBadge } from "@/sections/chat/attachments/pdf-attachments";
import { useCommentEditor } from "@/sections/chat/attachments/comment-editor";
import { useChatDraft } from "@/providers/chat-annotations";
import {
  useWorkspaceCaptureReadiness,
  useWorkspaceCaptureRef,
} from "@/sections/chat/run/chat-surface-context";
import {
  useMathReaderChatRuntime,
  useMathReaderChatThreadPresentation,
  type MathReaderRunContext,
} from "@/sections/chat/runtime/chat-runtime-provider";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useSelection } from "@/providers/selection";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";

const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

export function ChatPanel() {
  const queryClient = useQueryClient();
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { readAgentRuntimeSelection, startNewDraft, submitToLocalThread } =
    useMathReaderChatRuntime();
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);
  const { pendingSelections, capturePendingSelections } = useSelection();
  const { handoffPendingEntries } = usePdfViewerSelection();
  const commentEditor = useCommentEditor();
  const chatDraft = useChatDraft(projectId ?? "", threadId ?? null);
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  const workspaceCaptureReadiness = useWorkspaceCaptureReadiness();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const presentation = useMathReaderChatThreadPresentation(localThreadId);
  const threadIsEmpty = useAuiState((state) => state.thread.isEmpty);
  const [panelView, setPanelView] = useState<"conversation" | "context">(
    "conversation",
  );
  const contextIndicatorRef = useRef<HTMLButtonElement>(null);
  const hasResolvingSelection = pendingSelections.some(
    (entry) => entry.status === "resolving",
  );
  const chatStarted = Boolean(threadId || !threadIsEmpty);
  const assistantRendering = useMemo(() => ({ apiUrl }), [apiUrl]);
  const contextQuery = useChatContextQuery(apiUrl, presentation);
  const selectedModel = presentation.modelSelection.selected;
  const modelLabel = selectedModel
    ? `${selectedModel.providerName} / ${selectedModel.modelName}`
    : "Selected model";
  const panelIdentity = `${localThreadId}:${presentation.canonicalThreadId ?? "draft"}`;

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- local details never follows a different canonical thread.
    setPanelView("conversation");
  }, [panelIdentity]);

  const handleBackToChat = () => {
    setPanelView("conversation");
    globalThis.requestAnimationFrame(() =>
      contextIndicatorRef.current?.focus(),
    );
  };

  const captureRunContext = (
    selections: MathReaderRunContext["selections"],
    expectedScope: VisibleWorkspaceScope,
    acknowledgedWorkspaceState:
      MathReaderRunContext["workspaceState"] | null = null,
  ): MathReaderRunContext | null => {
    if (!expectedScope.projectId) {
      toast.error(MISSING_PROJECT_MESSAGE);
      return null;
    }
    const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
    const workspaceState =
      workspaceCapture &&
      sameVisibleWorkspaceScope(workspaceCapture.scope, expectedScope)
        ? workspaceCapture.payload
        : // A queued navigation can replace A's live capture with B's before
          // A's acknowledged submit resumes. Never attach B's workspace to
          // A: use the snapshot accepted by A's initialization instead. The
          // tradeoff is a normally millisecond-scale window in which a final
          // A-only viewer change is not retained, without adding per-action
          // state or navigation choreography for that rare race.
          acknowledgedWorkspaceState;
    if (!workspaceState) {
      toast.error("The reader workspace is not ready for chat.");
      return null;
    }
    const runtimeSelection = readAgentRuntimeSelection(localThreadId);
    if (runtimeSelection === undefined) {
      toast.error("Choose an available model before sending.", {
        description: "Refresh models or manage provider connections.",
      });
      return null;
    }
    return {
      modelRoute: runtimeSelection.modelRoute,
      ...(runtimeSelection.reasoningEffort
        ? { reasoningEffort: runtimeSelection.reasoningEffort }
        : {}),
      selections,
      workspaceState,
    };
  };
  const captureRunContextRef = useLatestRef(captureRunContext);
  const pendingSelectionsRef = useLatestRef(pendingSelections);
  const workspaceCaptureReadinessRef = useLatestRef(workspaceCaptureReadiness);

  const handleSubmit = (event: { preventDefault: () => void }) => {
    event.preventDefault();
    if (!commentEditor.guardSend()) return;
    if (
      hasResolvingSelection ||
      workspaceCaptureReadinessRef.current !== "ready"
    ) {
      return;
    }
    void (async () => {
      const result = await submitToLocalThread({
        localThreadId,
        onPreparedSubmission: ({ entries, scope, submissionId }) => {
          capturePendingSelections(
            entries.map((entry) => entry.id),
            submissionId,
          );
          handoffPendingEntries(
            {
              ...scope,
              localThreadId,
              submissionId,
            },
            entries,
          );
        },
        readPendingSelections: () => pendingSelectionsRef.current,
      });
      if (result.type === "submitted") {
        // Admission settlement consumes the exact captured entries. Until
        // then their provider and transient PDF highlight owners stay intact.
        return;
      }
      if (result.type === "blocked") {
        if (result.reason === "opening") {
          toast.error("Wait for the selected chat to finish opening.");
        } else if (result.reason === "missing-project") {
          toast.error(MISSING_PROJECT_MESSAGE);
        } else if (result.reason === "model-unavailable") {
          toast.error("Choose an available model before sending.", {
            description: "Refresh models or manage provider connections.",
          });
        } else if (workspaceCaptureReadinessRef.current === "ready") {
          toast.error("The reader workspace is not ready for chat.");
        }
        return;
      }
      if (result.type === "failed") {
        toast.error(
          result.wasDraft
            ? "Unable to start this chat."
            : "Unable to send this message.",
          {
            description:
              result.error instanceof Error
                ? result.error.message
                : "Please try again.",
          },
        );
      }
    })();
  };

  const createEditRunContext = useCallback(
    () =>
      captureRunContextRef.current([], {
        projectId,
        threadId: threadId ?? null,
      }),
    [captureRunContextRef, projectId, threadId],
  );

  const handleFork = useCallback(
    (assistantMessageId: string) => {
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      if (!threadId || !projectId || !workspaceCapture) {
        toast.error("The reader workspace is not ready to fork this chat.");
        return;
      }
      const sourceScope = { projectId, threadId };
      if (!sameVisibleWorkspaceScope(workspaceCapture.scope, sourceScope)) {
        toast.error(
          "The reader workspace changed before the fork was created.",
        );
        return;
      }
      void (async () => {
        let forked;
        try {
          forked = await forkChatThreadAtMessageForApi(
            apiUrl,
            threadId,
            assistantMessageId,
            workspaceCapture.payload,
          );
        } catch (error) {
          toast.error("Unable to fork this conversation.", {
            description:
              error instanceof Error ? error.message : "Please try again.",
          });
          return;
        }

        try {
          setChatThreadDetailCache(queryClient, forked);
          upsertProjectThread(queryClient, { projectId }, forked);
        } catch (error) {
          logApiError("Failed to publish the created chat fork", error);
        }
        try {
          await queryClient.invalidateQueries({
            queryKey: queryKeys.projectThreadsRoot(projectId),
          });
        } catch (error) {
          logApiError("Failed to refresh chats after creating a fork", error);
        }
        try {
          await navigation.selectCreatedChatThread(projectId, forked.id);
        } catch (error) {
          logApiError("Failed to open the created chat fork", error);
        }
      })();
    },
    [apiUrl, captureWorkspaceRef, navigation, projectId, queryClient, threadId],
  );

  const handleNewThread = () => {
    void (async () => {
      try {
        const outcome = await startNewDraft();
        if (outcome === "ready") {
          navigation.startNewChatFromHeader();
        } else if (outcome === "failed") {
          toast.error("Unable to start a new chat.", {
            description: "Please try again.",
          });
        }
      } catch (error) {
        toast.error("Unable to start a new chat.", {
          description:
            error instanceof Error ? error.message : "Please try again.",
        });
      }
    })();
  };

  return (
    <ChatAnnotationsProvider
      projectId={projectId ?? ""}
      threadId={threadId ?? null}
    >
      <div className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-transparent">
        <div
          aria-hidden={panelView === "context"}
          className="flex h-full min-h-0 w-full min-w-0 flex-col"
          hidden={panelView === "context"}
          inert={panelView === "context"}
        >
          <ChatHeader
            newChatDisabled={!projectId}
            onNewThread={handleNewThread}
          />

          <MessageList
            assistantRendering={assistantRendering}
            chatStarted={chatStarted}
            createEditRunContext={createEditRunContext}
            onFork={handleFork}
            projectDocuments={projectDocuments}
            footer={
              <div className="sticky bottom-0 mx-auto flex w-full min-w-0 max-w-3xl flex-col items-center gap-4 pb-4 pt-3">
                <ChatComposer
                  hasAttachments={
                    pendingSelections.length > 0 ||
                    chatDraft.annotations.length > 0
                  }
                  attachments={
                    pendingSelections.length > 0 ||
                    chatDraft.annotations.length > 0 ? (
                      <>
                        {pendingSelections.length > 0 ? (
                          <PendingPdfAttachmentBadge
                            projectDocuments={projectDocuments}
                          />
                        ) : null}
                        <PendingChatAnnotationBadge />
                      </>
                    ) : undefined
                  }
                  contextControl={
                    <ChatContextIndicator
                      ref={contextIndicatorRef}
                      modelLabel={modelLabel}
                      onOpen={() => setPanelView("context")}
                      query={contextQuery}
                      visible={presentation.hasAcceptedHumanMessage}
                    />
                  }
                  isSubmissionBlocked={hasResolvingSelection}
                  workspaceCaptureReadiness={workspaceCaptureReadiness}
                  textareaRef={composerTextareaRef}
                  onBeforeSubmit={handleSubmit}
                />
              </div>
            }
          />
        </div>
        {panelView === "context" ? (
          <ChatContextDetails
            apiUrl={apiUrl}
            modelLabel={modelLabel}
            onBack={handleBackToChat}
            presentation={presentation}
            query={contextQuery}
          />
        ) : null}
      </div>
    </ChatAnnotationsProvider>
  );
}
