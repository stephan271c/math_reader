"use client";

import {
  getExternalStoreMessages,
  useAssistantRuntime,
  useAuiState,
} from "@assistant-ui/react";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsBoolean, useQueryState } from "nuqs";
import { useCallback, useMemo, useRef } from "react";
import { toast } from "sonner";

import { setChatThreadDetailCache } from "@/hooks/use-server-state";
import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  backendSelectionsForChat,
  pendingSelectionDocumentTitle,
} from "@/lib/chat/scope";
import { forkChatThreadAtMessageForApi } from "@/lib/api/chat";
import type { PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import { ChatComposer } from "@/sections/chat/chat-composer";
import { ChatHeader } from "@/sections/chat/chat-header";
import { useStatementCitationTargets } from "@/sections/chat/citations/statement-citation-targets";
import {
  MessageList,
  ScrollToBottom,
} from "@/sections/chat/messages/message-list";
import { PendingSelectionCard } from "@/sections/chat/pending-selection-card";
import { useChatRunContext } from "@/sections/chat/run/chat-run-context";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import {
  useMathReaderChatRuntime,
  type MathReaderRunContext,
} from "@/sections/chat/runtime/chat-runtime-provider";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useSelection } from "@/providers/selection";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";

const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

export function ChatPanel() {
  const queryClient = useQueryClient();
  const runtime = useAssistantRuntime();
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { prepareRun, startNewDraft, workspaceStateForThread } =
    useMathReaderChatRuntime();
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);
  const { pendingSelections } = useSelection();
  const { removePendingEntries } = usePdfViewerSelection();
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  const { settingsPayload } = useChatRunContext();
  const settingsPayloadRef = useLatestRef(settingsPayload);
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const remoteThreadId = useAuiState((state) => state.threadListItem.remoteId);
  const threadMessages = useAuiState((state) => state.thread.messages);
  const runtimeMessages = useMemo(
    () =>
      threadMessages.flatMap((message) =>
        getExternalStoreMessages<PdfChatMessage>(message),
      ),
    [threadMessages],
  );
  const { hydrateStatementCitationTarget, statementCitationTargetsByDocument } =
    useStatementCitationTargets({ apiUrl, messages: runtimeMessages });
  const hasResolvingSelection = pendingSelections.some(
    (entry) => entry.status === "resolving",
  );
  const chatStarted = Boolean(threadId || runtimeMessages.length);

  const captureRunContext = useCallback(
    (
      selections: MathReaderRunContext["selections"],
      expectedScope: VisibleWorkspaceScope,
      acknowledgedWorkspaceState:
        | MathReaderRunContext["workspaceState"]
        | null = null,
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
      return {
        selections,
        settings: settingsPayloadRef.current,
        workspaceState,
      };
    },
    [captureWorkspaceRef, settingsPayloadRef],
  );
  const captureRunContextRef = useLatestRef(captureRunContext);
  const pendingSelectionsRef = useLatestRef(pendingSelections);

  const handleSubmit = useCallback(
    (event: { preventDefault: () => void }) => {
      event.preventDefault();
      void (async () => {
        const initialThread = runtime.threads.getById(localThreadId);
        const initialComposer = initialThread.composer;
        const initialState = initialComposer.getState();
        const initialPending = pendingSelectionsRef.current;
        if (
          initialThread.getState().isRunning ||
          !initialState.canSend ||
          initialPending.some((entry) => entry.status === "resolving")
        ) {
          return;
        }
        const title = initialState.text.trim();
        if (!title) return;
        const actionScope = {
          apiUrl,
          projectId,
          threadId: threadId ?? null,
        } satisfies VisibleWorkspaceScope;
        if (!prepareRun(localThreadId, remoteThreadId, title)) {
          toast.error("Wait for the selected chat to finish opening.");
          return;
        }
        try {
          if (!remoteThreadId) {
            await runtime.threads.getItemById(localThreadId).initialize();
          }

          const submittingThread = runtime.threads.getById(localThreadId);
          const submittingComposer = submittingThread.composer;
          const composerState = submittingComposer.getState();
          const submittedText = composerState.text.trim();
          const pending = pendingSelectionsRef.current;
          if (
            submittingThread.getState().isRunning ||
            !composerState.canSend ||
            pending.some((entry) => entry.status === "resolving") ||
            !submittedText
          ) {
            return;
          }
          const context = captureRunContextRef.current(
            backendSelectionsForChat(pending.map((entry) => entry.selection)),
            actionScope,
            workspaceStateForThread(localThreadId),
          );
          if (!context) return;

          submittingThread.append({
            role: "user",
            content: [{ type: "text", text: submittedText }],
            runConfig: { custom: { mathReader: context } },
          });
          submittingComposer.setText("");
          removePendingEntries(pending.map(({ id }) => ({ id })));
        } catch (error) {
          toast.error(
            remoteThreadId
              ? "Unable to send this message."
              : "Unable to start this chat.",
            {
              description:
                error instanceof Error ? error.message : "Please try again.",
            },
          );
        }
      })();
    },
    [
      captureRunContextRef,
      apiUrl,
      localThreadId,
      pendingSelectionsRef,
      prepareRun,
      projectId,
      remoteThreadId,
      removePendingEntries,
      runtime,
      threadId,
      workspaceStateForThread,
    ],
  );

  const createEditRunContext = useCallback(
    () =>
      captureRunContextRef.current([], {
        apiUrl,
        projectId,
        threadId: threadId ?? null,
      }),
    [apiUrl, captureRunContextRef, projectId, threadId],
  );

  const handleFork = useCallback(
    (assistantMessageId: string) => {
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      if (!threadId || !projectId || !workspaceCapture) {
        toast.error("The reader workspace is not ready to fork this chat.");
        return;
      }
      const sourceScope = { apiUrl, projectId, threadId };
      if (!sameVisibleWorkspaceScope(workspaceCapture.scope, sourceScope)) {
        toast.error(
          "The reader workspace changed before the fork was created.",
        );
        return;
      }
      void (async () => {
        try {
          const forked = await forkChatThreadAtMessageForApi(
            apiUrl,
            threadId,
            assistantMessageId,
            workspaceCapture.payload,
          );
          setChatThreadDetailCache(queryClient, apiUrl, forked);
          await queryClient.invalidateQueries({
            queryKey: queryKeys.projectThreadsRoot(apiUrl, projectId),
          });
          await navigation.selectCreatedChatThread(projectId, forked.id);
        } catch (error) {
          toast.error("Unable to fork this conversation.", {
            description:
              error instanceof Error ? error.message : "Please try again.",
          });
        }
      })();
    },
    [apiUrl, captureWorkspaceRef, navigation, projectId, queryClient, threadId],
  );

  const handleNewThread = useCallback(() => {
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
  }, [navigation, startNewDraft]);

  return (
    <div className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-transparent">
      <ChatHeader onNewThread={handleNewThread} />

      <MessageList
        assistantRendering={{
          hideToolCalls: hideToolCalls ?? false,
          hydrateCitationTarget: hydrateStatementCitationTarget,
          showReasoning: showReasoning ?? false,
          statementCitationTargetsByDocument,
        }}
        chatStarted={chatStarted}
        createEditRunContext={createEditRunContext}
        onFork={handleFork}
        projectDocuments={projectDocuments}
        footer={
          <div className="sticky bottom-0 mx-auto flex w-full min-w-0 max-w-3xl flex-col items-center gap-4 bg-white/96 pb-4 pt-3 backdrop-blur">
            {!chatStarted ? (
              <div className="flex w-full min-w-0 max-w-full items-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                Ask questions about the open PDFs. Active viewer tabs define the
                document scope for this thread.
              </div>
            ) : null}

            {pendingSelections.length > 0 ? (
              <div className="max-h-64 w-full space-y-2 overflow-y-auto pr-1">
                {pendingSelections.map((entry) => (
                  <PendingSelectionCard
                    key={entry.id}
                    entry={entry}
                    title={pendingSelectionDocumentTitle(
                      entry.selection,
                      projectDocuments,
                    )}
                    onClear={() => removePendingEntries([entry])}
                  />
                ))}
              </div>
            ) : null}

            <ScrollToBottom className="absolute bottom-full mb-4 animate-in fade-in-0 zoom-in-95" />

            <ChatComposer
              hideToolCalls={hideToolCalls ?? false}
              isSubmissionBlocked={hasResolvingSelection}
              showReasoning={showReasoning ?? false}
              textareaRef={composerTextareaRef}
              onBeforeSubmit={handleSubmit}
              onHideToolCallsChange={setHideToolCalls}
              onShowReasoningChange={setShowReasoning}
            />
          </div>
        }
      />
    </div>
  );
}
