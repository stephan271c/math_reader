"use client";

import {
  getExternalStoreMessages,
  useAssistantRuntime,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsBoolean, useQueryState } from "nuqs";
import { useCallback, useMemo, useRef, type FormEvent } from "react";
import { toast } from "sonner";

import { setChatThreadDetailCache } from "@/hooks/use-server-state";
import {
  backendSelectionsForChat,
  pendingSelectionDocumentTitle,
} from "@/lib/chat/scope";
import { forkChatThreadAtMessageForApi } from "@/lib/api/chat";
import type { PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { sameVisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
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
  const aui = useAui();
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const navigation = useWorkspaceNavigation();
  const { prepareRun } = useMathReaderChatRuntime();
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
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const remoteThreadId = useAuiState((state) => state.threadListItem.remoteId);
  const composerText = useAuiState((state) => state.composer.text);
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
    ): MathReaderRunContext | null => {
      if (!projectId) {
        toast.error(MISSING_PROJECT_MESSAGE);
        return null;
      }
      const workspaceCapture = captureWorkspaceRef.current?.() ?? null;
      const expectedScope = { apiUrl, projectId, threadId: threadId ?? null };
      if (
        !workspaceCapture ||
        !sameVisibleWorkspaceScope(workspaceCapture.scope, expectedScope)
      ) {
        toast.error("The reader workspace is not ready for chat.");
        return null;
      }
      return {
        selections,
        settings: settingsPayload,
        workspaceState: workspaceCapture.payload,
      };
    },
    [apiUrl, captureWorkspaceRef, projectId, settingsPayload, threadId],
  );

  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      if (hasResolvingSelection) {
        event.preventDefault();
        return;
      }
      const submittedText = composerText.trim();
      const selections = backendSelectionsForChat(
        pendingSelections.map((entry) => entry.selection),
      );
      const context = captureRunContext(selections);
      if (!submittedText || !context) {
        event.preventDefault();
        return;
      }
      aui
        .thread()
        .composer()
        .setRunConfig({
          custom: { mathReader: context },
        });
      prepareRun(localThreadId, remoteThreadId, submittedText, context);
      removePendingEntries(pendingSelections.map(({ id }) => ({ id })));
    },
    [
      aui,
      captureRunContext,
      composerText,
      hasResolvingSelection,
      localThreadId,
      pendingSelections,
      prepareRun,
      remoteThreadId,
      removePendingEntries,
    ],
  );

  const createEditRunContext = useCallback(
    (message: PdfChatMessage) => {
      const context = captureRunContext(message.metadata?.selections ?? []);
      if (context) {
        prepareRun(
          localThreadId,
          remoteThreadId,
          message.parts
            .filter((part) => part.type === "text")
            .map((part) => part.text)
            .join(" "),
          context,
        );
      }
      return context;
    },
    [captureRunContext, localThreadId, prepareRun, remoteThreadId],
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
    void runtime.threads.switchToNewThread();
    navigation.startNewChatFromHeader();
  }, [navigation, runtime]);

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
