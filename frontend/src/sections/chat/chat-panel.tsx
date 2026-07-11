"use client";

import {
  type FormEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { v4 as uuidv4 } from "uuid";
import { parseAsBoolean, useQueryState } from "nuqs";
import { toast } from "sonner";

import { ChatComposer } from "@/sections/chat/chat-composer";
import { ChatHeader } from "@/sections/chat/chat-header";
import { showStreamErrorToastOnce } from "@/sections/chat/chat-panel-error-toast";
import {
  MessageList,
  ScrollToBottom,
} from "@/sections/chat/messages/message-list";
import { PendingSelectionCard } from "@/sections/chat/pending-selection-card";
import { latestRenderableMessageId } from "@/sections/chat/messages/renderable-message-id";
import { useChatRunContext } from "@/sections/chat/run/chat-run-context";
import { useStatementCitationTargets } from "@/sections/chat/citations/statement-citation-targets";
import {
  backendSelectionForChat,
  buildHumanMessage,
  highlightTargetForPendingSelection,
  pendingSelectionDocumentTitle,
} from "@/lib/chat-scope";
import { hasAssistantTextOutput } from "@/sections/chat/messages/chat-message-transforms";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useSelection } from "@/providers/selection";
import { useChatActions } from "@/sections/chat/run/use-chat-actions";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

const STREAM_STALL_MS = 500;
const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

export function ChatPanel() {
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const { startNewChatFromHeader } = useWorkspaceNavigation();
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);

  const { clearPendingSelection, pendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerHighlights();
  const chatActions = useChatActions({
    apiUrl,
    projectId,
    threadId: threadId ?? null,
  });
  const input = chatActions.draft;
  const messages = chatActions.messages;
  const editChat = chatActions.edit;
  const forkChat = chatActions.fork;
  const isBusy = chatActions.isBusy;
  const isLoading = chatActions.isLoading;
  const rerunChat = chatActions.rerun;
  const submitChat = chatActions.submit;
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => {
      composerTextareaRef.current?.focus();
    });
  }, []);
  const handleInputChange = chatActions.updateDraft;
  const handleHeaderNewThread = useCallback(() => {
    startNewChatFromHeader();
  }, [startNewChatFromHeader]);
  const lastError = useRef<string | undefined>(undefined);

  useEffect(() => {
    if (chatActions.focusRequest) {
      focusComposer();
    }
  }, [chatActions.focusRequest, focusComposer]);

  const { buildCurrentRunContext, buildRunContextForSelection } =
    useChatRunContext({ projectId });
  const { hydrateStatementCitationTarget, statementCitationTargetsByDocument } =
    useStatementCitationTargets({ apiUrl, messages });

  const pendingSelectionTitle = pendingSelection
    ? pendingSelectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  useEffect(() => {
    showStreamErrorToastOnce(chatActions.error, lastError);
  }, [chatActions.error]);

  useEffect(() => {
    setShowStalledStreamIndicator(false);

    if (!isLoading) {
      return;
    }

    const timeout = window.setTimeout(() => {
      setShowStalledStreamIndicator(true);
    }, STREAM_STALL_MS);

    return () => window.clearTimeout(timeout);
  }, [isLoading, messages]);

  const chatStarted = !!threadId || !!messages.length;
  const latestRenderableMessage = threadId
    ? [...messages]
        .reverse()
        .find(
          (message) => message.role === "assistant" || message.role === "user",
        )
    : undefined;
  const latestAssistantMessageId =
    latestRenderableMessage?.role === "assistant"
      ? latestRenderableMessageId(messages, "assistant")
      : undefined;
  const latestHumanMessageId = threadId
    ? latestRenderableMessageId(messages, "user")
    : undefined;
  const retryableHumanMessageId =
    latestRenderableMessage?.role === "user" ? latestHumanMessageId : undefined;
  const latestHumanIndex = latestHumanMessageId
    ? messages.findIndex((message) => message.id === latestHumanMessageId)
    : -1;
  const assistantTextAfterLatestHuman =
    latestHumanIndex >= 0
      ? hasAssistantTextOutput(messages.slice(latestHumanIndex + 1))
      : false;
  const showLoadingAssistantMessage =
    isLoading && (!assistantTextAfterLatestHuman || showStalledStreamIndicator);

  const handleSubmit = useCallback(
    (event: FormEvent) => {
      event.preventDefault();

      if (!input.trim() || isBusy) {
        return;
      }

      if (!projectId) {
        toast.error(MISSING_PROJECT_MESSAGE);
        return;
      }

      const humanMessageId = uuidv4();
      const newHumanMessage = buildHumanMessage(
        humanMessageId,
        input,
        backendSelectionForChat(pendingSelection),
      );
      const context = buildRunContextForSelection(pendingSelection);

      if (!submitChat(newHumanMessage, context)) {
        return;
      }

      if (pendingSelection) {
        clearDocumentHighlights(
          highlightTargetForPendingSelection(pendingSelection),
        );
      }
      clearPendingSelection();
    },
    [
      buildRunContextForSelection,
      clearPendingSelection,
      clearDocumentHighlights,
      input,
      isBusy,
      pendingSelection,
      projectId,
      submitChat,
    ],
  );

  const handleRegenerate = useCallback(() => {
    if (!threadId || !latestAssistantMessageId || isBusy) return;
    rerunChat(latestAssistantMessageId, buildCurrentRunContext());
  }, [
    buildCurrentRunContext,
    isBusy,
    latestAssistantMessageId,
    rerunChat,
    threadId,
  ]);

  const handleFork = useCallback(
    (assistantMessageId: string) => {
      if (!threadId || isBusy) return;
      forkChat(assistantMessageId);
    },
    [forkChat, isBusy, threadId],
  );

  const handleSubmitEdit = useCallback(
    (messageId: string, content: string) => {
      if (!threadId || isBusy) return;
      editChat(messageId, content, buildCurrentRunContext(), {
        selectionMutation: { kind: "preserve" },
      });
    },
    [buildCurrentRunContext, editChat, isBusy, threadId],
  );

  const handleRetryHuman = useCallback(
    (messageId: string, content: string) => {
      if (!threadId || isBusy) return;
      editChat(messageId, content, buildCurrentRunContext(), {
        selectionMutation: { kind: "preserve" },
      });
    },
    [buildCurrentRunContext, editChat, isBusy, threadId],
  );

  const handleHideToolCallsChange = useCallback(
    (nextHideToolCalls: boolean) => {
      if (nextHideToolCalls === (hideToolCalls ?? false)) return;
      setHideToolCalls(nextHideToolCalls);
    },
    [hideToolCalls, setHideToolCalls],
  );

  const handleShowReasoningChange = useCallback(
    (nextShowReasoning: boolean) => {
      if (nextShowReasoning === (showReasoning ?? false)) return;
      setShowReasoning(nextShowReasoning);
    },
    [showReasoning, setShowReasoning],
  );

  return (
    <div className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden bg-transparent">
      <ChatHeader onNewThread={handleHeaderNewThread} />

      <MessageList
        chatStarted={chatStarted}
        footer={
          <div className="sticky bottom-0 flex w-full min-w-0 flex-col items-center gap-4 bg-white/96 pb-4 pt-3 backdrop-blur">
            {!chatStarted && (
              <div className="flex w-full min-w-0 max-w-full items-center gap-3 rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-600">
                Ask questions about the open PDFs. Active viewer tabs define the
                document scope for this thread.
              </div>
            )}

            {pendingSelection && pendingSelectionTitle && (
              <PendingSelectionCard
                pendingSelection={pendingSelection}
                title={pendingSelectionTitle}
                onClear={() => {
                  clearDocumentHighlights(
                    highlightTargetForPendingSelection(pendingSelection),
                  );
                  clearPendingSelection();
                }}
              />
            )}

            <ScrollToBottom className="absolute bottom-full mb-4 animate-in fade-in-0 zoom-in-95" />

            <ChatComposer
              canStop={chatActions.canStop}
              hideToolCalls={hideToolCalls ?? false}
              input={input}
              isBusy={isBusy}
              showReasoning={showReasoning ?? false}
              textareaRef={composerTextareaRef}
              onCancel={() => chatActions.stop()}
              onHideToolCallsChange={handleHideToolCallsChange}
              onInputChange={handleInputChange}
              onShowReasoningChange={handleShowReasoningChange}
              onSubmit={handleSubmit}
            />
          </div>
        }
        hideToolCalls={hideToolCalls ?? false}
        hydrateCitationTarget={hydrateStatementCitationTarget}
        isLoading={isLoading}
        latestAssistantMessageId={latestAssistantMessageId}
        latestHumanMessageId={latestHumanMessageId}
        retryableHumanMessageId={retryableHumanMessageId}
        messages={messages}
        projectDocuments={projectDocuments}
        showLoadingAssistantMessage={showLoadingAssistantMessage}
        showReasoning={showReasoning ?? false}
        statementCitationTargetsByDocument={statementCitationTargetsByDocument}
        onRegenerate={handleRegenerate}
        onFork={handleFork}
        onRetryHuman={handleRetryHuman}
        onSubmitEdit={handleSubmitEdit}
      />
    </div>
  );
}
