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
import { MessageList, ScrollToBottom } from "@/sections/chat/message-list";
import { PendingSelectionCard } from "@/sections/chat/pending-selection-card";
import { latestRenderableMessageId } from "@/sections/chat/renderable-message-id";
import { useChatRunContext } from "@/sections/chat/hooks/use-chat-run-context";
import { useStatementCitationTargets } from "@/sections/chat/hooks/use-statement-citation-targets";
import {
  backendSelectionForChat,
  buildHumanMessage,
  highlightTargetForPendingSelection,
  pendingSelectionDocumentTitle,
} from "@/lib/chat-scope";
import { hasAssistantTextOutput } from "@/sections/chat/transforms/chat-message-transforms";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useActiveProject } from "@/hooks/use-active-project";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useChatThread, useProjectDocuments } from "@/hooks/use-server-state";
import { useLatestRef } from "@/hooks/use-latest-ref";
import { useSelection } from "@/providers/selection";
import { useChatActions } from "@/sections/chat/hooks/use-chat-actions";
import type { StartNewChatOptions } from "@/sections/chat/hooks/use-chat-actions";
import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import { useThreadWorkspaceHandoff } from "@/sections/pdf-viewer/workspace/thread-workspace-handoff";

const STREAM_STALL_MS = 500;
const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

interface ChatPanelProps {
  captureWorkspaceState?: () => ChatThreadWorkspaceStateUpdateForApi | null;
  onStartNewChatCommandChange: (
    command: ((options?: StartNewChatOptions) => void) | null,
  ) => void;
}

export function ChatPanel({
  captureWorkspaceState,
  onStartNewChatCommandChange,
}: ChatPanelProps) {
  const { setThreadId, threadId } = useWorkspaceRouteState();
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [input, setInput] = useState("");
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);

  const { activeProjectId, apiUrl } = useActiveProject();
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const projectId = selectedThreadQuery.data?.project_id ?? activeProjectId;
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const { clearPendingSelection, pendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerHighlights();
  const { recordThreadWorkspaceHandoff } = useThreadWorkspaceHandoff();
  const chatActions = useChatActions({
    apiUrl,
    captureWorkspaceState,
    onRestoreSubmittedText: setInput,
    recordThreadWorkspaceHandoff,
    projectId,
    setThreadId,
    threadId: threadId ?? null,
  });
  const messages = chatActions.messages;
  const isLoading = chatActions.isLoading;
  const startNewChatRef = useLatestRef(chatActions.startNewChat);
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => {
      composerTextareaRef.current?.focus();
    });
  }, []);
  const startNewChatCommand = useCallback(
    (options?: StartNewChatOptions) => {
      startNewChatRef.current(options);
      setInput("");
      focusComposer();
    },
    [focusComposer, startNewChatRef],
  );
  const handleHeaderNewThread = useCallback(() => {
    startNewChatCommand();
  }, [startNewChatCommand]);
  const lastError = useRef<string | undefined>(undefined);

  useEffect(() => {
    onStartNewChatCommandChange(startNewChatCommand);
    return () => onStartNewChatCommandChange(null);
  }, [onStartNewChatCommandChange, startNewChatCommand]);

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
  const latestAssistantMessageId = latestRenderableMessageId(
    messages,
    "assistant",
  );
  const latestHumanMessageId = latestRenderableMessageId(messages, "user");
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

      if (!input.trim() || isLoading) {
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

      chatActions.submit(newHumanMessage, context);

      setInput("");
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
      isLoading,
      pendingSelection,
      projectId,
      chatActions.submit,
    ],
  );

  const handleRegenerate = useCallback(() => {
    if (!latestAssistantMessageId || isLoading) return;
    chatActions.rerun(latestAssistantMessageId, buildCurrentRunContext());
  }, [
    buildCurrentRunContext,
    isLoading,
    latestAssistantMessageId,
    chatActions.rerun,
  ]);

  const handleSubmitEdit = useCallback(
    (messageId: string, content: string) => {
      if (isLoading) return;
      chatActions.edit(messageId, content, buildCurrentRunContext());
    },
    [buildCurrentRunContext, chatActions.edit, isLoading],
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
              hideToolCalls={hideToolCalls ?? false}
              input={input}
              isLoading={isLoading}
              showReasoning={showReasoning ?? false}
              textareaRef={composerTextareaRef}
              onCancel={() => chatActions.stop()}
              onHideToolCallsChange={handleHideToolCallsChange}
              onInputChange={setInput}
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
        messages={messages}
        projectDocuments={projectDocuments}
        showLoadingAssistantMessage={showLoadingAssistantMessage}
        showReasoning={showReasoning ?? false}
        statementCitationTargetsByDocument={statementCitationTargetsByDocument}
        onRegenerate={handleRegenerate}
        onSubmitEdit={handleSubmitEdit}
      />
    </div>
  );
}
