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
import { useLatestRef } from "@/hooks/use-latest-ref";
import { useSelection } from "@/providers/selection";
import { useChatActions } from "@/sections/chat/run/use-chat-actions";
import type { FirstThreadWorkspaceHandoff } from "@/lib/thread-workspace-state";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceChatBridge } from "@/sections/workspace/workspace-chat-bridge";

const STREAM_STALL_MS = 500;
const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

interface ChatPanelProps {
  captureWorkspaceHandoff?: () => FirstThreadWorkspaceHandoff | null;
}

export function ChatPanel({
  captureWorkspaceHandoff,
}: ChatPanelProps) {
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const {
    clearThreadForCurrentProject,
    selectProjectThread,
    startNewChatFromHeader,
  } = useWorkspaceNavigation();
  const { registerNoThreadDraftCommands } = useWorkspaceChatBridge();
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

  const { clearPendingSelection, pendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerHighlights();
  const requestThreadNavigation = useCallback(
    (nextThreadId: string | null) => {
      if (nextThreadId) {
        selectProjectThread(projectId, nextThreadId);
      } else {
        void clearThreadForCurrentProject();
      }
    },
    [clearThreadForCurrentProject, projectId, selectProjectThread],
  );
  const chatActions = useChatActions({
    apiUrl,
    captureWorkspaceHandoff,
    onRestoreSubmittedText: setInput,
    projectId,
    requestThreadNavigation,
    threadId: threadId ?? null,
  });
  const messages = chatActions.messages;
  const isLoading = chatActions.isLoading;
  const resetNoThreadDraftRef = useLatestRef(chatActions.resetNoThreadDraft);
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => {
      composerTextareaRef.current?.focus();
    });
  }, []);
  const resetNoThreadDraftCommand = useCallback(() => {
    resetNoThreadDraftRef.current();
    setInput("");
    focusComposer();
  }, [focusComposer, resetNoThreadDraftRef]);
  const handleHeaderNewThread = useCallback(() => {
    startNewChatFromHeader();
  }, [startNewChatFromHeader]);
  const lastError = useRef<string | undefined>(undefined);

  useEffect(() => {
    registerNoThreadDraftCommands({
      resetNoThreadDraftForNewChat: resetNoThreadDraftCommand,
      resetNoThreadDraftForNewThread: resetNoThreadDraftCommand,
    });
    return () => registerNoThreadDraftCommands(null);
  }, [registerNoThreadDraftCommands, resetNoThreadDraftCommand]);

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
