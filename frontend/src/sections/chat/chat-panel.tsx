"use client";

import {
  type FormEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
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
import type { NewThreadWorkspaceHandoff } from "@/lib/thread-workspace-state";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

const STREAM_STALL_MS = 500;
const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

interface ChatPanelProps {
  captureWorkspaceHandoff?: () => NewThreadWorkspaceHandoff | null;
  pendingNewThreadSubmissionResetToken: number;
}

export function ChatPanel({
  captureWorkspaceHandoff,
  pendingNewThreadSubmissionResetToken,
}: ChatPanelProps) {
  const {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments,
    threadId,
  } = useWorkspaceScope();
  const { selectProjectThread, startNewChatFromHeader } =
    useWorkspaceNavigation();
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [input, setInput] = useState("");
  const composerRevisionRef = useRef(0);
  const restorableComposerRevisionRef = useRef<number | null>(null);
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);
  const composerTextareaRef = useRef<HTMLTextAreaElement>(null);

  const { clearPendingSelection, pendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerHighlights();
  const requestThreadNavigation = useCallback(
    (nextThreadId: string) => {
      selectProjectThread(projectId, nextThreadId);
    },
    [projectId, selectProjectThread],
  );
  const restoreSubmittedText = useCallback((text: string) => {
    const submittedRevision = restorableComposerRevisionRef.current;
    restorableComposerRevisionRef.current = null;
    if (
      submittedRevision === null ||
      composerRevisionRef.current !== submittedRevision
    ) {
      return;
    }
    setInput(text);
  }, []);
  const chatActions = useChatActions({
    apiUrl,
    captureWorkspaceHandoff,
    onRestoreSubmittedText: restoreSubmittedText,
    projectId,
    requestThreadNavigation,
    threadId: threadId ?? null,
  });
  const messages = chatActions.messages;
  const forkChat = chatActions.fork;
  const isBusy = chatActions.isBusy;
  const isLoading = chatActions.isLoading;
  const resetPendingNewThreadSubmissionRef = useLatestRef(
    chatActions.resetPendingNewThreadSubmission,
  );
  const handledPendingNewThreadSubmissionResetTokenRef = useRef(
    pendingNewThreadSubmissionResetToken,
  );
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => {
      composerTextareaRef.current?.focus();
    });
  }, []);
  const resetPendingNewThreadSubmissionCommand = useCallback(() => {
    resetPendingNewThreadSubmissionRef.current();
    restorableComposerRevisionRef.current = null;
    setInput("");
    focusComposer();
  }, [focusComposer, resetPendingNewThreadSubmissionRef]);
  const handleInputChange = useCallback((value: string) => {
    composerRevisionRef.current += 1;
    setInput(value);
  }, []);
  const handleHeaderNewThread = useCallback(() => {
    startNewChatFromHeader();
  }, [startNewChatFromHeader]);
  const lastError = useRef<string | undefined>(undefined);

  useLayoutEffect(() => {
    if (
      handledPendingNewThreadSubmissionResetTokenRef.current ===
      pendingNewThreadSubmissionResetToken
    ) {
      return;
    }

    handledPendingNewThreadSubmissionResetTokenRef.current =
      pendingNewThreadSubmissionResetToken;
    resetPendingNewThreadSubmissionCommand();
  }, [
    pendingNewThreadSubmissionResetToken,
    resetPendingNewThreadSubmissionCommand,
  ]);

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

      if (!chatActions.submit(newHumanMessage, context)) {
        return;
      }

      restorableComposerRevisionRef.current = composerRevisionRef.current;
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
      isBusy,
      pendingSelection,
      projectId,
      chatActions.submit,
    ],
  );

  const handleRegenerate = useCallback(() => {
    if (!threadId || !latestAssistantMessageId || isBusy) return;
    chatActions.rerun(latestAssistantMessageId, buildCurrentRunContext());
  }, [
    buildCurrentRunContext,
    isBusy,
    latestAssistantMessageId,
    chatActions.rerun,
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
      chatActions.edit(messageId, content, buildCurrentRunContext(), {
        selectionMutation: { kind: "preserve" },
      });
    },
    [buildCurrentRunContext, chatActions.edit, isBusy, threadId],
  );

  const handleRetryHuman = useCallback(
    (messageId: string, content: string) => {
      if (!threadId || isBusy) return;
      chatActions.edit(messageId, content, buildCurrentRunContext(), {
        selectionMutation: { kind: "preserve" },
      });
    },
    [buildCurrentRunContext, chatActions.edit, isBusy, threadId],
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
