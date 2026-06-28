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

import { ChatComposer } from "@/components/chat/chat-composer";
import { ChatHeader } from "@/components/chat/chat-header";
import { showStreamErrorToastOnce } from "@/components/chat/chat-panel-error-toast";
import { submitChatPanelDraft } from "@/components/chat/chat-panel-submit";
import { MessageList, ScrollToBottom } from "@/components/chat/message-list";
import { PendingSelectionCard } from "@/components/chat/pending-selection-card";
import { latestRenderableMessageId } from "@/components/chat/renderable-message-id";
import { useChatRunContext } from "@/components/chat/use-chat-run-context";
import { useStatementCitationTargets } from "@/components/chat/use-statement-citation-targets";
import {
  highlightTargetForPendingSelection,
  pendingSelectionDocumentTitle,
} from "@/lib/chat-scope";
import { hasAssistantTextOutput } from "@/lib/chat-stream-state";
import { usePdfViewerActions } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { useStreamContext } from "@/providers/Stream";

const STREAM_STALL_MS = 500;

export function ChatPanel() {
  const [threadId, setThreadId] = useQueryState("threadId");
  const [hideToolCalls, setHideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );
  const [showReasoning, setShowReasoning] = useQueryState(
    "showReasoning",
    parseAsBoolean.withDefault(false),
  );
  const [input, setInput] = useState("");
  const [assistantTextReceived, setAssistantTextReceived] = useState(false);
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);

  const { apiUrl, projectId, projectDocuments } = useProject();
  const { pendingSelection, setPendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerActions();
  const stream = useStreamContext();
  const messages = stream.messages;
  const isLoading = stream.isLoading;
  const lastError = useRef<string | undefined>(undefined);
  const activeRunHumanMessageId = useRef<string | null>(null);

  const { buildCurrentRunContext, buildRunContextForSelection } =
    useChatRunContext({ projectId });
  const { hydrateStatementCitationTarget, statementCitationTargetsByDocument } =
    useStatementCitationTargets({ apiUrl, messages });

  const pendingSelectionTitle = pendingSelection
    ? pendingSelectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  useEffect(() => {
    showStreamErrorToastOnce(stream.error, lastError);
  }, [stream.error]);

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

  useEffect(() => {
    if (!isLoading || !activeRunHumanMessageId.current) {
      return;
    }

    const humanIndex = messages.findIndex(
      (message) => message.id === activeRunHumanMessageId.current,
    );
    if (humanIndex < 0) return;

    if (hasAssistantTextOutput(messages.slice(humanIndex + 1))) {
      setAssistantTextReceived(true);
    }
  }, [isLoading, messages]);

  useEffect(() => {
    if (!isLoading) {
      activeRunHumanMessageId.current = null;
    }
  }, [isLoading]);

  const chatStarted = !!threadId || !!messages.length;
  const latestAssistantMessageId = latestRenderableMessageId(
    messages,
    "assistant",
  );
  const latestHumanMessageId = latestRenderableMessageId(messages, "user");

  const setActiveRunHumanMessageId = useCallback((messageId: string | null) => {
    activeRunHumanMessageId.current = messageId;
  }, []);

  const handleSubmit = useCallback((event: FormEvent) => {
    event.preventDefault();

    submitChatPanelDraft({
      buildRunContextForSelection,
      clearDocumentHighlights,
      createMessageId: uuidv4,
      input,
      isLoading,
      pendingSelection,
      projectId,
      setActiveRunHumanMessageId,
      setAssistantTextReceived,
      setInput,
      setPendingSelection,
      showMissingProjectToast: toast.error,
      submit: stream.submit,
    });
  }, [
    buildRunContextForSelection,
    clearDocumentHighlights,
    input,
    isLoading,
    pendingSelection,
    projectId,
    setActiveRunHumanMessageId,
    setPendingSelection,
    stream.submit,
  ]);

  const handleRegenerate = useCallback(() => {
    if (!latestAssistantMessageId || isLoading) return;
    setAssistantTextReceived(false);
    stream.rerun(latestAssistantMessageId, buildCurrentRunContext());
  }, [
    buildCurrentRunContext,
    isLoading,
    latestAssistantMessageId,
    stream.rerun,
  ]);

  const handleSubmitEdit = useCallback((messageId: string, content: string) => {
    if (isLoading) return;
    activeRunHumanMessageId.current = messageId;
    setAssistantTextReceived(false);
    stream.edit(messageId, content, buildCurrentRunContext());
  }, [buildCurrentRunContext, isLoading, stream.edit]);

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
      <ChatHeader onNewThread={() => setThreadId(null)} />

      <MessageList
        assistantTextReceived={assistantTextReceived}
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
                  setPendingSelection(null);
                }}
              />
            )}

            <ScrollToBottom className="absolute bottom-full mb-4 animate-in fade-in-0 zoom-in-95" />

            <ChatComposer
              hideToolCalls={hideToolCalls ?? false}
              input={input}
              isLoading={isLoading}
              showReasoning={showReasoning ?? false}
              onCancel={() => stream.stop()}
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
        showReasoning={showReasoning ?? false}
        showStalledStreamIndicator={showStalledStreamIndicator}
        statementCitationTargetsByDocument={statementCitationTargetsByDocument}
        onRegenerate={handleRegenerate}
        onSubmitEdit={handleSubmitEdit}
      />
    </div>
  );
}
