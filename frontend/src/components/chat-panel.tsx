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
import { MessageList, ScrollToBottom } from "@/components/chat/message-list";
import { PendingSelectionCard } from "@/components/chat/pending-selection-card";
import { latestRenderableMessageId } from "@/components/chat/renderable-message-id";
import { useChatRunContext } from "@/components/chat/use-chat-run-context";
import { useStatementCitationTargets } from "@/components/chat/use-statement-citation-targets";
import {
  backendSelectionForChat,
  buildHumanMessage,
  highlightTargetForPendingSelection,
  pendingSelectionDocumentTitle,
} from "@/lib/chat-scope";
import { hasAssistantTextOutput } from "@/lib/chat-stream-state";
import { usePdfViewerActions } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";
import { useSelection } from "@/providers/selection";
import { useStreamContext } from "@/providers/Stream";

const STREAM_STALL_MS = 500;
const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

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
  const [showStalledStreamIndicator, setShowStalledStreamIndicator] =
    useState(false);

  const { apiUrl, projectId, projectDocuments } = useProject();
  const { pendingSelection, setPendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewerActions();
  const stream = useStreamContext();
  const messages = stream.messages;
  const isLoading = stream.isLoading;
  const lastError = useRef<string | undefined>(undefined);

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
    isLoading &&
    (!assistantTextAfterLatestHuman || showStalledStreamIndicator);

  const handleSubmit = useCallback((event: FormEvent) => {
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

    stream.submit({ messages: [newHumanMessage] }, { context });

    setInput("");
    if (pendingSelection) {
      clearDocumentHighlights(
        highlightTargetForPendingSelection(pendingSelection),
      );
    }
    setPendingSelection(null);
  }, [
    buildRunContextForSelection,
    clearDocumentHighlights,
    input,
    isLoading,
    pendingSelection,
    projectId,
    setPendingSelection,
    stream.submit,
  ]);

  const handleRegenerate = useCallback(() => {
    if (!latestAssistantMessageId || isLoading) return;
    stream.rerun(latestAssistantMessageId, buildCurrentRunContext());
  }, [
    buildCurrentRunContext,
    isLoading,
    latestAssistantMessageId,
    stream.rerun,
  ]);

  const handleSubmitEdit = useCallback((messageId: string, content: string) => {
    if (isLoading) return;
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
        showLoadingAssistantMessage={showLoadingAssistantMessage}
        showReasoning={showReasoning ?? false}
        statementCitationTargetsByDocument={statementCitationTargetsByDocument}
        onRegenerate={handleRegenerate}
        onSubmitEdit={handleSubmitEdit}
      />
    </div>
  );
}
