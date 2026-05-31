"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";
import { parseAsBoolean, useQueryState } from "nuqs";
import { toast } from "sonner";

import { ChatComposer } from "@/components/chat/chat-composer";
import { ChatHeader } from "@/components/chat/chat-header";
import { MessageList, ScrollToBottom } from "@/components/chat/message-list";
import { PendingSelectionCard } from "@/components/chat/pending-selection-card";
import { useChatRunContext } from "@/components/chat/use-chat-run-context";
import { useStatementCitationTargets } from "@/components/chat/use-statement-citation-targets";
import {
  buildHumanMessage,
  buildSubmitPayload,
  selectionDocumentTitle,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { hasAssistantTextOutput } from "@/lib/chat-stream-state";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject, useSelection } from "@/providers/Project";
import { useStreamContext, type StateType } from "@/providers/Stream";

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
  const { clearDocumentHighlights } = usePdfViewer();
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
    ? selectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  useEffect(() => {
    if (!stream.error) {
      lastError.current = undefined;
      return;
    }

    try {
      const message = (stream.error as { message?: string }).message;
      if (!message || lastError.current === message) {
        return;
      }

      lastError.current = message;
      toast.error("An error occurred. Please try again.", {
        description: (
          <p>
            <strong>Error:</strong> <code>{message}</code>
          </p>
        ),
        richColors: true,
        closeButton: true,
      });
    } catch {
      // no-op
    }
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

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!input.trim() || isLoading) return;

    setAssistantTextReceived(false);

    const newHumanMessage = buildHumanMessage(
      uuidv4(),
      input,
      pendingSelection,
    );
    activeRunHumanMessageId.current = newHumanMessage.id ?? null;

    stream.submit(buildSubmitPayload([newHumanMessage]), {
      context: buildRunContextForSelection(pendingSelection),
      optimisticValues: (prev: StateType) => ({
        messages: [...(prev.messages ?? []), newHumanMessage],
      }),
    });

    setInput("");
    if (pendingSelection) {
      clearDocumentHighlights(pendingSelection.document_id);
    }
    setPendingSelection(null);
  };

  const handleRegenerate = () => {
    const latestAssistant = [...messages]
      .reverse()
      .find(
        (message): message is Message & { role: "assistant"; id: string } =>
          message.role === "assistant" && !!message.id,
      );
    if (!latestAssistant || isLoading) return;
    setAssistantTextReceived(false);
    stream.rerun(latestAssistant.id, buildCurrentRunContext());
  };

  const handleSubmitEdit = (messageId: string, content: string) => {
    if (isLoading) return;
    activeRunHumanMessageId.current = messageId;
    setAssistantTextReceived(false);
    stream.edit(messageId, content, buildCurrentRunContext());
  };

  const chatStarted = !!threadId || !!messages.length;
  const latestAssistantMessageId = [...messages]
    .reverse()
    .find((message) => message.role === "assistant" && !!message.id)?.id;
  const latestHumanMessageId = [...messages]
    .reverse()
    .find((message) => message.role === "user" && !!message.id)?.id;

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
                  clearDocumentHighlights(pendingSelection.document_id);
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
              onHideToolCallsChange={setHideToolCalls}
              onInputChange={setInput}
              onShowReasoningChange={setShowReasoning}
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
