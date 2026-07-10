import { createElement, useEffect, useState, type ReactNode } from "react";
import { render } from "@testing-library/react";
import type { QueryClient } from "@tanstack/react-query";
import NextImage from "next/image";

import type { DocumentRead } from "@/lib/backend-api";
import type { PendingSelection } from "@/lib/chat-scope";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import type { PdfCurrentContextValue } from "@/sections/pdf-viewer/pdf-current-context";
import type { PdfViewerHighlightContextValue } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { SelectionProvider, useSelection } from "@/providers/selection";
import {
  apiUrl,
  ChatRuntimeTestHarness,
  createQueryClient,
  currentPdfContextValue,
  initialWorkspaceData,
  pdfHighlightContextValue,
  threadFixture,
} from "@/sections/chat/run/use-chat-actions-test-utils";

export { RuntimeTestFragment as TestFragment } from "@/sections/chat/run/use-chat-actions-test-utils";

export function ChatPanelHarness({
  children,
  currentPdfContext = currentPdfContextValue,
  initialSearchParams,
  pdfHighlights = pdfHighlightContextValue,
  pendingSelection = null,
  queryClient,
  withWorkspaceNavigationProvider,
}: {
  children?: ReactNode;
  currentPdfContext?: PdfCurrentContextValue;
  initialSearchParams: string;
  pdfHighlights?: PdfViewerHighlightContextValue;
  pendingSelection?: PendingSelection | null;
  queryClient: QueryClient;
  withWorkspaceNavigationProvider?: boolean;
}) {
  return createElement(
    ChatRuntimeTestHarness,
    {
      currentPdfContext,
      initialSearchParams,
      pdfHighlights,
      queryClient,
      withWorkspaceNavigationProvider,
    },
    createElement(
      SelectionProvider,
      null,
      createElement(PendingSelectionSeed, { pendingSelection }),
      children,
    ),
  );
}

export function installNextImageTestDouble() {
  const imageModule = NextImage as unknown as {
    $$typeof?: symbol;
    render?: (props: {
      alt: string;
      className?: string;
      height: number;
      priority?: boolean;
      src: string;
      width: number;
    }) => ReactNode;
  };
  imageModule.$$typeof = Symbol.for("react.forward_ref");
  imageModule.render = function TestImage(props: {
    alt: string;
    className?: string;
    height: number;
    priority?: boolean;
    src: string;
    width: number;
  }) {
    const { priority: _priority, ...imageProps } = props;
    return createElement("img", imageProps);
  };
}

export function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

export function renderChatPanel({
  currentPdfContext = currentPdfContextValue,
  initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]),
  initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  }).toString(),
  pdfHighlights = pdfHighlightContextValue,
  pendingSelection = null,
  queryClient = createQueryClient(initialData),
}: {
  currentPdfContext?: PdfCurrentContextValue;
  initialData?: InitialWorkspaceData;
  initialSearchParams?: string;
  pdfHighlights?: PdfViewerHighlightContextValue;
  pendingSelection?: PendingSelection | null;
  queryClient?: QueryClient;
} = {}) {
  return {
    queryClient,
    view: render(
      createElement(
        ChatPanelHarness,
        {
          currentPdfContext,
          initialSearchParams,
          pdfHighlights,
          pendingSelection,
          queryClient,
        },
        createElement(LazyChatPanel),
      ),
    ),
  };
}

function PendingSelectionSeed({
  pendingSelection,
}: {
  pendingSelection: PendingSelection | null;
}) {
  const { setPendingSelection } = useSelection();

  useEffect(() => {
    setPendingSelection(pendingSelection);
  }, [pendingSelection, setPendingSelection]);

  return null;
}

function LazyChatPanel() {
  const [component, setComponent] = useState<ReactNode>(null);

  useEffect(() => {
    let mounted = true;
    void import("@/sections/chat/chat-panel").then(({ ChatPanel }) => {
      if (mounted) {
        setComponent(
          createElement(ChatPanel, { pendingNewThreadSubmissionResetToken: 0 }),
        );
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  return component;
}
