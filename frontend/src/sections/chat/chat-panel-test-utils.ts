import { createElement, useEffect, useState, type ReactNode } from "react";
import { render } from "@testing-library/react";
import { QueryClientProvider, type QueryClient } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import NextImage from "next/image";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { DocumentRead } from "@/lib/backend-api";
import type { PendingSelection } from "@/lib/chat-scope";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { PdfViewerActionsContext } from "@/providers/PdfViewer";
import type { PdfViewerActionsContextValue } from "@/providers/pdf-viewer/types";
import { useProjectWorkspaceSync } from "@/providers/Project";
import { StreamProvider, useStreamContext } from "@/providers/Stream";
import {
  apiUrl,
  createQueryClient,
  initialWorkspaceData,
  pdfViewerActions,
  threadFixture,
  type RuntimeControls,
} from "@/providers/chat-runtime-test-utils";

function WorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

export function RuntimeControlsProbe({
  onControls,
}: {
  onControls: (controls: RuntimeControls) => void;
}) {
  const stream = useStreamContext();

  useEffect(() => {
    onControls({
      edit: stream.edit,
      rerun: stream.rerun,
      stop: stream.stop,
      submit: stream.submit,
    });
  }, [onControls, stream.edit, stream.rerun, stream.stop, stream.submit]);

  return null;
}

export function ChatPanelHarness({
  children,
  initialSearchParams,
  onUrlUpdate = () => {},
  pdfActions = pdfViewerActions,
  queryClient,
}: {
  children: ReactNode;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  pdfActions?: PdfViewerActionsContextValue;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          TestFragment,
          null,
          createElement(WorkspaceSyncProbe),
          createElement(PdfViewerActionsContext.Provider, {
            children: createElement(StreamProvider, { children }),
            value: pdfActions,
          }),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    onUrlUpdate: (event) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    searchParams,
  });
}

export function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

export function installNextImageTestDouble() {
  const imageModule = NextImage as unknown as {
    $$typeof?: symbol;
    render?: (
      props: {
        alt: string;
        className?: string;
        height: number;
        priority?: boolean;
        src: string;
        width: number;
      },
    ) => ReactNode;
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
  initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]),
  initialSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
    threadId: "thread-1",
  }).toString(),
  pdfActions = pdfViewerActions,
  pendingSelection = null,
  queryClient = createQueryClient(initialData),
}: {
  initialData?: InitialWorkspaceData;
  initialSearchParams?: string;
  pdfActions?: PdfViewerActionsContextValue;
  pendingSelection?: PendingSelection | null;
  queryClient?: QueryClient;
} = {}) {
  useWorkspaceStateStore.setState({ pendingSelection });

  return {
    queryClient,
    view: render(
      createElement(ChatPanelHarness, {
        children: createElement(LazyChatPanel),
        initialSearchParams,
        pdfActions,
        queryClient,
      }),
    ),
  };
}

function LazyChatPanel() {
  const [component, setComponent] = useState<ReactNode>(null);

  useEffect(() => {
    let mounted = true;
    void import("@/sections/chat/chat-panel").then(({ ChatPanel }) => {
      if (mounted) {
        setComponent(createElement(ChatPanel));
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  return component;
}
