import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToString } from "react-dom/server";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useLocalUploadAdapter } from "./use-local-upload-adapter";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";

function fileFixture(): File {
  return {
    arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
    name: "Local.pdf",
    type: "application/pdf",
  } as File;
}

function renderAdapterHarness(options: {
  openLocalBuffer?: (input: {
    file: File;
    fileName: string;
    tempId: string;
  }) => Promise<string>;
  viewerState?: ViewerState;
}): LocalUploadAdapterPort {
  let adapter!: LocalUploadAdapterPort;
  const viewerState =
    options.viewerState ?? {
      activeDocumentId: null,
      openDocumentIds: [],
      documents: {},
    };

  function Harness() {
    adapter = useLocalUploadAdapter({
      getViewerState: () => viewerState,
      openLocalBuffer:
        options.openLocalBuffer ?? (async ({ tempId }) => tempId),
    });
    return null;
  }

  renderToString(createElement(Harness));
  return adapter;
}

test("local upload adapter delegates preview open to the PDF adapter boundary", async () => {
  const file = fileFixture();
  const openCalls: Array<{
    file: File;
    fileName: string;
    tempId: string;
  }> = [];
  const adapter = renderAdapterHarness({
    viewerState: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      documents: {
        "backend-doc": createProjectViewerDocumentSnapshot({
          id: "backend-doc",
          name: "Backend.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
    openLocalBuffer: async (input) => {
      openCalls.push(input);
      return input.tempId;
    },
  });

  await adapter.openPreview({
    file,
    fileName: "Local.pdf",
    tempId: "viewer-temp",
  });

  assert.deepEqual(openCalls, [
    {
      file,
      fileName: "Local.pdf",
      tempId: "viewer-temp",
    },
  ]);
});

test("local upload adapter treats only open viewer IDs as active previews", () => {
  const adapter = renderAdapterHarness({
    viewerState: {
      activeDocumentId: null,
      openDocumentIds: [],
      documents: {
        "viewer-temp": createLocalUploadViewerDocumentSnapshot({
          viewerId: "viewer-temp",
          name: "Local.pdf",
          status: "loaded",
          error: null,
        }),
      },
    },
  });

  assert.equal(adapter.hasPreview("viewer-temp"), false);
});

test("local upload adapter propagates user-visible preview open failures", async () => {
  const adapter = renderAdapterHarness({
    openLocalBuffer: async () => {
      throw new Error("Viewer rejected local PDF");
    },
  });

  await assert.rejects(
    () =>
      adapter.openPreview({
        file: fileFixture(),
        fileName: "Local.pdf",
        tempId: "viewer-temp",
      }),
    { message: "Viewer rejected local PDF" },
  );
});
