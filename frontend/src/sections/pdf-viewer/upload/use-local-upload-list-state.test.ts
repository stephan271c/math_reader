import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useMutation,
} from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { mutationKeys } from "@/lib/query-keys";
import type {
  LocalUploadDraft,
  UploadDocumentMutationSnapshot,
  UploadDocumentMutationVariables,
} from "./local-upload-types";
import {
  deriveLocalUploadListStateByTempId,
  usePendingLocalUploadTempIds,
} from "./use-local-upload-list-state";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function createDeferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function documentFixture(id: string): DocumentRead {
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

function draftFixture(
  tempId: string,
  file: File,
  patch: Partial<LocalUploadDraft> = {},
): LocalUploadDraft {
  return {
    tempId,
    projectId: "project-1",
    fileName: `${tempId}.pdf`,
    file,
    ...patch,
  };
}

function mutationVariables(
  tempId: string,
  file: File,
): UploadDocumentMutationVariables {
  return {
    tempId,
    projectId: "project-1",
    file,
    fileName: `${tempId}.pdf`,
  };
}

test("deriveLocalUploadListStateByTempId returns display-only row state", () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const viewerState: ViewerState = {
    activeDocumentId: "pending",
    openDocumentIds: [
      "opening",
      "pending",
      "error",
      "synced-draft",
      "synced-mutation",
    ],
    documents: {
      opening: createLocalUploadViewerDocumentSnapshot({
        viewerId: "opening",
        name: "Opening.pdf",
        status: "loading",
        error: null,
      }),
      pending: createLocalUploadViewerDocumentSnapshot({
        viewerId: "pending",
        name: "Pending.pdf",
        status: "loaded",
        error: null,
      }),
      error: createLocalUploadViewerDocumentSnapshot({
        viewerId: "error",
        name: "Error.pdf",
        status: "loaded",
        error: null,
      }),
      "synced-draft": createLocalUploadViewerDocumentSnapshot({
        viewerId: "synced-draft",
        name: "Synced Draft.pdf",
        status: "loaded",
        error: null,
      }),
      "synced-mutation": createLocalUploadViewerDocumentSnapshot({
        viewerId: "synced-mutation",
        name: "Synced Mutation.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const mutationSnapshots: UploadDocumentMutationSnapshot[] = [
    {
      status: "pending",
      variables: mutationVariables("pending", file),
    },
    {
      error: new Error("Upload failed."),
      status: "error",
      variables: mutationVariables("error", file),
    },
    {
      data: documentFixture("backend-from-mutation"),
      status: "success",
      variables: mutationVariables("synced-mutation", file),
    },
  ];

  assert.deepEqual(
    deriveLocalUploadListStateByTempId({
      localUploadDraftsByTempId: {
        opening: draftFixture("opening", file, {
          backendDocumentId: "backend-while-opening",
        }),
        pending: draftFixture("pending", file),
        error: draftFixture("error", file),
        "synced-draft": draftFixture("synced-draft", file, {
          backendDocumentId: "backend-from-draft",
        }),
      },
      mutationSnapshots,
      viewerState,
    }),
    {
      opening: {
        canRetry: false,
        status: "opening",
      },
      pending: {
        canRetry: false,
        status: "uploading",
      },
      error: {
        canRetry: true,
        errorMessage: "Upload failed.",
        status: "error",
      },
      "synced-draft": {
        canRetry: false,
        status: "synced",
      },
      "synced-mutation": {
        canRetry: false,
        status: "synced",
      },
    },
  );
});

test("usePendingLocalUploadTempIds exposes pending upload mutation temp IDs", async () => {
  const apiUrl = "http://api.test";
  const queryClient = createTestQueryClient();
  let pendingTempIds = new Set<string>();
  let startUpload!: (tempId: string) => void;
  const uploads: Record<string, ReturnType<typeof createDeferred<void>>> = {
    "viewer-temp-1": createDeferred<void>(),
    "viewer-temp-2": createDeferred<void>(),
  };
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });

  function Harness() {
    pendingTempIds = usePendingLocalUploadTempIds(apiUrl);
    const mutation = useMutation<void, Error, UploadDocumentMutationVariables>({
      gcTime: Infinity,
      mutationKey: mutationKeys.uploadDocument(apiUrl),
      mutationFn: (variables) => uploads[variables.tempId].promise,
    });
    startUpload = (tempId: string) => {
      mutation.mutate({
        file,
        fileName: file.name,
        projectId: "project-1",
        tempId,
      });
    };
    return null;
  }

  const rendered = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );

  assert.equal(pendingTempIds.has("viewer-temp-1"), false);
  assert.equal(pendingTempIds.has("viewer-temp-2"), false);

  act(() => {
    startUpload("viewer-temp-1");
    startUpload("viewer-temp-2");
  });

  await waitFor(() => {
    assert.equal(pendingTempIds.has("viewer-temp-1"), true);
    assert.equal(pendingTempIds.has("viewer-temp-2"), true);
  });

  act(() => {
    uploads["viewer-temp-1"].resolve();
  });
  await waitFor(() => {
    assert.equal(pendingTempIds.has("viewer-temp-1"), false);
    assert.equal(pendingTempIds.has("viewer-temp-2"), true);
  });

  act(() => {
    uploads["viewer-temp-2"].resolve();
  });
  await waitFor(() => assert.equal(pendingTempIds.size, 0));
  rendered.unmount();
  queryClient.clear();
});
