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

import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { mutationKeys } from "@/lib/query-keys";
import type {
  LocalUploadDraft,
  UploadDocumentMutationVariables,
} from "./local-upload-types";
import {
  deriveLocalUploadListStateByTempId,
  type LocalUploadMutationDisplayInputs,
  useLocalUploadMutationDisplayInputs,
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
  reject: (reason?: unknown) => void;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let reject!: (reason?: unknown) => void;
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    reject = rejectPromise;
    resolve = resolvePromise;
  });
  return { promise, reject, resolve };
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

test("deriveLocalUploadListStateByTempId returns display-only row state", () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const viewerState: ViewerState = {
    activeDocumentId: "pending",
    openDocumentIds: [
      "opening",
      "pending",
      "error",
      "generic-error",
      "synced-draft",
      "success-without-draft-association",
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
      "generic-error": createLocalUploadViewerDocumentSnapshot({
        viewerId: "generic-error",
        name: "Generic Error.pdf",
        status: "loaded",
        error: null,
      }),
      "synced-draft": createLocalUploadViewerDocumentSnapshot({
        viewerId: "synced-draft",
        name: "Synced Draft.pdf",
        status: "loaded",
        error: null,
      }),
      "success-without-draft-association":
        createLocalUploadViewerDocumentSnapshot({
          viewerId: "success-without-draft-association",
          name: "Successful Upload Without Draft Association.pdf",
          status: "loaded",
          error: null,
        }),
    },
  };
  assert.deepEqual(
    deriveLocalUploadListStateByTempId({
      localUploadDraftsByTempId: {
        opening: draftFixture("opening", file, {
          backendDocumentId: "backend-while-opening",
        }),
        pending: draftFixture("pending", file),
        error: draftFixture("error", file),
        "generic-error": draftFixture("generic-error", file),
        "synced-draft": draftFixture("synced-draft", file, {
          backendDocumentId: "backend-from-draft",
        }),
      },
      pendingUploadTempIds: new Set(["pending"]),
      uploadErrorByTempId: new Map([
        ["error", new Error("Upload failed.")],
        ["generic-error", undefined],
      ]),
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
      "generic-error": {
        canRetry: true,
        errorMessage: "Upload failed.",
        status: "error",
      },
      "synced-draft": {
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
        requestId: `request-${tempId}`,
        storeGeneration: 0,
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

test("useLocalUploadMutationDisplayInputs suppresses stale upload errors after newer attempts", async () => {
  const apiUrl = "http://api.test";
  const queryClient = createTestQueryClient();
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const attempts = [
    createDeferred<void>(),
    createDeferred<void>(),
    createDeferred<void>(),
  ];
  let displayInputs: LocalUploadMutationDisplayInputs = {
    pendingUploadTempIds: new Set<string>(),
    uploadErrorByTempId: new Map<string, Error | null | undefined>(),
  };
  let startUpload!: () => void;
  let attemptIndex = 0;

  function Harness() {
    displayInputs = useLocalUploadMutationDisplayInputs(apiUrl);
    const mutation = useMutation<void, Error, UploadDocumentMutationVariables>({
      gcTime: Infinity,
      mutationKey: mutationKeys.uploadDocument(apiUrl),
      mutationFn: () => attempts[attemptIndex++].promise,
    });
    startUpload = () => {
      mutation.mutate({
        file,
        fileName: file.name,
        projectId: "project-1",
        requestId: crypto.randomUUID(),
        storeGeneration: 0,
        tempId: "viewer-temp",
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

  act(() => {
    startUpload();
  });
  await act(async () => {
    attempts[0].reject(new Error("First upload failed."));
  });
  await waitFor(() => {
    assert.equal(displayInputs.pendingUploadTempIds.has("viewer-temp"), false);
    assert.equal(displayInputs.uploadErrorByTempId.has("viewer-temp"), true);
    assert.equal(
      displayInputs.uploadErrorByTempId.get("viewer-temp")?.message,
      "First upload failed.",
    );
  });

  act(() => {
    startUpload();
  });
  await waitFor(() => {
    assert.equal(displayInputs.pendingUploadTempIds.has("viewer-temp"), true);
    assert.equal(displayInputs.uploadErrorByTempId.has("viewer-temp"), false);
  });

  await act(async () => {
    attempts[1].resolve();
  });
  await waitFor(() => {
    assert.equal(displayInputs.pendingUploadTempIds.has("viewer-temp"), false);
    assert.equal(displayInputs.uploadErrorByTempId.has("viewer-temp"), false);
  });

  act(() => {
    startUpload();
  });
  await act(async () => {
    attempts[2].reject("Upload failed without Error.");
  });
  await waitFor(() => {
    assert.equal(displayInputs.pendingUploadTempIds.has("viewer-temp"), false);
    assert.equal(displayInputs.uploadErrorByTempId.has("viewer-temp"), true);
    assert.equal(
      displayInputs.uploadErrorByTempId.get("viewer-temp"),
      undefined,
    );
  });

  rendered.unmount();
  queryClient.clear();
});
