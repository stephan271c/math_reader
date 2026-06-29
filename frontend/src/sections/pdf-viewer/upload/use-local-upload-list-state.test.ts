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

import type { UploadDocumentMutationVariables } from "./local-upload-types";
import { uploadDocumentMutationKeys } from "./use-upload-document";
import { usePendingLocalUploadTempIds } from "./use-local-upload-list-state";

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
      mutationKey: uploadDocumentMutationKeys.all(apiUrl),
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
