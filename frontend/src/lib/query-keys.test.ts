import test from "node:test";
import assert from "node:assert/strict";

import {
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY } from "@/sections/navigation/thread-pagination-profile";
import { mutationKeys, queryKeys } from "./query-keys";

test("query keys include backend api url and scoped ids", () => {
  const threadId = canonicalThreadId("thread-1");
  assert.deepEqual(queryKeys.projects("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "projects",
  ]);
  assert.deepEqual(
    queryKeys.projectDocuments("http://api-a.test", "project-1"),
    ["backend", "http://api-a.test", "projects", "project-1", "documents"],
  );
  assert.deepEqual(queryKeys.projectThreads("http://api-a.test", "project-1"), [
    "backend",
    "http://api-a.test",
    "projects",
    "project-1",
    "threads",
  ]);
  assert.deepEqual(
    selectedProjectThreadHistoryInfiniteKey("http://api-a.test", "project-1"),
    [
      "backend",
      "http://api-a.test",
      "projects",
      "project-1",
      "threads",
      "infinite",
      SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
    ],
  );
  assert.deepEqual(queryKeys.threadMessages("http://api-a.test", threadId), [
    "backend",
    "http://api-a.test",
    "threads",
    "thread-1",
    "messages",
  ]);
  assert.deepEqual(queryKeys.documentChatAnchorsRoot("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "document-chat-anchors",
  ]);
  assert.deepEqual(
    queryKeys.documentChatAnchors("http://api-a.test", "document-1"),
    ["backend", "http://api-a.test", "document-chat-anchors", "document-1"],
  );
  assert.deepEqual(
    queryKeys.documentStatementCatalogRoot("http://api-a.test"),
    ["backend", "http://api-a.test", "document-statement-catalog"],
  );
  assert.deepEqual(
    queryKeys.documentStatementCatalog("http://api-a.test", "document-1"),
    [
      "backend",
      "http://api-a.test",
      "document-statement-catalog",
      "document-1",
    ],
  );
  assert.deepEqual(
    queryKeys.documentStatementDetailsRoot("http://api-a.test", "document-1"),
    ["backend", "http://api-a.test", "documents", "document-1", "statements"],
  );
  assert.deepEqual(
    queryKeys.documentStatementDetail("http://api-a.test", "document-1", 3),
    [
      "backend",
      "http://api-a.test",
      "documents",
      "document-1",
      "statements",
      3,
    ],
  );
  assert.deepEqual(queryKeys.ocrSettings("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "settings",
    "ocr",
  ]);
});

test("query keys keep different api origins isolated", () => {
  assert.notDeepEqual(
    queryKeys.projectDocuments("http://api-a.test", "project-1"),
    queryKeys.projectDocuments("http://api-b.test", "project-1"),
  );
  assert.notDeepEqual(
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-1",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-1",
      SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
    ),
  );
  assert.notDeepEqual(
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-1",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-2",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
  );
});

test("project thread infinite keys use stable pagination profile contracts", () => {
  assert.deepEqual(
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-1",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
    [
      "backend",
      "http://api-a.test",
      "projects",
      "project-1",
      "threads",
      "infinite",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ],
  );
  assert.notDeepEqual(
    queryKeys.projectThreads("http://api-a.test", "project-1"),
    queryKeys.projectThreadsInfinite(
      "http://api-a.test",
      "project-1",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
  );
});

test("mutation keys include backend api url and operation scope", () => {
  assert.deepEqual(mutationKeys.documentProcessingRetry("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "documents",
    "processing-retry",
  ]);
  assert.deepEqual(mutationKeys.uploadDocument("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "projects",
    "documents",
    "upload",
  ]);
  assert.deepEqual(mutationKeys.importArxivDocument("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "projects",
    "documents",
    "arxiv-import",
  ]);
  assert.deepEqual(mutationKeys.ocrSettings("http://api-a.test"), [
    "backend",
    "http://api-a.test",
    "settings",
    "ocr",
    "update",
  ]);
});
