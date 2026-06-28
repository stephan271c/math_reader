import test from "node:test";
import assert from "node:assert/strict";

import { queryKeys } from "./query-keys";

test("query keys include backend api url and scoped ids", () => {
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
  assert.deepEqual(queryKeys.threadMessages("http://api-a.test", "thread-1"), [
    "backend",
    "http://api-a.test",
    "threads",
    "thread-1",
    "messages",
  ]);
  assert.deepEqual(
    queryKeys.documentChatAnchorsRoot("http://api-a.test"),
    ["backend", "http://api-a.test", "document-chat-anchors"],
  );
  assert.deepEqual(
    queryKeys.documentChatAnchors("http://api-a.test", "document-1"),
    [
      "backend",
      "http://api-a.test",
      "document-chat-anchors",
      "document-1",
    ],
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
});

test("query keys keep different api origins isolated", () => {
  assert.notDeepEqual(
    queryKeys.projectDocuments("http://api-a.test", "project-1"),
    queryKeys.projectDocuments("http://api-b.test", "project-1"),
  );
});
