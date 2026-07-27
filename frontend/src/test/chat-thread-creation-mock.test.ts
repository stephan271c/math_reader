import assert from "node:assert/strict";
import test from "node:test";

import type { ChatThreadWorkspaceStateUpdate } from "@/lib/api-client/types.gen";

import {
  ChatThreadCreateMockValidationError,
  normalizeChatThreadCreate,
  normalizedChatThreadCreateFingerprint,
} from "./chat-thread-creation-mock";

const documentA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1";
const documentB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb2";

const uuidSpellings = [
  ["canonical lowercase", (value: string) => value],
  ["canonical uppercase", (value: string) => value.toUpperCase()],
  ["compact hexadecimal", (value: string) => value.replaceAll("-", "")],
  ["braced canonical", (value: string) => `{${value}}`],
  ["UUID URN", (value: string) => `urn:uuid:${value}`],
] as const;

function workspacePayload(spellUuid: (value: string) => string) {
  return {
    activeDocumentId: spellUuid(documentA),
    openDocumentIds: [spellUuid(documentA), spellUuid(documentB)],
    pageByDocumentId: {
      [spellUuid(documentB)]: 4,
      [spellUuid(documentA)]: 2,
    },
  };
}

test("create fingerprints canonicalize backend-accepted UUID spellings in the complete workspace", () => {
  const canonical = normalizedChatThreadCreateFingerprint({
    title: "  Review   sources ",
    workspaceState: workspacePayload((value) => value),
  });

  for (const [label, spellUuid] of uuidSpellings) {
    assert.equal(
      normalizedChatThreadCreateFingerprint({
        title: "Review sources",
        workspaceState: workspacePayload(spellUuid),
      }),
      canonical,
      label,
    );
  }

  assert.equal(
    normalizedChatThreadCreateFingerprint({ title: "Review sources" }),
    normalizedChatThreadCreateFingerprint({
      title: "Review sources",
      workspaceState: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
      },
    }),
  );
});

test("create fingerprints canonicalize backend-accepted UUID bit patterns rejected by the uuid package", () => {
  const backendAcceptedUuid = "aaaaaaaa-aaaa-0aaa-0aaa-aaaaaaaaaaaa";
  const workspaceState = (documentId: string) => ({
    activeDocumentId: documentId,
    openDocumentIds: [documentId],
    pageByDocumentId: { [documentId]: 1 },
  });
  const canonical = normalizedChatThreadCreateFingerprint({
    title: "Reserved UUID bits",
    workspaceState: workspaceState(backendAcceptedUuid),
  });

  for (const [label, spellUuid] of uuidSpellings) {
    assert.equal(
      normalizedChatThreadCreateFingerprint({
        title: "Reserved UUID bits",
        workspaceState: workspaceState(spellUuid(backendAcceptedUuid)),
      }),
      canonical,
      label,
    );
  }
});

test("create fingerprints preserve semantic workspace and title differences", () => {
  const original = {
    title: "Review sources",
    workspaceState: {
      activeDocumentId: documentA,
      openDocumentIds: [documentA, documentB],
      pageByDocumentId: { [documentA]: 2 },
    },
  };

  assert.notEqual(
    normalizedChatThreadCreateFingerprint(original),
    normalizedChatThreadCreateFingerprint({
      ...original,
      workspaceState: {
        ...original.workspaceState,
        openDocumentIds: [documentB, documentA],
      },
    }),
  );
  assert.notEqual(
    normalizedChatThreadCreateFingerprint(original),
    normalizedChatThreadCreateFingerprint({
      ...original,
      workspaceState: {
        ...original.workspaceState,
        activeDocumentId: documentB,
      },
    }),
  );
  assert.notEqual(
    normalizedChatThreadCreateFingerprint(original),
    normalizedChatThreadCreateFingerprint({
      ...original,
      title: "Other title",
    }),
  );
  assert.notEqual(
    normalizedChatThreadCreateFingerprint(original),
    normalizedChatThreadCreateFingerprint({
      ...original,
      workspaceState: {
        ...original.workspaceState,
        pageByDocumentId: { [documentA]: 3 },
      },
    }),
  );
});

test("create normalization rejects impossible workspace relationships", () => {
  const invalidWorkspaceStates: ChatThreadWorkspaceStateUpdate[] = [
    {
      activeDocumentId: documentA,
      openDocumentIds: [documentA, `{${documentA}}`],
      pageByDocumentId: {},
    },
    {
      activeDocumentId: `urn:uuid:${documentB}`,
      openDocumentIds: [documentA.replaceAll("-", "")],
      pageByDocumentId: {},
    },
    {
      activeDocumentId: documentA,
      openDocumentIds: [`urn:uuid:${documentA}`],
      pageByDocumentId: { [documentB.replaceAll("-", "")]: 1 },
    },
  ];

  for (const workspaceState of invalidWorkspaceStates) {
    assert.throws(
      () => normalizeChatThreadCreate({ title: "Review", workspaceState }),
      ChatThreadCreateMockValidationError,
    );
  }
});

test("create normalization preserves intentionally synthetic fixture identifiers", () => {
  assert.deepEqual(
    normalizeChatThreadCreate({
      title: "Synthetic workspace",
      workspaceState: {
        activeDocumentId: "capture-2",
        openDocumentIds: ["capture-2"],
        pageByDocumentId: { "capture-2": 2 },
      },
    }),
    {
      title: "Synthetic workspace",
      workspaceState: {
        activeDocumentId: "capture-2",
        openDocumentIds: ["capture-2"],
        pageByDocumentId: { "capture-2": 2 },
      },
    },
  );
});
