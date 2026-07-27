import { parse as parseUuid, stringify as stringifyUuid } from "uuid";

import type {
  ChatThreadCreate,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";

export type NormalizedChatThreadCreate = Readonly<{
  title: string;
  workspaceState: ChatThreadWorkspaceStateUpdate;
}>;

export class ChatThreadCreateMockValidationError extends Error {}

function canonicalUuid(value: string): string {
  let parseableValue = value;
  if (parseableValue.startsWith("urn:uuid:")) {
    parseableValue = parseableValue.slice("urn:uuid:".length);
  }
  if (parseableValue.startsWith("{") && parseableValue.endsWith("}")) {
    parseableValue = parseableValue.slice(1, -1);
  }
  if (/^[0-9a-fA-F]{32}$/.test(parseableValue)) {
    parseableValue = [
      parseableValue.slice(0, 8),
      parseableValue.slice(8, 12),
      parseableValue.slice(12, 16),
      parseableValue.slice(16, 20),
      parseableValue.slice(20),
    ].join("-");
  }

  try {
    return stringifyUuid(parseUuid(parseableValue));
  } catch {
    if (
      /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/.test(
        parseableValue,
      )
    ) {
      // Pydantic accepts correctly shaped UUIDs whose version or variant bits
      // are outside the narrower set recognized by the uuid package.
      return parseableValue.toLowerCase();
    }
    // The browser mock owns only idempotency-relevant canonicalization and the
    // narrow destructive relationships below, not the full Pydantic schema.
    return value;
  }
}

export function normalizeChatThreadCreate(
  payload: ChatThreadCreate,
): NormalizedChatThreadCreate {
  const workspaceState = payload.workspaceState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
  };
  const openDocumentIds = workspaceState.openDocumentIds.map(canonicalUuid);
  const openDocumentIdSet = new Set(openDocumentIds);
  if (openDocumentIdSet.size !== openDocumentIds.length) {
    throw new ChatThreadCreateMockValidationError(
      "openDocumentIds must not contain duplicates.",
    );
  }

  const activeDocumentId =
    workspaceState.activeDocumentId === null
      ? null
      : canonicalUuid(workspaceState.activeDocumentId);
  if (activeDocumentId !== null && !openDocumentIdSet.has(activeDocumentId)) {
    throw new ChatThreadCreateMockValidationError(
      "activeDocumentId must be one of openDocumentIds.",
    );
  }

  const pageByDocumentId = Object.fromEntries(
    Object.entries(workspaceState.pageByDocumentId)
      .map(([documentId, page]) => [canonicalUuid(documentId), page] as const)
      .sort(([left], [right]) => left.localeCompare(right)),
  );
  const unopenedPageDocumentIds = Object.keys(pageByDocumentId).filter(
    (documentId) => !openDocumentIdSet.has(documentId),
  );
  if (unopenedPageDocumentIds.length > 0) {
    throw new ChatThreadCreateMockValidationError(
      "pageByDocumentId keys must be in openDocumentIds.",
    );
  }

  return {
    title: payload.title.trim().split(/\s+/).join(" "),
    workspaceState: {
      activeDocumentId,
      openDocumentIds,
      pageByDocumentId,
    },
  };
}

export function chatThreadCreationOperationKey(
  projectId: string,
  idempotencyKey: string,
): string {
  return `${projectId}\u0000${idempotencyKey}`;
}

export function normalizedChatThreadCreateFingerprint(
  payload: ChatThreadCreate,
): string {
  return JSON.stringify(normalizeChatThreadCreate(payload));
}
