import {
  createPendingSelection,
  pendingSelectionDocumentTitle,
  type PendingSelection,
} from "@/lib/chat/scope";
import type {
  ActiveSelectionRequest,
  ChatAssistantHistoryMessageRead,
  PublicChatSelection,
} from "@/lib/api-client/types.gen";

type Assert<T extends true> = T;

type ViewerPendingSelectionIdentity = Extract<
  PendingSelection["identity"],
  { type: "viewer" }
>;

type BackendPendingSelectionIdentity = Extract<
  PendingSelection["identity"],
  { type: "backend" }
>;

type _ViewerPendingSelectionIdentityOnlyHasLocalKeys = Assert<
  Exclude<
    keyof ViewerPendingSelectionIdentity,
    "type" | "viewerDocumentId"
  > extends never
    ? true
    : false
>;

type _BackendPendingSelectionIdentityOnlyHasLocalKeys = Assert<
  Exclude<
    keyof BackendPendingSelectionIdentity,
    "type" | "backendDocumentId" | "viewerDocumentId"
  > extends never
    ? true
    : false
>;

const pendingSelection: PendingSelection = createPendingSelection({
  identity: {
    type: "viewer",
    viewerDocumentId: "viewer-doc",
  },
  pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
  text: "Selected text",
});

void pendingSelection;

type ApiSelectionWithPendingIdentity = Pick<
  ActiveSelectionRequest,
  "document_id" | "pages" | "text"
> & {
  identity: PendingSelection["identity"];
};

type _ApiSelectionWithPendingIdentityStillHasDocumentId = Assert<
  "document_id" extends keyof ApiSelectionWithPendingIdentity ? true : false
>;
type _ApiSelectionHasNoDocumentTitle = Assert<
  "document_title" extends keyof ActiveSelectionRequest ? false : true
>;
type _HistoricalSelectionHasRequiredNullableTitle = Assert<
  PublicChatSelection extends { document_title: string | null } ? true : false
>;
type _AssistantHistoryHasNoDuration = Assert<
  "duration_seconds" extends keyof ChatAssistantHistoryMessageRead
    ? false
    : true
>;

if (false) {
  const mixedApiSelectionWithPendingIdentity: ApiSelectionWithPendingIdentity =
    {
      document_id: "api-doc",
      identity: {
        type: "backend",
        backendDocumentId: "backend-doc",
        viewerDocumentId: "viewer-doc",
      },
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selected text",
    };

  // @ts-expect-error API selection plus pending identity is not local state.
  const mixedPendingSelection: PendingSelection =
    mixedApiSelectionWithPendingIdentity;

  void mixedPendingSelection;

  const mixedPendingSelectionFromFactory =
    // @ts-expect-error pending selection factory rejects API document_id.
    createPendingSelection(mixedApiSelectionWithPendingIdentity);

  void mixedPendingSelectionFromFactory;

  // @ts-expect-error pending title helper only accepts local pending state.
  pendingSelectionDocumentTitle(mixedApiSelectionWithPendingIdentity);
}

export {};
