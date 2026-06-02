import type { ChatRunContext, CurrentPdfPageContext } from "./chat-scope";

export interface ChatPdfContextSnapshot {
  currentPdfName: string | null;
  currentPdfDocumentId: string | null;
  currentPdfPage: CurrentPdfPageContext | null;
}

export interface ChatPdfContextDelta {
  context: ChatRunContext;
  nextSnapshot: ChatPdfContextSnapshot;
}

export function buildChatRunContextWithPdfDelta(
  context: ChatRunContext,
  previousSnapshot: ChatPdfContextSnapshot | null | undefined,
): ChatPdfContextDelta {
  const nextSnapshot = snapshotFromRunContext(context);
  const deltaContext: ChatRunContext = {
    ...context,
    currentPdfName: undefined,
    currentPdfDocumentId: undefined,
    currentPdfPage: undefined,
  };

  if (
    previousSnapshot === null ||
    previousSnapshot === undefined ||
    previousSnapshot.currentPdfName !== nextSnapshot.currentPdfName
  ) {
    deltaContext.currentPdfName = nextSnapshot.currentPdfName;
  }
  if (
    previousSnapshot === null ||
    previousSnapshot === undefined ||
    previousSnapshot.currentPdfDocumentId !== nextSnapshot.currentPdfDocumentId
  ) {
    deltaContext.currentPdfDocumentId = nextSnapshot.currentPdfDocumentId;
  }
  if (
    previousSnapshot === null ||
    previousSnapshot === undefined ||
    !sameCurrentPdfPage(
      previousSnapshot.currentPdfPage,
      nextSnapshot.currentPdfPage,
    )
  ) {
    deltaContext.currentPdfPage = nextSnapshot.currentPdfPage;
  }

  return { context: deltaContext, nextSnapshot };
}

export function snapshotFromRunContext(
  context: ChatRunContext,
): ChatPdfContextSnapshot {
  return {
    currentPdfName: context.currentPdfName ?? null,
    currentPdfDocumentId: context.currentPdfDocumentId ?? null,
    currentPdfPage: context.currentPdfPage ?? null,
  };
}

function sameCurrentPdfPage(
  left: CurrentPdfPageContext | null,
  right: CurrentPdfPageContext | null,
): boolean {
  if (left === right) {
    return true;
  }
  if (left === null || right === null) {
    return false;
  }
  return (
    left.document_id === right.document_id &&
    left.page_index === right.page_index &&
    left.page_number === right.page_number
  );
}
