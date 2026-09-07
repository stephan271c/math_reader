import type { Page } from "@playwright/test";

import { installIdleChatObservationMock, installMockApi } from "./api-core";
import { chatAnchorHandlers } from "./sidebar-workflow/chat-anchors";
import { chatHandlers } from "./sidebar-workflow/chat";
import { seedChatAnnotationHistory } from "./sidebar-workflow/chat-annotations";
import { documentHandlers } from "./sidebar-workflow/documents";
import { projectHandlers } from "./sidebar-workflow/projects";
import { settingsHandlers } from "./sidebar-workflow/settings";
import { statementHandlers } from "./sidebar-workflow/statements";
import {
  createSidebarWorkflowState,
  seedCompletedDisclosureHistory,
  seedOlderSecondThreadSelection,
  type SidebarWorkflowRequestLog,
} from "./sidebar-workflow/state";
import type { ThreadSelectionHighlightRead } from "../../src/lib/api-client/types.gen";
import { threadHandlers } from "./sidebar-workflow/threads";

export {
  DOC_ARXIV_ID,
  DOC_FAILED_ID,
  DOC_INDEXED_ID,
  DOC_SECOND_ID,
  DOC_STATEMENT_FAILED_ID,
  DOC_UPLOADED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  samplePdfBase64,
  THREAD_FIRST_ID,
  THREAD_SECOND_ID,
  type SidebarWorkflowRequestLog,
} from "./sidebar-workflow/state";

export async function setupSidebarWorkflowMocks(
  page: Page,
  options: {
    chatAnnotationHistory?: boolean;
    completedDisclosure?: boolean;
    delayedSubmit?: Readonly<{
      text: string;
      until: Promise<void>;
    }>;
    emptyProjects?: boolean;
    includeThreadRead?: boolean;
    loseFirstCreateResponse?: boolean;
    olderSecondThreadSelection?: Readonly<{
      documentId: string;
      highlight: ThreadSelectionHighlightRead;
      text: string;
    }>;
    withoutInitialAnchors?: boolean;
  } = {},
): Promise<SidebarWorkflowRequestLog> {
  const state = createSidebarWorkflowState();
  if (options.chatAnnotationHistory) {
    seedChatAnnotationHistory(state);
  }
  if (options.completedDisclosure) {
    seedCompletedDisclosureHistory(state);
  }
  if (options.olderSecondThreadSelection) {
    seedOlderSecondThreadSelection(state, options.olderSecondThreadSelection);
  }
  if (options.withoutInitialAnchors) {
    state.anchorsByDocument = {};
  }
  if (options.emptyProjects) {
    state.anchorsByDocument = {};
    state.documentsByProject = {};
    state.knownDocumentIds = new Set();
    state.projects = [];
    state.threadsByProject = {};
  }
  for (const thread of Object.values(state.threadsByProject).flatMap(
    (threads) => threads ?? [],
  )) {
    state.canonicalRevisionsByThread[thread.id] ??= 2;
  }
  await installIdleChatObservationMock(
    page,
    state.canonicalRevisionsByThread,
    state.runningThreadIds,
  );

  await installMockApi(
    page,
    [
      ...projectHandlers(state),
      ...documentHandlers(state),
      ...threadHandlers(state, {
        includeThreadRead: options.includeThreadRead,
        loseFirstCreateResponse: options.loseFirstCreateResponse,
      }),
      ...chatHandlers(state, {
        delayedSubmit: options.delayedSubmit,
      }),
      ...chatAnchorHandlers(state),
      ...statementHandlers(state),
      ...settingsHandlers(),
    ],
    undefined,
  );

  return state.log;
}
