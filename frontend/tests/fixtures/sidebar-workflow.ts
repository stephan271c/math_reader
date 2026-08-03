import type { Page } from "@playwright/test";

import { installIdleChatObservationMock, installMockApi } from "./api-core";
import { chatAnchorHandlers } from "./sidebar-workflow/chat-anchors";
import { chatHandlers } from "./sidebar-workflow/chat";
import { documentHandlers } from "./sidebar-workflow/documents";
import { projectHandlers } from "./sidebar-workflow/projects";
import { settingsHandlers } from "./sidebar-workflow/settings";
import { statementHandlers } from "./sidebar-workflow/statements";
import {
  createSidebarWorkflowState,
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
    apiOrigin?: string;
    delayedSubmit?: Readonly<{
      text: string;
      until: Promise<void>;
    }>;
    emptyProjects?: boolean;
    failFirstSubmitText?: string;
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
  await installIdleChatObservationMock(
    page,
    Object.fromEntries(
      Object.values(state.threadsByProject)
        .flatMap((threads) => threads ?? [])
        .map((thread) => [thread.id, 2]),
    ),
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
        failFirstSubmitText: options.failFirstSubmitText,
      }),
      ...chatAnchorHandlers(state),
      ...statementHandlers(state),
      ...settingsHandlers(),
    ],
    undefined,
    options.apiOrigin,
  );

  return state.log;
}
