import type { Page } from "@playwright/test";

import { installMockApi } from "./api-core";
import { chatAnchorHandlers } from "./sidebar-workflow/chat-anchors";
import { chatHandlers } from "./sidebar-workflow/chat";
import { documentHandlers } from "./sidebar-workflow/documents";
import { projectHandlers } from "./sidebar-workflow/projects";
import { statementHandlers } from "./sidebar-workflow/statements";
import {
  createSidebarWorkflowState,
  type SidebarWorkflowRequestLog,
} from "./sidebar-workflow/state";
import { threadHandlers } from "./sidebar-workflow/threads";

export {
  DOC_FAILED_ID,
  DOC_INDEXED_ID,
  DOC_STATEMENT_FAILED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  samplePdfBase64,
  THREAD_CREATED_ID,
  THREAD_FIRST_ID,
  type SidebarWorkflowRequestLog,
} from "./sidebar-workflow/state";

export async function setupSidebarWorkflowMocks(
  page: Page,
  options: { emptyProjects?: boolean } = {},
): Promise<SidebarWorkflowRequestLog> {
  const state = createSidebarWorkflowState();
  if (options.emptyProjects) {
    state.documentsByProject = {};
    state.knownDocumentIds = new Set();
    state.projects = [];
    state.threadsByProject = {};
  }

  await installMockApi(page, [
    ...projectHandlers(state),
    ...documentHandlers(state),
    ...threadHandlers(state),
    ...chatHandlers(state),
    ...chatAnchorHandlers(state),
    ...statementHandlers(state),
  ]);

  return state.log;
}
