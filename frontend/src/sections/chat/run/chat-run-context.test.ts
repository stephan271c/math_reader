import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { render } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat/scope";
import { useChatRunContext } from "./chat-run-context";

test("chat run context owns settings and selections but no reader snapshot", () => {
  let buildCurrentRunContext: (() => ChatRunContext) | undefined;

  function Consumer() {
    buildCurrentRunContext = useChatRunContext({
      projectId: "project-1",
    }).buildCurrentRunContext;
    return null;
  }

  render(createElement(Consumer));
  assert.ok(buildCurrentRunContext);
  const context = buildCurrentRunContext();
  assert.deepEqual(context, {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    project_id: "project-1",
    selections: [],
  });
  assert.equal("currentPdfName" in context, false);
  assert.equal("currentPdfDocumentId" in context, false);
  assert.equal("currentPdfPage" in context, false);
});
