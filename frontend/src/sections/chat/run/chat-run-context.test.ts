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
    buildCurrentRunContext = useChatRunContext().buildCurrentRunContext;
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
    selections: [],
  });
  assert.equal("project_id" in context, false);
  assert.equal("currentPdfName" in context, false);
  assert.equal("currentPdfDocumentId" in context, false);
  assert.equal("currentPdfPage" in context, false);
});
