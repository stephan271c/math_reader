import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ChatModelSelection } from "./runtime/chat-model-selection";
import { ChatModelPicker } from "./chat-composer";

const route = {
  credentialId: "credential-one",
  modelId: "glm-5-2",
  providerId: "provider-one",
};

function selection(
  overrides: Partial<ChatModelSelection> = {},
): ChatModelSelection {
  const option = {
    available: true,
    credentialId: route.credentialId,
    credentialLabel: "Research account",
    discoverySupported: true,
    key: "provider-one:credential-one:glm-5-2",
    modelName: "GLM 5.2",
    providerId: route.providerId,
    providerName: "Zhipu AI",
    route,
  };
  return {
    error: false,
    isLoading: false,
    isLocked: false,
    options: [
      option,
      {
        ...option,
        available: false,
        key: "provider-one:credential-one:old-model",
        modelName: "Old model",
      },
    ],
    refresh: async () => undefined,
    select: () => undefined,
    selected: option,
    ...overrides,
  };
}

test("compact model picker is searchable and exposes unavailable state", async () => {
  const user = userEvent.setup();
  const view = render(<ChatModelPicker selection={selection()} />);

  const trigger = view.getByRole("button", { name: /GLM 5.2/ });
  assert.equal(trigger.getAttribute("aria-haspopup"), "dialog");
  await user.click(trigger);
  assert.ok(view.getByText("Zhipu AI · Research account"));
  assert.equal(
    view.getByRole("option", { name: /Old model/ }).getAttribute("disabled"),
    "",
  );

  await user.type(view.getByRole("textbox", { name: "Search models" }), "old");
  assert.equal(view.queryByRole("option", { name: /GLM 5.2/ }), null);
  assert.ok(view.getByRole("button", { name: "Manage connections…" }));
  assert.ok(view.getByRole("button", { name: "Refresh Zhipu AI models" }));
});

test("model picker cannot open while the thread owns active work", async () => {
  const user = userEvent.setup();
  const view = render(
    <ChatModelPicker selection={selection({ isLocked: true })} />,
  );
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });
  assert.equal(trigger.getAttribute("disabled"), "");
  await user.click(trigger);
  assert.equal(view.queryByRole("dialog"), null);
});
