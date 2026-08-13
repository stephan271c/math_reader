import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";
import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type {
  ChatModelOption,
  ChatModelSelection,
} from "./runtime/chat-model-selection";
import { ChatModelPicker } from "./chat-composer";

const primaryRoute = {
  credentialId: "credential-one",
  modelId: "glm-5-2",
  providerId: "provider-one",
};

function option(overrides: Partial<ChatModelOption> = {}): ChatModelOption {
  return {
    available: true,
    credentialId: primaryRoute.credentialId,
    credentialLabel: "Research account",
    discoverySupported: true,
    key: "provider-one:credential-one:glm-5-2",
    modelName: "GLM 5.2",
    providerId: primaryRoute.providerId,
    providerName: "Zhipu AI",
    route: primaryRoute,
    ...overrides,
  };
}

function selection(
  overrides: Partial<ChatModelSelection> = {},
): ChatModelSelection {
  const selected = option();
  return {
    error: false,
    isLoading: false,
    isLocked: false,
    options: [
      selected,
      option({
        available: false,
        key: "provider-one:credential-one:old-model",
        modelName: "Old model",
      }),
      option({
        credentialId: "credential-two",
        credentialLabel: "Production account",
        discoverySupported: false,
        key: "provider-two:credential-two:other-model",
        modelName: "Other model",
        providerId: "provider-two",
        providerName: "Other Provider",
        route: {
          credentialId: "credential-two",
          modelId: "other-model",
          providerId: "provider-two",
        },
      }),
      option({
        credentialId: "credential-duplicate-label",
        credentialLabel: "Research account",
        discoverySupported: false,
        key: "provider-duplicate-label:credential-duplicate-label:duplicate-model",
        modelName: "Duplicate-label model",
        providerId: "provider-duplicate-label",
        providerName: "Zhipu AI",
        route: {
          credentialId: "credential-duplicate-label",
          modelId: "duplicate-model",
          providerId: "provider-duplicate-label",
        },
      }),
    ],
    refresh: async () => undefined,
    select: () => undefined,
    selected,
    ...overrides,
  };
}

test("model picker searches grouped options and announces unavailable models", async () => {
  const user = userEvent.setup();
  const view = render(<ChatModelPicker selection={selection()} />);
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });

  assert.equal(trigger.getAttribute("aria-haspopup"), "dialog");
  assert.equal(trigger.getAttribute("aria-expanded"), "false");
  await user.click(trigger);
  assert.equal(trigger.getAttribute("aria-expanded"), "true");
  assert.ok(trigger.getAttribute("aria-controls"));

  const controlledPopup = document.getElementById(
    trigger.getAttribute("aria-controls")!,
  );
  assert.equal(controlledPopup?.getAttribute("role"), "dialog");
  const dialog = view.getByRole("dialog", { name: "Choose a chat model" });
  const search = view.getByRole("textbox", { name: "Search models" });
  await waitFor(() => assert.equal(document.activeElement, search));
  const listbox = view.getByRole("listbox", {
    name: "Available chat models",
  });
  const unavailable = view.getByRole("option", { name: /Old model/ });
  assert.equal(unavailable.getAttribute("aria-disabled"), "true");
  const unavailableGroup = unavailable.closest('[role="group"]');
  const unavailableGroupLabelId = unavailableGroup?.getAttribute(
    "aria-labelledby",
  );
  assert.equal(
    document.getElementById(unavailableGroupLabelId ?? "")?.textContent?.trim(),
    "Zhipu AI · Research account",
  );
  const groupLabelIds = within(listbox).getAllByRole("group").map((group) => {
    assert.equal(
      group.querySelectorAll('button:not([role="option"])').length,
      0,
    );
    assert.ok(group.querySelectorAll('[role="option"]').length > 0);
    return group.getAttribute("aria-labelledby");
  });
  assert.equal(new Set(groupLabelIds).size, groupLabelIds.length);

  const refresh = view.getByRole("button", {
    name: "Refresh Zhipu AI models",
  });
  const manage = view.getByRole("button", { name: "Manage connections…" });
  assert.ok(dialog.contains(refresh));
  assert.ok(dialog.contains(manage));
  assert.equal(listbox.contains(refresh), false);
  assert.equal(listbox.contains(manage), false);

  let refreshReached = false;
  let manageReached = false;
  for (let index = 0; index < 8; index += 1) {
    await user.tab();
    refreshReached ||= document.activeElement === refresh;
    manageReached ||= document.activeElement === manage;
  }
  assert.equal(refreshReached, true);
  assert.equal(manageReached, true);

  act(() => search.focus());
  await user.type(search, "old");
  assert.equal(view.queryByRole("option", { name: /GLM 5.2/ }), null);
  assert.ok(view.getByRole("button", { name: "Manage connections…" }));
  assert.ok(view.getByRole("button", { name: "Refresh Zhipu AI models" }));
  await user.keyboard("[Escape]");
  await waitFor(() => assert.equal(view.queryByRole("listbox"), null));
  view.unmount();
});

test("model picker arrows through enabled options and Enter selects", async () => {
  const selectedKeys: string[] = [];
  const user = userEvent.setup();
  const view = render(
    <ChatModelPicker
      selection={selection({ select: (key) => selectedKeys.push(key) })}
    />,
  );
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });

  act(() => trigger.focus());
  await user.keyboard("[Enter]");
  const search = view.getByRole("textbox", { name: "Search models" });
  await waitFor(() => assert.equal(document.activeElement, search));

  await user.keyboard("[ArrowDown]");
  const first = view.getByRole("option", { name: "GLM 5.2" });
  assert.equal(document.activeElement, first);
  await user.keyboard("[ArrowDown]");
  const other = view.getByRole("option", { name: "Other model" });
  assert.equal(document.activeElement, other);
  await user.keyboard("[Enter]");

  assert.deepEqual(selectedKeys, ["provider-two:credential-two:other-model"]);
  await waitFor(() => {
    assert.equal(view.queryByRole("listbox"), null);
    assert.equal(document.activeElement, trigger);
  });
});

test("model picker closes on Escape and returns focus", async () => {
  const user = userEvent.setup();
  const view = render(<ChatModelPicker selection={selection()} />);
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });

  await user.click(trigger);
  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryByRole("listbox"), null);
    assert.equal(document.activeElement, trigger);
  });
});

test("model picker closes on outside interaction", async () => {
  const user = userEvent.setup();
  const view = render(<ChatModelPicker selection={selection()} />);
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });
  const outside = document.createElement("button");
  outside.textContent = "Outside";
  document.body.append(outside);

  await user.click(trigger);
  await user.click(outside);
  await waitFor(() => assert.equal(view.queryByRole("listbox"), null));
  outside.remove();
});

test("model picker closes and disables when activity locks while open", async () => {
  const user = userEvent.setup();
  const unlocked = selection();
  const view = render(<ChatModelPicker selection={unlocked} />);
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });

  await user.click(trigger);
  assert.ok(view.getByRole("listbox", { name: "Available chat models" }));
  view.rerender(
    <ChatModelPicker selection={{ ...unlocked, isLocked: true }} />,
  );

  await waitFor(() => {
    assert.equal(view.queryByRole("listbox"), null);
    assert.equal(trigger.getAttribute("disabled"), "");
  });
  await user.click(trigger);
  assert.equal(view.queryByRole("listbox"), null);
});
