import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";
import { render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type {
  ChatModelOption,
  ChatModelSelection,
} from "./runtime/chat-model-selection";
import { ChatModelPicker, ChatReasoningPicker } from "./chat-composer";

const primaryRoute = {
  modelId: "glm-5-2",
  providerId: "provider-one",
};

function option(overrides: Partial<ChatModelOption> = {}): ChatModelOption {
  return {
    available: true,
    key: "provider-one:glm-5-2",
    modelName: "GLM 5.2",
    providerId: primaryRoute.providerId,
    providerName: "Zhipu AI",
    reasoningControl: null,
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
        key: "provider-one:old-model",
        modelName: "Old model",
      }),
      option({
        key: "provider-two:other-model",
        modelName: "Other model",
        providerId: "provider-two",
        providerName: "Other Provider",
        route: {
          modelId: "other-model",
          providerId: "provider-two",
        },
      }),
      option({
        key: "provider-duplicate-label:duplicate-model",
        modelName: "Duplicate-label model",
        providerId: "provider-duplicate-label",
        providerName: "Zhipu AI",
        route: {
          modelId: "duplicate-model",
          providerId: "provider-duplicate-label",
        },
      }),
    ],
    refetch: async () => undefined,
    reasoningEffort: null,
    select: () => undefined,
    selectReasoningEffort: () => undefined,
    selected,
    ...overrides,
  };
}

test("reasoning picker follows the selected model's control", async () => {
  const selectedEfforts: string[] = [];
  const user = userEvent.setup();
  const reasoningControl: NonNullable<ChatModelOption["reasoningControl"]> = {
    default: "medium",
    kind: "effort",
    options: ["none", "minimal", "medium", "high"],
  };
  const selected = option({ reasoningControl });
  const view = render(
    <ChatReasoningPicker
      selection={selection({
        options: [selected],
        reasoningEffort: "medium",
        selected,
        selectReasoningEffort: (effort) => selectedEfforts.push(effort),
      })}
    />,
  );

  const effort = view.getByRole("combobox", { name: "Reasoning effort" });
  assert.deepEqual(
    within(effort)
      .getAllByRole("option")
      .map((item) => item.textContent),
    ["None", "Minimal", "Medium", "High"],
  );
  await user.selectOptions(effort, "high");
  assert.deepEqual(selectedEfforts, ["high"]);

  view.rerender(
    <ChatReasoningPicker
      selection={selection({
        options: [
          option({
            reasoningControl: {
              default: "default",
              kind: "toggle",
              options: ["none", "default"],
            },
          }),
        ],
        reasoningEffort: "default",
        selected: option({
          reasoningControl: {
            default: "default",
            kind: "toggle",
            options: ["none", "default"],
          },
        }),
      })}
    />,
  );
  const thinking = view.getByRole("combobox", { name: "Thinking" });
  assert.deepEqual(
    within(thinking)
      .getAllByRole("option")
      .map((item) => item.textContent),
    ["Off", "On"],
  );
});

test("model picker refetches its cached catalog and groups options by provider", async () => {
  let refetchCount = 0;
  const user = userEvent.setup();
  const view = render(
    <ChatModelPicker
      selection={selection({ refetch: async () => void (refetchCount += 1) })}
    />,
  );
  const trigger = view.getByRole("button", { name: /GLM 5.2/ });

  assert.equal(trigger.getAttribute("aria-haspopup"), "dialog");
  assert.equal(trigger.getAttribute("aria-expanded"), "false");
  await user.click(trigger);
  assert.equal(refetchCount, 1);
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
  const unavailableGroupLabelId =
    unavailableGroup?.getAttribute("aria-labelledby");
  assert.equal(
    document.getElementById(unavailableGroupLabelId ?? "")?.textContent?.trim(),
    "Zhipu AI",
  );
  const groupLabelIds = within(listbox)
    .getAllByRole("group")
    .map((group) => {
      assert.equal(
        group.querySelectorAll('button:not([role="option"])').length,
        0,
      );
      assert.ok(group.querySelectorAll('[role="option"]').length > 0);
      return group.getAttribute("aria-labelledby");
    });
  assert.equal(new Set(groupLabelIds).size, groupLabelIds.length);

  const manage = view.getByRole("button", { name: "Manage connections…" });
  assert.ok(dialog.contains(manage));
  assert.equal(listbox.contains(manage), false);
  assert.equal(view.queryByText(/Refresh .* models/), null);

  let manageReached = false;
  for (let index = 0; index < 8; index += 1) {
    await user.tab();
    manageReached ||= document.activeElement === manage;
  }
  assert.equal(manageReached, true);

  act(() => search.focus());
  await user.type(search, "old");
  assert.equal(view.queryByRole("option", { name: /GLM 5.2/ }), null);
  assert.ok(view.getByRole("button", { name: "Manage connections…" }));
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

  assert.deepEqual(selectedKeys, ["provider-two:other-model"]);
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
