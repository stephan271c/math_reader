import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { type ReactNode, useEffect, useState } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ReaderWorkspaceShell } from "./reader-workspace-shell";

function ReaderWorkspaceShellHarness({
  chat,
  center,
  navigation,
  onAdjustLeftPanelWidth = () => {},
  onAdjustRightPanelWidth = () => {},
  onChatMount = () => {},
  onNavigationMount = () => {},
}: {
  chat?: ReactNode;
  center?: ReactNode;
  navigation?: ReactNode;
  onAdjustLeftPanelWidth?: (delta: number) => void;
  onAdjustRightPanelWidth?: (delta: number) => void;
  onChatMount?: () => void;
  onNavigationMount?: () => void;
}) {
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);

  return (
    <ReaderWorkspaceShell
      center={center ?? <div data-testid="center-owner">PDF center</div>}
      chat={chat ?? <ChatOwner onMount={onChatMount} />}
      leftPanelCollapsed={leftPanelCollapsed}
      navigation={
        navigation ?? (
          <>
            <NavigationOwner onMount={onNavigationMount} />
            <button
              type="button"
              aria-label="Collapse navigation panel"
              onClick={() => setLeftPanelCollapsed(true)}
            />
          </>
        )
      }
      resizingTarget={null}
      onAdjustLeftPanelWidth={onAdjustLeftPanelWidth}
      onAdjustRightPanelWidth={onAdjustRightPanelWidth}
      onExpandNavigation={() => setLeftPanelCollapsed(false)}
      onStartResize={() => {}}
    />
  );
}

function ChatOwner({ onMount }: { onMount: () => void }) {
  useEffect(() => {
    onMount();
  }, [onMount]);

  return <div data-testid="chat-owner">Chat owner</div>;
}

function NavigationOwner({ onMount }: { onMount: () => void }) {
  useEffect(() => {
    onMount();
  }, [onMount]);

  return <div data-testid="navigation-owner">Navigation owner</div>;
}

test("reader workspace shell renders the desktop owners and resize controls", () => {
  let chatMounts = 0;
  let navigationMounts = 0;
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {
        chatMounts += 1;
      }}
      onNavigationMount={() => {
        navigationMounts += 1;
      }}
    />,
  );

  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("center-owner").length, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);
  assert.equal(view.queryAllByTestId("chat-owner").length, 1);
  assert.ok(view.getByRole("separator", { name: "Resize navigation panel" }));
  assert.ok(view.getByRole("separator", { name: "Resize chat panel" }));
  assert.equal(view.queryAllByRole("dialog", { name: "Navigation" }).length, 0);
  assert.equal(view.queryAllByRole("dialog", { name: "Chat" }).length, 0);
});

test("reader workspace shell collapses and expands navigation without remounting owners", async () => {
  const user = userEvent.setup();
  let chatMounts = 0;
  let navigationMounts = 0;
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {
        chatMounts += 1;
      }}
      onNavigationMount={() => {
        navigationMounts += 1;
      }}
    />,
  );

  await user.click(
    view.getByRole("button", { name: "Collapse navigation panel" }),
  );

  assert.ok(view.getByRole("button", { name: "Open navigation panel" }));
  assert.equal(
    view.queryAllByRole("separator", { name: "Resize navigation panel" })
      .length,
    0,
  );
  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);

  await user.click(view.getByRole("button", { name: "Open navigation panel" }));

  assert.ok(view.getByRole("button", { name: "Collapse navigation panel" }));
  assert.ok(view.getByRole("separator", { name: "Resize navigation panel" }));
  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
});

test("reader workspace shell resize controls apply keyboard deltas", async () => {
  const user = userEvent.setup();
  const leftDeltas: number[] = [];
  const rightDeltas: number[] = [];
  const view = render(
    <ReaderWorkspaceShellHarness
      onAdjustLeftPanelWidth={(delta) => leftDeltas.push(delta)}
      onAdjustRightPanelWidth={(delta) => rightDeltas.push(delta)}
    />,
  );

  view.getByRole("separator", { name: "Resize navigation panel" }).focus();
  await user.keyboard("{ArrowLeft}{ArrowRight}");

  view.getByRole("separator", { name: "Resize chat panel" }).focus();
  await user.keyboard("{ArrowLeft}{ArrowRight}");

  assert.deepEqual(leftDeltas, [-16, 16]);
  assert.deepEqual(rightDeltas, [16, -16]);
});
