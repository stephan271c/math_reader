import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import {
  useProjectActionRequestToken,
  type ProjectActionRequestToken,
} from "@/sections/navigation/use-project-action-request-token";

type TokenControls = ReturnType<typeof useProjectActionRequestToken>;

function renderTokenHarness() {
  const controls: { current?: TokenControls } = {};

  function Harness() {
    controls.current = useProjectActionRequestToken();
    return null;
  }

  render(createElement(Harness));
  assert.ok(controls.current);
  return controls as { current: TokenControls };
}

test("project action request token tracks only the latest request identity", () => {
  const controls = renderTokenHarness();
  let firstToken: ProjectActionRequestToken | undefined;
  let secondToken: ProjectActionRequestToken | undefined;

  assert.equal(controls.current.pending, false);
  assert.equal(controls.current.hasCurrent(), false);

  act(() => {
    firstToken = controls.current.begin({
      apiUrl: "http://api-a.test",
      projectId: "project-1",
    });
  });

  assert.ok(firstToken);
  assert.equal(Object.isFrozen(firstToken), true);
  assert.deepEqual(firstToken, {
    apiUrl: "http://api-a.test",
    projectId: "project-1",
  });
  assert.equal(controls.current.pending, true);
  assert.equal(controls.current.hasCurrent(), true);
  assert.equal(controls.current.isCurrent(firstToken), true);

  act(() => {
    secondToken = controls.current.begin({
      apiUrl: "http://api-a.test",
      projectId: "project-2",
    });
  });

  assert.ok(secondToken);
  assert.equal(controls.current.pending, true);
  assert.equal(controls.current.isCurrent(firstToken), false);
  assert.equal(controls.current.isCurrent(secondToken), true);

  act(() => {
    controls.current.clear();
  });

  assert.equal(controls.current.pending, false);
  assert.equal(controls.current.hasCurrent(), false);
  assert.equal(controls.current.isCurrent(secondToken), false);
});
