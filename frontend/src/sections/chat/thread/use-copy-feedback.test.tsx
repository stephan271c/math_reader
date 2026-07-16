import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";
import { render } from "@testing-library/react";

import { useCopyFeedback } from "./use-copy-feedback";

type CopyFeedback = ReturnType<typeof useCopyFeedback>;

function installClipboard(writeText: (value: string) => Promise<void>) {
  const originalDescriptor = Object.getOwnPropertyDescriptor(
    navigator,
    "clipboard",
  );
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  });
  return () => {
    if (originalDescriptor) {
      Object.defineProperty(navigator, "clipboard", originalDescriptor);
    } else {
      delete (navigator as { clipboard?: Clipboard }).clipboard;
    }
  };
}

function installControlledTimers() {
  const originalSetTimeout = window.setTimeout;
  const originalClearTimeout = window.clearTimeout;
  let nextTimerId = 1;
  const timers = new Map<number, () => void>();
  const clearedTimerIds: number[] = [];
  const scheduledTimeouts: Array<number | undefined> = [];

  window.setTimeout = ((
    handler: TimerHandler,
    _timeout?: number,
    ...args: unknown[]
  ) => {
    assert.equal(typeof handler, "function");
    const timerHandler = handler as (...handlerArgs: unknown[]) => void;
    const timerId = nextTimerId;
    nextTimerId += 1;
    scheduledTimeouts.push(_timeout);
    timers.set(timerId, () => timerHandler(...args));
    return timerId;
  }) as typeof window.setTimeout;
  window.clearTimeout = ((timerId: number | undefined) => {
    if (timerId === undefined) return;
    clearedTimerIds.push(timerId);
    timers.delete(timerId);
  }) as typeof window.clearTimeout;

  return {
    clearedTimerIds,
    pendingTimerIds: () => [...timers.keys()],
    restore() {
      window.setTimeout = originalSetTimeout;
      window.clearTimeout = originalClearTimeout;
    },
    run(timerId: number) {
      const timer = timers.get(timerId);
      assert.ok(timer);
      timers.delete(timerId);
      timer();
    },
    scheduledTimeouts,
  };
}

function renderCopyFeedback(copiedDuration = 2000) {
  let feedback: CopyFeedback | null = null;

  function Probe() {
    feedback = useCopyFeedback(copiedDuration);
    return <span>{feedback.isCopied ? "copied" : "idle"}</span>;
  }

  const view = render(<Probe />);
  return {
    feedback: () => {
      assert.ok(feedback);
      return feedback;
    },
    view,
  };
}

test("successful copies replace the reset timer and later reset feedback", async () => {
  const writes: string[] = [];
  const restoreClipboard = installClipboard(async (value) => {
    writes.push(value);
  });
  const timers = installControlledTimers();

  try {
    const { feedback, view } = renderCopyFeedback();

    await act(async () => {
      assert.equal(await feedback().copy("first"), true);
    });
    assert.ok(view.getByText("copied"));
    const firstTimerId = timers.pendingTimerIds()[0];
    assert.ok(firstTimerId);

    await act(async () => {
      assert.equal(await feedback().copy("second"), true);
    });
    assert.deepEqual(writes, ["first", "second"]);
    assert.deepEqual(timers.scheduledTimeouts, [2000, 2000]);
    assert.deepEqual(timers.clearedTimerIds, [firstTimerId]);
    const secondTimerIds = timers.pendingTimerIds();
    assert.equal(secondTimerIds.length, 1);
    assert.notEqual(secondTimerIds[0], firstTimerId);

    act(() => {
      const secondTimerId = secondTimerIds[0];
      assert.ok(secondTimerId);
      timers.run(secondTimerId);
    });
    assert.ok(view.getByText("idle"));
    view.unmount();
  } finally {
    timers.restore();
    restoreClipboard();
  }
});

test("clipboard failure stays idle and does not reject the returned promise", async () => {
  let rejectWrite = false;
  const restoreClipboard = installClipboard(async () => {
    if (rejectWrite) throw new Error("clipboard denied");
  });
  const timers = installControlledTimers();

  try {
    const { feedback, view } = renderCopyFeedback();
    let outcome: boolean | undefined;

    await act(async () => {
      assert.equal(await feedback().copy("first answer"), true);
    });
    assert.ok(view.getByText("copied"));
    rejectWrite = true;
    await act(async () => {
      outcome = await feedback().copy("answer");
    });

    assert.equal(outcome, false);
    assert.ok(view.getByText("idle"));
    assert.deepEqual(timers.pendingTimerIds(), []);
    assert.equal(timers.clearedTimerIds.length, 1);
    view.unmount();
  } finally {
    timers.restore();
    restoreClipboard();
  }
});

test("unmount clears a pending clipboard reset timer", async () => {
  const restoreClipboard = installClipboard(async () => undefined);
  const timers = installControlledTimers();

  try {
    const { feedback, view } = renderCopyFeedback(3000);
    await act(async () => {
      assert.equal(await feedback().copy("code"), true);
    });
    const timerId = timers.pendingTimerIds()[0];
    assert.ok(timerId);
    assert.deepEqual(timers.scheduledTimeouts, [3000]);

    view.unmount();

    assert.deepEqual(timers.clearedTimerIds, [timerId]);
    assert.deepEqual(timers.pendingTimerIds(), []);
  } finally {
    timers.restore();
    restoreClipboard();
  }
});
