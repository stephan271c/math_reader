import test from "node:test";
import assert from "node:assert/strict";

import { showStreamErrorToastOnce } from "./chat-panel-error-toast";

test("stream error toast emits once for the same error message", () => {
  const lastError: { current: string | undefined } = { current: undefined };
  const toasts: string[] = [];

  showStreamErrorToastOnce(
    new Error("network failed"),
    lastError,
    (message) => {
      toasts.push(message);
    },
  );
  showStreamErrorToastOnce(
    new Error("network failed"),
    lastError,
    (message) => {
      toasts.push(message);
    },
  );

  assert.deepEqual(toasts, ["An error occurred. Please try again."]);
  assert.equal(lastError.current, "network failed");
});

test("stream error toast resets duplicate tracking when error clears", () => {
  const lastError: { current: string | undefined } = { current: undefined };
  let toastCount = 0;
  const showToast = () => {
    toastCount += 1;
  };

  showStreamErrorToastOnce(new Error("network failed"), lastError, showToast);
  showStreamErrorToastOnce(null, lastError, showToast);
  showStreamErrorToastOnce(new Error("network failed"), lastError, showToast);

  assert.equal(toastCount, 2);
});

test("stream error toast does not swallow toast rendering failures", () => {
  const lastError: { current: string | undefined } = { current: undefined };
  const toastError = new Error("toast failed");

  assert.throws(
    () =>
      showStreamErrorToastOnce(new Error("network failed"), lastError, () => {
        throw toastError;
      }),
    (error) => error === toastError,
  );
});
