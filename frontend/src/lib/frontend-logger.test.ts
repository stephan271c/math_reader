import test from "node:test";
import assert from "node:assert/strict";

import { ApiError } from "@/lib/api/errors";
import { logApiError } from "./frontend-logger";

type ConsoleErrorCall = Parameters<typeof console.error>;

function captureConsoleError(run: () => void): ConsoleErrorCall[] {
  const originalError = console.error;
  const calls: ConsoleErrorCall[] = [];
  console.error = (...args: ConsoleErrorCall) => {
    calls.push(args);
  };

  try {
    run();
  } finally {
    console.error = originalError;
  }

  return calls;
}

test("logApiError includes backend request_id metadata", () => {
  const calls = captureConsoleError(() => {
    logApiError(
      "Failed to load projects",
      new ApiError("Project failed", {
        code: "project_error",
        requestId: "req_test",
      }),
    );
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], "Failed to load projects");
  assert.equal(calls[0][1]?.request_id, "req_test");
  assert.equal(calls[0][1]?.code, "project_error");
  assert.equal(calls[0][1]?.error_message, "Project failed");
  assert.equal("requestId" in calls[0][1], false);
});

test("logApiError logs errors without request ids normally", () => {
  const calls = captureConsoleError(() => {
    logApiError("Upload failed", new Error("Network failed"));
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], "Upload failed");
  assert.equal(calls[0][1]?.error_name, "Error");
  assert.equal(calls[0][1]?.error_message, "Network failed");
  assert.equal("request_id" in calls[0][1], false);
});

test("logApiError does not log cause payloads or sensitive values", () => {
  const calls = captureConsoleError(() => {
    logApiError(
      "Chat request failed",
      new ApiError('Failed with {"api_key":"sk-secret12345678"}', {
        cause: {
          body: {
            agentApiKey: "key-a",
            message: "selected PDF text",
            prompt: "raw prompt",
          },
        },
        requestId: "req_secret",
      }),
    );
  });

  const serialized = JSON.stringify(calls);
  assert.match(serialized, /req_secret/);
  assert.doesNotMatch(serialized, /sk-secret12345678/);
  assert.doesNotMatch(serialized, /key-a/);
  assert.doesNotMatch(serialized, /selected PDF text/);
  assert.doesNotMatch(serialized, /raw prompt/);
  assert.match(serialized, /redacted/);
});
