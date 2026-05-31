import test from "node:test";
import assert from "node:assert/strict";

import {
  ApiError,
  isApiErrorCode,
  isErrorResponse,
  toApiError,
} from "./api-errors";

test("toApiError maps structured error responses", () => {
  const error = toApiError(
    {
      error: {
        code: "project_name_conflict",
        message: "A project with this name already exists.",
        details: { field: "name" },
        request_id: "req_test",
      },
    },
    "Failed to create project",
  );

  assert.equal(error instanceof ApiError, true);
  assert.equal(error.message, "A project with this name already exists.");
  assert.equal((error as ApiError).code, "project_name_conflict");
  assert.deepEqual((error as ApiError).details, { field: "name" });
  assert.equal((error as ApiError).requestId, "req_test");
});

test("toApiError keeps legacy detail errors readable", () => {
  const error = toApiError({ detail: "Legacy failure." }, "Request failed");

  assert.equal(error.message, "Legacy failure.");
});

test("toApiError falls back to serialized unknown errors", () => {
  const error = toApiError({ issue: "unknown" }, "Request failed");

  assert.equal(error.message, 'Request failed: {"issue":"unknown"}');
});

test("isApiErrorCode detects structured codes", () => {
  const apiError = new ApiError("Conflict", {
    code: "project_name_conflict",
    requestId: "req_test",
  });
  const response = {
    error: {
      code: "chat_turn_conflict",
      message: "Thread is busy.",
      request_id: "req_other",
    },
  };

  assert.equal(isErrorResponse(response), true);
  assert.equal(isApiErrorCode(apiError, "project_name_conflict"), true);
  assert.equal(isApiErrorCode(response, "chat_turn_conflict"), true);
  assert.equal(isApiErrorCode(apiError, "chat_turn_conflict"), false);
  assert.equal(
    isApiErrorCode(new Error("Conflict"), "project_name_conflict"),
    false,
  );
});
