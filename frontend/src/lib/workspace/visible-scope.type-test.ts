import type { ChatSubmissionTarget } from "./visible-scope";

if (false) {
  const existingWithThreadlessScope: ChatSubmissionTarget = {
    kind: "existing-thread",
    scope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      // @ts-expect-error existing-thread targets require a non-null scoped ID.
      threadId: null,
    },
  };

  const newWithThreadedSource: ChatSubmissionTarget = {
    kind: "new-thread",
    newThreadId: "thread-new",
    sourceScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      // @ts-expect-error new-thread targets require a threadless source scope.
      threadId: "thread-existing",
    },
  };

  const existingWithSeparateDestination: ChatSubmissionTarget = {
    kind: "existing-thread",
    scope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-existing",
    },
    // @ts-expect-error a submission target cannot carry a second thread ID.
    threadId: "thread-mismatched",
  };

  void existingWithThreadlessScope;
  void newWithThreadedSource;
  void existingWithSeparateDestination;
}

export {};
