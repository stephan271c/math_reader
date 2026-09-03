# For python projects
- always activate the .venv with `source .venv/bin/activate`
- for anything python package related, use `uv`

## Test safety
- Start with the smallest relevant test file or test name; do not run broad suites until targeted tests are stable.
- For frontend unit files, always use `pnpm test:unit:file:bounded -- <test-file>`. Do not use the unbounded `test:unit:file` command for agent-driven runs. The bounded runner is serial and enforces per-test, wall-clock, Node heap, cgroup memory, and swap limits.
- Tighten frontend limits for suspect tests with `TEST_TIMEOUT_SECONDS`, `TEST_CASE_TIMEOUT_MS`, `TEST_NODE_HEAP_MAX_MB`, and `TEST_MEMORY_MAX`; keep `TEST_MEMORY_SWAP_MAX=0`.
- For backend tests, run targeted pytest paths with `source .venv/bin/activate && uv run pytest -q <path>`. Pytest has a per-test timeout; add a shell `timeout` or a `systemd-run --user --scope` memory limit when reproducing hangs or memory growth.
- Run only one potentially heavy test command at a time. If a tool returns a running session, wait for or terminate it before retrying; never stack a second test run on top of a hung first run.
- Settle deferred React updates inside `await act(async () => { ... })`, including failure-path cleanup, so DOM observers cannot churn outside React's test lifecycle.

## Commits
- Follow Conventional Commits: `<type>(<optional-scope>): <imperative description>`.
- Keep subjects concise and omit issue or todo numbers unless required by tooling.
