# Backend Testing Guidelines

These guidelines target patterns that make tests pass without proving behavior.

- Avoid asserting imported symbols are not `None`; failed imports already fail tests. If import wiring is the contract, assert the exported name points to the intended module or has the intended class/function shape.
- Avoid recomputing the exact production formula in a test unless that formula is the public contract. Prefer known fixtures, ranking behavior, and invariants.
- Avoid fakes that create the only side effect being asserted. Assert what the code under test owns, or name the delegation contract explicitly.
- Prefer exact expected sets, lists, and records over `any(...)`, loose `len(...) >= ...`, or substring checks when the fixture is deterministic.
- Mark optional fixture-backed tests explicitly and make sure core behavior also has committed synthetic fixtures.
- Keep import/wiring tests small; put behavior assertions in focused module tests.

## Hermetic policy

Pytest replaces credential-bearing environment variables with invalid test
sentinels before application modules are imported. Hugging Face, Transformers,
and dataset downloads are forced offline, CUDA is disabled, and ordinary tests
cannot resolve DNS or open INET sockets. Use `@pytest.mark.loopback` for a
scoped local server and `@pytest.mark.network` only for a deliberate external
contract. PostgreSQL contracts use `@pytest.mark.postgres`; ordinary lanes do
not select either service marker.

Construct uncached settings with `tests.safety.test_settings(**overrides)`. It
passes `_env_file=None`, so tests do not depend on the repository `.env`. Give
real subprocesses `env=tests.safety.sanitized_subprocess_env(...)`; this helper
copies only a small runtime allowlist and never copies arbitrary host secrets.

## Bounded tiers

From `backend/`, run one of:

```bash
bash scripts/run-tests-bounded.sh fast
bash scripts/run-tests-bounded.sh domain
bash scripts/run-tests-bounded.sh sqlite
bash scripts/run-tests-bounded.sh migration
bash scripts/run-tests-bounded.sh toolchain
bash scripts/run-tests-bounded.sh research
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... bash scripts/run-tests-bounded.sh postgres
ALLOW_EXTERNAL_NETWORK_TESTS=1 bash scripts/run-tests-bounded.sh network
```

The runner is serial by default, applies the pytest per-test timeout, adds an
aggregate wall timeout, requests a cgroup memory limit when user systemd is
available, and disables swap. `TEST_PYTEST_WORKERS=2..4` opts into bounded
parallelism. Larger `slow`, `toolchain`, and `research` lanes get a larger
default wall/memory envelope. Override `TEST_TIMEOUT_SECONDS`,
`TEST_MEMORY_MAX`, or `TEST_MEMORY_SWAP_MAX` explicitly when diagnosing a real
toolchain case. An explicitly requested service lane fails immediately when its
required environment is absent; it never starts infrastructure.

Local runs remain usable without GNU `timeout` or user systemd, but the runner
prints which bound is inactive. Automation sets
`TEST_REQUIRE_AGGREGATE_TIMEOUT=1` and `TEST_REQUIRE_MEMORY_BOUND=1` so those
warnings become failures. GitHub-hosted jobs declare
`TEST_EXTERNAL_MEMORY_BOUND=github-hosted`; the runner verifies GitHub's
`GITHUB_ACTIONS` and `RUNNER_ENVIRONMENT` metadata plus the VM's finite
`MemTotal` before accepting the hosted VM allocation as the external bound.
Use `bash scripts/run-tests-raw.sh <pytest paths/options>` only for explicit
human debugging without aggregate resource bounds.

## PostgreSQL/pgvector contracts

The PostgreSQL lane accepts only an explicit `POSTGRES_TEST_DATABASE_URL`. Its
database name must start with `test_` or end with `_test`; remote hosts also
require `ALLOW_REMOTE_POSTGRES_TESTS=1`. Never point this lane at production,
shared development data, or a database whose contents matter. The runner does
not create or start PostgreSQL and fails if the configured service or installed
`vector` extension is unavailable.

Provision a dedicated empty database and install pgvector before invoking the
lane. For example, a local administrator can create `math_reader_test`, run
`CREATE EXTENSION vector` in it, and then export an asyncpg URL for that
database. Do not place a production URL in shell history, repository files, or
CI logs.

Ordinary PostgreSQL contracts create a random schema, build application
metadata there, disable asyncpg's prepared-statement cache, and drop the schema
with `CASCADE` during teardown. Production-style `commit()` calls are isolated
behind an outer transaction/savepoint fixture. DDL migration tests instead use
a random sibling test database because PostgreSQL migrations cannot be safely
contained by the schema fixture. The lane is intentionally serial; setting
`TEST_PYTEST_WORKERS` above 1 is rejected.

CI provisions its own pgvector service, installs the extension explicitly, and
runs only focused PostgreSQL contracts. Test rows are synthetic and disposable.
