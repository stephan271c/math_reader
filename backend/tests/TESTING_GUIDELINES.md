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

The `migration` lane contains focused, dialect-independent checks for one
historical data transformation or cutover target. It does not claim that
SQLite can migrate the production schema from base to the current head.

Local runs remain usable without GNU `timeout` or user systemd, but the runner
prints which bound is inactive. Automation sets
`TEST_REQUIRE_AGGREGATE_TIMEOUT=1` and `TEST_REQUIRE_MEMORY_BOUND=1` so those
warnings become failures. GitHub-hosted jobs declare
`TEST_EXTERNAL_MEMORY_BOUND=github-hosted`; the runner verifies GitHub's
`GITHUB_ACTIONS` and `RUNNER_ENVIRONMENT` metadata plus the VM's finite
`MemTotal` before accepting the hosted VM allocation as the external bound.
Use `bash scripts/run-tests-raw.sh <pytest paths/options>` only for explicit
human debugging without aggregate resource bounds.

## PostgreSQL/pgvector/pg_textsearch contracts

The PostgreSQL lane accepts only an explicit `POSTGRES_TEST_DATABASE_URL`. Its
database name must start with `test_` or end with `_test`; remote hosts also
require `ALLOW_REMOTE_POSTGRES_TESTS=1`. Never point this lane at production,
shared development data, or a database whose contents matter. The runner does
not create or start PostgreSQL and fails if pg_textsearch is not preloaded or
if either the `vector` or `pg_textsearch` extension package is unavailable.

Provision a dedicated empty database with the repository-owned PostgreSQL image
and `shared_preload_libraries=pg_textsearch` before invoking the lane. Alembic
installs extensions for migration databases; the direct-schema fixture installs
both extensions before creating ORM metadata. Export an asyncpg URL for the empty
test database, and do not place a production URL in shell history, repository
files, or CI logs.

Ordinary PostgreSQL contracts create a random schema, build application
metadata there, disable asyncpg's prepared-statement cache, and drop the schema
with `CASCADE` during teardown. Production-style `commit()` calls are isolated
behind an outer transaction/savepoint fixture. DDL migration tests instead use
a random sibling test database because PostgreSQL migrations cannot be safely
contained by the schema fixture. The lane is intentionally serial; setting
`TEST_PYTEST_WORKERS` above 1 is rejected.

The authoritative empty-database deployment smoke is:

```bash
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... \
  bash scripts/run-tests-bounded.sh postgres \
  tests/app/db/test_postgres_migrations.py::test_postgres_empty_database_to_current_head_matches_application_schema
```

It upgrades an isolated empty PostgreSQL database to the current Alembic head,
checks the application-owned schema and PostgreSQL-specific search contracts,
and repeats the current-to-head command. No SQLite base-to-head run substitutes
for this contract.

CI builds the same pinned PostgreSQL image used by normal Compose, verifies
package availability and preload without installing database objects, and runs
only focused PostgreSQL contracts. Test rows are synthetic and disposable.
