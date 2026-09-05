# Backend Testing Guidelines

These guidelines target patterns that make tests pass without proving behavior.

- Avoid asserting imported symbols are not `None`; failed imports already fail tests. If import wiring is the contract, assert the exported name points to the intended module or has the intended class/function shape.
- Avoid recomputing the exact production formula in a test unless that formula is the public contract. Prefer known fixtures, ranking behavior, and invariants.
- Avoid fakes that create the only side effect being asserted. Assert what the code under test owns, or name the delegation contract explicitly.
- Prefer exact expected sets, lists, and records over `any(...)`, loose `len(...) >= ...`, or substring checks when the fixture is deterministic.
- Mark optional fixture-backed tests explicitly and make sure core behavior also has committed synthetic fixtures.
- Keep import/wiring tests small; put behavior assertions in focused module tests.
- Follow the shared [fixture provenance policy](../../TEST_FIXTURES.md): use
  invented publications and source identities, and reconstruct regression inputs
  from the behavior they exercise rather than retaining an article excerpt.

## Hermetic policy

Pytest replaces credential-bearing environment variables with invalid test
sentinels before application modules are imported. Hugging Face, Transformers,
and dataset downloads are forced offline, CUDA is disabled, and ordinary tests
cannot resolve DNS or open INET sockets. Use `@pytest.mark.loopback` for a
scoped local server and `@pytest.mark.network` only for a deliberate external
contract. Persistence contracts use `@pytest.mark.postgres`; independent-session
locking and visibility use `@pytest.mark.postgres_concurrency`; Alembic DDL uses
`@pytest.mark.migration`. PostgreSQL persistence remains in a database lane when it
also invokes local Git, while real executable, launcher, process-group, and import
subprocess contracts use `@pytest.mark.toolchain`. Ordinary lanes do not select a
service marker.

Construct uncached settings with `tests.safety.test_settings(**overrides)`. It
passes `_env_file=None`, so tests do not depend on the repository `.env`. Give
real subprocesses `env=tests.safety.sanitized_subprocess_env(...)`; this helper
copies only a small runtime allowlist and never copies arbitrary host secrets.

## Bounded tiers

From `backend/`, run one of:

```bash
bash scripts/run-tests-bounded.sh fast
bash scripts/run-tests-bounded.sh domain
bash scripts/run-tests-bounded.sh component
bash scripts/run-tests-bounded.sh toolchain
bash scripts/run-tests-bounded.sh research
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... bash scripts/run-tests-bounded.sh postgres
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... bash scripts/run-tests-bounded.sh postgres_concurrency
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... bash scripts/run-tests-bounded.sh migration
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

The `migration` lane creates disposable PostgreSQL databases and runs production
Alembic DDL. It never substitutes another SQL dialect for deployment evidence or
uses the ordinary worker-schema PostgreSQL fixtures.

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

The PostgreSQL lane accepts only an explicit `POSTGRES_TEST_DATABASE_URL` backed by
PostgreSQL 18. Its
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

Ordinary PostgreSQL contracts create one random schema per worker, build application
metadata once, and truncate all application tables after every test before reseeding
the canonical projection-generation singleton. This reset also covers tests that
commit through direct or independently constructed sessions. Independent-connection
tests use the concurrency lane. DDL migration tests use random sibling test databases.
All PostgreSQL-backed lanes are serial until per-worker service isolation is proven.

The authoritative empty-database deployment smoke is:

```bash
POSTGRES_TEST_DATABASE_URL=postgresql+asyncpg://... \
  bash scripts/run-tests-bounded.sh migration \
  tests/app/db/test_postgres_migrations.py::test_postgres_empty_database_to_current_head_matches_application_schema
```

It upgrades an isolated empty PostgreSQL database to the current Alembic head,
checks the application-owned schema and PostgreSQL-specific search contracts,
and repeats the current-to-head command. No SQLite base-to-head run substitutes
for this contract.

CI builds the same pinned PostgreSQL image used by normal Compose and requires the
complete PostgreSQL, concurrency, and migration lanes. Domain, component, and
toolchain lanes are also required; external-network and research tiers remain
explicitly opt-in. Test rows are synthetic and disposable.
