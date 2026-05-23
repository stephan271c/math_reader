# Backend Testing Guidelines

These guidelines target patterns that make tests pass without proving behavior.

- Avoid asserting imported symbols are not `None`; failed imports already fail tests. If import wiring is the contract, assert the exported name points to the intended module or has the intended class/function shape.
- Avoid recomputing the exact production formula in a test unless that formula is the public contract. Prefer known fixtures, ranking behavior, and invariants.
- Avoid fakes that create the only side effect being asserted. Assert what the code under test owns, or name the delegation contract explicitly.
- Prefer exact expected sets, lists, and records over `any(...)`, loose `len(...) >= ...`, or substring checks when the fixture is deterministic.
- Mark optional fixture-backed tests explicitly and make sure core behavior also has committed synthetic fixtures.
- Keep import/wiring tests small; put behavior assertions in focused module tests.
