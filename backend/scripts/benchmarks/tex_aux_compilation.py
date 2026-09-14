"""Compare real AUX compilation on an explicit, repeatable list of source trees.

Run from backend with ``uv run python scripts/benchmarks/tex_aux_compilation.py``.
The manifest is a JSON list of absolute or repository-relative source directories. An optional implementation
directory containing ``doc_processing`` allows replaying a saved baseline.
All compilation happens in the compiler's temporary copies; inputs are untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--implementation", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    args = parser.parse_args()
    sys.path.insert(0, str(args.implementation.resolve()))

    from doc_processing.tex_source.aux_compiler import compile_aux, _default_runner

    sources = json.loads(args.sources.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as output:
        for index, raw_source in enumerate(sources, 1):
            source = Path(raw_source)
            if not source.is_absolute():
                source = Path(__file__).resolve().parents[3] / source
            attempts = []

            def observed_runner(**kwargs):
                started = time.monotonic()
                outcome = _default_runner(**kwargs)
                attempts.append(
                    {
                        "engine": kwargs["args"][0],
                        "target": kwargs["args"][-1],
                        "return_code": outcome.return_code,
                        "timed_out": outcome.timed_out,
                        "runtime_unavailable": outcome.runtime_unavailable,
                        "resource_limit": outcome.resource_limit,
                        "seconds": round(time.monotonic() - started, 3),
                        "diagnostic_tail": outcome.diagnostic[-3000:],
                    }
                )
                return outcome

            started = time.monotonic()
            result = compile_aux(
                source, runner=observed_runner, timeout_seconds=args.timeout_seconds
            )
            row = {
                "source": str(source),
                "attempts": attempts,
                "seconds": round(time.monotonic() - started, 3),
                "root": result.traced_root,
                "labels": dict(result.label_to_display_number),
                "bibliography": dict(result.bibliography_key_to_marker),
                "warnings": result.warning_codes,
            }
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(
                f"{index}/{len(sources)} {source.name}: {len(attempts)} attempts, "
                f"{len(row['labels'])} labels, {len(row['bibliography'])} citations, "
                f"{row['seconds']}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
