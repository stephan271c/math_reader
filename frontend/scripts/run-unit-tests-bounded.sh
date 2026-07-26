#!/usr/bin/env bash
set -euo pipefail

test_files=()
while IFS= read -r -d '' test_file; do
  test_files+=("$test_file")
done < <(find src -type f \( -name '*.test.ts' -o -name '*.test.tsx' \) -print0 | sort -z)

if [ "${#test_files[@]}" -eq 0 ]; then
  echo "No frontend unit tests were found." >&2
  exit 2
fi

exec bash scripts/run-node-tests-bounded.sh "${test_files[@]}"
