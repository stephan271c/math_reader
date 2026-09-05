"""Reject known real-publication and external-page fingerprints in test inputs.

This intentionally narrow scan catches reintroduction of audited fixtures. New
fixture provenance still requires review; arbitrary copied text is not detectable
from a small list of fingerprints. Real-corpus benchmark data lives outside tests.
"""

from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FINGERPRINTS = (
    r"(?<!\d)(?:1706\.03762|2401\.0000[12]|2101\.00001|2609\.00001)(?:v\d+)?(?!\d)",
    r"math/0301234",
    r"attention is all you need",
    r"basically\s*you\s*want\s*to\s*make\s*sure\s*you\s*hit\s*the\s*zero\s*training\s*error",
    r"Pila-Wilkie|\bPil11\b|\bGLP83\b|\bWhi34\b",
    r"Notes on étale cohomology",
    r"Call the class.*pullback",
    r"From Proposition 6\.1\.1 and Corollary 4\.3\.10",
    r"https?://(?:en\.)?wikipedia\.org/wiki/(?:Fixture|Group_\(mathematics\)|Foo|One|Target|Missing|Blank_line)(?![A-Za-z0-9_])",
    r"https?://ncatlab\.org/nlab/show/higher\+category(?![A-Za-z0-9+])",
)
FORBIDDEN = re.compile("|".join(FINGERPRINTS), re.IGNORECASE)
TEXT_SUFFIXES = {
    ".py",
    ".ts",
    ".tsx",
    ".json",
    ".jsonl",
    ".tex",
    ".bbl",
    ".html",
    ".sse",
    ".md",
    ".tsv",
}


def main() -> int:
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "backend/tests",
                "frontend/tests",
                "frontend/src",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    violations = []
    checked = 0
    for relative in paths:
        path = ROOT / relative
        if path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        if relative.startswith("frontend/src/") and not (
            ".test." in path.name or "/test/" in relative
        ):
            continue
        checked += 1
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if FORBIDDEN.search(line):
                violations.append(f"{relative}:{number}: real-publication fingerprint")
    for violation in violations:
        print(violation)
    if violations:
        return 1
    print(f"Synthetic fixture regression scan passed ({checked} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
