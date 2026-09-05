"""Extend the 12-paper retrieval pilot to a balanced 36-paper sample."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class CorpusPaper:
    paper_id: str
    markdown_path: Path
    size_bytes: int
    corpus_index: int
    corpus_quarter: int
    length_tertile: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-papers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--papers-per-cell", type=int, default=3)
    parser.add_argument(
        "--sampling-seed", default="large-corpus-quarter-x-length-tertile-v1"
    )
    return parser


def _discover_corpus() -> list[CorpusPaper]:
    processed = REPOSITORY_ROOT / "processed_data"
    discovered: list[tuple[int, str, int, Path]] = []
    for path in processed.glob("*/*/*/*/*.md"):
        paper_id = path.stem
        if not (
            path.parent.name == paper_id
            and path.parent.parent.name == paper_id
            and path.parent.parent.parent.name == paper_id
        ):
            continue
        batch_start = int(path.relative_to(processed).parts[0].split("-", 1)[0])
        discovered.append((batch_start, paper_id, path.stat().st_size, path))
    discovered.sort(key=lambda row: (row[0], row[1]))
    sizes = sorted(row[2] for row in discovered)
    low = sizes[len(sizes) // 3]
    high = sizes[(2 * len(sizes)) // 3]
    result: list[CorpusPaper] = []
    for index, (_batch, paper_id, size, path) in enumerate(discovered):
        tertile = 0 if size < low else 1 if size < high else 2
        result.append(
            CorpusPaper(
                paper_id=paper_id,
                markdown_path=path,
                size_bytes=size,
                corpus_index=index,
                corpus_quarter=min(3, (4 * index) // len(discovered)),
                length_tertile=tertile,
            )
        )
    return result


def _title(path: Path, paper_id: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines()[:80]:
        match = re.match(r"^#\s+(.+?)\s*$", line)
        if match:
            return match.group(1)
    return paper_id


def prepare(args: argparse.Namespace) -> int:
    if args.papers_per_cell <= 0:
        raise ValueError("papers-per-cell must be positive")
    pilot = json.loads(args.pilot_papers.read_text(encoding="utf-8"))
    pilot_by_id = {str(item["paper_id"]): item for item in pilot["papers"]}
    corpus = _discover_corpus()
    by_id = {paper.paper_id: paper for paper in corpus}
    missing = pilot_by_id.keys() - by_id.keys()
    if missing:
        raise ValueError(f"Pilot papers missing from corpus: {sorted(missing)}")

    target_per_cell = args.papers_per_cell
    selected = set(pilot_by_id)
    counts = Counter(
        (by_id[paper_id].corpus_quarter, by_id[paper_id].length_tertile)
        for paper_id in selected
    )
    for quarter in range(4):
        for tertile in range(3):
            needed = target_per_cell - counts[(quarter, tertile)]
            if needed < 0:
                raise ValueError(
                    f"Pilot already exceeds target in cell {(quarter, tertile)}"
                )
            candidates = [
                paper
                for paper in corpus
                if paper.paper_id not in selected
                and paper.corpus_quarter == quarter
                and paper.length_tertile == tertile
            ]
            candidates.sort(
                key=lambda paper: (
                    hashlib.sha256(
                        f"{args.sampling_seed}\0{paper.paper_id}".encode()
                    ).hexdigest(),
                    paper.paper_id,
                )
            )
            if len(candidates) < needed:
                raise ValueError(f"Not enough papers in cell {(quarter, tertile)}")
            selected.update(paper.paper_id for paper in candidates[:needed])

    ordered = sorted(
        (by_id[paper_id] for paper_id in selected), key=lambda p: p.corpus_index
    )
    final_counts = Counter((p.corpus_quarter, p.length_tertile) for p in ordered)
    expected = {
        (quarter, tertile): target_per_cell
        for quarter in range(4)
        for tertile in range(3)
    }
    if dict(final_counts) != expected:
        raise AssertionError((dict(final_counts), expected))

    payload = {
        "schema_version": 1,
        "description": (
            "Deterministic 36-paper extension balanced across corpus-index "
            "quarters and OCR Markdown length tertiles."
        ),
        "sampling_seed": args.sampling_seed,
        "papers_per_cell": target_per_cell,
        "pilot_paper_count": len(pilot_by_id),
        "new_paper_count": len(ordered) - len(pilot_by_id),
        "papers": [
            {
                "paper_id": paper.paper_id,
                "title": pilot_by_id.get(paper.paper_id, {}).get(
                    "title", _title(paper.markdown_path, paper.paper_id)
                ),
                **(
                    {"license": pilot_by_id[paper.paper_id]["license"]}
                    if paper.paper_id in pilot_by_id
                    and "license" in pilot_by_id[paper.paper_id]
                    else {}
                ),
                "markdown_path": str(paper.markdown_path.relative_to(REPOSITORY_ROOT)),
                "sample_origin": (
                    "reused_12_paper_pilot"
                    if paper.paper_id in pilot_by_id
                    else "deterministic_extension"
                ),
                "corpus_index": paper.corpus_index,
                "corpus_quarter": paper.corpus_quarter + 1,
                "length_tertile": ("short", "medium", "long")[paper.length_tertile],
                "markdown_bytes": paper.size_bytes,
            }
            for paper in ordered
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "papers": len(ordered),
                "cell_counts": {
                    f"q{quarter + 1}_{('short', 'medium', 'long')[tertile]}": count
                    for (quarter, tertile), count in sorted(final_counts.items())
                },
            }
        )
    )
    return 0


def main() -> int:
    return prepare(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
