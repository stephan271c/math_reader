"""Compare production planners on deterministic local nLab/Stacks/Wikipedia samples.

The corpus directory must contain nlab/, stacks/, and wikipedia-sample/.
A baseline module is a saved previous version of external_sources/chunking.py.
This command never synchronizes corpora or calls a database or embedding service.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import statistics
import sys

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.wikipedia_sync import wikipedia_article_to_document


def _documents(root: Path):
    paths = sorted(
        (root / "nlab/pages").rglob("content.md"),
        key=lambda p: hashlib.sha256(str(p.relative_to(root)).encode()).hexdigest(),
    )
    count = 0
    for path in paths:
        if 5_000 <= path.stat().st_size <= 100_000:
            yield parse_nlab_document(
                str(path.relative_to(root / "nlab")),
                path.read_text(),
                title=path.with_name("name").read_text().strip(),
            )
            count += 1
            if count == 30:
                break
    tag_lines = (root / "stacks/tags/tags").read_text().splitlines()
    for chapter in ("sets", "categories", "topology"):
        tags = {}
        for line in tag_lines:
            if line and not line.startswith("#"):
                tag, label = line.split(",", 1)
                if label.startswith(chapter + "-"):
                    tags[label[len(chapter) + 1 :]] = tag
        path = root / "stacks" / f"{chapter}.tex"
        yield parse_stacks_document(path.name, path.read_text(), tags=tags)
    manifest = json.loads((root / "wikipedia-sample/manifest.json").read_text())
    for article in manifest["articles"][:10]:
        html = gzip.decompress(
            (
                root / "wikipedia-sample" / f"{article['html_sha256']}.html.gz"
            ).read_bytes()
        ).decode()
        yield wikipedia_article_to_document(article["path"], article["title"], html)


def _summary(lengths, minimum, maximum):
    ordered = sorted(lengths)

    def percentile(q):
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return round(
            ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 1
        )

    return dict(
        count=len(lengths),
        minimum=min(lengths, default=0),
        median=statistics.median(lengths) if lengths else 0,
        p95=percentile(0.95) if lengths else 0,
        maximum=max(lengths, default=0),
        below_target_minimum=sum(n < minimum for n in lengths),
        under_200=sum(n < 200 for n in lengths),
        above_soft_maximum=sum(n > maximum for n in lengths),
    )


def _covered(document, chunks):
    counts = Counter()
    for chunk in chunks:
        counts.update(
            i
            for i in range(chunk.start_offset, chunk.end_offset)
            if not document.markdown[i].isspace()
        )
    return set(counts), sum(count - 1 for count in counts.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--baseline-module", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    builders = {"current": build_external_source_chunks}
    if arguments.baseline_module:
        spec = importlib.util.spec_from_file_location(
            "external_source_chunking_baseline", arguments.baseline_module
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        builders = {"baseline": module.build_external_source_chunks, **builders}
    logging.disable(logging.CRITICAL)
    documents = list(_documents(arguments.corpus_root))
    report = dict(
        method="Production source parsing and final projections; bounded local sources; no reference catalog, database, tokenizer, embeddings or ranking.",
        settings=[],
        documents=[],
    )
    for minimum, maximum in ((600, 10000), (1000, 4000), (1000, 6000)):
        config = ExternalSourceChunkingConfig(
            soft_min_chars=minimum, soft_max_chars=maximum
        )
        lengths, inputs, diagnostics, coverage = (
            defaultdict(list),
            defaultdict(list),
            defaultdict(Counter),
            defaultdict(Counter),
        )
        for document in documents:
            runs = {
                name: builder(document, config=config)
                for name, builder in builders.items()
            }
            sets = {name: _covered(document, chunks) for name, chunks in runs.items()}
            row = dict(
                source=document.source,
                key=document.source_key,
                title=document.title,
                sha256=hashlib.sha256(document.markdown.encode()).hexdigest(),
                minimum=minimum,
                maximum=maximum,
                runs={},
            )
            for name, chunks in runs.items():
                key = (document.source, name)
                lengths[key].extend(c.end_offset - c.start_offset for c in chunks)
                inputs[key].extend(len(c.model_text) for c in chunks)
                diagnostics[key].update(
                    value for c in chunks for value in c.diagnostics
                )
                nonblank = sum(not char.isspace() for char in document.markdown)
                coverage[key].update(
                    dict(
                        uncovered_nonblank=nonblank - len(sets[name][0]),
                        duplicate_nonblank_span_chars=sets[name][1],
                        canonical_slice_mismatches=sum(
                            c.canonical_text
                            != document.markdown[c.start_offset : c.end_offset]
                            for c in chunks
                        ),
                    )
                )
                if name == "current" and "baseline" in sets:
                    coverage[key].update(
                        dict(
                            lost_baseline_nonblank=len(
                                sets["baseline"][0] - sets[name][0]
                            ),
                            added_nonblank=len(sets[name][0] - sets["baseline"][0]),
                        )
                    )
                representative = next(
                    (c for c in chunks if len(c.represented_section_keys) > 1),
                    chunks[0] if chunks else None,
                )
                row["runs"][name] = dict(
                    count=len(chunks),
                    representative=None
                    if representative is None
                    else dict(
                        chunk_key=representative.chunk_key,
                        kind=representative.kind,
                        start=representative.start_offset,
                        end=representative.end_offset,
                        section_keys=representative.represented_section_keys,
                        heading_path=representative.heading_path,
                        context_excerpt=representative.model_text[:1600],
                        diagnostics=representative.diagnostics,
                    ),
                )
            report["documents"].append(row)
        summary = {
            f"{source}/{name}": dict(
                source_chars=_summary(values, minimum, maximum),
                model_input_chars=_summary(inputs[(source, name)], minimum, maximum),
                diagnostics=dict(diagnostics[(source, name)]),
                coverage=dict(coverage[(source, name)]),
            )
            for (source, name), values in lengths.items()
        }
        report["settings"].append(
            dict(minimum=minimum, maximum=maximum, summary=summary)
        )
        print(json.dumps(report["settings"][-1]), flush=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
