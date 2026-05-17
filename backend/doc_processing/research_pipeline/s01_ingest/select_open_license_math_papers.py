"""
Extract math papers with open licenses from arXiv metadata.

Filters for papers where:
- Category starts with 'math.'
- License is CC Zero, CC BY 4.0, or CC BY-SA 4.0

Outputs:
- CSV file with id, title, doi, license
- Console statistics on license distribution
"""

import csv
import json
import os
from collections import Counter

# Input file path
INPUT_FILE = "/home/omni/.cache/kagglehub/datasets/Cornell-University/arxiv/versions/270/arxiv-metadata-oai-snapshot.json"

# Output file path
OUTPUT_CSV = "math_papers_open_license.csv"

# Target licenses (URL patterns used by arXiv)
TARGET_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC Zero",
    "http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
    "http://creativecommons.org/licenses/by-sa/4.0/": "CC BY-SA 4.0",
}


def is_math_paper(categories: str) -> bool:
    """Check if paper belongs to a math category."""
    if not categories:
        return False
    # Categories are space-separated
    cats = categories.split()
    return any(cat.startswith("math.") for cat in cats)


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: File not found: {INPUT_FILE}")
        return

    print(f"Scanning: {INPUT_FILE}")
    print(f"Output will be saved to: {OUTPUT_CSV}")
    print("-" * 60)

    # Counters for statistics
    total_papers = 0
    math_papers = 0
    math_license_counts = Counter()  # All licenses found in math papers
    exported_count = 0

    with (
        open(INPUT_FILE, "r", encoding="utf-8") as infile,
        open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as outfile,
    ):
        writer = csv.DictWriter(outfile, fieldnames=["id", "title", "doi", "license"])
        writer.writeheader()

        for line_num, line in enumerate(infile, 1):
            total_papers += 1

            # Progress indicator every 100k lines
            if total_papers % 100000 == 0:
                print(f"  Processed {total_papers:,} papers...")

            try:
                paper = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Warning: Failed to parse line {line_num}: {e}")
                continue

            categories = paper.get("categories", "")

            if not is_math_paper(categories):
                continue

            math_papers += 1
            license_url = paper.get("license", "") or "No license specified"
            math_license_counts[license_url] += 1

            # Check if this is a target license
            if license_url in TARGET_LICENSES:
                exported_count += 1
                writer.writerow(
                    {
                        "id": paper.get("id", ""),
                        "title": paper.get("title", "").replace("\n", " ").strip(),
                        "doi": paper.get("doi", ""),
                        "license": license_url,
                    }
                )

    # Print statistics
    print("\n" + "=" * 60)
    print("STATISTICS")
    print("=" * 60)
    print(f"\nTotal papers scanned: {total_papers:,}")
    print(f"Total math papers: {math_papers:,}")
    print(f"Math papers with target licenses (exported): {exported_count:,}")

    print("\n--- License Distribution (Math Papers) ---")
    for license_url, count in math_license_counts.most_common():
        # Add friendly name if it's a target license
        friendly = TARGET_LICENSES.get(license_url, "")
        marker = " ✓ TARGET" if license_url in TARGET_LICENSES else ""
        if friendly:
            print(f"  {count:>8,}  {friendly} ({license_url}){marker}")
        else:
            print(f"  {count:>8,}  {license_url}{marker}")

    print(f"\nExported {exported_count:,} papers to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
