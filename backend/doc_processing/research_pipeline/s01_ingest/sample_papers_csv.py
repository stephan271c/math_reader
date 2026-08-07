"""Create the fixed open-license paper sample consumed by downstream research runs.

The input CSV is the open-license math manifest emitted by the selection stage
(`select_open_license_math_papers.py`). That manifest is not checked into the
repository; regenerate it by running the selection stage against the local arXiv
metadata snapshot before running this script.
Sampling is deterministic, and downstream bucket paths are derived from the row
order of the sampled manifest that this script writes.
"""

import pandas as pd

INPUT_FILE = "math_papers_open_license.csv"
OUTPUT_FILE = "assets/math_papers_sample_1000.csv"
SAMPLE_SIZE = 1000
RANDOM_SEED = 42


def main():
    df = pd.read_csv(INPUT_FILE)

    print(f"Total rows in original file: {len(df)}")

    # Keep the sample stable; sampled row order is later used as provenance by
    # the downloader when assigning bucket paths.
    sample_df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED)

    sample_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Sampled {len(sample_df)} rows and saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
