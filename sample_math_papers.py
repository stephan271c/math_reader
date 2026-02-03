"""
Script to sample 1000 random articles from math_papers_open_license.csv
with deterministic sampling using a fixed seed.
"""

import pandas as pd

# Configuration
INPUT_FILE = "math_papers_open_license.csv"
OUTPUT_FILE = "math_papers_sample_1000.csv"
SAMPLE_SIZE = 1000
RANDOM_SEED = 42

def main():
    # Read the CSV file
    df = pd.read_csv(INPUT_FILE)
    
    print(f"Total rows in original file: {len(df)}")
    
    # Sample 1000 rows with fixed seed for reproducibility
    sample_df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED)
    
    # Save to new CSV file
    sample_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"Sampled {len(sample_df)} rows and saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
