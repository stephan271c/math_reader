"""Run Gemini CLI over split markdown chunks and write llm_output JSON files.

Usage:
    python scripts/pipeline/s04_llm_inference/run_gemini_inference.py processed_data/1-100
"""

import os
import subprocess
import sys
from pathlib import Path

def process_directory(base_dir):
    base_path = Path(base_dir)
    system_md_path = Path('NEW.md').resolve()
    
    if not system_md_path.exists():
        print(f"Error: Could not find system prompt file at {system_md_path}")
        sys.exit(1)

    # Find all 'split' directories under base_dir
    for split_dir in base_path.rglob('split'):
        if not split_dir.is_dir():
            continue
            
        # The parent of 'split' is the item directory (e.g. 2012.40007)
        item_dir = split_dir.parent
        output_dir = item_dir / 'llm_output' / 'gemini'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for md_file in split_dir.glob('*.md'):
            output_file = output_dir / md_file.name
            
            if output_file.exists():
                # Read if the file has content, otherwise we might want to overwrite it
                if output_file.stat().st_size > 0:
                    print(f"Skipping {md_file.name}, output already exists.")
                    continue
                else:
                    print(f"Output {md_file.name} exists but is empty, reprocessing...")
                
            print(f"Processing {md_file} -> {output_file}")
            
            env = os.environ.copy()
            env['GEMINI_SYSTEM_MD'] = str(system_md_path)
            
            with open(md_file, 'rb') as infile, open(output_file, 'wb') as outfile:
                try:
                    subprocess.run(
                        ['gemini', '--model', 'gemini-3-pro-preview'],
                        stdin=infile,
                        stdout=outfile,
                        env=env,
                        check=True
                    )
                except subprocess.CalledProcessError as e:
                    print(f"Error processing {md_file}: {e}")
                except FileNotFoundError:
                    print("Error: 'gemini' CLI command not found. Is it installed and in your PATH?")
                    sys.exit(1)

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python scripts/pipeline/s04_llm_inference/run_gemini_inference.py <directory>")
        print("Example: uv run python scripts/pipeline/s04_llm_inference/run_gemini_inference.py processed_data/1-100")
        sys.exit(1)
    
    process_directory(sys.argv[1])
