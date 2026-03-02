import argparse
import json
import os
from pathlib import Path

def calculate_tokens(input_path: Path):
    if not input_path.exists():
        print(f"Error: Path {input_path} does not exist.")
        return

    print(f"Scanning directory: {input_path}")
    
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    files_processed = 0
    json_files_count = 0

    for root, dirs, files in os.walk(input_path):
        # Skip hidden directories
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        
        for file in files:
            if file.endswith(".json"):
                json_files_count += 1
                file_path = Path(root) / file
                
                # Check if file is in llm_output directory or just looks like output
                # The filename pattern is typically PAPERID_part_NNN.json
                # But let's check content for "usage" key to be sure
                
                try:
                    content = json.loads(file_path.read_text(encoding="utf-8"))
                    
                    if "usage" in content and content["usage"]:
                        usage = content["usage"]
                        prompt = usage.get("prompt_tokens", 0)
                        completion = usage.get("completion_tokens", 0)
                        total = usage.get("total_tokens", 0)
                        
                        if total == 0 and (prompt + completion > 0):
                            total = prompt + completion
                        
                        total_prompt_tokens += prompt
                        total_completion_tokens += completion
                        total_tokens += total
                        files_processed += 1
                        
                        if files_processed % 10 == 0:
                            print(f"Processed {files_processed} files... (Current file: {file})")
                            
                except Exception as e:
                    # Ignore errors for non-LLM output json files
                    pass

    print("-" * 30)
    print(f"Directory: {input_path}")
    print(f"Total JSON Files Scanned: {json_files_count}")
    print(f"Valid Output Files Processed: {files_processed}")
    print(f"Total Prompt Tokens: {total_prompt_tokens:,}")
    print(f"Total Completion Tokens: {total_completion_tokens:,}")
    print(f"Total Tokens: {total_tokens:,}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate total tokens from LLM output JSONs.")
    parser.add_argument("input_path", type=Path, help="Path to directory containing JSON outputs")
    args = parser.parse_args()
    
    calculate_tokens(args.input_path)
