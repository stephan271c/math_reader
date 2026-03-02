
import json
import os

filepath = "/home/omni/.cache/kagglehub/datasets/Cornell-University/arxiv/versions/270/arxiv-metadata-oai-snapshot.json"

if not os.path.exists(filepath):
    print(f"File not found: {filepath}")
    exit(1)

print(f"Analyzing: {filepath}")

# Read first chunk to determine format
with open(filepath, 'r') as f:
    first_char = f.read(1)
    f.seek(0)
    
    data = None
    if first_char == '[':
        print("Format: JSON List")
        # It's a list, we need to read enough to get the first object. 
        # But for 5GB file, we shouldn't load all.
        # Let's try to stream or just find the first object ending.
        # Simplified: valid json list starts with [ { ... } ...
        # We can just read lines until we find a full object or use raw parsing.
        # For this specific dataset, I know it's usually JSONL, but let's be safe.
        pass 
    elif first_char == '{':
        print("Format: JSON Lines")
        line = f.readline()
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"Error decoding first line: {e}")
            exit(1)
    else:
        print(f"Unknown format starting with: {repr(first_char)}")
        exit(1)

    if data:
        print("\n--- Schema Attributes ---")
        for key, value in data.items():
            print(f"{key}: {type(value).__name__}")
            # Optional: print sample value for context (truncated)
            val_str = str(value)
            if len(val_str) > 50:
                val_str = val_str[:50] + "..."
            print(f"  Sample: {val_str}")