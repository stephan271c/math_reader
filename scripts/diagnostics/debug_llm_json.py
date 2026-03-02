import json
import re
import sys
from pathlib import Path

def extract_json_from_text(text: str) -> str | None:
    if not text:
        return None
    text = text.strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    json_block_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
    matches = re.findall(json_block_pattern, text, re.DOTALL | re.IGNORECASE)
    for match in matches:
        return match.strip()
    
    return None

def debug_file(filepath):
    print(f"--- Debugging {filepath} ---", flush=True)
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        raw_response = data.get('response', '')
        if not raw_response:
            print("Response field is empty.", flush=True)
            return

        extracted = extract_json_from_text(raw_response)
        if not extracted:
            print("Could not extract JSON content from response.", flush=True)
            print(f"First 500 chars of response:\n{raw_response[:500]}", flush=True)
            return
            
        print("Extracted content length:", len(extracted), flush=True)
        try:
            json.loads(extracted)
            print("Successfully parsed extracted JSON.", flush=True)
        except json.JSONDecodeError as e:
            print(f"JSONDecodeError: {e}", flush=True)
            print(f"Error at position {e.pos}, line {e.lineno}, col {e.colno}", flush=True)
            # Show context around error
            start = max(0, e.pos - 50)
            end = min(len(extracted), e.pos + 50)
            print(f"Context: ...{extracted[start:end]}...", flush=True)
            
    except Exception as e:
        print(f"Exception: {e}", flush=True)

files = [
    "processed_data/1-100/2012.40054/2012.40054/2012.40054/llm_output/2012.40054_part_002.json",
    "processed_data/1-100/2012.40053/2012.40053/2012.40053/llm_output/2012.40053_part_003.json",
    "processed_data/1-100/2012.40086/2012.40086/2012.40086/llm_output/2012.40086_part_001.json",
    "processed_data/1-100/2012.40066/2012.40066/2012.40066/llm_output/2012.40066_part_003.json",
    "processed_data/1-100/2012.40079/2012.40079/2012.40079/llm_output/2012.40079_part_001.json"
]

for f in files:
    debug_file(f)
