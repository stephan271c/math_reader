#!/usr/bin/env python3
"""
Extract and parse the response section from a JSON object.
Handles cases where the response contains markdown code blocks or extraneous text.

Can process single files or batch process all JSON files in llm_output folders
within a directory tree.
"""

import json
import re
import sys
from pathlib import Path
from typing import Iterator


def extract_json_from_text(text: str) -> str | None:
    """
    Extract JSON from text that may contain markdown code blocks or other wrapping.

    Args:
        text: String that may contain JSON with optional markdown wrapping

    Returns:
        Extracted JSON string, or None if no valid JSON found
    """
    if not text:
        return None

    text = text.strip()

    # 1. Check if it's already valid JSON
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        # Try fixing escapes if it looked like JSON but failed
        try:
            fixed = fix_invalid_escapes(text)
            json.loads(fixed)
            return fixed
        except json.JSONDecodeError:
            pass

    # 2. Try to extract from markdown code blocks: ```json ... ``` or ``` ... ```
    json_block_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
    matches = re.findall(json_block_pattern, text, re.DOTALL | re.IGNORECASE)

    for match in matches:
        try:
            json.loads(match.strip())
            return match.strip()
        except json.JSONDecodeError:
            # Try fixing escapes
            try:
                fixed = fix_invalid_escapes(match.strip())
                json.loads(fixed)
                return fixed
            except json.JSONDecodeError:
                continue

    # 3. Try to find JSON array/object boundaries: [ ... ] or { ... }
    # Look for outermost brackets/braces
    array_match = re.search(r'\[.*\]', text, re.DOTALL)
    object_match = re.search(r'\{.*\}', text, re.DOTALL)

    # Try array first (more likely for our use case - response is an array)
    if array_match:
        candidate = array_match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Try object
    if object_match:
        candidate = object_match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # 4. Fallback: try to balance brackets/braces from the start
    # Find first [ or { and try to extract balanced content
    for start_char, end_char in [('[', ']'), ('{', '}')]:
        start_idx = text.find(start_char)
        if start_idx == -1:
            continue

        depth = 0
        in_string = False
        escape_next = False
        result = []

        for i, char in enumerate(text[start_idx:], start=start_idx):
            if escape_next:
                result.append(char)
                escape_next = False
                continue

            if char == '\\' and in_string:
                escape_next = True
                result.append(char)
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                result.append(char)
                continue

            if not in_string:
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

            result.append(char)

            if not in_string and depth == 0:
                candidate = ''.join(result)
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    break

    # 5. Last resort: Try to fix invalid escape sequences (e.g. \alpha -> \\alpha)
    # This happens when LLMs output LaTeX with single backslashes in JSON strings
    try:
        fixed_text = fix_invalid_escapes(text)
        # Try extracting again from the fixed text
        if fixed_text != text:
            # Recursive call with fixed text, but avoid infinite recursion
            # by checking if we already fixed it or just standard extraction
            # We'll just try the block regex again on fixed text
            matches = re.findall(json_block_pattern, fixed_text, re.DOTALL | re.IGNORECASE)
            for match in matches:
                try:
                    json.loads(match.strip())
                    return match.strip()
                except json.JSONDecodeError:
                    continue
            
            # Or try outermost brackets on fixed text
            array_match = re.search(r'\[.*\]', fixed_text, re.DOTALL)
            if array_match:
                try:
                    candidate = array_match.group(0)
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    pass
    except Exception:
        pass

    return None


def fix_invalid_escapes(text: str) -> str:
    """
    Fix invalid escape sequences in JSON text.
    Replaces \\ not followed by valid escape chars with \\\\.
    """
    def replace_match(match):
        char = match.group(1)
        # Valid escape chars in JSON: " \ / b f n r t u
        if char in '"\\/bfnrtu':
            return match.group(0) # Keep valid escapes as is
        
        # Otherwise, escape the backslash
        return '\\\\' + char

    # Pattern: backslash followed by any character
    return re.sub(r'\\(.)', replace_match, text)



def find_llm_output_files(root_path: Path) -> Iterator[Path]:
    """
    Find all JSON files in llm_output folders within the given directory tree.

    Args:
        root_path: Root directory to search from

    Yields:
        Paths to JSON files found in llm_output folders
    """
    for llm_output_dir in root_path.rglob("llm_output"):
        if llm_output_dir.is_dir():
            for json_file in llm_output_dir.glob("*.json"):
                yield json_file


def process_file(input_path: str | Path, output_path: str | Path | None = None) -> dict:
    """
    Process a JSON file and extract the response section.

    Args:
        input_path: Path to input JSON file
        output_path: Optional path to write output. If None, returns dict without writing.

    Returns:
        The extracted and parsed response as a Python object
    """
    input_path = Path(input_path)

    with open(input_path, 'r') as f:
        input_data = json.load(f)

    # Get the raw response string
    raw_response = input_data.get('response', '')

    # Check if already processed
    if isinstance(raw_response, (list, dict)):
        print(f"Skipping {input_path}: already processed")
        if output_path and Path(output_path) != Path(input_path):
            # If output path is different, write the existing data there
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(input_data, f, indent=2, ensure_ascii=False)
        return input_data

    if not raw_response:
        raise ValueError("Input JSON does not contain a 'response' field")

    # Extract JSON from the response (handles markdown, extra text, etc.)
    extracted_json = extract_json_from_text(raw_response)

    if extracted_json is None:
        raise ValueError("Could not extract valid JSON from response field")

    # Parse the extracted JSON
    response_data = json.loads(extracted_json)

    # Create output structure
    output = {
        "source_file": input_data.get("source_file", ""),
        "model": input_data.get("model", ""),
        "usage": input_data.get("usage"),
        "finish_reason": input_data.get("finish_reason"),
        "reasoning": input_data.get("reasoning", []),
        "raw_response_chars": len(raw_response),
        "response": response_data,
    }

    # Write to file if output path is specified
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"Output written to: {output_path}")

    return output


def process_batch(input_dir: str | Path, output_dir: str | Path | None = None,
                  dry_run: bool = False) -> dict:
    """
    Process all JSON files in llm_output folders within a directory tree.

    Args:
        input_dir: Root directory to search for llm_output folders
        output_dir: Optional root directory for outputs. If None, overwrites input files.
        dry_run: If True, print what would be done without processing

    Returns:
        Summary dict with success/failure counts
    """
    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    results = {"success": 0, "failed": 0, "skipped": 0, "errors": []}

    for json_file in find_llm_output_files(input_dir):
        try:
            # Determine output path
            if output_dir:
                output_dir_path = Path(output_dir)
                # Preserve the relative path structure from input_dir
                rel_path = json_file.relative_to(input_dir)
                out_file = output_dir_path / rel_path
            else:
                out_file = json_file

            if dry_run:
                print(f"Would process: {json_file} -> {out_file}")
                results["skipped"] += 1
            else:
                process_file(json_file, out_file)
                results["success"] += 1
                print(f"Processed: {json_file}")

        except Exception as e:
            results["failed"] += 1
            results["errors"].append({"file": str(json_file), "error": str(e)})
            print(f"Error processing {json_file}: {e}", file=sys.stderr)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract and parse the response section from JSON files. "
                    "Can process single files or batch process llm_output folders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single file
  %(prog)s input.json -o output.json

  # Batch process all llm_output folders in a directory
  %(prog)s data/1-100/ -o processed_data/1-100/

  # Batch process and overwrite original files
  %(prog)s data/1-100/

  # Dry run to see what would be processed
  %(prog)s data/1-100/ --dry-run
        """
    )
    parser.add_argument(
        "input",
        help="Input JSON file path or directory containing llm_output folders"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output JSON file path or directory for batch output "
             "(optional, overwrites input if not specified)"
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty print output to stdout (single file mode only)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without actually processing"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Force batch mode even if input is a file"
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    try:
        # Determine if we're in batch mode
        is_batch = args.batch or input_path.is_dir()

        if is_batch:
            # Batch mode
            results = process_batch(args.input, args.output, args.dry_run)

            print(f"\nSummary: {results['success']} succeeded, "
                  f"{results['failed']} failed, {results['skipped']} skipped")

            if results['errors']:
                print("\nErrors:")
                for err in results['errors'][:10]:  # Show first 10 errors
                    print(f"  {err['file']}: {err['error']}")
                if len(results['errors']) > 10:
                    print(f"  ... and {len(results['errors']) - 10} more")

            sys.exit(1 if results['failed'] > 0 else 0)

        else:
            # Single file mode
            result = process_file(args.input, args.output)

            if not args.output:
                if args.pretty:
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                else:
                    print(json.dumps(result, ensure_ascii=False))

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
