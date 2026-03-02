import time
from pathlib import Path

root = Path("processed_output/1-100")
target = "verification_report.json"
now = time.time()
limit = 30 * 60 # 30 mins

print(f"Searching in {root.absolute()}")
count = 0
if not root.exists():
    print(f"Root {root} does not exist!")
    exit(1)

for path in root.rglob(target):
    try:
        mtime = path.stat().st_mtime
        age = now - mtime
        if age < limit:
            print(f"FOUND (age {age:.1f}s): {path}")
            count += 1
    except Exception as e:
        print(f"Error accessing {path}: {e}")

print(f"Found {count} recent reports.")
