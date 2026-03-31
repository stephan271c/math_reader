
import os

root_dir = 'processed_data'
count = 0
split_dir_count = 0

print("Starting count...")

for dirpath, dirnames, filenames in os.walk(root_dir):
    if os.path.basename(dirpath) == 'split':
        split_dir_count += 1
        md_files = [f for f in filenames if f.endswith('.md')]
        count += len(md_files)
        if split_dir_count % 100 == 0:
            print(f"Processed {split_dir_count} split directories. Current count: {count}")

print(f"Total MD files in split directories: {count}")
print(f"Total split directories found: {split_dir_count}")
