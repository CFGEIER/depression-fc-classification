#!/usr/bin/env python3
"""
List Missing Subjects
--------------------
Shows which data files don't have metadata entries.
"""
import glob
import pandas as pd
from pathlib import Path

# Get all CSV files
all_csvs = sorted(glob.glob("*.csv"))

# Files to exclude
exclude_files = ['subject_metadata.csv', 'gordon_parcellation.csv', 'gordan_parcellation.csv']
data_files = [f for f in all_csvs if f not in exclude_files]

# Extract subject IDs from filenames
subject_ids_from_files = set()
for f in data_files:
    sid = Path(f).stem
    subject_ids_from_files.add(sid)

print(f"Total data files found: {len(subject_ids_from_files)}")
print("\nSubject IDs from data files:")
for sid in sorted(subject_ids_from_files):
    print(f"  {sid}")

# Load metadata
meta = pd.read_csv('subject_metadata.csv')
subject_ids_from_metadata = set(meta['subject_id'].values)

print(f"\n\nTotal subjects in metadata: {len(subject_ids_from_metadata)}")
print("\nSubject IDs in metadata:")
for sid in sorted(subject_ids_from_metadata):
    print(f"  {sid}")

# Find missing
missing = subject_ids_from_files - subject_ids_from_metadata

print(f"\n\n{'='*70}")
print(f"SUBJECTS WITH DATA BUT NO METADATA: {len(missing)}")
print(f"{'='*70}")

if missing:
    print("\nThese subjects will be IGNORED in analysis:")
    for sid in sorted(missing):
        print(f"  {sid}")
    
    print(f"\n\nTo add them to metadata, append these lines to subject_metadata.csv:")
    print("-" * 70)
    for sid in sorted(missing):
        print(f"{sid},<control or depression>")
else:
    print("All data files have metadata entries!")

# Also check reverse
metadata_without_files = subject_ids_from_metadata - subject_ids_from_files
if metadata_without_files:
    print(f"\n\n{'='*70}")
    print(f"METADATA ENTRIES WITHOUT DATA FILES: {len(metadata_without_files)}")
    print(f"{'='*70}")
    for sid in sorted(metadata_without_files):
        print(f"  {sid}")
