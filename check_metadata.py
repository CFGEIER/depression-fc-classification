#!/usr/bin/env python3
"""
Metadata Completeness Checker
------------------------------
Diagnoses missing metadata issues by comparing:
- CSV files in data directory
- Subject IDs in metadata file

Usage:
    python check_metadata.py --data_dir . --metadata subject_metadata.csv
"""
import argparse
import os
import glob
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Check metadata completeness")
    parser.add_argument("--data_dir", required=True, help="Directory with CSV files")
    parser.add_argument("--metadata", required=True, help="Metadata CSV file")
    args = parser.parse_args()
    
    print("=" * 70)
    print("METADATA COMPLETENESS CHECK")
    print("=" * 70)
    
    # Get all CSV files
    all_csvs = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    metadata_basename = os.path.basename(args.metadata)
    
    # Remove metadata file itself from the list
    data_csvs = [f for f in all_csvs if os.path.basename(f) != metadata_basename]
    
    print(f"\n1. DATA FILES")
    print("-" * 70)
    print(f"Total CSV files found: {len(all_csvs)}")
    print(f"Data files (excluding metadata): {len(data_csvs)}")
    
    # Extract subject IDs from filenames
    subject_ids_from_files = set()
    for f in data_csvs:
        sid = Path(f).stem  # Filename without extension
        subject_ids_from_files.add(sid)
    
    print(f"\nSubject IDs from filenames:")
    for sid in sorted(subject_ids_from_files):
        print(f"  - {sid}")
    
    # Load metadata
    print(f"\n2. METADATA FILE: {args.metadata}")
    print("-" * 70)
    
    try:
        meta = pd.read_csv(args.metadata)
    except Exception as e:
        print(f"ERROR loading metadata: {e}")
        return
    
    print(f"Rows in metadata: {len(meta)}")
    print(f"Columns: {list(meta.columns)}")
    
    if "subject_id" not in meta.columns:
        print("\n⚠️  WARNING: 'subject_id' column not found in metadata!")
        print("   Available columns:", list(meta.columns))
        return
    
    subject_ids_from_metadata = set(meta["subject_id"].values)
    
    print(f"\nSubject IDs in metadata ({len(subject_ids_from_metadata)} total):")
    for sid in sorted(subject_ids_from_metadata):
        print(f"  - {sid}")
    
    # Check for group labels
    if "group" in meta.columns:
        print(f"\nGroup distribution:")
        print(meta["group"].value_counts().to_string())
    
    # Compare
    print(f"\n3. COMPARISON")
    print("-" * 70)
    
    # Files WITH metadata
    files_with_metadata = subject_ids_from_files & subject_ids_from_metadata
    print(f"✓ Files WITH metadata: {len(files_with_metadata)}")
    if files_with_metadata:
        for sid in sorted(files_with_metadata):
            print(f"  - {sid}")
    
    # Files WITHOUT metadata (PROBLEM!)
    files_without_metadata = subject_ids_from_files - subject_ids_from_metadata
    print(f"\n⚠️  Files WITHOUT metadata: {len(files_without_metadata)}")
    if files_without_metadata:
        print("These files will be IGNORED in analysis:")
        for sid in sorted(files_without_metadata):
            print(f"  - {sid}")
            # Check if there's a similar ID in metadata (might be naming mismatch)
            for meta_id in subject_ids_from_metadata:
                if sid in meta_id or meta_id in sid:
                    print(f"      → Possible match in metadata: {meta_id}")
    
    # Metadata WITHOUT files
    metadata_without_files = subject_ids_from_metadata - subject_ids_from_files
    print(f"\n⚠️  Metadata WITHOUT corresponding files: {len(metadata_without_files)}")
    if metadata_without_files:
        print("These subjects are in metadata but have no data files:")
        for sid in sorted(metadata_without_files):
            print(f"  - {sid}")
            # Check if there's a similar filename
            for file_id in subject_ids_from_files:
                if sid in file_id or file_id in sid:
                    print(f"      → Possible match in files: {file_id}")
    
    # Summary
    print(f"\n4. SUMMARY")
    print("-" * 70)
    print(f"Total data files: {len(subject_ids_from_files)}")
    print(f"Total metadata entries: {len(subject_ids_from_metadata)}")
    print(f"Valid matches (will be used): {len(files_with_metadata)}")
    print(f"Files missing metadata (will be ignored): {len(files_without_metadata)}")
    print(f"Metadata missing files (unused): {len(metadata_without_files)}")
    
    # Specific file checks
    print(f"\n5. SPECIAL FILES TO INVESTIGATE")
    print("-" * 70)
    
    # Check combined_data_gordon
    if "combined_data_gordon" in subject_ids_from_files:
        print("\n⚠️  FOUND: combined_data_gordon.csv")
        combined_file = os.path.join(args.data_dir, "combined_data_gordon.csv")
        try:
            df = pd.read_csv(combined_file)
            print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
            print(f"   → This has {df.shape[0]} timepoints!")
            if df.shape[0] > 500:
                print(f"   → SUSPICIOUS: Most subjects have ~300 timepoints")
                print(f"   → Is this multiple subjects concatenated?")
                possible_subjects = df.shape[0] // 300
                print(f"   → Could be ~{possible_subjects} subjects combined")
        except Exception as e:
            print(f"   Error reading file: {e}")
    
    # Recommendations
    print(f"\n6. RECOMMENDATIONS")
    print("-" * 70)
    
    if len(files_without_metadata) > 0:
        print("\n⚠️  ACTION REQUIRED: You have files without metadata")
        print("\nOptions:")
        print("1. Add missing entries to metadata file")
        print("2. Check for ID naming mismatches (e.g., 'sub-801' vs '801')")
        print("3. Exclude these files if they're not valid subjects")
        
        print("\nTo fix, edit your metadata CSV to include:")
        for sid in sorted(files_without_metadata):
            print(f"   {sid},<control or depression>")
    
    if "combined_data_gordon" in subject_ids_from_files:
        print("\n⚠️  ACTION REQUIRED: Investigate combined_data_gordon.csv")
        print("   This file appears to have multiple subjects combined")
        print("   Options:")
        print("   1. Split it into individual subject files")
        print("   2. Remove it from analysis if it's not a real subject")
        print("   3. Determine if it's actually one valid subject with long scan")
    
    if len(metadata_without_files) > 0:
        print("\n📝 NOTE: Some metadata entries don't have data files")
        print("   These entries will be ignored (not a problem)")
    
    if len(files_with_metadata) < 25:
        print(f"\n⚠️  SAMPLE SIZE WARNING:")
        print(f"   Only {len(files_with_metadata)} subjects will be used in analysis")
        print(f"   This may be too small for reliable classification")
        print(f"   Recommended minimum: 50 subjects (25 per group)")
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
