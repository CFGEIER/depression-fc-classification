#!/usr/bin/env python3
"""
Data Quality Check
-----------------
Examines basic quality metrics for all subjects.
"""
import pandas as pd
import numpy as np
import glob
from pathlib import Path

print("=" * 70)
print("DATA QUALITY CHECK")
print("=" * 70)

# Load metadata
meta = pd.read_csv('subject_metadata.csv')
subjects_with_metadata = set(meta['subject_id'].values)

# Get all data files
exclude_files = ['subject_metadata.csv', 'gordon_parcellation.csv', 'gordan_parcellation.csv']
data_files = [f for f in glob.glob("*.csv") if f not in exclude_files]

print(f"\nAnalyzing {len(data_files)} data files...\n")

results = []

for filepath in sorted(data_files):
    sid = Path(filepath).stem
    
    # Load data
    try:
        df = pd.read_csv(filepath)
        
        # Check if it's space-delimited in single column
        if len(df.columns) == 1:
            df = pd.read_csv(filepath, sep=r'\s+', header=None)
        
        n_timepoints = df.shape[0]
        n_rois = df.shape[1]
        
        # Quality metrics
        has_nans = df.isna().any().any()
        has_infs = np.isinf(df.values).any()
        
        # Zero variance check
        variances = df.var(axis=0)
        n_zero_var = (variances < 1e-10).sum()
        
        # Mean signal
        mean_signal = df.values.mean()
        std_signal = df.values.std()
        
        # Check if in metadata
        in_metadata = sid in subjects_with_metadata
        group = meta[meta['subject_id'] == sid]['group'].values[0] if in_metadata else "MISSING"
        
        results.append({
            'subject_id': sid,
            'in_metadata': in_metadata,
            'group': group,
            'timepoints': n_timepoints,
            'rois': n_rois,
            'has_nans': has_nans,
            'has_infs': has_infs,
            'zero_var_rois': n_zero_var,
            'mean_signal': mean_signal,
            'std_signal': std_signal
        })
        
    except Exception as e:
        print(f"ERROR loading {filepath}: {e}")

# Convert to DataFrame
df_results = pd.DataFrame(results)

# Summary by metadata status
print("SUBJECTS WITH METADATA (used in analysis):")
print("-" * 70)
with_meta = df_results[df_results['in_metadata']]
print(with_meta[['subject_id', 'group', 'timepoints', 'zero_var_rois']].to_string(index=False))

print("\n\nSUBJECTS WITHOUT METADATA (ignored in analysis):")
print("-" * 70)
without_meta = df_results[~df_results['in_metadata']]
if len(without_meta) > 0:
    print(without_meta[['subject_id', 'timepoints', 'zero_var_rois']].to_string(index=False))
else:
    print("None")

# Quality summary
print("\n\nQUALITY SUMMARY:")
print("=" * 70)

print("\nTimepoints distribution:")
print(df_results.groupby('timepoints').size())

print("\nZero-variance ROIs:")
print(f"  Min: {df_results['zero_var_rois'].min()}")
print(f"  Max: {df_results['zero_var_rois'].max()}")
print(f"  Mean: {df_results['zero_var_rois'].mean():.1f}")
print(f"  Subjects with >50 zero-var ROIs: {(df_results['zero_var_rois'] > 50).sum()}")

if df_results['has_nans'].any():
    print(f"\n⚠️  WARNING: {df_results['has_nans'].sum()} subjects have NaN values")

if df_results['has_infs'].any():
    print(f"⚠️  WARNING: {df_results['has_infs'].sum()} subjects have Inf values")

# Flag suspicious subjects
print("\n\nSUSPICIOUS SUBJECTS:")
print("-" * 70)

suspicious = df_results[
    (df_results['timepoints'] != df_results['timepoints'].mode()[0]) |
    (df_results['zero_var_rois'] > 100) |
    (df_results['has_nans']) |
    (df_results['has_infs'])
]

if len(suspicious) > 0:
    print(suspicious[['subject_id', 'in_metadata', 'timepoints', 'zero_var_rois']].to_string(index=False))
else:
    print("None found")

print("\n" + "=" * 70)
