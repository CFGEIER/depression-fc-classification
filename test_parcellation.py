#!/usr/bin/env python3
"""
Test Gordon Parcellation Loading
---------------------------------
Quick test to verify the parcellation file is loaded correctly.
"""
import pandas as pd

parcellation_file = "gordon_parcellation.csv"

print("=" * 70)
print("GORDON PARCELLATION TEST")
print("=" * 70)

# Load the parcellation
parc_df = pd.read_csv(parcellation_file)

print(f"\nFile: {parcellation_file}")
print(f"Rows: {len(parc_df)} (expecting 333)")
print(f"Columns: {list(parc_df.columns)}")

# Network ID to name mapping
network_names_map = {
    1: 'Default',
    2: 'SMhand',
    3: 'SMmouth',
    4: 'Visual',
    5: 'FrontoParietal',
    6: 'Auditory',
    7: 'CinguloParietal',
    8: 'RetrosplenialTemporal',
    9: 'CinguloOperc',
    10: 'VentralAttention',
    11: 'Salience',
    12: 'DorsalAttention',
    13: 'None'
}

print(f"\nNetwork assignments:")
print("-" * 70)

for net_id in sorted(network_names_map.keys()):
    net_name = network_names_map[net_id]
    roi_count = (parc_df['network'] == net_id).sum()
    
    if roi_count > 0:
        roi_indices = parc_df[parc_df['network'] == net_id]['column'].values
        print(f"Network {net_id:2d} ({net_name:24s}): {roi_count:3d} ROIs (columns {roi_indices[0]}-{roi_indices[-1]})")

print(f"\nTotal ROIs: {len(parc_df)}")
print(f"Total networks with ROIs: {parc_df['network'].nunique()}")

# Check for any issues
print(f"\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

# Check column range
expected_columns = set(range(1, 334))
actual_columns = set(parc_df['column'].values)

if expected_columns == actual_columns:
    print("✓ All ROI columns present (1-333)")
else:
    missing = expected_columns - actual_columns
    extra = actual_columns - expected_columns
    if missing:
        print(f"⚠️  Missing columns: {sorted(missing)}")
    if extra:
        print(f"⚠️  Extra columns: {sorted(extra)}")

# Check for duplicates
duplicates = parc_df['column'].duplicated()
if duplicates.any():
    print(f"⚠️  Duplicate ROI columns found: {parc_df[duplicates]['column'].values}")
else:
    print("✓ No duplicate ROI columns")

# Check network IDs
valid_networks = set(network_names_map.keys())
actual_networks = set(parc_df['network'].values)

if actual_networks.issubset(valid_networks):
    print("✓ All network IDs valid (1-13)")
else:
    invalid = actual_networks - valid_networks
    print(f"⚠️  Invalid network IDs: {invalid}")

print("\n" + "=" * 70)
print("TEST COMPLETE")
print("=" * 70)
