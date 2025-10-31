# Data Format Guide

This document shows exactly what your data files should look like.

## 📊 Subject Data Files

### Format Requirements

- **File format**: CSV (comma-separated values)
- **Rows**: Timepoints (typically 200-500)
- **Columns**: 333 ROIs from Gordon parcellation
- **Values**: Numeric (time series data)
- **Naming**: `sub-XXX_ses-YY_gordon333_ts.csv` (or any consistent naming)

### Example File (`sub-801_ses-01_gordon333_ts.csv`)

```csv
ROI_1,ROI_2,ROI_3,ROI_4,...,ROI_333
0.234,0.156,-0.023,0.189,...,0.445
0.267,0.189,-0.012,0.203,...,0.478
0.298,0.234,0.001,0.221,...,0.501
...
```

**Dimensions**: 300 rows (timepoints) × 333 columns (ROIs)

### What Each Value Represents

- **Each row** = one timepoint (e.g., TR in fMRI)
- **Each column** = one brain region (ROI)
- **Each value** = BOLD signal at that timepoint in that region

### Important Notes

✅ **DO**:
- Use numeric values (can be positive or negative)
- Have exactly 333 columns
- Use consistent column order across all subjects
- Include column headers (ROI_1, ROI_2, etc.)

❌ **DON'T**:
- Include subject ID in the data file
- Include non-numeric values (NaN, Inf, text)
- Have different numbers of columns for different subjects
- Change column order between subjects

---

## 📋 Metadata File (`subject_metadata.csv`)

### Minimum Required Format

```csv
subject_id,group
sub-801_ses-01_gordon333_ts,depression
sub-814_ses-01_gordon333_ts,control
sub-820_ses-01_gordon333_ts,depression
sub-825_ses-01_gordon333_ts,control
sub-830_ses-01_gordon333_ts,control
sub-835_ses-01_gordon333_ts,depression
```

**Requirements**:
- Column 1: `subject_id` (must match data filenames without `.csv`)
- Column 2: `group` (must be either `control` or `depression`)

### Extended Format (with behavioral data)

```csv
subject_id,group,age,sex,bdi_score,medication,education_years
sub-801_ses-01_gordon333_ts,depression,34,F,28,yes,16
sub-814_ses-01_gordon333_ts,control,29,M,2,no,18
sub-820_ses-01_gordon333_ts,depression,42,F,31,yes,14
sub-825_ses-01_gordon333_ts,control,38,M,1,no,16
sub-830_ses-01_gordon333_ts,control,45,F,3,no,20
sub-835_ses-01_gordon333_ts,depression,31,M,25,yes,12
```

**Additional columns can include**:
- Demographics: age, sex, education
- Clinical: symptom scores (BDI, HAM-D, etc.), medication status
- Episode info: first_episode, duration_weeks, number_episodes

### Categorical Variables

For categorical variables (sex, medication, etc.):
- Use consistent labels: `M`/`F`, `yes`/`no`, `medicated`/`unmedicated`
- Can be text or numeric: `0`/`1`, `control`/`patient`

### Missing Values

If you have missing behavioral data:
- Leave cell empty or use `NA`
- Script will impute with mean values
- Better to have complete data!

---

## 🗂️ Gordon Parcellation File (`gordon_parcellation.csv`)

**Provided in this repository** - you don't need to create this!

### Format

```csv
column,network,name
1,1,L_Default_1
2,2,L_SMhand_2
3,3,L_SMmouth_3
4,1,L_Default_4
5,4,L_Visual_5
...
333,10,R_VentralAttn_333
```

**Columns**:
- `column`: ROI number (1-333)
- `network`: Network ID (1-13)
- `name`: Region name

**Network IDs**:
1. Default Mode Network
2. Somatomotor Hand
3. Somatomotor Mouth
4. Visual
5. Frontoparietal
6. Auditory
7. Cingulo-Parietal
8. Retrosplenial-Temporal
9. Cingulo-Opercular
10. Ventral Attention
11. Salience
12. Dorsal Attention
13. None (unassigned)

---

## 📁 Complete Directory Structure

### Minimal Setup

```
your-project/
├── rsfc_classify_networks.py        # Downloaded from GitHub
├── gordon_parcellation.csv           # Downloaded from GitHub
├── requirements.txt                  # Downloaded from GitHub
├── subject_metadata.csv              # YOU CREATE THIS
├── sub-801_ses-01_gordon333_ts.csv  # YOUR DATA
├── sub-814_ses-01_gordon333_ts.csv  # YOUR DATA
├── sub-820_ses-01_gordon333_ts.csv  # YOUR DATA
└── ...
```

### Full Setup (with all scripts)

```
your-project/
├── rsfc_classify_networks.py
├── rsfc_classify_robust.py
├── rsfc_classify_graph.py
├── rsfc_network_search.py
├── rsfc_with_behavioral.py
├── check_metadata.py
├── check_data_quality.py
├── test_parcellation.py
├── gordon_parcellation.csv
├── requirements.txt
├── subject_metadata.csv
├── sub-801_ses-01_gordon333_ts.csv
├── sub-814_ses-01_gordon333_ts.csv
└── ...
```

---

## ✅ Data Validation Checklist

Before running analysis, verify:

- [ ] All subject files have exactly 333 columns
- [ ] All subject files have the same column order
- [ ] All subject files contain only numeric values (no NaN, Inf, or text)
- [ ] Metadata file has `subject_id` and `group` columns
- [ ] Subject IDs in metadata match filenames (without .csv extension)
- [ ] Group labels are either `control` or `depression` (lowercase)
- [ ] All data files are in the same directory
- [ ] `gordon_parcellation.csv` is in the same directory

**Quick validation**:

```bash
python check_metadata.py --data_dir . --metadata subject_metadata.csv
```

---

## 🔧 Common Data Format Issues

### Issue 1: Wrong Number of Columns

**Problem**: Subject file has 100 columns instead of 333

**Cause**: Used different parcellation or wrong data extraction

**Fix**: Re-extract time series using Gordon 333 parcellation

### Issue 2: Space-Delimited Instead of Comma-Delimited

**Problem**: Data looks like: `0.234 0.156 -0.023 ...`

**Fix**: Scripts can handle this automatically, but save as comma-separated if possible

### Issue 3: No Column Headers

**Problem**: First row is data instead of column names

**Fix**: Add header row: `ROI_1,ROI_2,ROI_3,...,ROI_333`

### Issue 4: Subject ID Mismatch

**Problem**: 
- Filename: `subject_801.csv`
- Metadata: `sub-801_ses-01_gordon333_ts`

**Fix**: Make them match! Either rename files or update metadata

### Issue 5: Different Timepoints per Subject

**Problem**: Some subjects have 300 timepoints, others have 250

**Fix**: This is OK! Timepoints can vary. Only columns (333 ROIs) must be consistent.

---

## 📏 Size Guidelines

### Typical File Sizes

**Subject data file**: 
- 300 timepoints × 333 ROIs
- File size: ~1-5 MB per subject

**Metadata file**:
- Tiny (few KB)
- One row per subject

**Gordon parcellation**:
- 333 rows
- ~10 KB

### Total Data Volume

For a study with 50 subjects:
- Subject data: ~50-250 MB total
- Metadata: < 1 MB
- Results: ~1-10 MB per analysis

---

## 📖 Example: Creating Metadata from Subject List

If you have subject files but no metadata:

```python
import os
import pandas as pd

# Get all CSV files
files = [f for f in os.listdir('.') if f.endswith('_gordon333_ts.csv')]

# Create metadata (you need to fill in the groups!)
metadata = pd.DataFrame({
    'subject_id': [f.replace('.csv', '') for f in files],
    'group': ['depression'] * len(files)  # UPDATE THIS!
})

# Save
metadata.to_csv('subject_metadata.csv', index=False)

print(f"Created metadata for {len(files)} subjects")
print("Now edit subject_metadata.csv and change 'group' to correct labels!")
```

---

## 🆘 Still Confused?

1. Look at the example files in `examples/` directory (if provided)
2. Run `python check_metadata.py` to validate your data
3. Open an issue on GitHub with your data format question
4. Check the main README for more details

---

**Remember**: Getting the data format right is the most important step! Take time to verify everything matches before running analyses.
