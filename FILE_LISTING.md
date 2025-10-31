# Complete File List for GitHub Repository

All files you need to create a professional, user-friendly GitHub repository.

## 📚 Documentation Files (6 files)

| File | Purpose | Size |
|------|---------|------|
| **README.md** | Main documentation - installation, usage, examples | ~30 KB |
| **QUICKSTART.md** | Get running in 5 minutes | ~5 KB |
| **DATA_FORMAT.md** | Detailed data format specifications | ~8 KB |
| **REPOSITORY_SETUP_GUIDE.md** | How to upload everything to GitHub | ~7 KB |
| **GITHUB_UPLOAD_CHECKLIST.md** | Step-by-step upload checklist | ~5 KB |
| **LICENSE** | MIT License (standard open source) | ~1 KB |

**Total documentation**: ~56 KB

---

## 🐍 Python Scripts (9 files)

### Core Analysis Scripts (5 files)

| File | Purpose | What It Does |
|------|---------|--------------|
| **rsfc_classify_networks.py** | Network-level classification | Groups ROIs into networks, tests specific network combinations |
| **rsfc_classify_robust.py** | ROI-level classification | Uses all 55,278 connections with feature selection |
| **rsfc_classify_graph.py** | Graph theory classification | Computes global brain metrics (clustering, efficiency, etc.) |
| **rsfc_network_search.py** | Systematic network search | Tests all network combinations to find the best |
| **rsfc_with_behavioral.py** | Multimodal classification | Combines FC with behavioral/clinical data |

### Utility Scripts (4 files)

| File | Purpose | What It Does |
|------|---------|--------------|
| **check_metadata.py** | Metadata validation | Finds missing metadata, checks file-metadata matching |
| **check_data_quality.py** | Data quality checks | Examines timepoints, zero-variance ROIs, outliers |
| **list_missing_subjects.py** | Find missing subjects | Lists subjects with data but no metadata |
| **test_parcellation.py** | Test parcellation | Verifies gordon_parcellation.csv loads correctly |

**Total scripts**: ~1.2 MB combined

---

## 📊 Data Files (1 file)

| File | Purpose | Size | Notes |
|------|---------|------|-------|
| **gordon_parcellation.csv** | Gordon 333 network assignments | ~12 KB | Maps 333 ROIs to 13 networks |

---

## ⚙️ Configuration Files (2 files)

| File | Purpose | What It Contains |
|------|---------|------------------|
| **requirements.txt** | Python dependencies | numpy, pandas, scikit-learn, matplotlib, scipy |
| **.gitignore** | Files to exclude from Git | Excludes venv, outputs, __pycache__, etc. |

---

## 📦 Complete Package Summary

### By Category:

```
Documentation:     6 files   (~56 KB)
Python Scripts:    9 files   (~1.2 MB)
Data Files:        1 file    (~12 KB)
Configuration:     2 files   (~1 KB)
─────────────────────────────────────
TOTAL:            18 files   (~1.3 MB)
```

### File List (Alphabetical):

```
.gitignore
check_data_quality.py
check_metadata.py
DATA_FORMAT.md
GITHUB_UPLOAD_CHECKLIST.md
gordon_parcellation.csv
LICENSE
list_missing_subjects.py
QUICKSTART.md
README.md
REPOSITORY_SETUP_GUIDE.md
requirements.txt
rsfc_classify_graph.py
rsfc_classify_networks.py
rsfc_classify_robust.py
rsfc_network_search.py
rsfc_with_behavioral.py
test_parcellation.py
```

---

## 🎯 What Each Script Does (Detailed)

### rsfc_classify_networks.py
**Command**:
```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results/ \
    --networks Default Salience
```

**What it does**:
1. Loads ROI timeseries for each subject
2. Computes connectivity (correlation) between all ROI pairs
3. Aggregates to network level (e.g., within-DMN, between-DMN-Salience)
4. Trains classifier on network features
5. Cross-validates and permutation tests
6. Outputs: metrics.txt, predictions, feature importance

**Best for**: Theory-driven analysis with specific networks

---

### rsfc_classify_robust.py
**Command**:
```bash
python rsfc_classify_robust.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --out_dir results_roi/
```

**What it does**:
1. Uses ALL 55,278 ROI-ROI connections
2. L1 regularization (Lasso) for feature selection
3. Identifies specific connections that differ
4. Cross-validates and tests significance

**Best for**: Large samples (N>50), finding specific connections

---

### rsfc_classify_graph.py
**Command**:
```bash
python rsfc_classify_graph.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --out_dir results_graph/
```

**What it does**:
1. Computes graph theory metrics (clustering, efficiency, modularity, etc.)
2. Reduces to ~16 features per subject
3. Classifies based on global brain organization
4. Identifies which metrics differ between groups

**Best for**: Very small samples (N<40), global organization questions

---

### rsfc_network_search.py
**Command**:
```bash
python rsfc_network_search.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir search/ \
    --max_networks 3 \
    --top_n 10 \
    --quick
```

**What it does**:
1. Tests EVERY possible network combination (e.g., 1, 2, 3 networks)
2. Ranks by performance
3. Shows top N combinations
4. Saves all results to CSV

**Best for**: Finding optimal networks without bias

---

### rsfc_with_behavioral.py
**Command**:
```bash
python rsfc_with_behavioral.py \
    --data_dir . \
    --metadata metadata_extended.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir multimodal/ \
    --networks Default Salience \
    --behavioral_features age bdi_score
```

**What it does**:
1. Computes FC features (like rsfc_classify_networks.py)
2. Extracts behavioral features from metadata
3. Combines FC + behavioral into one model
4. Shows which type of features matter most

**Best for**: Comparing FC vs clinical features, multimodal analysis

---

### check_metadata.py
**Command**:
```bash
python check_metadata.py \
    --data_dir . \
    --metadata subject_metadata.csv
```

**What it does**:
1. Lists all CSV files in directory
2. Lists all subjects in metadata
3. Finds mismatches (data without metadata, metadata without data)
4. Identifies naming inconsistencies

**Best for**: Diagnosing data loading problems

---

### check_data_quality.py
**Command**:
```bash
python check_data_quality.py
```

**What it does**:
1. Loads all subject data files
2. Checks timepoints (should be ~300)
3. Counts zero-variance ROIs (data quality indicator)
4. Finds outliers
5. Flags suspicious files

**Best for**: Before running analyses, finding bad data

---

### list_missing_subjects.py
**Command**:
```bash
python list_missing_subjects.py
```

**What it does**:
1. Simple script to list subjects with data but no metadata
2. Provides template lines to add to metadata

**Best for**: Quick check of missing subjects

---

### test_parcellation.py
**Command**:
```bash
python test_parcellation.py
```

**What it does**:
1. Loads gordon_parcellation.csv
2. Verifies 333 ROIs present
3. Checks network assignments valid
4. Shows network sizes

**Best for**: Testing installation, verifying parcellation file

---

## 📋 Which Scripts Do You Need?

### Minimal Setup (Quick Start)
```
✅ README.md
✅ QUICKSTART.md
✅ requirements.txt
✅ rsfc_classify_networks.py
✅ gordon_parcellation.csv
✅ test_parcellation.py
```
**Use case**: Just want to run basic network-level classification

### Standard Setup (Most Users)
```
✅ All documentation files
✅ rsfc_classify_networks.py
✅ rsfc_network_search.py
✅ gordon_parcellation.csv
✅ check_metadata.py
✅ test_parcellation.py
```
**Use case**: Comprehensive analysis with network search

### Complete Setup (Advanced Users)
```
✅ ALL 18 files
```
**Use case**: Want all analysis options, quality checks, multimodal analysis

---

## 🎓 How They Work Together

### Typical Analysis Workflow:

```
1. test_parcellation.py
   ↓ (verify setup)
   
2. check_metadata.py
   ↓ (find data issues)
   
3. check_data_quality.py
   ↓ (check file quality)
   
4. rsfc_classify_networks.py (quick test)
   ↓ (try single network)
   
5. rsfc_network_search.py
   ↓ (find best combination)
   
6. rsfc_classify_networks.py (final)
   ↓ (run best combo with full stats)
   
7. rsfc_with_behavioral.py (optional)
   ↓ (add clinical data)
   
Result: Publication-ready findings!
```

---

## 💾 Storage Requirements

### Source Files (What you upload):
- Total: ~1.3 MB
- Tiny! Easy to share and download

### With Your Data (typical study):
- 50 subjects × 2 MB each = 100 MB
- Metadata: < 1 MB
- Results: 1-10 MB per analysis
- **Total**: ~150 MB

### With Results (after analyses):
- Original data: 100 MB
- 10 different analyses: 50 MB
- **Total**: ~150 MB

Everything fits easily on GitHub (100 MB limit per file, your files are tiny!)

---

## ✅ Pre-Upload Checklist

- [ ] All 18 files present
- [ ] README.md personalized (YOUR_USERNAME, your email)
- [ ] LICENSE personalized (your name)
- [ ] Tested locally (optional)
- [ ] Ready to upload!

---

## 🚀 Quick Upload

```bash
# Your 18 files should be in one folder
cd /path/to/your/folder

# Count files (should be 18)
ls -1 | wc -l

# Upload to GitHub (web interface or command line)
```

---

## 📞 Questions?

- **"Do I need all 18 files?"** - No, but recommended for completeness
- **"Can I add my own scripts?"** - Yes! Fork and modify
- **"What if I find a bug?"** - Open an issue or fix and pull request
- **"Can I use this commercially?"** - Yes, MIT license allows it

---

## 🎉 You Have Everything!

With these 18 files, you have a:
- ✅ Complete analysis toolkit
- ✅ Professional documentation
- ✅ User-friendly guides
- ✅ Quality checking tools
- ✅ Publication-ready methods
- ✅ Open science contribution

**Ready to upload and share with the world!** 🌍

---

**Last Updated**: January 2025  
**Total Files**: 18  
**Total Size**: ~1.3 MB  
**Installation Time**: 2 minutes  
**Analysis Time**: 5 minutes - 2 hours (depending on approach)
