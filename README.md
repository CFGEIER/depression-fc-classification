# Depression Classification Using Resting-State Functional Connectivity

A comprehensive toolkit for classifying depression vs. control groups using resting-state fMRI functional connectivity data with the Gordon 333 brain parcellation.

## 🎯 Overview

This repository provides machine learning tools to:
- Classify depression vs. control subjects using brain connectivity patterns
- Test multiple dimensionality reduction strategies (ROI-level, network-level, graph metrics)
- Incorporate behavioral/clinical data with neuroimaging features
- Systematically search for optimal network combinations
- Generate publication-ready results with statistical validation

## ✨ Key Features

- ✅ **Multiple Analysis Approaches**: ROI-level, network-level, and graph theory metrics
- ✅ **Correct Gordon 333 Parcellation**: Uses actual network assignments
- ✅ **Class Imbalance Handling**: Balanced class weights and stratified cross-validation
- ✅ **Statistical Validation**: Permutation testing with 1000 iterations
- ✅ **Multimodal Analysis**: Combine FC with behavioral/questionnaire data
- ✅ **Systematic Search**: Test all network combinations to find optimal features
- ✅ **Publication-Ready Outputs**: Metrics, visualizations, and p-values

## 📋 Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Analysis Scripts](#analysis-scripts)
- [Interpreting Results](#interpreting-results)
- [Examples](#examples)
- [Citation](#citation)
- [License](#license)

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone the Repository

```bash
git clone https://github.com/CFGEIER/depression-fc-classification.git
cd depression-fc-classification
```

### Step 2: Create Virtual Environment

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python test_parcellation.py
```

You should see:
```
✓ All ROI columns present (1-333)
✓ No duplicate ROI columns
✓ All network IDs valid (1-13)
TEST COMPLETE
```

---

## 📁 Data Preparation

### Required Files

1. **Subject Data Files** (`.csv` format)
   - One CSV file per subject
   - Rows = timepoints (e.g., 300 rows)
   - Columns = ROIs (333 columns for Gordon parcellation)
   - File naming: `sub-XXX_ses-01_gordon333_ts.csv`

2. **Metadata File** (`subject_metadata.csv`)
   ```csv
   subject_id,group
   sub-801_ses-01_gordon333_ts,depression
   sub-814_ses-01_gordon333_ts,control
   sub-820_ses-01_gordon333_ts,depression
   ...
   ```

3. **Gordon Parcellation File** (`gordon_parcellation.csv`)
   - Provided in this repository
   - Maps ROIs to 13 functional networks

### Data Format Example

**Subject file** (`sub-801_ses-01_gordon333_ts.csv`):
```csv
ROI_1,ROI_2,ROI_3,...,ROI_333
0.234,0.156,-0.023,...,0.445
0.267,0.189,-0.012,...,0.478
...
```
- 300 rows (timepoints)
- 333 columns (ROIs)

### Optional: Behavioral Data

To include behavioral/clinical data, add columns to metadata:

```csv
subject_id,group,age,bdi_score,medication
sub-801_ses-01_gordon333_ts,depression,34,28,yes
sub-814_ses-01_gordon333_ts,control,29,2,no
...
```

---

## ⚡ Quick Start

### 1. Check Your Data Quality

```bash
python check_metadata.py --data_dir . --metadata subject_metadata.csv
```

This verifies:
- All data files have matching metadata
- No missing subjects
- Consistent file formats

### 2. Run Your First Analysis

**Single Network (Fastest):**
```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results_default_only/ \
    --networks Default
```

**Two Networks (Recommended):**
```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results_default_salience/ \
    --networks Default Salience
```

### 3. View Results

Results are saved in the output directory:
- `metrics.txt` - Classification performance and p-values
- `network_weights.csv` - Feature importance
- `predictions.csv` - Individual subject predictions

---

## 🛠️ Analysis Scripts

### 1. Network-Level Classification (`rsfc_classify_networks.py`)

**Purpose**: Classify using specific brain networks

**Usage**:
```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results/ \
    --networks Default Salience FrontoParietal
```

**Available Networks**:
- `Default` - Default Mode Network
- `Salience` - Salience Network  
- `FrontoParietal` - Executive Control
- `DorsalAttention` - Attention Control
- `VentralAttention` - Stimulus-Driven Attention
- `CinguloOperc` - Cingulo-Opercular
- `CinguloParietal` - Cingulo-Parietal
- `Visual` - Visual Network
- `Auditory` - Auditory Network
- `SMhand` - Somatomotor Hand
- `SMmouth` - Somatomotor Mouth
- `RetrosplenialTemporal` - Memory Network

### 2. Systematic Network Search (`rsfc_network_search.py`)

**Purpose**: Find the best network combination automatically

**Usage**:
```bash
python rsfc_network_search.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir search_results/ \
    --max_networks 3 \
    --top_n 10 \
    --quick
```

**Parameters**:
- `--max_networks`: Maximum networks per combination (1-6)
- `--top_n`: Number of top results to report
- `--quick`: Skip permutation tests for faster searching

**Time Estimates**:
- `--max_networks 2`: ~2 minutes
- `--max_networks 3`: ~8 minutes  
- `--max_networks 4`: ~20 minutes

### 3. ROI-Level Classification (`rsfc_classify_robust.py`)

**Purpose**: Use all 55,278 ROI-ROI connections with feature selection

**Usage**:
```bash
python rsfc_classify_robust.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --out_dir results_roi_level/
```

**Note**: Requires larger sample sizes (N>50) for stable results

### 4. Graph Theory Metrics (`rsfc_classify_graph.py`)

**Purpose**: Classify using global brain organization metrics

**Usage**:
```bash
python rsfc_classify_graph.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --out_dir results_graph_metrics/
```

**Metrics Computed**:
- Clustering coefficient
- Path length
- Global efficiency
- Modularity
- Small-worldness
- Assortativity

### 5. Multimodal Classification (`rsfc_with_behavioral.py`)

**Purpose**: Combine FC with behavioral/clinical data

**Usage**:
```bash
python rsfc_with_behavioral.py \
    --data_dir . \
    --metadata metadata_with_behavioral.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results_multimodal/ \
    --networks Default Salience \
    --behavioral_features age bdi_score medication
```

---

## 📊 Interpreting Results

### Metrics File (`metrics.txt`)

**Key Metrics**:

1. **Balanced Accuracy** (Most Important)
   - 50% = Chance performance
   - 60-70% = Good performance
   - 70-80% = Excellent performance
   - Use this as primary metric for imbalanced groups

2. **p-value** (Statistical Significance)
   - < 0.05 = Statistically significant
   - < 0.10 = Trend-level (reportable in exploratory studies)
   - > 0.10 = Not significant

3. **AUC** (Area Under Curve)
   - 0.5 = No discrimination
   - 0.6-0.7 = Acceptable
   - 0.7-0.8 = Good
   - 0.8-0.9 = Excellent

4. **Sensitivity** = % depression cases correctly identified
5. **Specificity** = % control cases correctly identified

### Example Results

**Good Result:**
```
Balanced Accuracy: 0.669
AUC: 0.638
p-value: 0.0749
Sensitivity: 0.800
Specificity: 0.538
```
**Interpretation**: Classifier distinguishes groups with trend-level significance. Excellent at finding depression cases (80%), moderate at identifying controls (54%).

**Poor Result:**
```
Balanced Accuracy: 0.467
AUC: 0.454
p-value: 0.5974
Sensitivity: 0.550
Specificity: 0.385
```
**Interpretation**: Chance-level performance. No meaningful discrimination between groups.

### Feature Importance (`network_weights.csv` or `feature_importance.csv`)

Shows which features drive classification:

```csv
network_1,network_2,weight,abs_weight
Default,Default,1.234,1.234        # Within-DMN connectivity (strongest)
Salience,Salience,0.876,0.876      # Within-Salience connectivity
Default,Salience,0.543,0.543       # DMN-Salience connectivity
```

Higher absolute weight = more discriminative feature

---

## 💡 Examples

### Example 1: Find Best Single Network

```bash
# Test all single networks
python rsfc_network_search.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir search_single_networks/ \
    --max_networks 1 \
    --top_n 5 \
    --quick
```

Look at `top_5_combinations.csv` to see which network performs best.

### Example 2: Compare Two Approaches

**Network-level:**
```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results_networks/ \
    --networks Default Salience
```

**Graph metrics:**
```bash
python rsfc_classify_graph.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --out_dir results_graph/
```

Compare `metrics.txt` in each output directory.

### Example 3: Add Clinical Data

```bash
python rsfc_with_behavioral.py \
    --data_dir . \
    --metadata metadata_extended.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir results_multimodal/ \
    --networks Default \
    --behavioral_features age sex bdi_score
```

Check `feature_importance.png` to see if behavioral or FC features dominate.

---

## 📈 Typical Workflow

1. **Check data quality**
   ```bash
   python check_metadata.py --data_dir . --metadata subject_metadata.csv
   ```

2. **Quick exploration** (single networks)
   ```bash
   python rsfc_classify_networks.py \
       --data_dir . \
       --metadata subject_metadata.csv \
       --parcellation gordon_parcellation.csv \
       --out_dir test_default/ \
       --networks Default
   ```

3. **Systematic search** (find best combination)
   ```bash
   python rsfc_network_search.py \
       --data_dir . \
       --metadata subject_metadata.csv \
       --parcellation gordon_parcellation.csv \
       --out_dir search_results/ \
       --max_networks 3 \
       --top_n 10 \
       --quick
   ```

4. **Final analysis** (top combinations with full statistics)
   ```bash
   python rsfc_classify_networks.py \
       --data_dir . \
       --metadata subject_metadata.csv \
       --parcellation gordon_parcellation.csv \
       --out_dir final_results/ \
       --networks <best_combo_from_search>
   ```

5. **Compare to multimodal** (if behavioral data available)
   ```bash
   python rsfc_with_behavioral.py \
       --data_dir . \
       --metadata metadata_with_behavioral.csv \
       --parcellation gordon_parcellation.csv \
       --out_dir multimodal_results/ \
       --networks <best_combo> \
       --behavioral_features age bdi_score
   ```

---

## 📝 Output Files

All scripts generate:

| File | Description |
|------|-------------|
| `metrics.txt` | Classification performance, p-values, confusion matrix |
| `y_true.csv` | True labels for each subject |
| `y_pred.csv` | Predicted labels for each subject |
| `decision_values.csv` | Classifier confidence scores |
| `network_weights.csv` or `feature_importance.csv` | Feature importance rankings |
| `*_heatmap.png` | Visualization of feature weights |

---

## ⚠️ Important Notes

### Sample Size Considerations

- **Minimum recommended**: 25 subjects per group (50 total)
- **Optimal**: 50+ subjects per group (100+ total)
- **Small samples (N<50)**: 
  - Use network-level or graph metrics (fewer features)
  - Focus on trend-level findings (p<0.1)
  - Frame as exploratory/pilot studies

### Feature Selection Guidelines

**Rule of thumb**: Need ~10 subjects per feature

| Sample Size | Recommended Max Features | Best Approach |
|-------------|-------------------------|---------------|
| N=30-40 | 3-4 features | Single network or 2 networks |
| N=50-70 | 5-7 features | 2-3 networks |
| N=80-100 | 8-10 features | 3-4 networks or multimodal |
| N>100 | 10+ features | Any approach |

### Common Issues

**Issue**: "Subjects missing from metadata"
- **Solution**: Add missing subjects to `subject_metadata.csv` or exclude data files

**Issue**: "ROI columns do not match"
- **Solution**: Ensure all subject files have exactly 333 columns in same order

**Issue**: "Chance-level performance (~50%)"
- **Possible causes**: Sample too small, wrong networks, data quality issues, no true difference

---

## 🔬 Methods Description (For Papers)

Use this template for your methods section:

> Resting-state functional connectivity was computed using Pearson correlation with Fisher z-transformation across 333 regions of interest (ROIs) from the Gordon parcellation (Gordon et al., 2016). To address high dimensionality relative to sample size (N=XX), we employed network-level aggregation, reducing features from 55,278 pairwise connections to N network-to-network connections. Classification was performed using logistic regression with L2 regularization and balanced class weights to handle group size imbalance. Cross-validated performance was assessed using 5-fold stratified cross-validation, and statistical significance was determined via permutation testing (1,000 iterations). Primary outcome measures were balanced accuracy and area under the receiver operating characteristic curve (AUC).

---

## 📚 Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{depression_fc_classification,
  title={Depression Classification Using Resting-State Functional Connectivity},
  author={Charles Geier},
  year={2025},
  url={https://github.com/CFGEIER/depression-fc-classification}
}
```

And the Gordon parcellation:

```bibtex
@article{gordon2016generation,
  title={Generation and evaluation of a cortical area parcellation from resting-state correlations},
  author={Gordon, Evan M and Laumann, Timothy O and Adeyemo, Babatunde and Huckins, Jeremy F and Kelley, William M and Petersen, Steven E},
  journal={Cerebral cortex},
  volume={26},
  number={1},
  pages={288--303},
  year={2016}
}
```

---

## 📖 Additional Resources

- **Gordon Parcellation**: [https://mail.nmr.mgh.harvard.edu/pipermail/freesurfer/2017-April/051470.html](https://mail.nmr.mgh.harvard.edu/pipermail/freesurfer/2017-April/051470.html)
- **Scikit-learn Documentation**: [https://scikit-learn.org/](https://scikit-learn.org/)
- **Depression FC Literature**: See `REFERENCES.md`

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🆘 Support

- **Issues**: [GitHub Issues](https://github.com/CFGEIER/depression-fc-classification/issues)
- **Questions**: Open a discussion or contact [Charles.Geier@uga.edu]

---

## 🙏 Acknowledgments

- Gordon parcellation by Gordon et al. (2016)
- Built with Python, scikit-learn, NumPy, and pandas
- Developed for neuroimaging research in depression

---

**Last Updated**: October 2025  
**Version**: 1.0.0
