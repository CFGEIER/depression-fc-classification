# Quick Start Guide

Get up and running in 5 minutes!

## 🚀 Installation (2 minutes)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/depression-fc-classification.git
cd depression-fc-classification

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Test installation
python test_parcellation.py
```

---

## 📁 Prepare Your Data (1 minute)

### 1. Organize Your Files

```
your-project-folder/
├── sub-801_ses-01_gordon333_ts.csv  # Subject 1 data
├── sub-814_ses-01_gordon333_ts.csv  # Subject 2 data
├── sub-820_ses-01_gordon333_ts.csv  # Subject 3 data
├── ...
├── subject_metadata.csv              # Metadata with labels
└── gordon_parcellation.csv           # From this repo
```

### 2. Create Metadata File

Create `subject_metadata.csv`:

```csv
subject_id,group
sub-801_ses-01_gordon333_ts,depression
sub-814_ses-01_gordon333_ts,control
sub-820_ses-01_gordon333_ts,depression
...
```

**Important**: 
- `subject_id` must match your data filenames (without `.csv`)
- `group` must be either `control` or `depression`

---

## ⚡ Run Your First Analysis (2 minutes)

### Option 1: Single Network (Fastest)

```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir my_first_results/ \
    --networks Default
```

**Takes**: 30 seconds  
**Tests**: Within-Default Mode Network connectivity

### Option 2: Two Networks (Recommended)

```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir my_first_results/ \
    --networks Default Salience
```

**Takes**: 1 minute  
**Tests**: Default Mode + Salience networks (3 features)

---

## 📊 View Your Results

Look at `my_first_results/metrics.txt`:

```
CLASSIFICATION PERFORMANCE
--------------------------
Accuracy: 0.636
Balanced Accuracy: 0.619
AUC: 0.662
p-value: 0.2188
```

### Interpreting Your Numbers:

**Balanced Accuracy** (most important):
- < 55% = Chance performance (no signal)
- 55-65% = Weak signal (exploratory)
- 65-75% = Good signal (publishable trend)
- > 75% = Strong signal (significant finding)

**p-value**:
- < 0.05 = Statistically significant ⭐
- 0.05-0.10 = Trend-level (reportable in pilot studies)
- > 0.10 = Not significant

**Your result above (61.9% accuracy, p=0.22)**:
- ✅ Better than chance
- ✅ Suggests a trend
- ❌ Not statistically significant
- 💡 Good for pilot study, needs larger sample to confirm

---

## 🎯 Next Steps

### If Results Are Good (>60% accuracy):

**Find the best network combination:**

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

This tests all combinations and shows you the top 10.

### If Results Are Poor (<55% accuracy):

1. **Check data quality:**
   ```bash
   python check_data_quality.py
   ```

2. **Check sample size** (need 25+ per group minimum)

3. **Try different approaches:**
   ```bash
   # Graph metrics (extreme dimensionality reduction)
   python rsfc_classify_graph.py \
       --data_dir . \
       --metadata subject_metadata.csv \
       --out_dir graph_results/
   ```

---

## 💡 Common Issues

### "Subjects missing from metadata"
**Fix**: Add those subjects to `subject_metadata.csv` or remove their data files

### "ROI columns do not match"
**Fix**: Ensure all CSV files have exactly 333 columns

### "Chance-level performance"
**Possible causes**:
- Sample too small (need 25+ per group)
- Data quality issues
- No true difference between groups (null finding is valid!)

---

## 📚 Full Documentation

See [README.md](README.md) for:
- Complete script descriptions
- All available networks
- Multimodal analysis
- Troubleshooting guide
- Methods for papers

---

## 🆘 Need Help?

1. Check [README.md](README.md) for detailed documentation
2. Look at the example commands above
3. Open an issue on GitHub
4. Contact [your.email@example.com]

---

**That's it! You're now running brain connectivity classification.** 🧠✨
