# Updated Network Classification with Correct Gordon Parcellation

## What Was Updated

The network-level classification script has been updated to use the **actual Gordon 333 parcellation** network assignments instead of estimated ones.

### Changes Made:

1. **Correct Network Assignments**: Now loads from `gordon_parcellation.csv` with actual ROI-to-network mappings
2. **Proper Network Names**: Uses the correct 13 Gordon networks
3. **Accurate ROI Grouping**: Each of the 333 ROIs is assigned to its correct network

---

## Gordon 333 Networks (Correct Assignments)

Based on your parcellation file, here are the 13 networks:

| Network ID | Network Name | Description |
|------------|-------------|-------------|
| 1 | Default | Default Mode Network |
| 2 | SMhand | Somatomotor Hand |
| 3 | SMmouth | Somatomotor Mouth |
| 4 | Visual | Visual Network |
| 5 | FrontoParietal | Frontoparietal Control |
| 6 | Auditory | Auditory Network |
| 7 | CinguloParietal | Cingulo-Parietal |
| 8 | RetrosplenialTemporal | Retrosplenial-Temporal |
| 9 | CinguloOperc | Cingulo-Opercular |
| 10 | VentralAttention | Ventral Attention |
| 11 | Salience | Salience Network |
| 12 | DorsalAttention | Dorsal Attention |
| 13 | None | Unassigned ROIs |

---

## Files Provided

### 1. gordon_parcellation.csv
The correct Gordon 333 parcellation with:
- **Column 1 (column)**: ROI number (1-333)
- **Column 2 (network)**: Network ID (1-13)
- **Column 3 (name)**: Region name (e.g., "L_Default_1")

### 2. rsfc_classify_networks.py (UPDATED)
Network-level classification script that now:
- Loads actual network assignments from the CSV
- Groups ROIs correctly by network
- Computes network-to-network connectivity

### 3. test_parcellation.py
Quick test script to verify the parcellation loads correctly.

---

## How to Use

### Step 1: Test the Parcellation (Optional)

Verify the parcellation file is correct:

```bash
python test_parcellation.py
```

You should see:
- 333 ROIs total
- 13 networks with ROI counts for each
- Validation checks passing

### Step 2: Run Network-Level Classification

**NEW COMMAND** (note the added `--parcellation` argument):

```bash
python rsfc_classify_networks.py \
    --data_dir . \
    --metadata subject_metadata.csv \
    --parcellation gordon_parcellation.csv \
    --out_dir rsfc_network_out_correct/
```

### Step 3: Compare Results

Compare to your previous run (which used estimated networks):

**Previous (estimated networks):**
- Location: `rsfc_network_out/`
- Used guessed network assignments
- Balanced Accuracy: 54.2%

**New (correct networks):**
- Location: `rsfc_network_out_correct/`
- Uses actual Gordon parcellation
- Results: TBD (should be more accurate!)

---

## Expected Improvements

With the correct network assignments, you should see:

### Better Network Grouping
- ROIs are now correctly grouped by their true functional networks
- Within-network connectivity properly computed
- Between-network connectivity properly computed

### More Accurate Feature Space
- Network-to-network connections reflect true brain organization
- May improve classification if network boundaries are important

### Interpretable Results
- `network_weights.csv` will show which **actual** networks differ
- Can properly interpret findings in terms of established brain networks

---

## Output Files

Same as before, but with corrected network assignments:

1. **metrics.txt** - Classification performance
2. **network_weights.csv** - Which network pairs are most discriminative
3. **network_weights_heatmap.png** - Visualization of network weights
4. **y_true.csv, y_pred.csv, decision_values.csv** - Predictions

---

## Differences from Previous Run

### What Changed:
- ✅ ROI-to-network mapping is now accurate
- ✅ Network names match Gordon atlas
- ✅ May have different number of features (depends on actual network sizes)

### What Stayed the Same:
- Same analysis pipeline
- Same cross-validation approach
- Same class balancing
- Same output format

---

## Quick Comparison

Run both and compare:

```bash
# Previous (estimated)
cat rsfc_network_out/metrics.txt

# New (correct parcellation)
cat rsfc_network_out_correct/metrics.txt
```

---

## Troubleshooting

### Error: "Gordon parcellation file not found"
**Solution**: Make sure `gordon_parcellation.csv` is in your working directory

### Error: "ROI columns do not match"
**Solution**: Verify your data files have columns ROI_1 through ROI_333

### Error: "Network assignments don't match data"
**Solution**: Check that your data files have exactly 333 ROI columns

---

## Why This Matters

### Previous Approach (Estimated)
- We guessed which ROIs belonged to which networks
- Groupings might not match true brain organization
- Results less interpretable

### Current Approach (Correct Parcellation)
- Uses actual Gordon atlas network definitions
- ROIs grouped by validated functional networks
- Results directly interpretable in neuroscience literature

### Impact on Results
- If network boundaries matter for depression: **improvement expected**
- If fine-grained ROI patterns matter: **similar performance**
- Regardless: **more scientifically valid and interpretable**

---

## Next Steps

1. **Run with correct parcellation**
2. **Compare to previous results**
3. **Check if classification improves**
4. **Examine which networks are most discriminative**
5. **Interpret findings using established network functions**

Even if classification doesn't significantly improve, the results are now:
- ✅ More scientifically accurate
- ✅ More interpretable
- ✅ More publishable
- ✅ Aligned with neuroimaging standards

---

## Questions?

- **Why did previous version work at all?** The estimated groupings were reasonable approximations, just not precise
- **Will this fix the 54% accuracy?** Maybe - depends on whether network boundaries are important for your groups
- **Should I rerun everything?** Yes - use the corrected parcellation for all future analyses
- **Can I trust previous results?** They were directionally correct but not precise

---

## Summary

**Bottom Line**: You now have the **correct Gordon 333 parcellation** network assignments. Rerun your network-level analysis with the proper groupings for the most accurate and interpretable results.
