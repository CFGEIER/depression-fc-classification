# Dimensionality Reduction Strategies for RSFC Classification

## The Problem
- **Original data**: 333 ROIs → 55,278 edges (features)
- **Your sample**: Only 33 subjects
- **Result**: Severe overfitting (curse of dimensionality)

## Solution: Three Approaches

---

## Strategy 1: Network-Level Aggregation (RECOMMENDED)
**Script**: `rsfc_classify_networks.py`

### What it does:
- Groups 333 ROIs into 13 functional brain networks
- Averages connectivity within/between networks
- Reduces to ~91 features

### Advantages:
✓ Neurobiologically meaningful (uses known brain organization)
✓ Dramatic reduction: 55,278 → 91 features (600x reduction)
✓ Still captures network-level differences
✓ Most commonly used in literature
✓ Interpretable results (which networks differ?)

### Disadvantages:
✗ Loses fine-grained ROI information
✗ Assumes networks are correctly defined

### How to run:
```bash
python rsfc_classify_networks.py --data_dir . --metadata subject_metadata.csv --out_dir rsfc_network_out/
```

### Expected output:
- Features: 91 network pairs
- Better statistical power than ROI-level
- Shows which networks differ between groups

### When to use:
- **First choice** for small samples (N<50)
- When you want interpretable results
- Standard approach in depression literature

---

## Strategy 2: Graph Theory Metrics (MOST AGGRESSIVE)
**Script**: `rsfc_classify_graph.py`

### What it does:
- Computes ~20 graph theory metrics per subject
- Metrics include: clustering, path length, modularity, efficiency, etc.
- Reduces to ~20 features

### Advantages:
✓ Maximum reduction: 55,278 → 20 features (2,750x!)
✓ Captures global brain organization
✓ Works with very small samples (N<30)
✓ Provides interpretable brain organization measures

### Disadvantages:
✗ Loses spatial information (can't identify which regions)
✗ May miss localized differences
✗ Computationally slower

### How to run:
```bash
python rsfc_classify_graph.py --data_dir . --metadata subject_metadata.csv --out_dir rsfc_graph_out/
```

### Expected output:
- Features: ~20 graph metrics
- Shows if depression differs in global brain organization
- Feature importance tells which metrics matter most

### When to use:
- Very small samples (N<30)
- When interested in global brain organization
- As exploratory analysis
- When network/ROI approaches fail

---

## Strategy 3: ROI-Level with Strong Feature Selection (ORIGINAL)
**Script**: `rsfc_classify_robust.py` (already have)

### What it does:
- Uses all 55,278 edges
- Aggressive feature selection to keep only ~100-500 edges
- L1 regularization (LASSO)

### Advantages:
✓ Finds specific connections
✓ Can identify exact ROI pairs that differ
✓ No assumptions about brain organization

### Disadvantages:
✗ Needs larger sample (N>50 preferred)
✗ High risk of overfitting with small N
✗ Less stable (different features selected in each fold)
✗ Your results showed this failed (46% accuracy)

### When to use:
- Larger samples (N>50 per group)
- When you need exact ROI pairs
- After network-level analysis as follow-up

---

## Comparison Table

| Method | Features | Reduction | Min N | Interpretability | Stability |
|--------|----------|-----------|-------|------------------|-----------|
| **ROI-level** | 55,278 | 1x | 50+ | High (specific edges) | Low |
| **Network-level** | 91 | 600x | 25+ | High (brain networks) | High |
| **Graph metrics** | 20 | 2,750x | 15+ | Medium (organization) | High |

---

## Recommendation for Your Data (N=33)

### Try them in this order:

1. **Start with Network-Level** (`rsfc_classify_networks.py`)
   - Best balance of reduction and interpretability
   - Standard in the field
   - Should give you better results than 46%

2. **If that works well**: Report those results
   - If p<0.05 and balanced accuracy >60%, you're done!

3. **If network-level still fails**: Try graph metrics
   - Maximum reduction for small sample
   - Different type of information

4. **If both fail**: Your sample is too small or groups don't differ in FC
   - Report as negative finding
   - Discuss need for larger sample
   - Consider other modalities (structural, task-based)

---

## What "Success" Looks Like

### Network-Level Success:
```
Balanced Accuracy: 0.68
AUC: 0.72
p-value: 0.023
```
→ "Depression and control groups differ in functional network organization"

### Graph Metrics Success:
```
Balanced Accuracy: 0.65
AUC: 0.70
p-value: 0.041
Top metric: Global efficiency (importance=0.23)
```
→ "Depression shows altered global brain organization"

---

## Technical Notes

### Gordon 333 Networks:
The Gordon atlas parcellates the brain into 13 networks:
1. Default Mode
2. Visual
3. Frontoparietal
4. Dorsal Attention
5. Ventral Attention
6. Salience
7. Cingulo-Opercular
8. Motor
9. Auditory
10. Memory Retrieval
11. Reward
12. Uncertain
13. Other

### Graph Metrics Computed:
- **Segregation**: Clustering coefficient, modularity
- **Integration**: Path length, global efficiency
- **Centrality**: Degree, strength
- **Resilience**: Assortativity, small-worldness
- **Connectivity**: Density, pos/neg balance

---

## After Running Analysis

### If you get positive results (p<0.05):

1. Check `network_weights.csv` (network approach) or `feature_importance.csv` (graph approach)
2. Identify which networks/metrics drive classification
3. Plot the top discriminating features
4. Report in paper with effect sizes

### If you still get negative results:

Don't despair! This tells you:
- Functional connectivity alone may not be sufficient
- Your sample size limits detection
- Depression heterogeneity may require subtyping
- Consider multimodal or task-based approaches

---

## Questions?

Common issues:
- "Still getting 50% accuracy": Sample too small or no true difference
- "Network assignments wrong": Adjust in script or use different atlas
- "Which approach is best": Network-level for interpretability, graph for small N
- "Can I combine approaches": Yes! Use as separate features

Next steps:
1. Run network-level script
2. Check results
3. Try graph metrics if needed
4. Report findings (positive or negative)
