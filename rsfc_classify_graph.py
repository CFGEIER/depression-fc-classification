#!/usr/bin/env python3
"""
Graph Theory Metrics RSFC Classification
----------------------------------------
Extreme dimensionality reduction: converts each subject's connectivity matrix
into ~20 graph theory metrics instead of 55,278 edges.

Metrics computed:
- Global: clustering coefficient, modularity, global efficiency, etc.
- Nodal: degree, betweenness centrality, participation coefficient (averaged)

Usage:
    python rsfc_classify_graph.py --data_dir . --metadata subject_metadata.csv --out_dir rsfc_graph_out/
"""
import argparse
import os
import glob
import sys
import warnings

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

def _log(msg: str):
    print(f"[rsfc] {msg}", flush=True)


def load_csv_robust(filepath: str, expected_n_cols: int = None) -> pd.DataFrame:
    """Robustly load a CSV file."""
    df = pd.read_csv(filepath)
    
    if len(df.columns) == 1:
        first_val = str(df.iloc[0, 0])
        if ' ' in first_val and len(first_val.split()) > 10:
            df = pd.read_csv(filepath, sep=r'\s+', header=None)
            df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
    
    return df


def load_roi_timeseries(data_dir: str, metadata_file: str = None):
    """Load subject CSVs."""
    csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    if metadata_file:
        csvs = [f for f in csvs if os.path.basename(f) != os.path.basename(metadata_file)]
    
    subjects = {}
    roi_columns_ref = None
    
    for f in csvs:
        sid = Path(f).stem
        df = load_csv_robust(f)
        
        if roi_columns_ref is None:
            roi_columns_ref = list(df.columns)
        else:
            if list(df.columns) != roi_columns_ref:
                raise ValueError(f"ROI mismatch in {f}")
        
        subjects[sid] = df
    
    return subjects, roi_columns_ref


def compute_connectivity_z(df: pd.DataFrame) -> np.ndarray:
    """Compute connectivity with zero-variance handling."""
    data = df.values.T
    variances = np.var(data, axis=1)
    zero_var_mask = variances < 1e-10
    
    if zero_var_mask.sum() > 0:
        for i in np.where(zero_var_mask)[0]:
            data[i] = np.random.normal(0, 1e-6, data.shape[1])
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corr = np.corrcoef(data)
    
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -0.999999, 0.999999)
    z = np.arctanh(corr)
    z = np.nan_to_num(z, nan=0.0)
    
    return z


def threshold_matrix(conn_matrix: np.ndarray, density: float = 0.15) -> np.ndarray:
    """
    Threshold connectivity matrix to create binary network.
    Keep top 'density' proportion of connections.
    """
    n = conn_matrix.shape[0]
    # Get upper triangle (exclude diagonal)
    triu_idx = np.triu_indices(n, k=1)
    weights = conn_matrix[triu_idx]
    
    # Threshold
    threshold = np.percentile(np.abs(weights), 100 * (1 - density))
    binary = np.zeros_like(conn_matrix)
    binary[np.abs(conn_matrix) > threshold] = 1
    np.fill_diagonal(binary, 0)
    
    # Make symmetric
    binary = np.maximum(binary, binary.T)
    
    return binary


def compute_graph_metrics(conn_matrix: np.ndarray) -> dict:
    """
    Compute graph theory metrics from connectivity matrix.
    Uses simple implementations (not requiring external packages like networkx).
    """
    # Threshold to binary for graph metrics
    binary = threshold_matrix(conn_matrix, density=0.15)
    
    # Weighted version (absolute values)
    weighted = np.abs(conn_matrix)
    np.fill_diagonal(weighted, 0)
    
    n = binary.shape[0]
    
    metrics = {}
    
    # === DEGREE-BASED METRICS ===
    degree = binary.sum(axis=0)
    metrics['mean_degree'] = degree.mean()
    metrics['std_degree'] = degree.std()
    
    strength = weighted.sum(axis=0)
    metrics['mean_strength'] = strength.mean()
    metrics['std_strength'] = strength.std()
    
    # === CLUSTERING COEFFICIENT ===
    # Simplified: fraction of node's neighbors that are also neighbors
    clustering = []
    for i in range(n):
        neighbors = np.where(binary[i, :] > 0)[0]
        k = len(neighbors)
        if k < 2:
            clustering.append(0)
        else:
            # Count triangles
            triangles = 0
            for j in range(len(neighbors)):
                for m in range(j+1, len(neighbors)):
                    if binary[neighbors[j], neighbors[m]] > 0:
                        triangles += 1
            clustering.append(2 * triangles / (k * (k - 1)))
    
    metrics['mean_clustering'] = np.mean(clustering)
    
    # === PATH LENGTH (simplified) ===
    # Use weighted connectivity as "distance" (inverse)
    # Compute average shortest path using weighted matrix
    distances = 1.0 / (weighted + 1e-10)  # Inverse as distance
    np.fill_diagonal(distances, 0)
    
    # Floyd-Warshall for all-pairs shortest paths (simplified)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                distances[i, j] = min(distances[i, j], 
                                     distances[i, k] + distances[k, j])
    
    # Global efficiency (inverse of average path length)
    mask = np.triu(np.ones((n, n)), k=1).astype(bool)
    finite_dists = distances[mask]
    finite_dists = finite_dists[np.isfinite(finite_dists)]
    
    if len(finite_dists) > 0:
        metrics['mean_path_length'] = finite_dists.mean()
        metrics['global_efficiency'] = (1.0 / (finite_dists + 1e-10)).mean()
    else:
        metrics['mean_path_length'] = 0
        metrics['global_efficiency'] = 0
    
    # === CONNECTIVITY METRICS ===
    metrics['density'] = binary.sum() / (n * (n - 1))
    metrics['mean_connectivity'] = weighted.mean()
    metrics['std_connectivity'] = weighted.std()
    
    # === POSITIVE/NEGATIVE CONNECTIVITY ===
    pos_weights = conn_matrix[conn_matrix > 0]
    neg_weights = conn_matrix[conn_matrix < 0]
    
    metrics['fraction_positive'] = len(pos_weights) / (n * (n - 1) / 2)
    metrics['mean_positive_connectivity'] = pos_weights.mean() if len(pos_weights) > 0 else 0
    metrics['mean_negative_connectivity'] = neg_weights.mean() if len(neg_weights) > 0 else 0
    
    # === SMALL-WORLDNESS (approximation) ===
    # Ratio of clustering to path length
    if metrics['mean_path_length'] > 0:
        metrics['small_worldness'] = metrics['mean_clustering'] / metrics['mean_path_length']
    else:
        metrics['small_worldness'] = 0
    
    # === MODULARITY (simplified version) ===
    # Use weighted matrix
    m = weighted.sum() / 2  # Total edge weight
    if m > 0:
        expected = np.outer(strength, strength) / (2 * m)
        modularity_matrix = weighted - expected
        # Simplified: just sum of positive values in modularity matrix
        metrics['modularity'] = modularity_matrix[modularity_matrix > 0].sum() / (2 * m)
    else:
        metrics['modularity'] = 0
    
    # === ASSORTATIVITY ===
    # Correlation of degrees at either end of edges
    edges = np.where(binary > 0)
    if len(edges[0]) > 0:
        deg_i = degree[edges[0]]
        deg_j = degree[edges[1]]
        metrics['assortativity'] = np.corrcoef(deg_i, deg_j)[0, 1]
    else:
        metrics['assortativity'] = 0
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Graph theory metrics classification.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    _log("=" * 70)
    _log("GRAPH THEORY METRICS CLASSIFICATION")
    _log("=" * 70)
    
    _log("\nLoading subjects...")
    subjects, roi_names = load_roi_timeseries(args.data_dir, metadata_file=args.metadata)
    n_rois = len(roi_names)
    
    _log("Loading metadata...")
    meta = pd.read_csv(args.metadata)
    meta["group_norm"] = meta["group"].str.strip().str.lower().map({"control": 0, "depression": 1})
    
    subj_ids = [sid for sid in sorted(subjects.keys()) if sid in set(meta["subject_id"])]
    
    _log(f"\nComputing graph metrics for {len(subj_ids)} subjects...")
    _log("This may take a few minutes...\n")
    
    # Compute metrics for each subject
    all_metrics = []
    metric_names = None
    
    for k, sid in enumerate(subj_ids):
        if (k + 1) % 10 == 0:
            _log(f"  Processed {k + 1}/{len(subj_ids)} subjects...")
        
        conn_z = compute_connectivity_z(subjects[sid])
        metrics = compute_graph_metrics(conn_z)
        
        if metric_names is None:
            metric_names = list(metrics.keys())
            _log(f"\nComputed {len(metric_names)} graph metrics per subject:")
            for m in metric_names:
                _log(f"  - {m}")
            _log("")
        
        all_metrics.append([metrics[m] for m in metric_names])
    
    X = np.array(all_metrics)
    y = meta.set_index("subject_id").loc[subj_ids, "group_norm"].values.astype(int)
    
    # Check for issues
    if np.any(np.isnan(X)) or np.any(np.isinf(X)):
        _log("WARNING: NaN or Inf values detected, replacing...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    _log(f"\nDimensionality Reduction:")
    _log(f"  Original: {n_rois*(n_rois-1)//2} edges")
    _log(f"  Reduced: {len(metric_names)} graph metrics")
    _log(f"  Reduction: {(n_rois*(n_rois-1)//2) / len(metric_names):.0f}x\n")
    
    # Classification
    _log("Fitting classifier...")
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', 
                                 max_depth=3, random_state=args.seed)
    
    pipe = Pipeline(steps=[
        ("scale", StandardScaler()),
        ("clf", clf),
    ])
    
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    
    y_pred = cross_val_predict(pipe, X, y, cv=cv)
    y_proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    
    acc = accuracy_score(y, y_pred)
    bacc = balanced_accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_proba)
    conf = confusion_matrix(y, y_pred)
    
    tn, fp, fn, tp = conf.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    _log("Running permutation test...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, _, pvalue = permutation_test_score(
            pipe, X, y, scoring="balanced_accuracy", cv=cv,
            n_permutations=1000, random_state=args.seed
        )
    
    # Fit on all data for feature importance
    pipe.fit(X, y)
    importances = pipe.named_steps["clf"].feature_importances_
    
    # Save results
    with open(os.path.join(args.out_dir, "metrics.txt"), "w") as f:
        f.write("GRAPH THEORY METRICS CLASSIFICATION\n")
        f.write("====================================\n\n")
        f.write("DIMENSIONALITY REDUCTION\n")
        f.write("------------------------\n")
        f.write(f"Original edges: {n_rois*(n_rois-1)//2}\n")
        f.write(f"Graph metrics: {len(metric_names)}\n")
        f.write(f"Reduction: {(n_rois*(n_rois-1)//2) / len(metric_names):.0f}x\n\n")
        f.write("SAMPLE INFO\n")
        f.write("-----------\n")
        f.write(f"Subjects: {len(subj_ids)}\n")
        f.write(f"Controls: {(y==0).sum()}, Depression: {(y==1).sum()}\n\n")
        f.write("PERFORMANCE\n")
        f.write("-----------\n")
        f.write(f"Accuracy: {acc:.3f}\n")
        f.write(f"Balanced Accuracy: {bacc:.3f}\n")
        f.write(f"AUC: {auc:.3f}\n")
        f.write(f"Sensitivity: {sensitivity:.3f}\n")
        f.write(f"Specificity: {specificity:.3f}\n\n")
        f.write(f"Confusion Matrix:\n{conf}\n\n")
        f.write(f"Permutation p-value: {pvalue:.4f}\n")
    
    # Feature importances
    importance_df = pd.DataFrame({
        'metric': metric_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    importance_df.to_csv(os.path.join(args.out_dir, "feature_importance.csv"), index=False)
    
    # Save predictions
    pd.DataFrame({"subject_id": subj_ids, "y_true": y, "y_pred": y_pred}).to_csv(
        os.path.join(args.out_dir, "predictions.csv"), index=False)
    
    _log(f"\nDone! Results in: {args.out_dir}")
    _log("\nTop 5 most important metrics:")
    for idx, row in importance_df.head().iterrows():
        _log(f"  {row['metric']}: {row['importance']:.3f}")


if __name__ == "__main__":
    try:
        from sklearn.pipeline import Pipeline
        main()
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
