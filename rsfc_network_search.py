#!/usr/bin/env python3
"""
Network Combination Search
---------------------------
Systematically tests all possible combinations of networks to find the most
predictive for depression classification.

Tests:
- All single networks (13 combinations)
- All pairs of networks (78 combinations)
- All triplets (286 combinations)
- All quadruplets (715 combinations)
- Optionally: larger combinations

Outputs top N best combinations ranked by performance.

Usage:
    python rsfc_network_search.py \
        --data_dir . \
        --metadata subject_metadata.csv \
        --parcellation gordon_parcellation.csv \
        --out_dir rsfc_search_results/ \
        --max_networks 4 \
        --top_n 10
"""
import argparse
import os
import sys
import warnings
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd
import glob

from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

def _log(msg: str):
    print(f"[search] {msg}", flush=True)


def load_csv_robust(filepath: str, expected_n_cols: int = None) -> pd.DataFrame:
    """Robustly load a CSV file."""
    df = pd.read_csv(filepath)
    
    if len(df.columns) == 1:
        first_val = str(df.iloc[0, 0])
        if ' ' in first_val and len(first_val.split()) > 10:
            df = pd.read_csv(filepath, sep=r'\s+', header=None)
            df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
    
    return df


def load_roi_timeseries(data_dir: str, metadata_file: str = None, parcellation_file: str = None):
    """Load all subject CSVs."""
    csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    files_to_exclude = []
    if metadata_file:
        files_to_exclude.append(os.path.basename(metadata_file))
    if parcellation_file:
        files_to_exclude.append(os.path.basename(parcellation_file))
    
    csvs = [f for f in csvs if os.path.basename(f) not in files_to_exclude]
    
    if not csvs:
        raise FileNotFoundError(f"No subject CSV files found")
    
    subjects = {}
    roi_columns_ref = None
    expected_n_cols = None

    for f in csvs:
        sid = Path(f).stem
        df = load_csv_robust(f, expected_n_cols=expected_n_cols)
        
        if df.isna().values.any():
            raise ValueError(f"Missing data in {f}")
        
        if roi_columns_ref is None:
            roi_columns_ref = list(df.columns)
            expected_n_cols = len(roi_columns_ref)
        else:
            if list(df.columns) != roi_columns_ref:
                raise ValueError(f"ROI columns mismatch in {f}")
        
        subjects[sid] = df

    return subjects, roi_columns_ref


def get_all_network_assignments(parcellation_file: str):
    """Load all network assignments from Gordon parcellation."""
    parc_df = pd.read_csv(parcellation_file)
    parc_df.columns = parc_df.columns.str.strip()
    
    if not all(col in parc_df.columns for col in ['column', 'network', 'name']):
        raise ValueError(f"Parcellation must have columns: column, network, name")
    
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
    
    networks = {}
    for net_id, net_name in network_names_map.items():
        roi_indices = parc_df[parc_df['network'] == net_id]['column'].values - 1
        if len(roi_indices) > 0:
            networks[net_name] = roi_indices.tolist()
    
    # Exclude 'None' network from search
    if 'None' in networks:
        del networks['None']
    
    return networks


def compute_connectivity_z(df: pd.DataFrame) -> np.ndarray:
    """Compute connectivity with Fisher z-transform."""
    data = df.values.T
    variances = np.var(data, axis=1)
    zero_var_mask = variances < 1e-10
    
    if zero_var_mask.sum() > 0:
        for i in np.where(zero_var_mask)[0]:
            data[i] = np.random.normal(0, 1e-6, data.shape[1])
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.corrcoef(data)
    
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -0.999999, 0.999999)
    z = np.arctanh(corr)
    z = np.nan_to_num(z, nan=0.0)
    
    return z


def aggregate_to_networks(connectivity_matrix: np.ndarray, network_assignments: dict, selected_networks: list):
    """Aggregate ROI connectivity to selected networks."""
    n_networks = len(selected_networks)
    network_conn = np.zeros((n_networks, n_networks))
    
    for i, net_i in enumerate(selected_networks):
        rois_i = network_assignments[net_i]
        for j, net_j in enumerate(selected_networks):
            rois_j = network_assignments[net_j]
            
            submatrix = connectivity_matrix[np.ix_(rois_i, rois_j)]
            
            if i == j:
                # Within-network: upper triangle
                mask = np.triu(np.ones(submatrix.shape), k=1).astype(bool)
                if mask.sum() > 0:
                    network_conn[i, j] = submatrix[mask].mean()
                else:
                    network_conn[i, j] = 0
            else:
                # Between-network: all connections
                network_conn[i, j] = submatrix.mean()
    
    return network_conn, selected_networks


def vectorize_network_connectivity(network_conn: np.ndarray) -> np.ndarray:
    """Vectorize upper triangle of network connectivity."""
    n = network_conn.shape[0]
    triu_idx = np.triu_indices(n, k=0)
    return network_conn[triu_idx]


def evaluate_network_combination(X: np.ndarray, y: np.ndarray, cv_splits: int = 5, 
                                 random_state: int = 42, quick: bool = False):
    """Evaluate classification performance for a network combination."""
    clf = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced', 
                             max_iter=1000, random_state=random_state)
    
    pipe = Pipeline(steps=[
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("clf", clf),
    ])
    
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    
    y_pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
    decision_vals = cross_val_predict(pipe, X, y, cv=cv, method="decision_function")
    
    acc = accuracy_score(y, y_pred)
    bacc = balanced_accuracy_score(y, y_pred)
    
    try:
        auc = roc_auc_score(y, decision_vals)
    except:
        auc = 0.5
    
    conf = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = conf.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Quick mode: skip permutation test
    if quick:
        pvalue = np.nan
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score, _, pvalue = permutation_test_score(
                pipe, X, y, scoring="balanced_accuracy", cv=cv, 
                n_permutations=100, n_jobs=-1, random_state=random_state
            )
    
    return {
        'accuracy': acc,
        'balanced_accuracy': bacc,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'pvalue': pvalue,
        'confusion_matrix': conf
    }


def main():
    parser = argparse.ArgumentParser(description="Search all network combinations")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--parcellation", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_networks", type=int, default=4, 
                       help="Maximum number of networks per combination (default=4)")
    parser.add_argument("--top_n", type=int, default=10,
                       help="Number of top combinations to report (default=10)")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action='store_true',
                       help="Skip permutation tests for speed")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    _log("=" * 70)
    _log("SYSTEMATIC NETWORK COMBINATION SEARCH")
    _log("=" * 70)
    
    # Load data
    _log("\nLoading data...")
    subjects, roi_names = load_roi_timeseries(args.data_dir, 
                                              metadata_file=args.metadata,
                                              parcellation_file=args.parcellation)
    n_rois = len(roi_names)
    
    # Load metadata
    meta = pd.read_csv(args.metadata)
    meta["group_norm"] = meta["group"].str.strip().str.lower().map({"control": 0, "depression": 1})
    
    subj_ids = [sid for sid in sorted(subjects.keys()) if sid in set(meta["subject_id"])]
    y = meta.set_index("subject_id").loc[subj_ids, "group_norm"].values.astype(int)
    
    _log(f"Subjects: {len(subj_ids)}")
    _log(f"Controls: {(y==0).sum()}, Depression: {(y==1).sum()}")
    
    # Load network assignments
    _log("\nLoading network assignments...")
    all_networks = get_all_network_assignments(args.parcellation)
    network_names = sorted(all_networks.keys())
    
    _log(f"Available networks: {len(network_names)}")
    for net in network_names:
        _log(f"  {net}: {len(all_networks[net])} ROIs")
    
    # Generate all combinations
    _log(f"\nGenerating combinations (max {args.max_networks} networks per combination)...")
    all_combinations = []
    for r in range(1, args.max_networks + 1):
        combos = list(combinations(network_names, r))
        all_combinations.extend(combos)
        _log(f"  {r} network(s): {len(combos)} combinations")
    
    total_combos = len(all_combinations)
    _log(f"\nTotal combinations to test: {total_combos}")
    
    if args.quick:
        _log("Quick mode: Skipping permutation tests")
    
    # Precompute connectivity for all subjects
    _log("\nPrecomputing ROI-level connectivity...")
    roi_connectivity = {}
    for sid in subj_ids:
        roi_connectivity[sid] = compute_connectivity_z(subjects[sid])
    
    # Test all combinations
    _log("\nTesting all combinations...")
    _log("This may take a while...\n")
    
    results = []
    start_time = time.time()
    
    for idx, network_combo in enumerate(all_combinations):
        if (idx + 1) % 50 == 0 or idx == 0:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            remaining = (total_combos - idx - 1) / rate if rate > 0 else 0
            _log(f"Progress: {idx+1}/{total_combos} ({100*(idx+1)/total_combos:.1f}%) - "
                 f"Est. remaining: {remaining/60:.1f} min")
        
        # Build feature matrix for this combination
        network_combo_list = list(network_combo)
        n_networks = len(network_combo_list)
        n_features = n_networks * (n_networks + 1) // 2
        
        X = np.zeros((len(subj_ids), n_features), dtype=float)
        
        for k, sid in enumerate(subj_ids):
            net_conn, _ = aggregate_to_networks(roi_connectivity[sid], 
                                               all_networks, 
                                               network_combo_list)
            X[k, :] = vectorize_network_connectivity(net_conn)
        
        # Handle NaNs
        if np.any(np.isnan(X)):
            X = np.nan_to_num(X, nan=0.0)
        
        # Evaluate
        try:
            metrics = evaluate_network_combination(X, y, cv_splits=args.cv, 
                                                  random_state=args.seed,
                                                  quick=args.quick)
            
            results.append({
                'networks': '+'.join(network_combo_list),
                'n_networks': n_networks,
                'n_features': n_features,
                'accuracy': metrics['accuracy'],
                'balanced_accuracy': metrics['balanced_accuracy'],
                'auc': metrics['auc'],
                'sensitivity': metrics['sensitivity'],
                'specificity': metrics['specificity'],
                'pvalue': metrics['pvalue']
            })
        except Exception as e:
            _log(f"ERROR with {network_combo}: {e}")
            continue
    
    # Convert to DataFrame
    df_results = pd.DataFrame(results)
    
    # Sort by balanced accuracy (primary), then AUC (secondary)
    df_results = df_results.sort_values(['balanced_accuracy', 'auc'], 
                                        ascending=[False, False])
    
    # Save all results
    all_results_path = os.path.join(args.out_dir, "all_combinations.csv")
    df_results.to_csv(all_results_path, index=False)
    _log(f"\nSaved all {len(df_results)} results to: {all_results_path}")
    
    # Get top N
    top_results = df_results.head(args.top_n)
    
    # Save top results
    top_results_path = os.path.join(args.out_dir, f"top_{args.top_n}_combinations.csv")
    top_results.to_csv(top_results_path, index=False)
    
    # Print summary
    _log("\n" + "=" * 70)
    _log(f"TOP {args.top_n} NETWORK COMBINATIONS")
    _log("=" * 70)
    
    for idx, row in top_results.iterrows():
        rank = list(top_results.index).index(idx) + 1
        _log(f"\n#{rank}: {row['networks']}")
        _log(f"  Networks: {row['n_networks']}, Features: {row['n_features']}")
        _log(f"  Balanced Accuracy: {row['balanced_accuracy']:.3f}")
        _log(f"  AUC: {row['auc']:.3f}")
        _log(f"  Accuracy: {row['accuracy']:.3f}")
        _log(f"  Sensitivity: {row['sensitivity']:.3f}, Specificity: {row['specificity']:.3f}")
        if not np.isnan(row['pvalue']):
            _log(f"  p-value: {row['pvalue']:.4f}")
    
    # Summary statistics
    _log("\n" + "=" * 70)
    _log("SUMMARY STATISTICS")
    _log("=" * 70)
    
    _log(f"\nBest balanced accuracy: {df_results['balanced_accuracy'].max():.3f}")
    _log(f"Worst balanced accuracy: {df_results['balanced_accuracy'].min():.3f}")
    _log(f"Mean balanced accuracy: {df_results['balanced_accuracy'].mean():.3f}")
    _log(f"Median balanced accuracy: {df_results['balanced_accuracy'].median():.3f}")
    
    # Best by number of networks
    _log("\nBest performance by number of networks:")
    for n in range(1, args.max_networks + 1):
        subset = df_results[df_results['n_networks'] == n]
        if len(subset) > 0:
            best = subset.iloc[0]
            _log(f"  {n} network(s): {best['networks']} "
                 f"(Bal Acc: {best['balanced_accuracy']:.3f}, AUC: {best['auc']:.3f})")
    
    _log("\n" + "=" * 70)
    _log("SEARCH COMPLETE")
    _log("=" * 70)
    _log(f"\nResults saved to: {args.out_dir}")
    _log(f"  - all_combinations.csv: All {len(df_results)} combinations")
    _log(f"  - top_{args.top_n}_combinations.csv: Top {args.top_n} performers")
    
    total_time = time.time() - start_time
    _log(f"\nTotal time: {total_time/60:.1f} minutes")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
