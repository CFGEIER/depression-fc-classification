#!/usr/bin/env python3
"""
Network-Level RSFC Classification
---------------------------------
Reduces 333 Gordon ROIs to network-level connections for more robust classification.

Uses actual Gordon parcellation network assignments from CSV file.

Available Networks:
  Default, SMhand, SMmouth, Visual, FrontoParietal, Auditory,
  CinguloParietal, RetrosplenialTemporal, CinguloOperc, 
  VentralAttention, Salience, DorsalAttention, None

Usage Examples:

  # Use ALL networks (default):
  python rsfc_classify_networks.py \
      --data_dir . \
      --metadata subject_metadata.csv \
      --parcellation gordon_parcellation.csv \
      --out_dir rsfc_network_out/

  # Use SPECIFIC networks (recommended for depression):
  python rsfc_classify_networks.py \
      --data_dir . \
      --metadata subject_metadata.csv \
      --parcellation gordon_parcellation.csv \
      --networks Default Salience CinguloOperc \
      --out_dir rsfc_network_depression/

  # Use attention networks only:
  python rsfc_classify_networks.py \
      --data_dir . \
      --metadata subject_metadata.csv \
      --parcellation gordon_parcellation.csv \
      --networks DorsalAttention VentralAttention \
      --out_dir rsfc_network_attention/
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
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _log(msg: str):
    print(f"[rsfc] {msg}", flush=True)


def load_csv_robust(filepath: str, expected_n_cols: int = None) -> pd.DataFrame:
    """Robustly load a CSV file, handling various formats."""
    df = pd.read_csv(filepath)
    
    if len(df.columns) == 1:
        first_val = str(df.iloc[0, 0])
        if ' ' in first_val and len(first_val.split()) > 10:
            _log(f"  Detected space-delimited data in single column for {os.path.basename(filepath)}")
            df = pd.read_csv(filepath, sep=r'\s+', header=None)
            df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
            _log(f"  Converted to {len(df.columns)} columns")
    
    elif len(df.columns) == 1 and expected_n_cols and expected_n_cols > 1:
        _log(f"  File has 1 column but expected {expected_n_cols}, trying other delimiters...")
        df_tab = pd.read_csv(filepath, sep='\t')
        if len(df_tab.columns) > 1:
            df = df_tab
            _log(f"  Successfully read with tab delimiter: {len(df.columns)} columns")
        else:
            try:
                df_space = pd.read_csv(filepath, sep=r'\s+', header=None)
                if len(df_space.columns) > 1:
                    df = df_space
                    df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
                    _log(f"  Successfully read with space delimiter: {len(df.columns)} columns")
            except:
                pass
    
    if all(str(col).replace('.','').replace('-','').replace('e','').isdigit() or str(col) == '0' 
           for col in df.columns):
        df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
    
    return df


def load_roi_timeseries(data_dir: str, metadata_file: str = None, parcellation_file: str = None):
    """Load all subject CSVs."""
    csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    # Exclude metadata and parcellation files
    files_to_exclude = []
    if metadata_file:
        files_to_exclude.append(os.path.basename(metadata_file))
    if parcellation_file:
        files_to_exclude.append(os.path.basename(parcellation_file))
    
    csvs = [f for f in csvs if os.path.basename(f) not in files_to_exclude]
    
    if files_to_exclude:
        _log(f"Excluded files: {', '.join(files_to_exclude)}")
    
    if not csvs:
        raise FileNotFoundError(f"No subject CSV files found in {data_dir} after excluding metadata/parcellation")
    
    subjects = {}
    roi_columns_ref = None
    expected_n_cols = None

    for f in csvs:
        sid = Path(f).stem
        _log(f"Loading {os.path.basename(f)}...")
        
        df = load_csv_robust(f, expected_n_cols=expected_n_cols)
        
        if df.isna().values.any():
            raise ValueError(f"Missing data found in {f}. Please impute or remove NaNs first.")
        
        if roi_columns_ref is None:
            roi_columns_ref = list(df.columns)
            expected_n_cols = len(roi_columns_ref)
            _log(f"  Reference ROI columns: {roi_columns_ref[:5]}... (total: {len(roi_columns_ref)})")
        else:
            if list(df.columns) != roi_columns_ref:
                raise ValueError(
                    f"ROI columns do not match reference set.\n"
                    f"File: {f}\n"
                    f"Expected: {roi_columns_ref[:5]}... (len={len(roi_columns_ref)})\n"
                    f"Got     : {list(df.columns)[:5]}... (len={len(df.columns)})\n\n"
                    f"All files must have the same ROIs in the same order!"
                )
        
        _log(f"  ✓ Loaded: {df.shape[0]} timepoints × {df.shape[1]} ROIs")
        subjects[sid] = df

    return subjects, roi_columns_ref


def get_gordon_network_assignments(parcellation_file: str = None, selected_networks: list = None):
    """
    Load Gordon 333 parcellation network assignments from CSV file.
    
    Args:
        parcellation_file: Path to Gordon parcellation CSV with columns: column, network, name
        selected_networks: Optional list of network names to include. If None, uses all networks.
    
    Returns:
        dict: Network name -> list of ROI indices (0-based)
    """
    if parcellation_file is None or not os.path.exists(parcellation_file):
        raise FileNotFoundError(
            f"Gordon parcellation file not found: {parcellation_file}\n"
            f"Please provide the parcellation CSV file with --parcellation argument"
        )
    
    _log(f"Loading Gordon parcellation from: {parcellation_file}")
    
    # Load the parcellation
    parc_df = pd.read_csv(parcellation_file)
    
    # Strip whitespace from column names
    parc_df.columns = parc_df.columns.str.strip()
    
    # Verify expected columns
    if not all(col in parc_df.columns for col in ['column', 'network', 'name']):
        raise ValueError(
            f"Parcellation file must have columns: 'column', 'network', 'name'\n"
            f"Found: {list(parc_df.columns)}"
        )
    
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
    
    # Group ROIs by network
    networks = {}
    for net_id, net_name in network_names_map.items():
        # Get ROIs belonging to this network (convert to 0-based indexing)
        roi_indices = parc_df[parc_df['network'] == net_id]['column'].values - 1
        if len(roi_indices) > 0:
            networks[net_name] = roi_indices.tolist()
    
    # Filter to selected networks if specified
    if selected_networks is not None:
        _log(f"\nFiltering to selected networks: {selected_networks}")
        available_networks = set(networks.keys())
        selected_set = set(selected_networks)
        
        # Check if all selected networks exist
        invalid = selected_set - available_networks
        if invalid:
            raise ValueError(
                f"Invalid network names: {invalid}\n"
                f"Available networks: {sorted(available_networks)}"
            )
        
        # Filter to only selected networks
        networks = {k: v for k, v in networks.items() if k in selected_set}
        
        if not networks:
            raise ValueError("No networks selected!")
    
    _log(f"\nUsing {len(networks)} networks:")
    for net, rois in sorted(networks.items()):
        _log(f"  {net}: {len(rois)} ROIs")
    
    return networks


def aggregate_to_networks(connectivity_matrix: np.ndarray, network_assignments: dict) -> np.ndarray:
    """
    Aggregate ROI-level connectivity to network-level.
    Takes average connectivity between all ROI pairs in network A and network B.
    """
    network_names = list(network_assignments.keys())
    n_networks = len(network_names)
    
    network_conn = np.zeros((n_networks, n_networks))
    
    for i, net_i in enumerate(network_names):
        rois_i = network_assignments[net_i]
        for j, net_j in enumerate(network_names):
            rois_j = network_assignments[net_j]
            
            # Get all connections between network i and network j
            # Extract submatrix
            submatrix = connectivity_matrix[np.ix_(rois_i, rois_j)]
            
            # Average (excluding diagonal if i==j)
            if i == j:
                # Within-network: average upper triangle only
                mask = np.triu(np.ones(submatrix.shape), k=1).astype(bool)
                if mask.sum() > 0:
                    network_conn[i, j] = submatrix[mask].mean()
                else:
                    network_conn[i, j] = 0
            else:
                # Between-network: average all connections
                network_conn[i, j] = submatrix.mean()
    
    return network_conn, network_names


def compute_connectivity_z(df: pd.DataFrame) -> np.ndarray:
    """Pearson correlation with Fisher z-transform, handling zero-variance ROIs."""
    data = df.values.T
    variances = np.var(data, axis=1)
    zero_var_mask = variances < 1e-10
    n_zero_var = zero_var_mask.sum()
    
    if n_zero_var > 0:
        for i in np.where(zero_var_mask)[0]:
            data[i] = np.random.normal(0, 1e-6, data.shape[1])
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.corrcoef(data)
    
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -0.999999, 0.999999)
    z = np.arctanh(corr)
    
    if np.any(np.isnan(z)):
        z = np.nan_to_num(z, nan=0.0)
    
    return z


def vectorize_network_connectivity(network_conn: np.ndarray) -> np.ndarray:
    """Vectorize upper triangle of network connectivity matrix."""
    n = network_conn.shape[0]
    triu_idx = np.triu_indices(n, k=0)  # Include diagonal (within-network)
    return network_conn[triu_idx]


def fit_evaluate_pipeline(X: np.ndarray, y: np.ndarray, cv_splits: int = 5, random_state: int = 42):
    """Fit and evaluate with simpler pipeline for reduced features."""
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique, counts))
    _log(f"  Class distribution: Control={class_dist.get(0, 0)}, Depression={class_dist.get(1, 0)}")
    
    # With fewer features, use simpler model
    # L2 regularization (Ridge) instead of L1 (Lasso)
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
    except Exception:
        auc = float("nan")
    conf = confusion_matrix(y, y_pred)
    
    tn, fp, fn, tp = conf.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    _log("Running permutation test (1000 permutations)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, perm_scores, pvalue = permutation_test_score(
            pipe, X, y, scoring="balanced_accuracy", cv=cv, 
            n_permutations=1000, n_jobs=None, random_state=random_state
        )
    
    pipe.fit(X, y)
    
    return pipe, {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "auc": auc,
        "confusion_matrix": conf,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "decision_values": decision_vals,
        "y_pred": y_pred,
        "permutation_score": score,
        "permutation_pvalue": pvalue,
        "permutation_scores": perm_scores,
        "cv_splits": cv_splits,
    }


def main():
    parser = argparse.ArgumentParser(description="Network-level RSFC classification.")
    parser.add_argument("--data_dir", required=True, help="Directory with subject CSV files.")
    parser.add_argument("--metadata", required=True, help="CSV with: subject_id, group.")
    parser.add_argument("--parcellation", required=True, help="Gordon parcellation CSV (column, network, name).")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--networks", nargs='+', default=None, 
                       help="Networks to include (e.g., Default Visual Salience). If not specified, uses all networks.")
    parser.add_argument("--cv", type=int, default=5, help="CV folds (default=5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    _log("=" * 70)
    _log("NETWORK-LEVEL RSFC CLASSIFICATION")
    _log("=" * 70)
    
    _log("\nLoading subject CSV files...")
    subjects, roi_names = load_roi_timeseries(args.data_dir, 
                                              metadata_file=args.metadata,
                                              parcellation_file=args.parcellation)
    n_subjects = len(subjects)
    n_rois = len(roi_names)
    _log(f"\n✓ Successfully loaded {n_subjects} subjects, each with {n_rois} ROIs.\n")
    
    _log("Loading metadata...")
    meta = pd.read_csv(args.metadata)
    if "subject_id" not in meta.columns or "group" not in meta.columns:
        raise ValueError("metadata must include columns: subject_id, group")
    
    meta["group_norm"] = meta["group"].str.strip().str.lower().map({"control": 0, "depression": 1})
    if meta["group_norm"].isna().any():
        bad = meta.loc[meta["group_norm"].isna(), ["subject_id", "group"]]
        raise ValueError(f"Unrecognized group labels:\n{bad}")
    
    subj_ids_sorted = sorted(subjects.keys())
    subj_ids = [sid for sid in subj_ids_sorted if sid in set(meta["subject_id"])]
    if len(subj_ids) < len(subj_ids_sorted):
        missing = set(subj_ids_sorted) - set(subj_ids)
        _log(f"WARNING: {len(missing)} subjects missing from metadata: {sorted(missing)[:5]}...")
    
    # Get network assignments
    network_assignments = get_gordon_network_assignments(
        parcellation_file=args.parcellation,
        selected_networks=args.networks
    )
    n_networks = len(network_assignments)
    n_network_features = n_networks * (n_networks + 1) // 2  # Include diagonal
    
    _log(f"\nDimensionality Reduction:")
    _log(f"  ROI-level: {n_rois} ROIs → {n_rois*(n_rois-1)//2} edges")
    _log(f"  Network-level: {n_networks} networks → {n_network_features} connections")
    _log(f"  Reduction factor: {(n_rois*(n_rois-1)//2) / n_network_features:.1f}x\n")
    
    # Compute network-level connectivity for each subject
    _log(f"Computing network-level connectivity for {len(subj_ids)} subjects...")
    X = np.zeros((len(subj_ids), n_network_features), dtype=float)
    network_names = None
    
    for k, sid in enumerate(subj_ids):
        # ROI-level connectivity
        roi_conn_z = compute_connectivity_z(subjects[sid])
        
        # Aggregate to network level
        net_conn, network_names = aggregate_to_networks(roi_conn_z, network_assignments)
        
        # Vectorize
        X[k, :] = vectorize_network_connectivity(net_conn)
    
    y = meta.set_index("subject_id").loc[subj_ids, "group_norm"].values.astype(int)
    
    # Check for NaN
    if np.any(np.isnan(X)):
        n_nan = np.isnan(X).sum()
        _log(f"WARNING: {n_nan} NaN values detected, replacing with 0")
        X = np.nan_to_num(X, nan=0.0)
    
    _log("Fitting cross-validated pipeline...")
    pipe, cvinfo = fit_evaluate_pipeline(X, y, cv_splits=args.cv, random_state=args.seed)
    
    # Save results
    metrics_path = os.path.join(args.out_dir, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("NETWORK-LEVEL RSFC CLASSIFICATION\n")
        f.write("==================================\n\n")
        f.write("DIMENSIONALITY REDUCTION\n")
        f.write("------------------------\n")
        f.write(f"ROI-level features: {n_rois*(n_rois-1)//2}\n")
        f.write(f"Network-level features: {n_network_features}\n")
        f.write(f"Reduction: {(n_rois*(n_rois-1)//2) / n_network_features:.1f}x\n")
        f.write(f"Networks: {n_networks}\n\n")
        f.write("SAMPLE INFORMATION\n")
        f.write("------------------\n")
        f.write(f"Total subjects: {len(subj_ids)}\n")
        f.write(f"  Controls (class 0): {(y==0).sum()}\n")
        f.write(f"  Depression (class 1): {(y==1).sum()}\n")
        f.write(f"CV folds: {args.cv}\n\n")
        f.write("CLASSIFICATION PERFORMANCE\n")
        f.write("--------------------------\n")
        f.write(f"Accuracy: {cvinfo['accuracy']:.3f}\n")
        f.write(f"Balanced Accuracy: {cvinfo['balanced_accuracy']:.3f}\n")
        f.write(f"AUC: {cvinfo['auc']:.3f}\n\n")
        f.write("CLASS-SPECIFIC METRICS\n")
        f.write("----------------------\n")
        f.write(f"Sensitivity (Depression recall): {cvinfo['sensitivity']:.3f}\n")
        f.write(f"Specificity (Control recall): {cvinfo['specificity']:.3f}\n")
        f.write(f"PPV (Depression precision): {cvinfo['ppv']:.3f}\n")
        f.write(f"NPV (Control precision): {cvinfo['npv']:.3f}\n\n")
        f.write("Confusion Matrix [[TN, FP], [FN, TP]]:\n")
        f.write(f"{cvinfo['confusion_matrix']}\n\n")
        f.write("STATISTICAL SIGNIFICANCE\n")
        f.write("------------------------\n")
        f.write(f"Permutation test: score={cvinfo['permutation_score']:.3f}, p={cvinfo['permutation_pvalue']:.4f}\n")
        f.write(f"\nNote: Used network-level aggregation for dimensionality reduction\n")
        f.write(f"Method: LogisticRegression with L2 regularization and balanced class weights\n")
    
    _log(f"Wrote metrics to {metrics_path}")
    
    # Save predictions
    pd.DataFrame({"subject_id": subj_ids, "y_true": y}).to_csv(
        os.path.join(args.out_dir, "y_true.csv"), index=False)
    pd.DataFrame({"subject_id": subj_ids, "y_pred": cvinfo["y_pred"]}).to_csv(
        os.path.join(args.out_dir, "y_pred.csv"), index=False)
    pd.DataFrame({"subject_id": subj_ids, "decision_value": cvinfo["decision_values"]}).to_csv(
        os.path.join(args.out_dir, "decision_values.csv"), index=False)
    
    # Extract and visualize network weights
    clf = pipe.named_steps["clf"]
    weights = clf.coef_.ravel()
    
    # Create network connectivity matrix from weights
    n = n_networks
    weight_matrix = np.zeros((n, n))
    triu_idx = np.triu_indices(n, k=0)
    weight_matrix[triu_idx] = weights
    weight_matrix = weight_matrix + weight_matrix.T
    np.fill_diagonal(weight_matrix, weights[:n])
    
    # Save weights
    network_pairs = []
    for i in range(n):
        for j in range(i, n):
            idx = i * n - i * (i + 1) // 2 + j - i
            network_pairs.append({
                'network_1': network_names[i],
                'network_2': network_names[j],
                'weight': weights[idx],
                'abs_weight': abs(weights[idx])
            })
    
    df_weights = pd.DataFrame(network_pairs).sort_values('abs_weight', ascending=False)
    df_weights.to_csv(os.path.join(args.out_dir, "network_weights.csv"), index=False)
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(weight_matrix, cmap='RdBu_r', aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(network_names, rotation=45, ha='right')
    ax.set_yticklabels(network_names)
    ax.set_title('Network-Level Classifier Weights')
    plt.colorbar(im, ax=ax, label='Weight')
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "network_weights_heatmap.png"), dpi=200)
    plt.close()
    
    _log("Done!")
    _log(f"Outputs in: {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
