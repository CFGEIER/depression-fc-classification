#!/usr/bin/env python3
"""
Network RSFC + Behavioral Data Classification
----------------------------------------------
Combines functional connectivity features with behavioral/questionnaire data.

Metadata CSV should include behavioral columns, e.g.:
  subject_id,group,age,bdi_score,medication,episode_type

Usage:
    python rsfc_with_behavioral.py \
        --data_dir . \
        --metadata metadata_with_behavioral.csv \
        --parcellation gordon_parcellation.csv \
        --out_dir rsfc_with_behavioral/ \
        --networks Default Salience \
        --behavioral_features age bdi_score
"""
import argparse
import os
import sys
import warnings
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _log(msg: str):
    print(f"[rsfc+behav] {msg}", flush=True)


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


def get_gordon_network_assignments(parcellation_file: str, selected_networks: list = None):
    """Load Gordon network assignments."""
    parc_df = pd.read_csv(parcellation_file)
    parc_df.columns = parc_df.columns.str.strip()
    
    if not all(col in parc_df.columns for col in ['column', 'network', 'name']):
        raise ValueError(f"Parcellation must have: column, network, name")
    
    network_names_map = {
        1: 'Default', 2: 'SMhand', 3: 'SMmouth', 4: 'Visual',
        5: 'FrontoParietal', 6: 'Auditory', 7: 'CinguloParietal',
        8: 'RetrosplenialTemporal', 9: 'CinguloOperc',
        10: 'VentralAttention', 11: 'Salience', 12: 'DorsalAttention', 13: 'None'
    }
    
    networks = {}
    for net_id, net_name in network_names_map.items():
        roi_indices = parc_df[parc_df['network'] == net_id]['column'].values - 1
        if len(roi_indices) > 0:
            networks[net_name] = roi_indices.tolist()
    
    if selected_networks is not None:
        available = set(networks.keys())
        selected_set = set(selected_networks)
        invalid = selected_set - available
        if invalid:
            raise ValueError(f"Invalid networks: {invalid}. Available: {sorted(available)}")
        networks = {k: v for k, v in networks.items() if k in selected_set}
        _log(f"Using selected networks: {sorted(networks.keys())}")
    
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


def aggregate_to_networks(connectivity_matrix: np.ndarray, network_assignments: dict):
    """Aggregate to network level."""
    network_names = list(network_assignments.keys())
    n_networks = len(network_names)
    network_conn = np.zeros((n_networks, n_networks))
    
    for i, net_i in enumerate(network_names):
        rois_i = network_assignments[net_i]
        for j, net_j in enumerate(network_names):
            rois_j = network_assignments[net_j]
            submatrix = connectivity_matrix[np.ix_(rois_i, rois_j)]
            
            if i == j:
                mask = np.triu(np.ones(submatrix.shape), k=1).astype(bool)
                if mask.sum() > 0:
                    network_conn[i, j] = submatrix[mask].mean()
                else:
                    network_conn[i, j] = 0
            else:
                network_conn[i, j] = submatrix.mean()
    
    return network_conn, network_names


def vectorize_network_connectivity(network_conn: np.ndarray) -> np.ndarray:
    """Vectorize upper triangle."""
    n = network_conn.shape[0]
    triu_idx = np.triu_indices(n, k=0)
    return network_conn[triu_idx]


def main():
    parser = argparse.ArgumentParser(description="RSFC + Behavioral classification")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--metadata", required=True, 
                       help="CSV with: subject_id, group, and behavioral columns")
    parser.add_argument("--parcellation", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--networks", nargs='+', default=None,
                       help="Networks to include (e.g., Default Salience)")
    parser.add_argument("--behavioral_features", nargs='+', default=None,
                       help="Behavioral column names to include (e.g., age bdi_score)")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    _log("=" * 70)
    _log("RSFC + BEHAVIORAL DATA CLASSIFICATION")
    _log("=" * 70)
    
    # Load data
    _log("\nLoading subject data...")
    subjects, roi_names = load_roi_timeseries(args.data_dir, 
                                              metadata_file=args.metadata,
                                              parcellation_file=args.parcellation)
    n_rois = len(roi_names)
    
    # Load metadata
    _log("Loading metadata with behavioral features...")
    meta = pd.read_csv(args.metadata)
    meta["group_norm"] = meta["group"].str.strip().str.lower().map({"control": 0, "depression": 1})
    
    if meta["group_norm"].isna().any():
        bad = meta.loc[meta["group_norm"].isna(), ["subject_id", "group"]]
        raise ValueError(f"Unrecognized group labels:\n{bad}")
    
    subj_ids = [sid for sid in sorted(subjects.keys()) if sid in set(meta["subject_id"])]
    y = meta.set_index("subject_id").loc[subj_ids, "group_norm"].values.astype(int)
    
    _log(f"\nSubjects: {len(subj_ids)}")
    _log(f"  Controls: {(y==0).sum()}")
    _log(f"  Depression: {(y==1).sum()}")
    
    # Get network assignments
    network_assignments = get_gordon_network_assignments(
        parcellation_file=args.parcellation,
        selected_networks=args.networks
    )
    n_networks = len(network_assignments)
    n_fc_features = n_networks * (n_networks + 1) // 2
    
    # Compute FC features
    _log(f"\nComputing network connectivity features...")
    _log(f"  Networks: {n_networks}")
    _log(f"  FC features: {n_fc_features}")
    
    X_fc = np.zeros((len(subj_ids), n_fc_features), dtype=float)
    
    for k, sid in enumerate(subj_ids):
        roi_conn_z = compute_connectivity_z(subjects[sid])
        net_conn, _ = aggregate_to_networks(roi_conn_z, network_assignments)
        X_fc[k, :] = vectorize_network_connectivity(net_conn)
    
    if np.any(np.isnan(X_fc)):
        X_fc = np.nan_to_num(X_fc, nan=0.0)
    
    # Extract behavioral features
    if args.behavioral_features:
        _log(f"\nAdding behavioral features: {args.behavioral_features}")
        
        # Check if columns exist
        missing_cols = [col for col in args.behavioral_features if col not in meta.columns]
        if missing_cols:
            raise ValueError(
                f"Behavioral features not found in metadata: {missing_cols}\n"
                f"Available columns: {list(meta.columns)}"
            )
        
        # Extract behavioral data
        meta_indexed = meta.set_index("subject_id")
        X_behav = meta_indexed.loc[subj_ids, args.behavioral_features].values
        
        # Handle missing values
        if np.any(np.isnan(X_behav)):
            n_missing = np.isnan(X_behav).sum()
            _log(f"  WARNING: {n_missing} missing behavioral values, using mean imputation")
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='mean')
            X_behav = imputer.fit_transform(X_behav)
        
        # Check for categorical variables
        for i, feat_name in enumerate(args.behavioral_features):
            unique_vals = len(np.unique(X_behav[:, i]))
            _log(f"  {feat_name}: {unique_vals} unique values")
            
            # If only 2-3 unique values, might be categorical
            if unique_vals <= 3:
                _log(f"    (treating as continuous, but might be categorical)")
        
        # Combine FC + behavioral
        X_combined = np.hstack([X_fc, X_behav])
        
        n_behav_features = X_behav.shape[1]
        feature_names = [f"FC_{i}" for i in range(n_fc_features)] + args.behavioral_features
        
        _log(f"\nCOMBINED FEATURES:")
        _log(f"  FC features: {n_fc_features}")
        _log(f"  Behavioral features: {n_behav_features}")
        _log(f"  Total features: {X_combined.shape[1]}")
        
    else:
        _log("\nNo behavioral features specified, using FC only")
        X_combined = X_fc
        feature_names = [f"FC_{i}" for i in range(n_fc_features)]
    
    # Classification
    _log("\nFitting classifier...")
    
    clf = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                             max_iter=1000, random_state=args.seed)
    
    pipe = Pipeline(steps=[
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("clf", clf),
    ])
    
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    
    y_pred = cross_val_predict(pipe, X_combined, y, cv=cv, method="predict")
    decision_vals = cross_val_predict(pipe, X_combined, y, cv=cv, method="decision_function")
    
    acc = accuracy_score(y, y_pred)
    bacc = balanced_accuracy_score(y, y_pred)
    try:
        auc = roc_auc_score(y, decision_vals)
    except:
        auc = float("nan")
    conf = confusion_matrix(y, y_pred)
    
    tn, fp, fn, tp = conf.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    _log("Running permutation test...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, perm_scores, pvalue = permutation_test_score(
            pipe, X_combined, y, scoring="balanced_accuracy", cv=cv,
            n_permutations=1000, n_jobs=-1, random_state=args.seed
        )
    
    # Fit on all data for feature importance
    pipe.fit(X_combined, y)
    coef = pipe.named_steps["clf"].coef_.ravel()
    
    # Save results
    metrics_path = os.path.join(args.out_dir, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("RSFC + BEHAVIORAL DATA CLASSIFICATION\n")
        f.write("=" * 70 + "\n\n")
        f.write("FEATURES\n")
        f.write("-" * 70 + "\n")
        f.write(f"FC features: {n_fc_features}\n")
        if args.behavioral_features:
            f.write(f"Behavioral features: {len(args.behavioral_features)}\n")
            f.write(f"  {', '.join(args.behavioral_features)}\n")
        f.write(f"Total features: {X_combined.shape[1]}\n\n")
        f.write("SAMPLE\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total: {len(subj_ids)}\n")
        f.write(f"Controls: {(y==0).sum()}\n")
        f.write(f"Depression: {(y==1).sum()}\n\n")
        f.write("PERFORMANCE\n")
        f.write("-" * 70 + "\n")
        f.write(f"Accuracy: {acc:.3f}\n")
        f.write(f"Balanced Accuracy: {bacc:.3f}\n")
        f.write(f"AUC: {auc:.3f}\n")
        f.write(f"Sensitivity: {sensitivity:.3f}\n")
        f.write(f"Specificity: {specificity:.3f}\n")
        f.write(f"PPV: {ppv:.3f}\n")
        f.write(f"NPV: {npv:.3f}\n\n")
        f.write(f"Confusion Matrix:\n{conf}\n\n")
        f.write(f"Permutation p-value: {pvalue:.4f}\n")
    
    # Feature importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coef,
        'abs_coefficient': np.abs(coef)
    }).sort_values('abs_coefficient', ascending=False)
    
    importance_df.to_csv(os.path.join(args.out_dir, "feature_importance.csv"), index=False)
    
    # Visualize feature importance
    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.3)))
    top_n = min(20, len(feature_names))
    top_features = importance_df.head(top_n)
    
    colors = ['blue' if 'FC' in f else 'orange' for f in top_features['feature']]
    ax.barh(range(top_n), top_features['abs_coefficient'], color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features['feature'])
    ax.set_xlabel('Absolute Coefficient')
    ax.set_title(f'Top {top_n} Feature Importance\n(Blue=FC, Orange=Behavioral)')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "feature_importance.png"), dpi=150)
    plt.close()
    
    # Save predictions
    pd.DataFrame({"subject_id": subj_ids, "y_true": y, "y_pred": y_pred}).to_csv(
        os.path.join(args.out_dir, "predictions.csv"), index=False)
    pd.DataFrame({"subject_id": subj_ids, "decision_value": decision_vals}).to_csv(
        os.path.join(args.out_dir, "decision_values.csv"), index=False)
    
    _log(f"\nResults saved to: {args.out_dir}")
    _log("\nDone!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
