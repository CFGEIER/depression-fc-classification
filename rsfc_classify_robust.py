#!/usr/bin/env python3
"""
RSFC Classification Pipeline (Depression vs. Control) - ROBUST VERSION
----------------------------------------------------
This version handles inconsistent CSV formats across files by detecting
delimiter for EACH file individually.
"""
import argparse
import os
import glob
import sys
import warnings

import numpy as np
import pandas as pd

from itertools import combinations
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# nilearn is optional (for connectome plotting)
_HAVE_NILEARN = False
try:
    from nilearn import plotting as nlp
    _HAVE_NILEARN = True
except Exception:
    _HAVE_NILEARN = False


def _log(msg: str):
    print(f"[rsfc] {msg}", flush=True)


def load_csv_robust(filepath: str, expected_n_cols: int = None) -> pd.DataFrame:
    """
    Robustly load a CSV file, handling various formats:
    - Standard comma-separated
    - Space-delimited
    - Tab-delimited
    - Space-delimited data in a single column (needs splitting)
    """
    # First attempt: standard read
    df = pd.read_csv(filepath)
    
    # Check if we have only 1 column with space-separated data inside
    if len(df.columns) == 1:
        # Get the first value to check
        first_val = str(df.iloc[0, 0])
        
        # If it contains spaces, it's likely space-delimited data in one column
        if ' ' in first_val and len(first_val.split()) > 10:
            _log(f"  Detected space-delimited data in single column for {os.path.basename(filepath)}")
            # Read as space-delimited, no header
            df = pd.read_csv(filepath, sep=r'\s+', header=None)
            # Generate column names
            df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
            _log(f"  Converted to {len(df.columns)} columns")
    
    # If still only 1 column but expected more, try other delimiters
    elif len(df.columns) == 1 and expected_n_cols and expected_n_cols > 1:
        _log(f"  File has 1 column but expected {expected_n_cols}, trying other delimiters...")
        
        # Try tab
        df_tab = pd.read_csv(filepath, sep='\t')
        if len(df_tab.columns) > 1:
            df = df_tab
            _log(f"  Successfully read with tab delimiter: {len(df.columns)} columns")
        else:
            # Try space
            try:
                df_space = pd.read_csv(filepath, sep=r'\s+', header=None)
                if len(df_space.columns) > 1:
                    df = df_space
                    df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
                    _log(f"  Successfully read with space delimiter: {len(df.columns)} columns")
            except:
                pass
    
    # If no header detected (all numeric column names), generate ROI names
    if all(str(col).replace('.','').replace('-','').replace('e','').isdigit() or str(col) == '0' 
           for col in df.columns):
        df.columns = [f"ROI_{i+1}" for i in range(len(df.columns))]
    
    return df


def load_roi_timeseries(data_dir: str, metadata_file: str = None):
    """Load all subject CSVs in data_dir into dict[subject_id] -> (DataFrame, columns)."""
    csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    # Exclude metadata file if provided
    if metadata_file:
        metadata_basename = os.path.basename(metadata_file)
        csvs = [f for f in csvs if os.path.basename(f) != metadata_basename]
        _log(f"Excluded metadata file: {metadata_basename}")
    
    if not csvs:
        raise FileNotFoundError(f"No subject CSV files found in {data_dir} after excluding metadata")
    
    subjects = {}
    roi_columns_ref = None
    expected_n_cols = None

    for f in csvs:
        sid = Path(f).stem
        _log(f"Loading {os.path.basename(f)}...")
        
        # Load with robust method, using expected column count if known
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


def compute_connectivity_z(df: pd.DataFrame) -> np.ndarray:
    """Pearson correlation across ROI columns, Fisher z-transform, return N×N."""
    # Remove any ROIs with zero variance (constant across time)
    data = df.values.T  # Shape: (n_rois, n_timepoints)
    
    # Calculate variance for each ROI
    variances = np.var(data, axis=1)
    
    # Check for zero-variance ROIs
    zero_var_mask = variances < 1e-10  # essentially zero
    n_zero_var = zero_var_mask.sum()
    
    if n_zero_var > 0:
        _log(f"  WARNING: {n_zero_var} ROIs have zero/near-zero variance (constant signal) - setting their correlations to 0")
        # Replace zero-variance ROIs with small random noise to avoid NaN
        for i in np.where(zero_var_mask)[0]:
            data[i] = np.random.normal(0, 1e-6, data.shape[1])
    
    # Compute correlation
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.corrcoef(data)
    
    # Replace any remaining NaN or inf values with 0
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Ensure diagonal is exactly 1
    np.fill_diagonal(corr, 1.0)
    
    # Clip for numerical stability before arctanh
    corr = np.clip(corr, -0.999999, 0.999999)
    
    # Fisher z-transform
    z = np.arctanh(corr)
    
    # Final check for any NaN values
    if np.any(np.isnan(z)):
        _log(f"  WARNING: NaN values detected after z-transform, replacing with 0")
        z = np.nan_to_num(z, nan=0.0)
    
    return z


def upper_triangle_indices(n: int):
    return np.triu_indices(n, k=1)


def vectorize_upper_tri(mat: np.ndarray, tri_idx=None) -> np.ndarray:
    if tri_idx is None:
        tri_idx = upper_triangle_indices(mat.shape[0])
    return mat[tri_idx]


def build_feature_names(roi_names):
    """Generate 'ROIi--ROIj' for upper-tri edge naming."""
    n = len(roi_names)
    tri = upper_triangle_indices(n)
    names = [f"{roi_names[i]}--{roi_names[j]}" for i, j in zip(*tri)]
    return names, tri


def fit_evaluate_pipeline(X: np.ndarray, y: np.ndarray, cv_splits: int = 5, random_state: int = 42):
    """
    Build a nested pipeline (scaler → L1-sparse selector → linear SVM) and evaluate with CV.
    Uses class_weight='balanced' to handle unequal group sizes.
    Returns fitted pipeline on full data and CV diagnostics.
    """
    # Check class distribution
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique, counts))
    _log(f"  Class distribution: Control={class_dist.get(0, 0)}, Depression={class_dist.get(1, 0)}")
    
    # Use class_weight='balanced' to handle unequal group sizes
    # This gives more weight to the minority class (controls)
    selector = SelectFromModel(
        estimator=LinearSVC(C=0.05, penalty="l1", dual=False, max_iter=5000, 
                           class_weight='balanced', random_state=random_state)
    )
    clf = SVC(kernel="linear", C=1.0, probability=False, 
              class_weight='balanced', random_state=random_state)

    pipe = Pipeline(steps=[
        ("scale", StandardScaler(with_mean=True, with_std=True)),
        ("select", selector),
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
    
    # Additional metrics for imbalanced data
    tn, fp, fn, tp = conf.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall for depression
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # Recall for control
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Precision for depression
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Precision for control

    _log("Running permutation test (1000 permutations)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, perm_scores, pvalue = permutation_test_score(
            pipe, X, y, scoring="accuracy", cv=cv, n_permutations=1000, n_jobs=None, random_state=random_state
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


def extract_linear_weights(fitted_pipe, n_edges, tri_idx):
    """
    Reconstruct an N×N symmetric weight matrix from the final linear SVM.
    Handles feature selection mapping.
    """
    selector = fitted_pipe.named_steps["select"]
    clf = fitted_pipe.named_steps["clf"]

    support_mask = selector.get_support()
    if hasattr(clf, "coef_"):
        coef_sel = clf.coef_.ravel()
    else:
        raise RuntimeError("Classifier does not expose linear coefficients; use a linear SVM or LogisticRegression.")

    full_coef = np.zeros(n_edges, dtype=float)
    full_coef[support_mask] = coef_sel

    n = int((1 + np.sqrt(1 + 8 * n_edges)) / 2)
    W = np.zeros((n, n), dtype=float)
    W[tri_idx] = full_coef
    W = W + W.T
    return W, full_coef, support_mask


def plot_connectome_or_heatmap(W: np.ndarray, roi_coords: pd.DataFrame, out_png: str, title: str = "Classifier weights"):
    if roi_coords is not None and _HAVE_NILEARN:
        coords = roi_coords[["x", "y", "z"]].values
        abs_W = np.abs(W.copy())
        np.fill_diagonal(abs_W, 0.0)
        thresh = np.percentile(abs_W[abs_W > 0], 90) if np.any(abs_W > 0) else 0.0
        display = nlp.plot_connectome(W, coords, edge_threshold=thresh, title=title)
        display.savefig(out_png, dpi=200)
        plt.close('all')
    else:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111)
        im = ax.imshow(W, aspect="auto", interpolation="nearest")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="RSFC depression vs control classifier (SVM).")
    parser.add_argument("--data_dir", required=True, help="Directory containing subject CSV time series (one per subject).")
    parser.add_argument("--metadata", required=True, help="CSV with columns: subject_id, group (depression/control).")
    parser.add_argument("--roi_coords", default=None, help="Optional CSV with columns: x,y,z (MNI coords per ROI).")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--cv", type=int, default=5, help="Number of CV folds (default=5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _log("Loading subject CSV files...")
    subjects, roi_names = load_roi_timeseries(args.data_dir, metadata_file=args.metadata)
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
        raise ValueError(f"Unrecognized group labels in metadata:\n{bad}")

    subj_ids_sorted = sorted(subjects.keys())
    subj_ids = [sid for sid in subj_ids_sorted if sid in set(meta["subject_id"])]
    if len(subj_ids) < len(subj_ids_sorted):
        missing = set(subj_ids_sorted) - set(subj_ids)
        _log(f"WARNING: {len(missing)} subjects missing from metadata and will be ignored: {sorted(missing)[:5]}...")

    feature_names, tri_idx = build_feature_names(roi_names)
    n_edges = len(feature_names)

    _log(f"Computing connectivity matrices for {len(subj_ids)} subjects...")
    X = np.zeros((len(subj_ids), n_edges), dtype=float)
    for k, sid in enumerate(subj_ids):
        zmat = compute_connectivity_z(subjects[sid])
        X[k, :] = vectorize_upper_tri(zmat, tri_idx=tri_idx)

    y = meta.set_index("subject_id").loc[subj_ids, "group_norm"].values.astype(int)

    # Final NaN check
    if np.any(np.isnan(X)):
        n_nan = np.isnan(X).sum()
        _log(f"ERROR: Feature matrix contains {n_nan} NaN values after connectivity computation!")
        _log("This indicates a serious data quality issue. Attempting to fix...")
        X = np.nan_to_num(X, nan=0.0)
        _log(f"Replaced NaN values with 0. Proceeding with caution.")

    # Data quality check
    _log("Checking data quality...")
    n_zero_var_subjects = 0
    for k, sid in enumerate(subj_ids):
        data = subjects[sid].values
        variances = np.var(data, axis=0)
        n_zero_var = (variances < 1e-10).sum()
        if n_zero_var > 0:
            n_zero_var_subjects += 1
            if n_zero_var_subjects <= 3:  # Only show first 3
                _log(f"  Subject {sid}: {n_zero_var}/{n_rois} ROIs have zero variance")
    
    if n_zero_var_subjects > 0:
        _log(f"  Total: {n_zero_var_subjects}/{len(subj_ids)} subjects have ROIs with zero variance")
        _log(f"  These will be handled automatically to prevent NaN values")
    else:
        _log(f"  All ROIs have non-zero variance across all subjects ✓")

    _log("Fitting cross-validated pipeline and evaluating performance...")
    pipe, cvinfo = fit_evaluate_pipeline(X, y, cv_splits=args.cv, random_state=args.seed)

    metrics_path = os.path.join(args.out_dir, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("RSFC Classification (Depression vs. Control)\n")
        f.write("===========================================\n\n")
        f.write("SAMPLE INFORMATION\n")
        f.write("------------------\n")
        f.write(f"Total subjects: {len(subj_ids)}\n")
        f.write(f"  Controls (class 0): {(y==0).sum()}\n")
        f.write(f"  Depression (class 1): {(y==1).sum()}\n")
        f.write(f"ROIs: {n_rois}\n")
        f.write(f"Edges (features): {n_edges}\n")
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
        f.write(f"Permutation test (accuracy): score={cvinfo['permutation_score']:.3f}, p={cvinfo['permutation_pvalue']:.4f}\n")
        f.write(f"\nNote: Used class_weight='balanced' to handle unequal group sizes\n")
    _log(f"Wrote metrics to {metrics_path}")

    pd.DataFrame({"subject_id": subj_ids, "y_true": y}).to_csv(os.path.join(args.out_dir, "y_true.csv"), index=False)
    pd.DataFrame({"subject_id": subj_ids, "y_pred": cvinfo["y_pred"]}).to_csv(os.path.join(args.out_dir, "y_pred.csv"), index=False)
    pd.DataFrame({"subject_id": subj_ids, "decision_value": cvinfo["decision_values"]}).to_csv(os.path.join(args.out_dir, "decision_values.csv"), index=False)
    pd.DataFrame({"feature_name": feature_names}).to_csv(os.path.join(args.out_dir, "feature_names.csv"), index=False)

    _log("Extracting linear model weights and saving top edges...")
    W, full_coef, support_mask = extract_linear_weights(pipe, n_edges=n_edges, tri_idx=tri_idx)

    np.save(os.path.join(args.out_dir, "coef_matrix.npy"), W)
    abs_coef = np.abs(full_coef)
    order = np.argsort(-abs_coef)
    top_k = min(200, (abs_coef > 0).sum())
    top_rows = []
    for idx in order[:top_k]:
        name = feature_names[idx]
        coef = full_coef[idx]
        top_rows.append({"feature": name, "weight": coef, "abs_weight": abs_coef[idx], "selected": bool(support_mask[idx])})
    pd.DataFrame(top_rows).to_csv(os.path.join(args.out_dir, "top_edges.csv"), index=False)

    roi_coords_df = None
    if args.roi_coords is not None and os.path.exists(args.roi_coords):
        roi_coords_df = pd.read_csv(args.roi_coords)
        if not set(["x", "y", "z"]).issubset(set(roi_coords_df.columns)):
            _log("roi_coords provided but missing columns x,y,z → skipping connectome plot.")
            roi_coords_df = None

    if roi_coords_df is not None and _HAVE_NILEARN:
        out_png = os.path.join(args.out_dir, "connectome_weights.png")
        _log("Plotting connectome with nilearn...")
        plot_connectome_or_heatmap(W, roi_coords_df, out_png, title="Linear SVM weights (final model)")
        _log(f"Wrote connectome plot to {out_png}")
    else:
        out_png = os.path.join(args.out_dir, "weights_heatmap.png")
        _log("Plotting weight heatmap (fallback)...")
        plot_connectome_or_heatmap(W, None, out_png, title="Linear SVM weights (final model)")
        _log(f"Wrote heatmap to {out_png}")

    _log("Done.")
    _log(f"Outputs are in: {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
