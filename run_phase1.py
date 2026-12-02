import os
import sys

# Ensure working directory is forecasting/ so relative config/data paths resolve
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FORECASTING_DIR = os.path.join(REPO_ROOT, "forecasting")
os.chdir(FORECASTING_DIR)
if FORECASTING_DIR not in sys.path:
    sys.path.append(FORECASTING_DIR)
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
    
import argparse
import yaml
import copy
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
from keras.callbacks import EarlyStopping

from Data_Handler.data_storage import get_data_storage, generate_training_test_data
from Data_Handler.feature_names import Feature_w_Time
from Data_Handler.spatial_cv import get_spatial_blocks
from Results_Handler.results_handler import BestModel
from Models.cnn_generator import CNN, run_CNN
from Models.helper import MaskedMSE, MaskedWAPE
from Models.types import DataType, ModelType

def compute_metrics(y_true, y_pred, mask=None, block_map=None):
    """
    Computes a comprehensive suite of continuous regression,
    continuous ranking, multi-threshold AUROCs, and regional aggregation metrics.
    """
    # ------------------------------------------------------------------
    # 0. Spatial Masking
    # ------------------------------------------------------------------
    if mask is not None:
        idx = np.where(mask == 1)
        yt_flat = y_true[:, idx[0], idx[1]].ravel()
        yp_flat = y_pred[:, idx[0], idx[1]].ravel()
    else:
        yt_flat = y_true.ravel()
        yp_flat = y_pred.ravel()

    # ------------------------------------------------------------------
    # Approach 1: Continuous Ranking (Spearman's Rank Correlation)
    # ------------------------------------------------------------------
    spearman_rho, _ = spearmanr(yt_flat, yp_flat)
    if np.isnan(spearman_rho):
        spearman_rho = 0.0

    # ------------------------------------------------------------------
    # Approach 2: Multiple Severity Thresholds (AUROC >= 1, >= 2, >= 3)
    # ------------------------------------------------------------------
    threshold_aurocs = {}
    for th in [1.0, 2.0, 3.0]:
        y_bin = (yt_flat >= th).astype(int)
        if len(np.unique(y_bin)) > 1:
            threshold_aurocs[f"AUROC (≥{int(th)})"] = roc_auc_score(y_bin, yp_flat)
        else:
            threshold_aurocs[f"AUROC (≥{int(th)})"] = float("nan")

    # Within-Cell Mean AUROC (controls for static location baseline)
    cell_aurocs = []
    if y_true.ndim == 3:  # (Batch, Rows, Cols)
        for r in range(y_true.shape[1]):
            for c in range(y_true.shape[2]):
                if mask is not None and mask[r, c] == 0:
                    continue
                c_y = (y_true[:, r, c] > 0).astype(int)
                c_p = y_pred[:, r, c]
                if len(np.unique(c_y)) > 1:
                    cell_aurocs.append(roc_auc_score(c_y, c_p))
    mean_cell_auroc = np.nanmean(cell_aurocs) if cell_aurocs else float("nan")

    # ------------------------------------------------------------------
    # Approach 3: Error & Regional Aggregation
    # ------------------------------------------------------------------
    # Standard Continuous Error
    wape = np.sum(np.abs(yt_flat - yp_flat)) / (np.sum(np.abs(yt_flat)) + 1e-8) * 100
    rmse = np.sqrt(mean_squared_error(yt_flat, yp_flat))
    mae = mean_absolute_error(yt_flat, yp_flat)

    # Active-Only Error (evaluating only intervals/cells with true calls y > 0)
    pos_mask = (yt_flat > 0)
    if np.any(pos_mask):
        active_wape = np.sum(np.abs(yt_flat[pos_mask] - yp_flat[pos_mask])) / (np.sum(yt_flat[pos_mask]) + 1e-8) * 100
        active_mae = mean_absolute_error(yt_flat[pos_mask], yp_flat[pos_mask])
    else:
        active_wape, active_mae = float("nan"), float("nan")

    # Regional / Quadrant Aggregation WAPE (Summing demand across regions)
    if block_map is not None and y_true.ndim == 3:
        n_blocks = len(np.unique(block_map))
        y_true_reg = np.zeros((y_true.shape[0], n_blocks))
        y_pred_reg = np.zeros((y_pred.shape[0], n_blocks))
        for b in range(n_blocks):
            b_mask = (block_map == b)
            if mask is not None:
                b_mask = b_mask & (mask == 1)
            y_true_reg[:, b] = np.sum(y_true * b_mask[None, :, :], axis=(1, 2))
            y_pred_reg[:, b] = np.sum(y_pred * b_mask[None, :, :], axis=(1, 2))

        reg_wape = np.sum(np.abs(y_true_reg - y_pred_reg)) / (np.sum(np.abs(y_true_reg)) + 1e-8) * 100
    else:
        reg_wape = float("nan")

    return {
        # Continuous Error
        "WAPE (%)": wape,
        "RMSE": rmse,
        "MAE": mae,
        "Active-Only WAPE (%)": active_wape,
        "Regional WAPE (%)": reg_wape,
        # Continuous Ranking
        "Spearman ρ": spearman_rho,
        # Severity Threshold AUROCs
        "AUROC (≥1)": threshold_aurocs["AUROC (≥1)"],
        "AUROC (≥2)": threshold_aurocs["AUROC (≥2)"],
        "AUROC (≥3)": threshold_aurocs["AUROC (≥3)"],
        "Within-Cell AUROC": mean_cell_auroc,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Phase I EMS Cold-Start Benchmark.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of leak-free data_storage cache.")
    args = parser.parse_args()

    print("=" * 72)
    print("   PHASE I BENCHMARK: DATA-RICH ORACLE VS. TRANSDUCTIVE COLD-START   ")
    print("=" * 72)

    # 1. Load Main Settings
    with open("Settings/settings_main.yaml", "r") as f:
        main_settings = yaml.safe_load(f)
    with open("Settings/CNN/settings_cnn.yaml", "r") as f:
        cnn_settings = yaml.safe_load(f)

    # Consistent training settings across conditions
    cnn_settings["no_epochs"] = 40
    cnn_settings["early_stopping"] = True
    cnn_settings["learning_rate"] = 0.001

    test_size = cnn_settings.get("test_size", 0.2)
    shuffle_data = cnn_settings.get("shuffle_data", False)
    train_fraction = (1.0 - test_size) if not shuffle_data else None
    cache_path = "Data/data_storage_8h_medic_leakfree.pkl"

    start = pd.Timestamp(main_settings["start"])
    end = pd.Timestamp(main_settings["end"])
    total_look_back = main_settings["total_look_back"]
    time_interval = main_settings["time_interval"]
    nrRows = main_settings["nrRows"]
    nrCols = main_settings["nrCols"]
    incident_types = main_settings["incident_types"].split(",")
    filter_dict = {"Type": incident_types}

    lat_intervals = pd.interval_range(start=main_settings["min_lat"], end=main_settings["max_lat"], periods=nrRows)
    lon_intervals = pd.interval_range(start=main_settings["min_lon"], end=main_settings["max_lon"], periods=nrCols)
    time_intervals = pd.interval_range(start=start, end=end, freq=time_interval)
    time_intervals_medic = pd.interval_range(start=pd.Timestamp(main_settings["medic_earlierst_data"]), end=end, freq=time_interval)

    # Load Data (with train-only scalers & fixed holiday features)
    data_storage = get_data_storage(
        cache_path,
        cache_path,
        total_look_back,
        time_intervals,
        time_intervals_medic,
        lat_intervals,
        lon_intervals,
        nrRows,
        nrCols,
        main_settings["calldata"],
        filter_dict,
        main_settings["features_csv"],
        main_settings["shorten_one_hot"],
        data_types=[DataType.LAYER_BASED],
        train_fraction=train_fraction,
        force_rebuild=args.rebuild,
    )

    X = data_storage.X[DataType.LAYER_BASED]
    y = data_storage.y[DataType.LAYER_BASED]
    features_df = data_storage.get_filtered_features_df()
    features_overview = data_storage.get_features_overview(include_historic_ambulance_demand=True)

    X_tr, y_tr, X_te, y_te = generate_training_test_data(
        *X,
        y=y,
        test_size=test_size,
        random_state=cnn_settings.get("random_state", 42),
        shuffle_data=shuffle_data,
    )

    X_tr = [np.asarray(x, dtype=np.float32) for x in X_tr]
    X_te = [np.asarray(x, dtype=np.float32) for x in X_te]
    y_tr = np.asarray(y_tr, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.float32)

    folds = get_spatial_blocks(nrRows, nrCols, n_splits=4)
    block_map = folds[0]["block_map"]

    # -------------------------------------------------------------
    # CONDITION 0: NAIVE BASELINE (Cell x 8h-Shift Historical Mean)
    # -------------------------------------------------------------
    print("\n[Condition 0/3] Running Naive Baseline (Cell x Shift Historical Mean)...")
    if Feature_w_Time.HOURS_PREDICTION in features_overview:
        hours_idx = features_overview.index(Feature_w_Time.HOURS_PREDICTION)
        shift_tr = np.argmax(X_tr[hours_idx], axis=1)
        shift_te = np.argmax(X_te[hours_idx], axis=1)
        n_shifts = X_tr[hours_idx].shape[1]
        cell_shift_means = np.zeros((n_shifts, nrRows, nrCols), dtype=np.float32)
        for s in range(n_shifts):
            mask_s = (shift_tr == s)
            cell_shift_means[s] = y_tr[mask_s].mean(axis=0) if np.any(mask_s) else y_tr.mean(axis=0)
        y_pred_naive = cell_shift_means[shift_te]
    else:
        y_pred_naive = np.broadcast_to(y_tr.mean(axis=0), y_te.shape).copy()
    metrics_naive = compute_metrics(y_te, y_pred_naive, block_map=block_map)

    # -------------------------------------------------------------
    # CONDITION 1: DATA-RICH ORACLE (Chronological Split + MSE)
    # -------------------------------------------------------------
    print("\n[Condition 1/3] Running Data-Rich Oracle (Chronological Split + MSE)...")
    base_settings = copy.deepcopy(cnn_settings)
    cnn_base = CNN(**base_settings)
    base_model = cnn_base.build_cnn_model(features_df, total_look_back, nrRows, nrCols)
    base_model.compile(optimizer=cnn_base.optimizer, loss=cnn_base.loss_function)
    es_base = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    base_model.fit(
        X_tr,
        y_tr,
        epochs=base_settings["no_epochs"],
        batch_size=base_settings["batch_size"],
        validation_split=0.2,
        callbacks=[es_base],
        verbose=1,
    )
    y_pred_base = base_model.predict(X_te, verbose=0)
    metrics_base = compute_metrics(y_te, y_pred_base, block_map=block_map)

    # -------------------------------------------------------------
    # CONDITION 2: TRANSDUCTIVE COLD-START (Spatial CV + Masked MSE)
    # -------------------------------------------------------------
    print("\n[Condition 2/3] Running Transductive Cold-Start (Spatial-Block CV + Masked MSE)...")
    oof_pred_scv_mse = np.zeros_like(y_te)

    for fold in folds:
        k = fold["fold"]
        print(f"  Training Fold {k+1}/4 (Holding out quadrant {k})...")
        scv_settings = copy.deepcopy(cnn_settings)

        # Zero-out held-out block calls in historical lookback for BOTH train and test
        X_tr_masked = [np.copy(x) for x in X_tr]
        X_tr_masked[0] = X_tr_masked[0] * fold["train_mask"][None, :, :, None, None]
        X_te_masked = [np.copy(x) for x in X_te]
        X_te_masked[0] = X_te_masked[0] * fold["train_mask"][None, :, :, None, None]

        masked_mse = MaskedMSE(fold["train_mask"])
        cnn_fold = CNN(**scv_settings)
        m = cnn_fold.build_cnn_model(features_df, total_look_back, nrRows, nrCols)
        m.compile(optimizer=cnn_fold.optimizer, loss=masked_mse)

        es_fold = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        m.fit(
            X_tr_masked,
            y_tr,
            epochs=scv_settings["no_epochs"],
            batch_size=scv_settings["batch_size"],
            validation_split=0.2,
            callbacks=[es_fold],
            verbose=0,
        )
        fold_pred = m.predict(X_te_masked, verbose=0)

        # Store out-of-fold prediction strictly for the test block cells
        t_idx = np.where(fold["test_mask"] == 1)
        oof_pred_scv_mse[:, t_idx[0], t_idx[1]] = fold_pred[:, t_idx[0], t_idx[1]]

    metrics_scv_mse = compute_metrics(y_te, oof_pred_scv_mse, block_map=block_map)

    # -------------------------------------------------------------
    # CONDITION 3: TRANSDUCTIVE COLD-START (Spatial CV + Masked WAPE)
    # -------------------------------------------------------------
    print("\n[Condition 3/3] Running Transductive Cold-Start (Spatial-Block CV + Masked WAPE + Softplus)...")
    oof_pred_scv_wape = np.zeros_like(y_te)

    for fold in folds:
        k = fold["fold"]
        print(f"  Training Fold {k+1}/4 with WAPE loss...")
        wape_settings = copy.deepcopy(cnn_settings)
        wape_settings["activation_dense_2"] = "softplus"  # Non-negative predictions

        X_tr_masked = [np.copy(x) for x in X_tr]
        X_tr_masked[0] = X_tr_masked[0] * fold["train_mask"][None, :, :, None, None]
        X_te_masked = [np.copy(x) for x in X_te]
        X_te_masked[0] = X_te_masked[0] * fold["train_mask"][None, :, :, None, None]

        masked_wape = MaskedWAPE(fold["train_mask"])
        cnn_fold = CNN(**wape_settings)
        m = cnn_fold.build_cnn_model(features_df, total_look_back, nrRows, nrCols)
        m.compile(optimizer=cnn_fold.optimizer, loss=masked_wape)

        es_fold = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        m.fit(
            X_tr_masked,
            y_tr,
            epochs=wape_settings["no_epochs"],
            batch_size=wape_settings["batch_size"],
            validation_split=0.2,
            callbacks=[es_fold],
            verbose=0,
        )
        fold_pred = m.predict(X_te_masked, verbose=0)

        t_idx = np.where(fold["test_mask"] == 1)
        oof_pred_scv_wape[:, t_idx[0], t_idx[1]] = fold_pred[:, t_idx[0], t_idx[1]]

    metrics_scv_wape = compute_metrics(y_te, oof_pred_scv_wape, block_map=block_map)

    # -------------------------------------------------------------
    # RESULTS COMPARISON TABLE & ARTIFACT PERSISTENCE
    # -------------------------------------------------------------
    df_results = pd.DataFrame(
        [metrics_naive, metrics_base, metrics_scv_mse, metrics_scv_wape],
        index=[
            "0. Naive Baseline (Cell x Shift Mean)",
            "1. Data-Rich Oracle (Chrono Split 3D CNN + MSE)",
            "2. Transductive Cold-Start (Spatial CV + Masked MSE)",
            "3. Transductive Cold-Start (Spatial CV + Masked WAPE + Softplus)",
        ],
    )

    os.makedirs("Results", exist_ok=True)
    df_results.to_csv("Results/phase1_metrics.csv")
    np.savez(
        "Results/phase1_predictions.npz",
        y_te=y_te,
        y_pred_naive=y_pred_naive,
        y_pred_base=y_pred_base,
        oof_pred_scv_mse=oof_pred_scv_mse,
        oof_pred_scv_wape=oof_pred_scv_wape,
        block_map=block_map,
    )

    print("\n" + "=" * 80)
    print("                    FINAL PHASE I BENCHMARK RESULTS")
    print("=" * 80)
    print(df_results.to_markdown())
    print("=" * 80)
    print("Saved metrics -> forecasting/Results/phase1_metrics.csv")
    print("Saved predictions -> forecasting/Results/phase1_predictions.npz")

if __name__ == "__main__":
    main()