"""Phase II (Step 3): Inductive Tabular Baseline & Subgroup Equity Audit.

Evaluates two purely inductive models (zero cell IDs, zero coordinates,
zero historical call lags, zero fire-station distance) on the exact same
k=4 spatial blocks and chronological test shifts as run_phase1.py:
  - Model 3A: HistGradientBoostingRegressor (Poisson loss)
  - Model 3B: Shared-Weight Keras 3 MLP (Softplus + WAPE loss)

Also computes the CDC PLACES Subgroup Equity Audit (Top vs. Bottom
Vulnerability quartiles on inhabited land cells) across Phase 1 & Phase 2 models.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FORECASTING_DIR = os.path.join(REPO_ROOT, "forecasting")
os.chdir(FORECASTING_DIR)
if FORECASTING_DIR not in sys.path:
    sys.path.append(FORECASTING_DIR)
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

import yaml
import numpy as np
import pandas as pd
import keras
from keras import layers, models, regularizers
from keras.callbacks import EarlyStopping
import keras.ops as ops
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from Data_Handler.data_storage import get_data_storage, generate_training_test_data
from Data_Handler.feature_names import FEATURE_SETTINGS_LABEL_CONCATENATION
from Data_Handler.spatial_cv import get_spatial_blocks
from Models.types import DataType
from run_phase1 import compute_metrics


class ScalarWAPELoss(keras.losses.Loss):
    """Batch-level WAPE loss for scalar (cell, shift) predictions."""

    def __init__(self, epsilon: float = 1.0, name: str = "scalar_wape"):
        super().__init__(name=name)
        self.epsilon = epsilon

    def call(self, y_true, y_pred):
        abs_err = ops.abs(y_true - y_pred)
        abs_act = ops.abs(y_true)
        return ops.sum(abs_err) / (ops.sum(abs_act) + self.epsilon)


def build_shared_mlp(input_dim: int, lr: float = 1e-3) -> models.Model:
    """Shared-weight inductive MLP (64/32 + mild L2) with Softplus output and Poisson loss."""
    reg = regularizers.l2(1e-4)
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(inp)
    x = layers.Dropout(0.20)(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(1, activation="softplus")(x)
    model = models.Model(inputs=inp, outputs=out, name="InductiveSharedMLP")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=keras.losses.Poisson(),
    )
    return model


def extract_1d_temporal_features(X_list, data_storage):
    """Extracts pruned 1D calendar & prediction-weather features (dropping redundant Max/Min Pressure)."""
    features_df = data_storage.get_filtered_features_df()
    overview = data_storage.get_features_overview(include_historic_ambulance_demand=True)

    drop_names = {"MAX_PRESSURE_HG_PREDICTION", "MIN_PRESSURE_HG_PREDICTION"}
    one_d_names = set(
        features_df.loc[
            features_df[FEATURE_SETTINGS_LABEL_CONCATENATION] == "1D",
            "Feature_w_Time",
        ]
    )
    parts = []
    used_names = []
    for idx, feat in enumerate(overview):
        if feat in one_d_names and feat.name not in drop_names:
            arr = np.asarray(X_list[idx], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            parts.append(arr)
            used_names.append(feat.name)
    return np.concatenate(parts, axis=1), used_names


def build_fold_tabular_matrices(
    temp_tr: np.ndarray,
    temp_te: np.ndarray,
    spatial_raw: np.ndarray,
    land_mask: np.ndarray,
    train_mask: np.ndarray,
):
    """Builds leak-free (N*66, F) matrices with spatial scaler fit strictly on training land cells."""
    nr_rows, nr_cols, n_spat = spatial_raw.shape
    n_cells = nr_rows * nr_cols

    spat_flat = spatial_raw.reshape(n_cells, n_spat).copy()
    fit_cells = (train_mask & land_mask).ravel()

    scaler = StandardScaler()
    scaler.fit(spat_flat[fit_cells])
    spat_scaled = scaler.transform(spat_flat).astype(np.float32)
    # Keep water cells explicitly zeroed after scaling
    spat_scaled[~land_mask.ravel()] = 0.0

    def tile_features(temp_arr: np.ndarray) -> np.ndarray:
        n_t = temp_arr.shape[0]
        # Repeat each time step across all 66 cells; tile spatial features across time steps
        t_rep = np.repeat(temp_arr, n_cells, axis=0)
        s_rep = np.tile(spat_scaled, (n_t, 1))
        return np.concatenate([s_rep, t_rep], axis=1)

    return tile_features(temp_tr), tile_features(temp_te)


def compute_equity_audit(
    models_preds: dict,
    y_true: np.ndarray,
    land_mask: np.ndarray,
    vuln_index: np.ndarray,
) -> pd.DataFrame:
    """Stratifies inhabited land cells into CDC PLACES Vulnerability quartiles (Q1 vs Q4)."""
    land_scores = vuln_index[land_mask]
    q25, q75 = np.nanpercentile(land_scores, [25, 75])

    low_vuln_mask = land_mask & (vuln_index <= q25)
    high_vuln_mask = land_mask & (vuln_index >= q75)

    rows = []
    for model_name, y_pred in models_preds.items():
        record = {"Model": model_name}
        for label, cell_mask in [("Low Vuln (Q1)", low_vuln_mask), ("High Vuln (Q4)", high_vuln_mask)]:
            idx = np.where(cell_mask)
            yt = y_true[:, idx[0], idx[1]].ravel()
            yp = y_pred[:, idx[0], idx[1]].ravel()

            wape = float(np.sum(np.abs(yt - yp)) / (np.sum(np.abs(yt)) + 1e-8) * 100.0)
            active = yt > 0
            under_rate = float(np.mean(yp[active] < yt[active]) * 100.0) if np.any(active) else float("nan")
            mean_under_mag = float(np.mean(np.maximum(0.0, yt - yp)))
            mean_bias = float(np.mean(yt - yp))  # positive = net under-prediction

            record[f"{label} WAPE (%)"] = wape
            record[f"{label} Under-Pred Rate (%)"] = under_rate
            record[f"{label} Mean Deficit"] = mean_under_mag
            record[f"{label} Mean Bias (y-yhat)"] = mean_bias

        record["WAPE Gap (Q4 - Q1)"] = record["High Vuln (Q4) WAPE (%)"] - record["Low Vuln (Q1) WAPE (%)"]
        rows.append(record)

    return pd.DataFrame(rows).set_index("Model")


def main():
    print("=" * 72)
    print("   PHASE II (STEP 3): INDUCTIVE TABULAR BASELINE & EQUITY AUDIT   ")
    print("=" * 72)

    with open("Settings/settings_main.yaml", "r") as f:
        main_settings = yaml.safe_load(f)
    with open("Settings/CNN/settings_cnn.yaml", "r") as f:
        cnn_settings = yaml.safe_load(f)

    test_size = cnn_settings.get("test_size", 0.2)
    shuffle_data = cnn_settings.get("shuffle_data", False)
    train_fraction = (1.0 - test_size) if not shuffle_data else None
    cache_path = "Data/data_storage_8h_medic_leakfree.pkl"

    start = pd.Timestamp(main_settings["start"])
    end = pd.Timestamp(main_settings["end"])
    total_look_back = main_settings["total_look_back"]
    time_interval = main_settings["time_interval"]
    nr_rows = main_settings["nrRows"]
    nr_cols = main_settings["nrCols"]
    filter_dict = {"Type": main_settings["incident_types"].split(",")}

    data_storage = get_data_storage(
        cache_path,
        cache_path,
        total_look_back,
        pd.interval_range(start=start, end=end, freq=time_interval),
        pd.interval_range(start=pd.Timestamp(main_settings["medic_earlierst_data"]), end=end, freq=time_interval),
        pd.interval_range(start=main_settings["min_lat"], end=main_settings["max_lat"], periods=nr_rows),
        pd.interval_range(start=main_settings["min_lon"], end=main_settings["max_lon"], periods=nr_cols),
        nr_rows,
        nr_cols,
        main_settings["calldata"],
        filter_dict,
        main_settings["features_csv"],
        main_settings["shorten_one_hot"],
        data_types=[DataType.LAYER_BASED],
        train_fraction=train_fraction,
    )

    X = data_storage.X[DataType.LAYER_BASED]
    y = data_storage.y[DataType.LAYER_BASED]
    X_tr, y_tr, X_te, y_te = generate_training_test_data(
        *X, y=y, test_size=test_size, random_state=cnn_settings.get("random_state", 42), shuffle_data=shuffle_data
    )
    y_tr = np.asarray(y_tr, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.float32)

    # Verify exact alignment with Phase 1 test ground truth
    p1 = np.load("Results/phase1_predictions.npz")
    assert np.allclose(y_te, p1["y_te"]), "Test set mismatch with phase1_predictions.npz!"

    temp_tr, temp_names = extract_1d_temporal_features(X_tr, data_storage)
    temp_te, _ = extract_1d_temporal_features(X_te, data_storage)
    print(f"Temporal/Weather 1D features ({temp_tr.shape[1]} dims): {temp_names}")

    # Load public CDC PLACES spatial context (4 orthogonal features; exclude SVI & station dist)
    ctx = np.load("Data/seattle_grid_spatial_context.npz")
    ortho_cdc = ["ghlth_crudeprev", "mhlth_crudeprev"]
    land_mask = ctx["land_mask"].astype(bool)
    vuln_index = ctx["vulnerability_index"].astype(np.float32)
    station_dist = ctx["distance_to_nearest_station_km"].astype(np.float32)

    log_pop = np.log1p(np.maximum(ctx["cell_population"], 0.0))
    land_frac = ctx["seattle_land_frac"]
    spatial_channels = [log_pop, land_frac] + [np.nan_to_num(ctx[name], nan=0.0) for name in ortho_cdc]
    spatial_raw = np.stack(spatial_channels, axis=-1).astype(np.float32)  # (11, 6, 4)
    print(f"Inductive spatial features ({spatial_raw.shape[2]} dims): ['log1p_pop', 'land_frac'] + {ortho_cdc}")

    folds = get_spatial_blocks(nr_rows, nr_cols, n_splits=4)
    block_map = folds[0]["block_map"]

    oof_pred_gbdt = np.zeros_like(y_te)
    oof_pred_mlp = np.zeros_like(y_te)

    n_tr_t, n_te_t = y_tr.shape[0], y_te.shape[0]
    n_cells = nr_rows * nr_cols

    for fold in folds:
        k = fold["fold"]
        train_mask = fold["train_mask"].astype(bool)
        test_mask = fold["test_mask"].astype(bool)
        print(f"\n[Fold {k+1}/4] Holding out quadrant {k} ({int(test_mask.sum())} cells, "
              f"{int((test_mask & land_mask).sum())} land cells)...")

        X_tab_tr, X_tab_te = build_fold_tabular_matrices(
            temp_tr, temp_te, spatial_raw, land_mask, train_mask
        )

        # Filter training rows strictly to active training cells (train_mask == 1)
        tr_cell_mask = np.tile(train_mask.ravel(), n_tr_t)
        X_tr_active = X_tab_tr[tr_cell_mask]
        y_tr_active = y_tr.reshape(-1)[tr_cell_mask]

        # Test rows for held-out quadrant
        te_cell_mask = np.tile(test_mask.ravel(), n_te_t)
        X_te_holdout = X_tab_te[te_cell_mask]

        # --- Model 3A: Inductive Poisson GBDT (regularized) ---
        gbdt = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=200,
            max_depth=4,
            learning_rate=0.04,
            l2_regularization=5.0,
            min_samples_leaf=100,
            random_state=42,
        )
        gbdt.fit(X_tr_active, y_tr_active)
        pred_gbdt_holdout = np.clip(gbdt.predict(X_te_holdout), 0.0, None)

        # Map back to (n_te_t, nr_rows, nr_cols) for held-out cells
        t_idx = np.where(test_mask)
        oof_pred_gbdt[:, t_idx[0], t_idx[1]] = pred_gbdt_holdout.reshape(n_te_t, len(t_idx[0]))

        # --- Model 3B: Inductive Shared-Weight Keras 3 MLP (WAPE + Softplus) ---
        keras.utils.set_random_seed(42 + k)
        mlp = build_shared_mlp(X_tr_active.shape[1], lr=1e-3)
        es = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
        mlp.fit(
            X_tr_active,
            y_tr_active[:, None],
            epochs=30,
            batch_size=512,
            validation_split=0.2,
            callbacks=[es],
            verbose=0,
        )
        pred_mlp_holdout = mlp.predict(X_te_holdout, batch_size=1024, verbose=0).ravel()
        oof_pred_mlp[:, t_idx[0], t_idx[1]] = pred_mlp_holdout.reshape(n_te_t, len(t_idx[0]))

    # Compute overall metrics on exact same 66-cell y_te as Phase 1
    p1_metrics = pd.read_csv("Results/phase1_metrics.csv", index_col=0)
    m_gbdt = compute_metrics(y_te, oof_pred_gbdt, block_map=block_map)
    m_mlp = compute_metrics(y_te, oof_pred_mlp, block_map=block_map)

    p2_metrics = pd.DataFrame(
        [m_gbdt, m_mlp],
        index=[
            "4. Inductive Tabular (Poisson GBDT, CDC PLACES)",
            "5. Inductive Shared MLP (Poisson, CDC PLACES)",
        ],
    )
    all_metrics = pd.concat([p1_metrics, p2_metrics], axis=0)
    all_metrics.to_csv("Results/phase2_tabular_metrics.csv")

    # Subgroup Equity Audit across all models
    equity_df = compute_equity_audit(
        {
            "0. Naive Baseline (Cell x Shift)": p1["y_pred_naive"],
            "1. Data-Rich Oracle (3D CNN)": p1["y_pred_base"],
            "2. Cold-Start CNN (Masked MSE)": p1["oof_pred_scv_mse"],
            "3. Cold-Start CNN (Masked WAPE)": p1["oof_pred_scv_wape"],
            "4. Inductive Poisson GBDT": oof_pred_gbdt,
            "5. Inductive Shared MLP (Poisson)": oof_pred_mlp,
        },
        y_true=y_te,
        land_mask=land_mask,
        vuln_index=vuln_index,
    )
    equity_df.to_csv("Results/phase2_equity_audit.csv")

    np.savez(
        "Results/phase2_tabular_predictions.npz",
        y_te=y_te,
        oof_pred_gbdt=oof_pred_gbdt,
        oof_pred_mlp=oof_pred_mlp,
        land_mask=land_mask,
        vulnerability_index=vuln_index,
        distance_to_nearest_station_km=station_dist,
        block_map=block_map,
    )

    print("\n" + "=" * 90)
    print("              COMBINED PHASE I & II BENCHMARK RESULTS (ALL 66 CELLS)")
    print("=" * 90)
    print(all_metrics.to_markdown())
    print("\n" + "=" * 90)
    print("       SUBGROUP EQUITY AUDIT (HELD-OUT LAND CELLS: Q1 LOW vs Q4 HIGH VULN)")
    print("=" * 90)
    print(equity_df.to_markdown())
    print("=" * 90)


if __name__ == "__main__":
    main()
