"""Phase III (Step 4): Inductive Demographic-Graph GAT-GRU (Native Keras 3).

Runs independently on the cached leak-free Seattle dataset and spatial context,
producing out-of-fold predictions, attention matrices, and combined benchmark
& equity audit tables across all models (Models 0-6).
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
from keras.callbacks import EarlyStopping

from Data_Handler.data_storage import get_data_storage, generate_training_test_data
from Data_Handler.feature_names import (
    FEATURE_SETTINGS_LABEL_CONCATENATION,
    Feature_w_Time,
)
from Data_Handler.spatial_cv import get_spatial_blocks
from Models.gat_gru import (
    MaskedPoisson,
    build_demographic_similarity_graph,
    build_gat_gru_model,
)
from Models.types import DataType
from run_phase1 import compute_metrics
from run_phase2_tabular import compute_equity_audit, extract_1d_temporal_features


def extract_3d_weather_history(X_list, data_storage) -> np.ndarray:
    """Extracts pruned 3D weather history features (dropping redundant Max/Min Pressure)."""
    features_df = data_storage.get_filtered_features_df()
    overview = data_storage.get_features_overview(include_historic_ambulance_demand=True)

    drop_names = {"MAX_PRESSURE_HG_HISTORY", "MIN_PRESSURE_HG_HISTORY"}
    three_d_names = set(
        features_df.loc[
            features_df[FEATURE_SETTINGS_LABEL_CONCATENATION] == "3D",
            "Feature_w_Time",
        ]
    )
    parts = []
    for idx, feat in enumerate(overview):
        if feat in three_d_names and feat.name not in drop_names:
            arr = np.asarray(X_list[idx], dtype=np.float32)
            # Shape is (N, 1, 1, L, 1) -> squeeze spatial dims to (N, L, 1)
            parts.append(arr[:, 0, 0, :, :])
    if not parts:
        n_samples = X_list[0].shape[0]
        look_back = X_list[0].shape[3]
        return np.zeros((n_samples, look_back, 0), dtype=np.float32)
    return np.concatenate(parts, axis=-1)


def assemble_gat_gru_inputs(
    calls_cube: np.ndarray,
    weather_hist: np.ndarray,
    temp_1d: np.ndarray,
    spatial_z: np.ndarray,
    train_mask: np.ndarray,
    adj_prior: np.ndarray,
):
    """Builds leak-free [seq_in, static_in, adj_in] tensors for one spatial fold.

    Held-out call lags in calls_cube are multiplied by train_mask so both
    training and test held-out cells have strictly zero local call history.
    """
    n_samples, nr_rows, nr_cols, look_back, _ = calls_cube.shape
    n_nodes = nr_rows * nr_cols

    # Zero held-out cell call history in input cube
    calls_masked = calls_cube * train_mask[None, :, :, None, None]
    calls_nodes = calls_masked.reshape(n_samples, n_nodes, look_back, 1)

    # Broadcast 3D weather history (N, L, F_w) -> (N, N_nodes, L, F_w)
    w_nodes = np.broadcast_to(
        weather_hist[:, None, :, :],
        (n_samples, n_nodes, look_back, weather_hist.shape[-1]),
    )

    # Broadcast fold-standardized static spatial features (N_nodes, F_s)
    spat_flat = spatial_z.reshape(n_nodes, -1)
    s_seq = np.broadcast_to(
        spat_flat[None, :, None, :],
        (n_samples, n_nodes, look_back, spat_flat.shape[-1]),
    )

    seq_in = np.concatenate([calls_nodes, w_nodes, s_seq], axis=-1).astype(np.float32)

    # Static + target-shift weather/calendar node inputs: (N, N_nodes, F_s + F_1d)
    s_stat = np.broadcast_to(spat_flat[None, :, :], (n_samples, n_nodes, spat_flat.shape[-1]))
    t_stat = np.broadcast_to(temp_1d[:, None, :], (n_samples, n_nodes, temp_1d.shape[-1]))
    static_in = np.concatenate([s_stat, t_stat], axis=-1).astype(np.float32)

    adj_in = np.broadcast_to(adj_prior[None, :, :], (n_samples, n_nodes, n_nodes)).astype(np.float32)
    return [seq_in, static_in, adj_in]


def main():
    print("=" * 72)
    print("   PHASE III (STEP 4): INDUCTIVE DEMOGRAPHIC-GRAPH GAT-GRU   ")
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
    X_tr = [np.asarray(x, dtype=np.float32) for x in X_tr]
    X_te = [np.asarray(x, dtype=np.float32) for x in X_te]
    y_tr = np.asarray(y_tr, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.float32)

    p1 = np.load("Results/phase1_predictions.npz")
    p2 = np.load("Results/phase2_tabular_predictions.npz")
    assert np.allclose(y_te, p1["y_te"]), "Test target mismatch with Phase 1!"

    temp_tr, _ = extract_1d_temporal_features(X_tr, data_storage)
    temp_te, _ = extract_1d_temporal_features(X_te, data_storage)
    whist_tr = extract_3d_weather_history(X_tr, data_storage)
    whist_te = extract_3d_weather_history(X_te, data_storage)

    ctx = np.load("Data/seattle_grid_spatial_context.npz")
    ortho_cdc = ["ghlth_crudeprev", "mhlth_crudeprev"]
    land_mask = ctx["land_mask"].astype(bool)
    vuln_index = ctx["vulnerability_index"].astype(np.float32)

    log_pop = np.log1p(np.maximum(ctx["cell_population"], 0.0))
    land_frac = ctx["seattle_land_frac"]
    spatial_channels = [log_pop, land_frac] + [np.nan_to_num(ctx[name], nan=0.0) for name in ortho_cdc]
    spatial_raw = np.stack(spatial_channels, axis=-1).astype(np.float32)  # (11, 6, 4)

    folds = get_spatial_blocks(nr_rows, nr_cols, n_splits=4)
    block_map = folds[0]["block_map"]

    oof_pred_gat_gru = np.zeros_like(y_te)
    fold_attn_means = []
    fold_adj_priors = []

    for fold in folds:
        k = fold["fold"]
        train_mask = fold["train_mask"].astype(bool)
        test_mask = fold["test_mask"].astype(bool)

        # Build fold-specific leak-free demographic graph A_demo
        adj_prior, spatial_z = build_demographic_similarity_graph(
            spatial_raw, land_mask=land_mask, train_mask=train_mask, top_k=8
        )
        # Hard leakage assertions
        assert np.allclose(np.diag(adj_prior), 0.0), "Self-loops must be masked out!"
        assert np.allclose(adj_prior[:, ~train_mask.ravel()], 0.0), "Held-out nodes cannot be senders!"
        assert np.allclose(adj_prior[:, ~land_mask.ravel()], 0.0), "Water nodes cannot be senders!"

        X_gat_tr = assemble_gat_gru_inputs(X_tr[0], whist_tr, temp_tr, spatial_z, train_mask, adj_prior)
        X_gat_te = assemble_gat_gru_inputs(X_te[0], whist_te, temp_te, spatial_z, train_mask, adj_prior)

        # Double-check zeroed held-out lags in both train & test seq_in[:, test_nodes, :, 0]
        test_flat = test_mask.ravel()
        assert np.allclose(X_gat_tr[0][:, test_flat, :, 0], 0.0)
        assert np.allclose(X_gat_te[0][:, test_flat, :, 0], 0.0)

        print(f"\n[Fold {k+1}/4] Holding out quadrant {k} ({int(test_mask.sum())} cells, "
              f"{int((test_mask & land_mask).sum())} land) | avg active senders/land-node: "
              f"{(adj_prior[land_mask.ravel()] > 0).sum(axis=1).mean():.1f}")

        keras.utils.set_random_seed(42 + k)
        model, attn_model = build_gat_gru_model(
            nr_rows=nr_rows,
            nr_cols=nr_cols,
            look_back=total_look_back,
            n_seq_features=X_gat_tr[0].shape[-1],
            n_static_features=X_gat_tr[1].shape[-1],
            d_model=16,
            lr=1e-3,
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
            loss=MaskedPoisson(fold["train_mask"]),
        )
        es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        model.fit(
            X_gat_tr,
            y_tr,
            epochs=45,
            batch_size=32,
            validation_split=0.2,
            callbacks=[es],
            verbose=0,
        )

        # Predict and extract mean test attention weights
        fold_pred, fold_attn = attn_model.predict(X_gat_te, batch_size=64, verbose=0)
        t_idx = np.where(test_mask)
        oof_pred_gat_gru[:, t_idx[0], t_idx[1]] = fold_pred[:, t_idx[0], t_idx[1]]

        fold_attn_means.append(fold_attn.mean(axis=0))
        fold_adj_priors.append(adj_prior)

    # Combine metrics across all models (Models 0-6)
    p2_metrics = pd.read_csv("Results/phase2_tabular_metrics.csv", index_col=0)
    m_gat = compute_metrics(y_te, oof_pred_gat_gru, block_map=block_map)
    p3_row = pd.DataFrame([m_gat], index=["6. Inductive Demographic-Graph GAT-GRU (Masked Poisson)"])
    all_metrics = pd.concat([p2_metrics, p3_row], axis=0)
    all_metrics.to_csv("Results/phase3_all_metrics.csv")

    # Combined equity audit across all models (Models 0-6)
    equity_df = compute_equity_audit(
        {
            "0. Naive Baseline (Cell x Shift)": p1["y_pred_naive"],
            "1. Data-Rich Oracle (3D CNN)": p1["y_pred_base"],
            "2. Cold-Start CNN (Masked MSE)": p1["oof_pred_scv_mse"],
            "3. Cold-Start CNN (Masked WAPE)": p1["oof_pred_scv_wape"],
            "4. Inductive Poisson GBDT": p2["oof_pred_gbdt"],
            "5. Inductive Shared MLP (Poisson)": p2["oof_pred_mlp"],
            "6. Inductive GAT-GRU (Masked Poisson)": oof_pred_gat_gru,
        },
        y_true=y_te,
        land_mask=land_mask,
        vuln_index=vuln_index,
    )
    equity_df.to_csv("Results/phase3_equity_audit.csv")

    np.savez(
        "Results/phase3_gat_gru_predictions.npz",
        y_te=y_te,
        oof_pred_gat_gru=oof_pred_gat_gru,
        fold_attn_means=np.stack(fold_attn_means, axis=0),
        fold_adj_priors=np.stack(fold_adj_priors, axis=0),
        land_mask=land_mask,
        vulnerability_index=vuln_index,
        block_map=block_map,
    )

    print("\n" + "=" * 90)
    print("              FULL 7-MODEL BENCHMARK RESULTS (ALL 66 CELLS)")
    print("=" * 90)
    print(all_metrics.to_markdown())
    print("\n" + "=" * 90)
    print("       FULL SUBGROUP EQUITY AUDIT (HELD-OUT LAND CELLS: Q1 LOW vs Q4 HIGH VULN)")
    print("=" * 90)
    print(equity_df.to_markdown())
    print("=" * 90)


if __name__ == "__main__":
    main()
