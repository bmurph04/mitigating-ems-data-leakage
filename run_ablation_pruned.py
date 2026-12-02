"""Ablation: Current (11 spatial + 32 temporal) vs. Pruned Orthogonal (4 spatial + 30 temporal) + Stronger Regularization.

Tests Models 4 (Poisson GBDT), 5 (Shared MLP), and 6 (GAT-GRU) on the exact same
4 spatial folds and chronological test shifts, without overwriting main pipeline outputs.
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
from sklearn.ensemble import HistGradientBoostingRegressor

from Data_Handler.data_storage import get_data_storage, generate_training_test_data
from Data_Handler.feature_names import FEATURE_SETTINGS_LABEL_CONCATENATION
from Data_Handler.spatial_cv import get_spatial_blocks
from Models.gat_gru import (
    BatchedNodeGRU,
    MaskedDemographicGAT,
    MaskedPoisson,
    build_demographic_similarity_graph,
)
from Models.types import DataType
from run_phase1 import compute_metrics
from run_phase2_tabular import build_fold_tabular_matrices
from run_phase3_gat_gru import assemble_gat_gru_inputs


def extract_pruned_1d_and_3d(X_list, data_storage):
    """Drops redundant Max_Pressure_Hg and Min_Pressure_Hg (r=0.96 with Avg_Pressure_Hg)."""
    fd = data_storage.get_filtered_features_df()
    overview = data_storage.get_features_overview(include_historic_ambulance_demand=True)

    drop_names = {
        "MAX_PRESSURE_HG_PREDICTION",
        "MIN_PRESSURE_HG_PREDICTION",
        "MAX_PRESSURE_HG_HISTORY",
        "MIN_PRESSURE_HG_HISTORY",
    }
    one_d_set = set(fd.loc[fd[FEATURE_SETTINGS_LABEL_CONCATENATION] == "1D", "Feature_w_Time"])
    three_d_set = set(fd.loc[fd[FEATURE_SETTINGS_LABEL_CONCATENATION] == "3D", "Feature_w_Time"])

    parts_1d, parts_3d = [], []
    for idx, feat in enumerate(overview):
        if feat.name in drop_names:
            continue
        arr = np.asarray(X_list[idx], dtype=np.float32)
        if feat in one_d_set:
            parts_1d.append(arr[:, None] if arr.ndim == 1 else arr)
        elif feat in three_d_set:
            parts_3d.append(arr[:, 0, 0, :, :])

    return np.concatenate(parts_1d, axis=1), np.concatenate(parts_3d, axis=-1)


def build_reg_shared_mlp(input_dim: int, lr: float = 1e-3) -> models.Model:
    reg = regularizers.l2(1e-3)
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(32, activation="relu", kernel_regularizer=reg)(inp)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(16, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(1, activation="softplus")(x)
    m = models.Model(inputs=inp, outputs=out)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0), loss=keras.losses.Poisson())
    return m


def build_reg_gat_gru(nr_rows, nr_cols, look_back, n_seq, n_stat, d_model=16, lr=1e-3):
    reg = regularizers.l2(1e-3)
    n_nodes = nr_rows * nr_cols
    seq_in = layers.Input(shape=(n_nodes, look_back, n_seq))
    static_in = layers.Input(shape=(n_nodes, n_stat))
    adj_in = layers.Input(shape=(n_nodes, n_nodes))

    h_self = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(static_in)
    h_self = layers.Dropout(0.25)(h_self)
    h_self = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(h_self)

    h_dyn = BatchedNodeGRU(units=d_model)(seq_in)
    h_dyn = layers.Dropout(0.25)(h_dyn)

    h_neigh, _ = MaskedDemographicGAT(d_model=d_model, dropout_rate=0.2)(h_self, h_dyn, adj_in)

    fused = layers.Concatenate(axis=-1)([h_self, h_neigh])
    fused = layers.Dense(d_model, activation="relu", kernel_regularizer=reg)(fused)
    fused = layers.Dropout(0.25)(fused)
    out = layers.Dense(1, activation="softplus")(fused)
    out_grid = layers.Reshape((nr_rows, nr_cols))(out)
    return models.Model(inputs=[seq_in, static_in, adj_in], outputs=out_grid)


def main():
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
    nr_rows, nr_cols = main_settings["nrRows"], main_settings["nrCols"]

    ds = get_data_storage(
        cache_path, cache_path, total_look_back,
        pd.interval_range(start=start, end=end, freq=time_interval),
        pd.interval_range(start=pd.Timestamp(main_settings["medic_earlierst_data"]), end=end, freq=time_interval),
        pd.interval_range(start=main_settings["min_lat"], end=main_settings["max_lat"], periods=nr_rows),
        pd.interval_range(start=main_settings["min_lon"], end=main_settings["max_lon"], periods=nr_cols),
        nr_rows, nr_cols, main_settings["calldata"],
        {"Type": main_settings["incident_types"].split(",")},
        main_settings["features_csv"], main_settings["shorten_one_hot"],
        data_types=[DataType.LAYER_BASED], train_fraction=train_fraction,
    )

    X = ds.X[DataType.LAYER_BASED]
    y = ds.y[DataType.LAYER_BASED]
    X_tr, y_tr, X_te, y_te = generate_training_test_data(
        *X, y=y, test_size=test_size, random_state=cnn_settings.get("random_state", 42), shuffle_data=shuffle_data
    )
    X_tr = [np.asarray(x, dtype=np.float32) for x in X_tr]
    X_te = [np.asarray(x, dtype=np.float32) for x in X_te]
    y_tr = np.asarray(y_tr, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.float32)

    temp_tr, whist_tr = extract_pruned_1d_and_3d(X_tr, ds)
    temp_te, whist_te = extract_pruned_1d_and_3d(X_te, ds)
    print(f"Pruned temporal dims: 1D={temp_tr.shape[1]} (was 32), 3D_hist={whist_tr.shape[-1]} (was 8)")

    ctx = np.load("Data/seattle_grid_spatial_context.npz")
    land_mask = ctx["land_mask"].astype(bool)
    log_pop = np.log1p(np.maximum(ctx["cell_population"], 0.0))
    land_frac = ctx["seattle_land_frac"]
    # 4 orthogonal spatial features
    spatial_raw = np.stack([
        log_pop,
        land_frac,
        np.nan_to_num(ctx["ghlth_crudeprev"], nan=0.0),
        np.nan_to_num(ctx["mhlth_crudeprev"], nan=0.0),
    ], axis=-1).astype(np.float32)
    print(f"Pruned spatial dims: {spatial_raw.shape[-1]} (was 11)")

    folds = get_spatial_blocks(nr_rows, nr_cols, n_splits=4)
    block_map = folds[0]["block_map"]
    n_tr_t, n_te_t = y_tr.shape[0], y_te.shape[0]

    oof_gbdt = np.zeros_like(y_te)
    oof_mlp = np.zeros_like(y_te)
    oof_gat = np.zeros_like(y_te)

    for fold in folds:
        k = fold["fold"]
        train_mask = fold["train_mask"].astype(bool)
        test_mask = fold["test_mask"].astype(bool)
        t_idx = np.where(test_mask)

        # Tabular (GBDT + MLP)
        X_tab_tr, X_tab_te = build_fold_tabular_matrices(temp_tr, temp_te, spatial_raw, land_mask, train_mask)
        tr_cell_mask = np.tile(train_mask.ravel(), n_tr_t)
        te_cell_mask = np.tile(test_mask.ravel(), n_te_t)
        X_tr_act, y_tr_act = X_tab_tr[tr_cell_mask], y_tr.reshape(-1)[tr_cell_mask]
        X_te_hold = X_tab_te[te_cell_mask]

        gbdt = HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, max_depth=4, learning_rate=0.04,
            l2_regularization=5.0, min_samples_leaf=100, random_state=42,
        )
        gbdt.fit(X_tr_act, y_tr_act)
        oof_gbdt[:, t_idx[0], t_idx[1]] = np.clip(gbdt.predict(X_te_hold), 0.0, None).reshape(n_te_t, len(t_idx[0]))

        keras.utils.set_random_seed(42 + k)
        mlp = build_reg_shared_mlp(X_tr_act.shape[1])
        mlp.fit(X_tr_act, y_tr_act[:, None], epochs=30, batch_size=512, validation_split=0.2,
                callbacks=[EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)], verbose=0)
        oof_mlp[:, t_idx[0], t_idx[1]] = mlp.predict(X_te_hold, batch_size=1024, verbose=0).ravel().reshape(n_te_t, len(t_idx[0]))

        # GAT-GRU
        adj_prior, spatial_z = build_demographic_similarity_graph(spatial_raw, land_mask, train_mask, top_k=8)
        X_gat_tr = assemble_gat_gru_inputs(X_tr[0], whist_tr, temp_tr, spatial_z, train_mask, adj_prior)
        X_gat_te = assemble_gat_gru_inputs(X_te[0], whist_te, temp_te, spatial_z, train_mask, adj_prior)

        keras.utils.set_random_seed(42 + k)
        gat = build_reg_gat_gru(nr_rows, nr_cols, total_look_back, X_gat_tr[0].shape[-1], X_gat_tr[1].shape[-1])
        gat.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0), loss=MaskedPoisson(fold["train_mask"]))
        gat.fit(X_gat_tr, y_tr, epochs=45, batch_size=32, validation_split=0.2,
                callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)], verbose=0)
        pred_gat = gat.predict(X_gat_te, batch_size=64, verbose=0)
        oof_gat[:, t_idx[0], t_idx[1]] = pred_gat[:, t_idx[0], t_idx[1]]

    prev = pd.read_csv("Results/phase3_all_metrics.csv", index_col=0).iloc[4:]
    new_df = pd.DataFrame([
        compute_metrics(y_te, oof_gbdt, block_map=block_map),
        compute_metrics(y_te, oof_mlp, block_map=block_map),
        compute_metrics(y_te, oof_gat, block_map=block_map),
    ], index=[
        "4b. Pruned+Reg Poisson GBDT (4 spat, 30 temp)",
        "5b. Pruned+Reg Shared MLP (4 spat, 30 temp)",
        "6b. Pruned+Reg GAT-GRU (4 spat, 30 temp)",
    ])
    comp = pd.concat([prev, new_df], axis=0)
    comp.to_csv("Results/ablation_pruned_vs_full.csv")
    print("\n=== ABLATION: FULL (11 SPATIAL) VS PRUNED + REGULARIZED (4 SPATIAL) ===")
    print(comp.to_markdown())


if __name__ == "__main__":
    main()
