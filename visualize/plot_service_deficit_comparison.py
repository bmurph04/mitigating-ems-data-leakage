"""Side-by-Side Comparison: Cold-Start SSM Service Deficit (CNN vs. GAT-GRU).

Reads directly from:
  - forecasting/Settings/settings_main.yaml
  - forecasting/Data/seattle_grid_spatial_context.npz
  - forecasting/Data/Seattle_Fire_Stations.geojson
  - forecasting/Results/X_test.p & model.keras (CNN)
  - forecasting/Results/phase3_gat_gru_predictions.npz (GAT-GRU OOF)

Outputs:
  - visualize/ssm_service_deficit_cnn_vs_gatgru.png
"""

import os
import pickle
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import contextily as cx
import keras
from shapely.geometry import Point

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(REPO_ROOT, "forecasting", "Settings", "settings_main.yaml")
DATA_DIR = os.path.join(REPO_ROOT, "forecasting", "Data")
RESULTS_DIR = os.path.join(REPO_ROOT, "forecasting", "Results")
OUT_FIG = os.path.join(REPO_ROOT, "visualize", "ssm_service_deficit_cnn_vs_gatgru.png")


def to_mercator(lon, lat):
    r_major = 6378137.0
    x = r_major * np.radians(lon)
    y = r_major * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y


def main():
    with open(SETTINGS_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    min_lat, max_lat = cfg["min_lat"], cfg["max_lat"]
    min_lon, max_lon = cfg["min_lon"], cfg["max_lon"]
    nr_rows, nr_cols = int(cfg["nrRows"]), int(cfg["nrCols"])

    ctx = np.load(os.path.join(DATA_DIR, "seattle_grid_spatial_context.npz"))
    land_mask = ctx["land_mask"].astype(bool)
    dist_km = ctx["distance_to_nearest_station_km"].astype(np.float32)
    vuln_idx = ctx["vulnerability_index"].astype(np.float32)

    # 1. CNN predictions
    with open(os.path.join(RESULTS_DIR, "X_test.p"), "rb") as f:
        X_test = pickle.load(f)
    if isinstance(X_test, list):
        X_test = [np.asarray(x, dtype=np.float32) for x in X_test]
    model = keras.models.load_model(os.path.join(RESULTS_DIR, "model.keras"), compile=False)
    cnn_pred = model.predict(X_test)
    cnn_mean = np.where(land_mask, cnn_pred.mean(axis=0), np.nan)
    cnn_deficit = np.where(land_mask, cnn_mean * dist_km, np.nan)

    # 2. GAT-GRU OOF predictions
    p3 = np.load(os.path.join(RESULTS_DIR, "phase3_gat_gru_predictions.npz"))
    gat_pred = p3["oof_pred_gat_gru"]
    gat_mean = np.where(land_mask, gat_pred.mean(axis=0), np.nan)
    gat_deficit = np.where(land_mask, gat_mean * dist_km, np.nan)

    # Shared color scale
    vmax_deficit = max(
        float(np.nanpercentile(cnn_deficit, 98)),
        float(np.nanpercentile(gat_deficit, 98)),
    )

    # High-Vulnerability Q4 cells
    q75 = float(np.nanpercentile(vuln_idx[land_mask], 75))
    q4_mask = land_mask & (vuln_idx >= q75)

    # Medic One stations (n=7, incl. Harborview HQ)
    MEDIC_STATION_IDS = {"SFD 17", "SFD 18", "SFD 26", "SFD 28", "SFD 31", "SFD 32"}
    stations_raw = gpd.read_file(os.path.join(DATA_DIR, "Seattle_Fire_Stations.geojson"))
    stations_raw = stations_raw[stations_raw["STNID"].isin(MEDIC_STATION_IDS)].copy()
    hv_row = gpd.GeoDataFrame(
        [{"STNID": "Harborview HQ", "geometry": Point(-122.3239, 47.6039)}],
        crs="EPSG:4326",
    )
    stations_gdf = pd.concat([stations_raw[["STNID", "geometry"]], hv_row], ignore_index=True).to_crs("EPSG:3857")

    west, south = to_mercator(min_lon, min_lat)
    east, north = to_mercator(max_lon, max_lat)
    lat_edges = np.linspace(south, north, nr_rows + 1)
    lon_edges = np.linspace(west, east, nr_cols + 1)
    split_y = lat_edges[nr_rows - (nr_rows // 2)]
    split_x = lon_edges[nr_cols // 2]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 8.6), dpi=300)
    plt.subplots_adjust(wspace=0.12, top=0.88, bottom=0.05)
    headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}

    panels = [
        (axes[0], cnn_deficit, "(a) CNN Service Deficit"),
        (axes[1], gat_deficit, "(b) Cold-Start GAT-GRU Service Deficit"),
    ]

    cmap_obj = plt.get_cmap("YlOrRd").copy()
    cmap_obj.set_bad(alpha=0.0)

    im = None
    for ax, data, title in panels:
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)

        try:
            cx.add_basemap(
                ax,
                crs="EPSG:3857",
                source=cx.providers.OpenStreetMap.Mapnik,
                headers=headers,
                alpha=0.85,
                zorder=1,
            )
        except Exception as exc:
            print(f"Warning: basemap fetch skipped ({exc})")

        im = ax.imshow(
            data,
            extent=[west, east, south, north],
            origin="upper",
            cmap=cmap_obj,
            vmin=0.0,
            vmax=vmax_deficit,
            alpha=0.58,
            interpolation="nearest",
            zorder=2,
        )

        for y in lat_edges:
            ax.axhline(y, color="#333333", linestyle=":", linewidth=0.5, alpha=0.55, zorder=3)
        for x in lon_edges:
            ax.axvline(x, color="#333333", linestyle=":", linewidth=0.5, alpha=0.55, zorder=3)
        ax.axhline(split_y, color="black", linestyle="--", linewidth=2.0, zorder=4)
        ax.axvline(split_x, color="black", linestyle="--", linewidth=2.0, zorder=4)

        for r in range(nr_rows):
            for c in range(nr_cols):
                if q4_mask[r, c]:
                    x0 = lon_edges[c]
                    y1 = lat_edges[nr_rows - r]
                    y0 = lat_edges[nr_rows - r - 1]
                    rect = mpatches.Rectangle(
                        (x0, y0),
                        lon_edges[c + 1] - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor="#0072B2",
                        linewidth=1.7,
                        linestyle="-",
                        zorder=5,
                    )
                    ax.add_patch(rect)

        ax.scatter(
            stations_gdf.geometry.x,
            stations_gdf.geometry.y,
            s=85,
            marker="^",
            facecolor="#00e5ff",
            edgecolor="black",
            linewidth=1.1,
            zorder=6,
        )

        q4_patch = mpatches.Patch(facecolor="none", edgecolor="#0072B2", linewidth=1.7, label="High-Vuln (Q4)")
        st_handle = plt.Line2D(
            [0], [0], marker="^", color="w", markerfacecolor="#00e5ff",
            markeredgecolor="black", markersize=9, label="Medic Station (n=7)"
        )
        ax.legend(handles=[st_handle, q4_patch], loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Predicted Service Deficit (calls × km)", fontsize=10, fontweight="bold")

    # fig.suptitle(
    #     "Seattle Shift-Level SSM Service Deficit: CNN vs. Cold-Start GAT-GRU",
    #     fontsize=14,
    #     fontweight="bold",
    #     y=0.95,
    # )

    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    print(f"Saved side-by-side comparison -> {OUT_FIG}")


if __name__ == "__main__":
    main()
