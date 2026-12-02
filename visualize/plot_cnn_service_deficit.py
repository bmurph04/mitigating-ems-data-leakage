"""Single-panel Seattle Shift-Level SSM Service Deficit Map using CNN predicted demand.

Matches the style of panel (c) in visualize/plot_ssm_service_deficit.py.
Outputs:
  - visualize/cnn_ssm_service_deficit_map.png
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
OUT_FIG = os.path.join(REPO_ROOT, "visualize", "cnn_ssm_service_deficit_map.png")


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

    with open(os.path.join(RESULTS_DIR, "X_test.p"), "rb") as f:
        X_test = pickle.load(f)
    if isinstance(X_test, list):
        X_test = [np.asarray(x, dtype=np.float32) for x in X_test]

    model = keras.models.load_model(os.path.join(RESULTS_DIR, "model.keras"), compile=False)
    y_pred = model.predict(X_test)

    mean_pred = np.where(land_mask, y_pred.mean(axis=0), np.nan)
    service_deficit = np.where(land_mask, mean_pred * dist_km, np.nan)

    # Identify Q4 High-Vulnerability cells
    q75 = float(np.nanpercentile(vuln_idx[land_mask], 75))
    q4_mask = land_mask & (vuln_idx >= q75)

    # Match fig2_ssm_service_deficit_map.png panel (c) color scale if available
    p3_path = os.path.join(RESULTS_DIR, "phase3_gat_gru_predictions.npz")
    if os.path.exists(p3_path):
        p3 = np.load(p3_path)
        gat_deficit = np.where(land_mask, p3["oof_pred_gat_gru"].mean(axis=0) * dist_km, np.nan)
        vmax_deficit = float(np.nanpercentile(gat_deficit, 98))
    else:
        vmax_deficit = float(np.nanpercentile(service_deficit, 98))

    # Project ALS / Medic One Stations (n=7, incl. Harborview HQ) and Grid Edges to Web Mercator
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

    fig, ax = plt.subplots(figsize=(7.2, 8.8), dpi=300)
    headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}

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

    cmap_obj = plt.get_cmap("YlOrRd").copy()
    cmap_obj.set_bad(alpha=0.0)

    im = ax.imshow(
        service_deficit,
        extent=[west, east, south, north],
        origin="upper",
        cmap=cmap_obj,
        vmin=0.0,
        vmax=vmax_deficit,
        alpha=0.58,
        interpolation="nearest",
        zorder=2,
    )

    # Grid lines + thick Spatial-CV quadrant dividers
    for y in lat_edges:
        ax.axhline(y, color="#333333", linestyle=":", linewidth=0.5, alpha=0.55, zorder=3)
    for x in lon_edges:
        ax.axvline(x, color="#333333", linestyle=":", linewidth=0.5, alpha=0.55, zorder=3)
    ax.axhline(split_y, color="black", linestyle="--", linewidth=2.0, zorder=4)
    ax.axvline(split_x, color="black", linestyle="--", linewidth=2.0, zorder=4)

    # Outline High-Vulnerability Q4 cells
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

    # Plot 7 Seattle ALS / Medic One Stations
    ax.scatter(
        stations_gdf.geometry.x,
        stations_gdf.geometry.y,
        s=85,
        marker="^",
        facecolor="#00e5ff",
        edgecolor="black",
        linewidth=1.1,
        zorder=6,
        label="Medic Station (n=7)",
    )
    q4_patch = mpatches.Patch(facecolor="none", edgecolor="#0072B2", linewidth=1.7, label="High-Vuln (Q4)")
    st_handle = plt.Line2D(
        [0], [0], marker="^", color="w", markerfacecolor="#00e5ff",
        markeredgecolor="black", markersize=9, label="Medic Station (n=7)"
    )
    ax.legend(handles=[st_handle, q4_patch], loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)

    ax.set_title("CNN Shift-Level Service Deficit\n(Predicted Calls × Nearest Medic Station km)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])

    cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Predicted Deficit (calls × km)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    print(f"Saved CNN Service Deficit map to: {OUT_FIG}")


if __name__ == "__main__":
    main()
