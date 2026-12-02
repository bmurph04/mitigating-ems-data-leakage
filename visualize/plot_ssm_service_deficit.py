"""Figure 2: Seattle Shift-Level SSM Service Deficit Map (Cold-Start GAT-GRU).

Reads directly from:
  - forecasting/Settings/settings_main.yaml
  - forecasting/Data/seattle_grid_spatial_context.npz
  - forecasting/Data/seattle_grid_spatial_context.csv
  - forecasting/Data/Seattle_Fire_Stations.geojson
  - forecasting/Results/phase3_gat_gru_predictions.npz

Outputs:
  - visualize/fig2_ssm_service_deficit_map.png
  - forecasting/Results/service_deficit_top_cells.csv
"""

import os
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import contextily as cx

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(REPO_ROOT, "forecasting", "Settings", "settings_main.yaml")
DATA_DIR = os.path.join(REPO_ROOT, "forecasting", "Data")
RESULTS_DIR = os.path.join(REPO_ROOT, "forecasting", "Results")
OUT_FIG = os.path.join(REPO_ROOT, "visualize", "fig2_ssm_service_deficit_map.png")
OUT_CSV = os.path.join(RESULTS_DIR, "service_deficit_top_cells.csv")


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
    ctx_df = pd.read_csv(os.path.join(DATA_DIR, "seattle_grid_spatial_context.csv"))
    p3 = np.load(os.path.join(RESULTS_DIR, "phase3_gat_gru_predictions.npz"))

    land_mask = ctx["land_mask"].astype(bool)
    dist_km = ctx["distance_to_nearest_station_km"].astype(np.float32)
    vuln_idx = ctx["vulnerability_index"].astype(np.float32)

    y_te = p3["y_te"]
    y_pred = p3["oof_pred_gat_gru"]

    mean_actual = np.where(land_mask, y_te.mean(axis=0), np.nan)
    mean_pred = np.where(land_mask, y_pred.mean(axis=0), np.nan)
    service_deficit = np.where(land_mask, mean_pred * dist_km, np.nan)
    actual_deficit = np.where(land_mask, mean_actual * dist_km, np.nan)

    # Identify Q4 High-Vulnerability cells
    q75 = float(np.nanpercentile(vuln_idx[land_mask], 75))
    q4_mask = land_mask & (vuln_idx >= q75)

    # Save ranked Service Deficit table
    ctx_df["mean_actual_calls_8h"] = y_te.mean(axis=0).ravel()
    ctx_df["coldstart_pred_calls_8h"] = y_pred.mean(axis=0).ravel()
    ctx_df["pred_service_deficit_call_km"] = (y_pred.mean(axis=0) * dist_km).ravel()
    ctx_df["actual_service_deficit_call_km"] = (y_te.mean(axis=0) * dist_km).ravel()
    ctx_df["is_high_vuln_q4"] = q4_mask.ravel()

    top_df = ctx_df[ctx_df["land_mask"]].sort_values("pred_service_deficit_call_km", ascending=False)
    top_df.to_csv(OUT_CSV, index=False)
    print("Top 8 Highest Cold-Start Shift Service Deficit Cells:")
    print(
        top_df[
            [
                "row",
                "col",
                "nearest_station_id",
                "distance_to_nearest_station_km",
                "mean_actual_calls_8h",
                "coldstart_pred_calls_8h",
                "pred_service_deficit_call_km",
                "is_high_vuln_q4",
            ]
        ]
        .head(8)
        .to_string(index=False)
    )

    # Project ALS / Medic One Stations (n=7, incl. Harborview HQ) and Grid Edges to Web Mercator
    from shapely.geometry import Point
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

    vmax_demand = max(
        float(np.nanpercentile(mean_actual, 98)),
        float(np.nanpercentile(mean_pred, 98)),
    )
    vmax_deficit = float(np.nanpercentile(service_deficit, 98))

    fig, axes = plt.subplots(1, 3, figsize=(19, 8.8), dpi=300)
    plt.subplots_adjust(wspace=0.14, top=0.88, bottom=0.06)

    headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (MIT 6.3932)"}
    panels = [
        {
            "ax": axes[0],
            "data": mean_actual,
            "title": "(a) Ground-Truth Demand\n(Mean Calls / 8h Shift)",
            "cmap": "plasma",
            "vmin": 0.0,
            "vmax": vmax_demand,
            "cbar_label": "Actual Calls / 8h Shift",
            "show_stations": False,
        },
        {
            "ax": axes[1],
            "data": mean_pred,
            "title": "(b) Cold-Start GAT-GRU Forecast\n(Zero Local 911 History)",
            "cmap": "plasma",
            "vmin": 0.0,
            "vmax": vmax_demand,
            "cbar_label": "Predicted Calls / 8h Shift",
            "show_stations": False,
        },
        {
            "ax": axes[2],
            "data": service_deficit,
            "title": "(c) Baseline Station-Anchored Service Deficit (Pre-SSM Staging Need)\n(ŷ × Distance to Nearest Medic Station)",
            "cmap": "YlOrRd",
            "vmin": 0.0,
            "vmax": vmax_deficit,
            "cbar_label": "Service Deficit (Call-km / 8h Shift)",
            "show_stations": True,
        },
    ]

    for p in panels:
        ax = p["ax"]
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

        cmap_obj = plt.get_cmap(p["cmap"]).copy()
        cmap_obj.set_bad(alpha=0.0)  # Transparent over water cells

        im = ax.imshow(
            p["data"],
            extent=[west, east, south, north],
            origin="upper",
            cmap=cmap_obj,
            vmin=p["vmin"],
            vmax=p["vmax"],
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

        if p["show_stations"]:
            # Outline High-Vulnerability Q4 cells in cyan dashed boxes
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

        ax.set_title(p["title"], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

        cbar = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cbar.set_label(p["cbar_label"], fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Operationalizing Cold-Start Forecasts for Shift-Level SSM Staging & Accessibility Deficit Mapping (Seattle)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    print(f"Saved Figure 2 -> {OUT_FIG}")


if __name__ == "__main__":
    main()
