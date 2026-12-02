import os
import pickle
import yaml
import numpy as np
import matplotlib.pyplot as plt
import keras
import contextily as cx

# 1. Load configuration coordinates
settings_file = "forecasting/Settings/settings_main.yaml"
with open(settings_file, "r") as f:
    config = yaml.safe_load(f)

min_lat = config["min_lat"]
max_lat = config["max_lat"]
min_lon = config["min_lon"]
max_lon = config["max_lon"]
nrRows = config["nrRows"]
nrCols = config["nrCols"]

# 2. Load ground-truth test data and trained model
results_dir = "forecasting/Results"
with open(os.path.join(results_dir, "y_test.p"), "rb") as f:
    y_test = pickle.load(f)  # shape: (N_samples, 11, 6)

with open(os.path.join(results_dir, "X_test.p"), "rb") as f:
    X_test = pickle.load(f)

# Ensure float32 inputs for Keras
if isinstance(X_test, list):
    X_test = [np.asarray(x, dtype=np.float32) for x in X_test]
y_test = np.asarray(y_test, dtype=np.float32)

model = keras.models.load_model(os.path.join(results_dir, "model.keras"), compile=False)
y_pred = model.predict(X_test)

# 3. Compute 3 metrics across test intervals: (11, 6) grids
mean_actual = np.mean(y_test, axis=0)
mean_pred = np.mean(y_pred, axis=0)
mean_residual = np.mean(y_test - y_pred, axis=0)  # Positive: underpredicted, Negative: overpredicted

# 4. Convert Lat/Lon to EPSG:3857 Web Mercator meters
def to_mercator(lon, lat):
    r_major = 6378137.0
    x = r_major * np.radians(lon)
    y = r_major * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y

west, south = to_mercator(min_lon, min_lat)
east, north = to_mercator(max_lon, max_lat)

lat_edges = np.linspace(south, north, nrRows + 1)
lon_edges = np.linspace(west, east, nrCols + 1)

# 5. Shared color normalization for Actual vs Predicted
vmax_demand = max(float(np.percentile(mean_actual, 98)), float(np.percentile(mean_pred, 98)))
vmin_demand = 0.0

# Symmetric limits for Residuals (centered at 0)
max_res = float(np.percentile(np.abs(mean_residual), 98))
if max_res == 0:
    max_res = 0.1

# 6. Create 3-Panel Side-by-Side Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 9), dpi=300)
plt.subplots_adjust(wspace=0.15)

headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}

panels = [
    {
        "ax": axes[0],
        "data": mean_actual,
        "title": "(a) Mean Actual Demand",
        "cmap": "plasma",  # Stark, vibrant contrast: dark purple -> orange -> bright yellow
        "vmin": vmin_demand,
        "vmax": vmax_demand,
        "cbar_label": "Actual Calls / 8h Shift",
    },
    {
        "ax": axes[1],
        "data": mean_pred,
        "title": "(b) Mean Predicted Demand",
        "cmap": "plasma",  # Same colormap and scale for direct comparison
        "vmin": vmin_demand,
        "vmax": vmax_demand,
        "cbar_label": "Predicted Calls / 8h Shift",
    },
    {
        "ax": axes[2],
        "data": mean_residual,
        "title": "(c) Mean Residual (Actual - Pred)",
        "cmap": "coolwarm",  # Blue = Overpredicted, White = Accurate, Red = Underpredicted
        "vmin": -max_res,
        "vmax": max_res,
        "cbar_label": "Bias: Calls / 8h Shift",
    },
]

for p in panels:
    ax = p["ax"]
    
    # Plot heatmap layer
    im = ax.imshow(
        p["data"],
        extent=[west, east, south, north],
        origin="upper",   # Row 0 is North in Seattle HeatmapCube
        cmap=p["cmap"],
        vmin=p["vmin"],
        vmax=p["vmax"],
        alpha=0.2,       # Transparency allowing street map to show through
        interpolation="nearest",
        zorder=2,
    )
    
    # Set spatial bounds to Seattle
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    
    # Add Seattle street map basemap
    cx.add_basemap(
        ax,
        crs="EPSG:3857",
        source=cx.providers.OpenStreetMap.Mapnik,
        headers=headers,
        alpha=1.0,
        zorder=1,
    )
    
    # Add grid boundaries
    for y in lat_edges:
        ax.axhline(y, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)
    for x in lon_edges:
        ax.axvline(x, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)
        
    ax.set_title(p["title"], fontsize=12, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add individual colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.03)
    cbar.set_label(p["cbar_label"], fontsize=9.5, fontweight="bold")

plt.tight_layout()
out_file = "visualize/seattle_3panel_demand_map.png"
plt.savefig(out_file, dpi=300)
print(f"Successfully generated 3-panel map: {out_file}")
plt.show()
