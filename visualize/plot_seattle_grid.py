import yaml
import numpy as np
import matplotlib.pyplot as plt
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

# 2. Convert Lat/Lon to EPSG:3857 Web Mercator meters
def to_mercator(lon, lat):
    r_major = 6378137.0
    x = r_major * np.radians(lon)
    y = r_major * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y

west, south = to_mercator(min_lon, min_lat)
east, north = to_mercator(max_lon, max_lat)

lat_edges = np.linspace(south, north, nrRows + 1)
lon_edges = np.linspace(west, east, nrCols + 1)

# 3. Create clean single-panel Seattle grid figure (no labels)
fig, ax = plt.subplots(figsize=(6, 9), dpi=300)

ax.set_xlim(west, east)
ax.set_ylim(south, north)

headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}
cx.add_basemap(
    ax,
    crs="EPSG:3857",
    source=cx.providers.OpenStreetMap.Mapnik,
    headers=headers,
    alpha=1.0,
    zorder=1,
)

# Draw visible cell boundaries
for y in lat_edges:
    ax.axhline(y, color="black", linestyle="-", linewidth=1.0, alpha=0.85, zorder=2)
for x in lon_edges:
    ax.axvline(x, color="black", linestyle="-", linewidth=1.0, alpha=0.85, zorder=2)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout(pad=0)
out_file = "visualize/seattle_grid_map.png"
plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0)
print(f"Successfully generated Seattle grid map: {out_file}")
