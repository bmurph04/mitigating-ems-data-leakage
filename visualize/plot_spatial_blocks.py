import yaml
import numpy as np
import matplotlib.pyplot as plt
import contextily as cx

# 1. Load configuration coordinates and grid dimensions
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

# lat_edges corresponds to rows from South to North in Web Mercator
# Note: In row index terms, row 0 is North (top) and row nrRows-1 is South (bottom).
# Spatial block split in Data_Handler/spatial_cv.py uses row_mid = nrRows // 2, col_mid = nrCols // 2.
lat_edges = np.linspace(south, north, nrRows + 1)
lon_edges = np.linspace(west, east, nrCols + 1)

row_mid = nrRows // 2
col_mid = nrCols // 2

# Row 0 is at north (lat_edges[-1]), row nrRows is at south (lat_edges[0])
# So row_mid corresponds to index (nrRows - row_mid) in lat_edges from south
split_y = lat_edges[nrRows - row_mid]
split_x = lon_edges[col_mid]

# 3. Create figure and basemap
fig, ax = plt.subplots(figsize=(8, 10), dpi=300)

# Set spatial bounds to Seattle bounding box
ax.set_xlim(west, east)
ax.set_ylim(south, north)

# Add Seattle street map basemap
headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}
cx.add_basemap(
    ax,
    crs="EPSG:3857",
    source=cx.providers.OpenStreetMap.Mapnik,
    headers=headers,
    alpha=1.0,
    zorder=1,
)

# 4. Draw full grid in dashed lines for context
for y in lat_edges:
    ax.axhline(y, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, zorder=2)
for x in lon_edges:
    ax.axvline(x, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, zorder=2)

# 5. Draw thick black dividing lines for the 4 spatial blocks
ax.axhline(split_y, color="black", linestyle="-", linewidth=3.5, zorder=4)
ax.axvline(split_x, color="black", linestyle="-", linewidth=3.5, zorder=4)

# Outer bounding border in thick black lines
ax.axhline(south, color="black", linestyle="-", linewidth=3.5, zorder=4)
ax.axhline(north, color="black", linestyle="-", linewidth=3.5, zorder=4)
ax.axvline(west, color="black", linestyle="-", linewidth=3.5, zorder=4)
ax.axvline(east, color="black", linestyle="-", linewidth=3.5, zorder=4)

# 6. Annotate the 4 Spatial Blocks / Quadrants
block_labels = [
    {"label": "Block 0 (NW)", "x": (west + split_x) / 2, "y": (split_y + north) / 2},
    {"label": "Block 1 (NE)", "x": (split_x + east) / 2, "y": (split_y + north) / 2},
    {"label": "Block 2 (SW)", "x": (west + split_x) / 2, "y": (south + split_y) / 2},
    {"label": "Block 3 (SE)", "x": (split_x + east) / 2, "y": (south + split_y) / 2},
]

for b in block_labels:
    ax.text(
        b["x"],
        b["y"],
        b["label"],
        fontsize=13,
        fontweight="bold",
        color="black",
        ha="center",
        va="center",
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", linewidth=1.5, alpha=0.85),
    )

ax.set_title("Seattle Spatial Block Cross-Validation Split (4 Blocks)", fontsize=13, fontweight="bold", pad=12)
ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()
out_file = "visualize/seattle_spatial_blocks.png"
plt.savefig(out_file, dpi=300, bbox_inches="tight")
print(f"Successfully generated spatial block map: {out_file}")
plt.show()
