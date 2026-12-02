"""Generate an animated GIF cycling through 6 realistic 11x6 Seattle 911 call grids
overlaid on the real Seattle street map (no cell text, no legend/colorbar).
"""

from pathlib import Path
import pickle
import yaml
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
import contextily as cx


def to_mercator(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 lon/lat to EPSG:3857 Web Mercator meters."""
    r_major = 6378137.0
    x = r_major * np.radians(lon)
    y = r_major * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return x, y


def make_scenarios(seed: int = 42) -> list[np.ndarray]:
    """Return 6 realistic 11x6 call-count grids for Seattle."""
    rng = np.random.default_rng(seed)
    rows, cols = 11, 6
    r_idx, c_idx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")

    def gaussian_blob(r0: float, c0: float, sr: float, sc: float, amp: float) -> np.ndarray:
        return amp * np.exp(-(((r_idx - r0) ** 2) / (2 * sr**2) + ((c_idx - c0) ** 2) / (2 * sc**2)))

    base_noise = lambda scale: rng.poisson(lam=scale, size=(rows, cols)).astype(float)

    # 1. Morning Rush (I-5 corridor + Downtown)
    s1 = (
        gaussian_blob(5.5, 2.5, 1.6, 1.1, 22)
        + gaussian_blob(3.0, 3.2, 1.5, 0.8, 12)
        + gaussian_blob(8.0, 3.2, 1.5, 0.9, 10)
        + base_noise(2.0)
    )

    # 2. Midday Downtown & First Hill Peak
    s2 = (
        gaussian_blob(5.5, 2.6, 1.3, 1.0, 28)
        + gaussian_blob(5.5, 3.6, 1.1, 0.9, 18)
        + gaussian_blob(7.0, 2.6, 1.0, 0.8, 14)
        + base_noise(2.5)
    )

    # 3. Evening Commute + Rainy Weather (broad corridor + bridges)
    s3 = (
        gaussian_blob(5.5, 2.8, 2.2, 1.3, 24)
        + gaussian_blob(1.5, 3.0, 1.2, 1.0, 11)
        + gaussian_blob(8.5, 3.8, 1.4, 1.1, 13)
        + gaussian_blob(7.5, 1.2, 1.1, 0.8, 9)
        + base_noise(3.0)
    )

    # 4. Weekend Nightlife (Belltown, Capitol Hill, U-District)
    s4 = (
        gaussian_blob(5.2, 2.4, 0.9, 0.8, 26)
        + gaussian_blob(5.4, 3.6, 0.9, 0.8, 24)
        + gaussian_blob(3.0, 3.5, 0.9, 0.8, 15)
        + base_noise(1.2)
    )

    # 5. Late-Night Quiet (low baseline, small First Hill/Downtown medical)
    s5 = (
        gaussian_blob(5.5, 3.0, 1.4, 1.0, 9)
        + gaussian_blob(8.2, 3.5, 1.2, 0.9, 4)
        + base_noise(0.8)
    )

    # 6. Major Stadium / Waterfront Event Surge
    s6 = (
        gaussian_blob(7.0, 2.5, 1.1, 0.9, 34)
        + gaussian_blob(5.6, 2.4, 1.1, 0.9, 24)
        + gaussian_blob(5.5, 3.5, 1.0, 0.8, 14)
        + base_noise(2.0)
    )

    return [np.rint(np.clip(g, 0, None)).astype(int) for g in (s1, s2, s3, s4, s5, s6)]


def create_gif(output_path: Path, fps: float = 0.8) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    settings_file = repo_root / "forecasting" / "Settings" / "settings_main.yaml"
    with open(settings_file, "r") as f:
        config = yaml.safe_load(f)

    min_lat = config["min_lat"]
    max_lat = config["max_lat"]
    min_lon = config["min_lon"]
    max_lon = config["max_lon"]
    nr_rows = config["nrRows"]
    nr_cols = config["nrCols"]

    west, south = to_mercator(min_lon, min_lat)
    east, north = to_mercator(max_lon, max_lat)

    lat_edges = np.linspace(south, north, nr_rows + 1)
    lon_edges = np.linspace(west, east, nr_cols + 1)

    scenarios = make_scenarios()
    vmax = max(int(g.max()) for g in scenarios)

    fig, ax = plt.subplots(figsize=(6, 9), dpi=120)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02)

    im = ax.imshow(
        scenarios[0],
        extent=[west, east, south, north],
        origin="upper",
        cmap="plasma",
        vmin=0,
        vmax=vmax,
        alpha=0.5,
        interpolation="nearest",
        zorder=2,
    )

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)

    # Real Seattle street map basemap (same as plot_map.py)
    headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (academic research)"}
    cx.add_basemap(
        ax,
        crs="EPSG:3857",
        source=cx.providers.OpenStreetMap.Mapnik,
        headers=headers,
        alpha=1.0,
        zorder=1,
    )

    # Draw 11x6 grid lines
    for y in lat_edges:
        ax.axhline(y, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)
    for x in lon_edges:
        ax.axvline(x, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)

    ax.set_title("911 call counts over 8h shifts", fontsize=13, fontweight="bold", pad=10)
    ax.set_axis_off()

    def update(frame_idx: int):
        im.set_data(scenarios[frame_idx])
        return [im]

    anim = FuncAnimation(fig, update, frames=len(scenarios), interval=int(1000 / fps), blit=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))

    # Also save a single 8-hour shift heatmap as a PNG
    im.set_data(scenarios[1])
    png_path = output_path.with_name("seattle_single_shift.png")
    fig.savefig(png_path, dpi=150)

    plt.close(fig)


def create_conv_gif(output_path: Path, grid: np.ndarray, fps: float = 10.0) -> None:
    """Animate a 3x3 spatial kernel sliding across the 11x6 Seattle grid."""
    repo_root = Path(__file__).resolve().parent.parent
    settings_file = repo_root / "forecasting" / "Settings" / "settings_main.yaml"
    with open(settings_file, "r") as f:
        config = yaml.safe_load(f)

    west, south = to_mercator(config["min_lon"], config["min_lat"])
    east, north = to_mercator(config["max_lon"], config["max_lat"])
    nr_rows, nr_cols = config["nrRows"], config["nrCols"]

    lat_edges = np.linspace(south, north, nr_rows + 1)
    lon_edges = np.linspace(west, east, nr_cols + 1)
    cell_w = (east - west) / nr_cols
    cell_h = (north - south) / nr_rows

    fig, ax = plt.subplots(figsize=(6, 9), dpi=120)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02)

    ax.imshow(
        grid,
        extent=[west, east, south, north],
        origin="upper",
        cmap="plasma",
        vmin=0,
        vmax=int(grid.max()),
        alpha=0.5,
        interpolation="nearest",
        zorder=2,
    )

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

    for y in lat_edges:
        ax.axhline(y, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)
    for x in lon_edges:
        ax.axvline(x, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)

    # 3x3 kernel window + center cell highlight
    kernel_box = Rectangle((west, south), cell_w * 3, cell_h * 3, fill=False, edgecolor="#00f5d4", linewidth=3.0, zorder=4)
    center_box = Rectangle((west, south), cell_w, cell_h, facecolor="#00f5d4", alpha=0.25, edgecolor="#ffffff", linewidth=1.5, zorder=4)
    ax.add_patch(kernel_box)
    ax.add_patch(center_box)

    ax.set_title("3×3×3 Conv3D Kernel Sliding Over 8h Shift", fontsize=13, fontweight="bold", pad=10)
    ax.set_axis_off()

    positions = [(r, c) for r in range(nr_rows) for c in range(nr_cols)]

    def update(frame_idx: int):
        r, c = positions[frame_idx]
        # Row 0 is at the top (north)
        r_min = max(0, r - 1)
        r_max = min(nr_rows - 1, r + 1)
        c_min = max(0, c - 1)
        c_max = min(nr_cols - 1, c + 1)

        x0 = west + c_min * cell_w
        y0 = north - (r_max + 1) * cell_h
        kernel_box.set_xy((x0, y0))
        kernel_box.set_width((c_max - c_min + 1) * cell_w)
        kernel_box.set_height((r_max - r_min + 1) * cell_h)

        cx0 = west + c * cell_w
        cy0 = north - (r + 1) * cell_h
        center_box.set_xy((cx0, cy0))
        return [kernel_box, center_box]

    anim = FuncAnimation(fig, update, frames=len(positions), interval=int(1000 / fps), blit=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def create_pred_png(output_path: Path) -> None:
    """Plot mean predicted 8h-shift demand from the trained CNN in the same style."""
    import keras

    repo_root = Path(__file__).resolve().parent.parent
    settings_file = repo_root / "forecasting" / "Settings" / "settings_main.yaml"
    with open(settings_file, "r") as f:
        config = yaml.safe_load(f)

    results_dir = repo_root / "forecasting" / "Results"
    with open(results_dir / "X_test.p", "rb") as f:
        X_test = pickle.load(f)
    if isinstance(X_test, list):
        X_test = [np.asarray(x, dtype=np.float32) for x in X_test]

    model = keras.models.load_model(results_dir / "model.keras", compile=False)
    y_pred = model.predict(X_test)
    mean_pred = np.mean(y_pred, axis=0)

    west, south = to_mercator(config["min_lon"], config["min_lat"])
    east, north = to_mercator(config["max_lon"], config["max_lat"])
    nr_rows, nr_cols = config["nrRows"], config["nrCols"]

    lat_edges = np.linspace(south, north, nr_rows + 1)
    lon_edges = np.linspace(west, east, nr_cols + 1)

    fig, ax = plt.subplots(figsize=(6, 9), dpi=150)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02)

    ax.imshow(
        mean_pred,
        extent=[west, east, south, north],
        origin="upper",
        cmap="plasma",
        vmin=0.0,
        vmax=float(np.percentile(mean_pred, 98)),
        alpha=0.5,
        interpolation="nearest",
        zorder=2,
    )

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

    for y in lat_edges:
        ax.axhline(y, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)
    for x in lon_edges:
        ax.axvline(x, color="black", linestyle="--", linewidth=0.6, alpha=0.6, zorder=3)

    ax.set_title("Predicted 911 Call Counts (Target 8h Shift)", fontsize=13, fontweight="bold", pad=10)
    ax.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "seattle_6_scenarios.gif"
    create_gif(out, fps=0.8)
    print(f"Saved GIF to {out}")

    conv_out = Path(__file__).resolve().parent / "seattle_conv3x3.gif"
    create_conv_gif(conv_out, make_scenarios()[1], fps=10.0)
    print(f"Saved Conv GIF to {conv_out}")

    pred_out = Path(__file__).resolve().parent / "seattle_predicted_demand.png"
    create_pred_png(pred_out)
    print(f"Saved Predicted Demand PNG to {pred_out}")
