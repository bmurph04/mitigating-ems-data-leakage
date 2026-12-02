"""Fetch and spatially join public neighborhood context onto Seattle's 11x6 grid.

Datasets:
1. CDC PLACES Census Tract Data (yjkw-uj5s, King County FIPS 53033)
2. US Census TIGERweb King County Tract Polygons (EPSG:4326)
3. Seattle Fire Stations (City of Seattle ArcGIS FeatureServer, 36 stations)

Grid convention matches HeatmapCube in heatmap_handler.py:
    - Row 0 is North (max_lat), Row nrRows-1 is South (min_lat).
    - Col 0 is West (min_lon), Col nrCols-1 is East (max_lon).
"""

import argparse
import os
import json
import yaml
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon

CDC_PLACES_URL = "https://data.cdc.gov/resource/yjkw-uj5s.json"
TIGERWEB_TRACTS_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/0/query"
)
FIRE_STATIONS_QUERY_URL = (
    "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Fire_Stations/FeatureServer/0/query"
)
CDC_SVI_2022_URL = (
    "https://services3.arcgis.com/ZvidGQkLaDJxRSJ2/arcgis/rest/services/"
    "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/FeatureServer/2/query"
)

CDC_FEATURES = [
    "access2_crudeprev",     # % lacking health insurance (18-64)
    "diabetes_crudeprev",    # % diagnosed diabetes
    "chd_crudeprev",         # % coronary heart disease
    "copd_crudeprev",        # % COPD
    "mhlth_crudeprev",       # % frequent mental distress
    "disability_crudeprev",  # % any disability
    "ghlth_crudeprev",       # % fair or poor self-rated health
    "csmoking_crudeprev",    # % current smoking
    "mobility_crudeprev_",   # % serious difficulty walking or climbing stairs
]

UTM_SEATTLE = "EPSG:32610"  # UTM Zone 10N (meters)


def fetch_public_spatial_data(data_dir: str, force: bool = False) -> None:
    """Downloads and caches CDC PLACES, King County tracts, and Seattle Fire Stations."""
    os.makedirs(data_dir, exist_ok=True)
    headers = {"User-Agent": "EMS-Forecasting-Research/1.0 (MIT 6.3932)"}

    cdc_path = os.path.join(data_dir, "cdc_places_king_county.csv")
    tracts_path = os.path.join(data_dir, "king_county_tracts.geojson")
    stations_path = os.path.join(data_dir, "Seattle_Fire_Stations.geojson")
    svi_path = os.path.join(data_dir, "cdc_svi_2022_king_county.csv")

    cdc_needs_fetch = force or not os.path.exists(cdc_path)
    if not cdc_needs_fetch:
        existing_cols = set(pd.read_csv(cdc_path, nrows=1).columns)
        if not set(CDC_FEATURES).issubset(existing_cols):
            cdc_needs_fetch = True

    if cdc_needs_fetch:
        print("Fetching CDC PLACES (yjkw-uj5s) for King County (53033)...")
        resp = requests.get(
            CDC_PLACES_URL,
            params={"countyfips": "53033", "$limit": 2000},
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        cdc_df = pd.DataFrame(resp.json())
        keep_cols = ["tractfips", "totalpopulation", "totalpop18plus"] + CDC_FEATURES
        cdc_df = cdc_df[[c for c in keep_cols if c in cdc_df.columns]].copy()
        cdc_df.to_csv(cdc_path, index=False)
        print(f"  Saved {len(cdc_df)} tracts -> {cdc_path}")

    if force or not os.path.exists(tracts_path):
        print("Fetching King County Census Tract polygons (TIGERweb)...")
        resp = requests.get(
            TIGERWEB_TRACTS_URL,
            params={
                "where": "STATE='53' AND COUNTY='033'",
                "outFields": "GEOID,AREALAND,AREAWATER",
                "f": "geojson",
            },
            headers=headers,
            timeout=60,
        )
        resp.raise_for_status()
        with open(tracts_path, "w") as f:
            f.write(resp.text)
        print(f"  Saved tract polygons -> {tracts_path}")

    if force or not os.path.exists(stations_path):
        print("Fetching Seattle Fire Stations (36 stations)...")
        resp = requests.get(
            FIRE_STATIONS_QUERY_URL,
            params={"where": "1=1", "outFields": "*", "f": "geojson"},
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        with open(stations_path, "w") as f:
            f.write(resp.text)
        gj = resp.json()
        print(f"  Saved {len(gj.get('features', []))} fire stations -> {stations_path}")

    if force or not os.path.exists(svi_path):
        print("Fetching CDC/ATSDR SVI 2022 for King County (53033)...")
        resp = requests.get(
            CDC_SVI_2022_URL,
            params={
                "where": "STCNTY='53033'",
                "outFields": "FIPS,RPL_THEME1,RPL_THEMES,EP_POV150,EP_UNEMP,EP_HBURD,EP_NOHSDP,EP_UNINSUR",
                "returnGeometry": "false",
                "f": "json",
            },
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        feats = resp.json().get("features", [])
        svi_df = pd.DataFrame([f["attributes"] for f in feats])
        svi_df.to_csv(svi_path, index=False)
        print(f"  Saved {len(svi_df)} SVI 2022 tracts -> {svi_path}")


def build_grid_gdf(
    min_lat: float, max_lat: float, min_lon: float, max_lon: float, nr_rows: int, nr_cols: int
) -> gpd.GeoDataFrame:
    """Builds the (nr_rows x nr_cols) grid GeoDataFrame with Row 0 = North."""
    # Reverse lat_intervals so row 0 corresponds to highest latitude (North),
    # matching HeatmapCube.__get_counts (int_lat = int_lat[::-1]).
    lat_intervals = pd.interval_range(start=min_lat, end=max_lat, periods=nr_rows)[::-1]
    lon_intervals = pd.interval_range(start=min_lon, end=max_lon, periods=nr_cols)

    records = []
    for r, lat_iv in enumerate(lat_intervals):
        for c, lon_iv in enumerate(lon_intervals):
            poly = Polygon(
                [
                    (lon_iv.left, lat_iv.left),
                    (lon_iv.left, lat_iv.right),
                    (lon_iv.right, lat_iv.right),
                    (lon_iv.right, lat_iv.left),
                ]
            )
            records.append(
                {
                    "row": r,
                    "col": c,
                    "center_lat": 0.5 * (lat_iv.left + lat_iv.right),
                    "center_lon": 0.5 * (lon_iv.left + lon_iv.right),
                    "geometry": poly,
                }
            )
    return gpd.GeoDataFrame(records, crs="EPSG:4326")


def build_spatial_context(
    settings_path: str = "forecasting/Settings/settings_main.yaml",
    data_dir: str = "forecasting/Data",
    fetch: bool = False,
) -> pd.DataFrame:
    """Spatially joins CDC PLACES, Seattle Neighborhood land mask, and Fire Stations onto the grid."""
    if fetch:
        fetch_public_spatial_data(data_dir, force=False)

    with open(settings_path, "r") as f:
        cfg = yaml.safe_load(f)

    nr_rows = int(cfg["nrRows"])
    nr_cols = int(cfg["nrCols"])
    grid_gdf = build_grid_gdf(
        cfg["min_lat"], cfg["max_lat"], cfg["min_lon"], cfg["max_lon"], nr_rows, nr_cols
    )
    grid_utm = grid_gdf.to_crs(UTM_SEATTLE)
    grid_utm["cell_area_m2"] = grid_utm.geometry.area

    # 1. Seattle land fraction from Seattle_Neighborhoods.geojson
    hoods_path = os.path.join(data_dir, "Seattle_Neighborhoods.geojson")
    hoods_utm = gpd.read_file(hoods_path).to_crs(UTM_SEATTLE)
    seattle_union = hoods_utm.geometry.union_all()
    grid_utm["seattle_land_frac"] = (
        grid_utm.geometry.intersection(seattle_union).area / grid_utm["cell_area_m2"]
    )

    # 2. Load CDC PLACES + CDC/ATSDR SVI 2022 + Tract Polygons and join by GEOID == tractfips/FIPS
    cdc_df = pd.read_csv(os.path.join(data_dir, "cdc_places_king_county.csv"), dtype={"tractfips": str})
    for col in ["totalpopulation", "totalpop18plus"] + CDC_FEATURES:
        if col in cdc_df.columns:
            cdc_df[col] = pd.to_numeric(cdc_df[col], errors="coerce")

    svi_df = pd.read_csv(os.path.join(data_dir, "cdc_svi_2022_king_county.csv"), dtype={"FIPS": str})
    svi_cols = ["RPL_THEME1", "RPL_THEMES"]
    for col in svi_cols:
        svi_df[col] = pd.to_numeric(svi_df[col], errors="coerce").replace(-999.0, np.nan)

    tracts_gdf = gpd.read_file(os.path.join(data_dir, "king_county_tracts.geojson"))
    tracts_gdf["GEOID"] = tracts_gdf["GEOID"].astype(str)
    tracts_utm = (
        tracts_gdf.merge(cdc_df, left_on="GEOID", right_on="tractfips", how="inner")
        .merge(svi_df[["FIPS"] + svi_cols], left_on="GEOID", right_on="FIPS", how="left")
        .to_crs(UTM_SEATTLE)
    )
    tracts_utm["tract_area_m2"] = tracts_utm.geometry.area
    tracts_utm = tracts_utm[tracts_utm["tract_area_m2"] > 0].copy()

    # Area-weighted intersection -> population-weighted prevalence & SVI per cell
    inter = gpd.overlay(
        grid_utm[["row", "col", "geometry"]],
        tracts_utm[["GEOID", "tract_area_m2", "totalpopulation"] + CDC_FEATURES + svi_cols + ["geometry"]],
        how="intersection",
    )
    inter["area_share"] = (inter.geometry.area / inter["tract_area_m2"]).clip(0.0, 1.0)
    inter["pop_weight"] = inter["area_share"] * inter["totalpopulation"].fillna(0.0)

    agg_rows = []
    for (r, c), grp in inter.groupby(["row", "col"]):
        pop_sum = float(grp["pop_weight"].sum())
        row_dict = {"row": r, "col": c, "cell_population": pop_sum}
        for feat in CDC_FEATURES + svi_cols:
            valid = grp[feat].notna() & (grp["pop_weight"] > 0)
            if valid.any():
                w = grp.loc[valid, "pop_weight"]
                row_dict[feat] = float((grp.loc[valid, feat] * w).sum() / w.sum())
            else:
                row_dict[feat] = np.nan
        agg_rows.append(row_dict)

    cdc_grid_df = pd.DataFrame(agg_rows)
    out_df = grid_utm.drop(columns=["geometry", "cell_area_m2"]).merge(
        cdc_grid_df, on=["row", "col"], how="left"
    )
    out_df["cell_population"] = out_df["cell_population"].fillna(0.0)

    # Land mask: at least 5% Seattle land intersection AND positive estimated population
    out_df["land_mask"] = (out_df["seattle_land_frac"] >= 0.05) & (out_df["cell_population"] > 0)

    # 3. Distance from each cell centroid to nearest ALS / Medic One Station (km)
    MEDIC_STATION_IDS = {"SFD 17", "SFD 18", "SFD 26", "SFD 28", "SFD 31", "SFD 32"}
    stations_gdf = gpd.read_file(os.path.join(data_dir, "Seattle_Fire_Stations.geojson"))
    stations_gdf = stations_gdf[stations_gdf["STNID"].isin(MEDIC_STATION_IDS)].copy()
    # Add Harborview Medic One HQ (325 9th Ave: Medic 1, 10, 44)
    from shapely.geometry import Point
    hv_row = gpd.GeoDataFrame(
        [{"STNID": "Harborview HQ", "ADDRESS": "325 9TH AVE", "geometry": Point(-122.3239, 47.6039)}],
        crs="EPSG:4326",
    )
    stations_utm = pd.concat([stations_gdf[["STNID", "ADDRESS", "geometry"]], hv_row], ignore_index=True).to_crs(UTM_SEATTLE)
    centroids_utm = grid_utm.copy()
    centroids_utm["geometry"] = grid_utm.geometry.centroid

    station_geoms = list(stations_utm.geometry)
    station_ids = list(stations_utm.get("STNID", stations_utm.index.astype(str)))

    dists_km = []
    nearest_ids = []
    for pt in centroids_utm.geometry:
        d_m = [pt.distance(sg) for sg in station_geoms]
        min_idx = int(np.argmin(d_m))
        dists_km.append(float(d_m[min_idx] / 1000.0))
        nearest_ids.append(str(station_ids[min_idx]))

    out_df["distance_to_nearest_station_km"] = dists_km
    out_df["nearest_station_id"] = nearest_ids

    # Direct CDC/ATSDR SVI 2022 Socioeconomic Status (RPL_THEME1) as vulnerability_index
    land = out_df["land_mask"]
    out_df["vulnerability_index"] = out_df["RPL_THEME1"]
    out_df["svi_rpl_themes"] = out_df["RPL_THEMES"]
    out_df.loc[~land, ["vulnerability_index", "svi_rpl_themes"]] = np.nan

    # Save CSV + NPZ tensors shaped (nr_rows, nr_cols)
    csv_out = os.path.join(data_dir, "seattle_grid_spatial_context.csv")
    npz_out = os.path.join(data_dir, "seattle_grid_spatial_context.npz")
    out_df.sort_values(["row", "col"]).to_csv(csv_out, index=False)

    tensor_cols = [
        "cell_population",
        "seattle_land_frac",
        "land_mask",
        "distance_to_nearest_station_km",
        "vulnerability_index",
        "svi_rpl_themes",
    ] + CDC_FEATURES
    tensors = {}
    sorted_df = out_df.sort_values(["row", "col"])
    for col in tensor_cols:
        dtype = bool if col == "land_mask" else np.float32
        tensors[col] = sorted_df[col].to_numpy(dtype=dtype).reshape(nr_rows, nr_cols)

    np.savez(npz_out, feature_names=np.array(CDC_FEATURES), **tensors)
    print(f"Saved spatial context CSV -> {csv_out}")
    print(f"Saved spatial context NPZ -> {npz_out}")
    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build 11x6 Seattle spatial context from CDC PLACES & Fire Stations.")
    parser.add_argument("--fetch", action="store_true", help="Download raw public datasets before joining.")
    args = parser.parse_args()
    df = build_spatial_context(fetch=args.fetch)
    print(
        f"Land cells: {int(df['land_mask'].sum())}/{len(df)} | "
        f"Pop range (land): {df.loc[df['land_mask'], 'cell_population'].min():.0f} - {df.loc[df['land_mask'], 'cell_population'].max():.0f} | "
        f"Station dist range (land): {df.loc[df['land_mask'], 'distance_to_nearest_station_km'].min():.2f} - {df.loc[df['land_mask'], 'distance_to_nearest_station_km'].max():.2f} km"
    )
