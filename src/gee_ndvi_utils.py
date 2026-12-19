"""
gee_ndvi_utils.py
-----------------
Sentinel-2 NDVI via Google Earth Engine — production version.
Auth method matches confirmed-working test script exactly.

Streamlit secrets.toml format:
    [gee]
    project = "cover-crop-erosion"

    [gee.service_account]
    type = "service_account"
    project_id = "cover-crop-erosion"
    private_key_id = "..."
    private_key = "-----BEGIN RSA PRIVATE KEY-----\\n...\\n-----END RSA PRIVATE KEY-----\\n"
    client_email = "...@cover-crop-erosion.iam.gserviceaccount.com"
    client_id = "..."
    auth_uri = "https://accounts.google.com/o/oauth2/auth"
    token_uri = "https://oauth2.googleapis.com/token"
"""

import json
import logging
import time
import urllib.request
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import numpy as np
import geopandas as gpd

from src.cdl_utils import boundary_to_ee_geometry
from src.field_messages import COVER_NDVI, flight_days_label
from src.qc_utils import VALID_NDVI_FLOOR, qc_signals

_log = logging.getLogger(__name__)

# GEE imports with graceful fallback
_GEE_IMPORT_ERROR = None
GEE_AVAILABLE = False
try:
    import ee
    from google.oauth2 import service_account
    GEE_AVAILABLE = True
except Exception as _e:
    _GEE_IMPORT_ERROR = str(_e)

S2_COLLECTION  = "COPERNICUS/S2_SR_HARMONIZED"
GEE_SCOPE      = "https://www.googleapis.com/auth/earthengine"
MAX_CLOUD_PCT  = 80
FIELD_CLOUD_MAX = 0.30
TARGET_SCALE_M = 10


# ---------------------------------------------------------------------------
# Authentication — matches working test script exactly
# ---------------------------------------------------------------------------

def init_gee_from_streamlit_secrets() -> None:
    """Initialize GEE using service account from Streamlit secrets."""
    if not GEE_AVAILABLE:
        raise RuntimeError(
            f"GEE packages not installed: {_GEE_IMPORT_ERROR}. "
            "Add earthengine-api and google-auth to requirements.txt"
        )

    import streamlit as st

    try:
        project      = st.secrets["gee"]["project"]
        sa_info_raw  = dict(st.secrets["gee"]["service_account"])
    except KeyError as exc:
        raise RuntimeError(
            f"GEE credentials missing from Streamlit secrets: {exc}. "
            "Add [gee] project and [gee.service_account] to secrets.toml"
        ) from exc

    # Convert AttrDict to plain dict with all required fields
    sa_info = {
        "type":                        sa_info_raw.get("type", "service_account"),
        "project_id":                  sa_info_raw.get("project_id", project),
        "private_key_id":              sa_info_raw.get("private_key_id", ""),
        "private_key":                 sa_info_raw.get("private_key", "").replace("\\n", "\n"),
        "client_email":                sa_info_raw.get("client_email", ""),
        "client_id":                   sa_info_raw.get("client_id", ""),
        "auth_uri":                    sa_info_raw.get("auth_uri", "https://accounts.google.com/o/oauth2/auth"),
        "token_uri":                   sa_info_raw.get("token_uri", "https://oauth2.googleapis.com/token"),
        "auth_provider_x509_cert_url": sa_info_raw.get("auth_provider_x509_cert_url", ""),
        "client_x509_cert_url":        sa_info_raw.get("client_x509_cert_url", ""),
    }

    # Use same auth method as confirmed-working test script
    credentials = service_account.Credentials.from_service_account_info(
        sa_info,
        scopes=[GEE_SCOPE],
    )
    ee.Initialize(credentials=credentials, project=project)


def init_gee_local(key_file: str, project: str) -> None:
    """Initialize GEE from local JSON key file (for testing)."""
    if not GEE_AVAILABLE:
        raise RuntimeError("GEE packages not installed.")
    with open(key_file, "r") as f:
        credentials_dict = json.load(f)
    credentials = service_account.Credentials.from_service_account_info(
        credentials_dict,
        scopes=[GEE_SCOPE],
    )
    ee.Initialize(credentials=credentials, project=project)


# ---------------------------------------------------------------------------
# NDVI computation helpers — matches working test script
# ---------------------------------------------------------------------------

def _add_ndvi(image: "ee.Image") -> "ee.Image":
    """Add NDVI band using normalizedDifference (same as test script)."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return image.addBands(ndvi)


def _field_cloud_fraction(image: "ee.Image", aoi: "ee.Geometry") -> "ee.Image":
    """Tag each image with the fraction of cloud/shadow pixels within the field AOI."""
    scl = image.select("SCL")
    cloud_shadow_mask = (
        scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    )
    cloud_fraction = cloud_shadow_mask.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi,
        scale=20,
        maxPixels=1e6,
    ).get("SCL")
    return image.set("field_cloud_fraction", cloud_fraction)


def _get_collection(
    aoi: "ee.Geometry",
    date_from: datetime,
    date_to: datetime,
    max_cloud_pct: int,
    field_scl_filter: bool = False,
) -> "ee.ImageCollection":
    """Build filtered Sentinel-2 collection with NDVI band.

    field_scl_filter drops scenes with >= 30% cloud/shadow over the field
    (SCL has to be read before the bands are reduced to NDVI).
    """
    collection = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(aoi)
        .filterDate(
            date_from.strftime("%Y-%m-%d"),
            date_to.strftime("%Y-%m-%d"),
        )
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
    )
    if field_scl_filter:
        collection = (
            collection
            .map(lambda img: _field_cloud_fraction(img, aoi))
            .filter(ee.Filter.lt("field_cloud_fraction", FIELD_CLOUD_MAX))
        )
    return collection.map(_add_ndvi).select("NDVI")


# ---------------------------------------------------------------------------
# Main NDVI fetch
# ---------------------------------------------------------------------------

def fetch_ndvi_for_field(
    boundary_gdf: gpd.GeoDataFrame,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    scale_m: int = TARGET_SCALE_M,
    max_cloud_pct: int = MAX_CLOUD_PCT,
) -> Tuple[np.ndarray, Any, Dict[str, Any], Dict[str, Any]]:
    """
    Pull Sentinel-2 NDVI for a field boundary via GEE.

    Returns
    -------
    (ndvi_array, affine_transform, profile_dict, scene_meta)
    ndvi_array: float32, NaN where no data, values in [-1, 1]
    scene_meta: {"count": int, "earliest_date": datetime|None,
                 "latest_date": datetime|None, "flight_dates": [date, ...]}
    """
    if not GEE_AVAILABLE:
        raise RuntimeError(f"GEE not available: {_GEE_IMPORT_ERROR}")

    # Default to current year Jan 1 → today for Iowa spring coverage
    now = datetime.now()
    if date_from is None:
        date_from = datetime(now.year, 1, 1)
    if date_to is None:
        date_to = now

    # Convert boundary to WGS84
    boundary_ll = boundary_gdf.to_crs("EPSG:4326")
    bounds = boundary_ll.total_bounds  # [minx, miny, maxx, maxy]

    # Use Rectangle geometry (simpler, more reliable than Polygon extraction)
    aoi = ee.Geometry.Rectangle([
        bounds[0], bounds[1], bounds[2], bounds[3]
    ])

    # Try with requested cloud threshold, widen if no scenes found
    for cloud_pct in [max_cloud_pct, 80, 100]:
        collection = _get_collection(aoi, date_from, date_to, cloud_pct)
        count = collection.size().getInfo()
        if count > 0:
            break

    if count == 0:
        raise RuntimeError(
            f"No Sentinel-2 scenes found for this field "
            f"between {date_from.strftime('%Y-%m-%d')} "
            f"and {date_to.strftime('%Y-%m-%d')}. "
            f"Try a wider date range."
        )

    # Field-level SCL cloud/shadow filter — more accurate than scene-level for small Iowa fields
    # Re-select all bands before SCL tagging, then restore NDVI-only after filtering
    collection_with_scl = _get_collection(
        aoi, date_from, date_to, cloud_pct, field_scl_filter=True
    )
    field_count = collection_with_scl.size().getInfo()
    if field_count == 0:
        raise RuntimeError(
            "No scenes passed field-level cloud filter for this date range. "
            "Iowa cloud cover is blocking all scenes. "
            "Widen date range to capture more scenes."
        )
    collection = collection_with_scl
    count = field_count

    # Extract actual scene acquisition dates from the collection
    scene_meta: Dict[str, Any] = {"count": count, "earliest_date": None,
                                  "latest_date": None, "flight_dates": []}
    try:
        timestamps_ms = (
            collection
            .sort("system:time_start")
            .aggregate_array("system:time_start")
            .getInfo()
        )
        if timestamps_ms:
            scene_meta["earliest_date"] = datetime.utcfromtimestamp(timestamps_ms[0]  / 1000)
            scene_meta["latest_date"]   = datetime.utcfromtimestamp(timestamps_ms[-1] / 1000)
            # Several tiles from one satellite pass share a date
            scene_meta["flight_dates"] = sorted({
                datetime.utcfromtimestamp(t / 1000).date() for t in timestamps_ms
            })
    except Exception:
        pass  # scene dates are informational — don't block the fetch

    # Median composite — robust for Iowa partly-cloudy spring conditions
    ndvi_image = collection.median().clip(aoi)

    # Download as GeoTIFF via getDownloadURL
    url = ndvi_image.getDownloadURL({
        "bands":  ["NDVI"],
        "region": aoi,
        "scale":  scale_m,
        "format": "GEO_TIFF",
        "crs":    "EPSG:4326",
    })

    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            tiff_bytes = response.read()
    except Exception as exc:
        raise RuntimeError(f"GEE download failed: {exc}") from exc

    # Parse GeoTIFF
    import rasterio
    from rasterio.io import MemoryFile

    with MemoryFile(tiff_bytes) as memfile:
        with memfile.open() as dataset:
            ndvi_raw  = dataset.read(1).astype(np.float32)
            transform = dataset.transform
            profile   = dataset.profile.copy()

    # Mask invalid values
    ndvi_raw[ndvi_raw < -1.0] = np.nan
    ndvi_raw[ndvi_raw >  1.0] = np.nan

    profile.update({
        "dtype":  "float32",
        "nodata": float("nan"),
        "crs":    "EPSG:4326",
    })

    valid = ndvi_raw[~np.isnan(ndvi_raw)]
    if valid.size == 0:
        raise RuntimeError(
            "GEE returned all-NaN NDVI. "
            "Field boundary may be outside Sentinel-2 coverage "
            "or all scenes are fully clouded."
        )

    return ndvi_raw, transform, profile, scene_meta


# ---------------------------------------------------------------------------
# Streamlit wrapper
# ---------------------------------------------------------------------------

def fetch_ndvi_streamlit(
    boundary_gdf: gpd.GeoDataFrame,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> Tuple[np.ndarray, Any, Dict[str, Any], str, Dict[str, Any], Optional[str]]:
    """
    GEE NDVI fetch for Streamlit. Initializes auth from secrets.
    Returns (array, transform, profile, status_message, scene_meta, warning_message|None).
    scene_meta: see fetch_ndvi_for_field. The message's NDVI figures cover only
    pixels inside the boundary; the returned array is still the full rectangle.
    """
    init_gee_from_streamlit_secrets()

    ndvi, transform, profile, scene_meta = fetch_ndvi_for_field(
        boundary_gdf=boundary_gdf,
        date_from=date_from,
        date_to=date_to,
    )

    # Signal 1 (valid pixel fraction, three-tier) via the shared QC helper so
    # this top box, the 45Z report, and the CCA/producer PDFs stay identical.
    # Denominator is non-NaN field pixels (qc_utils), matching the other surfaces.
    from rasterio.features import geometry_mask
    outside = geometry_mask(
        [g.__geo_interface__ for g in boundary_gdf.to_crs(profile["crs"]).geometry],
        transform=transform, invert=False, out_shape=ndvi.shape,
    )
    field_ndvi = np.where(outside, np.nan, ndvi)
    _qc        = qc_signals(field_ndvi)
    mean_ndvi  = float(np.nanmean(field_ndvi))

    flight_dates = scene_meta["flight_dates"]
    flights = flight_days_label(flight_dates) if flight_dates else "flight days unavailable"

    message = (
        f"✅ Sentinel-2 NDVI via Google Earth Engine | "
        f"{flights} | "
        f"{_qc['valid_text']} | "
        f"Mean NDVI: {mean_ndvi:.3f}"
    )

    # Signals 2 (single-scene) and 3 (saturation) are surfaced uniformly by the
    # caller (app.py) for all NDVI input modes, so no warning is returned here.
    warning = None

    return ndvi, transform, profile, message, scene_meta, warning


# ---------------------------------------------------------------------------
# Year-over-year early-season NDVI
# ---------------------------------------------------------------------------

# Default YoY window as (month, day). March 15 - April 20 is chosen to capture
# the rye biomass-accumulation phase between dormancy and typical
# pre-termination. GEE filterDate end is exclusive, so the end bound is
# April 21 to make April 20 the last included scene date.
MAR_APR_START = (3, 15)
MAR_APR_END   = (4, 21)


def history_window(
    year: int,
    termination_date: Optional[date],
    window_start: Tuple[int, int] = MAR_APR_START,
    window_end: Tuple[int, int] = MAR_APR_END,
) -> Tuple[datetime, datetime]:
    """(from, to) for one history year; `to` is exclusive, as in filterDate.

    With termination_date: the 20 days ending on its month/day, matching the
    app's scoring window. Feb 29 maps to Feb 28 in non-leap years.
    """
    if termination_date is None:
        return datetime(year, *window_start), datetime(year, *window_end)
    try:
        yr_to = datetime(year, termination_date.month, termination_date.day)
    except ValueError:  # Feb 29 in a non-leap year
        yr_to = datetime(year, 2, 28)
    return yr_to - timedelta(days=20), yr_to


def fetch_history_stats(
    boundary_gdf: gpd.GeoDataFrame,
    termination_date: Optional[date] = None,
    season_year: Optional[int] = None,
    n_years: int = 4,
    window_start: Tuple[int, int] = MAR_APR_START,
    window_end: Tuple[int, int] = MAR_APR_END,
) -> list:
    """
    Field NDVI statistics for season_year and the n_years - 1 years before it,
    reduced server-side with a single getInfo() call (no raster downloads).

    season_year defaults to the termination date's year (else current year).

    Returns, oldest first:
        [{"year": 2026, "mean_ndvi": 0.323, "pct_above_020": 100.0, "scenes": 9}, ...]
    A year with no clear scene has mean_ndvi=None and pct_above_020=None.
    Both statistics cover boundary pixels with NDVI > 0.05.
    GEE auth must already be initialized.
    """
    if not GEE_AVAILABLE:
        raise RuntimeError(f"GEE not available: {_GEE_IMPORT_ERROR}")
    if season_year is None:
        season_year = termination_date.year if termination_date else datetime.now().year

    started = time.perf_counter()
    boundary_ll = boundary_gdf.to_crs("EPSG:4326")
    # Same rectangle the main fetch uses for scene selection and cloud filtering
    aoi = ee.Geometry.Rectangle([float(v) for v in boundary_ll.total_bounds])
    field = boundary_to_ee_geometry(boundary_gdf)

    queries = []
    for year in range(season_year - n_years + 1, season_year + 1):
        date_from, date_to = history_window(year, termination_date, window_start, window_end)
        # Same widening rule as the main fetch: 80% scene cloud, else 100%
        scene_pool = _get_collection(aoi, date_from, date_to, MAX_CLOUD_PCT)
        cloud_pct = ee.Number(ee.Algorithms.If(scene_pool.size().gt(0), MAX_CLOUD_PCT, 100))
        collection = _get_collection(aoi, date_from, date_to, cloud_pct, field_scl_filter=True)
        scenes = collection.size()

        ndvi = collection.median()
        # Evaluated only when scenes > 0 (an empty median has no bands)
        valid = ndvi.updateMask(ndvi.gt(VALID_NDVI_FLOOR))
        stats = (
            valid.rename("mean_ndvi")
            .addBands(valid.gt(COVER_NDVI).rename("frac_above"))
            .reduceRegion(
                reducer=ee.Reducer.mean().unweighted(),
                geometry=field,
                crs="EPSG:4326",
                scale=TARGET_SCALE_M,
                maxPixels=1e8,
            )
        )
        queries.append(ee.Dictionary({
            "year":   year,
            "scenes": scenes,
            "stats":  ee.Algorithms.If(scenes.gt(0), stats, ee.Dictionary({})),
        }))

    rows = []
    for item in ee.List(queries).getInfo():
        stats = item.get("stats") or {}
        mean = stats.get("mean_ndvi")
        frac = stats.get("frac_above")
        rows.append({
            "year":          int(item["year"]),
            "mean_ndvi":     round(mean, 3) if mean is not None else None,
            "pct_above_020": round(frac * 100, 1) if frac is not None else None,
            "scenes":        int(item["scenes"]),
        })
    _log.info("fetch_history_stats: %d years in %.1f s", n_years, time.perf_counter() - started)
    return rows


def yoy_rows_from_history(history_rows: list) -> list:
    """[{"Year": 2023, "Mean NDVI": 0.300}, ...] — years with no imagery dropped."""
    return [
        {"Year": r["year"], "Mean NDVI": r["mean_ndvi"]}
        for r in history_rows if r["mean_ndvi"] is not None
    ]


def fetch_yoy_ndvi_rows(
    boundary_gdf: gpd.GeoDataFrame,
    termination_date: Optional[date] = None,
    season_year: Optional[int] = None,
) -> list:
    """Mean-NDVI-only view of fetch_history_stats() for the CCA/producer reports."""
    return yoy_rows_from_history(
        fetch_history_stats(boundary_gdf, termination_date, season_year)
    )
