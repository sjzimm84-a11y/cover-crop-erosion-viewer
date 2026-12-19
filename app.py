from pathlib import Path
import tempfile
import logging
from typing import Optional
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import folium

import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.transform import array_bounds

from src.io_utils import load_boundary_file, save_uploaded_file
from src.raster_utils import (
    clip_raster_to_geometry,
    compute_slope_from_dem,
    raster_stats,
    zone_risk_summary,
)
from src.scoring import (
    DEFAULT_THRESHOLDS,
    score_erosion_concern,
    pixel_risk_index,
    classify_risk_zones,
    compute_ndvi_zone_summary,
    RESIDUE_OPTIONS,
    _fcc_county_state,
)
from src.visualization import build_map_with_rasters, build_zone_risk_chart, build_yoy_ndvi_figure, LEGEND_ROWS_HTML
from src.report_generator import (
    generate_field_report,
    generate_producer_report,
    generate_producer_summary,
    generate_45z_verification_report,
)
from src.field_messages import cover_status_line, is_good_cover, pct_above_020, season_for
from src.qc_utils import qc_signals
from src.cdl_utils import (
    boundary_to_ee_geometry,
    confident_previous_crop,
    get_cdl_classification,
    get_cdl_rotation_rows,
)
from src.export_utils import export_risk_zones_shp
from src.iowa_dem_utils import get_dem_with_fallback

_log = logging.getLogger(__name__)

# 45Z Verification Report button. The generator and its helpers stay in the code.
SHOW_45Z_REPORT = False

# Printed (and QR-coded) on the Producer Summary. Override with a top-level
# JOTFORM_URL entry in .streamlit/secrets.toml.
JOTFORM_URL = "https://form.jotform.com/REPLACE_ME"


def _jotform_url() -> str:
    try:
        return st.secrets.get("JOTFORM_URL", JOTFORM_URL)
    except Exception:  # no secrets file
        return JOTFORM_URL


def _history_cached(boundary_gdf, termination_date) -> list:
    """fetch_history_stats(), cached for the loaded boundary and date. Shared by
    the sidebar chart, the Producer Report and the Producer Summary."""
    key = str([round(v, 6) for v in boundary_gdf.total_bounds]) + f"|{termination_date}"
    if st.session_state.get("history_key") != key:
        st.session_state.history_rows = fetch_history_stats(boundary_gdf, termination_date)
        st.session_state.history_key = key
    return st.session_state.history_rows


@st.cache_data(ttl=86400, show_spinner=False)
def _county_cached(lat_r: float, lon_r: float) -> Optional[str]:
    """County/state label (FCC), cached per rounded centroid so it fires once
    per field and survives reruns — a transient failure doesn't keep re-rolling
    the lookup on every widget interaction."""
    return _fcc_county_state(lat_r, lon_r)

# GEE NDVI imports — graceful fallback if not configured
SENTINEL_AVAILABLE = False
SENTINEL_IMPORT_ERROR = None
try:
    from src.gee_ndvi_utils import (
        init_gee_from_streamlit_secrets,
        fetch_ndvi_for_field as gee_fetch_ndvi,
        fetch_ndvi_streamlit,
        fetch_history_stats,
        yoy_rows_from_history,
    )
    SENTINEL_AVAILABLE = True
except Exception as _sentinel_exc:
    SENTINEL_IMPORT_ERROR = str(_sentinel_exc)

APP_TITLE       = "CoverMap"
APP_DESCRIPTION = (
    "Field-scale cover crop stand assessment using Sentinel-2 NDVI and terrain slope. "
    "Iowa RUSLE C-factor scoring · Automated satellite pull · CCA-ready documentation."
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — professional ag-tech aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0e1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
    }

    /* Concern level badges */
    .badge-low      { background:#1a7f37; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
    .badge-moderate { background:#9a6700; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
    .badge-high     { background:#cf222e; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }
    .badge-critical { background:#6e1c1c; color:white; padding:4px 12px; border-radius:12px; font-weight:600; }

    /* Section headers */
    h2 { color: #58a6ff !important; border-bottom: 1px solid #30363d; padding-bottom: 6px; }
    h3 { color: #79c0ff !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# NDVI scoring-window resolution
# ---------------------------------------------------------------------------
def resolve_scoring_window(termination_date, ndvi_window,
                           ndvi_year, ndvi_start, ndvi_end, now=None):
    """Resolve the NDVI scoring window (date_from, date_to, source_label).

    Glass-box: the returned source_label states where the window came from so a
    report never shows a window without its provenance.

    * termination_date set (datetime.date) -> the 20 days ending on it
      (termination - 20 through termination). This is the producer-driven case.
    * termination_date None -> the EXISTING ndvi_window logic, unchanged:
        - "Custom spring window" -> ndvi_start..ndvi_end of ndvi_year
          (the app default is 04-05..04-20, i.e. today's behavior)
        - "Last N days" -> a rolling window ending now
    With termination_date None the returned dates are bit-for-bit identical to
    the pre-feature inline logic, so a blank-date run is a no-op vs. current
    scoring output.
    """
    from datetime import datetime as _dt, timedelta as _td
    if now is None:
        now = _dt.now()

    if termination_date is not None:
        date_to   = _dt(termination_date.year, termination_date.month, termination_date.day)
        date_from = date_to - _td(days=20)
        source = (f"20-day pre-termination window from producer-entered "
                  f"termination date ({date_to:%b %d, %Y})")
        return date_from, date_to, source

    if ndvi_window == "Custom spring window":
        date_from = _dt(ndvi_year, int(ndvi_start.split('-')[0]), int(ndvi_start.split('-')[1]))
        date_to   = _dt(ndvi_year, int(ndvi_end.split('-')[0]),   int(ndvi_end.split('-')[1]))
        if (ndvi_start, ndvi_end) == ("04-05", "04-20"):
            source = "default Apr 5 – Apr 20 spring window (no termination date entered)"
        else:
            source = f"custom spring window {ndvi_start} – {ndvi_end} (no termination date entered)"
        return date_from, date_to, source

    days_map  = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30}
    days_back = days_map.get(ndvi_window, 7)
    date_to   = now
    date_from = date_to - _td(days=days_back)
    source = f"rolling last {days_back} days (no termination date entered)"
    return date_from, date_to, source


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("## 🌾")
with col_title:
    st.title(APP_TITLE)
    st.caption(APP_DESCRIPTION)

st.divider()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "ndvi_source" not in st.session_state:
    st.session_state.ndvi_source = "auto"   # "auto" | "upload"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📍 Field Setup")

    residue_system = st.selectbox(
        "Previous crop and tillage system",
        options=RESIDUE_OPTIONS,
        index=4,
        help=(
            "Select the previous crop and tillage system. "
            "This adjusts the C-factor to account for residue "
            "protection not captured by satellite NDVI. "
            "Defaults to conservative (no adjustment) if unknown."
        ),
    )

    termination_date = st.date_input(
        "Cover crop termination date (optional)",
        value=None,
        format="YYYY-MM-DD",
        help=(
            "Optional. When set, the NDVI scoring window becomes the 20 days "
            "ending on this date (termination − 20 through termination). "
            "Leave blank to use the default Apr 5 – Apr 20 window."
        ),
    )

    boundary_file = st.file_uploader(
        "Upload field boundary",
        type=["geojson", "json", "zip", "kml"],
        help="GeoJSON, zipped shapefile, or KML accepted.",
    )

    st.divider()
    st.markdown("### 🛰️ NDVI Source")

    ndvi_mode = st.radio(
        "How to get NDVI?",
        options=["Auto (Sentinel-2 API)", "Upload GeoTIFF"],
        index=0,
    )

    # Date window selector — only shown in Auto mode
    if ndvi_mode == "Auto (Sentinel-2 API)":
        st.session_state.ndvi_source = "auto"
        ndvi_window = st.selectbox(
            "NDVI time window",
            options=["Last 7 days", "Last 14 days", "Last 30 days", "Custom spring window"],
            index=3,
        )
        if ndvi_window == "Custom spring window":
            ndvi_year = st.slider("Year", 2021, datetime.now().year, datetime.now().year)
            ndvi_start = st.text_input("Start (MM-DD)", value="04-05")
            ndvi_end   = st.text_input("End (MM-DD)",   value="04-20")
        else:
            ndvi_year  = None
            ndvi_start = None
            ndvi_end   = None

        # Live readout of the NDVI window scoring will actually use, so the
        # user sees the effective dates (and a termination-date override)
        # BEFORE running any report.
        try:
            _pv_from, _pv_to, _pv_src = resolve_scoring_window(
                termination_date=termination_date,
                ndvi_window=ndvi_window,
                ndvi_year=ndvi_year,
                ndvi_start=ndvi_start,
                ndvi_end=ndvi_end,
            )
            _pv_season = (
                "  \nSeason: **{} {}** cover crop".format(*season_for(termination_date))
                if termination_date else ""
            )
            st.info(
                f"🛰️ **NDVI window to be used:** "
                f"{_pv_from:%b %d, %Y} – {_pv_to:%b %d, %Y}  \n"
                f"Source: {_pv_src}{_pv_season}"
            )
        except Exception:
            st.warning("Enter a valid Start/End as MM-DD to preview the NDVI window.")

        # Year-over-year comparison
        yoy_compare = st.checkbox("📈 Four-year history")

    elif ndvi_mode == "Upload GeoTIFF":
        st.session_state.ndvi_source = "upload"
        ndvi_file = st.file_uploader("Upload NDVI GeoTIFF", type=["tif", "tiff"])

    st.divider()
    st.markdown("### 🏔️ DEM")
    dem_file = st.file_uploader(
        "Upload DEM GeoTIFF (optional)",
        type=["tif", "tiff", "img"],
        help="Leave blank to auto-fetch Iowa 3-meter DEM via WCS.",
    )

    st.divider()
    st.markdown("### ⚙️ Thresholds")
    ndvi_threshold  = st.slider("Low cover NDVI", 0.0, 1.0, 0.20, 0.01)
    slope_threshold = st.slider(
        "Steep slope — Iowa HEL threshold (%)",
        0.0, 30.0, 9.0, 0.5,
        help="Iowa NRCS HEL threshold for Shelby County Monona-Nira-Ida soils. "
             "Adjust based on local soil survey data.",
    )

    st.divider()
    st.markdown("### 🗺️ Map Overlays")
    ndvi_opacity  = st.slider("NDVI opacity",  0.0, 1.0, 0.8, 0.1)
    slope_opacity = st.slider("Slope opacity", 0.0, 1.0, 0.1, 0.1)

# ---------------------------------------------------------------------------
# Temp dir — persisted in session state so reruns reuse the same directory
# ---------------------------------------------------------------------------
if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = Path(tempfile.mkdtemp())
temp_dir = st.session_state.temp_dir

boundary_path = None
ndvi_path     = None
dem_path      = None
ndvi_array    = None
ndvi_transform = None
ndvi_profile   = None

# ---------------------------------------------------------------------------
# Boundary resolution
# ---------------------------------------------------------------------------
if boundary_file is not None:
    boundary_path = save_uploaded_file(boundary_file, temp_dir)
else:
    st.error("Please upload a field boundary file (GeoJSON, zipped shapefile, or KML) to continue.")
    st.stop()

# DEM resolution — uploaded file path (used as fallback if WCS fails)
dem_path = save_uploaded_file(dem_file, temp_dir) if dem_file else None

# ---------------------------------------------------------------------------
# Load boundary
# ---------------------------------------------------------------------------
progress = st.progress(0)
status   = st.empty()

try:
    status.text("Loading field boundary...")
    progress.progress(10)
    field_boundary = load_boundary_file(boundary_path)
except Exception as exc:
    st.error(f"Could not load field boundary: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# NDVI acquisition — Auto (Sentinel-2) or Upload or Sample
# ---------------------------------------------------------------------------
status.text("Acquiring NDVI data...")
progress.progress(25)

if ndvi_mode == "Auto (Sentinel-2 API)":
    if not SENTINEL_AVAILABLE:
        st.error(
            f"GEE module not loaded — cannot fetch NDVI automatically. "
            f"Switch to 'Upload GeoTIFF' or resolve the import error: {SENTINEL_IMPORT_ERROR}"
        )
        st.stop()
    else:
        try:
            # Initialize GEE authentication
            init_gee_from_streamlit_secrets()

            # Termination date (when set) drives a 20-day pre-termination window;
            # otherwise the existing ndvi_window logic is used unchanged.
            date_from, date_to, _window_source = resolve_scoring_window(
                termination_date=termination_date,
                ndvi_window=ndvi_window,
                ndvi_year=ndvi_year,
                ndvi_start=ndvi_start,
                ndvi_end=ndvi_end,
            )
            st.session_state.ndvi_window_source = _window_source

            ndvi_array, ndvi_transform, ndvi_profile, ndvi_msg, scene_meta, ndvi_warning = fetch_ndvi_streamlit(
                boundary_gdf=field_boundary,
                date_from=date_from,
                date_to=date_to,
            )
            st.success(ndvi_msg)
            if ndvi_warning:
                st.warning(ndvi_warning)

            # Store actual scene acquisition dates (not just the query window)
            latest_scene  = scene_meta.get("latest_date")
            earliest_scene = scene_meta.get("earliest_date")
            scene_count   = scene_meta.get("count", 0)
            st.session_state.ndvi_scene_dates = scene_meta.get("n_dates")
            if latest_scene:
                st.session_state.ndvi_scene_latest  = latest_scene.strftime("%b %d, %Y")
                st.session_state.ndvi_scene_earliest = (
                    earliest_scene.strftime("%b %d, %Y") if earliest_scene else None
                )
                st.session_state.ndvi_scene_count = scene_count
            else:
                st.session_state.ndvi_scene_latest   = None
                st.session_state.ndvi_scene_earliest = None
                st.session_state.ndvi_scene_count    = scene_count
            # Keep query-window dates for the PDF report
            st.session_state.ndvi_date_from = date_from.strftime("%b %d, %Y")
            st.session_state.ndvi_date_to   = date_to.strftime("%b %d, %Y")

            # Four-year history chart. Its own try: a failure here must not
            # stop the rest of the analysis.
            if yoy_compare:
                try:
                    with st.spinner("Pulling four-year history via GEE..."):
                        yoy_rows = yoy_rows_from_history(
                            _history_cached(field_boundary, termination_date))
                    if yoy_rows:
                        _yoy_lbl = (f"{termination_date - timedelta(days=20):%b %d} – "
                                    f"{termination_date:%b %d}"
                                    if termination_date else "Mar 15–Apr 20")
                        fig_yoy = build_yoy_ndvi_figure(yoy_rows, window_label=_yoy_lbl)
                        st.subheader("📈 Four-Year NDVI History")
                        st.plotly_chart(fig_yoy, width='stretch')
                    else:
                        st.info("No clear imagery in this window for any of the four years.")
                except Exception as exc:
                    st.warning(f"Four-year history unavailable: {exc}")

        except Exception as exc:
            st.error(f"GEE NDVI fetch failed: {exc}. Switch to 'Upload GeoTIFF' or check GEE credentials.")
            st.stop()

else:
    # Upload mode
    if ndvi_file is not None:
        ndvi_path = save_uploaded_file(ndvi_file, temp_dir)
    else:
        st.error("Please upload an NDVI GeoTIFF to continue.")
        st.stop()

# ---------------------------------------------------------------------------
# Clip rasters
# ---------------------------------------------------------------------------
try:
    status.text("Clipping NDVI raster...")
    progress.progress(40)

    # If ndvi_array already populated from API, skip file clip
    if ndvi_array is None:
        ndvi_array, ndvi_transform, ndvi_profile = clip_raster_to_geometry(
            ndvi_path, field_boundary
        )
except Exception as exc:
    st.error(f"Could not clip NDVI: {exc}")
    st.stop()

# Mask pixels outside field boundary — GEE returns bounding-box rectangle
from rasterio.features import geometry_mask as _geom_mask
_field_mask = None
try:
    _ndvi_crs = ndvi_profile.get("crs", "EPSG:4326")
    _boundary_in_ndvi_crs = field_boundary.to_crs(_ndvi_crs)
    _field_mask = _geom_mask(
        [geom.__geo_interface__ for geom in _boundary_in_ndvi_crs.geometry],
        transform=ndvi_transform,
        invert=False,
        out_shape=ndvi_array.shape,
        all_touched=False,
    )
    ndvi_array = ndvi_array.copy()
    ndvi_array[_field_mask] = np.nan
except Exception as _mask_exc:
    st.warning(
        f"⚠️ Could not apply boundary mask to NDVI: "
        f"{_mask_exc}. Acreage may be overstated."
    )

try:
    status.text("Fetching DEM (Iowa 3m WCS)...")
    progress.progress(55)
    dem_array, dem_transform, dem_profile, dem_source = get_dem_with_fallback(
        boundary_gdf=field_boundary,
        uploaded_dem_path=dem_path,
    )
    st.session_state.dem_source_label = dem_source
    st.info(f"📁 DEM source: {dem_source}")
except Exception as exc:
    st.error(f"Could not load DEM: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Slope computation — BEFORE reprojection while DEM is still in UTM meters
# Critical: slope must be computed in a projected CRS (meters)
# Computing slope after reprojection to EPSG:4326 gives wrong values
# because pixel size would be in degrees not meters
# ---------------------------------------------------------------------------
status.text("Computing slope...")
progress.progress(70)

# Compute slope while DEM is in its native CRS (UTM meters from Iowa WCS)
slope_percent = compute_slope_from_dem(dem_array, dem_transform)
slope_crs     = dem_profile.get("crs")
slope_transform = dem_transform

# ---------------------------------------------------------------------------
# CRS alignment — reproject both slope AND DEM to match NDVI CRS
# ---------------------------------------------------------------------------
if ndvi_profile.get("crs") != dem_profile.get("crs"):
    left, bottom, right, top = array_bounds(
        dem_profile["height"], dem_profile["width"], dem_transform
    )
    transform_new, width_new, height_new = calculate_default_transform(
        dem_profile["crs"], ndvi_profile["crs"],
        dem_profile["width"], dem_profile["height"],
        left, bottom, right, top,
    )

    # Reproject DEM elevation (for display reference only)
    dem_reproj = np.empty((height_new, width_new), dtype=dem_array.dtype)
    reproject(
        source=dem_array, destination=dem_reproj,
        src_transform=dem_transform, src_crs=dem_profile["crs"],
        dst_transform=transform_new, dst_crs=ndvi_profile["crs"],
        resampling=Resampling.bilinear,
    )
    dem_array     = dem_reproj
    dem_transform = transform_new

    # Reproject slope — values stay correct because computed before reprojection
    slope_reproj = np.empty((height_new, width_new), dtype=slope_percent.dtype)
    reproject(
        source=slope_percent, destination=slope_reproj,
        src_transform=slope_transform, src_crs=slope_crs,
        dst_transform=transform_new, dst_crs=ndvi_profile["crs"],
        resampling=Resampling.bilinear,
    )
    slope_percent   = slope_reproj
    slope_transform = transform_new

# Final shape alignment between slope and NDVI
if ndvi_array.shape != slope_percent.shape:
    slope_resampled = np.empty(ndvi_array.shape, dtype=slope_percent.dtype)
    reproject(
        source=slope_percent, destination=slope_resampled,
        src_transform=slope_transform, dst_transform=ndvi_transform,
        src_crs=ndvi_profile.get("crs"), dst_crs=ndvi_profile.get("crs"),
        resampling=Resampling.bilinear,
    )
    slope_percent = slope_resampled

# Apply boundary mask to slope after shape alignment with NDVI
try:
    if _field_mask is not None and slope_percent.shape == _field_mask.shape:
        slope_percent = slope_percent.copy()
        slope_percent[_field_mask] = np.nan
except Exception:
    pass

# ---------------------------------------------------------------------------
# WSS dominant soil series lookup
# ---------------------------------------------------------------------------
try:
    from src.wss_utils import get_dominant_soil_series
    soil_info = get_dominant_soil_series(field_boundary)
    st.session_state.soil_series   = soil_info.get("series_name", "Not available")
    st.session_state.soil_k_factor = soil_info.get("k_factor", None)
except Exception:
    st.session_state.soil_series   = "Not available"
    st.session_state.soil_k_factor = None

# ---------------------------------------------------------------------------
# R-factor lookup — bundled national erosivity raster (R value) + FCC Census
# Block API (county/state label only; left blank if the API is unavailable).
# ---------------------------------------------------------------------------
try:
    from src.scoring import get_r_factor
    _r_factor, _r_factor_note, _lat, _lon = get_r_factor(field_boundary)
    st.session_state.r_factor      = _r_factor
    st.session_state.r_factor_note = _r_factor_note
    st.session_state.r_factor_is_fallback = "default" in _r_factor_note.lower()
    # Cached county lookup — once per field, survives reruns (see _county_cached).
    _county_display = (
        _county_cached(round(_lat, 4), round(_lon, 4)) if _lat is not None else None
    )
    if _county_display:
        st.session_state.county_name = _county_display
except Exception:
    st.session_state.r_factor      = 150.0
    st.session_state.r_factor_note = "R=150 (default — R-factor lookup failed)"
    st.session_state.r_factor_is_fallback = True

# ---------------------------------------------------------------------------
# Session-state defaults + risk preview (map itself is built later, after
# scoring, so its soil layer can reuse the Phase-4 mupolygons).
# ---------------------------------------------------------------------------
status.text("Analyzing erosion risk and soil tolerance...")
progress.progress(85)
# Preserve zoom level across reruns so sliders don't reset the map
if "map_zoom" not in st.session_state:
    st.session_state.map_zoom = 15
if "map_center" not in st.session_state:
    st.session_state.map_center = None
if "ndvi_date_from" not in st.session_state:
    st.session_state.ndvi_date_from = None
if "ndvi_date_to" not in st.session_state:
    st.session_state.ndvi_date_to = None
if "ndvi_window_source" not in st.session_state:
    st.session_state.ndvi_window_source = None
if "ndvi_scene_latest" not in st.session_state:
    st.session_state.ndvi_scene_latest = None
if "ndvi_scene_earliest" not in st.session_state:
    st.session_state.ndvi_scene_earliest = None
if "ndvi_scene_count" not in st.session_state:
    st.session_state.ndvi_scene_count = None
if "dem_source_label" not in st.session_state:
    st.session_state.dem_source_label = "Iowa 3-meter DEM"
if "soil_series" not in st.session_state:
    st.session_state.soil_series = "Not available"
if "soil_k_factor" not in st.session_state:
    st.session_state.soil_k_factor = None
if "r_factor" not in st.session_state:
    st.session_state.r_factor = 150.0
if "r_factor_note" not in st.session_state:
    st.session_state.r_factor_note = "R=150 (default)"
if "r_factor_is_fallback" not in st.session_state:
    st.session_state.r_factor_is_fallback = False
if "county_name" not in st.session_state:
    st.session_state.county_name = None


# Use residue-adjusted C-factor for map — matches table computation
_risk_index_array = pixel_risk_index(
    ndvi_array, slope_percent,
    residue_system=residue_system
)
_risk_zone_preview = classify_risk_zones(_risk_index_array)

# NOTE: the field risk map is built and rendered LATER (after the scoring +
# Phase-4 zone×map-unit block), so the optional SSURGO soil layer can be drawn
# from mupolygons / per-mukey T already computed there — without a second SDA
# fetch. The map still renders above the badge and all detail tables.

# ---------------------------------------------------------------------------
# Stats and scoring
# ---------------------------------------------------------------------------
ndvi_stats  = raster_stats(ndvi_array, ndvi_profile.get("nodata"))
slope_stats = raster_stats(slope_percent)

# Negative-mean guard: mean NDVI < -0.05 indicates cloud shadow contamination
# in the median composite — C-factor lookup must not receive a negative mean.
if ndvi_stats["mean"] < -0.05:
    st.error(
        f"Data quality error: Field-mean NDVI ({ndvi_stats['mean']:.3f}) is below "
        f"-0.05, indicating cloud shadow contamination in the composite. "
        f"Report generation blocked. Re-run with a narrower date range or higher "
        f"cloud filter threshold."
    )
    st.stop()

# QC Signals 2 (single-scene) and 3 (saturation) — advisory, surfaced beneath
# the NDVI top box for every input mode via the shared qc_utils helper so the
# wording matches the 45Z and CCA/producer reports. Signal 1 (valid-pixel tier)
# rides inside the top-box message; Signal 4 (negative mean) is hard-blocked
# above. No gating here — warnings only.
_qc_top = qc_signals(
    ndvi_array,
    scene_count=st.session_state.get("ndvi_scene_count"),
    mean_ndvi=ndvi_stats["mean"],
)
if _qc_top["single_scene"]:
    st.warning(f"⚠️ {_qc_top['single_scene']}")
if _qc_top["saturation"]:
    st.warning(f"⚠️ {_qc_top['saturation']}")

# ---------------------------------------------------------------------------
# Area-weighted soil K/T from SSURGO (Soil Data Access).
# On any failure or empty/invalid return, soil_summary stays None and
# score_erosion_concern falls back to the WSS k_factor/soil_series passed
# below (soil_source_fallback=True). The WSS arguments are unchanged.
# ---------------------------------------------------------------------------
soil_summary = None
try:
    from src import soil_data
    # field_boundary always carries a defined CRS (load_boundary_file sets one);
    # reproject to WGS84 lon/lat only when it is not already EPSG:4326.
    _boundary_gdf = field_boundary
    if _boundary_gdf.crs is not None and _boundary_gdf.crs.to_epsg() != 4326:
        _boundary_gdf = _boundary_gdf.to_crs("EPSG:4326")
    _boundary_ll = _boundary_gdf.geometry.iloc[0]
    _summary = soil_data.soil_summary_for_boundary(_boundary_ll)
    if (_summary
            and _summary.get("k_factor") is not None
            and _summary.get("t_value") is not None):
        soil_summary = _summary
except Exception as _soil_exc:
    _log.warning("SDA soil_summary fetch failed (%s: %s) — using WSS fallback",
                 type(_soil_exc).__name__, _soil_exc)
    soil_summary = None

if soil_summary is not None:
    _log.info("Soil K/T source: area-weighted SDA SSURGO — K=%s T=%s across %s map unit(s)",
              soil_summary.get("k_factor"), soil_summary.get("t_value"),
              soil_summary.get("n_mukeys"))
else:
    _log.info("Soil K/T source: WSS fallback — k_factor=%s, series=%s",
              st.session_state.get("soil_k_factor"),
              st.session_state.get("soil_series"))

# ---------------------------------------------------------------------------
# Phase 4 — zone × map-unit tolerance geometry wiring.
# Polygonize the Risk-zone raster, fetch SSURGO map-unit polygons joined to the
# Phase-1 component-weighted T, and supply both to score_erosion_concern so the
# existing Phase-3 path computes per-zone area-weighted T. Any failure here
# degrades cleanly to zone_geometries=None / mupolygons=None (scoring falls back
# to field-level T — identical to today's output). No crash under any failure.
#   G1 intersection CRS : EPSG:4326 (zones reprojected from the NDVI raster CRS
#                         to WGS84 to match SDA mupolygons).
#   G2 acreage CRS      : field UTM zone (derived downstream in soil_data).
# ---------------------------------------------------------------------------
zone_geometries     = None
mupolygons          = None
_zone_acre_crs      = None
_mu_per             = {}   # {mukey: {k,t,musym,...}} — for soil layer + table labels
try:
    from rasterio.features import shapes as _rio_shapes
    from shapely.geometry import shape as _shp_shape
    from shapely.ops import unary_union as _unary_union
    import geopandas as _gpd
    from src import soil_data as _soil

    _ndvi_crs = ndvi_profile.get("crs")
    if _ndvi_crs is None:
        raise ValueError("NDVI raster CRS unavailable — cannot georeference zones")

    # Polygonize each Risk-zone CLASS (dissolve same-class pixels). Mirrors the
    # proven export_risk_zones_shp pattern: integer array + uint8 valid mask.
    _zone_int   = np.where(np.isnan(_risk_zone_preview), 0, _risk_zone_preview).astype(np.int32)
    _zone_valid = (_zone_int > 0).astype(np.uint8)
    if _zone_valid.sum() == 0:
        raise ValueError("no valid Risk-zone pixels to polygonize")

    _zone_parts: dict = {}
    for _gdict, _val in _rio_shapes(_zone_int, mask=_zone_valid, transform=ndvi_transform):
        _v = int(_val)
        if _v in (1, 2, 3, 4):
            _zone_parts.setdefault(_v, []).append(_shp_shape(_gdict))
    _zone_native = {v: _unary_union(parts) for v, parts in _zone_parts.items()}

    # G1: reproject the polygonized zones from the NDVI raster CRS to WGS84 so
    # the intersection with EPSG:4326 SDA mupolygons happens in a single CRS.
    _zgs = _gpd.GeoSeries(list(_zone_native.values()), crs=_ndvi_crs)
    _zone_acre_crs = str(_zgs.estimate_utm_crs())          # projected CRS for acreage (G2)
    _zgs_ll        = _zgs.to_crs("EPSG:4326")
    zone_geometries = dict(zip(_zone_native.keys(), _zgs_ll.geometry))

    # Build mupolygons as (mukey, geometry, component_weighted_T) for the field.
    _boundary_gdf = field_boundary
    if _boundary_gdf.crs is not None and _boundary_gdf.crs.to_epsg() != 4326:
        _boundary_gdf = _boundary_gdf.to_crs("EPSG:4326")
    _boundary_ll_z = _boundary_gdf.geometry.iloc[0]
    _mupolys = _soil.fetch_mupolygons(_boundary_ll_z)
    if not _mupolys:
        raise ValueError("SDA returned no map-unit polygons for this field")
    _mu_per = _soil.component_weighted(
        _soil.fetch_soil_components(sorted({mk for mk, _ in _mupolys}))
    )
    mupolygons = [(mk, g, _mu_per.get(mk, {}).get("t")) for mk, g in _mupolys]
except Exception as _zwire_exc:
    _log.warning(
        "Zone×map-unit geometry wiring failed (%s: %s) — degrading to field-level T",
        type(_zwire_exc).__name__, _zwire_exc,
    )
    zone_geometries = None
    mupolygons      = None
    _zone_acre_crs  = None

# Compute total valid field acres — pixel area derived from raster transform and CRS
_valid_px_count = int(np.sum(~np.isnan(ndvi_array)))
_px_w = abs(ndvi_transform.a)
_px_h = abs(ndvi_transform.e)
if _px_w < 1.0:  # degree units — convert to metres at field centroid latitude
    # Centroid computed in a projected CRS (UTM) then converted back to lon/lat,
    # avoiding the "geographic CRS centroid likely incorrect" warning.
    _bnd_ll = field_boundary.to_crs("EPSG:4326")
    _centroid_ll = (
        _bnd_ll.to_crs(_bnd_ll.estimate_utm_crs())
        .geometry.centroid.to_crs("EPSG:4326").iloc[0]
    )
    _lat_rad = np.radians(_centroid_ll.y)
    _pixel_area_m2 = (
        (_px_w * 111_320.0 * np.cos(_lat_rad)) *
        (_px_h * 110_574.0)
    )
else:  # projected units already in metres
    _pixel_area_m2 = _px_w * _px_h
_acres_per_pixel = _pixel_area_m2 / 4046.86
# Ground width / height of one pixel, so summary maps are not stretched
_pixel_aspect = (
    (_px_w * 111_320.0 * np.cos(_lat_rad)) / (_px_h * 110_574.0)
    if abs(ndvi_transform.a) < 1.0 else _px_w / _px_h
)
_total_valid_acres = _valid_px_count * _acres_per_pixel

risk_result = score_erosion_concern(
    ndvi_stats=ndvi_stats,
    slope_stats=slope_stats,
    ndvi_threshold=ndvi_threshold,
    slope_threshold=slope_threshold,
    residue_system=residue_system,
    ndvi_array=ndvi_array,
    slope_array=slope_percent,
    k_factor=st.session_state.get("soil_k_factor"),
    soil_series=st.session_state.get("soil_series", "default"),
    r_factor=st.session_state.get("r_factor", 175.0),
    soil_summary=soil_summary,
    zone_geometries=zone_geometries,
    mupolygons=mupolygons,
    acres_per_pixel=_acres_per_pixel,
)

_zone_erosion_summary   = risk_result.get("zone_erosion_summary", [])
_a_saved_weighted       = None
_a_baseline_weighted    = None
_a_current_weighted     = None
_pct_reduction_weighted = None
if _zone_erosion_summary:
    _ws = sum(z["a_saved_zone"]    * z["area_fraction"] for z in _zone_erosion_summary if z["a_saved_zone"]    is not None)
    _wb = sum(z["a_baseline_zone"] * z["area_fraction"] for z in _zone_erosion_summary if z["a_baseline_zone"] is not None)
    _wc = sum(z["a_current_zone"]  * z["area_fraction"] for z in _zone_erosion_summary if z["a_current_zone"]  is not None)
    _any_s = any(z["a_saved_zone"]    is not None for z in _zone_erosion_summary)
    _any_b = any(z["a_baseline_zone"] is not None for z in _zone_erosion_summary)
    _any_c = any(z["a_current_zone"]  is not None for z in _zone_erosion_summary)
    _a_saved_weighted    = _ws if _any_s else None
    _a_baseline_weighted = _wb if _any_b else None
    _a_current_weighted  = _wc if _any_c else None
    if _a_baseline_weighted and _a_saved_weighted is not None:
        _pct_reduction_weighted = (_a_saved_weighted / _a_baseline_weighted) * 100

# ---------------------------------------------------------------------------
# Per-(risk-zone × map-unit) tolerance table (Plan B underneath, readable on
# top). Joins each zone's RUSLE soil loss A (a_current_zone) to the
# component-weighted T of every map unit it overlaps, with overlap_acres in the
# field UTM CRS (G2). Default view = rows where within_t_zone is False AND
# overlap_acres >= 0.5 ac; all other overlaps roll into one summary line. The
# FULL unfiltered table is retained on risk_result for downstream use. Absent
# geometry → empty table (matches today's behavior).
# ---------------------------------------------------------------------------
_zone_mukey_tol = {
    "rows_full": [], "rows_flagged": [],
    "rolled_summary": {"n_rows": 0, "overlap_acres": 0.0},
    "intersect_crs": "EPSG:4326", "acre_crs": _zone_acre_crs,
}
if zone_geometries is not None and mupolygons is not None:
    try:
        from src import soil_data as _soil_tol
        _a_by_zone = {
            z["zone_label"]: z.get("a_current_zone") for z in _zone_erosion_summary
        }
        _slope_by_zone = {
            z["zone_label"]: z.get("mean_slope_pct") for z in _zone_erosion_summary
        }
        # K_field = the field area-weighted K that a_current_zone was computed
        # with (effective_k in scoring): SDA k_factor when available, else WSS K.
        if soil_summary is not None:
            _k_field = soil_summary.get("k_factor")
        else:
            _k_field = st.session_state.get("soil_k_factor")
        _k_by_mukey     = {mk: (info or {}).get("k") for mk, info in _mu_per.items()}
        _musym_by_mukey = {mk: (info or {}).get("musym") for mk, info in _mu_per.items()}
        _zone_mukey_tol = _soil_tol.zone_mukey_tolerance_rows(
            zone_geometries=zone_geometries,
            mupolygons=mupolygons,
            a_by_zone=_a_by_zone,
            slope_by_zone=_slope_by_zone,
            acre_crs=_zone_acre_crs,
            k_by_mukey=_k_by_mukey,
            musym_by_mukey=_musym_by_mukey,
            k_field=_k_field,
        )
    except Exception as _zmk_exc:
        _log.warning("zone×map-unit tolerance table failed (%s: %s) — table omitted",
                     type(_zmk_exc).__name__, _zmk_exc)
risk_result["zone_mukey_tolerance"] = _zone_mukey_tol

# ---------------------------------------------------------------------------
# Field risk map (relocated here so the soil layer can use the Phase-4
# mupolygons / per-mukey T without a second SDA fetch). Soil layer is OFF by
# default, so the default view is unchanged. Built only when mupolygons exist.
# ---------------------------------------------------------------------------
_soil_layer = None
if mupolygons:
    # Per-unit acres for map-label suppression (slivers below the 0.5-ac floor get
    # no label). Reproject the WGS84 geometries to the field acre CRS in one batch;
    # degrade to None (label always shown) if the projection is unavailable.
    import geopandas as _gpd
    _mu_geoms = [g for _, g, _ in mupolygons]
    try:
        _mu_gs = _gpd.GeoSeries(_mu_geoms, crs="EPSG:4326")
        _mu_acre_crs = _zone_acre_crs or _mu_gs.estimate_utm_crs()
        _mu_acres = list(_mu_gs.to_crs(_mu_acre_crs).area / 4046.8564224)
    except Exception:
        _mu_acres = [None] * len(mupolygons)
    _soil_layer = []
    for (_mk, _geom, _t), _ac in zip(mupolygons, _mu_acres):
        _info = _mu_per.get(_mk, {}) or {}
        _soil_layer.append({
            "geometry": _geom,
            "mukey":    _mk,
            "musym":    _info.get("musym"),
            "t":        _t,
            "k":        _info.get("k"),
            "acres":    _ac,
        })

# Flagged-soil outline layer (NEW, separate from the Soil-T viewer above): only
# the zone×soil rows that EXCEED tolerance at the two highest severity tiers.
# "Near tolerable limit" is intentionally excluded from the map — it remains in
# the table. Each entry carries the WGS84 zone∩mukey intersection geometry so
# the outline traces the actual overlap, not the soil's or zone's full extent.
_FLAGGED_SOIL_SEVERITIES = {"Exceeds tolerable limit", "Significantly exceeds limit"}
_flagged_soil_layer = None
if mupolygons:
    _flagged_soil_layer = [
        {
            "geometry":      _r.get("geometry"),
            "musym":         _r.get("musym") or _r.get("mukey"),
            "severity":      _r.get("severity"),
            "a_over_t":      _r.get("a_over_t"),
            "overlap_acres": _r.get("overlap_acres"),
        }
        for _r in (_zone_mukey_tol.get("rows_flagged") or [])
        if _r.get("severity") in _FLAGGED_SOIL_SEVERITIES and _r.get("geometry") is not None
    ]

# Build the folium map. A single bad layer (e.g. a geometry that serializes to
# JS folium can't render) must never blank the whole map AND take the rest of the
# page down with it — degrade to folium_map=None and surface a readable warning.
folium_map = None
try:
    folium_map = build_map_with_rasters(
        field_boundary, ndvi_array, slope_percent,
        ndvi_transform, ndvi_profile.get("crs"),
        ndvi_opacity, slope_opacity,
        zoom_start=st.session_state.map_zoom,
        ndvi_threshold=ndvi_threshold,
        risk_zone_array=_risk_zone_preview,
        soil_polygons=_soil_layer,
        flagged_soil_polygons=_flagged_soil_layer,
    )
except Exception as _map_exc:  # noqa: BLE001 - never let map build crash the page
    _log.exception("build_map_with_rasters failed (%s: %s)",
                   type(_map_exc).__name__, _map_exc)

progress.progress(100)
status.empty()
progress.empty()

st.subheader("🗺️ Field Risk Map")
if folium_map is None:
    st.warning(
        "Field Risk Map could not be rendered for this field. The rest of the "
        "analysis below is unaffected. (Details logged to the server console.)"
    )
else:
    try:
        from streamlit_folium import st_folium
        map_data = st_folium(
            folium_map,
            height=520,
            width='stretch',
            returned_objects=["last_zoom", "last_center"],
            key="field_map",
        )
        # Save zoom and center so next rerun starts at same position
        if map_data and map_data.get("last_zoom"):
            st.session_state.map_zoom = map_data["last_zoom"]
        if map_data and map_data.get("last_center"):
            st.session_state.map_center = map_data["last_center"]
    except ImportError:
        # Fallback if streamlit-folium not installed
        st.components.v1.html(folium_map._repr_html_(), height=520)

# Map legend — native Streamlit block beneath the map. streamlit-folium strips
# the in-map Leaflet control, so THIS is the legend users actually see; the
# standalone/exported map still carries the in-map copy. Both share
# LEGEND_ROWS_HTML (single source of truth). Dedent so Streamlit's markdown
# doesn't treat the indented HTML as a code block.
import textwrap as _textwrap
st.markdown(
    '<div style="background:rgba(14,17,23,0.88);padding:10px 16px;border-radius:8px;'
    'border:1px solid #30363d;font-family:monospace;font-size:12px;color:#c9d1d9;'
    'display:inline-block;line-height:1.5;">'
    + _textwrap.dedent(LEGEND_ROWS_HTML).strip()
    + '</div>',
    unsafe_allow_html=True,
)

with st.expander("How are risk zones calculated?"):
    st.markdown("""
**Risk Index = C-factor × LS-factor (computed per pixel)**

| Zone | Risk Index | Meaning |
|------|-----------|---------|
| 🟢 Low | < 0.3 | Adequate cover for slope conditions |
| 🟡 Moderate | 0.3–0.7 | Variable cover — monitor steep units |
| 🟠 High | 0.7–1.5 | Marginal cover on identified slopes |
| 🔴 Critical | > 1.5 | Low cover on high-risk slope units |

C-factor is derived from satellite NDVI using Iowa cereal rye calibration. LS-factor is derived from Iowa 3m DEM slope. Field-level Concern Level reflects the distribution of pixel-level Risk Index scores across the field.
""")

# ---------------------------------------------------------------------------
# Soil-loss tolerance by Risk Zone × Soil map unit (Phase 5 surfacing).
# Renders the exceedance rows (rows_flagged: A_row > T AND pooled overlap >=
# 0.5 ac), one row per (zone × map unit) with per-soil A (= R·K_mukey·LS·C),
# A/T ratio and Tech Guide v1.8 severity, sorted worst-first by A/T. Numeric
# columns stay numeric (Arrow-safe). Graceful degrade when unavailable.
# ---------------------------------------------------------------------------
st.subheader("🛟 Soil-Loss Tolerance by Risk Zone × Soil")
_zmt        = risk_result.get("zone_mukey_tolerance") or {}
_zmt_full   = _zmt.get("rows_full") or []
_soil_tol_available = bool(mupolygons) and bool(_zmt_full)

if not _soil_tol_available:
    st.caption("Soil-level tolerance unavailable this run.")
else:
    _flagged = _zmt.get("rows_flagged") or []   # already sorted by A/T descending
    _rolled  = _zmt.get("rolled_summary") or {"n_rows": 0, "overlap_acres": 0.0}

    def _round_half(x):
        return round(x * 2) / 2 if x is not None else np.nan

    # When "show all" is ON, sub-0.5-ac rows display their actual acreage rounded
    # to 2 decimals (kept numeric for Arrow) rather than a "<0.5" string, so the
    # Acres column stays numeric and tiny overlaps don't collapse to 0.0/0.5.
    def _tol_row(r, acres_2dp=False):
        return {
            "Risk Zone":     r["risk_zone"],
            "Soil (musym)":  r.get("musym") or r["mukey"],
            "Slope %":       r.get("mean_slope_pct"),                       # numeric
            "K":             r.get("K_mukey"),                             # numeric
            "T":             r["soil_T"],                                   # numeric
            "A/T":           (f"{r['a_over_t']:.1f}×" if r.get("a_over_t") is not None else ""),
            "Severity":      r.get("severity") or "",
            "Acres":         (round(r["overlap_acres"], 2) if acres_2dp
                              else _round_half(r["overlap_acres"])),       # numeric
            "A":             r["a_zone"],                                   # numeric (per-soil A_row)
        }

    _show_all = st.checkbox(
        "Show all zone×soil rows (including within tolerable limit)",
        value=False,
        key="soil_tol_show_all",
    )

    if _show_all:
        # Full set, sorted by A/T descending (None ratios last). rows_full is
        # already in this order; sort defensively in case that ever changes.
        _all_sorted = sorted(
            _zmt_full,
            key=lambda r: (r["a_over_t"] if r.get("a_over_t") is not None else -1.0),
            reverse=True,
        )
        _tol_df = pd.DataFrame([_tol_row(r, acres_2dp=True) for r in _all_sorted])
        st.dataframe(_tol_df, hide_index=True, use_container_width=True)
        st.caption(
            f"Showing all {len(_all_sorted)} zone–soil combination(s), sorted by A/T "
            "descending. Acres shown to 2 decimals; rows under 0.5 ac display their "
            "actual area."
        )
    elif _flagged:
        _tol_df = pd.DataFrame([_tol_row(r) for r in _flagged])
        st.dataframe(_tol_df, hide_index=True, use_container_width=True)
        if _rolled.get("n_rows"):
            st.caption(
                f"+ {_rolled['n_rows']} additional zone–soil combination(s) within tolerable limit."
            )
    else:
        st.success("All zones within tolerable limit for their soils.")
        if _rolled.get("n_rows"):
            st.caption(
                f"{_rolled['n_rows']} zone–soil combination(s) evaluated, all within tolerable limit."
            )
    st.caption(
        "A = modeled soil loss (R·K·LS·C) per soil map unit; A/T compares it to that "
        "soil's tolerance T. Acres rounded to the nearest 0.5 ac. Simplified RUSLE "
        "advisory estimate (±10 pt uncertainty) — not a substitute for a site-specific "
        "RUSLE2 run or official NRCS determination."
    )

# Hoist image date string — used in Section 4 and PDF call
_s_latest   = st.session_state.ndvi_scene_latest
_s_earliest = st.session_state.ndvi_scene_earliest
_s_count    = st.session_state.ndvi_scene_count
if _s_latest:
    if _s_count and _s_count > 1 and _s_earliest and _s_earliest != _s_latest:
        _image_date_str = (
            f"{_s_count} scenes composited: {_s_earliest} – {_s_latest}"
        )
    elif _s_count and _s_count == 1:
        _image_date_str = (
            f"1 scene: {_s_latest} — "
            f"⚠️ single scene, cloud risk elevated"
        )
    else:
        _image_date_str = f"Image date: {_s_latest}"
else:
    _image_date_str = "Upload date unknown"

# === SECTION 2: EROSION CONCERN + ADVISORY ===
badge_class = f"badge-{risk_result['concern_level'].lower()}"
st.markdown(
    f"### Erosion Concern: "
    f"<span class='{badge_class}'>{risk_result['concern_level']}</span>",
    unsafe_allow_html=True,
)

_latest = st.session_state.ndvi_scene_latest
_count  = st.session_state.ndvi_scene_count
if _latest:
    if _count and _count > 1 and _s_earliest and _s_earliest != _latest:
        _scene_label = (
            f"Latest flight: {_latest} "
            f"({_count} scenes composited: {_s_earliest} – {_latest})"
        )
    else:
        _scene_label = f"Flight date: {_latest}"
    st.caption(f"🛰️ Sentinel-2 image · {_scene_label} · via Google Earth Engine")
elif st.session_state.ndvi_date_from and st.session_state.ndvi_date_to:
    st.caption(
        f"🛰️ NDVI collected: {st.session_state.ndvi_date_from} – "
        f"{st.session_state.ndvi_date_to} via Sentinel-2 / Google Earth Engine"
    )

concern_colors = {"Low": "✅", "Moderate": "⚠️", "High": "🔴", "Critical": "🚨"}
icon = concern_colors.get(risk_result["concern_level"], "ℹ️")
st.info(f"{icon} **CoverMap Advisory:** {risk_result['recommendation']}")

# === SECTION 3: FIELD RISK ZONE SUMMARY ===
zone_summary = compute_ndvi_zone_summary(
    ndvi_array, ndvi_threshold=ndvi_threshold
)

st.subheader("📋 Cover Crop Stand — NDVI Zone Summary")
zone_summary_display = zone_summary.copy()
zone_summary_display = zone_summary_display.rename(columns={
    "zone":      "Zone",
    "percent":   "% of Field",
    "ndvi_mean": "NDVI Mean",
})

# Dynamic NDVI zone labels based on current threshold slider
ndvi_low_label  = f"Low Cover (NDVI < {ndvi_threshold:.2f})"
ndvi_mid_upper  = ndvi_threshold + 0.15
ndvi_mid_label  = f"Marginal (NDVI {ndvi_threshold:.2f}–{ndvi_mid_upper:.2f})"
ndvi_good_label = f"Good Cover (NDVI > {ndvi_mid_upper:.2f})"
zone_label_map = {
    "Low cover":                 ndvi_low_label,
    "Low cover — reseed target": ndvi_low_label,
    "Marginal stand":            ndvi_mid_label,
    "Marginal":                  ndvi_mid_label,
    "Good cover":                ndvi_good_label,
}
zone_summary_display["Zone"] = (
    zone_summary_display["Zone"]
    .map(zone_label_map)
    .fillna(zone_summary_display["Zone"])
)

# Add Acres column from percent × total acres
if "% of Field" in zone_summary_display.columns:
    _pct_col = "% of Field"
else:
    _pct_col = "percent"

zone_summary_display.insert(
    1,  # insert as second column, right after Zone
    "Acres",
    (
        zone_summary_display[_pct_col]
        .astype(float) / 100.0
        * _total_valid_acres
    ).round(1)
)

_total_row = pd.DataFrame([{
    "Zone":      "Total",
    "Acres":     round(_total_valid_acres, 1),
    _pct_col:    100.0,
    "NDVI Mean": np.nan,   # numeric column — NaN renders blank; "" breaks pyarrow
}])
zone_summary_display = pd.concat(
    [zone_summary_display, _total_row],
    ignore_index=True,
)

# Blank only non-numeric columns; leave numeric columns as float-with-NaN so
# pyarrow can serialize them (a "" in a numeric column raises ArrowInvalid).
# Selecting by "number" is stable across pandas 2/3 string-dtype changes.
_num_cols  = zone_summary_display.select_dtypes(include="number").columns
_fill_cols = [c for c in zone_summary_display.columns if c not in _num_cols]
zone_summary_display[_fill_cols] = zone_summary_display[_fill_cols].fillna("")

st.dataframe(zone_summary_display, hide_index=True, use_container_width=True)

# Soil-source + Phase-4 observability caption (read from existing risk_result
# fields; no table rendered here — the full tolerance table is Phase 5).
_zmt        = risk_result.get("zone_mukey_tolerance") or {}
_zmt_rows   = len(_zmt.get("rows_full") or [])
if not risk_result.get("soil_source_fallback", True) and soil_summary is not None:
    _k = soil_summary.get("k_factor")
    _t = soil_summary.get("t_value")
    _n = soil_summary.get("n_mukeys")
    _k_disp = f"{_k:.2f}" if isinstance(_k, (int, float)) else _k
    _t_disp = f"{_t:.1f}" if isinstance(_t, (int, float)) else _t
    st.caption(
        f"Soil source: area-weighted SDA SSURGO "
        f"(K={_k_disp}, T={_t_disp}, {_n} map unit(s)) · zone×soil rows: {_zmt_rows}"
    )
else:
    st.caption("Soil source: WSS fallback · zone×soil tolerance unavailable this run")

_chart_label_map = {
    "Low cover":  ndvi_low_label,
    "Marginal":   ndvi_mid_label,
    "Good cover": ndvi_good_label,
}
zone_summary_chart = zone_summary.copy()
zone_summary_chart["zone"] = (
    zone_summary_chart["zone"]
    .map(_chart_label_map)
    .fillna(zone_summary_chart["zone"])
)
zone_chart = build_zone_risk_chart(
    zone_summary_chart,
    ndvi_low_label=ndvi_low_label,
    ndvi_mid_label=ndvi_mid_label,
    ndvi_good_label=ndvi_good_label,
)
zone_chart.update_layout(
    plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#c9d1d9"
)
st.plotly_chart(zone_chart, width='stretch')

# Risk Index zone table (C×LS pixel distribution)
zone_counts  = risk_result.get("zone_counts", {})
total_pixels = sum(zone_counts.values())

if zone_counts and total_pixels > 0:
    acres_per_pixel = _acres_per_pixel

    risk_zone_rows = []
    risk_zone_config = [
        (4, "Critical Risk",  "#EF4444", "> 1.5"),
        (3, "High Risk",      "#F97316", "0.7–1.5"),
        (2, "Moderate Risk",  "#FACC15", "0.3–0.7"),
        (1, "Low Risk",       "#22C55E", "< 0.3"),
    ]
    for zone_val, label, _color, threshold in risk_zone_config:
        count = zone_counts.get(zone_val, 0)
        acres = count * acres_per_pixel
        pct   = count / total_pixels * 100
        risk_zone_rows.append({
            "Zone":       label,
            "C×LS Range": threshold,
            "Acres":      f"{acres:.1f}",
            "% of Field": f"{pct:.0f}%",
        })

    risk_zone_df = pd.DataFrame(risk_zone_rows)

    st.subheader("📊 Erosion Risk Zone Summary (C×LS)")
    st.dataframe(
        risk_zone_df,
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Risk Index = C-factor (from NDVI) × LS-factor "
        "(from slope). Unitless composite erosion "
        "vulnerability score. Critical > 1.5 · "
        "High 0.7–1.5 · Moderate 0.3–0.7 · Low < 0.3"
    )
else:
    st.info(
        "ℹ️ Risk Index zone distribution requires "
        "pixel-level C×LS computation. Ensure "
        "risk_zone_array is being passed to the "
        "scoring pipeline."
    )

# Erosion Reduction by Risk Zone
if _zone_erosion_summary:
    assert "mean_ls" in _zone_erosion_summary[0], (
        "mean_ls key missing from zone_erosion_summary — check _compute_zone_erosion_summary()"
    )
    st.subheader("📊 Erosion Reduction by Risk Zone")
    _lp_rows = []
    for _z in _zone_erosion_summary:
        _lp_rows.append({
            "Risk Zone":                    _z["zone_label"],
            "Zone Area (%)":                f"{_z['area_fraction']*100:.0f}%",
            "Mean Slope (%)":               f"{_z['mean_slope_pct']:.1f}%",
            "Mean NDVI":                    f"{_z['mean_ndvi']:.3f}",
            "C-factor":                     f"{_z['c_adj']:.3f}",
            "Mean LS":                      f"{_z['mean_ls']:.2f}",
            "Est. Soil Loss (t/ac/yr)":     f"{_z['a_current_zone']:.2f}" if _z["a_current_zone"] is not None else "—",
            "Est. Reduction (%)":           f"{_z['pct_reduction']:.0f}%" if _z["pct_reduction"] is not None else "—",
            "Est. Soil Saved (t/ac/yr)":    f"{_z['a_saved_zone']:.2f}" if _z["a_saved_zone"] is not None else "—",
        })
    _lp_rows.append({
        "Risk Zone":                    "Field (area-weighted)",
        "Zone Area (%)":                "100%",
        "Mean Slope (%)":               "—",
        "Mean NDVI":                    "—",
        "C-factor":                     "—",
        "Mean LS":                      "—",
        "Est. Soil Loss (t/ac/yr)":     f"{_a_current_weighted:.2f}" if _a_current_weighted is not None else "—",
        "Est. Reduction (%)":           f"{_pct_reduction_weighted:.1f}%" if _pct_reduction_weighted is not None else "—",
        "Est. Soil Saved (t/ac/yr)":    f"{_a_saved_weighted:.1f}" if _a_saved_weighted is not None else "—",
    })
    _lp_df = pd.DataFrame(_lp_rows)
    _n_data = len(_lp_rows) - 1

    def _style_lp_footer(row):
        if row.name == _n_data:
            return ["font-weight: bold; background-color: #1f2937"] * len(row)
        return [""] * len(row)

    st.dataframe(
        _lp_df.style.apply(_style_lp_footer, axis=1),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Reduction percentages reflect per-zone C-factor from the piecewise exponential NDVI model. "
        "Absolute soil loss differs by zone due to LS variation. ±10 pt uncertainty on reduction percentage."
    )

# === SECTION 4: COVER CROP STAND ASSESSMENT ===
st.subheader("📋 Cover Crop Stand Assessment — Satellite Documentation")

_ndvi_mean     = ndvi_stats["mean"]
_biomass_kgha  = max(0.0, (_ndvi_mean - 0.10) / 0.40 * 3500)
_biomass_lbac  = _biomass_kgha * 0.891
_biomass_low   = max(0, round(_biomass_lbac * 0.6 / 50) * 50)
_biomass_high  = round(_biomass_lbac * 1.4 / 50) * 50
_valid_px      = ndvi_array[
        (ndvi_array > 0.05) & ~np.isnan(ndvi_array)]
_pct_above_020 = pct_above_020(ndvi_array)
_valid_pct     = (_valid_px.size / _valid_px_count * 100) if _valid_px_count > 0 else 0.0

_valid_warning = None
if _valid_pct < 50:
    _valid_warning = (
        f"⚠️ Only {_valid_pct:.0f}% of field pixels returned valid NDVI values. "
        f"Results are unreliable — widen date range before using for documentation."
    )
elif _valid_pct < 75:
    _valid_warning = (
        f"⚠️ {_valid_pct:.0f}% valid pixels. Results may be affected by cloud cover. "
        f"Consider widening date range."
    )
if _valid_warning:
    st.warning(_valid_warning)

_cover_status = (
    f"✅ NDVI {_ndvi_mean:.3f} — cover crop confirmed"
    if _ndvi_mean > 0.20 else
    f"⚠️ NDVI {_ndvi_mean:.3f} — inadequate cover"
)
_ground_cover_status = (
    ("✅ " if is_good_cover(_pct_above_020) else "⚠️ ")
    + cover_status_line(_pct_above_020)
)

_eqip_rows = {
    "Cover crop present":    ("Sentinel-2 NDVI > 0.20",  _cover_status),
    "Field boundary":        ("Operator provided",        "📋 Verify against FSA CLU records"),
    "Image date":            ("GEE metadata",             f"{_image_date_str} | {_valid_pct:.0f}% valid pixels"),
    "Estimated biomass":     ("NDVI proxy",               f"~{_biomass_low}–{_biomass_high} lb/acre (±40% NDVI proxy)"),
    "30% ground cover":      ("NDVI threshold",           _ground_cover_status),
    "Valid pixels":          ("NDVI > 0.05 threshold",    f"{'✅' if _valid_pct >= 75 else '⚠️'} {_valid_pct:.0f}% valid pixels ({'reliable' if _valid_pct >= 75 else 'below 75% — verify date range'})"),
    "Seeding rate":          ("Field records required",   "📋 CCA to verify on-site"),
    "Species confirmation":  ("Field records required",   "📋 CCA to verify on-site"),
    "Termination date":      ("Not yet applicable",       "⏳ Pending — document at termination"),
    "Cooperator signature":  ("Physical form required",   "📋 Required for EQIP submission"),
}

_eqip_df = pd.DataFrame(
    [(req, src, stat) for req, (src, stat) in _eqip_rows.items()],
    columns=["Requirement", "Data Source", "Status"],
)
st.dataframe(_eqip_df, hide_index=True, use_container_width=True)
st.caption(
    "Remote sensing confirms spatial cover crop presence. "
    "Seeding rate, species, and termination compliance require CCA field verification "
    "per NRCS Practice Code 340."
)

# === SECTION 5: COVER CROP METRICS ===
st.subheader("📊 Field Level Results")
_soil_series = st.session_state.get("soil_series", "—") or "—"
_soil_kf     = st.session_state.get("soil_k_factor")
c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("NDVI Mean",      f"{ndvi_stats['mean']:.3f}")
c2.metric("NDVI Min",       f"{ndvi_stats['min']:.3f}")
c3.metric("NDVI Max",       f"{ndvi_stats['max']:.3f}")
c4.metric("Slope Mean (%)", f"{slope_stats['mean']:.1f}%")
c5.metric("C-Factor",       f"{risk_result['c_factor']:.3f}",
          help="RUSLE C-factor (residue-adjusted). Lower = better cover.")
c6.metric("Risk Index",     f"{risk_result['rusle_score']:.3f}",
          help="Unitless erosion risk index (C-factor × LS-factor).")
try:
    c7.metric("Soil K-Factor", f"{float(_soil_kf):.3f}",
              help=f"Soil series: {_soil_series} — K-factor from SSURGO")
except (TypeError, ValueError):
    c7.metric("Soil K-Factor", "N/A",
              help=f"Soil series: {_soil_series} — K-factor not returned from SSURGO")

_c_base = risk_result.get("c_factor_baseline", risk_result["c_factor"])
_c_pct  = int((_c_base - risk_result["c_factor"]) / _c_base * 100) if _c_base > 0 else 0
st.caption(
    f"C-Factor {risk_result['c_factor']:.3f} — {_c_pct}% reduction vs. no-cover baseline "
    f"({residue_system}). Exponential model, pre-calibration."
)

# Saturation (Signal 3) is surfaced with the other QC signals beneath the NDVI
# top box (see qc_signals block above), keeping all QC wording in one place.

# === SECTION 6: ESTIMATED SOIL LOSS ===
st.subheader("📊 Estimated Soil Loss vs. Soil Loss Tolerance")
_sl_result = risk_result.get("soil_loss")
if _sl_result and _sl_result.get("status_code") != "unavailable":
    _sl = _sl_result["soil_loss_tons_ac_yr"]
    _tv = _sl_result["t_value"]
    _rt = _sl_result["ratio_to_t"]
    _sc = _sl_result["status_code"]
    sl1, sl2, sl3 = st.columns(3)
    sl1.metric(
        "Est. Soil Loss",
        f"{_sl:.1f} t/ac/yr",
        help="A = R × K × LS × C (simplified RUSLE; P=1.0 assumed)",
    )
    sl2.metric(
        "Soil Loss Tolerance (T)",
        f"{_tv} t/ac/yr",
        help="NRCS tolerable soil loss limit for the dominant soil series",
    )
    sl3.metric(
        "Ratio to T",
        f"{_rt:.2f}×",
        delta="Within T" if _sc == "within_t" else "Over T",
        delta_color="normal" if _sc == "within_t" else "inverse",
    )
    _status_fn = {
        "within_t":   st.success,
        "near_t":     st.warning,
        "over_t":     st.error,
        "critical_t": st.error,
    }.get(_sc, st.info)
    _status_fn(f"**{_sl_result['conservation_status']}**")
    _dem_label = st.session_state.get("dem_source_label", "—")
    _r_note    = st.session_state.get("r_factor_note", "R=150 (default)")
    if st.session_state.get("r_factor_is_fallback"):
        st.caption(f"DEM: {_dem_label}")
        st.warning(f"⚠️ RUSLE R-factor: {_r_note}")
    else:
        st.caption(f"DEM: {_dem_label} · R: {_r_note}")
    st.caption(
        "⚠️ Simplified RUSLE estimate for advisory use only. "
        "Not a substitute for a site-specific RUSLE2 run or official NRCS determination."
    )
else:
    st.info(
        "Soil loss estimate unavailable — K-factor not returned from USDA "
        "Web Soil Survey for this field location."
    )

# === SECTION 7: GENERATE REPORT ===
st.subheader("📄 Generate Report")

# --- USDA CDL rotation: fetched once per boundary (auto, on field load) ---
# Prefills the Previous crop input below and is reused by the producer
# report's rotation table. The boundary fingerprint gates both the fetch and
# the reuse, and is set even on failure so a broken GEE session doesn't
# re-fire the fetch on every rerun.
_cdl_bkey = str([round(v, 6) for v in field_boundary.total_bounds])
if st.session_state.get("cdl_rotation_bkey") != _cdl_bkey and SENTINEL_AVAILABLE:
    try:
        with st.spinner("Fetching USDA CDL rotation history..."):
            st.session_state.cdl_rotation_rows = (
                get_cdl_rotation_rows(field_boundary) or None)
    except Exception:
        st.session_state.cdl_rotation_rows = None
    st.session_state.cdl_rotation_bkey = _cdl_bkey
_cdl_rotation = (
    st.session_state.get("cdl_rotation_rows")
    if st.session_state.get("cdl_rotation_bkey") == _cdl_bkey else None
)
_cdl_prev = confident_previous_crop(_cdl_rotation or [])
if (_cdl_prev and termination_date and season_for(termination_date)[0] == "Fall"
        and _cdl_prev["year"] != termination_date.year):
    _cdl_prev = None  # that was the summer before the one this cover followed
col_a, col_b, col_c = st.columns(3)
with col_a:
    _default_field_name = Path(boundary_file.name).stem if boundary_file else "North Field"
    pdf_field_name = st.text_input("Field name", value=_default_field_name)
with col_b:
    pdf_farm_name  = st.text_input("Farm name",  value="")
with col_c:
    pdf_county = st.text_input(
        "County",
        value=st.session_state.county_name or "",
        placeholder="e.g. Goodhue County, MN",
    )

col_e, col_f = st.columns(2)
with col_e:
    pdf_cca_name = st.text_input("CCA name", value="Stephen Zimmerman, CCA MS")
with col_f:
    pdf_previous_crop = st.text_input(
        "Previous crop (optional)",
        value=(_cdl_prev["crop"] if _cdl_prev else ""),
        placeholder="e.g. Corn, Soybeans",
        # A new field or season gets its own box, so a typed crop never carries over
        key="|".join([
            "previous_crop", _cdl_bkey,
            str(termination_date.year if termination_date else ""),
            _cdl_prev["crop"] if _cdl_prev else "",
        ]),
        help=(
            f"Auto-filled from USDA CDL {_cdl_prev['year']} "
            f"({_cdl_prev['crop']}, {_cdl_prev['pct']:.0f}% pixel share). "
            "Edit if incorrect."
            if _cdl_prev else
            "CDL could not confidently identify last season's crop "
            "(needs a ≥70% single-crop year) — enter manually."
        ),
    )

_pdf_kwargs = dict(
    field_name=pdf_field_name or "Field",
    farm_name=pdf_farm_name   or "",
    county=pdf_county         or "",
    ndvi_array=ndvi_array,
    slope_array=slope_percent,
    ndvi_stats=ndvi_stats,
    slope_stats=slope_stats,
    risk_result=risk_result,
    zone_summary=zone_summary,
    risk_zone_array=_risk_zone_preview,
    zone_counts=risk_result.get("zone_counts", {}),
    ndvi_threshold=ndvi_threshold,
    slope_threshold=slope_threshold,
    ndvi_date_from=st.session_state.ndvi_date_from,
    ndvi_date_to=st.session_state.ndvi_date_to,
    scoring_window_source=st.session_state.get("ndvi_window_source"),
    ndvi_scene_date=_image_date_str,
    dem_source=st.session_state.get("dem_source_label", "Iowa 3-meter Digital Elevation Model (Iowa DNR)"),
    termination_date=(termination_date.strftime("%B %d, %Y") if termination_date else None),
    cca_name=pdf_cca_name or "Stephen Zimmerman, CCA MS",
    previous_crop=pdf_previous_crop or None,
    soil_series=st.session_state.get("soil_series"),
    soil_k_factor=st.session_state.get("soil_k_factor"),
    residue_system=residue_system,
    soil_loss_result=risk_result.get("soil_loss"),
    r_factor=st.session_state.get("r_factor", 175.0),
    r_factor_note=st.session_state.get("r_factor_note"),
    acres_per_pixel=_acres_per_pixel,
    scene_count=st.session_state.ndvi_scene_count,
)

if SHOW_45Z_REPORT:
    col_cca, col_prod, col_sum, col_45z = st.columns(4)
else:
    col_cca, col_prod, col_sum = st.columns(3)

with col_cca:
    st.caption("Full documentation with EQIP checklist and CCA signature block.")
    if st.button("📋 CCA Report", use_container_width=True):
        with st.spinner("Generating CCA report..."):
            try:
                pdf_bytes = generate_field_report(**_pdf_kwargs)
                st.download_button(
                    label="⬇️ Download CCA Report PDF",
                    data=pdf_bytes,
                    file_name=f"CoverMap_CCA_{(pdf_field_name or 'Field').replace(' ','_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as pdf_exc:
                st.error(f"PDF generation failed: {pdf_exc}")

with col_prod:
    st.caption("Simplified field summary for sharing with producers.")
    if st.button("🌾 Producer Report", use_container_width=True):
        with st.spinner("Generating producer report..."):
            try:
                # YoY early-season NDVI chart (report-only). Reuse rows cached
                # for this boundary if available; otherwise fetch now via the
                # shared function. Failures (e.g. GEE not configured in upload
                # mode) just omit the chart section. CDL rotation rows were
                # already fetched per-boundary above (Previous-crop prefill).
                _yoy_rows = None
                _yoy_note = None
                if SENTINEL_AVAILABLE:
                    try:
                        _history = _history_cached(field_boundary, termination_date)
                        _yoy_rows = yoy_rows_from_history(_history)
                        _missing = [r["year"] for r in _history if r["mean_ndvi"] is None]
                        if not _yoy_rows:
                            _yoy_note = ("Year-over-year comparison unavailable: no usable "
                                         "cloud-free Sentinel-2 scenes in this window for any year.")
                        elif _missing:
                            _yoy_note = ("No usable cloud-free scenes in this window for: "
                                         + ", ".join(str(y) for y in _missing) + ".")
                    except Exception as _yoy_exc:
                        _yoy_note = f"Year-over-year comparison unavailable: {_yoy_exc}"
                if termination_date:
                    _yoy_label = (f"{termination_date - timedelta(days=20):%b %d} – "
                                  f"{termination_date:%b %d}")
                else:
                    _yoy_label = None
                pdf_bytes = generate_producer_report(
                    **_pdf_kwargs, yoy_rows=_yoy_rows, cdl_rotation=_cdl_rotation,
                    yoy_window_label=_yoy_label, yoy_note=_yoy_note)
                st.download_button(
                    label="⬇️ Download Producer Report PDF",
                    data=pdf_bytes,
                    file_name=f"CoverMap_Field_{(pdf_field_name or 'Field').replace(' ','_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as pdf_exc:
                st.error(f"PDF generation failed: {pdf_exc}")

with col_sum:
    st.caption("One-page spring or fall summary for the producer.")
    if st.button("🌾 Producer Summary", use_container_width=True,
                 disabled=termination_date is None):
        with st.spinner("Generating producer summary..."):
            try:
                _season, _season_year = season_for(termination_date)
                # CDL crop years behind the four history rows
                _first_crop = _season_year - (3 if _season == "Fall" else 4)
                _history, _cdl_rows = None, list(_cdl_rotation or [])
                if SENTINEL_AVAILABLE:
                    try:
                        init_gee_from_streamlit_secrets()
                        _history = _history_cached(field_boundary, termination_date)
                        _have = {r["year"] for r in _cdl_rows}
                        _need = [y for y in range(_first_crop, _season_year)
                                 if y not in _have]
                        if _need:
                            _geom = boundary_to_ee_geometry(field_boundary)
                            _cdl_rows += [get_cdl_classification(_geom, y) for y in _need]
                    except Exception as _hist_exc:
                        st.warning(f"Four-year history unavailable: {_hist_exc}")
                pdf_bytes = generate_producer_summary(
                    **_pdf_kwargs,
                    history_rows=_history,
                    season_year=_season_year,
                    jotform_url=_jotform_url(),
                    cdl_rotation=_cdl_rows,
                    ndvi_scene_from=st.session_state.ndvi_scene_earliest,
                    ndvi_scene_to=st.session_state.ndvi_scene_latest,
                    pixel_aspect=float(_pixel_aspect),
                    termination=termination_date,
                    scene_dates=st.session_state.get("ndvi_scene_dates"),
                )
                st.download_button(
                    label="⬇️ Download Producer Summary PDF",
                    data=pdf_bytes,
                    file_name=f"CoverMap_Summary_{(pdf_field_name or 'Field').replace(' ','_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as pdf_exc:
                st.error(f"PDF generation failed: {pdf_exc}")
    if termination_date is None:
        st.caption("Enter a cover crop termination date in the sidebar first.")
    else:
        _crop = pdf_previous_crop.strip()
        _residue_crop = next(
            (c for c in ("corn", "soybean")
             if residue_system.startswith(f"No-till {c}")), None)
        _season, _year = season_for(termination_date)
        if not _crop and _season == "Fall":
            st.warning(f"Previous crop is blank, so the summary will show no crop "
                       f"for Fall {_year}.")
        elif _crop and _residue_crop and _residue_crop not in _crop.lower():
            st.warning(f"Previous crop is “{_crop}” but the sidebar residue system is "
                       f"“{residue_system}”. The erosion numbers use the residue system.")

if SHOW_45Z_REPORT:
    with col_45z:
        st.caption(
            "Verifier-facing 45Z package (§ 2100.052(c)) with fillable producer "
            "§ 2100.052(b) records."
        )
        if st.button("✅ 45Z Verification Report", use_container_width=True):
            with st.spinner("Generating 45Z verification package..."):
                try:
                    # Producer § 2100.052(b) fields are fillable in the PDF itself
                    # (decision: not Streamlit inputs) — pass an empty dict here.
                    # scene_count is already in _pdf_kwargs (shared across reports).
                    pdf_bytes = generate_45z_verification_report(
                        **_pdf_kwargs,
                        producer_inputs={},
                        ndvi_scene_from=st.session_state.ndvi_scene_earliest,
                        ndvi_scene_to=st.session_state.ndvi_scene_latest,
                        valid_pixel_fraction=_valid_pct,
                    )
                    _rid = (
                        f"{(pdf_farm_name or 'Farm').replace(' ','_')}-"
                        f"{(pdf_field_name or 'Field').replace(' ','_')}"
                    )
                    st.download_button(
                        label="⬇️ Download 45Z Verification PDF",
                        data=pdf_bytes,
                        file_name=f"CoverMap_45Z_{_rid}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as pdf_exc:
                    st.error(f"PDF generation failed: {pdf_exc}")

st.markdown("**GIS Export**")
_shp_zip = None
try:
    _shp_zip = export_risk_zones_shp(
        risk_zone_array=_risk_zone_preview,
        transform=ndvi_transform,
        crs=ndvi_profile.get("crs"),
        field_name=pdf_field_name or "field",
    )
except Exception as _shp_exc:
    st.warning(f"Risk zone shapefile export failed: {_shp_exc}")

if _shp_zip:
    _shp_filename = f"{(pdf_field_name or 'field').replace(' ', '_')}_erosion_risk_zones.zip"
    st.download_button(
        label="⬇️ Download Risk Zone SHP",
        data=_shp_zip,
        file_name=_shp_filename,
        mime="application/zip",
        use_container_width=True,
    )
else:
    st.warning("No valid risk zone pixels found — shapefile not available.")

st.divider()
st.caption(
    "CoverMap · Stephen Zimmerman CCA MS · Ankeny IA · "
    "Sentinel-2 via Google Earth Engine · Iowa RUSLE C-factor calibration"
)