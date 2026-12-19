import re
import zlib

import numpy as np

from src.report_generator import generate_producer_summary
from src.scoring import score_erosion_concern

NO_TILL_SOY = "No-till soybeans (moderate residue — fragile)"


def _fixture(ndvi_level=0.32, **overrides):
    """Patton Hills-like field: irregular ~40 ac with a slope gradient."""
    rng = np.random.default_rng(1)
    ndvi = (ndvi_level + rng.normal(0, 0.03, (45, 60))).astype(np.float32)
    ndvi[:8, :15] = np.nan
    slope = np.tile(np.linspace(1, 16, 60), (45, 1))
    slope[np.isnan(ndvi)] = np.nan
    risk = score_erosion_concern(
        ndvi_stats={"mean": float(np.nanmean(ndvi))},
        slope_stats={"mean": float(np.nanmean(slope))},
        residue_system=NO_TILL_SOY,
        ndvi_array=ndvi, slope_array=slope, k_factor=0.37,
    )
    kwargs = dict(
        field_name="Patton Hills", county="Shelby County, IA",
        ndvi_array=ndvi, risk_result=risk, risk_zone_array=risk["zone_array"],
        season_year=2026, previous_crop="Soybeans", residue_system=NO_TILL_SOY,
        scene_count=9, ndvi_scene_from="Nov 01, 2026", ndvi_scene_to="Nov 20, 2026",
        cdl_rotation=[{"year": 2025, "label": "Corn", "dominant_class": "Corn",
                       "dominant_pct": 98.0}],
        history_rows=[
            {"year": 2023, "mean_ndvi": None, "pct_above_020": None, "scenes": 0},
            {"year": 2024, "mean_ndvi": 0.18, "pct_above_020": 22.0, "scenes": 4},
            {"year": 2025, "mean_ndvi": 0.17, "pct_above_020": 13.0, "scenes": 5},
            {"year": 2026, "mean_ndvi": 0.323, "pct_above_020": 100.0, "scenes": 9},
        ],
        farm_name="ignored extra kwarg",
    )
    kwargs.update(overrides)
    return kwargs


def _page_count(pdf):
    return len(re.findall(rb"/Type\s*/Page\b", pdf))


def _page_text(pdf):
    """Decode the content streams (ReportLab: ASCII85 + Flate)."""
    import base64

    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        data = raw.strip()
        try:
            if data.endswith(b"~>"):
                data = base64.a85decode(data[:-2])
            out.append(zlib.decompress(data))
        except (ValueError, zlib.error):
            continue
    return b"\n".join(t for t in out if b" Tf" in t)


def _drawn_font_sizes(pdf):
    """Font size in effect at every text-showing operator."""
    size, sizes = None, []
    for tf, show in re.findall(rb"/F\d+ ([\d.]+) Tf|(\) Tj)", _page_text(pdf)):
        if tf:
            size = float(tf)
        elif show:
            sizes.append(size)
    return sizes


def test_one_page_and_minimum_font():
    pdf = generate_producer_summary(**_fixture())
    assert _page_count(pdf) == 1
    sizes = _drawn_font_sizes(pdf)
    assert sizes and min(sizes) >= 14


def test_one_page_with_long_wording():
    pdf = generate_producer_summary(**_fixture(
        ndvi_level=0.12,
        field_name="North Quarter Home Farm West of the Creek",
        previous_crop="Seed corn followed by oats",
        history_rows=None,
    ))
    assert _page_count(pdf) == 1


def test_cca_and_producer_reports_still_build():
    from src.report_generator import generate_field_report, generate_producer_report
    from src.scoring import compute_ndvi_zone_summary

    k = _fixture()
    ndvi, risk = k["ndvi_array"], k["risk_result"]
    slope = np.where(np.isnan(ndvi), np.nan, 6.0)
    common = dict(
        field_name="Patton Hills", farm_name="", county="Shelby",
        ndvi_array=ndvi, slope_array=slope,
        ndvi_stats={"mean": 0.32, "min": 0.2, "max": 0.4},
        slope_stats={"mean": 6.0, "min": 1.0, "max": 16.0},
        risk_result=risk, zone_summary=compute_ndvi_zone_summary(ndvi),
        risk_zone_array=risk["zone_array"], zone_counts=risk["zone_counts"],
    )
    for build in (generate_field_report, generate_producer_report):
        pdf = build(**common)
        assert pdf is not None and pdf.startswith(b"%PDF")


def test_current_fall_crop_is_only_what_was_entered():
    from src.report_generator import _ps_history_crop

    cdl = [{"year": 2025, "label": "Corn", "dominant_class": "Corn", "dominant_pct": 98.0}]
    assert _ps_history_crop(2026, 2026, "Soybeans", cdl) == "Soybeans"
    assert _ps_history_crop(2026, 2026, None, cdl) == "—"
    assert _ps_history_crop(2025, 2026, "Soybeans", cdl) == "Corn"


def test_spring_crop_rows_use_prior_year_cdl():
    from src.report_generator import _ps_history_crop

    cdl = [
        {"year": 2025, "label": "Corn", "dominant_class": "Corn", "dominant_pct": 98.0},
        {"year": 2024, "label": "Soybeans", "dominant_class": "Soybeans", "dominant_pct": 97.0},
    ]
    assert _ps_history_crop(2026, 2026, None, cdl, "Spring") == "Corn"
    assert _ps_history_crop(2025, 2026, None, cdl, "Spring") == "Soybeans"
    assert _ps_history_crop(2026, 2026, "Corn silage", cdl, "Spring") == "Corn silage"
    assert _ps_history_crop(2025, 2026, None, cdl, "Fall") == "Corn"


def test_season_for():
    from datetime import date
    from src.field_messages import season_for

    assert season_for(date(2026, 5, 1)) == ("Spring", 2026)
    assert season_for(date(2026, 7, 31)) == ("Spring", 2026)
    assert season_for(date(2026, 8, 1)) == ("Fall", 2026)


def test_spring_summary_wording():
    from datetime import date

    pdf = generate_producer_summary(**_fixture(
        termination=date(2026, 5, 1), scene_dates=1,
        ndvi_scene_from="Apr 18, 2026", ndvi_scene_to="Apr 18, 2026",
        scene_count=3, previous_crop=None,
    ))
    assert _page_count(pdf) == 1
    text = _page_text(pdf)
    assert b"Spring 2026" in text and b"Fall" not in text
    assert b"this spring" in text
    assert b"Terminated May" in text
    assert b"3 clear images from 1 date" in text
    assert min(_drawn_font_sizes(pdf)) >= 14
