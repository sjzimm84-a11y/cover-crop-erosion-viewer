import inspect
from pathlib import Path

import numpy as np
import pytest

from src.field_messages import (
    cover_status_line,
    cover_tier,
    field_message,
    flight_days_label,
    pct_above_020,
    weighted_reduction_pct,
)


@pytest.mark.parametrize("pct, tier", [
    (100, "uniform"), (75.1, "uniform"),
    (75, "adequate"), (50, "adequate"),
    (49.9, "patchy"), (25, "patchy"),
    (24.9, "sparse"), (0, "sparse"),
])
def test_cover_tier_boundaries(pct, tier):
    assert cover_tier(pct)[0] == tier


def test_status_line():
    assert cover_status_line(60) == "60% of field NDVI > 0.20 — Adequate cover extent"


def test_critical_thin():
    assert field_message("Critical", 30, 4.25, 9, 22) == (
        "Cover crop establishment is low on high-risk slope units. 4.2 ac are in High "
        "or Critical erosion risk. Estimated erosion reduction: 22%.")


@pytest.mark.parametrize("concern", ["Critical", "High"])
def test_critical_or_high_good(concern):
    assert field_message(concern, 80, 3.0, 9, 55) == (
        "The cover crop is established, but 3.0 ac on the steepest slope units remain "
        "in High or Critical erosion risk. Estimated erosion reduction: 55%.")


def test_high_thin():
    assert field_message("High", 49, 3.0, 9, 10) == (
        "Establishment is marginal on steeper slope units. Erosion protection is likely "
        "insufficient on 3.0 ac of High and Critical ground. "
        "Estimated erosion reduction: 10%.")


@pytest.mark.parametrize("pct", [10, 90])
def test_moderate_any_cover(pct):
    assert field_message("Moderate", pct, 1, 7.5, 30) == (
        "The stand is variable across slope positions. 7.5 ac show moderate or higher "
        "erosion risk. Estimated erosion reduction: 30%.")


def test_regression_patton_hills_2025_low_thin():
    msg = field_message("Low", 13, 0.0, 1.0, 0.8)
    assert msg.startswith("Little active cover crop growth detected (13% of field NDVI > 0.20).")
    assert "adequate" not in msg
    assert msg.endswith("Estimated erosion reduction: 1%.")


def test_regression_patton_hills_2026_low_good():
    assert field_message("Low", 100, 0.0, 0.0, 60) == (
        "Cover crop establishment is adequate for current slope conditions. "
        "Estimated erosion reduction: 60% compared with no cover.")


@pytest.mark.parametrize("concern, pct", [
    ("Critical", 10), ("Critical", 90), ("High", 10),
    ("Moderate", 10), ("Low", 90), ("Low", 10),
])
def test_no_reduction_drops_last_sentence(concern, pct):
    msg = field_message(concern, pct, 1, 2, None)
    assert "erosion reduction" not in msg
    assert msg.endswith(".")


def test_pct_above_020_ignores_nan_and_invalid_pixels():
    arr = np.array([np.nan, 0.01, 0.10, 0.30, 0.40])
    assert pct_above_020(arr) == pytest.approx(200 / 3)


def test_weighted_reduction():
    zes = [
        {"a_saved_zone": 2.0, "a_baseline_zone": 4.0, "area_fraction": 0.5},
        {"a_saved_zone": 0.0, "a_baseline_zone": 4.0, "area_fraction": 0.5},
    ]
    assert weighted_reduction_pct(zes) == pytest.approx(25.0)
    assert weighted_reduction_pct([]) is None


def test_removed_phrases_stay_removed():
    from src import report_generator as rg

    app_src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    sources = [
        app_src,
        inspect.getsource(rg.generate_producer_report),
        inspect.getsource(rg.generate_producer_summary),
    ]
    for src in sources:
        for phrase in ("field verification recommended", "before termination"):
            assert phrase not in src.lower()


def test_flight_days_label():
    from datetime import date

    days = [date(2026, 11, 9), date(2026, 11, 14), date(2026, 11, 19)]
    assert flight_days_label(days) == "3 clear flights: Nov 9, Nov 14, Nov 19, 2026"
    assert flight_days_label(days[:1]) == "1 clear flight: Nov 9, 2026"


def test_single_flight_warning_counts_days_not_images():
    from src.qc_utils import SINGLE_FLIGHT_TEXT, SINGLE_SCENE_TEXT, qc_signals

    arr = np.full((2, 2), 0.3)
    assert qc_signals(arr, scene_count=3, flight_count=1)["single_scene"] == SINGLE_FLIGHT_TEXT
    assert qc_signals(arr, scene_count=9, flight_count=3)["single_scene"] is None
    assert qc_signals(arr, scene_count=1)["single_scene"] == SINGLE_SCENE_TEXT
