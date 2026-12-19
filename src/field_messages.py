"""
field_messages.py
-----------------
Single source of truth for advisory and cover-status wording. The app, the CCA
report, the Producer Report and the Producer Summary all call into this module.

Wording only — no scoring math, thresholds or zone breaks live here.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.qc_utils import VALID_NDVI_FLOOR

COVER_NDVI = 0.20

_GOOD_TIERS = ("uniform", "adequate")


def pct_above_020(ndvi_array: np.ndarray) -> float:
    """Percent of valid field pixels (NDVI > 0.05) with NDVI > 0.20."""
    valid = ndvi_array[ndvi_array > VALID_NDVI_FLOOR]  # NaN compares False
    if valid.size == 0:
        return 0.0
    return float(np.sum(valid > COVER_NDVI) / valid.size * 100)


def season_for(termination_date) -> Tuple[str, int]:
    """("Fall" | "Spring", year) of the cover crop evaluated at termination_date.

    August to December is fall; January to July is spring of the same year.
    """
    return ("Fall" if termination_date.month >= 8 else "Spring"), termination_date.year


def flight_days_label(flight_dates) -> str:
    """"3 clear flights: Nov 9, Nov 14, Nov 19, 2026" from sorted dates."""
    n = len(flight_dates)
    days = ", ".join(f"{d:%b} {d.day}" for d in flight_dates)
    return f"{n} clear flight{'s' if n != 1 else ''}: {days}, {flight_dates[-1].year}"


def cover_tier(pct_above: float) -> Tuple[str, str]:
    """(tier, label) for the percent of field with NDVI > 0.20."""
    if pct_above > 75:
        return "uniform", "Uniform cover"
    if pct_above >= 50:
        return "adequate", "Adequate cover extent"
    if pct_above >= 25:
        return "patchy", "Patchy cover"
    return "sparse", "Sparse cover, little active growth"


def is_good_cover(pct_above: float) -> bool:
    return cover_tier(pct_above)[0] in _GOOD_TIERS


def cover_status_line(pct_above: float) -> str:
    return f"{pct_above:.0f}% of field NDVI > 0.20 — {cover_tier(pct_above)[1]}"


def weighted_reduction_pct(zone_erosion_summary: List[Dict[str, Any]]) -> Optional[float]:
    """Area-weighted estimated erosion reduction (%), or None if unavailable."""
    saved = [z["a_saved_zone"] * z["area_fraction"]
             for z in zone_erosion_summary or [] if z.get("a_saved_zone") is not None]
    base = [z["a_baseline_zone"] * z["area_fraction"]
            for z in zone_erosion_summary or [] if z.get("a_baseline_zone") is not None]
    if not saved or not base or not sum(base):
        return None
    return sum(saved) / sum(base) * 100


def field_message(
    concern: str,
    pct_above: float,
    hc_ac: float,
    mhc_ac: float,
    reduction_pct: Optional[float],
) -> str:
    """
    Advisory sentence for one field. Evaluated top-down, first match wins.

    hc_ac  : High + Critical acres
    mhc_ac : Moderate + High + Critical acres
    """
    good = is_good_cover(pct_above)
    closing = None
    if reduction_pct is not None:
        closing = f"Estimated erosion reduction: {reduction_pct:.0f}%."

    if concern == "Critical" and not good:
        body = ("Cover crop establishment is low on high-risk slope units. "
                f"{hc_ac:.1f} ac are in High or Critical erosion risk.")
    elif concern in ("Critical", "High") and good:
        body = (f"The cover crop is established, but {hc_ac:.1f} ac on the steepest "
                "slope units remain in High or Critical erosion risk.")
    elif concern == "High":
        body = ("Establishment is marginal on steeper slope units. Erosion protection "
                f"is likely insufficient on {hc_ac:.1f} ac of High and Critical ground.")
    elif concern == "Moderate":
        body = ("The stand is variable across slope positions. "
                f"{mhc_ac:.1f} ac show moderate or higher erosion risk.")
    elif good:
        body = "Cover crop establishment is adequate for current slope conditions."
        if closing:
            closing = (f"Estimated erosion reduction: {reduction_pct:.0f}% "
                       "compared with no cover.")
    else:
        body = (f"Little active cover crop growth detected ({pct_above:.0f}% of field "
                "NDVI > 0.20). Erosion risk is Low for current slope and residue "
                "conditions.")

    return f"{body} {closing}" if closing else body
