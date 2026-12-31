"""
Massena end-to-end multi-node LMP and volatility analysis for Spyder.

Run this single file in Spyder (F5). It downloads a symmetric three-year
window around the May 2018 treatment convention and leaves all data and model
results in Spyder's Variable Explorer. No companion file is required.

This remaster replaces effect-driven node selection with an ex ante hierarchy
based on NYISO P-19 names, coordinates, electrical roles, and historical
coverage.  ``SITHE___MASSENA`` is the primary proxy when it meets the declared
coverage threshold.  ``ALCOA___DSASP``, ``HQ_GEN_CEDARS``, and
``ST LAWRENCE____`` are retained as distinct local robustness series.
``ALCOA_RYNLDS___DRP`` is downloaded only to document that it is an exact
price alias of ``ALCOA___DSASP`` rather than an independent comparison node.

Core outputs:

    lmp_hourly_df          Long-form NYISO hourly LMPs for NORTH and every
                           prespecified Massena-area candidate.
    weather_hourly_df      NOAA Massena airport hourly weather.
    analysis_df            Original hourly LMP + NOAA analysis panel.
    fundamentals_daily_df  Henry Hub and Coin Metrics daily fundamentals.
    analysis_enriched_df   Hourly panel with gas and mining economics.
    daily_analysis_df      Daily mean/median robustness panel.
    node_coverage_df       Pre/post coverage for every requested NYISO series.
    node_probe_df          Annual July-day coverage checks for local nodes.
    api_usage_df           GridStatus.io row-quota checks during the run.
    descriptive_df        Pre/post descriptive statistics by price outcome.
    model_coefficients_df  HAC/Newey-West regression coefficients.
    model_results          Baseline fitted statsmodels result objects.
    robustness_coefficients_df
                           Gas, hashprice, BTC-price benchmark, winsorized,
                           and daily robustness-model coefficients.
    robustness_key_results_df
                           Treatment, gas, BTC, and hashprice terms.
    window_sensitivity_df  One-, two-, and three-year estimates.
    placebo_results_df     Actual and pseudo-cutoff estimates.
    event_study_coefficients_df
                           Monthly event-time coefficients.
    mining_economics_daily_df
                           Subsidy, fees, block revenue, hashprice, energy per
                           block, break-even electricity prices, and margins.
    candidate_basis_hourly_df
                           Long-form hourly LMP and node-minus-NORTH basis for
                           every historically available local candidate.
    candidate_node_comparison_df
                           Pairwise exact-match, correlation, and difference
                           diagnostics used to identify duplicate price series.
    candidate_mean_effects_df
                           Prespecified mean-basis ITS estimates for every
                           independent local candidate.
    variance_summary_df    Pre/post variance, standard deviation, MAD, IQR,
                           skewness, kurtosis, and tail quantiles.
    variance_tests_df      Residual Brown-Forsythe tests and week-block-
                           bootstrap variance ratios with confidence intervals.
    daily_volatility_df    Daily realized conditional variance, volatility,
                           robust dispersion, and directional semivariance.
    volatility_its_coefficients_df
                           HAC estimates of immediate and slope changes in log
                           daily variance, downside variance, and upside variance.
    tail_risk_results_df   Changes in exceedance rates at thresholds fixed from
                           each series' pre-treatment distribution.
    volatility_figure      Candidate mean-basis and volatility diagnostics.
    download_status_df     Chunk-level download diagnostics.
    lmp_source_used        "gridstatusio" or "nyiso_https".

No CSV, Parquet, or other data file is exported.  The DataFrames remain in
memory so they can be inspected and manipulated directly in Spyder.  Rerunning
the file therefore downloads the data again.

Important interpretation:

* NYISO publishes load-zone prices and prices at generator interconnection
  points.  It does not publish a price for every individual load bus.
* None of the public generator/resource points has been proven to be
  Coinmint's exact retail settlement point.
* Node inclusion is fixed from metadata and coverage before effects are
  estimated.  Nodes are never selected for having a significant mean or
  variance result.
* NORTH remains the relevant public load-zone benchmark.  The local-node-minus-
  NORTH basis is useful for isolating local loss/congestion differences.
* The interrupted-time-series and event-study models remain descriptive rather
  than final causal estimates.
* Henry Hub is a public fuel-cost proxy, not delivered Northeast gas cost.
* Hashprice is the preferred external mining-profitability mechanism. It
  combines price, issuance, fees, and network hash rate. Simple log BTC price
  is retained only as a nested benchmark.
* Mining margins that subtract focal LMP are descriptive only and never enter
  an LMP regression, avoiding mechanical endogeneity.

Install the modeling dependency once into the SAME Python environment used by
Spyder:

    python -m pip install --upgrade statsmodels scipy

The ``gridstatusio`` package is optional when ``lmp_source="auto"`` and is only
needed for the hosted route:

    python -m pip install --upgrade gridstatusio

The default ``lmp_source="auto"`` first checks the hosted ``gridstatusio``
allowance using GRIDSTATUS_API_KEY.  If the package, key, or row allowance is
unavailable, it automatically downloads the same integrated hourly files from
NYISO's public HTTPS ZIP archive.  This avoids the legacy port-80 route that can
time out on some networks.  NOAA's NCEI Access Data Service does not require an
API token here.

The hosted route requires enough allowance for NORTH plus every candidate,
because cross-node robustness is part of the design.  The public-archive route
has no hosted row quota; each monthly generator ZIP already contains every
generator point, so retaining the expanded candidate list adds essentially no
network cost.  Nothing is exported: ZIP contents are parsed in memory and
discarded after each month.

Primary data documentation:

    NYISO generator list (P-19):
        https://mis.nyiso.com/public/htm/generator/generator.htm
    NYISO LBMP archive index:
        https://mis.nyiso.com/
    GridStatus.io NYISO hourly real-time LMP dataset:
        https://www.gridstatus.io/datasets/nyiso_lmp_real_time_hourly
    GridStatus.io Python client:
        https://pypi.org/project/gridstatusio/
    NOAA NCEI Access Data Service:
        https://www.ncei.noaa.gov/access/services/data/v1
    EIA Henry Hub daily series through FRED:
        https://fred.stlouisfed.org/series/DHHNGSP
    Coin Metrics community data archive:
        https://github.com/coinmetrics/data
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from io import BytesIO
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd


# =============================================================================
# USER SETTINGS
# =============================================================================


@dataclass(frozen=True)
class StudyConfig:
    site_name: str = "Coinmint Massena"
    treatment_date_local: str = "2018-05-01"
    years_each_side: int = 3
    timezone: str = "America/New_York"

    # Public NYISO load-zone benchmark.
    zone_location: str = "NORTH"

    # "auto" uses GridStatus.io when its reported allowance can cover the
    # complete hosted pull; otherwise it switches to NYISO's public HTTPS ZIPs.
    # Use "gridstatusio" or "nyiso_https" to force either route.
    lmp_source: str = "auto"
    gridstatus_dataset: str = "nyiso_lmp_real_time_hourly"
    gridstatus_query_limit: int = 10_000
    gridstatus_quota_buffer: int = 2_000

    # Multi-node inference requires the full candidate set. In automatic mode,
    # insufficient hosted quota triggers the public NYISO HTTPS archive.
    download_all_candidate_nodes: bool = True

    # Ex ante selection order. Coverage may disqualify a node, but estimated
    # mean or volatility effects never influence selection.
    primary_node_priority: tuple[str, ...] = (
        "SITHE___MASSENA",
        "ALCOA___DSASP",
        "HQ_GEN_CEDARS",
        "ST LAWRENCE____",
    )

    # Public generator/resource points from NYISO P-19. The final item is
    # retained only as a known alias diagnostic and is not treated as a donor.
    generator_locations: tuple[str, ...] = (
        "SITHE___MASSENA",
        "ALCOA___DSASP",
        "HQ_GEN_CEDARS",
        "ST LAWRENCE____",
        "ALCOA_RYNLDS___DRP",
    )

    alias_locations: tuple[str, ...] = ("ALCOA_RYNLDS___DRP",)

    # A node must clear this pre/post coverage threshold before the fixed
    # priority order is applied. This is a data-quality screen, not effect-
    # based selection.
    preferred_min_node_coverage: float = 0.80

    noaa_station: str = "72622394725"
    noaa_station_name: str = "Massena International Airport"

    # One week of hourly autocorrelation for Newey-West/HAC standard errors.
    hac_max_lags: int = 168

    # Daily external fundamentals and robustness settings.
    fred_gas_series: str = "DHHNGSP"
    ccgt_heat_rate_mmbtu_per_mwh: float = 7.5
    gas_heat_rate_scenarios: tuple[float, ...] = (7.0, 7.5, 10.0)
    gas_calendar_fill_limit_days: int = 7
    daily_hac_max_lags: int = 30
    winsor_tail_shares: tuple[float, ...] = (0.005, 0.01)
    robustness_window_years: tuple[int, ...] = (1, 2, 3)
    placebo_spacing_months: int = 6
    placebo_window_years: int = 1

    # Hardware scenarios are not assertions about Coinmint's actual fleet.
    # They translate hashprice into energy-only break-even electricity prices.
    asic_efficiency_j_per_th: tuple[float, ...] = (30.0, 60.0, 100.0)
    btc_halving_dates: tuple[str, ...] = ("2016-07-09", "2020-05-11")

    # Conditional-volatility and tail-risk settings.
    minimum_daily_price_hours: int = 18
    variance_bootstrap_draws: int = 2_000
    variance_bootstrap_block_days: int = 7
    variance_random_seed: int = 20_260_829
    volatility_log_epsilon: float = 1e-8
    tail_probabilities: tuple[float, ...] = (0.01, 0.05, 0.95, 0.99)


CONFIG = StudyConfig()

# Set False to verify download/merge behavior before installing statsmodels.
RUN_REGRESSION = True

# Shows an interactive diagnostic figure in Spyder; it is not saved to disk.
MAKE_PLOT = True
MAKE_ROBUSTNESS_PLOT = True

NOAA_API_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
NYISO_ARCHIVE_BASE_URL = "https://mis.nyiso.com/public/csv/rtlbmp"
FRED_GRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
COINMETRICS_BTC_CSV_URL = (
    "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
)
BAD_NOAA_QUALITY_FLAGS = {"2", "3", "6", "7"}
STATUS_ROWS: list[dict[str, object]] = []
API_USAGE_ROWS: list[dict[str, object]] = []


# This object is intentionally global so it is also visible in Spyder.
massena_node_candidates_df = pd.DataFrame(
    [
        {
            "location": "SITHE___MASSENA",
            "ptid_from_current_p19": 23902,
            "resource_description": "Massena-labelled generator/resource point",
            "latitude": 44.939156,
            "longitude": -74.875032,
            "distance_from_alcoa_dsasp_km": 2.251,
            "subzone": "NMPC NORTH",
            "zone": "NORTH",
            "analysis_role": "primary local nodal proxy",
            "independent_candidate": True,
            "selection_priority": 0,
            "archive_probe": "744 July hours in every year 2015-2020",
        },
        {
            "location": "ALCOA___DSASP",
            "ptid_from_current_p19": 323711,
            "resource_description": "Demand-side ancillary-service resource",
            "latitude": 44.954452,
            "longitude": -74.893775,
            "distance_from_alcoa_dsasp_km": 0.000,
            "subzone": "NYPA NORTH",
            "zone": "NORTH",
            "analysis_role": "facility-adjacent robustness proxy",
            "independent_candidate": True,
            "selection_priority": 1,
            "archive_probe": "744 July hours in every year 2015-2020",
        },
        {
            "location": "HQ_GEN_CEDARS",
            "ptid_from_current_p19": 23644,
            "resource_description": "Cedars-labelled generator/resource point",
            "latitude": 44.955078,
            "longitude": -74.861677,
            "distance_from_alcoa_dsasp_km": 2.527,
            "subzone": "NMPC NORTH",
            "zone": "NORTH",
            "analysis_role": "Cedars-area robustness proxy",
            "independent_candidate": True,
            "selection_priority": 2,
            "archive_probe": "744 July hours in every year 2015-2020",
        },
        {
            "location": "ST LAWRENCE____",
            "ptid_from_current_p19": 23600,
            "resource_description": (
                "St. Lawrence-labelled generator/resource point"
            ),
            "latitude": 45.004536,
            "longitude": -74.804780,
            "distance_from_alcoa_dsasp_km": 8.945,
            "subzone": "NYPA NORTH",
            "zone": "NORTH",
            "analysis_role": "St. Lawrence-area robustness proxy",
            "independent_candidate": True,
            "selection_priority": 3,
            "archive_probe": "744 July hours in every year 2015-2020",
        },
        {
            "location": "ALCOA_RYNLDS___DRP",
            "ptid_from_current_p19": 24188,
            "resource_description": "Alcoa Reynolds demand-response resource",
            "latitude": 44.939156,
            "longitude": -74.875032,
            "distance_from_alcoa_dsasp_km": 2.251,
            "subzone": "NYPA NORTH",
            "zone": "NORTH",
            "analysis_role": "alias diagnostic only",
            "independent_candidate": False,
            "selection_priority": 99,
            "archive_probe": (
                "744 July hours in every year 2015-2020; exact price alias "
                "of ALCOA___DSASP in the completed six-year pull"
            ),
        },
    ]
)


# =============================================================================
# GENERAL HELPERS
# =============================================================================


def record_status(
    source: str,
    chunk: str,
    status: str,
    rows: int = 0,
    message: str = "",
) -> None:
    """Append a status row and print a compact progress message."""
    row = {
        "source": source,
        "chunk": chunk,
        "status": status,
        "rows": int(rows),
        "message": str(message)[:2000],
    }
    STATUS_ROWS.append(row)
    print(
        f"{source:<8} | {chunk:<23} | {status:<8} | "
        f"{int(rows):>9,} retained rows"
    )
    if message:
        print(f"           {str(message)[:500]}")


def localize_midnight(date_text: str, timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(date_text).normalize()
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(timezone)
    return timestamp.tz_convert(timezone)


def study_window(
    config: StudyConfig,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    treatment_local = localize_midnight(
        config.treatment_date_local,
        config.timezone,
    )
    start_local = treatment_local - pd.DateOffset(
        years=config.years_each_side,
    )
    end_local = treatment_local + pd.DateOffset(
        years=config.years_each_side,
    )
    return start_local, treatment_local, end_local


def validate_study_window(
    start_local: pd.Timestamp,
    treatment_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> None:
    if not start_local < treatment_local < end_local:
        raise ValueError("Study dates must satisfy start < treatment < end.")
    if end_local.tz_convert("UTC") > pd.Timestamp.now(tz="UTC"):
        raise RuntimeError(
            "The requested post-treatment window extends into the future. "
            f"Requested end: {end_local}."
        )


def year_chunks(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield local-time [start, end) chunks no longer than one year."""
    cursor = start_local
    while cursor < end_local:
        chunk_end = min(cursor + pd.DateOffset(years=1), end_local)
        yield cursor, chunk_end
        cursor = chunk_end


def month_chunks(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield calendar-month [start, end) chunks in local NYISO time."""
    cursor = start_local
    while cursor < end_local:
        next_month = (
            cursor.tz_localize(None).to_period("M").to_timestamp()
            + pd.offsets.MonthBegin(1)
        ).tz_localize(cursor.tz)
        chunk_end = min(next_month, end_local)
        yield cursor, chunk_end
        cursor = chunk_end


def chunk_tag(start_local: pd.Timestamp, end_local: pd.Timestamp) -> str:
    return (
        f"{start_local.strftime('%Y-%m-%d')}_to_"
        f"{end_local.strftime('%Y-%m-%d')}"
    )


def requested_locations(config: StudyConfig) -> list[str]:
    return [config.zone_location, *config.generator_locations]


def location_slug(location: str) -> str:
    """Stable, readable suffix used for wide DataFrame columns."""
    explicit = {
        "NORTH": "north",
        "SITHE___MASSENA": "sithe_massena",
        "ALCOA___DSASP": "alcoa_dsasp",
        "HQ_GEN_CEDARS": "hq_gen_cedars",
        "ST LAWRENCE____": "st_lawrence",
        "ALCOA_RYNLDS___DRP": "alcoa_rynlds_drp",
    }
    if location in explicit:
        return explicit[location]
    return "_".join(location.lower().split()).replace("-", "_")


# =============================================================================
# GRIDSTATUS.IO NYISO INTEGRATED HOURLY LMP DOWNLOAD
# =============================================================================


def require_gridstatusio():
    """Create a hosted API client without ever printing the user's key."""
    os.environ.setdefault("GSIO_SKIP_VERSION_CHECK", "true")
    api_key = os.environ.get("GRIDSTATUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GRIDSTATUS_API_KEY is not visible to Spyder. Because setx only "
            "updates future Windows processes, close Spyder completely and "
            "open it again. You can verify the variable without printing the "
            "secret by running:\n\n"
            "    import os\n"
            "    print(bool(os.getenv('GRIDSTATUS_API_KEY')))\n"
        )

    try:
        from gridstatusio import GridStatusClient
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "The gridstatusio package is missing from Spyder's Python "
            "environment. In Spyder's IPython console, run:\n\n"
            "    import sys\n"
            f"    !\"{sys.executable}\" -m pip install --upgrade gridstatusio\n\n"
            f"Spyder is currently using: {sys.executable}"
        ) from error

    try:
        return GridStatusClient(
            api_key=api_key,
            return_format="pandas",
            max_retries=4,
            base_delay=1.0,
            exponential_base=2.0,
        )
    except TypeError:
        # Compatibility with older client releases. The environment variable
        # remains the source of the key in either case.
        return GridStatusClient(api_key=api_key)


def get_api_usage_row(client, stage: str) -> dict[str, object] | None:
    """Return a compact quota snapshot; failure does not block the study."""
    try:
        usage = client.get_api_usage()
    except Exception as error:
        print(f"Quota check unavailable at {stage}: {error!r}")
        return None

    if not isinstance(usage, dict):
        return {
            "stage": stage,
            "rows_used": np.nan,
            "row_limit": np.nan,
            "rows_remaining": np.nan,
            "period_end": pd.NaT,
        }

    limits = usage.get("limits") or {}
    period = usage.get("current_period_usage") or {}
    row_limit = limits.get("api_rows_returned_limit")
    rows_used = period.get("total_api_rows_returned")
    period_end = (
        usage.get("current_period_end")
        or period.get("period_end")
        or period.get("end_time")
    )

    try:
        row_limit_number = int(row_limit)
    except (TypeError, ValueError):
        row_limit_number = None
    try:
        rows_used_number = int(rows_used)
    except (TypeError, ValueError):
        rows_used_number = None

    if row_limit_number == -1:
        rows_remaining: int | float | None = np.inf
    elif row_limit_number is not None and rows_used_number is not None:
        rows_remaining = max(row_limit_number - rows_used_number, 0)
    else:
        rows_remaining = None

    return {
        "stage": stage,
        "rows_used": rows_used_number,
        "row_limit": row_limit_number,
        "rows_remaining": rows_remaining,
        "period_end": pd.to_datetime(period_end, errors="coerce", utc=True),
    }


def require_sufficient_quota(
    usage_row: dict[str, object] | None,
    estimated_rows: int,
    config: StudyConfig,
) -> None:
    """Stop before a large pull if the reported monthly quota is too small."""
    if usage_row is None:
        return
    remaining = usage_row.get("rows_remaining")
    if remaining is None or not np.isfinite(remaining):
        return

    required = estimated_rows + config.gridstatus_quota_buffer
    if int(remaining) < required:
        period_end = usage_row.get("period_end")
        reset_note = (
            ""
            if pd.isna(period_end)
            else f" The reported period ends at {period_end}."
        )
        raise RuntimeError(
            "GridStatus.io does not report enough row quota for the next "
            f"stage. Estimated rows needed: {estimated_rows:,}; safety "
            f"buffer: {config.gridstatus_quota_buffer:,}; rows remaining: "
            f"{int(remaining):,}.{reset_note} No large data query was started."
        )


def reported_quota_is_sufficient(
    usage_row: dict[str, object] | None,
    estimated_rows: int,
    config: StudyConfig,
) -> bool:
    """Return False only when the API explicitly reports too few rows."""
    if usage_row is None:
        return True
    remaining = usage_row.get("rows_remaining")
    if remaining is None or not np.isfinite(remaining):
        return True
    return int(remaining) >= estimated_rows + config.gridstatus_quota_buffer


def call_gridstatusio_chunk(
    client,
    location: str,
    chunk_start: pd.Timestamp,
    chunk_end: pd.Timestamp,
    config: StudyConfig,
    attempts: int = 2,
) -> pd.DataFrame:
    """Query one location and sub-10,000-row interval with retries."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            frame = client.get_dataset(
                config.gridstatus_dataset,
                start=chunk_start.tz_convert("UTC").isoformat(),
                end=chunk_end.tz_convert("UTC").isoformat(),
                limit=config.gridstatus_query_limit,
                filter_column="location",
                filter_value=location,
                filter_operator="=",
            )
            if frame is None:
                return pd.DataFrame()
            if not isinstance(frame, pd.DataFrame):
                frame = pd.DataFrame(frame)
            if len(frame) >= config.gridstatus_query_limit:
                raise RuntimeError(
                    f"The {location} query reached the "
                    f"{config.gridstatus_query_limit:,}-row safety limit. "
                    "Shorten the chunk to prevent silent truncation."
                )
            return frame
        except Exception as error:
            last_error = error
            if attempt == attempts:
                break
            delay = 2 ** (attempt - 1)
            print(
                f"           GridStatus.io attempt {attempt} failed; "
                f"retrying in {delay} seconds."
            )
            time.sleep(delay)

    assert last_error is not None
    raise last_error


def empty_lmp_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "hour_utc",
            "hour_local",
            "location",
            "location_type",
            "ptid",
            "market",
            "lmp",
            "energy",
            "congestion",
            "loss",
        ]
    )


def normalize_nyiso_lmp(
    frame: pd.DataFrame,
    expected_location: str,
    config: StudyConfig,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return empty_lmp_frame()

    data = frame.copy()
    lower_names = {str(column).lower(): column for column in data.columns}

    def source_column(*candidates: str) -> object | None:
        for candidate in candidates:
            if candidate in data.columns:
                return candidate
            match = lower_names.get(candidate.lower())
            if match is not None:
                return match
        return None

    time_source = source_column(
        "interval_start_utc",
        "Interval Start",
        "interval_start",
    )
    location_source = source_column("location", "Location")
    lmp_source = source_column("lmp", "LMP")
    if time_source is None or location_source is None or lmp_source is None:
        raise RuntimeError(
            "GridStatus.io returned an unexpected NYISO schema. Expected "
            "time, location, and LMP columns; received: "
            f"{list(frame.columns)}"
        )

    data = data.loc[
        data[location_source]
        .astype("string")
        .str.upper()
        .eq(expected_location.upper())
    ].copy()

    if data.empty:
        return empty_lmp_frame()

    data["hour_utc"] = pd.to_datetime(
        data[time_source],
        errors="coerce",
        utc=True,
    ).dt.floor("h")
    data["location"] = data[location_source].astype("string")

    location_type_source = source_column("location_type", "Location Type")
    if location_type_source is not None:
        data["location_type"] = (
            data[location_type_source].astype("string").str.lower()
        )
    else:
        data["location_type"] = np.where(
            data["location"].str.upper().eq(config.zone_location.upper()),
            "zone",
            "generator",
        )

    for target, candidates in {
        "lmp": ("lmp", "LMP"),
        "energy": ("energy", "Energy"),
        "congestion": ("congestion", "Congestion"),
        "loss": ("loss", "Loss"),
    }.items():
        source = source_column(*candidates)
        data[target] = (
            np.nan
            if source is None
            else pd.to_numeric(data[source], errors="coerce")
        )

    ptid_source = source_column("ptid", "PTID")
    if ptid_source is not None:
        data["ptid"] = pd.to_numeric(data[ptid_source], errors="coerce")
    else:
        data["ptid"] = np.nan

    market_source = source_column("market", "Market")
    if market_source is not None:
        data["market"] = data[market_source].astype("string")
    else:
        data["market"] = "REAL_TIME_HOURLY"

    data = data.dropna(subset=["hour_utc", "location", "lmp"])
    data["hour_local"] = data["hour_utc"].dt.tz_convert(config.timezone)

    output_columns = list(empty_lmp_frame().columns)
    return (
        data[output_columns]
        .sort_values(["hour_utc", "location"])
        .drop_duplicates(["hour_utc", "location"], keep="last")
        .reset_index(drop=True)
    )


def probe_candidate_nodes(
    client,
    start_local: pd.Timestamp,
    treatment_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> tuple[pd.DataFrame, str]:
    """Use tiny annual samples to find a node present before and after 2018."""
    probe_rows: list[dict[str, object]] = []
    probe_starts = [
        pd.Timestamp(year=year, month=7, day=15).tz_localize(config.timezone)
        for year in range(start_local.year, end_local.year)
        if start_local
        <= pd.Timestamp(year=year, month=7, day=15).tz_localize(
            config.timezone
        )
        < end_local
    ]

    print("\nGRIDSTATUS.IO NODE PROBES")
    print("--------------------------")
    print("Testing one July day per study year before the full download.")

    for location in config.generator_locations:
        for probe_start in probe_starts:
            probe_end = probe_start + pd.Timedelta(days=1)
            tag = f"{location}:{probe_start.strftime('%Y-%m-%d')}"
            expected_hours = len(
                pd.date_range(
                    probe_start.tz_convert("UTC"),
                    probe_end.tz_convert("UTC"),
                    freq="h",
                    inclusive="left",
                )
            )
            error_message = ""
            try:
                raw = call_gridstatusio_chunk(
                    client,
                    location,
                    probe_start,
                    probe_end,
                    config,
                )
                normalized = normalize_nyiso_lmp(raw, location, config)
                observed_hours = normalized["hour_utc"].nunique()
                status = "ok" if observed_hours else "empty"
                record_status("PROBE", tag, status, observed_hours)
            except Exception as error:
                observed_hours = 0
                error_message = repr(error)
                record_status("PROBE", tag, "failed", 0, error_message)

            probe_rows.append(
                {
                    "location": location,
                    "probe_date_local": probe_start,
                    "phase": (
                        "pre" if probe_start < treatment_local else "post"
                    ),
                    "expected_hours": expected_hours,
                    "observed_hours": observed_hours,
                    "coverage_share": observed_hours / expected_hours,
                    "substantial_data": observed_hours >= expected_hours / 2,
                    "error": error_message,
                }
            )
            time.sleep(0.35)

    probes = pd.DataFrame(probe_rows)
    if probes.empty:
        return probes, config.zone_location

    scores = (
        probes.groupby("location", as_index=False)
        .agg(
            successful_probes=("substantial_data", "sum"),
            total_probe_hours=("observed_hours", "sum"),
            pre_successful_probes=(
                "substantial_data",
                lambda values: int(
                    values[probes.loc[values.index, "phase"].eq("pre")].sum()
                ),
            ),
            post_successful_probes=(
                "substantial_data",
                lambda values: int(
                    values[probes.loc[values.index, "phase"].eq("post")].sum()
                ),
            ),
        )
    )
    priority = {
        location: index
        for index, location in enumerate(config.primary_node_priority)
    }
    scores["priority"] = (
        scores["location"].map(priority).fillna(999).astype(int)
    )
    eligible = scores.loc[
        scores["pre_successful_probes"].gt(0)
        & scores["post_successful_probes"].gt(0)
    ].sort_values(
        ["priority", "successful_probes", "total_probe_hours"],
        ascending=[True, False, False],
    )

    if eligible.empty:
        focal = config.zone_location
        print(
            "No candidate node appeared in both pre- and post-treatment "
            "probes. The full pull will use NORTH only."
        )
    else:
        focal = str(eligible.iloc[0]["location"])
        print(
            "Coverage-qualified proxy under the prespecified hierarchy: "
            f"{focal}"
        )

    probes = probes.merge(
        scores.drop(columns="priority"),
        on="location",
        how="left",
        validate="many_to_one",
    )
    probes["selected_focal"] = probes["location"].eq(focal)
    return probes, focal


def download_nyiso_lmp(
    client,
    locations: list[str],
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    chunks = list(year_chunks(start_local, end_local))

    print("\nGRIDSTATUS.IO FULL NYISO DOWNLOAD")
    print("---------------------------------")
    print(f"Dataset: {config.gridstatus_dataset}")
    print("Full-window locations:")
    for location in locations:
        print(f"  - {location}")
    print(f"Year-sized chunks per location: {len(chunks)}")

    for location in locations:
        for chunk_start, chunk_end in chunks:
            tag = f"{location}:{chunk_tag(chunk_start, chunk_end)}"
            try:
                raw = call_gridstatusio_chunk(
                    client,
                    location,
                    chunk_start,
                    chunk_end,
                    config,
                )
                normalized = normalize_nyiso_lmp(raw, location, config)
                frames.append(normalized)
                status = "ok" if len(normalized) else "empty"
                record_status("GSIO", tag, status, len(normalized))
            except Exception as error:
                failures.append(tag)
                record_status("GSIO", tag, "failed", 0, repr(error))
            time.sleep(0.35)

    if not frames:
        raise RuntimeError("GridStatus.io returned no NYISO LMP observations.")

    lmp = pd.concat(frames, ignore_index=True, sort=False)
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    lmp = lmp.loc[
        lmp["hour_utc"].ge(start_utc) & lmp["hour_utc"].lt(end_utc)
    ].copy()
    lmp = (
        lmp.sort_values(["hour_utc", "location"])
        .drop_duplicates(["hour_utc", "location"], keep="last")
        .reset_index(drop=True)
    )

    if failures:
        print(
            "\nWARNING: GridStatus.io failed after retries for "
            f"{len(failures)} chunk(s). See download_status_df and the "
            "coverage table; rerun before final inference."
        )

    zone_rows = lmp.loc[
        lmp["location"].str.upper().eq(config.zone_location.upper())
    ]
    if zone_rows.empty:
        raise RuntimeError(
            "GridStatus.io returned no observations for the NYISO "
            f"{config.zone_location} zone."
        )

    return lmp


# =============================================================================
# DIRECT NYISO HTTPS ARCHIVE FALLBACK
# =============================================================================


def fetch_nyiso_zip(
    url: str,
    attempts: int = 4,
    timeout_seconds: int = 90,
) -> bytes:
    """Fetch one public NYISO ZIP over HTTPS with bounded retries."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = Request(
                url,
                headers={
                    "User-Agent": (
                        "Massena-LMP-academic-research/1.1 "
                        "(NYISO public archive client)"
                    ),
                    "Accept": "application/zip, application/octet-stream",
                    "Connection": "close",
                },
            )
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = response.read()
            if not payload.startswith(b"PK"):
                raise RuntimeError(
                    "NYISO returned a response that is not a ZIP archive."
                )
            return payload
        except HTTPError as error:
            last_error = error
            if error.code == 404:
                break
        except (URLError, TimeoutError, OSError, RuntimeError) as error:
            last_error = error

        if attempt < attempts:
            delay = 2 ** (attempt - 1)
            print(
                f"           NYISO HTTPS attempt {attempt} failed; "
                f"retrying in {delay} seconds."
            )
            time.sleep(delay)

    assert last_error is not None
    raise RuntimeError(f"Could not retrieve {url}: {last_error!r}") from last_error


def find_column_case_insensitive(
    frame: pd.DataFrame,
    *candidates: str,
) -> object | None:
    """Return the first matching column while tolerating case differences."""
    lower_names = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        match = lower_names.get(candidate.strip().lower())
        if match is not None:
            return match
    return None


def nyiso_archive_times_to_utc(
    frame: pd.DataFrame,
    time_column: object,
    location_column: object,
    config: StudyConfig,
) -> pd.Series:
    """Parse NYISO wall-clock timestamps, including the repeated DST hour."""
    naive = pd.to_datetime(frame[time_column], errors="coerce")
    output = pd.Series(
        pd.NaT,
        index=frame.index,
        dtype="datetime64[ns, UTC]",
    )
    valid = naive.notna()
    if not valid.any():
        return output

    timezone_column = find_column_case_insensitive(frame, "Time Zone")
    if timezone_column is not None:
        is_daylight_time = (
            frame.loc[valid, timezone_column]
            .astype("string")
            .str.upper()
            .eq("EDT")
            .to_numpy()
        )
        localized = naive.loc[valid].dt.tz_localize(
            config.timezone,
            ambiguous=is_daylight_time,
            nonexistent="shift_forward",
        )
        output.loc[valid] = localized.dt.tz_convert("UTC")
        return output

    # Older files can omit the explicit EDT/EST column.  Within each location,
    # chronological order lets pandas infer the duplicated fall-back hour.
    valid_indices = frame.index[valid]
    grouped_indices = frame.loc[valid_indices].groupby(
        location_column,
        sort=False,
        dropna=False,
    ).groups
    for indices in grouped_indices.values():
        group_times = naive.loc[indices]
        try:
            localized = group_times.dt.tz_localize(
                config.timezone,
                ambiguous="infer",
                nonexistent="shift_forward",
            )
        except ValueError:
            # A filtered/irregular old file may not contain both copies of the
            # repeated hour. Mark it standard time rather than dropping a day.
            localized = group_times.dt.tz_localize(
                config.timezone,
                ambiguous=False,
                nonexistent="shift_forward",
            )
        output.loc[indices] = localized.dt.tz_convert("UTC")
    return output


def normalize_nyiso_archive_rows(
    frame: pd.DataFrame,
    locations: list[str],
    location_type: str,
    config: StudyConfig,
) -> pd.DataFrame:
    """Normalize retained rows from a raw NYISO integrated-hourly CSV."""
    if frame is None or frame.empty:
        return empty_lmp_frame()

    data = frame.copy()
    location_column = find_column_case_insensitive(data, "Name", "Location")
    time_column = find_column_case_insensitive(data, "Time Stamp", "Timestamp")
    lmp_column = find_column_case_insensitive(data, "LBMP ($/MWHr)", "LMP")
    loss_column = find_column_case_insensitive(
        data,
        "Marginal Cost Losses ($/MWHr)",
        "Loss",
    )
    congestion_column = find_column_case_insensitive(
        data,
        "Marginal Cost Congestion ($/MWHr)",
        "Marginal Cost Congestion ($/MWH",
        "Congestion",
    )
    required = {
        "time": time_column,
        "location": location_column,
        "lmp": lmp_column,
        "loss": loss_column,
        "congestion": congestion_column,
    }
    missing = [name for name, column in required.items() if column is None]
    if missing:
        raise RuntimeError(
            "NYISO archive schema is missing required column(s) "
            f"{missing}; received: {list(data.columns)}"
        )

    wanted = {location.upper() for location in locations}
    data = data.loc[
        data[location_column].astype("string").str.upper().isin(wanted)
    ].copy()
    if data.empty:
        return empty_lmp_frame()

    data["hour_utc"] = nyiso_archive_times_to_utc(
        data,
        time_column,
        location_column,
        config,
    ).dt.floor("h")
    data["hour_local"] = data["hour_utc"].dt.tz_convert(config.timezone)
    data["location"] = data[location_column].astype("string")
    data["location_type"] = location_type

    data["lmp"] = pd.to_numeric(data[lmp_column], errors="coerce")
    data["loss"] = pd.to_numeric(data[loss_column], errors="coerce")
    # NYISO's raw congestion sign is the reverse of GridStatus's standardized
    # convention. Flip it so LMP = Energy + Loss + Congestion in both routes.
    data["congestion"] = -pd.to_numeric(
        data[congestion_column],
        errors="coerce",
    )
    data["energy"] = data["lmp"] - data["loss"] - data["congestion"]

    ptid_column = find_column_case_insensitive(data, "PTID")
    data["ptid"] = (
        np.nan
        if ptid_column is None
        else pd.to_numeric(data[ptid_column], errors="coerce")
    )
    data["market"] = "REAL_TIME_HOURLY"
    data = data.dropna(subset=["hour_utc", "location", "lmp"])

    return (
        data[list(empty_lmp_frame().columns)]
        .sort_values(["hour_utc", "location"])
        .drop_duplicates(["hour_utc", "location"], keep="last")
        .reset_index(drop=True)
    )


def parse_nyiso_month_zip(
    payload: bytes,
    archive_code: str,
    locations: list[str],
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    config: StudyConfig,
) -> tuple[pd.DataFrame, int]:
    """Read only the requested names from one monthly NYISO archive."""
    location_type = "zone" if archive_code == "zone" else "generator"
    frames: list[pd.DataFrame] = []
    missing_daily_files = 0

    try:
        archive = ZipFile(BytesIO(payload))
    except BadZipFile as error:
        raise RuntimeError("NYISO response could not be opened as a ZIP.") from error

    with archive:
        by_basename = {
            name.rsplit("/", 1)[-1].lower(): name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        }
        days = pd.date_range(
            month_start.normalize().tz_localize(None),
            month_end.normalize().tz_localize(None),
            freq="D",
            inclusive="left",
        )
        for day in days:
            basename = f"{day:%Y%m%d}rtlbmp_{archive_code}.csv".lower()
            member = by_basename.get(basename)
            if member is None:
                missing_daily_files += 1
                continue
            with archive.open(member) as handle:
                raw = pd.read_csv(handle, low_memory=False)
            retained = normalize_nyiso_archive_rows(
                raw,
                locations,
                location_type,
                config,
            )
            if not retained.empty:
                frames.append(retained)

    if not frames:
        return empty_lmp_frame(), missing_daily_files
    return pd.concat(frames, ignore_index=True, sort=False), missing_daily_files


def download_nyiso_lmp_https(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> pd.DataFrame:
    """Download NORTH and all candidate nodes from NYISO's public HTTPS ZIPs."""
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    chunks = list(month_chunks(start_local, end_local))
    archive_requests = (
        ("zone", [config.zone_location]),
        ("gen", list(config.generator_locations)),
    )

    print("\nNYISO PUBLIC HTTPS ARCHIVE DOWNLOAD")
    print("------------------------------------")
    print("Retaining NORTH plus all prespecified Massena-area candidates.")
    print(f"Monthly chunks: {len(chunks)}; ZIP requests: {len(chunks) * 2}")
    print("ZIP contents are parsed in memory; no files are exported.")

    # Test the exact first archive before entering the 144-request loop.  A
    # TCP timeout here almost always affects the whole mis.nyiso.com host, so
    # continuing would only repeat the same failure for every month.
    first_month_start, _ = chunks[0]
    first_month_key = first_month_start.strftime("%Y%m01")
    preflight_url = (
        f"{NYISO_ARCHIVE_BASE_URL}/"
        f"{first_month_key}rtlbmp_zone_csv.zip"
    )
    print("Testing access to NYISO's archive host before the full download...")
    try:
        preflight_payload: bytes | None = fetch_nyiso_zip(
            preflight_url,
            attempts=2,
            timeout_seconds=30,
        )
    except Exception as error:
        record_status(
            "NYISO",
            "archive_preflight",
            "failed",
            0,
            repr(error),
        )
        raise RuntimeError(
            "NYISO archive connection preflight failed. No monthly download "
            "loop was started. This is a network route to mis.nyiso.com, "
            "not a node-name or parsing problem. Open "
            "https://mis.nyiso.com/public/P-4Blist.htm in the same network "
            "to test browser access. If it is also unreachable, use the "
            "GridStatus.io hosted route after the row allowance resets."
        ) from error
    print("NYISO archive connection preflight passed.")

    for month_start, month_end in chunks:
        month_key = month_start.strftime("%Y%m01")
        month_label = month_start.strftime("%Y-%m")
        for archive_code, locations in archive_requests:
            tag = f"{archive_code}:{month_label}"
            url = (
                f"{NYISO_ARCHIVE_BASE_URL}/"
                f"{month_key}rtlbmp_{archive_code}_csv.zip"
            )
            try:
                if url == preflight_url and preflight_payload is not None:
                    payload = preflight_payload
                    preflight_payload = None
                else:
                    payload = fetch_nyiso_zip(url)
                retained, missing_daily_files = parse_nyiso_month_zip(
                    payload,
                    archive_code,
                    locations,
                    month_start,
                    month_end,
                    config,
                )
                frames.append(retained)
                message = (
                    ""
                    if missing_daily_files == 0
                    else f"{missing_daily_files} expected daily CSV(s) absent"
                )
                status = "ok" if len(retained) else "empty"
                record_status("NYISO", tag, status, len(retained), message)
            except Exception as error:
                failures.append(tag)
                record_status("NYISO", tag, "failed", 0, repr(error))
            time.sleep(0.10)

    retained_frames = [frame for frame in frames if not frame.empty]
    if not retained_frames:
        raise RuntimeError(
            "NYISO's HTTPS archive returned no retained LMP observations. "
            "Check whether https://mis.nyiso.com opens in a browser and "
            "inspect download_status_df."
        )

    lmp = pd.concat(retained_frames, ignore_index=True, sort=False)
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    lmp = lmp.loc[
        lmp["hour_utc"].ge(start_utc) & lmp["hour_utc"].lt(end_utc)
    ].copy()
    lmp = (
        lmp.sort_values(["hour_utc", "location"])
        .drop_duplicates(["hour_utc", "location"], keep="last")
        .reset_index(drop=True)
    )

    if failures:
        print(
            "\nWARNING: NYISO HTTPS failed after retries for "
            f"{len(failures)} archive(s). The run will continue if NORTH is "
            "available; inspect download_status_df and coverage_df."
        )
    zone_rows = lmp.loc[
        lmp["location"].str.upper().eq(config.zone_location.upper())
    ]
    if zone_rows.empty:
        raise RuntimeError(
            f"NYISO's HTTPS archive returned no {config.zone_location} rows."
        )
    return lmp


def summarize_node_probes_from_full_download(
    lmp: pd.DataFrame,
    start_local: pd.Timestamp,
    treatment_local: pd.Timestamp,
    end_local: pd.Timestamp,
    focal_location: str,
    config: StudyConfig,
) -> pd.DataFrame:
    """Create the probe table locally after all direct-archive nodes arrive."""
    rows: list[dict[str, object]] = []
    for location in config.generator_locations:
        location_data = lmp.loc[
            lmp["location"].str.upper().eq(location.upper())
        ]
        for year in range(start_local.year, end_local.year):
            probe_start = pd.Timestamp(year=year, month=7, day=15).tz_localize(
                config.timezone
            )
            if not start_local <= probe_start < end_local:
                continue
            probe_end = probe_start + pd.Timedelta(days=1)
            expected_hours = len(
                pd.date_range(
                    probe_start.tz_convert("UTC"),
                    probe_end.tz_convert("UTC"),
                    freq="h",
                    inclusive="left",
                )
            )
            observed_hours = location_data.loc[
                location_data["hour_utc"].ge(probe_start.tz_convert("UTC"))
                & location_data["hour_utc"].lt(probe_end.tz_convert("UTC")),
                "hour_utc",
            ].nunique()
            rows.append(
                {
                    "location": location,
                    "probe_date_local": probe_start,
                    "phase": "pre" if probe_start < treatment_local else "post",
                    "expected_hours": expected_hours,
                    "observed_hours": observed_hours,
                    "coverage_share": observed_hours / expected_hours,
                    "substantial_data": observed_hours >= expected_hours / 2,
                    "error": "",
                    "probe_method": "derived_from_full_https_download",
                    "selected_focal": location == focal_location,
                }
            )
    return pd.DataFrame(rows)


# =============================================================================
# NOAA NCEI GLOBAL HOURLY DOWNLOAD
# =============================================================================


def fetch_noaa_json(
    parameters: dict[str, str],
    attempts: int = 5,
) -> list[dict]:
    url = f"{NOAA_API_URL}?{urlencode(parameters)}"
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Massena-LMP-academic-research/1.0 "
                "(NOAA NCEI public data client)"
            )
        },
    )

    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=180) as response:
                payload = response.read()
                if response.status == 204 or not payload.strip():
                    return []
                decoded = json.loads(payload.decode("utf-8"))
                if isinstance(decoded, list):
                    return decoded
                raise RuntimeError(
                    "NOAA returned JSON that was not a list of observations."
                )
        except HTTPError as error:
            retryable = error.code in {408, 429, 500, 502, 503, 504}
            if not retryable or attempt == attempts:
                raise
        except (URLError, TimeoutError):
            if attempt == attempts:
                raise

        delay = 2 ** (attempt - 1)
        print(
            f"           NOAA attempt {attempt} failed; retrying in "
            f"{delay} seconds."
        )
        time.sleep(delay)

    raise RuntimeError("NOAA request failed after all retry attempts.")


def split_field(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in frame.columns:
        return pd.DataFrame(index=frame.index)
    return frame[column].astype("string").str.split(",", expand=True)


def parse_noaa_temperature(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Parse TMP/DEW values from signed tenths of degrees Celsius."""
    parts = split_field(frame, column)
    if parts.empty:
        return pd.Series(np.nan, index=frame.index, dtype="float64")

    value = pd.to_numeric(parts[0], errors="coerce")
    quality = (
        parts[1].astype("string")
        if parts.shape[1] > 1
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    value = value.mask(value.abs() >= 9999)
    value = value.mask(quality.isin(BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0


def parse_noaa_wind_speed(frame: pd.DataFrame) -> pd.Series:
    """Parse WND speed in metres per second."""
    parts = split_field(frame, "WND")
    if parts.empty or parts.shape[1] <= 3:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    value = pd.to_numeric(parts[3], errors="coerce")
    quality = (
        parts[4].astype("string")
        if parts.shape[1] > 4
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    value = value.mask(value >= 9999)
    value = value.mask(quality.isin(BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0


def parse_noaa_precipitation(frame: pd.DataFrame) -> pd.Series:
    """Parse the AA1 liquid-precipitation depth in millimetres."""
    parts = split_field(frame, "AA1")
    if parts.empty or parts.shape[1] <= 1:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    value = pd.to_numeric(parts[1], errors="coerce")
    quality = (
        parts[3].astype("string")
        if parts.shape[1] > 3
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    value = value.mask(value >= 9999)
    value = value.mask(quality.isin(BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0


def relative_humidity_percent(
    temperature_c: pd.Series,
    dewpoint_c: pd.Series,
) -> pd.Series:
    """Magnus-formula relative humidity, clipped to 0--100 percent."""
    numerator = np.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
    denominator = np.exp(
        (17.625 * temperature_c) / (243.04 + temperature_c)
    )
    return (100.0 * numerator / denominator).clip(lower=0.0, upper=100.0)


def normalize_noaa(frame: pd.DataFrame) -> pd.DataFrame:
    if "DATE" not in frame.columns:
        raise RuntimeError(
            "NOAA returned an unexpected schema without DATE. "
            f"Columns received: {list(frame.columns)}"
        )
    data = frame.copy()
    data["observation_time_utc"] = pd.to_datetime(
        data["DATE"],
        errors="coerce",
        utc=True,
    )
    data["temperature_c"] = parse_noaa_temperature(data, "TMP")
    data["dewpoint_c"] = parse_noaa_temperature(data, "DEW")
    data["wind_speed_ms"] = parse_noaa_wind_speed(data)
    data["precipitation_report_mm"] = parse_noaa_precipitation(data)
    data["relative_humidity_pct"] = relative_humidity_percent(
        data["temperature_c"],
        data["dewpoint_c"],
    )
    return data.dropna(subset=["observation_time_utc"])


def download_noaa_weather(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    chunks = list(year_chunks(start_local, end_local))

    print("\nNOAA WEATHER DOWNLOAD")
    print("---------------------")
    print(f"Station: {config.noaa_station} — {config.noaa_station_name}")
    print(f"Year-sized chunks: {len(chunks)}")

    for chunk_start, chunk_end in chunks:
        tag = chunk_tag(chunk_start, chunk_end)
        try:
            start_utc = chunk_start.tz_convert("UTC")
            final_second_utc = (
                chunk_end.tz_convert("UTC") - pd.Timedelta(seconds=1)
            )
            parameters = {
                "dataset": "global-hourly",
                "stations": config.noaa_station,
                "startDate": start_utc.strftime("%Y-%m-%dT%H:%M:%S"),
                "endDate": final_second_utc.strftime("%Y-%m-%dT%H:%M:%S"),
                "format": "json",
                "includeStationName": "true",
                "includeStationLocation": "true",
            }
            rows = fetch_noaa_json(parameters)
            if not rows:
                raise RuntimeError("NOAA returned zero observations.")
            normalized = normalize_noaa(pd.DataFrame(rows))
            frames.append(normalized)
            record_status("NOAA", tag, "ok", len(normalized))
            time.sleep(0.15)
        except Exception as error:
            failures.append(tag)
            record_status("NOAA", tag, "failed", 0, repr(error))

    if not frames:
        raise RuntimeError("No NOAA weather observations were obtained.")

    raw = pd.concat(frames, ignore_index=True, sort=False)
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    raw = raw.loc[
        raw["observation_time_utc"].ge(start_utc)
        & raw["observation_time_utc"].lt(end_utc)
    ].copy()
    raw["hour_utc"] = raw["observation_time_utc"].dt.floor("h")

    hourly = (
        raw.groupby("hour_utc", as_index=False)
        .agg(
            temperature_c=("temperature_c", "median"),
            dewpoint_c=("dewpoint_c", "median"),
            relative_humidity_pct=("relative_humidity_pct", "median"),
            wind_speed_ms=("wind_speed_ms", "median"),
            precipitation_report_mm=("precipitation_report_mm", "max"),
            weather_observation_count=("temperature_c", "count"),
        )
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )
    hourly["temperature_f"] = hourly["temperature_c"] * 9 / 5 + 32
    hourly["dewpoint_f"] = hourly["dewpoint_c"] * 9 / 5 + 32
    hourly["hour_local"] = hourly["hour_utc"].dt.tz_convert(config.timezone)
    hourly["noaa_station"] = config.noaa_station
    hourly["noaa_station_name"] = config.noaa_station_name

    if failures:
        print(
            "\nWARNING: NOAA failed after retries for "
            f"{len(failures)} year-sized chunk(s). Inspect coverage before "
            "using the model."
        )
    return hourly


# =============================================================================
# COVERAGE, FOCAL-NODE SELECTION, AND MERGED PANEL
# =============================================================================


def build_node_coverage(
    lmp: pd.DataFrame,
    full_window_locations: list[str],
    start_local: pd.Timestamp,
    treatment_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> tuple[pd.DataFrame, str]:
    start_utc = start_local.tz_convert("UTC")
    treatment_utc = treatment_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    expected_total = len(
        pd.date_range(start_utc, end_utc, freq="h", inclusive="left")
    )
    expected_pre = len(
        pd.date_range(start_utc, treatment_utc, freq="h", inclusive="left")
    )
    expected_post = expected_total - expected_pre

    metadata = massena_node_candidates_df.set_index("location")
    downloaded = {location.upper() for location in full_window_locations}
    rows: list[dict[str, object]] = []
    priority_map = {
        location: index
        for index, location in enumerate(config.primary_node_priority)
    }
    for request_order, location in enumerate(requested_locations(config)):
        was_downloaded = location.upper() in downloaded
        subset = lmp.loc[lmp["location"].str.upper().eq(location.upper())]
        pre = subset.loc[subset["hour_utc"].lt(treatment_utc)]
        post = subset.loc[subset["hour_utc"].ge(treatment_utc)]
        total_hours = subset["hour_utc"].nunique()
        pre_hours = pre["hour_utc"].nunique()
        post_hours = post["hour_utc"].nunique()
        observed_ptids = sorted(
            subset["ptid"].dropna().astype(int).astype(str).unique()
        )
        candidate_metadata = (
            metadata.loc[location] if location in metadata.index else None
        )
        rows.append(
            {
                "location": location,
                "location_type": (
                    "zone" if location == config.zone_location else "generator"
                ),
                "full_window_downloaded": was_downloaded,
                "request_order": request_order,
                "selection_priority": priority_map.get(location, 999),
                "observed_ptids": ", ".join(observed_ptids),
                "latitude": (
                    np.nan
                    if candidate_metadata is None
                    else candidate_metadata["latitude"]
                ),
                "longitude": (
                    np.nan
                    if candidate_metadata is None
                    else candidate_metadata["longitude"]
                ),
                "distance_from_alcoa_dsasp_km": (
                    np.nan
                    if candidate_metadata is None
                    else candidate_metadata[
                        "distance_from_alcoa_dsasp_km"
                    ]
                ),
                "subzone": (
                    ""
                    if candidate_metadata is None
                    else candidate_metadata["subzone"]
                ),
                "analysis_role": (
                    "regional benchmark"
                    if candidate_metadata is None
                    else candidate_metadata["analysis_role"]
                ),
                "independent_candidate": (
                    False
                    if candidate_metadata is None
                    else bool(candidate_metadata["independent_candidate"])
                ),
                "expected_hours": expected_total,
                "observed_hours": total_hours,
                "coverage_share": (
                    total_hours / expected_total if was_downloaded else np.nan
                ),
                "pre_expected_hours": expected_pre,
                "pre_observed_hours": pre_hours,
                "pre_coverage_share": (
                    pre_hours / expected_pre if was_downloaded else np.nan
                ),
                "post_expected_hours": expected_post,
                "post_observed_hours": post_hours,
                "post_coverage_share": (
                    post_hours / expected_post if was_downloaded else np.nan
                ),
                "spans_pre_and_post": pre_hours > 0 and post_hours > 0,
                "first_hour_utc": subset["hour_utc"].min(),
                "last_hour_utc": subset["hour_utc"].max(),
            }
        )

    coverage = pd.DataFrame(rows)
    eligible = coverage.loc[
        coverage["location_type"].eq("generator")
        & coverage["full_window_downloaded"]
        & coverage["spans_pre_and_post"]
        & coverage["independent_candidate"]
    ].copy()
    preferred = eligible.loc[
        eligible["pre_coverage_share"].ge(
            config.preferred_min_node_coverage
        )
        & eligible["post_coverage_share"].ge(
            config.preferred_min_node_coverage
        )
    ].sort_values(
        ["selection_priority", "coverage_share"],
        ascending=[True, False],
    )

    if eligible.empty:
        focal = config.zone_location
        print(
            "\nNo independent Massena-area candidate spans both periods. "
            "The model will use NORTH, while node columns remain available."
        )
    elif not preferred.empty:
        focal = str(preferred.iloc[0]["location"])
        print(
            "\nSelected focal proxy from the prespecified hierarchy: "
            f"{focal}"
        )
    else:
        fallback = eligible.sort_values(
            ["coverage_share", "selection_priority"],
            ascending=[False, True],
        )
        focal = str(fallback.iloc[0]["location"])
        focal_coverage = float(fallback.iloc[0]["coverage_share"])
        print(
            "\nWARNING: no candidate clears the declared pre/post coverage "
            f"threshold. Falling back to {focal} ({focal_coverage:.1%} "
            "total coverage). Treat its regression as exploratory."
        )

    coverage["selected_focal"] = coverage["location"].eq(focal)
    return coverage.drop(columns=["request_order"]), focal


def wide_lmp_components(
    lmp: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Pivot LMP and its components to one row per UTC hour."""
    wide_parts: list[pd.DataFrame] = []
    for metric in ["lmp", "energy", "congestion", "loss"]:
        pivot = lmp.pivot_table(
            index="hour_utc",
            columns="location",
            values=metric,
            aggfunc="first",
        )
        pivot = pivot.reindex(columns=requested_locations(config))
        pivot.columns = [
            f"{metric}_{location_slug(str(location))}"
            for location in pivot.columns
        ]
        wide_parts.append(pivot)
    return pd.concat(wide_parts, axis=1).reset_index()


def build_analysis_panel(
    lmp: pd.DataFrame,
    weather: pd.DataFrame,
    focal_location: str,
    start_local: pd.Timestamp,
    treatment_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: StudyConfig,
) -> pd.DataFrame:
    start_utc = start_local.tz_convert("UTC")
    treatment_utc = treatment_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")

    complete_hours = pd.DataFrame(
        {
            "hour_utc": pd.date_range(
                start=start_utc,
                end=end_utc,
                freq="h",
                inclusive="left",
            )
        }
    )
    panel = complete_hours.merge(
        wide_lmp_components(lmp, config),
        on="hour_utc",
        how="left",
        validate="one_to_one",
    )
    panel = panel.merge(
        weather.drop(columns=["hour_local"], errors="ignore"),
        on="hour_utc",
        how="left",
        validate="one_to_one",
    )

    north_column = f"lmp_{location_slug(config.zone_location)}"
    focal_column = f"lmp_{location_slug(focal_location)}"
    panel["north_zone_lmp"] = panel[north_column]
    panel["focal_node_lmp"] = panel[focal_column]
    panel["focal_basis_vs_north"] = (
        panel["focal_node_lmp"] - panel["north_zone_lmp"]
    )
    panel["focal_location"] = focal_location
    panel["focal_is_generator_proxy"] = focal_location != config.zone_location

    # Add a basis column for every candidate so alternatives are easy to test.
    for location in config.generator_locations:
        slug = location_slug(location)
        panel[f"basis_{slug}_vs_north"] = (
            panel[f"lmp_{slug}"] - panel["north_zone_lmp"]
        )

    panel["hour_local"] = panel["hour_utc"].dt.tz_convert(config.timezone)
    panel["post"] = panel["hour_utc"].ge(treatment_utc).astype("int8")
    panel["phase"] = np.where(panel["post"].eq(1), "post", "pre")
    panel["hour_of_day"] = panel["hour_local"].dt.hour.astype("int8")
    panel["day_of_week"] = panel["hour_local"].dt.dayofweek.astype("int8")
    panel["month"] = panel["hour_local"].dt.month.astype("int8")
    panel["temperature_c_sq"] = panel["temperature_c"] ** 2
    panel["cooling_degree_c"] = (panel["temperature_c"] - 18.0).clip(
        lower=0.0
    )
    panel["heating_degree_c"] = (18.0 - panel["temperature_c"]).clip(
        lower=0.0
    )

    seconds_per_year = 365.25 * 24 * 60 * 60
    panel["time_years"] = (
        panel["hour_utc"] - start_utc
    ).dt.total_seconds() / seconds_per_year
    treatment_time_years = (
        treatment_utc - start_utc
    ).total_seconds() / seconds_per_year
    panel["post_trend_years"] = np.where(
        panel["post"].eq(1),
        panel["time_years"] - treatment_time_years,
        0.0,
    )

    panel["site_name"] = config.site_name
    panel["treatment_date_local"] = treatment_local.isoformat()
    panel["window_start_utc"] = start_utc.isoformat()
    panel["window_end_utc_exclusive"] = end_utc.isoformat()
    return panel.sort_values("hour_utc").reset_index(drop=True)


def build_coverage_summary(
    analysis: pd.DataFrame,
    node_coverage: pd.DataFrame,
) -> pd.DataFrame:
    expected = len(analysis)
    rows = node_coverage[
        ["location", "location_type", "observed_hours", "coverage_share"]
    ].rename(
        columns={
            "location": "series",
            "location_type": "series_type",
            "observed_hours": "nonmissing_hours",
        }
    )
    rows.insert(2, "expected_hours", expected)
    additional = pd.DataFrame(
        [
            {
                "series": "NOAA temperature",
                "series_type": "weather",
                "expected_hours": expected,
                "nonmissing_hours": int(
                    analysis["temperature_c"].notna().sum()
                ),
                "coverage_share": analysis["temperature_c"].notna().mean(),
            },
            {
                "series": "Focal LMP + weather model rows",
                "series_type": "merged",
                "expected_hours": expected,
                "nonmissing_hours": int(
                    analysis[["focal_node_lmp", "temperature_c"]]
                    .notna()
                    .all(axis=1)
                    .sum()
                ),
                "coverage_share": (
                    analysis[["focal_node_lmp", "temperature_c"]]
                    .notna()
                    .all(axis=1)
                    .mean()
                ),
            },
        ]
    )
    return pd.concat([rows, additional], ignore_index=True)


def build_descriptive_statistics(analysis: pd.DataFrame) -> pd.DataFrame:
    outcomes = ["north_zone_lmp", "focal_node_lmp"]
    if analysis["focal_is_generator_proxy"].iloc[0]:
        outcomes.append("focal_basis_vs_north")

    rows: list[dict[str, object]] = []
    for outcome in outcomes:
        for phase, group in analysis.groupby("phase"):
            values = group[outcome].dropna()
            rows.append(
                {
                    "outcome": outcome,
                    "phase": phase,
                    "observations": len(values),
                    "mean": values.mean(),
                    "median": values.median(),
                    "std": values.std(),
                    "minimum": values.min(),
                    "maximum": values.max(),
                    "mean_temperature_c": group["temperature_c"].mean(),
                }
            )
    return pd.DataFrame(rows).sort_values(["outcome", "phase"])


# =============================================================================
# BASELINE STATISTICAL MODELS
# =============================================================================


def run_one_its_model(
    analysis: pd.DataFrame,
    outcome: str,
    model_name: str,
    config: StudyConfig,
    smf,
) -> tuple[object, pd.DataFrame]:
    model_data = analysis.dropna(subset=[outcome, "temperature_c"]).copy()
    if model_data["post"].nunique() != 2:
        raise RuntimeError(
            f"{model_name} does not contain observations in both periods."
        )

    formula = (
        f"{outcome} ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    result = smf.ols(formula, data=model_data).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": config.hac_max_lags},
    )
    confidence = result.conf_int()
    coefficients = pd.DataFrame(
        {
            "model": model_name,
            "outcome": outcome,
            "term": result.params.index,
            "estimate": result.params.values,
            "std_error_hac": result.bse.values,
            "t_statistic": result.tvalues.values,
            "p_value": result.pvalues.values,
            "ci_95_low": confidence.iloc[:, 0].values,
            "ci_95_high": confidence.iloc[:, 1].values,
            "nobs": int(result.nobs),
            "r_squared": float(result.rsquared),
            "formula": formula,
        }
    )
    return result, coefficients


def run_baseline_models(
    analysis: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame]:
    try:
        import statsmodels.formula.api as smf
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "statsmodels is required when RUN_REGRESSION=True. In Spyder's "
            "IPython console, run:\n\n"
            "    import sys\n"
            f"    !\"{sys.executable}\" -m pip install --upgrade statsmodels\n\n"
            f"Spyder is currently using: {sys.executable}"
        ) from error

    specifications = [
        ("north_zone_its", "north_zone_lmp"),
        ("focal_node_its", "focal_node_lmp"),
    ]
    if bool(analysis["focal_is_generator_proxy"].iloc[0]):
        specifications.append(("local_basis_its", "focal_basis_vs_north"))

    results: dict[str, object] = {}
    tables: list[pd.DataFrame] = []
    for model_name, outcome in specifications:
        nonmissing_by_phase = (
            analysis.dropna(subset=[outcome, "temperature_c"])
            .groupby("phase")[outcome]
            .size()
        )
        if not {"pre", "post"}.issubset(nonmissing_by_phase.index):
            print(f"Skipping {model_name}: one study phase has no data.")
            continue
        result, table = run_one_its_model(
            analysis,
            outcome,
            model_name,
            config,
            smf,
        )
        results[model_name] = result
        tables.append(table)

    if not tables:
        return results, pd.DataFrame()
    return results, pd.concat(tables, ignore_index=True)


# =============================================================================
# OPTIONAL INTERACTIVE PLOT
# =============================================================================


def make_diagnostic_plot(
    analysis: pd.DataFrame,
    treatment_local: pd.Timestamp,
    focal_location: str,
) -> object | None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("\nPlot skipped: matplotlib is not installed.")
        return None

    daily = (
        analysis.set_index("hour_utc")
        .resample("D")
        .agg(
            focal_lmp=("focal_node_lmp", "mean"),
            north_lmp=("north_zone_lmp", "mean"),
            local_basis=("focal_basis_vs_north", "mean"),
            temperature_c=("temperature_c", "mean"),
        )
    )
    daily["focal_lmp_30day"] = daily["focal_lmp"].rolling(
        30,
        min_periods=7,
    ).mean()
    treatment_utc = treatment_local.tz_convert("UTC")

    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(
        daily.index,
        daily["focal_lmp"],
        color="0.78",
        linewidth=0.6,
        label=f"{focal_location} daily mean",
    )
    axes[0].plot(
        daily.index,
        daily["focal_lmp_30day"],
        color="#1f77b4",
        linewidth=1.8,
        label="30-day mean",
    )
    axes[0].set_ylabel("LMP ($/MWh)")
    axes[0].legend(loc="upper right")

    axes[1].plot(
        daily.index,
        daily["local_basis"],
        color="#6a3d9a",
        linewidth=0.8,
    )
    axes[1].axhline(0, color="0.35", linewidth=0.8)
    axes[1].set_ylabel("Node − NORTH\n($/MWh)")

    axes[2].plot(
        daily.index,
        daily["temperature_c"],
        color="#ff7f0e",
        linewidth=0.8,
    )
    axes[2].set_ylabel("Temperature (°C)")
    axes[2].set_xlabel("UTC date")

    for axis in axes:
        axis.axvline(
            treatment_utc,
            color="#d62728",
            linestyle="--",
            linewidth=1.3,
        )
        axis.grid(alpha=0.2)

    figure.suptitle(
        "Massena baseline: local nodal proxy, NORTH basis, and weather"
    )
    figure.tight_layout()
    plt.show()
    return figure


# =============================================================================
# NATURAL-GAS AND BITCOIN-MINING FUNDAMENTALS
# =============================================================================


def fetch_public_bytes(
    url: str,
    label: str,
    retries: int = 4,
    timeout_seconds: int = 90,
) -> bytes:
    """Download public bytes with bounded retries."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        request = Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 Massena-LMP-Academic-Research/2.0"
                ),
                "Accept": "application/json,text/csv,*/*",
            },
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt < retries:
                pause = 2 ** (attempt - 1)
                print(
                    f"{label} attempt {attempt} failed; "
                    f"retrying in {pause} seconds."
                )
                time.sleep(pause)
    raise RuntimeError(
        f"Could not download {label} after {retries} attempts: "
        f"{last_error!r}"
    ) from last_error


def local_calendar_date(series: pd.Series) -> pd.Series:
    """Convert tz-aware timestamps to timezone-naive local dates."""
    values = pd.to_datetime(series, errors="coerce")
    try:
        values = values.dt.tz_localize(None)
    except TypeError:
        pass
    return values.dt.normalize()


def calendar_fill_daily(
    observed: pd.DataFrame,
    value_column: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    fill_limit_days: int,
    prefix: str,
) -> pd.DataFrame:
    """Align an observed series to every date and retain fill diagnostics."""
    source = observed[["date_local", value_column]].copy()
    source["date_local"] = pd.to_datetime(
        source["date_local"], errors="coerce"
    ).dt.normalize()
    source[value_column] = pd.to_numeric(
        source[value_column], errors="coerce"
    )
    source = (
        source.dropna(subset=["date_local"])
        .sort_values("date_local")
        .drop_duplicates("date_local", keep="last")
    )
    calendar_start = min(
        start_date,
        source["date_local"].min() if not source.empty else start_date,
    )
    calendar = pd.DataFrame(
        {
            "date_local": pd.date_range(
                calendar_start,
                end_date,
                freq="D",
            )
        }
    )
    filled = calendar.merge(
        source,
        on="date_local",
        how="left",
        validate="one_to_one",
    )
    observed_flag = filled[value_column].notna()
    filled[f"{prefix}_source_observed"] = observed_flag
    last_observed = filled["date_local"].where(observed_flag).ffill()
    filled[f"{prefix}_observation_age_days"] = (
        filled["date_local"] - last_observed
    ).dt.days.astype("Float64")
    filled[value_column] = filled[value_column].ffill(
        limit=fill_limit_days
    )
    filled[f"{prefix}_calendar_filled"] = (
        ~observed_flag & filled[value_column].notna()
    )
    return filled.loc[
        filled["date_local"].between(start_date, end_date, inclusive="both")
    ].reset_index(drop=True)


def download_henry_hub_daily(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    config: StudyConfig,
) -> pd.DataFrame:
    """Download EIA's Henry Hub daily series through FRED CSV."""
    fetch_start = start_date - pd.Timedelta(days=14)
    query = urlencode(
        {
            "id": config.fred_gas_series,
            "cosd": fetch_start.strftime("%Y-%m-%d"),
            "coed": end_date.strftime("%Y-%m-%d"),
        }
    )
    raw = pd.read_csv(
        BytesIO(
            fetch_public_bytes(
                f"{FRED_GRAPH_URL}?{query}",
                "FRED Henry Hub data",
            )
        ),
        na_values=[".", ""],
    )
    date_column = next(
        (
            column
            for column in ["observation_date", "DATE", "date"]
            if column in raw.columns
        ),
        None,
    )
    if date_column is None or config.fred_gas_series not in raw.columns:
        raise RuntimeError(
            "FRED returned an unexpected schema: "
            f"{raw.columns.tolist()}"
        )
    gas = raw[[date_column, config.fred_gas_series]].rename(
        columns={
            date_column: "date_local",
            config.fred_gas_series: "henry_hub_usd_per_mmbtu",
        }
    )
    gas["date_local"] = pd.to_datetime(
        gas["date_local"], errors="coerce"
    ).dt.normalize()
    gas["henry_hub_usd_per_mmbtu"] = pd.to_numeric(
        gas["henry_hub_usd_per_mmbtu"], errors="coerce"
    )
    return gas.dropna(subset=["date_local"]).sort_values("date_local")


def download_coinmetrics_mining_daily(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Download and derive daily BTC mining economics from community data."""
    payload = fetch_public_bytes(
        COINMETRICS_BTC_CSV_URL,
        "Coin Metrics BTC community archive",
    )
    raw = pd.read_csv(BytesIO(payload), low_memory=False)
    required = [
        "time",
        "PriceUSD",
        "FeeTotNtv",
        "BlkCnt",
        "IssTotNtv",
        "IssTotUSD",
        "HashRate",
    ]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise RuntimeError(
            "Coin Metrics community data are missing required metrics: "
            f"{missing}. Columns received: {raw.columns.tolist()}"
        )

    mining = raw[required].rename(
        columns={
            "time": "date_local",
            "PriceUSD": "btc_price_usd",
            "FeeTotNtv": "btc_fees_total_btc",
            "BlkCnt": "btc_blocks",
            "IssTotNtv": "btc_issuance_total_btc",
            "IssTotUSD": "btc_issuance_total_usd",
            "HashRate": "btc_hashrate_th_s",
        }
    )
    mining["date_local"] = (
        pd.to_datetime(mining["date_local"], utc=True, errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    for column in mining.columns.drop("date_local"):
        mining[column] = pd.to_numeric(mining[column], errors="coerce")
    mining = mining.loc[
        mining["date_local"].between(start_date, end_date, inclusive="both")
    ].copy()
    mining = (
        mining.dropna(subset=["date_local"])
        .sort_values("date_local")
        .drop_duplicates("date_local", keep="last")
    )

    positive_blocks = mining["btc_blocks"].where(mining["btc_blocks"].gt(0))
    positive_hashrate = mining["btc_hashrate_th_s"].where(
        mining["btc_hashrate_th_s"].gt(0)
    )
    mining["btc_subsidy_btc_per_block"] = (
        mining["btc_issuance_total_btc"] / positive_blocks
    )
    mining["btc_fees_btc_per_block"] = (
        mining["btc_fees_total_btc"] / positive_blocks
    )
    mining["btc_total_reward_btc_per_block"] = (
        mining["btc_subsidy_btc_per_block"]
        + mining["btc_fees_btc_per_block"]
    )
    mining["btc_block_revenue_usd"] = (
        mining["btc_total_reward_btc_per_block"]
        * mining["btc_price_usd"]
    )
    mining["btc_fee_revenue_total_usd"] = (
        mining["btc_fees_total_btc"] * mining["btc_price_usd"]
    )
    mining["btc_miner_revenue_total_usd"] = (
        mining["btc_issuance_total_usd"]
        + mining["btc_fee_revenue_total_usd"]
    )

    # Coin Metrics reports BTC HashRate in TH/s. Convert to PH/s before
    # expressing revenue per PH/s-day.
    mining["btc_hashrate_ph_s"] = positive_hashrate / 1_000.0
    mining["btc_hashprice_usd_per_ph_day"] = (
        mining["btc_miner_revenue_total_usd"]
        / mining["btc_hashrate_ph_s"]
    )
    return mining.reset_index(drop=True)


def build_fundamentals_daily(
    analysis: pd.DataFrame,
    config: StudyConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine daily gas costs with price, reward, fee, and hash economics."""
    local_dates = local_calendar_date(analysis["hour_local"])
    start_date = local_dates.min()
    end_date = local_dates.max()
    treatment_date = pd.Timestamp(config.treatment_date_local).normalize()

    print("\nDAILY GAS + MINING FUNDAMENTALS")
    print("-------------------------------")
    print(f"Calendar: {start_date.date()} through {end_date.date()}")
    print("Henry Hub: EIA daily series via FRED")
    print("Bitcoin:  Coin Metrics community archive")

    gas_observed = download_henry_hub_daily(start_date, end_date, config)
    gas = calendar_fill_daily(
        gas_observed,
        "henry_hub_usd_per_mmbtu",
        start_date,
        end_date,
        config.gas_calendar_fill_limit_days,
        "gas",
    )
    mining = download_coinmetrics_mining_daily(start_date, end_date)
    fundamentals = gas.merge(
        mining,
        on="date_local",
        how="left",
        validate="one_to_one",
    ).sort_values("date_local")

    mining_required = [
        "btc_price_usd",
        "btc_blocks",
        "btc_subsidy_btc_per_block",
        "btc_fees_btc_per_block",
        "btc_hashrate_th_s",
        "btc_hashprice_usd_per_ph_day",
    ]
    unavailable = [
        column
        for column in mining_required
        if fundamentals[column].isna().all()
    ]
    if unavailable:
        raise RuntimeError(
            "Coin Metrics returned no usable observations for: "
            f"{unavailable}"
        )

    for heat_rate in config.gas_heat_rate_scenarios:
        label = str(heat_rate).replace(".", "_")
        fundamentals[f"gas_fuel_cost_{label}_usd_per_mwh"] = (
            fundamentals["henry_hub_usd_per_mmbtu"] * heat_rate
        )
    fundamentals["gas_fuel_cost_ccgt_usd_per_mwh"] = (
        fundamentals["henry_hub_usd_per_mmbtu"]
        * config.ccgt_heat_rate_mmbtu_per_mwh
    )
    fundamentals["gas_fuel_cost_ccgt_lag1d"] = fundamentals[
        "gas_fuel_cost_ccgt_usd_per_mwh"
    ].shift(1)

    # Price-only benchmark variables.
    fundamentals["btc_price_usd_lag1d"] = fundamentals[
        "btc_price_usd"
    ].shift(1)
    fundamentals["btc_log_price_lag1d"] = np.log(
        fundamentals["btc_price_usd_lag1d"].where(
            fundamentals["btc_price_usd_lag1d"].gt(0)
        )
    )

    # Preferred mechanism: hashprice combines BTC price, subsidy, fees, and
    # competition from the network hash rate.
    fundamentals["btc_hashprice_usd_per_ph_day_lag1d"] = fundamentals[
        "btc_hashprice_usd_per_ph_day"
    ].shift(1)
    fundamentals["btc_log_hashprice_lag1d"] = np.log(
        fundamentals["btc_hashprice_usd_per_ph_day_lag1d"].where(
            fundamentals["btc_hashprice_usd_per_ph_day_lag1d"].gt(0)
        )
    )

    price_anchor = fundamentals.loc[
        fundamentals["date_local"].le(treatment_date)
        & fundamentals["btc_log_price_lag1d"].notna(),
        "btc_log_price_lag1d",
    ]
    hashprice_anchor = fundamentals.loc[
        fundamentals["date_local"].le(treatment_date)
        & fundamentals["btc_log_hashprice_lag1d"].notna(),
        "btc_log_hashprice_lag1d",
    ]
    if price_anchor.empty or hashprice_anchor.empty:
        raise RuntimeError(
            "Bitcoin price or hashprice is unavailable at the treatment date."
        )
    fundamentals["btc_log_price_lag1d_centered"] = (
        fundamentals["btc_log_price_lag1d"] - float(price_anchor.iloc[-1])
    )
    fundamentals["btc_log_hashprice_lag1d_centered"] = (
        fundamentals["btc_log_hashprice_lag1d"]
        - float(hashprice_anchor.iloc[-1])
    )
    fundamentals["post"] = fundamentals["date_local"].ge(
        treatment_date
    ).astype("int8")
    fundamentals["post_x_btc_log_price_lag1d_centered"] = (
        fundamentals["post"]
        * fundamentals["btc_log_price_lag1d_centered"]
    )
    fundamentals["post_x_btc_log_hashprice_lag1d_centered"] = (
        fundamentals["post"]
        * fundamentals["btc_log_hashprice_lag1d_centered"]
    )

    first_halving = pd.Timestamp(config.btc_halving_dates[0])
    second_halving = pd.Timestamp(config.btc_halving_dates[1])
    fundamentals["btc_subsidy_regime_btc"] = np.select(
        [
            fundamentals["date_local"].lt(first_halving),
            fundamentals["date_local"].lt(second_halving),
        ],
        [25.0, 12.5],
        default=6.25,
    )

    # Hardware scenarios: one PH/s consumes 0.024 * efficiency MWh/day.
    # Hashprice divided by that energy is the energy-only break-even $/MWh.
    for efficiency in config.asic_efficiency_j_per_th:
        label = str(efficiency).replace(".", "_")
        energy_per_ph_day = 0.024 * efficiency
        fundamentals[f"btc_mwh_per_ph_day_{label}_j_th"] = energy_per_ph_day
        fundamentals[f"btc_break_even_power_{label}_j_th_usd_mwh"] = (
            fundamentals["btc_hashprice_usd_per_ph_day"]
            / energy_per_ph_day
        )
        fundamentals[f"btc_network_energy_mwh_day_{label}_j_th"] = (
            fundamentals["btc_hashrate_th_s"]
            * efficiency
            * 86_400.0
            / 3.6e9
        )
        fundamentals[f"btc_energy_mwh_per_block_{label}_j_th"] = (
            fundamentals[f"btc_network_energy_mwh_day_{label}_j_th"]
            / fundamentals["btc_blocks"].where(
                fundamentals["btc_blocks"].gt(0)
            )
        )

    gas_coverage = fundamentals["henry_hub_usd_per_mmbtu"].notna()
    mining_coverage = fundamentals[mining_required].notna().all(axis=1)
    coverage = pd.DataFrame(
        [
            {
                "series": "Henry Hub spot price",
                "source": "EIA DHHNGSP via FRED",
                "calendar_days": len(fundamentals),
                "source_observations": int(
                    fundamentals["gas_source_observed"].sum()
                ),
                "usable_calendar_days": int(gas_coverage.sum()),
                "coverage_share": float(gas_coverage.mean()),
                "maximum_fill_age_days": fundamentals[
                    "gas_observation_age_days"
                ].max(),
            },
            {
                "series": "BTC mining economics",
                "source": "Coin Metrics community CSV",
                "calendar_days": len(fundamentals),
                "source_observations": int(mining_coverage.sum()),
                "usable_calendar_days": int(mining_coverage.sum()),
                "coverage_share": float(mining_coverage.mean()),
                "maximum_fill_age_days": 0,
            },
        ]
    )
    return fundamentals.reset_index(drop=True), coverage


def build_halving_summary(
    fundamentals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Document scheduled dates and observed issuance around each halving."""
    rows: list[dict[str, object]] = []
    for date_text in config.btc_halving_dates:
        date = pd.Timestamp(date_text)
        before = fundamentals.loc[
            fundamentals["date_local"].lt(date)
            & fundamentals["btc_subsidy_btc_per_block"].notna()
        ].tail(1)
        on_date = fundamentals.loc[
            fundamentals["date_local"].eq(date)
        ]
        after = fundamentals.loc[
            fundamentals["date_local"].gt(date)
            & fundamentals["btc_subsidy_btc_per_block"].notna()
        ].head(1)
        rows.append(
            {
                "halving_date_utc": date,
                "prior_date": (
                    before["date_local"].iloc[0]
                    if not before.empty
                    else pd.NaT
                ),
                "prior_observed_subsidy_btc_per_block": (
                    before["btc_subsidy_btc_per_block"].iloc[0]
                    if not before.empty
                    else np.nan
                ),
                "halving_date_average_subsidy_btc_per_block": (
                    on_date["btc_subsidy_btc_per_block"].iloc[0]
                    if not on_date.empty
                    else np.nan
                ),
                "following_date": (
                    after["date_local"].iloc[0]
                    if not after.empty
                    else pd.NaT
                ),
                "following_observed_subsidy_btc_per_block": (
                    after["btc_subsidy_btc_per_block"].iloc[0]
                    if not after.empty
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def enrich_hourly_with_fundamentals(
    analysis: pd.DataFrame,
    fundamentals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    enriched = analysis.copy()
    enriched["date_local"] = local_calendar_date(enriched["hour_local"])
    enriched = enriched.merge(
        fundamentals.drop(columns=["post"], errors="ignore"),
        on="date_local",
        how="left",
        validate="many_to_one",
    )
    enriched["post_x_btc_log_price_lag1d_centered"] = (
        enriched["post"]
        * enriched["btc_log_price_lag1d_centered"]
    )
    enriched["post_x_btc_log_hashprice_lag1d_centered"] = (
        enriched["post"]
        * enriched["btc_log_hashprice_lag1d_centered"]
    )
    enriched["focal_lmp_minus_ccgt_fuel_cost"] = (
        enriched["focal_node_lmp"]
        - enriched["gas_fuel_cost_ccgt_usd_per_mwh"]
    )
    enriched["north_lmp_minus_ccgt_fuel_cost"] = (
        enriched["north_zone_lmp"]
        - enriched["gas_fuel_cost_ccgt_usd_per_mwh"]
    )

    winsor_rows: list[dict[str, object]] = []
    for tail in config.winsor_tail_shares:
        lower = float(enriched["focal_basis_vs_north"].quantile(tail))
        upper = float(enriched["focal_basis_vs_north"].quantile(1.0 - tail))
        label = str(tail).replace("0.", "").rstrip("0")
        column = f"focal_basis_winsor_{label}"
        enriched[column] = enriched["focal_basis_vs_north"].clip(
            lower,
            upper,
        )
        winsor_rows.append(
            {
                "outcome": column,
                "tail_share_each_side": tail,
                "lower_cutoff": lower,
                "upper_cutoff": upper,
                "rows_clipped_low": int(
                    enriched["focal_basis_vs_north"].lt(lower).sum()
                ),
                "rows_clipped_high": int(
                    enriched["focal_basis_vs_north"].gt(upper).sum()
                ),
            }
        )
    winsorization_cutoffs = pd.DataFrame(winsor_rows)
    enriched = enriched.sort_values("hour_utc").reset_index(drop=True)
    enriched.attrs["winsorization_cutoffs"] = winsorization_cutoffs
    return enriched


def build_daily_analysis_enriched(
    enriched: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Build daily price summaries and descriptive mining margins."""
    daily = (
        enriched.groupby("date_local", as_index=False)
        .agg(
            basis_daily_mean=("focal_basis_vs_north", "mean"),
            basis_daily_median=("focal_basis_vs_north", "median"),
            focal_lmp_daily_mean=("focal_node_lmp", "mean"),
            north_lmp_daily_mean=("north_zone_lmp", "mean"),
            temperature_daily_mean=("temperature_c", "mean"),
            temperature_daily_min=("temperature_c", "min"),
            temperature_daily_max=("temperature_c", "max"),
            lmp_hours=("focal_basis_vs_north", "count"),
            weather_hours=("temperature_c", "count"),
            henry_hub_usd_per_mmbtu=(
                "henry_hub_usd_per_mmbtu",
                "first",
            ),
            gas_fuel_cost_ccgt_usd_per_mwh=(
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "first",
            ),
            btc_price_usd=("btc_price_usd", "first"),
            btc_price_usd_lag1d=("btc_price_usd_lag1d", "first"),
            btc_log_price_lag1d_centered=(
                "btc_log_price_lag1d_centered",
                "first",
            ),
            btc_subsidy_btc_per_block=(
                "btc_subsidy_btc_per_block",
                "first",
            ),
            btc_fees_btc_per_block=(
                "btc_fees_btc_per_block",
                "first",
            ),
            btc_total_reward_btc_per_block=(
                "btc_total_reward_btc_per_block",
                "first",
            ),
            btc_block_revenue_usd=("btc_block_revenue_usd", "first"),
            btc_hashrate_th_s=("btc_hashrate_th_s", "first"),
            btc_hashprice_usd_per_ph_day=(
                "btc_hashprice_usd_per_ph_day",
                "first",
            ),
            btc_log_hashprice_lag1d_centered=(
                "btc_log_hashprice_lag1d_centered",
                "first",
            ),
        )
        .sort_values("date_local")
        .reset_index(drop=True)
    )

    # Carry hardware-scenario quantities from the daily fundamentals.
    scenario_columns: list[str] = []
    for efficiency in config.asic_efficiency_j_per_th:
        label = str(efficiency).replace(".", "_")
        scenario_columns.extend(
            [
                f"btc_break_even_power_{label}_j_th_usd_mwh",
                f"btc_energy_mwh_per_block_{label}_j_th",
            ]
        )
    scenario_daily = (
        enriched[["date_local"] + scenario_columns]
        .groupby("date_local", as_index=False)
        .first()
    )
    daily = daily.merge(
        scenario_daily,
        on="date_local",
        how="left",
        validate="one_to_one",
    )

    treatment = pd.Timestamp(config.treatment_date_local).normalize()
    start = daily["date_local"].min()
    seconds_per_year = 365.25 * 24 * 60 * 60
    daily["post"] = daily["date_local"].ge(treatment).astype("int8")
    daily["phase"] = np.where(daily["post"].eq(1), "post", "pre")
    daily["time_years"] = (
        daily["date_local"] - start
    ).dt.total_seconds() / seconds_per_year
    treatment_position = (
        treatment - start
    ).total_seconds() / seconds_per_year
    daily["post_trend_years"] = np.where(
        daily["post"].eq(1),
        daily["time_years"] - treatment_position,
        0.0,
    )
    daily["day_of_week"] = daily["date_local"].dt.dayofweek.astype("int8")
    daily["month"] = daily["date_local"].dt.month.astype("int8")
    daily["temperature_daily_mean_sq"] = (
        daily["temperature_daily_mean"] ** 2
    )
    daily["post_x_btc_log_price_lag1d_centered"] = (
        daily["post"] * daily["btc_log_price_lag1d_centered"]
    )
    daily["post_x_btc_log_hashprice_lag1d_centered"] = (
        daily["post"] * daily["btc_log_hashprice_lag1d_centered"]
    )

    # These are descriptive outputs only because they contain the LMP outcome.
    for efficiency in config.asic_efficiency_j_per_th:
        label = str(efficiency).replace(".", "_")
        break_even = f"btc_break_even_power_{label}_j_th_usd_mwh"
        energy_block = f"btc_energy_mwh_per_block_{label}_j_th"
        daily[f"btc_energy_margin_focal_{label}_j_th_usd_mwh"] = (
            daily[break_even] - daily["focal_lmp_daily_mean"]
        )
        daily[f"btc_energy_cost_block_focal_{label}_j_th_usd"] = (
            daily[energy_block] * daily["focal_lmp_daily_mean"]
        )
        daily[f"btc_energy_cost_per_btc_focal_{label}_j_th_usd"] = (
            daily[f"btc_energy_cost_block_focal_{label}_j_th_usd"]
            / daily["btc_total_reward_btc_per_block"].where(
                daily["btc_total_reward_btc_per_block"].gt(0)
            )
        )
    return daily


def compare_alcoa_node_prices(analysis: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("lmp_alcoa_dsasp", "lmp_alcoa_rynlds_drp"),
        ("basis_alcoa_dsasp_vs_north", "basis_alcoa_rynlds_drp_vs_north"),
    ]
    rows: list[dict[str, object]] = []
    for left, right in pairs:
        if left not in analysis or right not in analysis:
            continue
        values = analysis[[left, right]].dropna()
        if values.empty:
            continue
        difference = values[left] - values[right]
        rows.append(
            {
                "left_series": left,
                "right_series": right,
                "paired_observations": len(values),
                "exact_match_share": float(
                    np.isclose(
                        values[left], values[right], rtol=0.0, atol=1e-10
                    ).mean()
                ),
                "correlation": float(values[left].corr(values[right])),
                "mean_difference": float(difference.mean()),
                "median_difference": float(difference.median()),
                "maximum_absolute_difference": float(
                    difference.abs().max()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_outlier_diagnostics(analysis: pd.DataFrame) -> pd.DataFrame:
    quantiles = [0.0, 0.001, 0.005, 0.01, 0.5, 0.99, 0.995, 0.999, 1.0]
    rows: list[dict[str, object]] = []
    for outcome in [
        "focal_basis_vs_north",
        "focal_node_lmp",
        "north_zone_lmp",
    ]:
        for phase, group in analysis.groupby("phase", sort=True):
            values = pd.to_numeric(group[outcome], errors="coerce").dropna()
            row: dict[str, object] = {
                "outcome": outcome,
                "phase": phase,
                "observations": len(values),
                "mean": float(values.mean()),
                "std": float(values.std()),
            }
            for quantile, value in values.quantile(quantiles).items():
                row[f"q_{str(quantile).replace('.', '_')}"] = float(value)
            rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# MULTI-NODE AND CONDITIONAL-VOLATILITY ANALYSIS
# =============================================================================


def independent_candidate_locations(config: StudyConfig) -> list[str]:
    """Return the fixed, non-alias candidate hierarchy."""
    available = set(config.generator_locations)
    aliases = set(config.alias_locations)
    return [
        location
        for location in config.primary_node_priority
        if location in available and location not in aliases
    ]


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Return Benjamini-Hochberg adjusted p-values, preserving the index."""
    values = pd.to_numeric(p_values, errors="coerce")
    valid = values.dropna()
    adjusted = pd.Series(np.nan, index=values.index, dtype="float64")
    if valid.empty:
        return adjusted
    order = np.argsort(valid.to_numpy())
    ranked = valid.to_numpy()[order]
    count = len(ranked)
    raw_adjusted = ranked * count / np.arange(1, count + 1)
    monotone = np.minimum.accumulate(raw_adjusted[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)
    valid_indices = valid.index.to_numpy()[order]
    adjusted.loc[valid_indices] = monotone
    return adjusted


def build_candidate_basis_hourly(
    enriched: pd.DataFrame,
    node_coverage: pd.DataFrame,
    focal_location: str,
    config: StudyConfig,
) -> pd.DataFrame:
    """Create one enriched hourly panel per prespecified candidate."""
    metadata = massena_node_candidates_df.set_index("location")
    coverage = node_coverage.set_index("location")
    common_columns = [
        column
        for column in [
            "hour_utc",
            "hour_local",
            "date_local",
            "post",
            "phase",
            "time_years",
            "post_trend_years",
            "hour_of_day",
            "day_of_week",
            "month",
            "temperature_c",
            "temperature_c_sq",
            "north_zone_lmp",
            "henry_hub_usd_per_mmbtu",
            "gas_fuel_cost_ccgt_usd_per_mwh",
            "btc_price_usd",
            "btc_hashprice_usd_per_ph_day",
        ]
        if column in enriched.columns
    ]
    frames: list[pd.DataFrame] = []
    for location in config.generator_locations:
        slug = location_slug(location)
        lmp_column = f"lmp_{slug}"
        basis_column = f"basis_{slug}_vs_north"
        if lmp_column not in enriched.columns:
            continue
        frame = enriched[common_columns].copy()
        # The enriched panel stores a DataFrame in attrs for Spyder output.
        # Clear inherited attrs before concatenating candidate slices because
        # pandas otherwise attempts an ambiguous DataFrame equality check.
        frame.attrs = {}
        frame["location"] = location
        frame["location_slug"] = slug
        frame["node_lmp"] = enriched[lmp_column]
        frame["basis_vs_north"] = (
            enriched[basis_column]
            if basis_column in enriched.columns
            else frame["node_lmp"] - frame["north_zone_lmp"]
        )
        for component in ["energy", "congestion", "loss"]:
            source = f"{component}_{slug}"
            frame[f"node_{component}"] = (
                enriched[source] if source in enriched.columns else np.nan
            )

        node_metadata = (
            metadata.loc[location] if location in metadata.index else None
        )
        node_coverage_row = (
            coverage.loc[location] if location in coverage.index else None
        )
        frame["analysis_role"] = (
            "unclassified"
            if node_metadata is None
            else node_metadata["analysis_role"]
        )
        frame["independent_candidate"] = (
            False
            if node_metadata is None
            else bool(node_metadata["independent_candidate"])
        )
        frame["selection_priority"] = (
            999
            if node_metadata is None
            else int(node_metadata["selection_priority"])
        )
        frame["distance_from_alcoa_dsasp_km"] = (
            np.nan
            if node_metadata is None
            else node_metadata["distance_from_alcoa_dsasp_km"]
        )
        frame["coverage_share"] = (
            np.nan
            if node_coverage_row is None
            else node_coverage_row["coverage_share"]
        )
        frame["selected_focal"] = location == focal_location
        frames.append(frame)

    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True, sort=False)
        .sort_values(["location", "hour_utc"])
        .reset_index(drop=True)
    )


def compare_candidate_node_prices(
    analysis: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Diagnose aliases and near-duplicates across all candidate prices."""
    rows: list[dict[str, object]] = []
    locations = list(config.generator_locations)
    for index, left in enumerate(locations):
        left_column = f"lmp_{location_slug(left)}"
        if left_column not in analysis.columns:
            continue
        for right in locations[index + 1 :]:
            right_column = f"lmp_{location_slug(right)}"
            if right_column not in analysis.columns:
                continue
            values = analysis[[left_column, right_column]].dropna()
            if values.empty:
                continue
            difference = values[left_column] - values[right_column]
            exact = np.isclose(
                values[left_column],
                values[right_column],
                rtol=0.0,
                atol=1e-10,
            )
            rows.append(
                {
                    "left_location": left,
                    "right_location": right,
                    "paired_observations": len(values),
                    "exact_match_share": float(exact.mean()),
                    "is_exact_price_alias": bool(exact.all()),
                    "correlation": float(
                        values[left_column].corr(values[right_column])
                    ),
                    "mean_difference": float(difference.mean()),
                    "median_difference": float(difference.median()),
                    "standard_deviation_difference": float(
                        difference.std()
                    ),
                    "maximum_absolute_difference": float(
                        difference.abs().max()
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_candidate_mean_models(
    candidate_hourly: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Estimate the same mean-basis specification at every unique proxy."""
    smf = import_statsmodels_formula()
    formula = (
        "basis_vs_north ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ gas_fuel_cost_ccgt_usd_per_mwh "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    required = [
        "basis_vs_north",
        "post",
        "time_years",
        "post_trend_years",
        "temperature_c",
        "temperature_c_sq",
        "gas_fuel_cost_ccgt_usd_per_mwh",
        "hour_of_day",
        "day_of_week",
        "month",
    ]
    results: dict[str, object] = {}
    tables: list[pd.DataFrame] = []
    eligible_locations = independent_candidate_locations(config)
    for location in eligible_locations:
        sample = candidate_hourly.loc[
            candidate_hourly["location"].eq(location)
        ].copy()
        if sample.empty:
            continue
        usable_by_phase = (
            sample.dropna(subset=required)
            .groupby("phase")["basis_vs_north"]
            .size()
        )
        if not {"pre", "post"}.issubset(usable_by_phase.index):
            print(f"Skipping candidate mean model for {location}: no data.")
            continue
        name = f"candidate_basis_{location_slug(location)}_plus_gas"
        result, table = fit_hac_formula(
            sample,
            name,
            "basis_vs_north",
            formula,
            required,
            config.hac_max_lags,
            "hourly",
            "hour_utc",
            smf,
        )
        table.insert(0, "location", location)
        results[name] = result
        tables.append(table)

    if not tables:
        empty = pd.DataFrame()
        return results, empty, empty
    coefficients = pd.concat(tables, ignore_index=True)
    effects = coefficients.loc[
        coefficients["term"].isin(
            [
                "post",
                "post_trend_years",
                "gas_fuel_cost_ccgt_usd_per_mwh",
            ]
        )
    ].reset_index(drop=True)
    effects["p_value_fdr_bh_within_term"] = effects.groupby(
        "term", group_keys=False
    )["p_value"].transform(benjamini_hochberg)
    return results, coefficients, effects


def build_volatility_series(
    enriched: pd.DataFrame,
    candidate_hourly: pd.DataFrame,
    focal_location: str,
    config: StudyConfig,
) -> pd.DataFrame:
    """Stack the regional LMP, focal LMP, and every independent basis."""
    common = [
        "hour_utc",
        "hour_local",
        "date_local",
        "post",
        "phase",
        "time_years",
        "post_trend_years",
        "hour_of_day",
        "day_of_week",
        "month",
        "temperature_c",
        "temperature_c_sq",
        "gas_fuel_cost_ccgt_usd_per_mwh",
    ]
    frames: list[pd.DataFrame] = []

    north = enriched[common].copy()
    north.attrs = {}
    north["series_name"] = "NORTH::LMP"
    north["series_family"] = "zone_lmp"
    north["location"] = config.zone_location
    north["value"] = enriched["north_zone_lmp"]
    frames.append(north)

    focal = enriched[common].copy()
    focal.attrs = {}
    focal["series_name"] = f"{focal_location}::LMP"
    focal["series_family"] = "focal_lmp"
    focal["location"] = focal_location
    focal["value"] = enriched["focal_node_lmp"]
    frames.append(focal)

    independent = candidate_hourly.loc[
        candidate_hourly["independent_candidate"].eq(True)  # noqa: E712
    ]
    for location in independent_candidate_locations(config):
        sample = independent.loc[independent["location"].eq(location)]
        if sample.empty:
            continue
        basis = sample[common].copy()
        basis.attrs = {}
        basis["series_name"] = f"{location}::BASIS_VS_NORTH"
        basis["series_family"] = "basis"
        basis["location"] = location
        basis["value"] = sample["basis_vs_north"].to_numpy()
        frames.append(basis)

    return (
        pd.concat(frames, ignore_index=True, sort=False)
        .sort_values(["series_name", "hour_utc"])
        .reset_index(drop=True)
    )


def estimate_conditional_mean_residuals(
    volatility_series: pd.DataFrame,
    config: StudyConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Remove conditional means before comparing price dispersion."""
    smf = import_statsmodels_formula()
    formula = (
        "value ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ gas_fuel_cost_ccgt_usd_per_mwh "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    required = [
        "value",
        "post",
        "time_years",
        "post_trend_years",
        "temperature_c",
        "temperature_c_sq",
        "gas_fuel_cost_ccgt_usd_per_mwh",
        "hour_of_day",
        "day_of_week",
        "month",
    ]
    output = volatility_series.copy()
    output["conditional_mean"] = np.nan
    output["conditional_residual"] = np.nan
    results: dict[str, object] = {}
    for series_name, indices in output.groupby("series_name").groups.items():
        sample = output.loc[indices].dropna(subset=required).copy()
        if sample.empty or sample["post"].nunique() != 2:
            continue
        result = smf.ols(formula, data=sample).fit()
        output.loc[sample.index, "conditional_mean"] = result.fittedvalues
        output.loc[sample.index, "conditional_residual"] = result.resid
        results[str(series_name)] = result
    return output, results


def robust_dispersion_summary(
    residuals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Summarize raw levels and conditional residual distributions."""
    rows: list[dict[str, object]] = []
    measurements = {
        "raw_value": "value",
        "conditional_residual": "conditional_residual",
    }
    quantiles = sorted(set((0.0, *config.tail_probabilities, 0.5, 1.0)))
    for (series_name, family, location), series_data in residuals.groupby(
        ["series_name", "series_family", "location"],
        sort=True,
    ):
        for phase, phase_data in series_data.groupby("phase", sort=True):
            for measurement, column in measurements.items():
                values = pd.to_numeric(
                    phase_data[column], errors="coerce"
                ).dropna()
                if values.empty:
                    continue
                median = float(values.median())
                row: dict[str, object] = {
                    "series_name": series_name,
                    "series_family": family,
                    "location": location,
                    "phase": phase,
                    "measurement": measurement,
                    "observations": len(values),
                    "mean": float(values.mean()),
                    "variance": float(values.var(ddof=1)),
                    "standard_deviation": float(values.std(ddof=1)),
                    "median": median,
                    "median_absolute_deviation": float(
                        (values - median).abs().median()
                    ),
                    "interquartile_range": float(
                        values.quantile(0.75) - values.quantile(0.25)
                    ),
                    "skewness": float(values.skew()),
                    "excess_kurtosis": float(values.kurt()),
                }
                for probability, value in values.quantile(quantiles).items():
                    label = str(probability).replace(".", "_")
                    row[f"q_{label}"] = float(value)
                rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_variance_ratio(
    pre: pd.DataFrame,
    post: pd.DataFrame,
    config: StudyConfig,
    rng: np.random.Generator,
) -> tuple[float, float, float, int, int]:
    """Week-block bootstrap CI for the post/pre residual variance ratio."""

    def block_moments(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.dropna(
            subset=["date_local", "conditional_residual"]
        ).copy()
        first_date = data["date_local"].min()
        data["block"] = (
            (data["date_local"] - first_date).dt.days
            // config.variance_bootstrap_block_days
        )
        data["residual_squared"] = data["conditional_residual"] ** 2
        return (
            data.groupby("block", as_index=False)
            .agg(
                n=("conditional_residual", "size"),
                total=("conditional_residual", "sum"),
                total_squared=("residual_squared", "sum"),
            )
        )

    def sampled_variances(blocks: pd.DataFrame) -> np.ndarray:
        draws = config.variance_bootstrap_draws
        number_of_blocks = len(blocks)
        indices = rng.integers(
            0,
            number_of_blocks,
            size=(draws, number_of_blocks),
        )
        n = blocks["n"].to_numpy()[indices].sum(axis=1)
        total = blocks["total"].to_numpy()[indices].sum(axis=1)
        total_squared = (
            blocks["total_squared"].to_numpy()[indices].sum(axis=1)
        )
        return (total_squared - total**2 / n) / (n - 1)

    pre_blocks = block_moments(pre)
    post_blocks = block_moments(post)
    if len(pre_blocks) < 2 or len(post_blocks) < 2:
        return np.nan, np.nan, np.nan, len(pre_blocks), len(post_blocks)
    pre_values = pre["conditional_residual"].dropna()
    post_values = post["conditional_residual"].dropna()
    observed = float(post_values.var(ddof=1) / pre_values.var(ddof=1))
    ratios = sampled_variances(post_blocks) / sampled_variances(pre_blocks)
    lower, upper = np.nanquantile(ratios, [0.025, 0.975])
    return observed, float(lower), float(upper), len(pre_blocks), len(post_blocks)


def run_variance_tests(
    residuals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Run residual Brown-Forsythe and block-bootstrap variance comparisons."""
    try:
        from scipy.stats import levene
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "scipy is required for Brown-Forsythe variance tests. In "
            "Spyder's IPython console run:\n\n"
            "    import sys\n"
            f"    !\"{sys.executable}\" -m pip install --upgrade scipy\n"
        ) from error

    rng = np.random.default_rng(config.variance_random_seed)
    rows: list[dict[str, object]] = []
    for (series_name, family, location), series_data in residuals.groupby(
        ["series_name", "series_family", "location"],
        sort=True,
    ):
        pre_frame = series_data.loc[series_data["phase"].eq("pre")]
        post_frame = series_data.loc[series_data["phase"].eq("post")]
        pre = pre_frame["conditional_residual"].dropna()
        post = post_frame["conditional_residual"].dropna()
        if len(pre) < 3 or len(post) < 3:
            continue
        statistic, p_value = levene(pre, post, center="median")
        ratio, ci_low, ci_high, pre_blocks, post_blocks = (
            bootstrap_variance_ratio(
                pre_frame,
                post_frame,
                config,
                rng,
            )
        )
        rows.append(
            {
                "series_name": series_name,
                "series_family": family,
                "location": location,
                "pre_observations": len(pre),
                "post_observations": len(post),
                "pre_variance": float(pre.var(ddof=1)),
                "post_variance": float(post.var(ddof=1)),
                "post_pre_variance_ratio": ratio,
                "variance_change_percent": 100.0 * (ratio - 1.0),
                "block_bootstrap_ci_95_low": ci_low,
                "block_bootstrap_ci_95_high": ci_high,
                "block_bootstrap_ci_excludes_one": bool(
                    np.isfinite(ci_low)
                    and np.isfinite(ci_high)
                    and (ci_low > 1.0 or ci_high < 1.0)
                ),
                "variance_direction": (
                    "higher" if ratio > 1.0 else "lower"
                ),
                "bootstrap_draws": config.variance_bootstrap_draws,
                "block_days": config.variance_bootstrap_block_days,
                "pre_blocks": pre_blocks,
                "post_blocks": post_blocks,
                "brown_forsythe_statistic": float(statistic),
                "brown_forsythe_p_value_naive": float(p_value),
                "serial_dependence_guardrail": (
                    "Use the block-bootstrap CI for inference; the "
                    "Brown-Forsythe p-value assumes independent hours."
                ),
            }
        )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["brown_forsythe_p_value_fdr_bh_naive"] = output.groupby(
            "series_family", group_keys=False
        )["brown_forsythe_p_value_naive"].transform(benjamini_hochberg)
    return output


def build_tail_risk_results(
    residuals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Compare post-treatment tail frequencies at fixed pre-period cutoffs."""
    rows: list[dict[str, object]] = []
    for (series_name, family, location), series_data in residuals.groupby(
        ["series_name", "series_family", "location"],
        sort=True,
    ):
        pre = series_data.loc[
            series_data["phase"].eq("pre"), "conditional_residual"
        ].dropna()
        post = series_data.loc[
            series_data["phase"].eq("post"), "conditional_residual"
        ].dropna()
        if pre.empty or post.empty:
            continue
        for probability in config.tail_probabilities:
            threshold = float(pre.quantile(probability))
            if probability < 0.5:
                tail = "lower"
                pre_share = float(pre.le(threshold).mean())
                post_share = float(post.le(threshold).mean())
                operator = "<="
            else:
                tail = "upper"
                pre_share = float(pre.ge(threshold).mean())
                post_share = float(post.ge(threshold).mean())
                operator = ">="
            rows.append(
                {
                    "series_name": series_name,
                    "series_family": family,
                    "location": location,
                    "tail": tail,
                    "pre_quantile_probability": probability,
                    "operator": operator,
                    "fixed_pre_threshold": threshold,
                    "pre_exceedance_share": pre_share,
                    "post_exceedance_share": post_share,
                    "change_percentage_points": 100.0
                    * (post_share - pre_share),
                    "post_pre_risk_ratio": (
                        post_share / pre_share if pre_share > 0 else np.nan
                    ),
                    "interpretation": (
                        "Descriptive fixed-threshold tail comparison; "
                        "inspect volatility ITS and block-bootstrap results "
                        "for time-series inference."
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_daily_volatility(
    residuals: pd.DataFrame,
    config: StudyConfig,
) -> pd.DataFrame:
    """Aggregate conditional hourly residuals into daily volatility measures."""
    data = residuals.dropna(
        subset=["date_local", "conditional_residual"]
    ).copy()
    data["residual_squared"] = data["conditional_residual"] ** 2
    data["downside_squared"] = np.where(
        data["conditional_residual"].lt(0),
        data["residual_squared"],
        0.0,
    )
    data["upside_squared"] = np.where(
        data["conditional_residual"].gt(0),
        data["residual_squared"],
        0.0,
    )
    data["absolute_residual"] = data["conditional_residual"].abs()
    daily = (
        data.groupby(
            ["series_name", "series_family", "location", "date_local"],
            as_index=False,
        )
        .agg(
            usable_hours=("conditional_residual", "size"),
            conditional_residual_mean=("conditional_residual", "mean"),
            realized_variance=("residual_squared", "mean"),
            downside_semivariance=("downside_squared", "mean"),
            upside_semivariance=("upside_squared", "mean"),
            median_absolute_residual=("absolute_residual", "median"),
            post=("post", "first"),
            phase=("phase", "first"),
            time_years=("time_years", "first"),
            post_trend_years=("post_trend_years", "first"),
            temperature_daily_mean=("temperature_c", "mean"),
            gas_fuel_cost_ccgt_usd_per_mwh=(
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "first",
            ),
        )
    )
    daily = daily.loc[
        daily["usable_hours"].ge(config.minimum_daily_price_hours)
    ].copy()
    daily["realized_volatility"] = np.sqrt(daily["realized_variance"])
    daily["temperature_daily_mean_sq"] = (
        daily["temperature_daily_mean"] ** 2
    )
    daily["day_of_week"] = daily["date_local"].dt.dayofweek.astype("int8")
    daily["month"] = daily["date_local"].dt.month.astype("int8")
    for source in [
        "realized_variance",
        "downside_semivariance",
        "upside_semivariance",
    ]:
        daily[f"log_{source}"] = np.log(
            daily[source] + config.volatility_log_epsilon
        )
    return daily.sort_values(["series_name", "date_local"]).reset_index(
        drop=True
    )


def run_volatility_its_models(
    daily_volatility: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Estimate immediate and slope changes in conditional volatility."""
    smf = import_statsmodels_formula()
    controls = (
        "post + time_years + post_trend_years "
        "+ temperature_daily_mean + temperature_daily_mean_sq "
        "+ gas_fuel_cost_ccgt_usd_per_mwh "
        "+ C(day_of_week) + C(month)"
    )
    base_required = [
        "post",
        "time_years",
        "post_trend_years",
        "temperature_daily_mean",
        "temperature_daily_mean_sq",
        "gas_fuel_cost_ccgt_usd_per_mwh",
        "day_of_week",
        "month",
    ]
    outcomes = [
        "log_realized_variance",
        "log_downside_semivariance",
        "log_upside_semivariance",
    ]
    results: dict[str, object] = {}
    tables: list[pd.DataFrame] = []
    for series_name, sample in daily_volatility.groupby(
        "series_name", sort=True
    ):
        family = str(sample["series_family"].iloc[0])
        location = str(sample["location"].iloc[0])
        for outcome in outcomes:
            name = (
                f"volatility_{location_slug(location)}_"
                f"{family}_{outcome.removeprefix('log_')}"
            )
            result, table = fit_hac_formula(
                sample,
                name,
                outcome,
                f"{outcome} ~ {controls}",
                base_required + [outcome],
                config.daily_hac_max_lags,
                "daily",
                "date_local",
                smf,
            )
            table.insert(0, "location", location)
            table.insert(0, "series_family", family)
            table.insert(0, "series_name", series_name)
            results[name] = result
            tables.append(table)

    if not tables:
        empty = pd.DataFrame()
        return results, empty, empty
    coefficients = pd.concat(tables, ignore_index=True)
    key = coefficients.loc[
        coefficients["term"].isin(["post", "post_trend_years"])
    ].copy()
    key["multiplicative_effect"] = np.exp(key["estimate"])
    key["percent_change"] = 100.0 * np.expm1(key["estimate"])
    key["percent_change_ci_95_low"] = 100.0 * np.expm1(
        key["ci_95_low"]
    )
    key["percent_change_ci_95_high"] = 100.0 * np.expm1(
        key["ci_95_high"]
    )
    key["p_value_fdr_bh_within_family_outcome_term"] = key.groupby(
        ["series_family", "outcome", "term"],
        group_keys=False,
    )["p_value"].transform(benjamini_hochberg)
    key["p_value_fdr_bh_all_volatility_tests"] = benjamini_hochberg(
        key["p_value"]
    )
    return results, coefficients, key.reset_index(drop=True)


def make_volatility_figure(
    candidate_hourly: pd.DataFrame,
    daily_volatility: pd.DataFrame,
    variance_tests: pd.DataFrame,
    config: StudyConfig,
) -> object | None:
    """Plot multi-node basis levels, conditional volatility, and ratios."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Volatility plot skipped: matplotlib is not installed.")
        return None

    treatment = pd.Timestamp(config.treatment_date_local)
    independent = candidate_hourly.loc[
        candidate_hourly["independent_candidate"].eq(True)  # noqa: E712
    ].copy()
    basis_daily = (
        independent.groupby(["date_local", "location"], as_index=False)[
            "basis_vs_north"
        ]
        .mean()
        .pivot(index="date_local", columns="location", values="basis_vs_north")
        .sort_index()
    )
    basis_rolling = basis_daily.rolling(30, min_periods=10).mean()

    basis_volatility = daily_volatility.loc[
        daily_volatility["series_family"].eq("basis")
    ].copy()
    volatility_wide = (
        basis_volatility.pivot(
            index="date_local",
            columns="location",
            values="realized_volatility",
        )
        .sort_index()
        .rolling(30, min_periods=10)
        .mean()
    )

    figure, axes = plt.subplots(3, 1, figsize=(12, 13))
    for location in basis_rolling.columns:
        axes[0].plot(
            basis_rolling.index,
            basis_rolling[location],
            linewidth=1.1,
            label=location,
        )
    axes[0].axhline(0.0, color="0.35", linewidth=0.8)
    axes[0].set_ylabel("30-day mean basis\n($/MWh)")
    axes[0].legend(loc="upper right", ncol=2, fontsize=8)

    for location in volatility_wide.columns:
        axes[1].plot(
            volatility_wide.index,
            volatility_wide[location],
            linewidth=1.1,
            label=location,
        )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("30-day conditional\nvolatility ($/MWh, log)")
    axes[1].legend(loc="upper right", ncol=2, fontsize=8)

    ratios = variance_tests.loc[
        variance_tests["series_family"].eq("basis")
    ].sort_values("post_pre_variance_ratio")
    positions = np.arange(len(ratios))
    if not ratios.empty:
        estimate = ratios["post_pre_variance_ratio"].to_numpy()
        lower = ratios["block_bootstrap_ci_95_low"].to_numpy()
        upper = ratios["block_bootstrap_ci_95_high"].to_numpy()
        axes[2].errorbar(
            estimate,
            positions,
            xerr=[estimate - lower, upper - estimate],
            fmt="o",
            color="#6a3d9a",
            ecolor="0.45",
            capsize=3,
        )
        axes[2].set_yticks(positions)
        axes[2].set_yticklabels(ratios["location"])
        axes[2].set_xscale("log")
    axes[2].axvline(1.0, color="#d62728", linestyle="--")
    axes[2].set_xlabel("Post/pre conditional-variance ratio (log scale)")
    axes[2].set_ylabel("Basis series")

    for axis in axes[:2]:
        axis.axvline(treatment, color="#d62728", linestyle="--")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle("Massena multi-node basis and conditional volatility")
    figure.tight_layout()
    plt.show()
    return figure


# =============================================================================
# FUNDAMENTALS-AWARE ROBUSTNESS MODELS
# =============================================================================


def fit_hac_formula(
    data: pd.DataFrame,
    model_name: str,
    outcome: str,
    formula: str,
    required: list[str],
    max_lags: int,
    frequency: str,
    time_column: str,
    smf,
) -> tuple[object, pd.DataFrame]:
    model_data = data.dropna(subset=list(dict.fromkeys(required))).copy()
    if model_data.empty or model_data["post"].nunique() != 2:
        raise RuntimeError(
            f"{model_name} lacks usable observations in both periods."
        )
    result = smf.ols(formula, data=model_data).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": max_lags},
    )
    confidence = result.conf_int()
    table = pd.DataFrame(
        {
            "model": model_name,
            "outcome": outcome,
            "frequency": frequency,
            "term": result.params.index,
            "estimate": result.params.values,
            "std_error_hac": result.bse.values,
            "t_statistic": result.tvalues.values,
            "p_value": result.pvalues.values,
            "ci_95_low": confidence.iloc[:, 0].values,
            "ci_95_high": confidence.iloc[:, 1].values,
            "nobs": int(result.nobs),
            "r_squared": float(result.rsquared),
            "sample_start": model_data[time_column].min(),
            "sample_end": model_data[time_column].max(),
            "formula": formula,
        }
    )
    return result, table


def import_statsmodels_formula():
    try:
        import statsmodels.formula.api as smf
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "statsmodels is required. In Spyder's IPython console run:\n\n"
            "    import sys\n"
            f"    !\"{sys.executable}\" -m pip install --upgrade "
            "statsmodels\n"
        ) from error
    return smf


def run_fundamentals_robustness_models(
    enriched: pd.DataFrame,
    daily: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Fit the nested baseline, gas, BTC-price, and hashprice models."""
    smf = import_statsmodels_formula()
    hourly_controls = (
        "post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    daily_controls = (
        "post + time_years + post_trend_years "
        "+ temperature_daily_mean + temperature_daily_mean_sq "
        "+ C(day_of_week) + C(month)"
    )
    hourly_required = [
        "post",
        "time_years",
        "post_trend_years",
        "temperature_c",
        "temperature_c_sq",
        "hour_of_day",
        "day_of_week",
        "month",
    ]
    daily_required = [
        "post",
        "time_years",
        "post_trend_years",
        "temperature_daily_mean",
        "temperature_daily_mean_sq",
        "day_of_week",
        "month",
    ]
    specifications: list[dict[str, object]] = [
        {
            "data": enriched,
            "name": "hourly_basis_baseline",
            "outcome": "focal_basis_vs_north",
            "formula": f"focal_basis_vs_north ~ {hourly_controls}",
            "required": hourly_required + ["focal_basis_vs_north"],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": enriched,
            "name": "hourly_basis_plus_gas",
            "outcome": "focal_basis_vs_north",
            "formula": (
                f"focal_basis_vs_north ~ {hourly_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh"
            ),
            "required": hourly_required
            + [
                "focal_basis_vs_north",
                "gas_fuel_cost_ccgt_usd_per_mwh",
            ],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": enriched,
            "name": "hourly_focal_lmp_plus_gas",
            "outcome": "focal_node_lmp",
            "formula": (
                f"focal_node_lmp ~ {hourly_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh"
            ),
            "required": hourly_required
            + ["focal_node_lmp", "gas_fuel_cost_ccgt_usd_per_mwh"],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": enriched,
            "name": "hourly_north_lmp_plus_gas",
            "outcome": "north_zone_lmp",
            "formula": (
                f"north_zone_lmp ~ {hourly_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh"
            ),
            "required": hourly_required
            + ["north_zone_lmp", "gas_fuel_cost_ccgt_usd_per_mwh"],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": enriched,
            "name": "hourly_basis_btc_price_benchmark",
            "outcome": "focal_basis_vs_north",
            "formula": (
                f"focal_basis_vs_north ~ {hourly_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh "
                "+ btc_log_price_lag1d_centered "
                "+ post_x_btc_log_price_lag1d_centered"
            ),
            "required": hourly_required
            + [
                "focal_basis_vs_north",
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "btc_log_price_lag1d_centered",
                "post_x_btc_log_price_lag1d_centered",
            ],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": enriched,
            "name": "hourly_basis_hashprice_mechanism",
            "outcome": "focal_basis_vs_north",
            "formula": (
                f"focal_basis_vs_north ~ {hourly_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh "
                "+ btc_log_hashprice_lag1d_centered "
                "+ post_x_btc_log_hashprice_lag1d_centered"
            ),
            "required": hourly_required
            + [
                "focal_basis_vs_north",
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "btc_log_hashprice_lag1d_centered",
                "post_x_btc_log_hashprice_lag1d_centered",
            ],
            "lags": config.hac_max_lags,
            "frequency": "hourly",
            "time": "hour_utc",
        },
        {
            "data": daily,
            "name": "daily_mean_basis_baseline",
            "outcome": "basis_daily_mean",
            "formula": f"basis_daily_mean ~ {daily_controls}",
            "required": daily_required + ["basis_daily_mean"],
            "lags": config.daily_hac_max_lags,
            "frequency": "daily",
            "time": "date_local",
        },
        {
            "data": daily,
            "name": "daily_median_basis_baseline",
            "outcome": "basis_daily_median",
            "formula": f"basis_daily_median ~ {daily_controls}",
            "required": daily_required + ["basis_daily_median"],
            "lags": config.daily_hac_max_lags,
            "frequency": "daily",
            "time": "date_local",
        },
        {
            "data": daily,
            "name": "daily_mean_basis_plus_gas",
            "outcome": "basis_daily_mean",
            "formula": (
                f"basis_daily_mean ~ {daily_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh"
            ),
            "required": daily_required
            + ["basis_daily_mean", "gas_fuel_cost_ccgt_usd_per_mwh"],
            "lags": config.daily_hac_max_lags,
            "frequency": "daily",
            "time": "date_local",
        },
        {
            "data": daily,
            "name": "daily_mean_basis_btc_price_benchmark",
            "outcome": "basis_daily_mean",
            "formula": (
                f"basis_daily_mean ~ {daily_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh "
                "+ btc_log_price_lag1d_centered "
                "+ post_x_btc_log_price_lag1d_centered"
            ),
            "required": daily_required
            + [
                "basis_daily_mean",
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "btc_log_price_lag1d_centered",
                "post_x_btc_log_price_lag1d_centered",
            ],
            "lags": config.daily_hac_max_lags,
            "frequency": "daily",
            "time": "date_local",
        },
        {
            "data": daily,
            "name": "daily_mean_basis_hashprice_mechanism",
            "outcome": "basis_daily_mean",
            "formula": (
                f"basis_daily_mean ~ {daily_controls} "
                "+ gas_fuel_cost_ccgt_usd_per_mwh "
                "+ btc_log_hashprice_lag1d_centered "
                "+ post_x_btc_log_hashprice_lag1d_centered"
            ),
            "required": daily_required
            + [
                "basis_daily_mean",
                "gas_fuel_cost_ccgt_usd_per_mwh",
                "btc_log_hashprice_lag1d_centered",
                "post_x_btc_log_hashprice_lag1d_centered",
            ],
            "lags": config.daily_hac_max_lags,
            "frequency": "daily",
            "time": "date_local",
        },
    ]

    for tail in config.winsor_tail_shares:
        label = str(tail).replace("0.", "").rstrip("0")
        outcome = f"focal_basis_winsor_{label}"
        specifications.append(
            {
                "data": enriched,
                "name": f"hourly_basis_winsor_{label}",
                "outcome": outcome,
                "formula": f"{outcome} ~ {hourly_controls}",
                "required": hourly_required + [outcome],
                "lags": config.hac_max_lags,
                "frequency": "hourly",
                "time": "hour_utc",
            }
        )

    results: dict[str, object] = {}
    tables: list[pd.DataFrame] = []
    for spec in specifications:
        name = str(spec["name"])
        print(f"Fitting {name}...")
        result, table = fit_hac_formula(
            data=spec["data"],
            model_name=name,
            outcome=str(spec["outcome"]),
            formula=str(spec["formula"]),
            required=spec["required"],
            max_lags=int(spec["lags"]),
            frequency=str(spec["frequency"]),
            time_column=str(spec["time"]),
            smf=smf,
        )
        results[name] = result
        tables.append(table)
    return results, pd.concat(tables, ignore_index=True)


def recompute_segmented_terms(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    result = frame.copy()
    timestamps = pd.to_datetime(result["hour_local"])
    start = timestamps.min()
    seconds_per_year = 365.25 * 24 * 60 * 60
    result["post"] = timestamps.ge(cutoff).astype("int8")
    result["phase"] = np.where(result["post"].eq(1), "post", "pre")
    result["time_years"] = (
        timestamps - start
    ).dt.total_seconds() / seconds_per_year
    cutoff_position = (cutoff - start).total_seconds() / seconds_per_year
    result["post_trend_years"] = np.where(
        result["post"].eq(1),
        result["time_years"] - cutoff_position,
        0.0,
    )
    return result


def run_window_sensitivity(
    enriched: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame]:
    smf = import_statsmodels_formula()
    treatment = pd.Timestamp(
        config.treatment_date_local,
        tz=config.timezone,
    )
    formula = (
        "focal_basis_vs_north ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    required = [
        "focal_basis_vs_north",
        "post",
        "time_years",
        "post_trend_years",
        "temperature_c",
        "temperature_c_sq",
        "hour_of_day",
        "day_of_week",
        "month",
    ]
    results: dict[str, object] = {}
    rows: list[pd.DataFrame] = []
    for years in config.robustness_window_years:
        lower = treatment - pd.DateOffset(years=years)
        upper = treatment + pd.DateOffset(years=years)
        sample = enriched.loc[
            enriched["hour_local"].ge(lower)
            & enriched["hour_local"].lt(upper)
        ].copy()
        sample = recompute_segmented_terms(sample, treatment)
        name = f"basis_window_{years}y_each_side"
        result, table = fit_hac_formula(
            sample,
            name,
            "focal_basis_vs_north",
            formula,
            required,
            config.hac_max_lags,
            "hourly",
            "hour_utc",
            smf,
        )
        results[name] = result
        selected = table.loc[
            table["term"].isin(["post", "post_trend_years"])
        ].copy()
        selected.insert(0, "years_each_side", years)
        rows.append(selected)
    return results, pd.concat(rows, ignore_index=True)


def build_placebo_cutoffs(
    start: pd.Timestamp,
    end: pd.Timestamp,
    treatment: pd.Timestamp,
    config: StudyConfig,
) -> list[pd.Timestamp]:
    margin = pd.DateOffset(years=config.placebo_window_years)
    first = start + margin
    last = end - margin
    cutoffs: list[pd.Timestamp] = []
    current = first
    while current <= last:
        cutoffs.append(current)
        current = current + pd.DateOffset(
            months=config.placebo_spacing_months
        )
    cutoffs.append(treatment)
    return sorted(set(cutoffs))


def run_placebo_tests(
    enriched: pd.DataFrame,
    config: StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame]:
    smf = import_statsmodels_formula()
    treatment = pd.Timestamp(
        config.treatment_date_local,
        tz=config.timezone,
    )
    start = enriched["hour_local"].min().normalize()
    end = (enriched["hour_local"].max() + pd.Timedelta(hours=1)).normalize()
    formula = (
        "focal_basis_vs_north ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    required = [
        "focal_basis_vs_north",
        "post",
        "time_years",
        "post_trend_years",
        "temperature_c",
        "temperature_c_sq",
        "hour_of_day",
        "day_of_week",
        "month",
    ]
    results: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    years = config.placebo_window_years
    for cutoff in build_placebo_cutoffs(start, end, treatment, config):
        lower = cutoff - pd.DateOffset(years=years)
        upper = cutoff + pd.DateOffset(years=years)
        sample = enriched.loc[
            enriched["hour_local"].ge(lower)
            & enriched["hour_local"].lt(upper)
        ].copy()
        sample = recompute_segmented_terms(sample, cutoff)
        name = f"placebo_{cutoff.strftime('%Y_%m_%d')}"
        result, table = fit_hac_formula(
            sample,
            name,
            "focal_basis_vs_north",
            formula,
            required,
            config.hac_max_lags,
            "hourly",
            "hour_utc",
            smf,
        )
        results[name] = result
        for term in ["post", "post_trend_years"]:
            selected = table.loc[table["term"].eq(term)].iloc[0]
            rows.append(
                {
                    "cutoff_local": cutoff,
                    "is_actual_treatment": cutoff == treatment,
                    "window_years_each_side": years,
                    "term": term,
                    "estimate": selected["estimate"],
                    "std_error_hac": selected["std_error_hac"],
                    "p_value": selected["p_value"],
                    "ci_95_low": selected["ci_95_low"],
                    "ci_95_high": selected["ci_95_high"],
                    "nobs": selected["nobs"],
                }
            )
    return results, pd.DataFrame(rows)


def run_monthly_event_study(
    daily: pd.DataFrame,
    config: StudyConfig,
) -> tuple[object, pd.DataFrame]:
    smf = import_statsmodels_formula()
    treatment = pd.Timestamp(config.treatment_date_local).normalize()
    data = daily.copy()
    data["event_month"] = (
        (data["date_local"].dt.year - treatment.year) * 12
        + data["date_local"].dt.month
        - treatment.month
    ).astype(int)
    data = data.loc[data["event_month"].between(-36, 35)].copy()
    formula = (
        "basis_daily_mean ~ "
        "C(event_month, Treatment(reference=-1)) "
        "+ temperature_daily_mean + temperature_daily_mean_sq "
        "+ gas_fuel_cost_ccgt_usd_per_mwh + C(day_of_week)"
    )
    required = [
        "basis_daily_mean",
        "event_month",
        "temperature_daily_mean",
        "temperature_daily_mean_sq",
        "gas_fuel_cost_ccgt_usd_per_mwh",
        "day_of_week",
    ]
    model_data = data.dropna(subset=required).copy()
    result = smf.ols(formula, data=model_data).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": config.daily_hac_max_lags},
    )
    confidence = result.conf_int()
    prefix = "C(event_month, Treatment(reference=-1))[T."
    rows: list[dict[str, object]] = []
    for term in result.params.index:
        if term.startswith(prefix) and term.endswith("]"):
            rows.append(
                {
                    "event_month": int(float(term[len(prefix) : -1])),
                    "estimate": float(result.params[term]),
                    "std_error_hac": float(result.bse[term]),
                    "p_value": float(result.pvalues[term]),
                    "ci_95_low": float(confidence.loc[term, 0]),
                    "ci_95_high": float(confidence.loc[term, 1]),
                    "reference_month": False,
                    "nobs": int(result.nobs),
                    "formula": formula,
                }
            )
    rows.append(
        {
            "event_month": -1,
            "estimate": 0.0,
            "std_error_hac": np.nan,
            "p_value": np.nan,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "reference_month": True,
            "nobs": int(result.nobs),
            "formula": formula,
        }
    )
    return result, pd.DataFrame(rows).sort_values("event_month")


def select_robustness_key_results(
    coefficients: pd.DataFrame,
) -> pd.DataFrame:
    terms = {
        "post",
        "post_trend_years",
        "gas_fuel_cost_ccgt_usd_per_mwh",
        "btc_log_price_lag1d_centered",
        "post_x_btc_log_price_lag1d_centered",
        "btc_log_hashprice_lag1d_centered",
        "post_x_btc_log_hashprice_lag1d_centered",
    }
    return coefficients.loc[
        coefficients["term"].isin(terms),
        [
            "model",
            "outcome",
            "frequency",
            "term",
            "estimate",
            "std_error_hac",
            "p_value",
            "ci_95_low",
            "ci_95_high",
            "nobs",
            "r_squared",
        ],
    ].reset_index(drop=True)


def build_mining_economics_output(
    daily: pd.DataFrame,
) -> pd.DataFrame:
    prefixes = (
        "btc_",
        "gas_fuel_cost_",
        "henry_hub_",
    )
    columns = [
        "date_local",
        "phase",
        "focal_lmp_daily_mean",
        "north_lmp_daily_mean",
    ]
    columns.extend(
        column
        for column in daily.columns
        if column.startswith(prefixes) and column not in columns
    )
    return daily[columns].copy()


def make_integrated_robustness_figure(
    daily: pd.DataFrame,
    event_study: pd.DataFrame,
    config: StudyConfig,
) -> object | None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("Robustness plot skipped: matplotlib is not installed.")
        return None

    treatment = pd.Timestamp(config.treatment_date_local)
    plot_data = daily.set_index("date_local").copy()
    plot_data["basis_30d"] = plot_data["basis_daily_mean"].rolling(
        30, min_periods=10
    ).mean()
    figure, axes = plt.subplots(4, 1, figsize=(12, 14))

    axes[0].plot(
        plot_data.index,
        plot_data["basis_daily_mean"],
        color="0.80",
        linewidth=0.6,
        label="Daily mean basis",
    )
    axes[0].plot(
        plot_data.index,
        plot_data["basis_30d"],
        color="#6a3d9a",
        linewidth=1.5,
        label="30-day mean",
    )
    axes[0].axhline(0, color="0.35", linewidth=0.8)
    axes[0].set_ylabel("Node - NORTH\n($/MWh)")
    axes[0].legend(loc="upper right")

    event = event_study.loc[~event_study["reference_month"]]
    axes[1].errorbar(
        event["event_month"],
        event["estimate"],
        yerr=1.96 * event["std_error_hac"],
        fmt="o",
        markersize=3,
        linewidth=0.8,
        color="#1f77b4",
        ecolor="0.55",
    )
    axes[1].scatter([-1], [0], color="#d62728", marker="s", zorder=3)
    axes[1].axhline(0, color="0.35", linewidth=0.8)
    axes[1].set_ylabel("Event coefficient")
    axes[1].set_xlabel("Months relative to May 2018")

    axes[2].plot(
        plot_data.index,
        plot_data["btc_hashprice_usd_per_ph_day"],
        color="#2ca02c",
        linewidth=1.0,
    )
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Hashprice\n($/PH/day, log)")

    for efficiency in config.asic_efficiency_j_per_th:
        label = str(efficiency).replace(".", "_")
        column = f"btc_break_even_power_{label}_j_th_usd_mwh"
        axes[3].plot(
            plot_data.index,
            plot_data[column],
            linewidth=1.0,
            label=f"{efficiency:g} J/TH",
        )
    axes[3].plot(
        plot_data.index,
        plot_data["focal_lmp_daily_mean"],
        color="black",
        linewidth=0.8,
        alpha=0.7,
        label="Focal daily LMP",
    )
    axes[3].set_yscale("symlog", linthresh=10)
    axes[3].set_ylabel("Break-even vs LMP\n($/MWh, symlog)")
    axes[3].set_xlabel("Local calendar date")
    axes[3].legend(loc="upper right", ncol=2)

    for axis in [axes[0], axes[2], axes[3]]:
        axis.axvline(treatment, color="#d62728", linestyle="--")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle(
        "Massena LMP robustness and Bitcoin-mining economics"
    )
    figure.tight_layout()
    plt.show()
    return figure


# =============================================================================
# ORCHESTRATION
# =============================================================================


def print_key_coefficients(coefficients: pd.DataFrame) -> None:
    if coefficients.empty:
        return
    key = coefficients.loc[
        coefficients["term"].isin(["post", "post_trend_years"]),
        [
            "model",
            "term",
            "estimate",
            "std_error_hac",
            "p_value",
            "ci_95_low",
            "ci_95_high",
        ],
    ]
    print("\nBASELINE MODEL KEY COEFFICIENTS")
    print("-------------------------------")
    print(key.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(
        "\nThese are descriptive interrupted-time-series estimates. The "
        "basis model is the most locally targeted, but none is yet a final "
        "causal design."
    )


def run_study(config: StudyConfig) -> dict[str, object]:
    """Download, merge, model, and return all user-facing in-memory objects."""
    STATUS_ROWS.clear()
    API_USAGE_ROWS.clear()
    start_local, treatment_local, end_local = study_window(config)
    validate_study_window(start_local, treatment_local, end_local)

    print("MASSENA MULTI-NODE LMP + VOLATILITY ANALYSIS")
    print("============================================")
    print(f"Python executable: {sys.executable}")
    print(f"Study start:      {start_local}")
    print(f"Treatment:        {treatment_local}")
    print(f"Study end:        {end_local} (exclusive)")
    print("Storage:          in-memory DataFrames only; no CSV export")
    source_preference = config.lmp_source.strip().lower()
    valid_sources = {"auto", "gridstatusio", "nyiso_https"}
    if source_preference not in valid_sources:
        raise ValueError(
            f"lmp_source must be one of {sorted(valid_sources)}; "
            f"received {config.lmp_source!r}."
        )

    expected_hours = len(
        pd.date_range(
            start_local.tz_convert("UTC"),
            end_local.tz_convert("UTC"),
            freq="h",
            inclusive="left",
        )
    )
    probe_count = (
        len(config.generator_locations)
        * len(range(start_local.year, end_local.year))
        * 24
    )
    hosted_location_count = (
        len(requested_locations(config))
        if config.download_all_candidate_nodes
        else 2
    )
    estimated_hosted_rows = probe_count + expected_hours * hosted_location_count

    client = None
    usage_before: dict[str, object] | None = None
    lmp_source_used = "nyiso_https"
    if source_preference in {"auto", "gridstatusio"}:
        try:
            client = require_gridstatusio()
            print("GridStatus.io key: detected (value not displayed)")
            usage_before = get_api_usage_row(client, "before_lmp_selection")
            if usage_before is not None:
                API_USAGE_ROWS.append(usage_before)
        except RuntimeError as error:
            if source_preference == "gridstatusio":
                raise
            print(
                "GridStatus.io hosted route unavailable: "
                f"{str(error).splitlines()[0]}"
            )
            print("Switching automatically to NYISO's public HTTPS archive.")
        else:
            if reported_quota_is_sufficient(
                usage_before,
                estimated_hosted_rows,
                config,
            ):
                lmp_source_used = "gridstatusio"
                require_sufficient_quota(
                    usage_before,
                    estimated_hosted_rows,
                    config,
                )
            elif source_preference == "gridstatusio":
                require_sufficient_quota(
                    usage_before,
                    estimated_hosted_rows,
                    config,
                )
            else:
                remaining = (
                    None
                    if usage_before is None
                    else usage_before.get("rows_remaining")
                )
                remaining_text = (
                    "unknown" if remaining is None else f"{int(remaining):,}"
                )
                print(
                    "GridStatus.io hosted allowance is insufficient for the "
                    f"complete pull (reported remaining: {remaining_text}; "
                    f"estimated need plus buffer: "
                    f"{estimated_hosted_rows + config.gridstatus_quota_buffer:,})."
                )
                print("Switching automatically to NYISO's public HTTPS archive.")

    if lmp_source_used == "gridstatusio":
        assert client is not None
        node_probes, probed_focal = probe_candidate_nodes(
            client,
            start_local,
            treatment_local,
            end_local,
            config,
        )
        if config.download_all_candidate_nodes:
            full_window_locations = requested_locations(config)
        else:
            full_window_locations = [config.zone_location]
            if probed_focal != config.zone_location:
                full_window_locations.append(probed_focal)

        estimated_full_rows = expected_hours * len(full_window_locations)
        usage_after_probes = get_api_usage_row(client, "after_node_probes")
        if usage_after_probes is not None:
            API_USAGE_ROWS.append(usage_after_probes)
        require_sufficient_quota(
            usage_after_probes,
            estimated_full_rows,
            config,
        )

        lmp = download_nyiso_lmp(
            client,
            full_window_locations,
            start_local,
            end_local,
            config,
        )
        usage_after_lmp = get_api_usage_row(client, "after_full_lmp_download")
        if usage_after_lmp is not None:
            API_USAGE_ROWS.append(usage_after_lmp)
    else:
        # A monthly generator ZIP contains every node, so retaining the full
        # candidate set adds essentially no network cost on the direct route.
        full_window_locations = requested_locations(config)
        lmp = download_nyiso_lmp_https(
            start_local,
            end_local,
            config,
        )
        node_probes = pd.DataFrame()

    weather = download_noaa_weather(start_local, end_local, config)
    node_coverage, focal_location = build_node_coverage(
        lmp,
        full_window_locations,
        start_local,
        treatment_local,
        end_local,
        config,
    )
    if lmp_source_used == "nyiso_https":
        node_probes = summarize_node_probes_from_full_download(
            lmp,
            start_local,
            treatment_local,
            end_local,
            focal_location,
            config,
        )
    analysis = build_analysis_panel(
        lmp,
        weather,
        focal_location,
        start_local,
        treatment_local,
        end_local,
        config,
    )
    coverage = build_coverage_summary(analysis, node_coverage)
    descriptive = build_descriptive_statistics(analysis)

    fundamentals, fundamentals_coverage = build_fundamentals_daily(
        analysis,
        config,
    )
    halving_summary = build_halving_summary(fundamentals, config)
    analysis_enriched = enrich_hourly_with_fundamentals(
        analysis,
        fundamentals,
        config,
    )
    winsorization_cutoffs = analysis_enriched.attrs.get(
        "winsorization_cutoffs",
        pd.DataFrame(),
    )
    daily_analysis = build_daily_analysis_enriched(
        analysis_enriched,
        config,
    )
    mining_economics = build_mining_economics_output(daily_analysis)
    node_price_comparison = compare_alcoa_node_prices(analysis_enriched)
    candidate_basis_hourly = build_candidate_basis_hourly(
        analysis_enriched,
        node_coverage,
        focal_location,
        config,
    )
    candidate_node_comparison = compare_candidate_node_prices(
        analysis_enriched,
        config,
    )
    outlier_diagnostics = build_outlier_diagnostics(analysis_enriched)

    if RUN_REGRESSION:
        model_results, coefficients = run_baseline_models(analysis, config)
        print("\nMULTI-NODE MEAN MODELS")
        print("----------------------")
        (
            candidate_mean_model_results,
            candidate_mean_coefficients,
            candidate_mean_effects,
        ) = run_candidate_mean_models(candidate_basis_hourly, config)

        print("\nCONDITIONAL VOLATILITY ANALYSIS")
        print("-------------------------------")
        volatility_series = build_volatility_series(
            analysis_enriched,
            candidate_basis_hourly,
            focal_location,
            config,
        )
        (
            conditional_residuals,
            volatility_mean_model_results,
        ) = estimate_conditional_mean_residuals(volatility_series, config)
        variance_summary = robust_dispersion_summary(
            conditional_residuals,
            config,
        )
        variance_tests = run_variance_tests(conditional_residuals, config)
        tail_risk_results = build_tail_risk_results(
            conditional_residuals,
            config,
        )
        daily_volatility = build_daily_volatility(
            conditional_residuals,
            config,
        )
        (
            volatility_model_results,
            volatility_its_coefficients,
            volatility_key_results,
        ) = run_volatility_its_models(daily_volatility, config)

        print("\nROBUSTNESS MODELS")
        print("-----------------")
        robustness_model_results, robustness_coefficients = (
            run_fundamentals_robustness_models(
                analysis_enriched,
                daily_analysis,
                config,
            )
        )
        window_model_results, window_sensitivity = run_window_sensitivity(
            analysis_enriched,
            config,
        )
        placebo_model_results, placebo_results = run_placebo_tests(
            analysis_enriched,
            config,
        )
        event_study_result, event_study_coefficients = (
            run_monthly_event_study(daily_analysis, config)
        )
        robustness_model_results.update(window_model_results)
        robustness_model_results.update(placebo_model_results)
        robustness_model_results["monthly_event_study"] = event_study_result
        robustness_key_results = select_robustness_key_results(
            robustness_coefficients
        )
    else:
        model_results, coefficients = {}, pd.DataFrame()
        robustness_model_results = {}
        robustness_coefficients = pd.DataFrame()
        robustness_key_results = pd.DataFrame()
        window_sensitivity = pd.DataFrame()
        placebo_results = pd.DataFrame()
        event_study_coefficients = pd.DataFrame()
        candidate_mean_model_results = {}
        candidate_mean_coefficients = pd.DataFrame()
        candidate_mean_effects = pd.DataFrame()
        volatility_series = pd.DataFrame()
        conditional_residuals = pd.DataFrame()
        volatility_mean_model_results = {}
        variance_summary = pd.DataFrame()
        variance_tests = pd.DataFrame()
        tail_risk_results = pd.DataFrame()
        daily_volatility = pd.DataFrame()
        volatility_model_results = {}
        volatility_its_coefficients = pd.DataFrame()
        volatility_key_results = pd.DataFrame()

    diagnostic_figure = None
    if MAKE_PLOT:
        diagnostic_figure = make_diagnostic_plot(
            analysis,
            treatment_local,
            focal_location,
        )

    robustness_figure = None
    if MAKE_ROBUSTNESS_PLOT and RUN_REGRESSION:
        robustness_figure = make_integrated_robustness_figure(
            daily_analysis,
            event_study_coefficients,
            config,
        )

    volatility_figure = None
    if MAKE_ROBUSTNESS_PLOT and RUN_REGRESSION:
        volatility_figure = make_volatility_figure(
            candidate_basis_hourly,
            daily_volatility,
            variance_tests,
            config,
        )

    print("\nCOVERAGE SUMMARY")
    print("----------------")
    print(
        coverage.to_string(
            index=False,
            formatters={"coverage_share": lambda value: f"{value:.2%}"},
        )
    )
    print(f"\nSelected focal series: {focal_location}")
    print(f"LMP source used: {lmp_source_used}")
    print_key_coefficients(coefficients)

    print("\nPRESPECIFIED NODE HIERARCHY AND COVERAGE")
    print("----------------------------------------")
    node_columns = [
        "location",
        "analysis_role",
        "selection_priority",
        "observed_ptids",
        "distance_from_alcoa_dsasp_km",
        "pre_coverage_share",
        "post_coverage_share",
        "selected_focal",
    ]
    print(
        node_coverage[node_columns].to_string(
            index=False,
            formatters={
                "pre_coverage_share": lambda value: f"{value:.2%}",
                "post_coverage_share": lambda value: f"{value:.2%}",
            },
        )
    )

    print("\nFUNDAMENTALS COVERAGE")
    print("---------------------")
    print(
        fundamentals_coverage.to_string(
            index=False,
            formatters={"coverage_share": lambda value: f"{value:.2%}"},
        )
    )

    print("\nHALVING CHECK")
    print("-------------")
    print(halving_summary.to_string(index=False))

    if not node_price_comparison.empty:
        print("\nNODE PRICE COMPARISON")
        print("---------------------")
        print(
            node_price_comparison.to_string(
                index=False,
                float_format=lambda value: f"{value:,.6f}",
            )
        )

    if not candidate_node_comparison.empty:
        print("\nALL-CANDIDATE PRICE DISTINCTNESS")
        print("--------------------------------")
        print(
            candidate_node_comparison.to_string(
                index=False,
                float_format=lambda value: f"{value:,.6f}",
            )
        )

    if not candidate_mean_effects.empty:
        print("\nMULTI-NODE MEAN-BASIS EFFECTS")
        print("-----------------------------")
        print(
            candidate_mean_effects[
                [
                    "location",
                    "term",
                    "estimate",
                    "std_error_hac",
                    "p_value",
                    "p_value_fdr_bh_within_term",
                    "ci_95_low",
                    "ci_95_high",
                    "nobs",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:,.5f}",
            )
        )

    if not variance_tests.empty:
        print("\nCONDITIONAL VARIANCE TESTS")
        print("--------------------------")
        print(
            variance_tests[
                [
                    "series_name",
                    "series_family",
                    "post_pre_variance_ratio",
                    "variance_change_percent",
                    "block_bootstrap_ci_95_low",
                    "block_bootstrap_ci_95_high",
                    "brown_forsythe_p_value_naive",
                    "brown_forsythe_p_value_fdr_bh_naive",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:,.5f}",
            )
        )

    if not volatility_key_results.empty:
        print("\nKEY BASIS-VOLATILITY ITS RESULTS")
        print("--------------------------------")
        volatility_print = volatility_key_results.loc[
            volatility_key_results["series_family"].eq("basis")
            & volatility_key_results["outcome"].eq(
                "log_realized_variance"
            ),
            [
                "series_name",
                "term",
                "estimate",
                "std_error_hac",
                "p_value",
                "p_value_fdr_bh_within_family_outcome_term",
                "percent_change",
                "percent_change_ci_95_low",
                "percent_change_ci_95_high",
            ],
        ]
        print(
            volatility_print.to_string(
                index=False,
                float_format=lambda value: f"{value:,.4f}",
            )
        )

    if not robustness_key_results.empty:
        print("\nKEY ROBUSTNESS RESULTS")
        print("----------------------")
        print(
            robustness_key_results.to_string(
                index=False,
                float_format=lambda value: f"{value:,.5f}",
            )
        )
        print(
            "\nInterpretation guardrail: gas is a supply-cost control. "
            "Hashprice is the preferred external mining-profitability "
            "mechanism; BTC price is retained as a nested benchmark. "
            "LMP-derived mining margins are descriptive outputs only and "
            "are never included on the right-hand side of an LMP model."
        )

    print("\nCOMPLETE")
    print("--------")
    print(
        "Open candidate_mean_effects_df, variance_tests_df, "
        "volatility_key_results_df, tail_risk_results_df, "
        "daily_volatility_df, robustness_key_results_df, and "
        "mining_economics_daily_df in Spyder's Variable Explorer. "
        "Nothing was exported to disk."
    )

    return {
        "lmp_hourly_df": lmp,
        "weather_hourly_df": weather,
        "analysis_df": analysis,
        "node_coverage_df": node_coverage,
        "node_probe_df": node_probes,
        "api_usage_df": pd.DataFrame(API_USAGE_ROWS),
        "coverage_df": coverage,
        "descriptive_df": descriptive,
        "model_coefficients_df": coefficients,
        "model_results": model_results,
        "diagnostic_figure": diagnostic_figure,
        "fundamentals_daily_df": fundamentals,
        "fundamentals_coverage_df": fundamentals_coverage,
        "halving_summary_df": halving_summary,
        "analysis_enriched_df": analysis_enriched,
        "daily_analysis_df": daily_analysis,
        "mining_economics_daily_df": mining_economics,
        "node_price_comparison_df": node_price_comparison,
        "candidate_basis_hourly_df": candidate_basis_hourly,
        "candidate_node_comparison_df": candidate_node_comparison,
        "candidate_mean_coefficients_df": candidate_mean_coefficients,
        "candidate_mean_effects_df": candidate_mean_effects,
        "candidate_mean_model_results": candidate_mean_model_results,
        "volatility_series_hourly_df": volatility_series,
        "conditional_residuals_hourly_df": conditional_residuals,
        "volatility_mean_model_results": volatility_mean_model_results,
        "variance_summary_df": variance_summary,
        "variance_tests_df": variance_tests,
        "tail_risk_results_df": tail_risk_results,
        "daily_volatility_df": daily_volatility,
        "volatility_its_coefficients_df": volatility_its_coefficients,
        "volatility_key_results_df": volatility_key_results,
        "volatility_model_results": volatility_model_results,
        "volatility_figure": volatility_figure,
        "outlier_diagnostics_df": outlier_diagnostics,
        "winsorization_cutoffs_df": winsorization_cutoffs,
        "robustness_coefficients_df": robustness_coefficients,
        "robustness_key_results_df": robustness_key_results,
        "window_sensitivity_df": window_sensitivity,
        "placebo_results_df": placebo_results,
        "event_study_coefficients_df": event_study_coefficients,
        "robustness_model_results": robustness_model_results,
        "robustness_figure": robustness_figure,
        "download_status_df": pd.DataFrame(STATUS_ROWS),
        "focal_location": focal_location,
        "lmp_source_used": lmp_source_used,
    }


if __name__ == "__main__":
    try:
        _outputs = run_study(CONFIG)

        # These assignments are deliberately at module/global scope so Spyder's
        # Variable Explorer retains them after the run finishes.
        lmp_hourly_df = _outputs["lmp_hourly_df"]
        weather_hourly_df = _outputs["weather_hourly_df"]
        analysis_df = _outputs["analysis_df"]
        node_coverage_df = _outputs["node_coverage_df"]
        node_probe_df = _outputs["node_probe_df"]
        api_usage_df = _outputs["api_usage_df"]
        coverage_df = _outputs["coverage_df"]
        descriptive_df = _outputs["descriptive_df"]
        model_coefficients_df = _outputs["model_coefficients_df"]
        model_results = _outputs["model_results"]
        diagnostic_figure = _outputs["diagnostic_figure"]
        fundamentals_daily_df = _outputs["fundamentals_daily_df"]
        fundamentals_coverage_df = _outputs["fundamentals_coverage_df"]
        halving_summary_df = _outputs["halving_summary_df"]
        analysis_enriched_df = _outputs["analysis_enriched_df"]
        daily_analysis_df = _outputs["daily_analysis_df"]
        mining_economics_daily_df = _outputs[
            "mining_economics_daily_df"
        ]
        node_price_comparison_df = _outputs["node_price_comparison_df"]
        candidate_basis_hourly_df = _outputs["candidate_basis_hourly_df"]
        candidate_node_comparison_df = _outputs[
            "candidate_node_comparison_df"
        ]
        candidate_mean_coefficients_df = _outputs[
            "candidate_mean_coefficients_df"
        ]
        candidate_mean_effects_df = _outputs[
            "candidate_mean_effects_df"
        ]
        candidate_mean_model_results = _outputs[
            "candidate_mean_model_results"
        ]
        volatility_series_hourly_df = _outputs[
            "volatility_series_hourly_df"
        ]
        conditional_residuals_hourly_df = _outputs[
            "conditional_residuals_hourly_df"
        ]
        volatility_mean_model_results = _outputs[
            "volatility_mean_model_results"
        ]
        variance_summary_df = _outputs["variance_summary_df"]
        variance_tests_df = _outputs["variance_tests_df"]
        tail_risk_results_df = _outputs["tail_risk_results_df"]
        daily_volatility_df = _outputs["daily_volatility_df"]
        volatility_its_coefficients_df = _outputs[
            "volatility_its_coefficients_df"
        ]
        volatility_key_results_df = _outputs[
            "volatility_key_results_df"
        ]
        volatility_model_results = _outputs["volatility_model_results"]
        volatility_figure = _outputs["volatility_figure"]
        outlier_diagnostics_df = _outputs["outlier_diagnostics_df"]
        winsorization_cutoffs_df = _outputs["winsorization_cutoffs_df"]
        robustness_coefficients_df = _outputs[
            "robustness_coefficients_df"
        ]
        robustness_key_results_df = _outputs[
            "robustness_key_results_df"
        ]
        window_sensitivity_df = _outputs["window_sensitivity_df"]
        placebo_results_df = _outputs["placebo_results_df"]
        event_study_coefficients_df = _outputs[
            "event_study_coefficients_df"
        ]
        robustness_model_results = _outputs["robustness_model_results"]
        robustness_figure = _outputs["robustness_figure"]
        download_status_df = _outputs["download_status_df"]
        focal_location = _outputs["focal_location"]
        lmp_source_used = _outputs["lmp_source_used"]
    except Exception:
        download_status_df = pd.DataFrame(STATUS_ROWS)
        api_usage_df = pd.DataFrame(API_USAGE_ROWS)
        print("\nRUN FAILED")
        print("----------")
        traceback.print_exc()
        raise
