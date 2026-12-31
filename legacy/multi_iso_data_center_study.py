"""
Multi-ISO data-center electricity-price study for Spyder.

This file extends the working Massena design to:

* Riot/Whinstone Rockdale, Texas (ERCOT)
* Nautilus Cryptomine beside Susquehanna, Pennsylvania (PJM)
* Sabey SDC Columbia, East Wenatchee, Washington (optional/preliminary)

The statistical engine is imported from
``massena_end_to_end_nodal_volatility.py`` in the same folder.  That preserves
the same interrupted-time-series, event-study, mining-economics, conditional-
volatility, block-bootstrap variance, semivariance, tail-risk, placebo, and
window-sensitivity calculations used for Massena.

Important design differences
----------------------------

ERCOT does not publish a proven private-meter price for the Rockdale mine.
The primary public contrast is therefore LZ_SOUTH minus HB_SOUTH using the
15-minute real-time Settlement Point Price (SPP), aggregated to hourly means.
SPP is the economically relevant ERCOT settlement price and includes pricing
adders that a raw SCED LMP may omit.

Nautilus is behind the meter at Susquehanna.  Its mechanism is reduced net
plant injection rather than an ordinary distribution-grid withdrawal.  The
script discovers Susquehanna-labelled PJM pricing nodes from the hosted
``pjm_pricing_nodes`` metadata, ranks them only by ex-ante name/type/zone
criteria, and then applies a coverage threshold.  It never chooses a node
because its estimated treatment effect is large or statistically significant.

The Washington module is disabled by default.  Its November 2025 treatment
convention currently has a short post period and should not be pooled with the
three-year-before/three-year-after studies.

No CSV, Parquet, or other data file is exported.  User-facing objects remain
in Spyder's Variable Explorer.  ERCOT annual source archives are downloaded
into memory one year at a time.  PJM and Washington use GRIDSTATUS_API_KEY,
which ``gridstatusio`` reads from the environment.

Install once into the SAME Python environment Spyder uses:

    import sys
    !"{sys.executable}" -m pip install --upgrade \
        pandas numpy scipy statsmodels matplotlib gridstatus gridstatusio openpyxl

Run this file with F5.  The principal outputs are:

    results_by_site
    site_design_df
    treatment_definitions_df
    cross_site_mean_effects_df
    cross_site_variance_tests_df
    cross_site_volatility_effects_df
    cross_site_tail_risk_df

and site-prefixed DataFrames such as:

    rockdale_analysis_df
    rockdale_variance_tests_df
    nautilus_analysis_df
    nautilus_variance_tests_df
    pjm_candidate_catalog_df

Primary documentation:

    Grid Status open-source library:
        https://github.com/gridstatus/gridstatus
    GridStatus.io Python client:
        https://github.com/gridstatus/gridstatusio
    ERCOT historical RTM load-zone and hub SPPs (NP6-785-ER):
        https://www.ercot.com/mp/data-products/data-product-details?id=NP6-785-ER
    PJM pricing-node definition:
        https://dataminer2.pjm.com/feed/pnode/definition
    GridStatus.io PJM pricing-node dataset:
        https://www.gridstatus.io/datasets/pjm_pricing_nodes
    GridStatus.io PJM hourly real-time LMP dataset:
        https://www.gridstatus.io/datasets/pjm_lmp_real_time_hourly
    NOAA Integrated Surface Database station history:
        https://www.ncei.noaa.gov/pub/data/noaa/isd-history.txt
"""

from __future__ import annotations

import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

import massena_end_to_end_nodal_volatility as core


# =============================================================================
# USER SETTINGS
# =============================================================================


# Rockdale uses the free ERCOT public archive. Nautilus uses GridStatus.io.
# If Nautilus cannot clear the quota preflight, Rockdale results remain usable.
RUN_SITE_KEYS: tuple[str, ...] = ("rockdale", "nautilus")

# Change to True only for a deliberately preliminary, asymmetric analysis.
RUN_PRELIMINARY_WASHINGTON = False

RUN_REGRESSIONS = True
MAKE_PLOTS = True

# PJM candidate selection is metadata- and coverage-based, never effect-based.
# Two local candidates plus PPL require about 158,000 hourly rows over six
# years.  That is deliberately sized to fit the likely balance of a 500,000-
# row allowance after the completed Massena pull. Increase to 4 after a fresh
# reset if you want a broader node-family robustness run.
PJM_MAX_LOCAL_CANDIDATES = 2
PJM_MIN_PRE_POST_COVERAGE = 0.80

# Hosted calls are paced below the common 30-request/minute threshold.
HOSTED_CALL_PAUSE_SECONDS = 2.15
HOSTED_QUERY_LIMIT = 10_000
HOSTED_QUOTA_BUFFER = 2_000


@dataclass(frozen=True)
class SiteSpec:
    key: str
    site_name: str
    iso: str
    timezone: str
    study_start_local: str
    treatment_date_local: str
    study_end_local: str
    benchmark_label: str
    noaa_primary_station: str
    noaa_primary_name: str
    noaa_backup_station: str | None = None
    noaa_backup_name: str | None = None
    fixed_candidate_labels: tuple[str, ...] = ()
    lmp_dataset: str | None = None
    lmp_frequency: str = "hourly"
    preliminary: bool = False
    treatment_note: str = ""
    price_note: str = ""
    alternative_treatment_dates: tuple[tuple[str, str], ...] = ()
    post_period_events: tuple[tuple[str, str], ...] = ()


SITE_SPECS: dict[str, SiteSpec] = {
    "rockdale": SiteSpec(
        key="rockdale",
        site_name="Riot/Whinstone Rockdale",
        iso="ERCOT",
        timezone="America/Chicago",
        study_start_local="2017-05-01",
        treatment_date_local="2020-05-01",
        study_end_local="2023-05-01",
        benchmark_label="HB_SOUTH",
        fixed_candidate_labels=("LZ_SOUTH",),
        noaa_primary_station="72103400351",
        noaa_primary_name="Cameron Municipal Airport",
        noaa_backup_station="72376123901",
        noaa_backup_name="Caldwell Municipal Airport",
        treatment_note=(
            "May 2020 initial 130 MW Rockdale PPA/energization convention; "
            "the facility expanded in stages, so this is a ramp treatment."
        ),
        price_note=(
            "ERCOT public proxy: LZ_SOUTH real-time SPP minus HB_SOUTH SPP; "
            "not a private facility-meter or electrical-bus price."
        ),
        alternative_treatment_dates=(
            ("2021-05-26", "Riot acquisition / expansion regime"),
            ("2022-03-01", "additional 65 MW PPA block"),
            ("2022-11-01", "additional 150 MW PPA block"),
        ),
    ),
    "nautilus": SiteSpec(
        key="nautilus",
        site_name="Nautilus Cryptomine at Susquehanna",
        iso="PJM",
        timezone="America/New_York",
        study_start_local="2020-02-01",
        treatment_date_local="2023-02-01",
        study_end_local="2026-02-01",
        benchmark_label="PPL",
        noaa_primary_station="72513014777",
        noaa_primary_name="Wilkes-Barre/Scranton International Airport",
        lmp_dataset="pjm_lmp_real_time_hourly",
        treatment_note=(
            "February 2023 mining commencement; April 2023 full energization "
            "is retained as an alternative cutoff."
        ),
        price_note=(
            "Susquehanna-labelled PJM pnode minus PPL zone. Nautilus is "
            "behind the meter, so the physical mechanism is reduced net "
            "nuclear injection rather than normal retail load settlement."
        ),
        alternative_treatment_dates=(
            ("2023-04-01", "reported full energization of TeraWulf share"),
        ),
        post_period_events=(
            (
                "2024-10-02",
                "TeraWulf sold its 25% interest to Talen. The site exposure "
                "continued, but ownership and potentially operating policy "
                "changed; inspect event-time estimates on both sides of this date.",
            ),
        ),
    ),
    "wenatchee": SiteSpec(
        key="wenatchee",
        site_name="Sabey SDC Columbia, East Wenatchee",
        iso="CAISO/WEIM",
        timezone="America/Los_Angeles",
        study_start_local="2023-06-17",
        treatment_date_local="2025-11-01",
        study_end_local="2026-09-01",
        benchmark_label="MIDCCHPD_2_AVAGNODE",
        fixed_candidate_labels=(
            "MIDCDOPD_2_AVAGNODE",
            "MIDCGCPD_2_AVAGNODE",
            "GCOUL_BP_LNODES34",
        ),
        noaa_primary_station="72782594239",
        noaa_primary_name="Pangborn Memorial Airport",
        lmp_dataset="caiso_lmp_real_time_5_min",
        lmp_frequency="subhourly",
        preliminary=True,
        treatment_note=(
            "November 2025 announced capacity-availability convention, not "
            "a verified meter-level load commencement date."
        ),
        price_note=(
            "WEIM average-node proxy family; short and asymmetric post period."
        ),
    ),
}


PJM_SEARCH_TERMS = (
    "SUSQUEHANNA",
    "SUSQHNA",
    "SUSQ",
    "TALEN",
    "BERWICK",
    "SALEM",
)

STATUS_ROWS: list[dict[str, object]] = []
DISCOVERY_OUTPUTS: dict[str, pd.DataFrame] = {}


# =============================================================================
# GENERAL HELPERS
# =============================================================================


def record_status(
    site: str,
    source: str,
    chunk: str,
    status: str,
    rows: int = 0,
    message: str = "",
) -> None:
    row = {
        "site": site,
        "source": source,
        "chunk": chunk,
        "status": status,
        "rows": int(rows),
        "message": str(message)[:1500],
    }
    STATUS_ROWS.append(row)
    print(
        f"{site:10s} | {source:13s} | {chunk:23s} | "
        f"{status:8s} | {rows:9,d} rows"
    )
    if message:
        print(f"    {str(message)[:600]}")


def snake_name(value: object) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    return re.sub(r"_+", "_", text)


def snake_columns(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data.columns = [snake_name(column) for column in data.columns]
    return data


def first_column(
    frame: pd.DataFrame,
    exact: Iterable[str],
    contains: Iterable[str] = (),
    required: bool = True,
) -> str | None:
    exact_normalized = [snake_name(value) for value in exact]
    for candidate in exact_normalized:
        if candidate in frame.columns:
            return candidate
    for needle in contains:
        normalized = snake_name(needle)
        for column in frame.columns:
            if normalized in column:
                return column
    if required:
        raise RuntimeError(
            "Could not identify a required column. "
            f"Tried {exact_normalized}; received {list(frame.columns)}"
        )
    return None


def local_midnight(date_text: str, timezone: str) -> pd.Timestamp:
    stamp = pd.Timestamp(date_text)
    return stamp.tz_localize(timezone) if stamp.tzinfo is None else stamp.tz_convert(
        timezone
    )


def year_chunks_local(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    chunks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor = start_local
    while cursor < end_local:
        next_cursor = min(cursor + pd.DateOffset(years=1), end_local)
        chunks.append((cursor, next_cursor))
        cursor = next_cursor
    return chunks


def safe_get_client():
    os.environ.setdefault("GSIO_SKIP_VERSION_CHECK", "true")
    key = os.environ.get("GRIDSTATUS_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GRIDSTATUS_API_KEY is not visible to Spyder. setx affects only "
            "new processes, so close Spyder completely and reopen it."
        )
    # The companion core has compatibility handling for current and older
    # gridstatusio constructor signatures.
    return core.require_gridstatusio()


def hosted_call(
    client,
    dataset: str,
    *,
    max_attempts: int = 4,
    **kwargs,
) -> pd.DataFrame:
    last_error: Exception | None = None
    query_limit = kwargs.pop("limit", HOSTED_QUERY_LIMIT)
    for attempt in range(1, max_attempts + 1):
        try:
            frame = client.get_dataset(
                dataset,
                limit=query_limit,
                verbose=False,
                **kwargs,
            )
            return pd.DataFrame(frame)
        except Exception as error:  # API exception types vary by client release
            last_error = error
            if attempt == max_attempts:
                break
            delay = 2 ** (attempt - 1)
            print(
                f"           Hosted attempt {attempt} failed; retrying in "
                f"{delay} seconds."
            )
            time.sleep(delay)
    raise RuntimeError(
        f"GridStatus.io query failed after retries: {last_error!r}"
    ) from last_error


def normalize_price_rows(
    raw: pd.DataFrame,
    analysis_label: str,
    source_id: object = np.nan,
) -> pd.DataFrame:
    """Normalize a hosted or open-source price frame to the Massena core."""
    data = snake_columns(raw)
    time_column = first_column(
        data,
        (
            "interval_start_utc",
            "interval_start",
            "datetime_beginning_utc",
            "hour_utc",
            "time_utc",
            "time",
        ),
        contains=("interval_start", "datetime_beginning"),
    )
    price_column = first_column(
        data,
        ("lmp", "spp", "total_lmp", "price", "price_mean"),
        contains=("total_lmp", "settlement_point_price"),
    )
    energy_column = first_column(
        data,
        ("energy", "system_energy_price", "energy_mean"),
        contains=("energy_price",),
        required=False,
    )
    congestion_column = first_column(
        data,
        ("congestion", "congestion_price", "congestion_mean"),
        contains=("congestion",),
        required=False,
    )
    loss_column = first_column(
        data,
        ("loss", "marginal_loss_price", "loss_mean"),
        contains=("loss",),
        required=False,
    )

    normalized = pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(data[time_column], errors="coerce", utc=True),
            "location": analysis_label,
            "lmp": pd.to_numeric(data[price_column], errors="coerce"),
            "energy": (
                pd.to_numeric(data[energy_column], errors="coerce")
                if energy_column
                else np.nan
            ),
            "congestion": (
                pd.to_numeric(data[congestion_column], errors="coerce")
                if congestion_column
                else np.nan
            ),
            "loss": (
                pd.to_numeric(data[loss_column], errors="coerce")
                if loss_column
                else np.nan
            ),
            "ptid": source_id,
        }
    ).dropna(subset=["hour_utc", "lmp"])

    normalized["hour_utc"] = normalized["hour_utc"].dt.floor("h")
    return (
        normalized.groupby(["hour_utc", "location"], as_index=False)
        .agg(
            lmp=("lmp", "mean"),
            energy=("energy", "mean"),
            congestion=("congestion", "mean"),
            loss=("loss", "mean"),
            ptid=("ptid", "first"),
        )
        .sort_values(["hour_utc", "location"])
        .reset_index(drop=True)
    )


# =============================================================================
# WEATHER
# =============================================================================


def core_config_for_site(
    spec: SiteSpec,
    candidates: tuple[str, ...],
) -> core.StudyConfig:
    return core.StudyConfig(
        site_name=spec.site_name,
        treatment_date_local=spec.treatment_date_local,
        years_each_side=3,
        timezone=spec.timezone,
        zone_location=spec.benchmark_label,
        lmp_source="gridstatusio",
        gridstatus_dataset=spec.lmp_dataset or "unused",
        gridstatus_query_limit=HOSTED_QUERY_LIMIT,
        gridstatus_quota_buffer=HOSTED_QUOTA_BUFFER,
        download_all_candidate_nodes=True,
        primary_node_priority=candidates,
        generator_locations=candidates,
        alias_locations=(),
        preferred_min_node_coverage=(
            PJM_MIN_PRE_POST_COVERAGE if spec.iso == "PJM" else 0.80
        ),
        noaa_station=spec.noaa_primary_station,
        noaa_station_name=spec.noaa_primary_name,
    )


def download_weather(spec: SiteSpec, config: core.StudyConfig) -> pd.DataFrame:
    start_local = local_midnight(spec.study_start_local, spec.timezone)
    end_local = local_midnight(spec.study_end_local, spec.timezone)
    primary = core.download_noaa_weather(start_local, end_local, config)
    primary = primary.copy()
    primary["weather_source"] = spec.noaa_primary_name

    if not spec.noaa_backup_station:
        return primary

    backup_config = replace(
        config,
        noaa_station=spec.noaa_backup_station,
        noaa_station_name=spec.noaa_backup_name or spec.noaa_backup_station,
    )
    backup = core.download_noaa_weather(start_local, end_local, backup_config)
    weather_columns = [
        "temperature_c",
        "dewpoint_c",
        "relative_humidity_pct",
        "wind_speed_ms",
        "precipitation_report_mm",
    ]
    left = primary[["hour_utc", *weather_columns]].rename(
        columns={column: f"{column}_primary" for column in weather_columns}
    )
    right = backup[["hour_utc", *weather_columns]].rename(
        columns={column: f"{column}_backup" for column in weather_columns}
    )
    combined = left.merge(right, on="hour_utc", how="outer")
    for column in weather_columns:
        combined[column] = combined[f"{column}_primary"].combine_first(
            combined[f"{column}_backup"]
        )
    combined["temperature_f"] = combined["temperature_c"] * 9 / 5 + 32
    combined["dewpoint_f"] = combined["dewpoint_c"] * 9 / 5 + 32
    primary_missing = combined["temperature_c_primary"].isna()
    backup_present = combined["temperature_c_backup"].notna()
    combined["weather_source"] = spec.noaa_primary_name
    combined.loc[primary_missing & backup_present, "weather_source"] = (
        spec.noaa_backup_name or spec.noaa_backup_station
    )
    combined.loc[combined["temperature_c"].isna(), "weather_source"] = "missing"
    combined["hour_local"] = combined["hour_utc"].dt.tz_convert(spec.timezone)
    combined["noaa_station"] = np.where(
        primary_missing & backup_present,
        spec.noaa_backup_station,
        spec.noaa_primary_station,
    )
    combined["noaa_station_name"] = combined["weather_source"]
    return combined.sort_values("hour_utc").reset_index(drop=True)


# =============================================================================
# ERCOT / ROCKDALE
# =============================================================================


def download_rockdale_prices(spec: SiteSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import gridstatus
        from gridstatus import Markets, utils
        from gridstatus.ercot import (
            HISTORICAL_RTM_LOAD_ZONE_AND_HUB_PRICES_RTID,
        )
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "gridstatus is missing from Spyder's Python environment. Run:\n\n"
            "    import sys\n"
            "    !\"{sys.executable}\" -m pip install --upgrade gridstatus openpyxl"
        ) from error

    iso = gridstatus.Ercot()
    start_local = local_midnight(spec.study_start_local, spec.timezone)
    end_local = local_midnight(spec.study_end_local, spec.timezone)
    locations = (spec.benchmark_label, *spec.fixed_candidate_labels)
    frames: list[pd.DataFrame] = []

    print("\nERCOT PUBLIC ROCKDALE DOWNLOAD")
    print("--------------------------------")
    print("Price family: real-time 15-minute SPP, aggregated to hourly means")
    print(f"Locations: {', '.join(locations)}")
    print("Load-zone product: ordinary LZ_SOUTH (LZ), not LZ_SOUTH_EW (LZEW)")
    print("Source archives are processed in memory; nothing is exported.")

    final_delivery_year = (end_local - pd.Timedelta(nanoseconds=1)).year
    for year in range(start_local.year, final_delivery_year + 1):
        try:
            # gridstatus.get_rtm_spp() currently loses the distinction between
            # the LZ and LZEW rows in some historical workbooks. Read the same
            # official annual archive through gridstatus's document helper but
            # retain Settlement Point Type before filtering.
            document = iso._get_document(
                report_type_id=HISTORICAL_RTM_LOAD_ZONE_AND_HUB_PRICES_RTID,
                constructed_name_contains=f"{year}.zip",
                verbose=False,
            )
            workbook = utils.get_zip_file(document.url, verbose=False)
            sheets = pd.read_excel(workbook, sheet_name=None)
            raw_annual = pd.concat(sheets.values())
            raw_annual = raw_annual.dropna(
                subset=["Delivery Hour", "Delivery Interval"],
                how="all",
            )
            raw_annual["Delivery Interval"] = raw_annual[
                "Delivery Interval"
            ].astype("Int64")
            annual = iso.parse_doc(raw_annual, verbose=False)
            annual = annual.rename(
                columns={
                    "Settlement Point Name": "Location",
                    "Settlement Point Price": "SPP",
                }
            )
            type_column = first_column(
                snake_columns(annual),
                ("settlement_point_type", "settlementpointtype"),
            )
            # Use the original column label corresponding to the normalized
            # type column. This accommodates spacing changes across archives.
            original_type_column = next(
                column
                for column in annual.columns
                if snake_name(column) == type_column
            )
            annual["Location"] = annual["Location"].astype("string")
            is_energy_weighted = annual[original_type_column].astype(
                "string"
            ).str.upper().eq("LZEW")
            annual.loc[is_energy_weighted, "Location"] = (
                annual.loc[is_energy_weighted, "Location"] + "_EW"
            )
            annual["Market"] = Markets.REAL_TIME_15_MIN.value
            data = snake_columns(annual)
            location_column = first_column(data, ("location", "settlement_point"))
            selected = data.loc[
                data[location_column].astype("string").isin(locations)
            ].copy()
            location_frames: list[pd.DataFrame] = []
            for location in locations:
                subset = selected.loc[
                    selected[location_column].astype("string").eq(location)
                ]
                if not subset.empty:
                    location_frames.append(
                        normalize_price_rows(subset, location, source_id=np.nan)
                    )
            normalized = (
                pd.concat(location_frames, ignore_index=True)
                if location_frames
                else pd.DataFrame()
            )
            frames.append(normalized)
            record_status(
                spec.key,
                "ERCOT public",
                str(year),
                "ok",
                len(normalized),
            )
        except Exception as error:
            record_status(
                spec.key,
                "ERCOT public",
                str(year),
                "failed",
                0,
                repr(error),
            )

    if not frames or all(frame.empty for frame in frames):
        raise RuntimeError("No ERCOT Rockdale price rows were obtained.")
    lmp = pd.concat(frames, ignore_index=True)
    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    lmp = lmp.loc[lmp["hour_utc"].ge(start_utc) & lmp["hour_utc"].lt(end_utc)]
    mapping = pd.DataFrame(
        [
            {
                "analysis_label": spec.benchmark_label,
                "source_location": spec.benchmark_label,
                "source_id": np.nan,
                "query_filter_column": "Location",
                "analysis_role": "regional trading-hub benchmark",
            },
            {
                "analysis_label": "LZ_SOUTH",
                "source_location": "LZ_SOUTH",
                "source_id": np.nan,
                "query_filter_column": "Location",
                "analysis_role": "Rockdale load-zone proxy",
            },
        ]
    )
    return lmp.reset_index(drop=True), mapping


# =============================================================================
# GRIDSTATUS.IO DISCOVERY AND HOSTED DOWNLOADS
# =============================================================================


def identify_catalog_columns(catalog: pd.DataFrame) -> dict[str, str | None]:
    return {
        "name": first_column(
            catalog,
            ("location", "pnode_name", "pricing_node_name", "name"),
            contains=("pnode_name", "node_name"),
        ),
        "id": first_column(
            catalog,
            ("location_id", "pnode_id", "pricing_node_id", "id"),
            contains=("pnode_id", "node_id"),
            required=False,
        ),
        "type": first_column(
            catalog,
            ("location_type", "pnode_type", "pricing_node_type", "type"),
            contains=("node_type",),
            required=False,
        ),
        "subtype": first_column(
            catalog,
            ("pnode_subtype", "pricing_node_subtype", "subtype"),
            contains=("subtype",),
            required=False,
        ),
        "zone": first_column(
            catalog,
            ("zone", "zone_name"),
            contains=("zone",),
            required=False,
        ),
        "effective": first_column(
            catalog,
            ("effective_date", "effective_date_ept", "start_date"),
            contains=("effective_date",),
            required=False,
        ),
        "termination": first_column(
            catalog,
            ("termination_date", "terminate_date", "end_date"),
            contains=("termination_date", "terminate_date"),
            required=False,
        ),
    }


def discover_pjm_candidates(client, spec: SiteSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\nPJM PRICING-NODE DISCOVERY")
    print("--------------------------")
    raw = hosted_call(
        client,
        "pjm_pricing_nodes",
        limit=50_000,
    )
    catalog = snake_columns(raw)
    columns = identify_catalog_columns(catalog)
    name_column = str(columns["name"])
    names = catalog[name_column].astype("string").str.upper()
    pattern = "|".join(re.escape(term) for term in PJM_SEARCH_TERMS)
    candidates = catalog.loc[names.str.contains(pattern, na=False)].copy()
    if candidates.empty:
        DISCOVERY_OUTPUTS["pjm_candidate_catalog_df"] = catalog
        raise RuntimeError(
            "The PJM metadata query succeeded, but no Susquehanna/Talen/"
            "Berwick/Salem-labelled pnodes were found. Inspect "
            "pjm_candidate_catalog_df before changing the prespecified terms."
        )

    candidates["source_location"] = candidates[name_column].astype("string")
    candidates["source_id"] = (
        candidates[str(columns["id"])] if columns["id"] else np.nan
    )
    type_text = (
        candidates[str(columns["type"])].astype("string").str.upper()
        if columns["type"]
        else pd.Series("", index=candidates.index, dtype="string")
    )
    subtype_text = (
        candidates[str(columns["subtype"])].astype("string").str.upper()
        if columns["subtype"]
        else pd.Series("", index=candidates.index, dtype="string")
    )
    zone_text = (
        candidates[str(columns["zone"])].astype("string").str.upper()
        if columns["zone"]
        else pd.Series("", index=candidates.index, dtype="string")
    )

    # Exclude broad aggregates before ranking local physical nodes.
    excluded = type_text.str.contains("ZONE|HUB|AGGREGATE|INTERFACE", na=False)
    physical = candidates.loc[~excluded].copy()
    if physical.empty:
        physical = candidates.copy()

    name_upper = physical["source_location"].str.upper()
    physical["metadata_name_rank"] = len(PJM_SEARCH_TERMS)
    for rank, term in enumerate(PJM_SEARCH_TERMS):
        match = name_upper.str.contains(re.escape(term), na=False)
        physical.loc[match, "metadata_name_rank"] = np.minimum(
            physical.loc[match, "metadata_name_rank"], rank
        )
    physical_type = type_text.reindex(physical.index).fillna("") + " " + (
        subtype_text.reindex(physical.index).fillna("")
    )
    physical["metadata_type_rank"] = np.select(
        [
            physical_type.str.contains("GEN", na=False),
            physical_type.str.contains("BUS|LOAD", na=False),
        ],
        [0, 1],
        default=2,
    )
    physical["metadata_zone_rank"] = np.where(
        zone_text.reindex(physical.index).str.contains("PPL", na=False),
        0,
        1,
    )
    study_start = pd.Timestamp(spec.study_start_local)
    study_end = pd.Timestamp(spec.study_end_local)
    if columns["effective"]:
        effective = pd.to_datetime(
            physical[str(columns["effective"])], errors="coerce", utc=True
        ).dt.tz_localize(None)
    else:
        effective = pd.Series(pd.NaT, index=physical.index)
    if columns["termination"]:
        termination = pd.to_datetime(
            physical[str(columns["termination"])], errors="coerce", utc=True
        ).dt.tz_localize(None)
    else:
        termination = pd.Series(pd.NaT, index=physical.index)
    spans_window = (
        (effective.isna() | effective.le(study_start))
        & (termination.isna() | termination.ge(study_end))
    )
    physical["metadata_history_rank"] = np.where(spans_window, 0, 1)
    physical = physical.sort_values(
        [
            "metadata_zone_rank",
            "metadata_name_rank",
            "metadata_history_rank",
            "metadata_type_rank",
            "source_location",
        ]
    ).drop_duplicates(["source_location", "source_id"], keep="first")
    selected = physical.head(PJM_MAX_LOCAL_CANDIDATES).copy()
    selected["analysis_label"] = [
        f"SUSQUEHANNA_PNODE_{number}"
        for number in range(1, len(selected) + 1)
    ]
    selected["analysis_role"] = "Susquehanna-area pnode candidate"
    selected["selection_priority"] = np.arange(len(selected), dtype=int)

    benchmark_rows = catalog.loc[
        names.str.fullmatch(r"PPL(?:_ZONE)?", na=False)
    ].copy()
    if columns["type"] and not benchmark_rows.empty:
        benchmark_types = benchmark_rows[str(columns["type"])].astype("string").str.upper()
        zone_rows = benchmark_rows.loc[benchmark_types.str.contains("ZONE", na=False)]
        if not zone_rows.empty:
            benchmark_rows = zone_rows
    if benchmark_rows.empty:
        benchmark = pd.DataFrame(
            [
                {
                    "analysis_label": spec.benchmark_label,
                    "source_location": spec.benchmark_label,
                    "source_id": np.nan,
                    "analysis_role": "PPL zone benchmark",
                    "selection_priority": -1,
                }
            ]
        )
    else:
        row = benchmark_rows.iloc[0]
        benchmark = pd.DataFrame(
            [
                {
                    "analysis_label": spec.benchmark_label,
                    "source_location": str(row[name_column]),
                    "source_id": (
                        row[str(columns["id"])] if columns["id"] else np.nan
                    ),
                    "analysis_role": "PPL zone benchmark",
                    "selection_priority": -1,
                }
            ]
        )

    keep_columns = [
        "analysis_label",
        "source_location",
        "source_id",
        "analysis_role",
        "selection_priority",
        "metadata_zone_rank",
        "metadata_name_rank",
        "metadata_history_rank",
        "metadata_type_rank",
    ]
    selected_view = selected[
        [column for column in keep_columns if column in selected.columns]
    ].reset_index(drop=True)
    catalog_output = candidates.copy().reset_index(drop=True)
    catalog_output["selected_for_probe"] = catalog_output["source_location"].isin(
        selected_view["source_location"]
    )
    DISCOVERY_OUTPUTS["pjm_candidate_catalog_df"] = catalog_output
    print("Metadata-ranked local candidates:")
    print(
        selected_view[["analysis_label", "source_location", "source_id"]].to_string(
            index=False
        )
    )
    return benchmark, selected_view


def probe_hosted_identity(
    client,
    dataset: str,
    row: pd.Series,
    probe_start_utc: pd.Timestamp,
) -> tuple[str, object, pd.DataFrame]:
    source_name = str(row["source_location"])
    source_id = row.get("source_id", np.nan)
    attempts: list[tuple[str, object]] = []
    if pd.notna(source_id):
        try:
            numeric_id: object = int(float(source_id))
        except (TypeError, ValueError, OverflowError):
            numeric_id = source_id
        attempts.extend(
            [
                ("location_id", numeric_id),
                ("pnode_id", numeric_id),
                ("pricing_node_id", numeric_id),
            ]
        )
    attempts.extend(
        [
            ("location", source_name),
            ("pnode_name", source_name),
            ("location_name", source_name),
        ]
    )

    errors: list[str] = []
    for filter_column, filter_value in attempts:
        try:
            frame = hosted_call(
                client,
                dataset,
                start=probe_start_utc,
                end=probe_start_utc + pd.Timedelta(days=1),
                filter_column=filter_column,
                filter_value=filter_value,
                filter_operator="=",
                limit=48,
                max_attempts=1,
            )
            if not frame.empty:
                return filter_column, filter_value, frame
        except Exception as error:
            errors.append(f"{filter_column}: {type(error).__name__}")
        time.sleep(HOSTED_CALL_PAUSE_SECONDS)
    raise RuntimeError(
        f"No hosted LMP query identity worked for {source_name!r}. "
        f"Tried: {', '.join(errors) or attempts}"
    )


def remaining_hosted_rows(client) -> float | None:
    usage = core.get_api_usage_row(client, "multi_iso_preflight")
    if usage is None:
        return None
    value = usage.get("rows_remaining")
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(parsed) else parsed


def download_hosted_routes(
    client,
    spec: SiteSpec,
    routes: pd.DataFrame,
) -> pd.DataFrame:
    start_local = local_midnight(spec.study_start_local, spec.timezone)
    end_local = local_midnight(spec.study_end_local, spec.timezone)
    chunks = year_chunks_local(start_local, end_local)
    expected_hours = len(
        pd.date_range(
            start_local.tz_convert("UTC"),
            end_local.tz_convert("UTC"),
            freq="h",
            inclusive="left",
        )
    )
    estimated_rows = expected_hours * len(routes)
    remaining = remaining_hosted_rows(client)
    if remaining is not None and remaining < estimated_rows + HOSTED_QUOTA_BUFFER:
        raise RuntimeError(
            "GridStatus.io quota preflight stopped the full PJM/WEIM pull. "
            f"Reported rows remaining: {remaining:,.0f}; estimated result rows "
            f"plus buffer: {estimated_rows + HOSTED_QUOTA_BUFFER:,.0f}. "
            "Metadata/probe DataFrames remain available, and no large query "
            "was started. Run this site after the allowance resets or reduce "
            "PJM_MAX_LOCAL_CANDIDATES before rerunning."
        )
    if remaining is None:
        print(
            "GridStatus.io did not expose a parseable remaining-row value; "
            f"proceeding with an estimated {estimated_rows:,} rows."
        )
    elif np.isinf(remaining):
        print(
            "GridStatus.io reports an unlimited row allowance; "
            f"approximately {estimated_rows:,} rows are expected."
        )
    else:
        print(
            f"GridStatus.io quota preflight: {remaining:,.0f} rows reported "
            f"remaining; approximately {estimated_rows:,} needed."
        )

    frames: list[pd.DataFrame] = []
    for route in routes.itertuples(index=False):
        for chunk_start, chunk_end in chunks:
            tag = f"{route.analysis_label}:{chunk_start:%Y-%m-%d}"
            try:
                kwargs: dict[str, Any] = {
                    "start": chunk_start.tz_convert("UTC"),
                    "end": chunk_end.tz_convert("UTC"),
                    "filter_column": route.query_filter_column,
                    "filter_value": route.query_filter_value,
                    "filter_operator": "=",
                }
                if spec.lmp_frequency == "subhourly":
                    kwargs.update(
                        {
                            "resample": "1 hour",
                            "resample_by": "location",
                            "resample_function": "mean",
                        }
                    )
                raw = hosted_call(client, str(spec.lmp_dataset), **kwargs)
                normalized = normalize_price_rows(
                    raw,
                    route.analysis_label,
                    source_id=route.source_id,
                )
                frames.append(normalized)
                record_status(
                    spec.key,
                    "GridStatus.io",
                    tag,
                    "ok",
                    len(normalized),
                )
            except Exception as error:
                record_status(
                    spec.key,
                    "GridStatus.io",
                    tag,
                    "failed",
                    0,
                    repr(error),
                )
            time.sleep(HOSTED_CALL_PAUSE_SECONDS)

    if not frames:
        raise RuntimeError(f"No hosted price rows were obtained for {spec.key}.")
    return pd.concat(frames, ignore_index=True).sort_values(
        ["hour_utc", "location"]
    ).reset_index(drop=True)


def download_nautilus_prices(
    spec: SiteSpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = safe_get_client()
    benchmark, candidates = discover_pjm_candidates(client, spec)
    probe_local = local_midnight("2024-07-15", spec.timezone)
    probe_start_utc = probe_local.tz_convert("UTC")
    route_rows: list[dict[str, object]] = []
    for _, row in pd.concat([benchmark, candidates], ignore_index=True).iterrows():
        try:
            filter_column, filter_value, probe = probe_hosted_identity(
                client,
                str(spec.lmp_dataset),
                row,
                probe_start_utc,
            )
            route_rows.append(
                {
                    **row.to_dict(),
                    "query_filter_column": filter_column,
                    "query_filter_value": filter_value,
                    "probe_rows": len(probe),
                    "probe_status": "ok",
                }
            )
            record_status(
                spec.key,
                "PJM probe",
                str(row["analysis_label"]),
                "ok",
                len(probe),
                f"{filter_column}={filter_value}",
            )
        except Exception as error:
            record_status(
                spec.key,
                "PJM probe",
                str(row["analysis_label"]),
                "failed",
                0,
                repr(error),
            )
        time.sleep(HOSTED_CALL_PAUSE_SECONDS)
    routes = pd.DataFrame(route_rows)
    if routes.empty or not routes["analysis_label"].eq(spec.benchmark_label).any():
        raise RuntimeError("The PPL benchmark could not be resolved in the hosted LMP data.")
    local_count = routes["analysis_label"].ne(spec.benchmark_label).sum()
    if local_count == 0:
        raise RuntimeError("No Susquehanna-area candidate passed the hosted one-day probe.")
    DISCOVERY_OUTPUTS["pjm_query_routes_df"] = routes.copy()
    lmp = download_hosted_routes(client, spec, routes)
    return lmp, routes


def download_wenatchee_prices(
    spec: SiteSpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = safe_get_client()
    locations = (spec.benchmark_label, *spec.fixed_candidate_labels)
    probe_start = local_midnight("2026-07-15", spec.timezone).tz_convert("UTC")
    rows: list[dict[str, object]] = []
    for priority, location in enumerate(locations):
        probe = hosted_call(
            client,
            str(spec.lmp_dataset),
            start=probe_start,
            end=probe_start + pd.Timedelta(days=1),
            filter_column="location",
            filter_value=location,
            filter_operator="=",
            resample="1 hour",
            resample_by="location",
            resample_function="mean",
            limit=48,
        )
        if not probe.empty:
            rows.append(
                {
                    "analysis_label": location,
                    "source_location": location,
                    "source_id": np.nan,
                    "analysis_role": (
                        "Mid-Columbia benchmark"
                        if location == spec.benchmark_label
                        else "East Wenatchee-area proxy candidate"
                    ),
                    "selection_priority": priority - 1,
                    "query_filter_column": "location",
                    "query_filter_value": location,
                    "probe_rows": len(probe),
                }
            )
        time.sleep(HOSTED_CALL_PAUSE_SECONDS)
    routes = pd.DataFrame(rows)
    if routes.empty:
        raise RuntimeError("No configured Washington price series passed the probe.")
    DISCOVERY_OUTPUTS["wenatchee_query_routes_df"] = routes.copy()
    return download_hosted_routes(client, spec, routes), routes


# =============================================================================
# SHARED ANALYTICAL ENGINE
# =============================================================================


def metadata_for_core(
    spec: SiteSpec,
    mapping: pd.DataFrame,
    candidates: tuple[str, ...],
) -> pd.DataFrame:
    source_lookup = mapping.set_index("analysis_label")
    rows: list[dict[str, object]] = []
    for priority, location in enumerate(candidates):
        source = source_lookup.loc[location] if location in source_lookup.index else None
        rows.append(
            {
                "location": location,
                "ptid_from_current_p19": (
                    np.nan if source is None else source.get("source_id", np.nan)
                ),
                "resource_description": (
                    location
                    if source is None
                    else str(source.get("source_location", location))
                ),
                "latitude": np.nan,
                "longitude": np.nan,
                "distance_from_alcoa_dsasp_km": np.nan,
                "subzone": spec.iso,
                "zone": spec.benchmark_label,
                "analysis_role": (
                    "local price proxy"
                    if source is None
                    else str(source.get("analysis_role", "local price proxy"))
                ),
                "independent_candidate": True,
                "selection_priority": priority,
                "archive_probe": str(source.get("probe_status", "configured"))
                if source is not None
                else "configured",
            }
        )
    return pd.DataFrame(rows)


def add_clear_price_aliases(
    frame: pd.DataFrame,
    spec: SiteSpec,
) -> pd.DataFrame:
    data = frame.copy()
    data["benchmark_location"] = spec.benchmark_label
    data["benchmark_price"] = data["north_zone_lmp"]
    data["focal_price"] = data["focal_node_lmp"]
    data["focal_basis"] = data["focal_basis_vs_north"]
    data["price_construct_note"] = spec.price_note
    data["preliminary_design"] = spec.preliminary
    return data


def make_site_figure(
    spec: SiteSpec,
    analysis: pd.DataFrame,
    daily_volatility: pd.DataFrame,
) -> object | None:
    if not MAKE_PLOTS:
        return None
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return None
    treatment = local_midnight(spec.treatment_date_local, spec.timezone).tz_localize(None)
    daily = (
        analysis.assign(date_plot=analysis["hour_local"].dt.tz_localize(None).dt.normalize())
        .groupby("date_plot", as_index=False)
        .agg(
            focal_price=("focal_price", "mean"),
            benchmark_price=("benchmark_price", "mean"),
            focal_basis=("focal_basis", "mean"),
        )
    )
    focal_series_name = f"{analysis['focal_location'].iloc[0]}::BASIS_VS_NORTH"
    volatility = daily_volatility.loc[
        daily_volatility["series_name"].eq(focal_series_name)
    ].copy()
    figure, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    axes[0].plot(daily["date_plot"], daily["focal_price"], lw=0.7, label="Focal")
    axes[0].plot(
        daily["date_plot"], daily["benchmark_price"], lw=0.7, label="Benchmark"
    )
    axes[0].set_ylabel("Price ($/MWh)")
    axes[0].legend()
    axes[0].set_title(f"{spec.site_name}: harmonized price and volatility diagnostics")
    axes[1].plot(daily["date_plot"], daily["focal_basis"], color="#6a3d9a", lw=0.7)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel(f"Focal − {spec.benchmark_label}\n($/MWh)")
    if not volatility.empty:
        axes[2].plot(
            volatility["date_local"],
            volatility["realized_volatility"],
            color="#d95f02",
            lw=0.7,
        )
        axes[2].set_yscale("log")
    axes[2].set_ylabel("Conditional volatility\n($/MWh, log)")
    axes[2].set_xlabel("Local calendar date")
    for axis in axes:
        axis.axvline(treatment, color="red", ls="--", lw=1)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    return figure


def run_treatment_cutoff_sensitivity(
    enriched: pd.DataFrame,
    spec: SiteSpec,
    config: core.StudyConfig,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Refit the focal-basis mean model at documented event-date choices.

    This is especially important for Rockdale, which energized and expanded in
    stages.  The candidate cutoffs come from the declared design table; they
    are not searched over for a favorable estimate.
    """
    if not RUN_REGRESSIONS:
        return {}, pd.DataFrame()
    smf = core.import_statsmodels_formula()
    formula = (
        "focal_basis_vs_north ~ post + time_years + post_trend_years "
        "+ temperature_c + temperature_c_sq "
        "+ gas_fuel_cost_ccgt_usd_per_mwh "
        "+ C(hour_of_day) + C(day_of_week) + C(month)"
    )
    required = [
        "focal_basis_vs_north",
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
    cutoffs = [
        (spec.treatment_date_local, "primary", spec.treatment_note),
        *[
            (date_text, "sensitivity", note)
            for date_text, note in spec.alternative_treatment_dates
        ],
    ]
    results: dict[str, object] = {}
    tables: list[pd.DataFrame] = []
    for date_text, definition, note in cutoffs:
        cutoff = local_midnight(date_text, spec.timezone)
        sample = core.recompute_segmented_terms(enriched, cutoff)
        if sample["post"].nunique() != 2:
            continue
        model_name = f"cutoff_{spec.key}_{date_text.replace('-', '')}"
        result, table = core.fit_hac_formula(
            sample,
            model_name,
            "focal_basis_vs_north",
            formula,
            required,
            config.hac_max_lags,
            "hourly",
            "hour_utc",
            smf,
        )
        table.insert(0, "cutoff_note", note)
        table.insert(0, "cutoff_definition", definition)
        table.insert(0, "treatment_date_local", date_text)
        results[model_name] = result
        tables.append(
            table.loc[
                table["term"].isin(
                    ["post", "post_trend_years", "gas_fuel_cost_ccgt_usd_per_mwh"]
                )
            ]
        )
    if not tables:
        return results, pd.DataFrame()
    output = pd.concat(tables, ignore_index=True)
    output["p_value_fdr_bh_within_term"] = output.groupby(
        "term", group_keys=False
    )["p_value"].transform(core.benjamini_hochberg)
    return results, output


def analyze_site(
    spec: SiteSpec,
    lmp: pd.DataFrame,
    mapping: pd.DataFrame,
) -> dict[str, object]:
    candidates = tuple(
        mapping.loc[
            mapping["analysis_label"].ne(spec.benchmark_label), "analysis_label"
        ].astype(str)
    )
    if not candidates:
        raise RuntimeError(f"{spec.key} has no focal candidate price series.")
    config = core_config_for_site(spec, candidates)
    metadata = metadata_for_core(spec, mapping, candidates)
    start_local = local_midnight(spec.study_start_local, spec.timezone)
    treatment_local = local_midnight(spec.treatment_date_local, spec.timezone)
    end_local = local_midnight(spec.study_end_local, spec.timezone)
    weather = download_weather(spec, config)

    old_metadata = core.massena_node_candidates_df
    core.massena_node_candidates_df = metadata
    try:
        coverage, focal = core.build_node_coverage(
            lmp,
            [spec.benchmark_label, *candidates],
            start_local,
            treatment_local,
            end_local,
            config,
        )
        analysis = core.build_analysis_panel(
            lmp,
            weather,
            focal,
            start_local,
            treatment_local,
            end_local,
            config,
        )
        analysis = add_clear_price_aliases(analysis, spec)
        coverage_summary = core.build_coverage_summary(analysis, coverage)
        descriptive = core.build_descriptive_statistics(analysis)
        fundamentals, fundamentals_coverage = core.build_fundamentals_daily(
            analysis, config
        )
        enriched = core.enrich_hourly_with_fundamentals(
            analysis, fundamentals, config
        )
        enriched = add_clear_price_aliases(enriched, spec)
        daily_analysis = core.build_daily_analysis_enriched(enriched, config)
        mining_economics = core.build_mining_economics_output(daily_analysis)
        candidate_hourly = core.build_candidate_basis_hourly(
            enriched, coverage, focal, config
        )
        price_comparison = core.compare_candidate_node_prices(enriched, config)
        outlier_diagnostics = core.build_outlier_diagnostics(enriched)

        if RUN_REGRESSIONS:
            baseline_models, baseline_coefficients = core.run_baseline_models(
                analysis, config
            )
            (
                candidate_mean_models,
                candidate_mean_coefficients,
                candidate_mean_effects,
            ) = core.run_candidate_mean_models(candidate_hourly, config)
            volatility_series = core.build_volatility_series(
                enriched, candidate_hourly, focal, config
            )
            benchmark_mask = volatility_series["series_name"].eq("NORTH::LMP")
            volatility_series.loc[benchmark_mask, "series_name"] = (
                f"{spec.benchmark_label}::PRICE"
            )
            volatility_series.loc[benchmark_mask, "location"] = spec.benchmark_label
            volatility_series.loc[benchmark_mask, "series_family"] = "benchmark_price"
            conditional_residuals, volatility_mean_models = (
                core.estimate_conditional_mean_residuals(volatility_series, config)
            )
            variance_summary = core.robust_dispersion_summary(
                conditional_residuals, config
            )
            variance_tests = core.run_variance_tests(conditional_residuals, config)
            tail_risk = core.build_tail_risk_results(conditional_residuals, config)
            daily_volatility = core.build_daily_volatility(
                conditional_residuals, config
            )
            (
                volatility_models,
                volatility_coefficients,
                volatility_key_results,
            ) = core.run_volatility_its_models(daily_volatility, config)
            robustness_models, robustness_coefficients = (
                core.run_fundamentals_robustness_models(
                    enriched, daily_analysis, config
                )
            )
            window_models, window_sensitivity = core.run_window_sensitivity(
                enriched, config
            )
            placebo_models, placebo_results = core.run_placebo_tests(
                enriched, config
            )
            event_model, event_coefficients = core.run_monthly_event_study(
                daily_analysis, config
            )
            robustness_models.update(window_models)
            robustness_models.update(placebo_models)
            robustness_models["monthly_event_study"] = event_model
            robustness_key_results = core.select_robustness_key_results(
                robustness_coefficients
            )
            cutoff_models, cutoff_sensitivity = run_treatment_cutoff_sensitivity(
                enriched, spec, config
            )
        else:
            baseline_models = {}
            baseline_coefficients = pd.DataFrame()
            candidate_mean_models = {}
            candidate_mean_coefficients = pd.DataFrame()
            candidate_mean_effects = pd.DataFrame()
            volatility_series = pd.DataFrame()
            conditional_residuals = pd.DataFrame()
            volatility_mean_models = {}
            variance_summary = pd.DataFrame()
            variance_tests = pd.DataFrame()
            tail_risk = pd.DataFrame()
            daily_volatility = pd.DataFrame()
            volatility_models = {}
            volatility_coefficients = pd.DataFrame()
            volatility_key_results = pd.DataFrame()
            robustness_models = {}
            robustness_coefficients = pd.DataFrame()
            robustness_key_results = pd.DataFrame()
            window_sensitivity = pd.DataFrame()
            placebo_results = pd.DataFrame()
            event_coefficients = pd.DataFrame()
            cutoff_models = {}
            cutoff_sensitivity = pd.DataFrame()

        figure = make_site_figure(spec, analysis, daily_volatility)
        return {
            "site_spec": spec,
            "core_config": config,
            "price_mapping_df": mapping,
            "node_metadata_df": metadata,
            "lmp_hourly_df": lmp,
            "weather_hourly_df": weather,
            "analysis_df": analysis,
            "analysis_enriched_df": enriched,
            "daily_analysis_df": daily_analysis,
            "coverage_df": coverage_summary,
            "node_coverage_df": coverage,
            "descriptive_df": descriptive,
            "fundamentals_daily_df": fundamentals,
            "fundamentals_coverage_df": fundamentals_coverage,
            "mining_economics_daily_df": mining_economics,
            "candidate_basis_hourly_df": candidate_hourly,
            "candidate_node_comparison_df": price_comparison,
            "candidate_mean_effects_df": candidate_mean_effects,
            "candidate_mean_coefficients_df": candidate_mean_coefficients,
            "candidate_mean_model_results": candidate_mean_models,
            "baseline_coefficients_df": baseline_coefficients,
            "baseline_model_results": baseline_models,
            "volatility_series_hourly_df": volatility_series,
            "conditional_residuals_hourly_df": conditional_residuals,
            "volatility_mean_model_results": volatility_mean_models,
            "variance_summary_df": variance_summary,
            "variance_tests_df": variance_tests,
            "tail_risk_results_df": tail_risk,
            "daily_volatility_df": daily_volatility,
            "volatility_its_coefficients_df": volatility_coefficients,
            "volatility_key_results_df": volatility_key_results,
            "volatility_model_results": volatility_models,
            "robustness_coefficients_df": robustness_coefficients,
            "robustness_key_results_df": robustness_key_results,
            "robustness_model_results": robustness_models,
            "window_sensitivity_df": window_sensitivity,
            "placebo_results_df": placebo_results,
            "event_study_coefficients_df": event_coefficients,
            "treatment_cutoff_sensitivity_df": cutoff_sensitivity,
            "treatment_cutoff_model_results": cutoff_models,
            "outlier_diagnostics_df": outlier_diagnostics,
            "site_figure": figure,
            "focal_location": focal,
        }
    finally:
        core.massena_node_candidates_df = old_metadata


# =============================================================================
# OUTPUT ASSEMBLY
# =============================================================================


def design_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    design_rows: list[dict[str, object]] = []
    treatment_rows: list[dict[str, object]] = []
    for spec in SITE_SPECS.values():
        design_rows.append(
            {
                "site_key": spec.key,
                "site_name": spec.site_name,
                "iso": spec.iso,
                "study_start_local": spec.study_start_local,
                "primary_treatment_date_local": spec.treatment_date_local,
                "study_end_local_exclusive": spec.study_end_local,
                "benchmark": spec.benchmark_label,
                "weather_station": spec.noaa_primary_station,
                "preliminary": spec.preliminary,
                "price_construct_note": spec.price_note,
                "post_period_events": "; ".join(
                    f"{date_text}: {note}"
                    for date_text, note in spec.post_period_events
                ),
            }
        )
        treatment_rows.append(
            {
                "site_key": spec.key,
                "treatment_date_local": spec.treatment_date_local,
                "definition": "primary",
                "note": spec.treatment_note,
            }
        )
        for date_text, note in spec.alternative_treatment_dates:
            treatment_rows.append(
                {
                    "site_key": spec.key,
                    "treatment_date_local": date_text,
                    "definition": "sensitivity",
                    "note": note,
                }
            )
        for date_text, note in spec.post_period_events:
            treatment_rows.append(
                {
                    "site_key": spec.key,
                    "treatment_date_local": date_text,
                    "definition": "post-period regime event",
                    "note": note,
                }
            )
    return pd.DataFrame(design_rows), pd.DataFrame(treatment_rows)


def stack_output(
    results: dict[str, dict[str, object]],
    object_name: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for site_key, output in results.items():
        frame = output.get(object_name)
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            copy = frame.copy()
            copy.insert(0, "site_key", site_key)
            frames.append(copy)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def expose_site_outputs(site_key: str, output: dict[str, object]) -> None:
    """Place every site result in Spyder with an unambiguous prefix."""
    for name, value in output.items():
        if name in {"site_spec", "core_config"}:
            continue
        globals()[f"{site_key}_{name}"] = value


def run_one_site(spec: SiteSpec) -> dict[str, object]:
    print("\n" + "=" * 78)
    print(f"{spec.site_name.upper()} — {spec.iso}")
    print("=" * 78)
    print(f"Study window: {spec.study_start_local} through {spec.study_end_local} (exclusive)")
    print(f"Treatment:    {spec.treatment_date_local}")
    print(f"Benchmark:    {spec.benchmark_label}")
    print(f"Design note:  {spec.price_note}")
    if spec.preliminary:
        print("WARNING: preliminary asymmetric window; do not pool as a 3+3 replication.")

    if spec.iso == "ERCOT":
        lmp, mapping = download_rockdale_prices(spec)
    elif spec.iso == "PJM":
        lmp, mapping = download_nautilus_prices(spec)
    elif spec.iso == "CAISO/WEIM":
        lmp, mapping = download_wenatchee_prices(spec)
    else:
        raise ValueError(f"Unsupported ISO adapter: {spec.iso}")
    return analyze_site(spec, lmp, mapping)


def run_all_sites() -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    STATUS_ROWS.clear()
    DISCOVERY_OUTPUTS.clear()
    requested = list(RUN_SITE_KEYS)
    if RUN_PRELIMINARY_WASHINGTON and "wenatchee" not in requested:
        requested.append("wenatchee")
    unknown = sorted(set(requested) - set(SITE_SPECS))
    if unknown:
        raise ValueError(f"Unknown RUN_SITE_KEYS: {unknown}")

    print("MULTI-ISO DATA-CENTER LMP + VOLATILITY STUDY")
    print("============================================")
    print(f"Python executable: {sys.executable}")
    print(f"Sites requested:   {', '.join(requested)}")
    print("Storage:           in-memory DataFrames only; no data export")

    completed: dict[str, dict[str, object]] = {}
    errors: list[dict[str, object]] = []
    for site_key in requested:
        spec = SITE_SPECS[site_key]
        try:
            output = run_one_site(spec)
            completed[site_key] = output
            expose_site_outputs(site_key, output)
            print(f"\n{site_key}: COMPLETE")
        except Exception as error:
            errors.append(
                {
                    "site_key": site_key,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"\n{site_key}: FAILED WITHOUT DISCARDING COMPLETED SITES")
            print(str(error))
    for name, frame in DISCOVERY_OUTPUTS.items():
        globals()[name] = frame
    return completed, pd.DataFrame(errors)


if __name__ == "__main__":
    site_design_df, treatment_definitions_df = design_tables()
    results_by_site, site_errors_df = run_all_sites()
    download_status_df = pd.DataFrame(STATUS_ROWS)

    cross_site_mean_effects_df = stack_output(
        results_by_site, "candidate_mean_effects_df"
    )
    cross_site_variance_tests_df = stack_output(
        results_by_site, "variance_tests_df"
    )
    cross_site_volatility_effects_df = stack_output(
        results_by_site, "volatility_key_results_df"
    )
    cross_site_tail_risk_df = stack_output(
        results_by_site, "tail_risk_results_df"
    )
    cross_site_robustness_results_df = stack_output(
        results_by_site, "robustness_key_results_df"
    )
    cross_site_cutoff_sensitivity_df = stack_output(
        results_by_site, "treatment_cutoff_sensitivity_df"
    )

    print("\n" + "=" * 78)
    print("RUN SUMMARY")
    print("=" * 78)
    print(f"Completed sites: {', '.join(results_by_site) or 'none'}")
    if not site_errors_df.empty:
        print("Sites needing attention:")
        print(site_errors_df[["site_key", "error_type", "error_message"]].to_string(index=False))
    print(
        "\nOpen results_by_site and the cross_site_* DataFrames in Spyder's "
        "Variable Explorer. Site-specific objects use rockdale_*, nautilus_*, "
        "and wenatchee_* prefixes. Nothing was exported."
    )
