# -*- coding: utf-8 -*-
"""LMP DATA-CENTER ANALYSIS -- ONE SELF-CONTAINED SPYDER SCRIPT

Open this .py file FROM INSIDE SPYDER (File > Open), then press F5.
Do not open the old ZIP, a Word document, or a separate launcher.
No companion .py files, source-code downloads, or sys.path edits are needed.

Default: real-data full run of the NYISO, ERCOT and PJM legacy pilots.
PJM requires your existing GRIDSTATUS_API_KEY and sufficient remaining quota.
No API key is printed or written into this file. No cloud resources are created.
AWS downloads are OFF unless explicitly enabled in the Washington settings.

What is preserved from the supplied September 2026 project:
  - NYISO integrated-hourly archives; ERCOT ordinary LZ versus hub RT15 SPP;
    hosted PJM metadata/identity checks; NOAA weather; Henry Hub daily gas.
  - Complete-interval hourly aggregation, missingness/alias screens,
    daily mean-basis ITS with calendar-day HAC, hourly residual second moments,
    directional semivariance, fixed-preperiod tails, block-bootstrap ratios,
    event-time diagnostics, window/date/winsor sensitivity, preperiod placebo.
  - The common package's DAILY mean regression, not an exact rerun of the
    earlier HOURLY-only Massena estimator. No claim of a causal AI effect.

Named pandas DataFrames are published to Spyder as each site completes.
Re-running with RUN_MODE='analyze_cached' uses local checkpoints only.
RUN_MODE='demo' is an optional OFFLINE SYNTHETIC software test, never evidence.

PRIMARY IMPLEMENTATION REFERENCES (consulted 2026-09-22):
  https://docs.spyder-ide.org/current/panes/editor.html
  https://docs.spyder-ide.org/current/panes/variableexplorer.html
  https://github.com/gridstatus/gridstatusio
  https://raw.githubusercontent.com/gridstatus/gridstatus/v0.36.0/gridstatus/ercot.py
  https://www.ncei.noaa.gov/access/services/data/v1
  https://mis.nyiso.com/public/csv/rtlbmp
  https://fred.stlouisfed.org/series/DHHNGSP
  https://oasis-bulk.caiso.com/

This is readable consolidated source, not a loader that extracts/imports
another Python project. Ordinary third-party Python packages are still needed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# %% SETTINGS -- EDIT ONLY THIS SECTION FOR NORMAL USE
# =============================================================================
RUN_MODE = "full"  # "full", "probe", "analyze_cached", or "demo"
RUN_SITES = ("massena", "rockdale", "nautilus")

# Uses this same folder regardless of where you save the .py file.
PROJECT_FOLDER = Path.home() / "data_center_study_data" / "LMP_single_file"
CACHE_DIR = PROJECT_FOLDER / "cache"
USE_CACHE = True
REUSE_PREVIOUS_PROJECT_CACHE = True
SAVE_INPUT_CHECKPOINTS = True  # real input frames only, never pickle/code
SAVE_RESULT_TABLES = False    # results are available in Variable Explorer anyway
EXPORT_LATEX_TABLES = True
MAKE_PLOTS = True             # separate figures, one focal node per site
MAX_BLAS_THREADS = 2          # optional threadpoolctl limit only during estimation

# Install only MISSING packages into the Python interpreter running this file.
# Never silently upgrade/downgrade an existing installation. A broken installed
# binary package may still require restarting Spyder after a manual repair.
INSTALL_MISSING_PACKAGES = True

NYISO_SOURCE = "public"       # "public" or "hosted"; public uses no hosted rows
MAX_HOSTED_ROWS = 200_000      # protective FULL-run cap, not your subscription size
PROBE_MAX_HOSTED_ROWS = 25_000
ALLOW_UNKNOWN_QUOTA = False   # True only to authorize the manual cap when usage is unreadable
PJM_CATALOG_ROW_CAP = 10_000
PJM_ROUTES_PATH = CACHE_DIR / "pjm_candidate_routes.json"

# This remaster defaults to EXPLORATORY proxy analysis so one F5 can attempt all
# three markets. This is NOT confirmation of electrical mapping or a causal
# facility effect. Set False to stop PJM after discovery pending manual review.
ALLOW_UNVERIFIED_PJM_PROXY = True

# Optional verified/manual PJM routes can be entered here instead of editing JSON.
# Each dict needs analysis_label, query_filter_column, query_filter_value.
# Include benchmark label "PPL" and at least one distinct local candidate.
# Do not invent node IDs. Empty tuple retains the inherited discovery procedure.
PJM_MANUAL_ROUTES = ()

BOOTSTRAP_DRAWS = 499         # increase to 1999+ after checking the pilot
BOOTSTRAP_BLOCK_DAYS = 7
MIN_HOURLY_COVERAGE = 0.80
MIN_DAILY_COVERAGE = 0.90
MIN_DAYS_PER_SIDE = 90
HAC_DAYS = 30

# Optional site/date overrides; empty means preserve the supplied registry below.
# Example: {"massena": {"start": "2017-05-01", "end": "2019-05-01"}}
SITE_OVERRIDES = {}

# WASHINGTON: optional parser/download helper in THIS SAME FILE.
# "off" does nothing; "inspect_local" reads existing files without AWS calls;
# "download_one" downloads a single actual S3 object, then inspects local files.
WA_MODE = "off"
WA_LOCAL_FOLDER = PROJECT_FOLDER / "washington_raw"
WA_S3_URI = ""                       # actual s3://bucket/object from CAISO
WA_AWS_PROFILE = "lmp-research"       # credentials stay in local AWS configuration
WA_AWS_REGION = None
WA_ACKNOWLEDGE_REQUESTER_PAYS = False
WA_MAX_DOWNLOAD_MIB = 256
WA_MAX_RETAINED_ROWS = 2_000_000
WA_PRODUCT = "RT15"                  # RT15 or RT5; never combine products
WA_EXPECTED_MARKET_RUN_ID = "RTPD"    # RTPD for RT15; RTM for RT5 raw OASIS
WA_START = "2019-01-01"
WA_END = "2023-07-01"                # exclusive, UTC archive filtering
WA_NODES = (
    "QUIN_CH_1_1GNODE", "GCOUL_BP_LNODES34", "MIDCDOPD_2_AVAGNODE",
    "MIDCCHPD_2_AVAGNODE", "MIDCGCPD_2_AVAGNODE", "DWMSH_SC_LNODE693",
)
# =========================== END USER SETTINGS ===============================


# %% Dependency check and imports
# =============================================================================

import importlib
import importlib.metadata
import importlib.util
import subprocess
import json
import time
import traceback
import hashlib
import itertools
import math
import re
import zipfile
import tempfile
from dataclasses import dataclass, asdict, replace
from io import BytesIO
from contextlib import nullcontext
from typing import Iterator, Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse, unquote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

os.environ.setdefault("GSIO_SKIP_VERSION_CHECK", "true")


def _ensure_packages(packages):
    """Install missing imports only; never replace installed core libraries."""
    missing = [requirement for module, requirement in packages.items()
               if importlib.util.find_spec(module) is None]
    if not missing:
        return
    command = [sys.executable, "-m", "pip", "install", *missing]
    if not INSTALL_MISSING_PACKAGES:
        rendered = subprocess.list2cmdline(command)
        raise RuntimeError("Missing packages. Run in Anaconda Prompt:\n" + rendered
                           + "\nThen restart Spyder's kernel and press F5.")
    print("Installing missing packages into:", sys.executable, flush=True)
    print("Packages:", ", ".join(missing), flush=True)
    try:
        # Pin every currently installed distribution while resolving missing
        # packages. Refuse conflicts rather than changing the user's environment.
        constraints = []
        for distribution in importlib.metadata.distributions():
            name = distribution.metadata.get('Name')
            version = distribution.version
            if name and version and re.fullmatch(r'[A-Za-z0-9_.-]+', name):
                constraints.append(name + '==' + version)
        with tempfile.TemporaryDirectory(prefix='lmp_pip_') as directory:
            constraint_file = Path(directory) / 'existing_versions.txt'
            constraint_file.write_text('\n'.join(sorted(set(constraints))), encoding='utf-8')
            subprocess.run([*command, '--constraint', str(constraint_file)],
                           check=True, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Package installation did not finish successfully.\n"
                           + subprocess.list2cmdline(command)
                           + "\nRun that command in Anaconda Prompt; restart the kernel.") from exc
    importlib.invalidate_caches()


_ensure_packages({"numpy": "numpy>=1.26,<3", "pandas": "pandas>=2.2,<4",
                  "scipy": "scipy>=1.12,<2", "statsmodels": "statsmodels>=0.14,<0.15",
                  "patsy": "patsy>=0.5.6"})
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = PROJECT_FOLDER


# %% Inherited study registry -- nominal dates and unverified proxy mappings
# =============================================================================

@dataclass(frozen=True)
class Site:
    key: str
    name: str
    iso: str
    timezone: str
    start: str
    event: str
    end: str
    benchmark: str
    nodes: tuple[str, ...]
    noaa_station: str
    noaa_name: str
    dataset: str
    interval_minutes: int
    ai_tier: str = 'C'
    date_status: str = 'legacy nominal date; operational ramp not verified'
    mapping_status: str = 'regional/nodal proxy, not a verified facility meter'
    alternatives: tuple[str, ...] = ()

    def timestamp(self, field: str) -> pd.Timestamp:
        return pd.Timestamp(getattr(self, field)).tz_localize(self.timezone)

SITES = {'massena': Site('massena',
        'Massena computing/mining pilot',
        'NYISO',
        'America/New_York',
        '2015-05-01',
        '2018-05-01',
        '2021-05-01',
        'NORTH',
        ('SITHE___MASSENA',
            'ALCOA___DSASP',
            'HQ_GEN_CEDARS',
            'ST LAWRENCE____',
            'ALCOA_RYNLDS___DRP'),
        '72622394725',
        'Massena International Airport',
        'nyiso_lmp_real_time_hourly',
        60),
    'rockdale': Site('rockdale',
        'Whinstone/Rockdale mining pilot',
        'ERCOT',
        'America/Chicago',
        '2017-05-01',
        '2020-05-01',
        '2023-05-01',
        'HB_SOUTH',
        ('LZ_SOUTH',
            ),
        '72103400351',
        'Cameron Municipal Airport',
        'ercot_public_rtm_spp',
        15,
        mapping_status='legacy SOUTH zone minus SOUTH hub; Rockdale electrical mapping unverified',
        alternatives=('2021-05-26',
            )),
    'nautilus': Site('nautilus',
        'Nautilus/Susquehanna mining-phase pilot',
        'PJM',
        'America/New_York',
        '2020-02-01',
        '2023-02-01',
        '2026-02-01',
        'PPL',
        (),
        '72513014777',
        'Wilkes-Barre/Scranton International Airport',
        'pjm_lmp_real_time_hourly',
        60,
        mapping_status='name-screened candidate pnodes; connection not verified',
        alternatives=('2023-04-01',
            ))}

def registry_frame() -> pd.DataFrame:
    rows = []
    for s in SITES.values():
        s = replace(s, **SITE_OVERRIDES.get(s.key, {}))
        row = asdict(s)
        row.update(phase_id='legacy_pilot',
            first_energization_date=None,
            first_production_load_date=None,
            monthly_energized_mw=None,
            planned_mw=None,
            announcement_date=None,
            construction_start_date=None,
            source_urls='See attached project handoff; legacy conventions require primary-source verification',
            concurrent_generation_events=None,
            concurrent_transmission_events=None,
            eligible_for_ai_pool=False)
        rows.append(row)
    return pd.DataFrame(rows)


# %% Built-in NYISO / NOAA / Henry Hub adapters retained from your original script
# =============================================================================

@dataclass(frozen=True)
class _core_StudyConfig:
    site_name: str = 'Coinmint Massena'
    treatment_date_local: str = '2018-05-01'
    years_each_side: int = 3
    timezone: str = 'America/New_York'
    zone_location: str = 'NORTH'
    lmp_source: str = 'auto'
    gridstatus_dataset: str = 'nyiso_lmp_real_time_hourly'
    gridstatus_query_limit: int = 10000
    gridstatus_quota_buffer: int = 2000
    download_all_candidate_nodes: bool = True
    primary_node_priority: tuple[str, ...] = ('SITHE___MASSENA', 'ALCOA___DSASP', 'HQ_GEN_CEDARS', 'ST LAWRENCE____')
    generator_locations: tuple[str,
        ...] = ('SITHE___MASSENA',
        'ALCOA___DSASP',
        'HQ_GEN_CEDARS',
        'ST LAWRENCE____',
        'ALCOA_RYNLDS___DRP')
    alias_locations: tuple[str, ...] = ('ALCOA_RYNLDS___DRP',)
    preferred_min_node_coverage: float = 0.8
    noaa_station: str = '72622394725'
    noaa_station_name: str = 'Massena International Airport'
    hac_max_lags: int = 168
    fred_gas_series: str = 'DHHNGSP'
    ccgt_heat_rate_mmbtu_per_mwh: float = 7.5
    gas_heat_rate_scenarios: tuple[float, ...] = (7.0, 7.5, 10.0)
    gas_calendar_fill_limit_days: int = 7
    daily_hac_max_lags: int = 30
    winsor_tail_shares: tuple[float, ...] = (0.005, 0.01)
    robustness_window_years: tuple[int, ...] = (1, 2, 3)
    placebo_spacing_months: int = 6
    placebo_window_years: int = 1
    asic_efficiency_j_per_th: tuple[float, ...] = (30.0, 60.0, 100.0)
    btc_halving_dates: tuple[str, ...] = ('2016-07-09', '2020-05-11')
    minimum_daily_price_hours: int = 18
    variance_bootstrap_draws: int = 2000
    variance_bootstrap_block_days: int = 7
    variance_random_seed: int = 20260829
    volatility_log_epsilon: float = 1e-08
    tail_probabilities: tuple[float, ...] = (0.01, 0.05, 0.95, 0.99)

_core_CONFIG = _core_StudyConfig()

_core_NOAA_API_URL = 'https://www.ncei.noaa.gov/access/services/data/v1'

_core_NYISO_ARCHIVE_BASE_URL = 'https://mis.nyiso.com/public/csv/rtlbmp'

_core_FRED_GRAPH_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv'

_core_BAD_NOAA_QUALITY_FLAGS = {'2', '3', '6', '7'}

_core_STATUS_ROWS: list[dict[str, object]] = []

def _core_record_status(source: str, chunk: str, status: str, rows: int=0, message: str='') -> None:
    """Append a status row and print a compact progress message."""
    row = {'source': source, 'chunk': chunk, 'status': status, 'rows': int(rows), 'message': str(message)[:2000]}
    _core_STATUS_ROWS.append(row)
    print(f'{source:<8} | {chunk:<23} | {status:<8} | {int(rows):>9,} retained rows')
    if message:
        print(f'           {str(message)[:500]}')

def _core_year_chunks(start_local: pd.Timestamp, end_local: pd.Timestamp) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield local-time [start, end) chunks no longer than one year."""
    cursor = start_local
    while cursor < end_local:
        chunk_end = min(cursor + pd.DateOffset(years=1), end_local)
        yield (cursor, chunk_end)
        cursor = chunk_end

def _core_month_chunks(start_local: pd.Timestamp, end_local: pd.Timestamp) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield calendar-month [start, end) chunks in local NYISO time."""
    cursor = start_local
    while cursor < end_local:
        next_month = (cursor.tz_localize(None).to_period('M').to_timestamp() + pd.offsets.MonthBegin(1)).tz_localize(cursor.tz)
        chunk_end = min(next_month, end_local)
        yield (cursor, chunk_end)
        cursor = chunk_end

def _core_chunk_tag(start_local: pd.Timestamp, end_local: pd.Timestamp) -> str:
    return f"{start_local.strftime('%Y-%m-%d')}_to_{end_local.strftime('%Y-%m-%d')}"

def _core_get_api_usage_row(client, stage: str) -> dict[str, object] | None:
    """Return a compact quota snapshot; failure does not block the study."""
    try:
        usage = client.get_api_usage()
    except Exception as error:
        print(f'Quota check unavailable at {stage}: {error!r}')
        return None
    if not isinstance(usage, dict):
        return {'stage': stage, 'rows_used': np.nan, 'row_limit': np.nan, 'rows_remaining': np.nan, 'period_end': pd.NaT}
    limits = usage.get('limits') or {}
    period = usage.get('current_period_usage') or {}
    row_limit = limits.get('api_rows_returned_limit')
    rows_used = period.get('total_api_rows_returned')
    period_end = usage.get('current_period_end') or period.get('period_end') or period.get('end_time')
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
    return {'stage': stage,
        'rows_used': rows_used_number,
        'row_limit': row_limit_number,
        'rows_remaining': rows_remaining,
        'period_end': pd.to_datetime(period_end,
            errors='coerce',
            utc=True)}

def _core_empty_lmp_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=['hour_utc',
            'hour_local',
            'location',
            'location_type',
            'ptid',
            'market',
            'lmp',
            'energy',
            'congestion',
            'loss'])

def _core_fetch_nyiso_zip(url: str, attempts: int=4, timeout_seconds: int=90) -> bytes:
    """Fetch one public NYISO ZIP over HTTPS with bounded retries."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = Request(url,
                headers={'User-Agent': 'Massena-LMP-academic-research/1.1 (NYISO public archive client)',
                    'Accept': 'application/zip, application/octet-stream',
                    'Connection': 'close'})
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = response.read()
            if not payload.startswith(b'PK'):
                raise RuntimeError('NYISO returned a response that is not a ZIP archive.')
            return payload
        except HTTPError as error:
            last_error = error
            if error.code == 404:
                break
        except (URLError, TimeoutError, OSError, RuntimeError) as error:
            last_error = error
        if attempt < attempts:
            delay = 2 ** (attempt - 1)
            print(f'           NYISO HTTPS attempt {attempt} failed; retrying in {delay} seconds.')
            time.sleep(delay)
    assert last_error is not None
    raise RuntimeError(f'Could not retrieve {url}: {last_error!r}') from last_error

def _core_find_column_case_insensitive(frame: pd.DataFrame, *candidates: str) -> object | None:
    """Return the first matching column while tolerating case differences."""
    lower_names = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        match = lower_names.get(candidate.strip().lower())
        if match is not None:
            return match
    return None

def _core_nyiso_archive_times_to_utc(frame, time_column, location_column, config):
    """Use NYISO's explicit EDT/EST labels; unresolved DST records remain missing.

    Unlike the inherited fallback, never guess that an unresolved repeated hour
    is standard time or shift a nonexistent wall-clock time into another hour.
    """
    naive = pd.to_datetime(frame[time_column], errors='coerce')
    output = pd.Series(pd.NaT, index=frame.index, dtype='datetime64[ns, UTC]')
    valid = naive.notna()
    zone_column = _core_find_column_case_insensitive(frame, 'Time Zone')
    if zone_column is not None:
        zones = frame[zone_column].astype('string').str.strip().str.upper()
        recognized = valid & zones.isin(['EST', 'EDT'])
        if recognized.any():
            daylight = zones.loc[recognized].eq('EDT').to_numpy(dtype=bool)
            localized = naive.loc[recognized].dt.tz_localize(config.timezone,
                ambiguous=daylight, nonexistent='NaT')
            output.loc[recognized] = localized.dt.tz_convert('UTC')
        unresolved = int((valid & ~recognized).sum())
        if unresolved:
            print('NYISO: missing/unrecognized timezone labels rejected:', unresolved)
        return output
    for indices in frame.loc[valid].groupby(location_column, sort=False, dropna=False).groups.values():
        times = naive.loc[indices]
        try:
            localized = times.dt.tz_localize(config.timezone, ambiguous='infer', nonexistent='NaT')
        except Exception:
            localized = times.dt.tz_localize(config.timezone, ambiguous='NaT', nonexistent='NaT')
        output.loc[indices] = localized.dt.tz_convert('UTC')
    return output

def _core_normalize_nyiso_archive_rows(frame: pd.DataFrame,
    locations: list[str],
    location_type: str,
    config: _core_StudyConfig) -> pd.DataFrame:
    """Normalize retained rows from a raw NYISO integrated-hourly CSV."""
    if frame is None or frame.empty:
        return _core_empty_lmp_frame()
    data = frame.copy()
    location_column = _core_find_column_case_insensitive(data, 'Name', 'Location')
    time_column = _core_find_column_case_insensitive(data, 'Time Stamp', 'Timestamp')
    lmp_column = _core_find_column_case_insensitive(data, 'LBMP ($/MWHr)', 'LMP')
    loss_column = _core_find_column_case_insensitive(data, 'Marginal Cost Losses ($/MWHr)', 'Loss')
    congestion_column = _core_find_column_case_insensitive(data,
        'Marginal Cost Congestion ($/MWHr)',
        'Marginal Cost Congestion ($/MWH',
        'Congestion')
    required = {'time': time_column,
        'location': location_column,
        'lmp': lmp_column,
        'loss': loss_column,
        'congestion': congestion_column}
    missing = [name for name, column in required.items() if column is None]
    if missing:
        raise RuntimeError(f'NYISO archive schema is missing required column(s) {missing}; received: {list(data.columns)}')
    wanted = {location.upper() for location in locations}
    data = data.loc[data[location_column].astype('string').str.upper().isin(wanted)].copy()
    if data.empty:
        return _core_empty_lmp_frame()
    data['hour_utc'] = _core_nyiso_archive_times_to_utc(data, time_column, location_column, config).dt.floor('h')
    data['hour_local'] = data['hour_utc'].dt.tz_convert(config.timezone)
    data['location'] = data[location_column].astype('string')
    data['location_type'] = location_type
    data['lmp'] = pd.to_numeric(data[lmp_column], errors='coerce')
    data['loss'] = pd.to_numeric(data[loss_column], errors='coerce')
    data['congestion'] = -pd.to_numeric(data[congestion_column], errors='coerce')
    data['energy'] = data['lmp'] - data['loss'] - data['congestion']
    ptid_column = _core_find_column_case_insensitive(data, 'PTID')
    data['ptid'] = np.nan if ptid_column is None else pd.to_numeric(data[ptid_column], errors='coerce')
    data['market'] = 'REAL_TIME_HOURLY'
    data = data.dropna(subset=['hour_utc', 'location', 'lmp'])
    if data.groupby(['hour_utc', 'location'])['lmp'].nunique().gt(1).any():
        raise ValueError('NYISO conflicting hourly revisions; resolve before analysis.')
    return data[list(_core_empty_lmp_frame().columns)].sort_values(['hour_utc',
            'location']).drop_duplicates(['hour_utc',
            'location']).reset_index(drop=True)

def _core_parse_nyiso_month_zip(payload: bytes,
    archive_code: str,
    locations: list[str],
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    config: _core_StudyConfig) -> tuple[pd.DataFrame,
    int]:
    """Read only the requested names from one monthly NYISO archive."""
    location_type = 'zone' if archive_code == 'zone' else 'generator'
    frames: list[pd.DataFrame] = []
    missing_daily_files = 0
    try:
        archive = ZipFile(BytesIO(payload))
    except BadZipFile as error:
        raise RuntimeError('NYISO response could not be opened as a ZIP.') from error
    with archive:
        by_basename = {name.rsplit('/', 1)[-1].lower(): name for name in archive.namelist() if name.lower().endswith('.csv')}
        days = pd.date_range(month_start.normalize().tz_localize(None),
            month_end.normalize().tz_localize(None),
            freq='D',
            inclusive='left')
        for day in days:
            basename = f'{day:%Y%m%d}rtlbmp_{archive_code}.csv'.lower()
            member = by_basename.get(basename)
            if member is None:
                missing_daily_files += 1
                continue
            with archive.open(member) as handle:
                raw = pd.read_csv(handle, low_memory=False)
            retained = _core_normalize_nyiso_archive_rows(raw, locations, location_type, config)
            if not retained.empty:
                frames.append(retained)
    if not frames:
        return (_core_empty_lmp_frame(), missing_daily_files)
    return (pd.concat(frames, ignore_index=True, sort=False), missing_daily_files)

def _core_download_nyiso_lmp_https(start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    config: _core_StudyConfig) -> pd.DataFrame:
    """Download NORTH and all candidate nodes from NYISO's public HTTPS ZIPs."""
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    chunks = list(_core_month_chunks(start_local, end_local))
    archive_requests = (('zone', [config.zone_location]), ('gen', list(config.generator_locations)))
    print('\nNYISO PUBLIC HTTPS ARCHIVE DOWNLOAD')
    print('------------------------------------')
    print('Retaining NORTH plus all prespecified Massena-area candidates.')
    print(f'Monthly chunks: {len(chunks)}; ZIP requests: {len(chunks) * 2}')
    print('ZIP contents are parsed in memory; no files are exported.')
    first_month_start, _ = chunks[0]
    first_month_key = first_month_start.strftime('%Y%m01')
    preflight_url = f'{_core_NYISO_ARCHIVE_BASE_URL}/{first_month_key}rtlbmp_zone_csv.zip'
    print("Testing access to NYISO's archive host before the full download...")
    try:
        preflight_payload: bytes | None = _core_fetch_nyiso_zip(preflight_url, attempts=2, timeout_seconds=30)
    except Exception as error:
        _core_record_status('NYISO', 'archive_preflight', 'failed', 0, repr(error))
        raise RuntimeError('NYISO archive connection preflight failed. No monthly download loop was started. This is a network route to mis.nyiso.com, not a node-name or parsing problem. Open https://mis.nyiso.com/public/P-4Blist.htm in the same network to test browser access. If it is also unreachable, use the GridStatus.io hosted route after the row allowance resets.') from error
    print('NYISO archive connection preflight passed.')
    for month_start, month_end in chunks:
        month_key = month_start.strftime('%Y%m01')
        month_label = month_start.strftime('%Y-%m')
        for archive_code, locations in archive_requests:
            tag = f'{archive_code}:{month_label}'
            url = f'{_core_NYISO_ARCHIVE_BASE_URL}/{month_key}rtlbmp_{archive_code}_csv.zip'
            try:
                if url == preflight_url and preflight_payload is not None:
                    payload = preflight_payload
                    preflight_payload = None
                else:
                    payload = _core_fetch_nyiso_zip(url)
                retained, missing_daily_files = _core_parse_nyiso_month_zip(payload,
                    archive_code,
                    locations,
                    month_start,
                    month_end,
                    config)
                frames.append(retained)
                message = '' if missing_daily_files == 0 else f'{missing_daily_files} expected daily CSV(s) absent'
                status = 'ok' if len(retained) else 'empty'
                _core_record_status('NYISO', tag, status, len(retained), message)
            except Exception as error:
                failures.append(tag)
                _core_record_status('NYISO', tag, 'failed', 0, repr(error))
            time.sleep(0.1)
    retained_frames = [frame for frame in frames if not frame.empty]
    if not retained_frames:
        raise RuntimeError("NYISO's HTTPS archive returned no retained LMP observations. Check whether https://mis.nyiso.com opens in a browser and inspect download_status_df.")
    lmp = pd.concat(retained_frames, ignore_index=True, sort=False)
    start_utc = start_local.tz_convert('UTC')
    end_utc = end_local.tz_convert('UTC')
    lmp = lmp.loc[lmp['hour_utc'].ge(start_utc) & lmp['hour_utc'].lt(end_utc)].copy()
    if lmp.groupby(['hour_utc', 'location'])['lmp'].nunique().gt(1).any():
        raise ValueError('NYISO conflicting hourly revisions across archives.')
    lmp = lmp.sort_values(['hour_utc', 'location']).drop_duplicates(['hour_utc', 'location']).reset_index(drop=True)
    if failures:
        print(f'\nWARNING: NYISO HTTPS failed after retries for {len(failures)} archive(s). The run will continue if NORTH is available; inspect download_status_df and coverage_df.')
    zone_rows = lmp.loc[lmp['location'].str.upper().eq(config.zone_location.upper())]
    if zone_rows.empty:
        raise RuntimeError(f"NYISO's HTTPS archive returned no {config.zone_location} rows.")
    return lmp

def _core_fetch_noaa_json(parameters: dict[str, str], attempts: int=5) -> list[dict]:
    url = f'{_core_NOAA_API_URL}?{urlencode(parameters)}'
    request = Request(url, headers={'User-Agent': 'Massena-LMP-academic-research/1.0 (NOAA NCEI public data client)'})
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=180) as response:
                payload = response.read()
                if response.status == 204 or not payload.strip():
                    return []
                decoded = json.loads(payload.decode('utf-8'))
                if isinstance(decoded, list):
                    return decoded
                raise RuntimeError('NOAA returned JSON that was not a list of observations.')
        except HTTPError as error:
            retryable = error.code in {408, 429, 500, 502, 503, 504}
            if not retryable or attempt == attempts:
                raise
        except (URLError, TimeoutError):
            if attempt == attempts:
                raise
        delay = 2 ** (attempt - 1)
        print(f'           NOAA attempt {attempt} failed; retrying in {delay} seconds.')
        time.sleep(delay)
    raise RuntimeError('NOAA request failed after all retry attempts.')

def _core_split_field(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in frame.columns:
        return pd.DataFrame(index=frame.index)
    return frame[column].astype('string').str.split(',', expand=True)

def _core_parse_noaa_temperature(frame: pd.DataFrame, column: str) -> pd.Series:
    """Parse TMP/DEW values from signed tenths of degrees Celsius."""
    parts = _core_split_field(frame, column)
    if parts.empty:
        return pd.Series(np.nan, index=frame.index, dtype='float64')
    value = pd.to_numeric(parts[0], errors='coerce')
    quality = parts[1].astype('string') if parts.shape[1] > 1 else pd.Series(pd.NA, index=frame.index, dtype='string')
    value = value.mask(value.abs() >= 9999)
    value = value.mask(quality.isin(_core_BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0

def _core_parse_noaa_wind_speed(frame: pd.DataFrame) -> pd.Series:
    """Parse WND speed in metres per second."""
    parts = _core_split_field(frame, 'WND')
    if parts.empty or parts.shape[1] <= 3:
        return pd.Series(np.nan, index=frame.index, dtype='float64')
    value = pd.to_numeric(parts[3], errors='coerce')
    quality = parts[4].astype('string') if parts.shape[1] > 4 else pd.Series(pd.NA, index=frame.index, dtype='string')
    value = value.mask(value >= 9999)
    value = value.mask(quality.isin(_core_BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0

def _core_parse_noaa_precipitation(frame: pd.DataFrame) -> pd.Series:
    """Parse the AA1 liquid-precipitation depth in millimetres."""
    parts = _core_split_field(frame, 'AA1')
    if parts.empty or parts.shape[1] <= 1:
        return pd.Series(np.nan, index=frame.index, dtype='float64')
    value = pd.to_numeric(parts[1], errors='coerce')
    quality = parts[3].astype('string') if parts.shape[1] > 3 else pd.Series(pd.NA, index=frame.index, dtype='string')
    value = value.mask(value >= 9999)
    value = value.mask(quality.isin(_core_BAD_NOAA_QUALITY_FLAGS))
    return value / 10.0

def _core_relative_humidity_percent(temperature_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    """Magnus-formula relative humidity, clipped to 0--100 percent."""
    numerator = np.exp(17.625 * dewpoint_c / (243.04 + dewpoint_c))
    denominator = np.exp(17.625 * temperature_c / (243.04 + temperature_c))
    return (100.0 * numerator / denominator).clip(lower=0.0, upper=100.0)

def _core_normalize_noaa(frame: pd.DataFrame) -> pd.DataFrame:
    if 'DATE' not in frame.columns:
        raise RuntimeError(f'NOAA returned an unexpected schema without DATE. Columns received: {list(frame.columns)}')
    data = frame.copy()
    data['observation_time_utc'] = pd.to_datetime(data['DATE'], errors='coerce', utc=True)
    data['temperature_c'] = _core_parse_noaa_temperature(data, 'TMP')
    data['dewpoint_c'] = _core_parse_noaa_temperature(data, 'DEW')
    data['wind_speed_ms'] = _core_parse_noaa_wind_speed(data)
    data['precipitation_report_mm'] = _core_parse_noaa_precipitation(data)
    data['relative_humidity_pct'] = _core_relative_humidity_percent(data['temperature_c'], data['dewpoint_c'])
    return data.dropna(subset=['observation_time_utc'])

def _core_download_noaa_weather(start_local: pd.Timestamp, end_local: pd.Timestamp, config: _core_StudyConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    chunks = list(_core_year_chunks(start_local, end_local))
    print('\nNOAA WEATHER DOWNLOAD')
    print('---------------------')
    print(f'Station: {config.noaa_station} — {config.noaa_station_name}')
    print(f'Year-sized chunks: {len(chunks)}')
    for chunk_start, chunk_end in chunks:
        tag = _core_chunk_tag(chunk_start, chunk_end)
        try:
            start_utc = chunk_start.tz_convert('UTC')
            final_second_utc = chunk_end.tz_convert('UTC') - pd.Timedelta(seconds=1)
            parameters = {'dataset': 'global-hourly',
                'stations': config.noaa_station,
                'startDate': start_utc.strftime('%Y-%m-%dT%H:%M:%S'),
                'endDate': final_second_utc.strftime('%Y-%m-%dT%H:%M:%S'),
                'format': 'json',
                'includeStationName': 'true',
                'includeStationLocation': 'true'}
            rows = _core_fetch_noaa_json(parameters)
            if not rows:
                raise RuntimeError('NOAA returned zero observations.')
            normalized = _core_normalize_noaa(pd.DataFrame(rows))
            frames.append(normalized)
            _core_record_status('NOAA', tag, 'ok', len(normalized))
            time.sleep(0.15)
        except Exception as error:
            failures.append(tag)
            _core_record_status('NOAA', tag, 'failed', 0, repr(error))
    if not frames:
        raise RuntimeError('No NOAA weather observations were obtained.')
    raw = pd.concat(frames, ignore_index=True, sort=False)
    start_utc = start_local.tz_convert('UTC')
    end_utc = end_local.tz_convert('UTC')
    raw = raw.loc[raw['observation_time_utc'].ge(start_utc) & raw['observation_time_utc'].lt(end_utc)].copy()
    raw['hour_utc'] = raw['observation_time_utc'].dt.floor('h')
    hourly = raw.groupby('hour_utc',
        as_index=False).agg(temperature_c=('temperature_c',
            'median'),
        dewpoint_c=('dewpoint_c',
            'median'),
        relative_humidity_pct=('relative_humidity_pct',
            'median'),
        wind_speed_ms=('wind_speed_ms',
            'median'),
        precipitation_report_mm=('precipitation_report_mm',
            'max'),
        weather_observation_count=('temperature_c',
            'count')).sort_values('hour_utc').reset_index(drop=True)
    hourly['temperature_f'] = hourly['temperature_c'] * 9 / 5 + 32
    hourly['dewpoint_f'] = hourly['dewpoint_c'] * 9 / 5 + 32
    hourly['hour_local'] = hourly['hour_utc'].dt.tz_convert(config.timezone)
    hourly['noaa_station'] = config.noaa_station
    hourly['noaa_station_name'] = config.noaa_station_name
    if failures:
        print(f'\nWARNING: NOAA failed after retries for {len(failures)} year-sized chunk(s). Inspect coverage before using the model.')
    return hourly

def _core_fetch_public_bytes(url: str, label: str, retries: int=4, timeout_seconds: int=90) -> bytes:
    """Download public bytes with bounded retries."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        request = Request(url,
            headers={'User-Agent': 'Mozilla/5.0 Massena-LMP-Academic-Research/2.0',
                'Accept': 'application/json,text/csv,*/*'})
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt < retries:
                pause = 2 ** (attempt - 1)
                print(f'{label} attempt {attempt} failed; retrying in {pause} seconds.')
                time.sleep(pause)
    raise RuntimeError(f'Could not download {label} after {retries} attempts: {last_error!r}') from last_error

def _core_download_henry_hub_daily(start_date: pd.Timestamp, end_date: pd.Timestamp, config: _core_StudyConfig) -> pd.DataFrame:
    """Download EIA's Henry Hub daily series through FRED CSV."""
    fetch_start = start_date - pd.Timedelta(days=14)
    query = urlencode({'id': config.fred_gas_series,
            'cosd': fetch_start.strftime('%Y-%m-%d'),
            'coed': end_date.strftime('%Y-%m-%d')})
    raw = pd.read_csv(BytesIO(_core_fetch_public_bytes(f'{_core_FRED_GRAPH_URL}?{query}',
                'FRED Henry Hub data')),
        na_values=['.',
            ''])
    date_column = next((column for column in ['observation_date', 'DATE', 'date'] if column in raw.columns), None)
    if date_column is None or config.fred_gas_series not in raw.columns:
        raise RuntimeError(f'FRED returned an unexpected schema: {raw.columns.tolist()}')
    gas = raw[[date_column,
            config.fred_gas_series]].rename(columns={date_column: 'date_local',
            config.fred_gas_series: 'henry_hub_usd_per_mmbtu'})
    gas['date_local'] = pd.to_datetime(gas['date_local'], errors='coerce').dt.normalize()
    gas['henry_hub_usd_per_mmbtu'] = pd.to_numeric(gas['henry_hub_usd_per_mmbtu'], errors='coerce')
    return gas.dropna(subset=['date_local']).sort_values('date_local')


# %% Built-in ERCOT and PJM adapters -- no companion imports
# =============================================================================

_legacy_PJM_MAX_LOCAL_CANDIDATES = 2

_legacy_HOSTED_CALL_PAUSE_SECONDS = 2.15

@dataclass(frozen=True)
class _legacy_SiteSpec:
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
    lmp_frequency: str = 'hourly'
    preliminary: bool = False
    treatment_note: str = ''
    price_note: str = ''
    alternative_treatment_dates: tuple[tuple[str, str], ...] = ()
    post_period_events: tuple[tuple[str, str], ...] = ()

_legacy_SITE_SPECS: dict[str,
    _legacy_SiteSpec] = {'rockdale': _legacy_SiteSpec(key='rockdale',
        site_name='Riot/Whinstone Rockdale',
        iso='ERCOT',
        timezone='America/Chicago',
        study_start_local='2017-05-01',
        treatment_date_local='2020-05-01',
        study_end_local='2023-05-01',
        benchmark_label='HB_SOUTH',
        fixed_candidate_labels=('LZ_SOUTH',
            ),
        noaa_primary_station='72103400351',
        noaa_primary_name='Cameron Municipal Airport',
        noaa_backup_station='72376123901',
        noaa_backup_name='Caldwell Municipal Airport',
        treatment_note='May 2020 initial 130 MW Rockdale PPA/energization convention; the facility expanded in stages, so this is a ramp treatment.',
        price_note='ERCOT public proxy: LZ_SOUTH real-time SPP minus HB_SOUTH SPP; not a private facility-meter or electrical-bus price.',
        alternative_treatment_dates=(('2021-05-26',
            'Riot acquisition / expansion regime'),
            ('2022-03-01',
            'additional 65 MW PPA block'),
            ('2022-11-01',
            'additional 150 MW PPA block'))),
    'nautilus': _legacy_SiteSpec(key='nautilus',
        site_name='Nautilus Cryptomine at Susquehanna',
        iso='PJM',
        timezone='America/New_York',
        study_start_local='2020-02-01',
        treatment_date_local='2023-02-01',
        study_end_local='2026-02-01',
        benchmark_label='PPL',
        noaa_primary_station='72513014777',
        noaa_primary_name='Wilkes-Barre/Scranton International Airport',
        lmp_dataset='pjm_lmp_real_time_hourly',
        treatment_note='February 2023 mining commencement; April 2023 full energization is retained as an alternative cutoff.',
        price_note='Susquehanna-labelled PJM pnode minus PPL zone. Nautilus is behind the meter, so the physical mechanism is reduced net nuclear injection rather than normal retail load settlement.',
        alternative_treatment_dates=(('2023-04-01',
            'reported full energization of TeraWulf share'),
            ),
        post_period_events=(('2024-10-02',
            'TeraWulf sold its 25% interest to Talen. The site exposure continued, but ownership and potentially operating policy changed; inspect event-time estimates on both sides of this date.'),
            )),
    'wenatchee': _legacy_SiteSpec(key='wenatchee',
        site_name='Sabey SDC Columbia, East Wenatchee',
        iso='CAISO/WEIM',
        timezone='America/Los_Angeles',
        study_start_local='2023-06-17',
        treatment_date_local='2025-11-01',
        study_end_local='2026-09-01',
        benchmark_label='MIDCCHPD_2_AVAGNODE',
        fixed_candidate_labels=('MIDCDOPD_2_AVAGNODE',
            'MIDCGCPD_2_AVAGNODE',
            'GCOUL_BP_LNODES34'),
        noaa_primary_station='72782594239',
        noaa_primary_name='Pangborn Memorial Airport',
        lmp_dataset='caiso_lmp_real_time_5_min',
        lmp_frequency='subhourly',
        preliminary=True,
        treatment_note='November 2025 announced capacity-availability convention, not a verified meter-level load commencement date.',
        price_note='WEIM average-node proxy family; short and asymmetric post period.')}

_legacy_PJM_SEARCH_TERMS = ('SUSQUEHANNA', 'SUSQHNA', 'SUSQ', 'TALEN', 'BERWICK', 'SALEM')

_legacy_STATUS_ROWS: list[dict[str, object]] = []

_legacy_DISCOVERY_OUTPUTS: dict[str, pd.DataFrame] = {}

def _legacy_record_status(site: str, source: str, chunk: str, status: str, rows: int=0, message: str='') -> None:
    row = {'site': site, 'source': source, 'chunk': chunk, 'status': status, 'rows': int(rows), 'message': str(message)[:1500]}
    _legacy_STATUS_ROWS.append(row)
    print(f'{site:10s} | {source:13s} | {chunk:23s} | {status:8s} | {rows:9,d} rows')
    if message:
        print(f'    {str(message)[:600]}')

def _legacy_snake_name(value: object) -> str:
    text = re.sub('[^0-9A-Za-z]+', '_', str(value)).strip('_').lower()
    return re.sub('_+', '_', text)

def _legacy_snake_columns(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data.columns = [_legacy_snake_name(column) for column in data.columns]
    return data

def _legacy_first_column(frame: pd.DataFrame,
    exact: Iterable[str],
    contains: Iterable[str]=(),
    required: bool=True) -> str | None:
    exact_normalized = [_legacy_snake_name(value) for value in exact]
    for candidate in exact_normalized:
        if candidate in frame.columns:
            return candidate
    for needle in contains:
        normalized = _legacy_snake_name(needle)
        for column in frame.columns:
            if normalized in column:
                return column
    if required:
        raise RuntimeError(f'Could not identify a required column. Tried {exact_normalized}; received {list(frame.columns)}')
    return None

def _legacy_local_midnight(date_text: str, timezone: str) -> pd.Timestamp:
    stamp = pd.Timestamp(date_text)
    return stamp.tz_localize(timezone) if stamp.tzinfo is None else stamp.tz_convert(timezone)

def _legacy_download_weather(spec: _legacy_SiteSpec, config: _core_StudyConfig) -> pd.DataFrame:
    start_local = _legacy_local_midnight(spec.study_start_local, spec.timezone)
    end_local = _legacy_local_midnight(spec.study_end_local, spec.timezone)
    primary = _core_download_noaa_weather(start_local, end_local, config)
    primary = primary.copy()
    primary['weather_source'] = spec.noaa_primary_name
    if not spec.noaa_backup_station:
        return primary
    backup_config = replace(config,
        noaa_station=spec.noaa_backup_station,
        noaa_station_name=spec.noaa_backup_name or spec.noaa_backup_station)
    backup = _core_download_noaa_weather(start_local, end_local, backup_config)
    weather_columns = ['temperature_c', 'dewpoint_c', 'relative_humidity_pct', 'wind_speed_ms', 'precipitation_report_mm']
    left = primary[['hour_utc', *weather_columns]].rename(columns={column: f'{column}_primary' for column in weather_columns})
    right = backup[['hour_utc', *weather_columns]].rename(columns={column: f'{column}_backup' for column in weather_columns})
    combined = left.merge(right, on='hour_utc', how='outer')
    for column in weather_columns:
        combined[column] = combined[f'{column}_primary'].combine_first(combined[f'{column}_backup'])
    combined['temperature_f'] = combined['temperature_c'] * 9 / 5 + 32
    combined['dewpoint_f'] = combined['dewpoint_c'] * 9 / 5 + 32
    primary_missing = combined['temperature_c_primary'].isna()
    backup_present = combined['temperature_c_backup'].notna()
    combined['weather_source'] = spec.noaa_primary_name
    combined.loc[primary_missing & backup_present, 'weather_source'] = spec.noaa_backup_name or spec.noaa_backup_station
    combined.loc[combined['temperature_c'].isna(), 'weather_source'] = 'missing'
    combined['hour_local'] = combined['hour_utc'].dt.tz_convert(spec.timezone)
    combined['noaa_station'] = np.where(primary_missing & backup_present, spec.noaa_backup_station, spec.noaa_primary_station)
    combined['noaa_station_name'] = combined['weather_source']
    return combined.sort_values('hour_utc').reset_index(drop=True)

def _legacy_download_rockdale_prices(spec: _legacy_SiteSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import gridstatus
        from gridstatus import Markets, utils
        from gridstatus.ercot import HISTORICAL_RTM_LOAD_ZONE_AND_HUB_PRICES_RTID
    except ModuleNotFoundError as error:
        raise RuntimeError('gridstatus is missing from Spyder\'s Python environment. Run:\n\n    import sys\n    !"{sys.executable}" -m pip install --upgrade gridstatus openpyxl') from error
    installed = importlib.metadata.version('gridstatus')
    if installed != '0.36.0':
        print('NOTE: inherited ERCOT adapter was built for gridstatus 0.36.0; installed:', installed,
              '. No automatic version replacement is performed.')
    iso = gridstatus.Ercot()
    start_local = _legacy_local_midnight(spec.study_start_local, spec.timezone)
    end_local = _legacy_local_midnight(spec.study_end_local, spec.timezone)
    locations = (spec.benchmark_label, *spec.fixed_candidate_labels)
    frames: list[pd.DataFrame] = []
    print('\nERCOT PUBLIC ROCKDALE DOWNLOAD')
    print('--------------------------------')
    print('Price family: real-time 15-minute SPP, aggregated to hourly means')
    print(f"Locations: {', '.join(locations)}")
    print('Load-zone product: ordinary LZ_SOUTH (LZ), not LZ_SOUTH_EW (LZEW)')
    print('Source archives are processed in memory; nothing is exported.')
    final_delivery_year = (end_local - pd.Timedelta(nanoseconds=1)).year
    for year in range(start_local.year, final_delivery_year + 1):
        try:
            document = iso._get_document(report_type_id=HISTORICAL_RTM_LOAD_ZONE_AND_HUB_PRICES_RTID,
                constructed_name_contains=f'{year}.zip',
                verbose=False)
            workbook = utils.get_zip_file(document.url, verbose=False)
            sheets = pd.read_excel(workbook, sheet_name=None)
            raw_annual = pd.concat(sheets.values())
            raw_annual = raw_annual.dropna(subset=['Delivery Hour', 'Delivery Interval'], how='all')
            raw_annual['Delivery Interval'] = raw_annual['Delivery Interval'].astype('Int64')
            annual = iso.parse_doc(raw_annual, verbose=False)
            annual = annual.rename(columns={'Settlement Point Name': 'Location', 'Settlement Point Price': 'SPP'})
            type_column = _legacy_first_column(_legacy_snake_columns(annual), ('settlement_point_type', 'settlementpointtype'))
            original_type_column = next((column for column in annual.columns if _legacy_snake_name(column) == type_column))
            annual['Location'] = annual['Location'].astype('string')
            is_energy_weighted = annual[original_type_column].astype('string').str.upper().eq('LZEW')
            annual.loc[is_energy_weighted, 'Location'] = annual.loc[is_energy_weighted, 'Location'] + '_EW'
            annual['Market'] = Markets.REAL_TIME_15_MIN.value
            data = _legacy_snake_columns(annual)
            location_column = _legacy_first_column(data, ('location', 'settlement_point'))
            selected = data.loc[data[location_column].astype('string').isin(locations)].copy()
            location_frames: list[pd.DataFrame] = []
            for location in locations:
                subset = selected.loc[selected[location_column].astype('string').eq(location)]
                if not subset.empty:
                    location_frames.append(_legacy_normalize_price_rows(subset, location, source_id=np.nan))
            normalized = pd.concat(location_frames, ignore_index=True) if location_frames else pd.DataFrame()
            frames.append(normalized)
            _legacy_record_status(spec.key, 'ERCOT public', str(year), 'ok', len(normalized))
        except Exception as error:
            _legacy_record_status(spec.key, 'ERCOT public', str(year), 'failed', 0, repr(error))
    if not frames or all((frame.empty for frame in frames)):
        raise RuntimeError('No ERCOT Rockdale price rows were obtained.')
    lmp = pd.concat(frames, ignore_index=True)
    start_utc = start_local.tz_convert('UTC')
    end_utc = end_local.tz_convert('UTC')
    lmp = lmp.loc[lmp['hour_utc'].ge(start_utc) & lmp['hour_utc'].lt(end_utc)]
    mapping = pd.DataFrame([{'analysis_label': spec.benchmark_label,
                'source_location': spec.benchmark_label,
                'source_id': np.nan,
                'query_filter_column': 'Location',
                'analysis_role': 'regional trading-hub benchmark'},
            {'analysis_label': 'LZ_SOUTH',
                'source_location': 'LZ_SOUTH',
                'source_id': np.nan,
                'query_filter_column': 'Location',
                'analysis_role': 'Rockdale load-zone proxy'}])
    return (lmp.reset_index(drop=True), mapping)

def _legacy_identify_catalog_columns(catalog: pd.DataFrame) -> dict[str, str | None]:
    return {'name': _legacy_first_column(catalog,
            ('location',
                'pnode_name',
                'pricing_node_name',
                'name'),
            contains=('pnode_name',
                'node_name')),
        'id': _legacy_first_column(catalog,
            ('location_id',
                'pnode_id',
                'pricing_node_id',
                'id'),
            contains=('pnode_id',
                'node_id'),
            required=False),
        'type': _legacy_first_column(catalog,
            ('location_type',
                'pnode_type',
                'pricing_node_type',
                'type'),
            contains=('node_type',
                ),
            required=False),
        'subtype': _legacy_first_column(catalog,
            ('pnode_subtype',
                'pricing_node_subtype',
                'subtype'),
            contains=('subtype',
                ),
            required=False),
        'zone': _legacy_first_column(catalog,
            ('zone',
                'zone_name'),
            contains=('zone',
                ),
            required=False),
        'effective': _legacy_first_column(catalog,
            ('effective_date',
                'effective_date_ept',
                'start_date'),
            contains=('effective_date',
                ),
            required=False),
        'termination': _legacy_first_column(catalog,
            ('termination_date',
                'terminate_date',
                'end_date'),
            contains=('termination_date',
                'terminate_date'),
            required=False)}

def _legacy_discover_pjm_candidates(client, spec: _legacy_SiteSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    print('\nPJM PRICING-NODE DISCOVERY')
    print('--------------------------')
    raw = _legacy_hosted_call(client, 'pjm_pricing_nodes', limit=50000)
    catalog = _legacy_snake_columns(raw)
    columns = _legacy_identify_catalog_columns(catalog)
    name_column = str(columns['name'])
    names = catalog[name_column].astype('string').str.upper()
    pattern = '|'.join((re.escape(term) for term in _legacy_PJM_SEARCH_TERMS))
    candidates = catalog.loc[names.str.contains(pattern, na=False)].copy()
    if candidates.empty:
        _legacy_DISCOVERY_OUTPUTS['pjm_candidate_catalog_df'] = catalog
        raise RuntimeError('The PJM metadata query succeeded, but no Susquehanna/Talen/Berwick/Salem-labelled pnodes were found. Inspect pjm_candidate_catalog_df before changing the prespecified terms.')
    candidates['source_location'] = candidates[name_column].astype('string')
    candidates['source_id'] = candidates[str(columns['id'])] if columns['id'] else np.nan
    type_text = candidates[str(columns['type'])].astype('string').str.upper() if columns['type'] else pd.Series('',
        index=candidates.index,
        dtype='string')
    subtype_text = candidates[str(columns['subtype'])].astype('string').str.upper() if columns['subtype'] else pd.Series('',
        index=candidates.index,
        dtype='string')
    zone_text = candidates[str(columns['zone'])].astype('string').str.upper() if columns['zone'] else pd.Series('',
        index=candidates.index,
        dtype='string')
    excluded = type_text.str.contains('ZONE|HUB|AGGREGATE|INTERFACE', na=False)
    physical = candidates.loc[~excluded].copy()
    if physical.empty:
        physical = candidates.copy()
    name_upper = physical['source_location'].str.upper()
    physical['metadata_name_rank'] = len(_legacy_PJM_SEARCH_TERMS)
    for rank, term in enumerate(_legacy_PJM_SEARCH_TERMS):
        match = name_upper.str.contains(re.escape(term), na=False)
        physical.loc[match, 'metadata_name_rank'] = np.minimum(physical.loc[match, 'metadata_name_rank'], rank)
    physical_type = type_text.reindex(physical.index).fillna('') + ' ' + subtype_text.reindex(physical.index).fillna('')
    physical['metadata_type_rank'] = np.select([physical_type.str.contains('GEN',
                na=False),
            physical_type.str.contains('BUS|LOAD',
                na=False)],
        [0,
            1],
        default=2)
    physical['metadata_zone_rank'] = np.where(zone_text.reindex(physical.index).str.contains('PPL', na=False), 0, 1)
    study_start = pd.Timestamp(spec.study_start_local)
    study_end = pd.Timestamp(spec.study_end_local)
    if columns['effective']:
        effective = pd.to_datetime(physical[str(columns['effective'])], errors='coerce', utc=True).dt.tz_localize(None)
    else:
        effective = pd.Series(pd.NaT, index=physical.index)
    if columns['termination']:
        termination = pd.to_datetime(physical[str(columns['termination'])], errors='coerce', utc=True).dt.tz_localize(None)
    else:
        termination = pd.Series(pd.NaT, index=physical.index)
    spans_window = (effective.isna() | effective.le(study_start)) & (termination.isna() | termination.ge(study_end))
    physical['metadata_history_rank'] = np.where(spans_window, 0, 1)
    physical = physical.sort_values(['metadata_zone_rank',
            'metadata_name_rank',
            'metadata_history_rank',
            'metadata_type_rank',
            'source_location']).drop_duplicates(['source_location',
            'source_id'],
        keep='first')
    selected = physical.head(_legacy_PJM_MAX_LOCAL_CANDIDATES).copy()
    selected['analysis_label'] = [f'SUSQUEHANNA_PNODE_{number}' for number in range(1, len(selected) + 1)]
    selected['analysis_role'] = 'Susquehanna-area pnode candidate'
    selected['selection_priority'] = np.arange(len(selected), dtype=int)
    benchmark_rows = catalog.loc[names.str.fullmatch('PPL(?:_ZONE)?', na=False)].copy()
    if columns['type'] and (not benchmark_rows.empty):
        benchmark_types = benchmark_rows[str(columns['type'])].astype('string').str.upper()
        zone_rows = benchmark_rows.loc[benchmark_types.str.contains('ZONE', na=False)]
        if not zone_rows.empty:
            benchmark_rows = zone_rows
    if benchmark_rows.empty:
        benchmark = pd.DataFrame([{'analysis_label': spec.benchmark_label,
                    'source_location': spec.benchmark_label,
                    'source_id': np.nan,
                    'analysis_role': 'PPL zone benchmark',
                    'selection_priority': -1}])
    else:
        row = benchmark_rows.iloc[0]
        benchmark = pd.DataFrame([{'analysis_label': spec.benchmark_label,
                    'source_location': str(row[name_column]),
                    'source_id': row[str(columns['id'])] if columns['id'] else np.nan,
                    'analysis_role': 'PPL zone benchmark',
                    'selection_priority': -1}])
    keep_columns = ['analysis_label',
        'source_location',
        'source_id',
        'analysis_role',
        'selection_priority',
        'metadata_zone_rank',
        'metadata_name_rank',
        'metadata_history_rank',
        'metadata_type_rank']
    selected_view = selected[[column for column in keep_columns if column in selected.columns]].reset_index(drop=True)
    catalog_output = candidates.copy().reset_index(drop=True)
    catalog_output['selected_for_probe'] = catalog_output['source_location'].isin(selected_view['source_location'])
    _legacy_DISCOVERY_OUTPUTS['pjm_candidate_catalog_df'] = catalog_output
    print('Metadata-ranked local candidates:')
    print(selected_view[['analysis_label', 'source_location', 'source_id']].to_string(index=False))
    return (benchmark, selected_view)

def _legacy_probe_hosted_identity(client,
    dataset: str,
    row: pd.Series,
    probe_start_utc: pd.Timestamp) -> tuple[str,
    object,
    pd.DataFrame]:
    source_name = str(row['source_location'])
    source_id = row.get('source_id', np.nan)
    attempts: list[tuple[str, object]] = []
    if pd.notna(source_id):
        try:
            numeric_id: object = int(float(source_id))
        except (TypeError, ValueError, OverflowError):
            numeric_id = source_id
        attempts.extend([('location_id', numeric_id), ('pnode_id', numeric_id), ('pricing_node_id', numeric_id)])
    attempts.extend([('location', source_name), ('pnode_name', source_name), ('location_name', source_name)])
    errors: list[str] = []
    for filter_column, filter_value in attempts:
        try:
            frame = _legacy_hosted_call(client,
                dataset,
                start=probe_start_utc,
                end=probe_start_utc + pd.Timedelta(days=1),
                filter_column=filter_column,
                filter_value=filter_value,
                filter_operator='=',
                limit=48,
                max_attempts=1)
            if not frame.empty:
                checked = _legacy_snake_columns(frame)
                if filter_column not in checked:
                    raise ValueError('Price probe lacks its requested identity column.')
                actual = checked[filter_column].dropna().astype(str).str.replace(r'\.0$', '', regex=True)
                expected = str(filter_value).removesuffix('.0')
                if actual.empty or not actual.eq(expected).all():
                    raise ValueError('Price probe did not respect the exact requested identity.')
                return (filter_column, filter_value, frame)
        except Exception as error:
            errors.append(f'{filter_column}: {type(error).__name__}')
        time.sleep(_legacy_HOSTED_CALL_PAUSE_SECONDS)
    raise RuntimeError(f"No hosted LMP query identity worked for {source_name!r}. Tried: {', '.join(errors) or attempts}")


# %% Common hourly data checks and daily statistical analysis
# =============================================================================

def utc_series(values, name='time') -> pd.Series:
    """Accept explicit UTC/offsets, reject naive timestamps and missing timestamps."""
    s = pd.Series(values)
    if s.isna().any():
        raise ValueError(f'{name}: missing timestamps are not accepted.')
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        return s.dt.tz_convert('UTC')
    if not all(getattr(pd.Timestamp(v), 'tzinfo', None) is not None for v in s):
        raise ValueError(f'{name}: timezone-naive times are not accepted; provide explicit UTC/offsets.')
    # pandas 2+ needs format=mixed when strings span different offsets or layouts.
    return pd.to_datetime(s, utc=True, errors='raise', format='mixed')

def aggregate_intervals(raw: pd.DataFrame,
    label: str,
    interval_minutes: int,
    time_col='interval_start_utc',
    price_col='lmp') -> pd.DataFrame:
    """Only complete, non-conflicting equal-duration hourly interval sets survive.

    Identical revisions are de-duplicated. Conflicting same-timestamp prices raise,
    requiring an explicit revision rule rather than silently averaging revisions.
    """
    if interval_minutes not in (5, 15, 60):
        raise ValueError('Only explicitly specified 5-, 15-, or 60-minute products are supported.')
    d = pd.DataFrame({'interval_start_utc': utc_series(raw[time_col]).array,
            'lmp': pd.to_numeric(raw[price_col],
                errors='coerce').replace([np.inf,
                -np.inf],
                np.nan).array})
    if d.groupby('interval_start_utc')['lmp'].nunique().gt(1).any():
        raise ValueError(f'{label}: conflicting duplicate prices; resolve revisions before aggregation.')
    d = d.drop_duplicates('interval_start_utc').dropna(subset=['lmp'])
    t = d['interval_start_utc']
    valid_grid = t.dt.minute.mod(interval_minutes).eq(0) & t.dt.second.eq(0) & t.dt.microsecond.eq(0) & t.dt.nanosecond.eq(0)
    if not valid_grid.all():
        raise ValueError(f'{label}: timestamps do not match the declared {interval_minutes}-minute grid.')
    d['hour_utc'] = t.dt.floor('h')
    out = d.groupby('hour_utc', as_index=False).agg(lmp=('lmp', 'mean'), interval_count=('lmp', 'size'))
    out['expected_intervals'] = 60 // interval_minutes
    out['complete_hour'] = out.interval_count.eq(out.expected_intervals)
    out.loc[~out.complete_hour, 'lmp'] = np.nan
    out['location'] = label
    return out

def alias_table(prices: pd.DataFrame, nodes: list[str]) -> pd.DataFrame:
    wide = prices.pivot(index='hour_utc', columns='location', values='lmp')
    rows = []
    for a, b in itertools.combinations([n for n in nodes if n in wide], 2):
        pair = wide[[a, b]].dropna()
        equal_masks = wide[a].notna().equals(wide[b].notna())
        exact = bool(len(pair) > 0 and equal_masks and np.array_equal(pair[a], pair[b]))
        rows.append(dict(node_a=a,
                node_b=b,
                common_hours=len(pair),
                exact_alias=exact,
                max_abs_difference=float((pair[a] - pair[b]).abs().max()) if len(pair) else np.nan))
    return pd.DataFrame(rows)

def build_panel(prices: pd.DataFrame,
    weather: pd.DataFrame,
    gas: pd.DataFrame,
    site: Site,
    node: str) -> tuple[pd.DataFrame,
    pd.DataFrame]:
    p = prices.copy()
    p['hour_utc'] = utc_series(p.hour_utc).array
    if p.duplicated(['hour_utc', 'location']).any():
        raise ValueError('Hourly prices contain duplicate location-times.')
    wide = p.pivot(index='hour_utc', columns='location', values='lmp')
    if node not in wide or site.benchmark not in wide:
        raise ValueError(f'Missing focal/benchmark series: {node}, {site.benchmark}')
    start, end, event = (site.timestamp(k).tz_convert('UTC') for k in ('start', 'end', 'event'))
    hours = pd.date_range(start, end, freq='h', inclusive='left')
    out = wide[[node, site.benchmark]].reindex(hours).rename(columns={node: 'local_price', site.benchmark: 'benchmark_price'})
    out.index.name = 'hour_utc'
    out = out.reset_index()
    out['basis'] = out.local_price - out.benchmark_price
    out['hour_local'] = out.hour_utc.dt.tz_convert(site.timezone)
    out['date_local'] = out.hour_local.dt.tz_localize(None).dt.normalize()
    out['hour'] = out.hour_local.dt.hour
    out['dow'] = out.hour_local.dt.dayofweek
    out['month'] = out.hour_local.dt.month
    out['post'] = (out.hour_utc >= event).astype(int)
    out['trend_years'] = (out.hour_utc - event).dt.total_seconds() / (86400 * 365.25)
    out['post_trend'] = out.post * out.trend_years
    if weather.empty or not {'hour_utc', 'temperature_c'}.issubset(weather):
        raise ValueError('Temperature observations are required; refusing to silently drop weather controls.')
    w = weather[['hour_utc', 'temperature_c']].copy()
    w['hour_utc'] = utc_series(w.hour_utc).array
    w = w.groupby('hour_utc', as_index=False).temperature_c.mean()
    out = out.merge(w, on='hour_utc', how='left', validate='one_to_one')
    if gas.empty or not {'date_local', 'henry_hub_usd_per_mmbtu'}.issubset(gas):
        raise ValueError('Henry Hub daily observations required; no zero-fill or silent omission.')
    g = gas[['date_local', 'henry_hub_usd_per_mmbtu']].copy()
    g['date_local'] = pd.to_datetime(g.date_local).dt.normalize()
    g = g.drop_duplicates('date_local').set_index('date_local').sort_index()
    dateindex = pd.date_range(min(g.index.min(), out.date_local.min()), out.date_local.max(), freq='D')
    g = g.reindex(dateindex).ffill(limit=7).rename_axis('date_local').reset_index()
    out = out.merge(g, on='date_local', how='left', validate='many_to_one')
    out['gas'] = out.henry_hub_usd_per_mmbtu
    out['temp2'] = out.temperature_c ** 2
    out['site_key'], out['node'], out['ai_tier'] = (site.key, node, site.ai_tier)
    rows = []
    for post, period in [(0, 'pre'), (1, 'post')]:
        z = out[out.post.eq(post)]
        n = len(z)
        rows.append(dict(site_key=site.key,
                node=node,
                period=period,
                expected_hours=n,
                paired_price_hours=int(z.basis.notna().sum()),
                paired_coverage=z.basis.notna().mean(),
                weather_coverage=z.temperature_c.notna().mean(),
                gas_coverage=z.gas.notna().mean(),
                complete_controls_coverage=z[['basis',
                    'temperature_c',
                    'gas']].notna().all(axis=1).mean()))
    return (out, pd.DataFrame(rows))

def daily_panel(hourly: pd.DataFrame) -> pd.DataFrame:
    d = hourly.copy()
    valid = d[['basis', 'temperature_c', 'gas']].notna().all(axis=1)
    counts = d.groupby('date_local').size().rename('expected_hours')
    for c in ['basis', 'temperature_c', 'temp2', 'gas', 'local_price', 'benchmark_price']:
        d.loc[~valid, c] = np.nan
    daily = d.groupby('date_local').agg(basis=('basis',
            'mean'),
        temperature_c=('temperature_c',
            'mean'),
        temp2=('temp2',
            'mean'),
        gas=('gas',
            'mean'),
        local_price=('local_price',
            'mean'),
        benchmark_price=('benchmark_price',
            'mean'),
        valid_hours=('basis',
            'count'),
        post=('post',
            'first'),
        trend_years=('trend_years',
            'mean'),
        post_trend=('post_trend',
            'mean'))
    daily = daily.join(counts)
    daily['daily_coverage'] = daily.valid_hours / daily.expected_hours
    daily['usable_day'] = daily.daily_coverage.ge(MIN_DAILY_COVERAGE)
    daily.loc[~daily.usable_day, ['basis', 'temperature_c', 'temp2', 'gas', 'local_price', 'benchmark_price']] = np.nan
    daily['month'] = daily.index.month
    daily['dow'] = daily.index.dayofweek
    return daily.reset_index()

def fit_daily_hac(formula: str, data: pd.DataFrame, maxlags=HAC_DAYS):
    """OLS with Bartlett HAC on calendar-day distances, not compressed row distances.
    Large-sample normal CIs; covariance conditions on regressors/first-stage residuals.
    """
    y, x = patsy.dmatrices(formula, data, return_type='dataframe', NA_action='drop')
    if len(x) < max(60, 3 * x.shape[1]):
        raise ValueError('Too few complete days for this model.')
    if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError('Rank-deficient design; inspect window length and constant controls.')
    fit = sm.OLS(y.iloc[:, 0], x).fit()
    score = x.to_numpy() * fit.resid.to_numpy()[:, None]
    days = pd.to_datetime(data.loc[x.index, 'date_local'])
    if days.duplicated().any():
        raise ValueError('HAC input must have one observation per local calendar day.')
    positions = (days - days.min()).dt.days.to_numpy()
    full = np.zeros((int(positions.max()) + 1, score.shape[1]))
    full[positions] = score
    meat = full.T @ full
    for lag in range(1, min(maxlags, len(full) - 1) + 1):
        cross = full[lag:].T @ full[:-lag]
        meat += (1 - lag / (maxlags + 1)) * (cross + cross.T)
    bread = np.linalg.inv(x.to_numpy().T @ x.to_numpy())
    cov = bread @ meat @ bread
    cov *= len(x) / (len(x) - x.shape[1])
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    values = fit.params.to_numpy()
    z = np.divide(values, se, out=np.full_like(values, np.nan), where=se > 0)
    table = pd.DataFrame(dict(term=x.columns,
            estimate=values,
            std_error=se,
            ci_low=values - 1.95996398454 * se,
            ci_high=values + 1.95996398454 * se,
            p_value=2 * stats.norm.sf(np.abs(z)),
            n_days=len(x),
            hac_calendar_days=maxlags))
    # .summary() on the saved fitted object now uses the SAME calendar-HAC
    # covariance as coefficients_df, rather than ordinary OLS standard errors.
    fit._results.cov_params_default = cov
    fit._results.cov_type = 'HAC-calendar'
    fit._results.cov_kwds = {'description': f'Bartlett HAC on actual calendar-day distances; {maxlags} lags.'}
    fit._results.use_t = False
    fit._results._cache.clear()
    return (fit, table, cov)

MEAN_RHS = 'post + trend_years + post_trend + C(month) + C(dow) + temperature_c + temp2 + gas'

def block_ratio_ci(daily: pd.DataFrame, field: str, draws=BOOTSTRAP_DRAWS, block=BOOTSTRAP_BLOCK_DAYS, seed=20260921) -> dict:
    """Moving-block CI for post/pre mean residual moment, conditional on first-stage fit.
    Sampling is on a complete daily grid within each regime, including missing days.
    This is descriptive, not a treatment-effect CI, and is not a null-centered test.
    """
    arrays = []
    for post in (0, 1):
        z = daily.loc[daily.post.eq(post), ['date_local', field]].set_index('date_local').sort_index()
        z = z.reindex(pd.date_range(z.index.min(), z.index.max(), freq='D'))[field].to_numpy(float)
        arrays.append(z)
    a, b = arrays
    pre, post = (np.nanmean(a), np.nanmean(b))
    row = dict(outcome=field,
        pre_level=pre,
        post_level=post,
        level_difference=post - pre,
        ratio=np.nan,
        ratio_ci_low=np.nan,
        ratio_ci_high=np.nan,
        draws=draws,
        block_days=block,
        near_zero_denominator=bool(pre <= 1e-08),
        inference='descriptive block CI; conditional on fitted hourly mean; no causal interpretation')
    if pre <= 1e-08 or any((np.isfinite(z).sum() < 2 * block for z in arrays)):
        return row
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(draws):
        means = []
        for z in arrays:
            starts = rng.integers(0, len(z) - block + 1, math.ceil(len(z) / block))
            sample = np.concatenate([z[i:i + block] for i in starts])[:len(z)]
            means.append(np.nanmean(sample))
        if means[0] > 1e-08 and np.isfinite(means).all():
            ratios.append(means[1] / means[0])
    row['ratio'] = post / pre
    if len(ratios) > draws * 0.9:
        row['ratio_ci_low'], row['ratio_ci_high'] = np.quantile(ratios, [0.025, 0.975])
    return row

def event_study(daily: pd.DataFrame, event: str) -> pd.DataFrame:
    """Descriptive quarterly event bins vs final pre-event quarter, not a DiD ATT."""
    d = daily.copy()
    t = pd.Timestamp(event)
    months = (d.date_local.dt.year - t.year) * 12 + d.date_local.dt.month - t.month
    d['event_bin'] = np.floor_divide(months, 3).clip(-8, 7).astype(int)
    d['sin_year'] = np.sin(2 * np.pi * d.date_local.dt.dayofyear / 365.25)
    d['cos_year'] = np.cos(2 * np.pi * d.date_local.dt.dayofyear / 365.25)
    if -1 not in set(d.loc[d.basis.notna(), 'event_bin']):
        return pd.DataFrame()
    try:
        _, tab, _ = fit_daily_hac('basis ~ C(event_bin, Treatment(reference=-1)) + sin_year + cos_year + C(dow) + temperature_c + temp2 + gas',
            d)
        tab = tab[tab.term.str.contains('event_bin', regex=False)].copy()
        tab['estimand'] = 'descriptive event-bin difference; no untreated donor control'
        return tab
    except ValueError as error:
        return pd.DataFrame([dict(estimand='event study not estimated', error=str(error))])

def node_analysis(hourly: pd.DataFrame, site: Site, bootstrap_draws=BOOTSTRAP_DRAWS) -> dict:
    daily = daily_panel(hourly)
    usable = daily.dropna(subset=['basis', 'temperature_c', 'gas'])
    if any((usable.post.eq(i).sum() < MIN_DAYS_PER_SIDE for i in (0, 1))):
        raise ValueError(f'Need at least {MIN_DAYS_PER_SIDE} complete days on each side.')
    results = []
    models = {}
    meanfit, tab, mean_cov = fit_daily_hac('basis ~ ' + MEAN_RHS, daily)
    tab['outcome'] = 'mean_basis'
    results.append(tab)
    models['mean_basis'] = meanfit
    h = hourly.copy()
    formula = 'basis ~ post + trend_years + post_trend + C(hour) + C(dow) + C(month) + temperature_c + temp2 + gas'
    yh, xh = patsy.dmatrices(formula, h, return_type='dataframe', NA_action='drop')
    if np.linalg.matrix_rank(xh.to_numpy()) < xh.shape[1]:
        raise ValueError('Hourly conditional-mean model is rank deficient.')
    hourlyfit = sm.OLS(yh.iloc[:, 0], xh).fit()
    h['residual'] = np.nan
    h.loc[xh.index, 'residual'] = hourlyfit.resid
    h['residual_m2'] = h.residual ** 2
    h['positive_semivariance'] = h.residual.clip(lower=0) ** 2
    h['negative_semivariance'] = h.residual.clip(upper=0) ** 2
    pre = h.loc[h.post.eq(0), 'basis'].dropna()
    lo, hi = pre.quantile([0.01, 0.99])
    valid = h.basis.notna()
    h['lower_tail'] = np.where(valid, (h.basis < lo).astype(float), np.nan)
    h['upper_tail'] = np.where(valid, (h.basis > hi).astype(float), np.nan)
    momentcols = ['residual_m2', 'positive_semivariance', 'negative_semivariance', 'lower_tail', 'upper_tail']
    for field in momentcols:
        h.loc[h.residual.isna(), field] = np.nan
    m = h.groupby('date_local')[momentcols].mean().reset_index()
    daily = daily.merge(m, on='date_local', how='left', validate='one_to_one')
    daily.loc[~daily.usable_day, momentcols] = np.nan
    eps = 1e-08
    for field in momentcols:
        if field in ('lower_tail', 'upper_tail'):
            dependent = field
            units = 'probability (multiply by 100 for percentage points)'
        else:
            dependent = 'log_' + field
            daily[dependent] = np.log(daily[field] + eps)
            units = 'log moment; exp(coef)-1 is proportional change in conditional geometric moment'
        try:
            fit, t, _ = fit_daily_hac(dependent + ' ~ ' + MEAN_RHS, daily)
            t['outcome'], t['units'] = (field, units)
            results.append(t)
            models[field] = fit
        except ValueError as error:
            results.append(pd.DataFrame([dict(outcome=field, term='not_estimated', error=str(error))]))
    coef = pd.concat(results, ignore_index=True)
    coef['p_fdr_bh_within_node'] = np.nan
    mask = coef.term.eq('post') & coef.p_value.notna()
    if mask.any():
        coef.loc[mask, 'p_fdr_bh_within_node'] = multipletests(coef.loc[mask, 'p_value'], method='fdr_bh')[1]
    contrasts = []
    for months in (3, 6, 12, 24, 36):
        if hourly.hour_utc.max() + pd.Timedelta(hours=1) < site.timestamp('event').tz_convert('UTC') + pd.DateOffset(months=months):
            continue
        beta = meanfit.params
        cov = mean_cov
        v = np.zeros(len(beta))
        v[beta.index.get_loc('post')] = 1
        v[beta.index.get_loc('post_trend')] = months / 12
        est = float(v @ beta)
        se = float(np.sqrt(v @ cov @ v))
        contrasts.append(dict(horizon_months=months,
                mean_basis_change=est,
                ci_low=est - 1.95996 * se,
                ci_high=est + 1.95996 * se,
                estimand='fitted ITS level difference at horizon; not average effect over horizon'))
    ratios = pd.DataFrame([block_ratio_ci(daily, c, draws=bootstrap_draws) for c in momentcols[:3]])
    desc = []
    for post in (0, 1):
        z = h.loc[h.post.eq(post), 'basis'].dropna()
        desc.append(dict(period='post' if post else 'pre',
                n_hours=len(z),
                mean=z.mean(),
                std=z.std(),
                q01=z.quantile(0.01),
                q05=z.quantile(0.05),
                median=z.median(),
                q95=z.quantile(0.95),
                q99=z.quantile(0.99),
                min=z.min(),
                max=z.max(),
                lower_fixed_threshold=lo,
                upper_fixed_threshold=hi))
    sensitivity = []
    for years in (1, 2, 3):
        e = pd.Timestamp(site.event)
        left, right = (e - pd.DateOffset(years=years), e + pd.DateOffset(years=years))
        if daily.date_local.min() > left or daily.date_local.max() + pd.Timedelta(days=1) < right:
            continue
        z = daily[daily.date_local.between(left, right, inclusive='left')]
        if all((z.loc[z.post.eq(i), 'basis'].notna().sum() >= MIN_DAYS_PER_SIDE for i in (0, 1))):
            try:
                _, t, _ = fit_daily_hac('basis ~ ' + MEAN_RHS, z)
                t = t[t.term.isin(['post', 'post_trend'])].copy()
                t['check'] = f'symmetric_{years}y'
                sensitivity.append(t)
            except ValueError:
                pass
    for newdate in site.alternatives:
        z = daily.copy()
        e = pd.Timestamp(newdate)
        z['post'] = (z.date_local >= e).astype(int)
        z['trend_years'] = (z.date_local - e).dt.days / 365.25
        z['post_trend'] = z.post * z.trend_years
        try:
            _, t, _ = fit_daily_hac('basis ~ ' + MEAN_RHS, z)
            t = t[t.term.isin(['post', 'post_trend'])].copy()
            t['check'] = 'alternative_nominal_date_' + newdate
            sensitivity.append(t)
        except ValueError:
            pass
    placebo = []
    z = daily[daily.date_local < pd.Timestamp(site.event)].copy()
    e = pd.Timestamp(site.event) - pd.DateOffset(years=1)
    z['post'] = (z.date_local >= e).astype(int)
    z['trend_years'] = (z.date_local - e).dt.days / 365.25
    z['post_trend'] = z.post * z.trend_years
    if all((z.loc[z.post.eq(i), 'basis'].notna().sum() >= MIN_DAYS_PER_SIDE for i in (0, 1))):
        try:
            _, t, _ = fit_daily_hac('basis ~ ' + MEAN_RHS, z)
            t = t[t.term.isin(['post', 'post_trend'])].copy()
            t['placebo_date'] = str(e.date())
            placebo.append(t)
        except ValueError:
            pass
    winsor = daily.copy()
    q = daily.loc[daily.post.eq(0), 'basis'].quantile([0.005, 0.995])
    winsor['basis'] = winsor.basis.clip(q.iloc[0], q.iloc[1])
    try:
        _, t, _ = fit_daily_hac('basis ~ ' + MEAN_RHS, winsor)
        t = t[t.term.isin(['post', 'post_trend'])].copy()
        t['check'] = 'pre_threshold_winsor_0.5pct'
        sensitivity.append(t)
    except ValueError:
        pass
    return dict(hourly_df=h,
        daily_df=daily,
        coefficients_df=coef,
        horizon_effects_df=pd.DataFrame(contrasts),
        variance_ratios_df=ratios,
        descriptive_df=pd.DataFrame(desc),
        event_study_df=event_study(daily,
            site.event),
        sensitivity_df=pd.concat(sensitivity,
            ignore_index=True) if sensitivity else pd.DataFrame(),
        placebo_df=pd.concat(placebo,
            ignore_index=True) if placebo else pd.DataFrame(),
        fitted_models=models,
        hourly_conditional_mean_model=hourlyfit)

def analyze_site(prices, weather, gas, site: Site, bootstrap_draws=BOOTSTRAP_DRAWS):
    nodes = [c for c in prices.location.unique() if c != site.benchmark]
    ordered = [n for n in site.nodes if n in nodes] + [n for n in nodes if n not in site.nodes]
    aliases = alias_table(prices, ordered)
    excluded = set(aliases.loc[aliases.exact_alias, 'node_b']) if not aliases.empty else set()
    outputs = {}
    coverage = []
    errors = []
    inspection_panels = []
    for node in ordered:
        try:
            hourly, cov = build_panel(prices, weather, gas, site, node)
            coverage.append(cov)
            inspection_panels.append(hourly)
            if node in excluded:
                errors.append(dict(node=node, status='excluded_exact_alias', message='Not an independent robustness node'))
                continue
            if cov.complete_controls_coverage.min() < MIN_HOURLY_COVERAGE:
                errors.append(dict(node=node,
                        status='coverage_failed',
                        message='Pre/post complete-control coverage below threshold'))
                continue
            outputs[node] = node_analysis(hourly, site, bootstrap_draws)
        except Exception as error:
            errors.append(dict(node=node, status='analysis_failed', message=_redact_message(error)))
    combined = {}
    keys = ['hourly_df',
        'daily_df',
        'coefficients_df',
        'horizon_effects_df',
        'variance_ratios_df',
        'descriptive_df',
        'event_study_df',
        'sensitivity_df',
        'placebo_df']
    for key in keys:
        frames = []
        for node, out in outputs.items():
            f = out[key].copy()
            f['node'] = node
            f['site_key'] = site.key
            f['ai_tier'] = site.ai_tier
            f['evidence_class'] = 'mining/legacy proxy diagnostic; not AI evidence'
            frames.append(f)
        combined[key] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined['inspection_hourly_df'] = pd.concat(inspection_panels, ignore_index=True) if inspection_panels else pd.DataFrame()
    combined.update(node_outputs=outputs,
        aliases_df=aliases,
        coverage_df=pd.concat(coverage,
            ignore_index=True) if coverage else pd.DataFrame(),
        analysis_errors_df=pd.DataFrame(errors))
    return combined


def _legacy_normalize_price_rows(raw, analysis_label, source_id=np.nan):
    frame = normalize_hosted(raw, analysis_label, 15)
    frame["ptid"] = source_id
    for field in ("energy", "loss", "congestion"):
        frame[field] = np.nan
    return frame


def _legacy_hosted_call(client, dataset, **kwargs):
    kwargs.pop("max_attempts", None)
    kwargs.setdefault("limit", 10_000)
    return client.get_dataset(dataset, **kwargs)


# %% Cacheable retrieval, hosted row budget, and coverage checks
# =============================================================================

CACHE_VERSION = 'v2_hourly_strict'

LOG = []

DISCOVERY = {}

def log(site, source, chunk, status, rows=0, message=''):
    message = _redact_message(message)
    LOG.append(dict(site_key=site, source=source, chunk=str(chunk), status=status,
                    rows=int(rows), message=message,
                    access_time_utc=pd.Timestamp.now(tz='UTC')))
    print(f'[{site}] {source} | {chunk} | {status} | {rows:,} rows'
          + (f' | {message}' if message else ''), flush=True)

def cache_call(cache: Path, identity: dict, loader, use_cache=True):
    """Cache nonempty returns as safe compressed CSV, with optional old-Parquet reuse.

    File identity includes the source, market, locations, and requested dates.
    Set USE_CACHE=False to refresh provider revisions. Never read a pickle cache.
    """
    existing = _find_cached_chunk(cache, identity, use_cache)
    if existing is not None:
        print('Cache hit:', existing.name, flush=True)
        return _read_frame(existing)
    frame = loader()
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise RuntimeError(f'No data returned for {identity}; no empty checkpoint saved.')
    if use_cache:
        token = _cache_identity_token(identity)
        folder = Path(cache) / CACHE_VERSION
        _write_frame(frame, folder / (token + '.csv.gz'))
        (folder / (token + '.json')).write_text(json.dumps(
            dict(identity=identity, rows=len(frame),
                 retrieved_utc=str(pd.Timestamp.now(tz='UTC'))),
            indent=2, default=str), encoding='utf-8')
    return frame

def legacy_spec(site: Site):
    if site.key in _legacy_SITE_SPECS:
        return replace(_legacy_SITE_SPECS[site.key],
            study_start_local=site.start,
            treatment_date_local=site.event,
            study_end_local=site.end,
            fixed_candidate_labels=site.nodes,
            benchmark_label=site.benchmark,
            noaa_primary_station=site.noaa_station,
            noaa_primary_name=site.noaa_name)
    return _legacy_SiteSpec(key=site.key,
        site_name=site.name,
        iso=site.iso,
        timezone=site.timezone,
        study_start_local=site.start,
        treatment_date_local=site.event,
        study_end_local=site.end,
        benchmark_label=site.benchmark,
        noaa_primary_station=site.noaa_station,
        noaa_primary_name=site.noaa_name,
        fixed_candidate_labels=site.nodes,
        lmp_dataset=site.dataset)

def core_config(site: Site):
    return replace(_core_CONFIG,
        site_name=site.name,
        timezone=site.timezone,
        treatment_date_local=site.event,
        zone_location=site.benchmark,
        generator_locations=site.nodes,
        primary_node_priority=site.nodes,
        noaa_station=site.noaa_station,
        noaa_station_name=site.noaa_name,
        gridstatus_dataset=site.dataset)

def monthly_chunks(start, end):
    current = start
    while current < end:
        nxt = min((current.tz_localize(None).to_period('M') + 1).start_time.tz_localize(current.tz), end)
        yield (current, nxt)
        current = nxt

class BudgetClient:
    """Cumulative row guard. Failed requests reserve their cap because billing is unknown.

    This is a protective estimate, not a contractual billing guarantee. Provider
    limits and usage remain authoritative. SDK retries are disabled to avoid
    repeating a paid query after ambiguous failures.
    """

    def __init__(self, max_rows=25000, allow_unknown_quota=False, catalog_cap=10000):
        if not os.getenv('GRIDSTATUS_API_KEY'):
            raise RuntimeError('GRIDSTATUS_API_KEY is not set in this Python process.')
        from gridstatusio import GridStatusClient
        self.raw = GridStatusClient(max_retries=0)
        self.max_rows = int(max_rows)
        self.reserved = 0
        self.catalog_cap = int(catalog_cap)
        self.ledger = []
        self.usage = _core_get_api_usage_row(self.raw, 'three_iso_preflight') or {}
        available = self.usage.get('rows_remaining')
        known = available is not None and (not pd.isna(available))
        if not known and (not allow_unknown_quota):
            raise RuntimeError('Provider quota cannot be read. Inspect usage first; to authorize a manual run cap, set ALLOW_UNKNOWN_QUOTA=True.')
        self.effective_limit = min(self.max_rows,
            max(0,
                int(available) - 2000)) if known and np.isfinite(available) else self.max_rows
        print(f'Hosted row budget: {self.effective_limit:,} (run cap and readable account allowance, with buffer).')

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def require(self, expected_rows: int):
        remaining = self.effective_limit - self.reserved
        if int(expected_rows) > remaining:
            raise RuntimeError(f'Row-budget guard: estimated uncached request rows {expected_rows:,} exceed remaining run budget {remaining:,}. No large query started.')

    def get_dataset(self, dataset, **kwargs):
        cap = kwargs.get('limit')
        if cap is None:
            raise ValueError('Every hosted query must have an explicit total result cap.')
        if dataset == 'pjm_pricing_nodes':
            cap = min(int(cap), self.catalog_cap)
        cap = int(cap)
        self.require(cap)
        kwargs['limit'] = cap
        kwargs['verbose'] = False
        self.reserved += cap
        status = 'failed_cap_reserved'
        actual = 0
        try:
            frame = pd.DataFrame(self.raw.get_dataset(dataset, **kwargs))
            actual = len(frame)
            self.reserved += actual - cap
            status = 'ok'
            if actual >= cap:
                status = 'cap_reached_check_truncation'
                if dataset != 'pjm_pricing_nodes':
                    raise RuntimeError(f'Query reached total row cap ({cap}); cannot accept possibly truncated price data.')
                print('WARNING: PJM metadata cap reached. Candidate catalog is partial, not the complete pnode universe.')
            return frame
        finally:
            self.ledger.append(dict(dataset=dataset,
                    total_cap=cap,
                    returned_rows=actual,
                    status=status,
                    reserved_cumulative=self.reserved))
            time.sleep(2.2)

def normalize_hosted(raw, label, minutes):
    d = _legacy_snake_columns(raw)
    t = _legacy_first_column(d, ('interval_start_utc', 'hour_utc', 'datetime_beginning_utc', 'interval_start'))
    p = _legacy_first_column(d, ('lmp', 'total_lmp', 'spp', 'price', 'settlement_point_price'))
    if t.endswith('_utc'):
        d[t] = pd.to_datetime(d[t], utc=True, errors='raise')
    return aggregate_intervals(d, label, minutes, t, p)

def public_nyiso(site, cache, use_cache, probe=False):
    start, end = (site.timestamp('start'), site.timestamp('end'))
    chunks = list(monthly_chunks(start, end))
    if probe:
        chosen = {chunks[0][0].strftime('%Y-%m'), pd.Timestamp(site.event).strftime('%Y-%m'), chunks[-1][0].strftime('%Y-%m')}
        chunks = [x for x in chunks if x[0].strftime('%Y-%m') in chosen]
    frames = []
    for a, b in chunks:
        try:
            d = cache_call(cache,
                dict(source='NYISO_public_rtlbmp_integrated_hourly',
                    start=a,
                    end=b,
                    nodes=[site.benchmark,
                        *site.nodes]),
                lambda: _core_download_nyiso_lmp_https(a,
                    b,
                    core_config(site)),
                use_cache)
            d['hour_utc'] = utc_series(d.hour_utc).array
            if d.duplicated(['hour_utc', 'location']).any():
                raise ValueError('NYISO hourly archive returned duplicate location-times.')
            d['complete_hour'] = True
            d['interval_count'] = 1
            d['expected_intervals'] = 1
            frames.append(d)
            log(site.key, 'NYISO public', a.strftime('%Y-%m'), 'ok', len(d))
        except Exception as error:
            log(site.key, 'NYISO public', a.strftime('%Y-%m'), 'failed', message=error)
            if not frames:
                raise
    if not frames:
        raise RuntimeError('NYISO returned no usable observations.')
    mapping = pd.DataFrame((dict(analysis_label=n,
                source_location=n,
                source='NYISO rt integrated hourly',
                mapping_status=site.mapping_status) for n in (site.benchmark,
                *site.nodes)))
    return (pd.concat(frames, ignore_index=True), mapping)

def public_ercot(site, cache, use_cache, probe=False):
    years = range(pd.Timestamp(site.start).year, (pd.Timestamp(site.end) - pd.Timedelta(seconds=1)).year + 1)
    if probe:
        years = [pd.Timestamp(site.event).year]
        print('ERCOT probe reads ONE free annual workbook, not a billed API query; the hourly checkpoint is reusable.')
    frames = []
    mapping = pd.DataFrame()
    for year in years:
        annual = replace(site, start=f'{year}-01-01', end=f'{year + 1}-01-01')

        def loader():
            nonlocal mapping
            frame, mapping = _legacy_download_rockdale_prices(legacy_spec(annual))
            return frame
        try:
            d = cache_call(cache,
                dict(source='ERCOT_public_RTM_SPP',
                    year=year,
                    locations=[site.benchmark,
                        *site.nodes],
                    ordinary_LZ_not_LZEW=True),
                loader,
                use_cache)
            frames.append(d)
            log(site.key, 'ERCOT annual', year, 'ok', len(d))
        except Exception as error:
            log(site.key, 'ERCOT annual', year, 'failed', message=error)
            if not frames:
                raise
    if not frames:
        raise RuntimeError('No ERCOT archive observations.')
    d = pd.concat(frames, ignore_index=True)
    a, b = (site.timestamp('start').tz_convert('UTC'), site.timestamp('end').tz_convert('UTC'))
    d = d[d.hour_utc.ge(a) & d.hour_utc.lt(b)].copy()
    mapping = pd.DataFrame((dict(analysis_label=n,
                source_location=n,
                source='ERCOT RTM SPP',
                mapping_status=site.mapping_status) for n in (site.benchmark,
                *site.nodes)))
    return (d, mapping)

def hosted_routes(site, client, cache, use_cache, pjm_routes_path=None):
    if site.iso == 'NYISO':
        return pd.DataFrame([dict(analysis_label=n, source_location=n,
            query_filter_column='location', query_filter_value=n)
            for n in (site.benchmark, *site.nodes)])
    if PJM_MANUAL_ROUTES:
        routes = _validate_routes(pd.DataFrame(list(PJM_MANUAL_ROUTES)), site)
        DISCOVERY['pjm_routes_df'] = routes
        return routes
    candidates_paths = [Path(pjm_routes_path)] if pjm_routes_path else []
    if use_cache:
        candidates_paths += [p / 'pjm_candidate_routes.json' for p in _previous_cache_roots()]
    for path in candidates_paths:
        if use_cache and path.exists():
            routes = _validate_routes(pd.read_json(path, orient='records'), site)
            DISCOVERY['pjm_routes_df'] = routes
            print('Reusing PJM candidate routes:', path, flush=True)
            return routes
    try:
        benchmark, candidates = _legacy_discover_pjm_candidates(client, legacy_spec(site))
    finally:
        DISCOVERY.update(_legacy_DISCOVERY_OUTPUTS)
    resolved = []
    probe_date = pd.Timestamp('2024-07-15', tz=site.timezone)
    probe_date = max(site.timestamp('start'), min(probe_date, site.timestamp('end') - pd.DateOffset(days=1)))
    for _, row in pd.concat([benchmark, candidates], ignore_index=True).iterrows():
        try:
            column, value, _ = _legacy_probe_hosted_identity(
                client, site.dataset, row, probe_date.tz_convert('UTC'))
            resolved.append({**row.to_dict(), 'query_filter_column': column,
                'query_filter_value': value, 'mapping_status': site.mapping_status})
        except Exception as error:
            log(site.key, 'PJM identity probe', row.get('analysis_label', '?'), 'failed', message=error)
    routes = _validate_routes(pd.DataFrame(resolved), site)
    DISCOVERY['pjm_routes_df'] = routes
    if use_cache:
        cache.mkdir(parents=True, exist_ok=True)
        routes.to_json(cache / 'pjm_candidate_routes.json', orient='records', indent=2)
    return routes

def price_probe_dates(site):
    a, b = (site.timestamp('start'), site.timestamp('end'))
    dates = []
    for year in range(a.year, (b - pd.Timedelta(seconds=1)).year + 1):
        t = pd.Timestamp(f'{year}-07-15', tz=site.timezone)
        t = max(a, min(t, b - pd.DateOffset(days=1)))
        if t not in dates:
            dates.append(t)
    return dates

def hosted_prices(site, client, cache, use_cache, probe=False, allow_unverified_pjm=False, pjm_routes_path=None):
    metadata = client.get_dataset_metadata(site.dataset)
    DISCOVERY[site.key + '_dataset_metadata_df'] = pd.DataFrame([metadata])
    routes = hosted_routes(site, client, cache, use_cache, pjm_routes_path)
    if site.iso == 'PJM' and (not probe) and (not allow_unverified_pjm):
        raise RuntimeError('PJM candidate routes have been saved, but electrical mapping is unverified. Review them, then explicitly set ALLOW_UNVERIFIED_PJM_PROXY=True for exploratory proxy diagnostics. This does NOT certify a facility node.')
    start, end = (site.timestamp('start'), site.timestamp('end'))
    chunks = [(x, x + pd.DateOffset(days=1)) for x in price_probe_dates(site)] if probe else list(monthly_chunks(start, end))
    expected = sum((int((b.tz_convert('UTC') - a.tz_convert('UTC')).total_seconds() / (60 * site.interval_minutes)) for a,
            b in chunks)) * len(routes)
    print(f'{site.key}: nominal native price rows in requested windows: {expected:,}; cached chunks need no query.')
    uncached_cap = 0
    for route in routes.to_dict('records'):
        for a, b in chunks:
            identity = dict(source='GridStatus.io',
                dataset=site.dataset,
                route=route['query_filter_column'],
                value=str(route['query_filter_value']),
                label=route['analysis_label'],
                start=a,
                end=b)
            token = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:24]
            exists = _find_cached_chunk(cache, identity, use_cache) is not None
            if not exists:
                uncached_cap += int((b.tz_convert('UTC') - a.tz_convert('UTC')).total_seconds() / (60 * site.interval_minutes)) + 10
    client.require(uncached_cap)
    frames = []
    for route in routes.to_dict('records'):
        for a, b in chunks:
            limit = int((b.tz_convert('UTC') - a.tz_convert('UTC')).total_seconds() / (60 * site.interval_minutes)) + 10
            identity = dict(source='GridStatus.io',
                dataset=site.dataset,
                route=route['query_filter_column'],
                value=str(route['query_filter_value']),
                label=route['analysis_label'],
                start=a,
                end=b)

            def loader():
                kwargs = dict(start=a.tz_convert('UTC'),
                    end=b.tz_convert('UTC'),
                    filter_column=route['query_filter_column'],
                    filter_value=route['query_filter_value'],
                    filter_operator='=',
                    limit=limit)
                raw = client.get_dataset(site.dataset, **kwargs)
                cols = _legacy_snake_columns(raw)
                col = route['query_filter_column']
                if col in cols:
                    vals = cols[col].dropna().astype(str).str.replace('\\.0$', '', regex=True)
                    expectedval = str(route['query_filter_value']).removesuffix('.0')
                    if not vals.eq(expectedval).all():
                        raise RuntimeError('Returned price identities differ from requested exact filter.')
                else:
                    raise RuntimeError(f'Requested identity column {col} missing from response; inspect raw schema before accepting a route.')
                return normalize_hosted(raw, route['analysis_label'], site.interval_minutes)
            try:
                d = cache_call(cache, identity, loader, use_cache)
                d = d[d.hour_utc.ge(a.tz_convert('UTC')) & d.hour_utc.lt(b.tz_convert('UTC'))]
                frames.append(d)
                log(site.key, 'hosted', f"{route['analysis_label']}:{a:%Y-%m-%d}", 'ok', len(d))
            except Exception as error:
                log(site.key, 'hosted', f"{route['analysis_label']}:{a:%Y-%m-%d}", 'failed', message=error)
                if 'budget' in str(error).lower():
                    raise
    if not frames:
        raise RuntimeError('No hosted observations survived identity/coverage checks.')
    return (pd.concat(frames, ignore_index=True), routes)

def controls(site, cache, use_cache):
    cfg = core_config(site)
    w = cache_call(cache,
        dict(source='NOAA_global_hourly',
            station=site.noaa_station,
            start=site.start,
            end=site.end),
        lambda: _legacy_download_weather(legacy_spec(site),
            cfg),
        use_cache)
    gas = cache_call(cache,
        dict(source='FRED_DHHNGSP',
            start=site.start,
            end=site.end),
        lambda: _core_download_henry_hub_daily(pd.Timestamp(site.start),
            pd.Timestamp(site.end),
            cfg),
        use_cache)
    return (w, gas)

def probe_coverage(prices, site, mode):
    rows = []
    if prices.empty:
        return pd.DataFrame()
    for node, z in prices.groupby('location'):
        z = z.sort_values('hour_utc')
        rows.append(dict(site_key=site.key,
                location=node,
                mode=mode,
                observed_price_hours=z.lmp.notna().sum(),
                first_observed=z.hour_utc.min(),
                last_observed=z.hour_utc.max(),
                incomplete_aggregate_hours=int(z.lmp.isna().sum()),
                interpretation='sampled archive/price check only; not full-window completeness' if mode == 'probe' else 'inspect paired pre/post coverage after controls'))
    return pd.DataFrame(rows)


# %% Washington archive helper -- OFF by default; no AWS resources created
# =============================================================================

def wa_download_one():
    if not WA_ACKNOWLEDGE_REQUESTER_PAYS:
        raise RuntimeError('Requester Pays access is disabled. Review the source object and charges before setting ACKNOWLEDGE_REQUESTER_PAYS=True.')
    u = urlparse(WA_S3_URI)
    if u.scheme != 's3' or not u.netloc or (not u.path.strip('/')) or u.path.endswith('/'):
        raise ValueError('Provide one actual s3://bucket/object URI from CAISO, not a directory or HTTPS webpage.')
    import boto3
    from botocore.config import Config
    client = boto3.Session(profile_name=WA_AWS_PROFILE,
        region_name=WA_AWS_REGION).client('s3',
        config=Config(connect_timeout=15,
            read_timeout=60,
            retries={'total_max_attempts': 1}))
    bucket, key = (u.netloc, unquote(u.path.lstrip('/')))
    head = client.head_object(Bucket=bucket, Key=key, RequestPayer='requester')
    size = int(head['ContentLength'])
    if size > WA_MAX_DOWNLOAD_MIB * 1024 ** 2:
        raise RuntimeError(f'Object is {size / 1024 ** 2:.1f} MiB, exceeding the {WA_MAX_DOWNLOAD_MIB} MiB cap. Select a smaller archive object; do not recursively sync the bucket.')
    WA_LOCAL_FOLDER.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256((bucket + '/' + key).encode()).hexdigest()[:10]
    path = WA_LOCAL_FOLDER / (tag + '_' + Path(key).name)
    if path.exists():
        print('Already present; not downloading again:', path)
        return path
    response = client.get_object(Bucket=bucket, Key=key, RequestPayer='requester')
    part = path.with_suffix(path.suffix + '.part')
    received = 0
    try:
        with part.open('wb') as f:
            for block in response['Body'].iter_chunks(chunk_size=1024 ** 2):
                received += len(block)
                if received > WA_MAX_DOWNLOAD_MIB * 1024 ** 2:
                    raise RuntimeError('Streaming byte cap exceeded.')
                f.write(block)
        if received != size:
            raise RuntimeError('Truncated download; local partial file rejected.')
        part.replace(path)
    finally:
        response['Body'].close()
        if part.exists():
            part.unlink()
    path.with_suffix(path.suffix + '.metadata.json').write_text(json.dumps(dict(s3_uri=WA_S3_URI,
                bytes=size,
                etag=head.get('ETag'),
                product=WA_PRODUCT,
                retrieved_utc=str(pd.Timestamp.now(tz='UTC'))),
            indent=2),
        encoding='utf-8')
    print('Downloaded:', path, 'bytes:', size)
    return path

def wa_key_name(s):
    return re.sub('[^a-z0-9]', '', str(s).lower())

def wa_select_chunk(raw, source):
    names = {wa_key_name(c): c for c in raw.columns}

    def col(*options):
        for name in options:
            if name in names:
                return names[name]
        return None
    node = col('node', 'nodeid', 'location', 'pnode')
    timestamp = col('intervalstarttimegmt', 'intervalstartutc', 'intervalstartgmt', 'datetimebeginningutc')
    if node is None or timestamp is None:
        raise ValueError(f'{source}: unrecognized node/explicit UTC-start schema: {list(raw.columns)}')
    d = raw.loc[raw[node].astype(str).isin(WA_NODES)].copy()
    if d.empty:
        return pd.DataFrame()
    market = col('marketrunid')
    if market and WA_EXPECTED_MARKET_RUN_ID:
        actual = set(d[market].dropna().astype(str).str.upper())
        if actual != {WA_EXPECTED_MARKET_RUN_ID.upper()}:
            raise ValueError(f'{source}: market IDs {actual} differ from declared {WA_EXPECTED_MARKET_RUN_ID}; separate product files first.')
    component = col('lmptype')
    price = col('lmp', 'totallmp', 'price')
    if component:
        d = d[d[component].astype(str).str.upper().eq('LMP')].copy()
        price = price or col('mw', 'value')
    if price is None:
        raise ValueError(f'{source}: no unequivocal TOTAL LMP column. Do not treat energy/loss/congestion component rows as total LMP.')
    out = pd.DataFrame(dict(interval_start_utc=pd.to_datetime(d[timestamp],
                utc=True,
                errors='raise'),
            location=d[node].astype(str),
            lmp=pd.to_numeric(d[price],
                errors='coerce')))
    a, b = (pd.Timestamp(WA_START, tz='UTC'), pd.Timestamp(WA_END, tz='UTC'))
    out = out[out.interval_start_utc.ge(a) & out.interval_start_utc.lt(b)].copy()
    out['source_file'] = source
    out['product'] = WA_PRODUCT
    return out

def wa_file_chunks(path):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.lower().endswith('.csv'):
                    with z.open(info) as stream:
                        for chunk in pd.read_csv(stream, chunksize=100000, low_memory=False):
                            yield (chunk, f'{path.name}:{info.filename}')
    elif path.name.lower().endswith(('.csv', '.csv.gz')):
        for chunk in pd.read_csv(path, chunksize=100000, low_memory=False):
            yield (chunk, path.name)
    elif path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100000):
            yield (batch.to_pandas(), path.name)

def wa_inspect_local():
    if WA_PRODUCT not in {'RT15', 'RT5'}:
        raise ValueError('PRODUCT must be RT15 or RT5.')
    if WA_EXPECTED_MARKET_RUN_ID != {'RT15': 'RTPD', 'RT5': 'RTM'}[WA_PRODUCT]:
        raise ValueError('WA_PRODUCT and WA_EXPECTED_MARKET_RUN_ID conflict.')
    if pd.Timestamp(WA_END) <= pd.Timestamp(WA_START):
        raise ValueError('WA_END must be later than WA_START.')
    minutes = 15 if WA_PRODUCT == 'RT15' else 5
    WA_LOCAL_FOLDER.mkdir(parents=True, exist_ok=True)
    files = [p for p in WA_LOCAL_FOLDER.iterdir() if p.name.lower().endswith(('.csv', '.csv.gz', '.zip', '.parquet'))]
    retained = []
    schemas = []
    errors = []
    n = 0
    for path in files:
        file_parts = []
        file_rows = 0
        try:
            for chunk, source in wa_file_chunks(path):
                if not any((row['source_file'] == source for row in schemas)):
                    schemas.append(dict(source_file=source, columns=' | '.join(map(str, chunk.columns))))
                part = wa_select_chunk(chunk, source)
                file_rows += len(part)
                if n + file_rows > WA_MAX_RETAINED_ROWS:
                    raise MemoryError('Retained-row cap exceeded; move older files out of this batch folder and process a smaller window.')
                if not part.empty:
                    file_parts.append(part)
            retained.extend(file_parts)
            n += file_rows
        except MemoryError:
            raise
        except Exception as error:
            errors.append(dict(source_file=path.name, error=str(error), status='entire source file rejected'))
    intervals = pd.concat(retained, ignore_index=True) if retained else pd.DataFrame()
    hourly = []
    coverage = []
    expected = int((pd.Timestamp(WA_END, tz='UTC') - pd.Timestamp(WA_START, tz='UTC')).total_seconds() / 3600)
    for node in WA_NODES:
        z = intervals.loc[intervals.location.eq(node)] if not intervals.empty else pd.DataFrame()
        if z.empty:
            coverage.append(dict(location=node,
                    product=WA_PRODUCT,
                    raw_intervals=0,
                    complete_hours=0,
                    requested_window_hours=expected,
                    requested_window_coverage=0,
                    status='not observed in these downloaded files; NOT proof of no historical price'))
            continue
        try:
            h = aggregate_intervals(z, node, minutes)
        except Exception as error:
            errors.append(dict(source_file='combined files',
                    location=node,
                    error=_redact_message(error),
                    status='node rejected'))
            coverage.append(dict(location=node, product=WA_PRODUCT, raw_intervals=len(z),
                                 complete_hours=0, status='conflicting/invalid source intervals; node rejected'))
            continue
        h['product'] = WA_PRODUCT
        hourly.append(h)
        coverage.append(dict(location=node,
                product=WA_PRODUCT,
                raw_intervals=z.interval_start_utc.nunique(),
                complete_hours=int(h.lmp.notna().sum()),
                requested_window_hours=expected,
                requested_window_coverage=float(h.lmp.notna().sum() / expected),
                first_observed=z.interval_start_utc.min(),
                last_observed=z.interval_start_utc.max(),
                status='coverage of files currently downloaded, not all CAISO archives'))
    return dict(washington_intervals_df=intervals,
        washington_hourly_df=pd.concat(hourly,
            ignore_index=True) if hourly else pd.DataFrame(),
        washington_coverage_df=pd.DataFrame(coverage),
        washington_schemas_df=pd.DataFrame(schemas),
        washington_errors_df=pd.DataFrame(errors))


# %% Optional synthetic test generator and result stacking
# =============================================================================

def synthetic_inputs(site, seed=21):
    """Shorter artificial data with a KNOWN mean shift and noise change; no network."""
    event = pd.Timestamp(site.event)
    site = replace(site,
        start=str((event - pd.DateOffset(months=15)).date()),
        end=str((event + pd.DateOffset(months=15)).date()),
        nodes=site.nodes[:2] or ('SYNTHETIC_PJM_PROXY',
            ),
        alternatives=())
    t = pd.date_range(site.timestamp('start').tz_convert('UTC'),
        site.timestamp('end').tz_convert('UTC'),
        freq='h',
        inclusive='left')
    n = len(t)
    rng = np.random.default_rng(seed)
    local = t.tz_convert(site.timezone)
    days = (local.tz_localize(None).normalize() - local[0].tz_localize(None).normalize()).days.to_numpy()
    temp = 12 + 13 * np.sin(2 * np.pi * days / 365.25) + 3 * np.cos(2 * np.pi * local.hour.to_numpy() / 24) + rng.normal(0, 1, n)
    gasdaily = 2.8 + 0.3 * np.sin(np.arange(days.max() + 1) / 20) + rng.normal(0, 0.08, days.max() + 1)
    post = (t >= site.timestamp('event').tz_convert('UTC')).astype(int)
    market = 35 + 2 * gasdaily[days] + 0.05 * temp ** 2 + rng.normal(0, 3, n)
    innovation = rng.standard_t(6, n) * (1 + 0.25 * post)
    shock = np.zeros(n)
    for i in range(1, n):
        shock[i] = 0.35 * shock[i - 1] + innovation[i]
    basis = 1.0 + 0.8 * post + 0.08 * temp + 0.25 * gasdaily[days] + shock
    market[::701] = -15
    frames = [pd.DataFrame(dict(hour_utc=t, location=site.benchmark, lmp=market))]
    for i, node in enumerate(site.nodes):
        frames.append(pd.DataFrame(dict(hour_utc=t, location=node, lmp=market + basis + i * 0.2)))
    prices = pd.concat(frames, ignore_index=True)
    prices['complete_hour'] = True
    prices['expected_intervals'] = 1
    prices['interval_count'] = 1
    weather = pd.DataFrame(dict(hour_utc=t, temperature_c=temp))
    gas = pd.DataFrame(dict(date_local=pd.date_range(local[0].date(),
                periods=len(gasdaily),
                freq='D'),
            henry_hub_usd_per_mmbtu=gasdaily))
    return (site, prices, weather, gas)

def stack_outputs(results, key):
    frames = []
    for site, out in results.items():
        frame = out.get(key, pd.DataFrame())
        if isinstance(frame, pd.DataFrame) and (not frame.empty):
            frame = frame.copy()
            frame['site_key'] = site
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def export_tables(results, mode):
    """No automatic insertion into the AI-results section. Every table states its scope."""
    if mode != 'full':
        return
    dest = ROOT / 'outputs' / 'empirical_tables'
    dest.mkdir(parents=True, exist_ok=True)
    for site, out in results.items():
        coef = out.get('coefficients_df', pd.DataFrame())
        if coef.empty:
            continue
        small = coef[coef.term.eq('post')][['node', 'outcome', 'estimate', 'ci_low', 'ci_high', 'p_value']]
        text = '% REAL-DATA PILOT DIAGNOSTICS. Candidate mappings/nominal dates, NOT AI estimates.\n'
        text += small.to_latex(index=False,
            float_format=lambda x: f'{x:.4f}',
            escape=True,
            caption=f'{site}: exploratory mining/proxy ITS results, not AI effects.',
            label=f'tab:pilot_{site}')
        (dest / f'{site}_post_effects.tex').write_text(text, encoding='utf-8')

# %% Standalone execution helpers: checkpoints, visibility, and plots
# =============================================================================


def _frame_paths(folder, token):
    return folder / (token + '.csv.gz'), folder / (token + '.schema.json')


def _write_frame(frame, path):
    """Non-executable compressed CSV + explicit dtype sidecar. No pickle files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    frame.to_csv(temp, index=False, compression='gzip')
    temp.replace(path)
    schema = {str(c): str(frame[c].dtype) for c in frame.columns}
    meta = path.with_name(path.name.removesuffix('.csv.gz') + '.schema.json')
    tmpmeta = meta.with_name(meta.name + '.part')
    tmpmeta.write_text(json.dumps(schema, indent=2), encoding='utf-8')
    tmpmeta.replace(meta)


def _read_frame(path):
    path = Path(path)
    if path.suffix == '.parquet':
        _ensure_packages({'pyarrow': 'pyarrow>=15'})
        return pd.read_parquet(path)
    meta = path.with_name(path.name.removesuffix('.csv.gz') + '.schema.json')
    if not meta.exists():
        raise ValueError('Checkpoint is missing its dtype sidecar: ' + str(meta))
    schema = json.loads(meta.read_text(encoding='utf-8'))
    string_columns = {c: 'string' for c, dtype in schema.items()
                      if dtype in ('object', 'str') or dtype.startswith('string')}
    try:
        frame = pd.read_csv(path, dtype=string_columns, float_precision='round_trip')
    except pd.errors.EmptyDataError:
        frame = pd.DataFrame(columns=list(schema))
    for column, dtype in schema.items():
        if dtype.startswith('datetime64'):
            if ', ' in dtype:
                timezone = dtype.split(', ', 1)[1].rstrip(']')
                frame[column] = pd.to_datetime(frame[column], utc=True, errors='raise').dt.tz_convert(timezone)
            else:
                frame[column] = pd.to_datetime(frame[column], errors='raise')
        elif dtype in ('bool', 'boolean'):
            if not pd.api.types.is_bool_dtype(frame[column]):
                frame[column] = frame[column].astype('string').map({'True': True, 'False': False})
            frame[column] = frame[column].astype(dtype)
        elif dtype not in ('object', 'str') and not dtype.startswith('string'):
            frame[column] = frame[column].astype(dtype)
    return frame


def _previous_cache_roots():
    if not REUSE_PREVIOUS_PROJECT_CACHE:
        return []
    home = Path.home() / 'data_center_study_data'
    return [home / 'LMP_Three_ISO_Research' / 'cache',
            home / 'LMP_Three_ISO_Research' / 'LMP_Three_ISO_Research' / 'cache']


def _cache_identity_token(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _find_cached_chunk(cache, identity, use_cache=True):
    if not use_cache:
        return None
    token = _cache_identity_token(identity)
    for root in [Path(cache), *_previous_cache_roots()]:
        folder = root / CACHE_VERSION
        for suffix in ('.csv.gz', '.parquet'):
            path = folder / (token + suffix)
            if path.exists():
                return path
    return None


def _redact_message(error):
    message = str(error)
    for variable in ('GRIDSTATUS_API_KEY', 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'):
        secret = os.getenv(variable)
        if secret:
            message = message.replace(secret, '[REDACTED]')
    return re.sub(r'(?i)(api[_-]?key=)[^&\s]+', r'\1[REDACTED]', message)


def _checkpoint_identity(site):
    # Date/node edits never silently load the previous configuration's inputs.
    return dict(site=asdict(site), source=NYISO_SOURCE if site.iso == 'NYISO' else site.dataset,
                manual_pjm_routes=list(PJM_MANUAL_ROUTES) if site.iso == 'PJM' else [],
                input_format_version=1, synthetic_test_only=False)


def _checkpoint_directory(site):
    identity = _checkpoint_identity(site)
    token = _cache_identity_token(identity)
    return Path(CACHE_DIR) / 'site_inputs' / (site.key + '_' + token)


def _save_input_checkpoint(site, frames, download_complete=True):
    if not SAVE_INPUT_CHECKPOINTS:
        return
    directory = _checkpoint_directory(site)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        if isinstance(frame, pd.DataFrame):
            _write_frame(frame, directory / (name + '.csv.gz'))
    info = dict(identity=_checkpoint_identity(site),
                retrieved_utc=str(pd.Timestamp.now(tz='UTC')),
                synthetic_test_only=False, download_complete=bool(download_complete))
    (directory / 'manifest.json').write_text(json.dumps(info, indent=2, default=str), encoding='utf-8')
    print('Real-data checkpoint:', directory, flush=True)


def _load_input_checkpoint(site, allow_partial=False):
    directory = _checkpoint_directory(site)
    manifest = directory / 'manifest.json'
    names = ('lmp_hourly_df', 'price_mapping_df', 'weather_hourly_df', 'gas_daily_df')
    if not manifest.exists() or not all((directory / (name + '.csv.gz')).exists() for name in names):
        return None
    info = json.loads(manifest.read_text(encoding='utf-8'))
    if not info.get('download_complete', True) and not allow_partial:
        print('Previous whole-site checkpoint was partial; retrying uncached/failed downloads.')
        return None
    if info.get('synthetic_test_only') is not False:
        raise ValueError('Refusing a synthetic/unclassified empirical checkpoint.')
    expected = json.loads(json.dumps(_checkpoint_identity(site), default=str))
    if info.get('identity') != expected:
        raise ValueError('Checkpoint identity differs from current settings.')
    return {name: _read_frame(directory / (name + '.csv.gz')) for name in names}


def _prepare_site_dependencies(site):
    if site.iso == 'ERCOT':
        _ensure_packages({'gridstatus': 'gridstatus==0.36.0', 'openpyxl': 'openpyxl>=3.1'})
    elif site.iso == 'PJM' or (site.iso == 'NYISO' and NYISO_SOURCE == 'hosted'):
        _ensure_packages({'gridstatusio': 'gridstatusio'})


def _validate_routes(routes, site):
    required = {'analysis_label', 'query_filter_column', 'query_filter_value'}
    if not required.issubset(routes):
        raise ValueError('PJM routes require: ' + ', '.join(sorted(required)))
    if routes[list(required)].isna().any().any():
        raise ValueError('PJM route fields cannot be missing.')
    if routes.analysis_label.duplicated().any():
        raise ValueError('Duplicate analysis labels in PJM routes.')
    if not routes.analysis_label.eq(site.benchmark).any() or len(routes) < 2:
        raise ValueError('PJM routes need PPL and at least one distinct candidate.')
    ids = routes.query_filter_column.astype(str) + ':' + routes.query_filter_value.astype(str)
    if ids.duplicated().any():
        raise ValueError('Two labels refer to the same PJM query identity.')
    routes = routes.copy()
    routes['mapping_status'] = site.mapping_status
    return routes


def _package_versions():
    rows = []
    for package in ('numpy', 'pandas', 'scipy', 'statsmodels', 'patsy',
                    'matplotlib', 'gridstatus', 'gridstatusio', 'openpyxl', 'pyarrow'):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = 'not installed'
        rows.append(dict(package=package, version=version))
    return pd.DataFrame(rows)


def _flat_fitted_models(results):
    models = {}
    for site, output in results.items():
        for node, data in output.get('node_outputs', {}).items():
            models[(site, node)] = data.get('fitted_models', {})
    return models


def _collect_outputs(results, summary, mode, client=None):
    output = dict(site_results=results, run_summary_df=pd.DataFrame(summary),
                  treatment_registry_df=registry_frame(), ai_results_df=pd.DataFrame())
    for name in ('lmp_hourly_df', 'price_mapping_df', 'weather_hourly_df', 'gas_daily_df',
                 'coefficients_df', 'coverage_df', 'aliases_df', 'descriptive_df',
                 'variance_ratios_df', 'horizon_effects_df', 'event_study_df',
                 'sensitivity_df', 'placebo_df', 'probe_coverage_df',
                 'analysis_errors_df', 'hourly_df', 'daily_df', 'inspection_hourly_df'):
        output['all_' + name] = stack_outputs(results, name)
    coefficient = output['all_coefficients_df']
    if not coefficient.empty:
        mask = coefficient.term.eq('post') & coefficient.p_value.notna()
        coefficient['p_fdr_bh_all_primary_tests'] = np.nan
        if mask.any():
            coefficient.loc[mask, 'p_fdr_bh_all_primary_tests'] = multipletests(
                coefficient.loc[mask, 'p_value'], method='fdr_bh')[1]
        output['key_results_df'] = coefficient.loc[
            coefficient.term.isin(['post', 'post_trend'])].copy()
    else:
        output['key_results_df'] = pd.DataFrame()
    for key, out in results.items():
        for name, value in out.items():
            output[key + '_' + name] = value
    output.update(_legacy_DISCOVERY_OUTPUTS)
    output.update(DISCOVERY)
    output['download_status_df'] = pd.DataFrame(LOG)
    output['source_detail_status_df'] = pd.concat(
        [pd.DataFrame(_core_STATUS_ROWS), pd.DataFrame(_legacy_STATUS_ROWS)],
        ignore_index=True, sort=False)
    output['hosted_budget_ledger_df'] = pd.DataFrame(client.ledger) if client else pd.DataFrame()
    output['fitted_models'] = _flat_fitted_models(results)
    output['package_versions_df'] = _package_versions()
    output['run_settings_df'] = pd.DataFrame([dict(mode=mode, data_folder=str(PROJECT_FOLDER),
        cache_folder=str(CACHE_DIR), max_hosted_rows=MAX_HOSTED_ROWS,
        nyiso_source=NYISO_SOURCE, unverified_pjm_proxy_authorized=ALLOW_UNVERIFIED_PJM_PROXY,
        synthetic_test_only=(mode == 'demo'))])
    # No leftover empirical-looking table from an earlier demo run.
    if mode == 'demo':
        for value in output.values():
            if isinstance(value, pd.DataFrame):
                value['synthetic_test_only'] = True
    return output


def _reset_visible_outputs():
    # Remove only globals that this script previously published; leave the user's
    # unrelated workspace objects alone. Prevent demo and real results from mixing.
    for name in list(globals().get('_PUBLISHED_OUTPUT_NAMES', set())):
        globals().pop(name, None)
    globals()['_PUBLISHED_OUTPUT_NAMES'] = set()
    for name in ('run_summary_df', 'key_results_df', 'all_coverage_df',
                 'all_coefficients_df', 'all_analysis_errors_df', 'download_status_df',
                 'hosted_budget_ledger_df', 'pjm_routes_df'):
        globals()[name] = pd.DataFrame()
        globals()['_PUBLISHED_OUTPUT_NAMES'].add(name)


def _publish(outputs):
    globals().update(outputs)
    globals().setdefault('_PUBLISHED_OUTPUT_NAMES', set()).update(outputs)


def _plot_site(key, output, site, mode):
    """Separate matplotlib figures; plot the first eligible prespecified node."""
    _ensure_packages({'matplotlib': 'matplotlib>=3.7'})
    import matplotlib.pyplot as plt
    node_outputs = output.get('node_outputs', {})
    if not node_outputs:
        return []
    node = next(iter(node_outputs))
    d = node_outputs[node]['daily_df'].copy()
    prefix = 'SYNTHETIC TEST ONLY | ' if mode == 'demo' else 'Exploratory proxy | '
    figures = []
    for field, label in [('basis', 'Daily node-minus-benchmark basis ($/MWh)'),
                         ('residual_m2', 'Daily mean squared hourly residual (($/MWh)^2)')]:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(d.date_local, d[field], linewidth=0.7, label='Daily observations')
        rolling = d.set_index('date_local')[field].rolling('30D', min_periods=20).mean()
        ax.plot(rolling.index, rolling, linewidth=1.5, label='30-calendar-day mean')
        ax.axvline(pd.Timestamp(site.event), linestyle='--', linewidth=1,
                   label='Nominal event; not verified load ramp')
        ax.set_title(prefix + key.upper() + ' | ' + str(node))
        ax.set_ylabel(label)
        ax.set_xlabel('Local date')
        ax.legend(loc='best')
        fig.tight_layout()
        figures.append(fig)
    plt.show()
    return figures


def _save_result_frames(outputs, mode):
    if not SAVE_RESULT_TABLES or mode == 'demo':
        return
    dest = Path(PROJECT_FOLDER) / 'outputs'
    for name in ('run_summary_df', 'key_results_df', 'all_coverage_df',
                 'all_variance_ratios_df', 'all_event_study_df', 'all_sensitivity_df',
                 'all_placebo_df', 'all_analysis_errors_df'):
        value = outputs.get(name)
        if isinstance(value, pd.DataFrame):
            _write_frame(value, dest / (name + '.csv.gz'))


def main(mode=None, run_sites=None):
    """Run the selected sites end to end; retain partial results after failures."""
    mode = RUN_MODE if mode is None else mode
    run_sites = RUN_SITES if run_sites is None else tuple(run_sites)
    if mode not in {'full', 'probe', 'analyze_cached', 'demo'}:
        raise ValueError('RUN_MODE must be full, probe, analyze_cached, or demo.')
    if NYISO_SOURCE not in {'public', 'hosted'}:
        raise ValueError('NYISO_SOURCE must be public or hosted.')
    if WA_MODE not in {'off', 'inspect_local', 'download_one'}:
        raise ValueError('WA_MODE must be off, inspect_local, or download_one.')
    if mode == 'analyze_cached' and WA_MODE == 'download_one':
        raise ValueError('analyze_cached never makes network calls. Set WA_MODE="off" or "inspect_local".')
    for key in run_sites:
        if key not in SITES:
            raise ValueError('Unknown RUN_SITES entry: ' + str(key))
    _reset_visible_outputs()
    LOG.clear()
    DISCOVERY.clear()
    _core_STATUS_ROWS.clear()
    _legacy_STATUS_ROWS.clear()
    _legacy_DISCOVERY_OUTPUTS.clear()
    results, summary, figures = {}, [], {}
    client = None
    print('\n' + '=' * 76)
    print('LMP ALL-IN-ONE | ' + mode.upper())
    print('Interpreter:', sys.executable)
    print('Data/checkpoints:', PROJECT_FOLDER)
    print('Selected sites:', ', '.join(run_sites) or '(Washington helper only)')
    print('GridStatus key present:', bool(os.getenv('GRIDSTATUS_API_KEY')))
    print('No companion Python files required. No cloud resources created.')
    if mode == 'demo':
        print('*** SYNTHETIC SOFTWARE TEST ONLY. NOT EMPIRICAL FINDINGS. ***')
    else:
        print('Legacy mining/proxy diagnostics, NOT estimates of a causal AI effect.')
        if 'nautilus' in run_sites and ALLOW_UNVERIFIED_PJM_PROXY:
            print('PJM exploratory proxy analysis enabled; name matching is NOT electrical verification.')
    print('=' * 76, flush=True)
    _publish(_collect_outputs(results, summary, mode, client))
    for index, key in enumerate(run_sites):
        site = replace(SITES[key], **SITE_OVERRIDES.get(key, {}))
        print('\n' + '-' * 76)
        print(f'[{index + 1}/{len(run_sites)}] {key.upper()} | {site.start} to {site.end} (end exclusive)')
        print('Nominal event:', site.event)
        print('Mapping:', site.mapping_status, flush=True)
        status_markers = (len(LOG), len(_core_STATUS_ROWS), len(_legacy_STATUS_ROWS))
        try:
            if not site.timestamp('start') < site.timestamp('event') < site.timestamp('end'):
                raise ValueError('Require start < nominal event < end in SITE_OVERRIDES.')
            checkpoint = None
            if mode in {'full', 'analyze_cached'} and (USE_CACHE or mode == 'analyze_cached'):
                checkpoint = _load_input_checkpoint(site, allow_partial=(mode == 'analyze_cached'))
            if checkpoint is not None:
                results[key] = checkpoint
                prices = checkpoint['lmp_hourly_df']
                weather = checkpoint['weather_hourly_df']
                gas = checkpoint['gas_daily_df']
                print('Using real-data input checkpoint; no data-provider requests.', flush=True)
            elif mode == 'analyze_cached':
                raise RuntimeError('No complete input checkpoint for these exact site settings. '
                    'RUN_MODE="full" creates it. No network requests were attempted.')
            elif mode == 'demo':
                site, prices, weather, gas = synthetic_inputs(site, seed=42 + index)
                mapping = pd.DataFrame([dict(analysis_label=n, mapping_status='SYNTHETIC TEST')
                                        for n in [site.benchmark, *site.nodes]])
                results[key] = dict(lmp_hourly_df=prices, price_mapping_df=mapping,
                                    weather_hourly_df=weather, gas_daily_df=gas)
            else:
                _prepare_site_dependencies(site)
                if site.iso == 'ERCOT':
                    prices, mapping = public_ercot(site, Path(CACHE_DIR), USE_CACHE, mode == 'probe')
                elif site.iso == 'NYISO' and NYISO_SOURCE == 'public':
                    prices, mapping = public_nyiso(site, Path(CACHE_DIR), USE_CACHE, mode == 'probe')
                else:
                    if client is None:
                        cap = PROBE_MAX_HOSTED_ROWS if mode == 'probe' else MAX_HOSTED_ROWS
                        client = BudgetClient(cap, ALLOW_UNKNOWN_QUOTA, PJM_CATALOG_ROW_CAP)
                    prices, mapping = hosted_prices(site, client, Path(CACHE_DIR), USE_CACHE,
                        mode == 'probe', ALLOW_UNVERIFIED_PJM_PROXY,
                        PJM_ROUTES_PATH if site.iso == 'PJM' else None)
                results[key] = dict(lmp_hourly_df=prices, price_mapping_df=mapping)
                _publish(_collect_outputs(results, summary, mode, client))
                if mode == 'probe':
                    results[key]['probe_coverage_df'] = probe_coverage(prices, site, mode)
                    summary.append(dict(site_key=key, mode=mode, status='price_probe_complete',
                        price_rows=len(prices), nodes_analyzed=0,
                        message='Availability sample only; no effect estimates.'))
                    _publish(_collect_outputs(results, summary, mode, client))
                    continue
                print('Prices retrieved. Retrieving weather and gas controls...', flush=True)
                weather, gas = controls(site, Path(CACHE_DIR), USE_CACHE)
                results[key].update(weather_hourly_df=weather, gas_daily_df=gas)
                new_statuses = (LOG[status_markers[0]:] + _core_STATUS_ROWS[status_markers[1]:]
                                + _legacy_STATUS_ROWS[status_markers[2]:])
                complete_download = not any(row.get('status') in {'failed', 'empty'} for row in new_statuses)
                _save_input_checkpoint(site, results[key], download_complete=complete_download)
            _publish(_collect_outputs(results, summary, mode, client))
            print('Estimating mean basis, volatility, tails, and robustness checks...', flush=True)
            try:
                from threadpoolctl import threadpool_limits
                thread_context = threadpool_limits(limits=MAX_BLAS_THREADS)
            except ImportError:
                thread_context = nullcontext()
            with thread_context:
                analysis = analyze_site(prices, weather, gas, site,
                                        bootstrap_draws=49 if mode == 'demo' else BOOTSTRAP_DRAWS)
            results[key].update(analysis)
            if mode == 'demo':
                for value in results[key].values():
                    if isinstance(value, pd.DataFrame):
                        value['synthetic_test_only'] = True
            number = len(analysis['node_outputs'])
            summary.append(dict(site_key=key, mode=mode,
                status='analyzed' if number else 'no_eligible_node', price_rows=len(prices),
                nodes_analyzed=number,
                message='SYNTHETIC TEST' if mode == 'demo' else site.mapping_status))
            if not analysis['analysis_errors_df'].empty:
                print(analysis['analysis_errors_df'].to_string(index=False), flush=True)
            _publish(_collect_outputs(results, summary, mode, client))
            if MAKE_PLOTS and number:
                try:
                    figures[key] = _plot_site(key, results[key], site, mode)
                except Exception as error:
                    log(key, 'plot', 'display', 'failed', message=error)
            print(key.upper(), 'finished:', number, 'eligible node(s).', flush=True)
        except KeyboardInterrupt:
            summary.append(dict(site_key=key, mode=mode, status='interrupted',
                price_rows=len(results.get(key, {}).get('lmp_hourly_df', [])),
                nodes_analyzed=0, message='User stopped execution. Completed sites/chunks retained.'))
            print('\nStopped. Completed results and cached chunks have been retained.', flush=True)
            break
        except Exception as error:
            message = _redact_message(error)
            print('\nSITE BLOCKED/FAILED:', key, '|', message, flush=True)
            summary.append(dict(site_key=key, mode=mode, status='blocked_or_failed',
                price_rows=len(results.get(key, {}).get('lmp_hourly_df', [])),
                nodes_analyzed=0, message=message))
            log(key, 'pipeline', mode, 'failed', message=message)
        finally:
            _publish(_collect_outputs(results, summary, mode, client))
    outputs = _collect_outputs(results, summary, mode, client)
    outputs['site_figures'] = figures
    if mode != 'demo' and WA_MODE != 'off':
        try:
            if WA_MODE == 'download_one':
                _ensure_packages({'boto3': 'boto3'})
                wa_download_one()
            outputs.update(wa_inspect_local())
        except Exception as error:
            outputs['washington_errors_df'] = pd.DataFrame([dict(error=_redact_message(error))])
            print('Washington helper failed:', _redact_message(error))
    if EXPORT_LATEX_TABLES and mode in {'full', 'analyze_cached'}:
        try:
            export_tables(results, 'full')
        except Exception as error:
            print('LaTeX export failed; in-memory results remain intact:', _redact_message(error))
    _save_result_frames(outputs, mode)
    _publish(outputs)
    print('\n' + '=' * 76 + '\nRUN SUMMARY')
    print(outputs['run_summary_df'].to_string(index=False))
    print('\nSTART HERE IN VARIABLE EXPLORER:')
    print('  run_summary_df       -- success/failure for every selected site')
    print('  key_results_df       -- immediate post and trend-change estimates')
    print('  all_coverage_df      -- pre/post price + control coverage')
    print('  all_variance_ratios_df, all_event_study_df, all_sensitivity_df')
    print('  all_analysis_errors_df, download_status_df, pjm_routes_df')
    print('  massena_daily_df / rockdale_daily_df / nautilus_daily_df (when estimated)')
    print('For no-download model reruns: set RUN_MODE="analyze_cached" and press F5.')
    print('Real estimates require actual successful retrieval; no failures are replaced by synthetic data.')
    if not outputs['key_results_df'].empty:
        keep = ['site_key', 'node', 'outcome', 'term', 'estimate', 'ci_low', 'ci_high', 'p_value']
        print('\nKEY ESTIMATES\n' + outputs['key_results_df'][keep].to_string(index=False))
    return outputs


# %% RUN THE WHOLE FILE WITH F5
# =============================================================================
if __name__ == '__main__':
    globals().update(main())
