import os, re, glob, json
import logging
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)

G, Y, R, C, B, W = "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[34m", "\033[0m"

# =============================================================================
# Run-wise file-path resolution
# =============================================================================

def _natural_key(s: str) -> list:
    """Sort key comparing digit runs as numbers, so 'v0.10' sorts after 'v0.9'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def resolve_paths(pattern_new: str, pattern_old: str | None, key_re: str) -> dict:
    """Glob a NEW and (optionally) OLD data-tier pattern and map key -> path, the key being
    the int (or tuple of ints) captured by `key_re` in the file name, e.g.
    r"Run(\\d+)\\.h5" -> run, r"Run(\\d+)\\.(\\d+)\\.h5" -> (run, subrun).

    If several files share a key (lstchain versions, tailcuts, NSB tunings...) the choice is
    deterministic: NEW over OLD, then the last one in natural sort order (highest version).
    """
    out, n_extra = {}, 0
    for pattern in (pattern_old, pattern_new):  # NEW last, so it wins
        tier = {}
        for f in sorted(glob.glob(pattern), key=_natural_key) if pattern else []:
            m = re.search(key_re, os.path.basename(f))
            if m:
                key = tuple(int(g) for g in m.groups())
                key = key[0] if len(key) == 1 else key
                n_extra += key in tier
                tier[key] = f
        out.update(tier)
    if n_extra:
        logger.info("%s: %d extra candidate file(s) ignored (several files for the same key)", key_re, n_extra)
    return out


# =============================================================================
# DL1 datacheck (HDF5) reading
# =============================================================================

BASE_COLS_DCHECK = ["runnumber", "subrun"]

COLS_COSMICS_SRWISE_DCHECKS = [
    "runnumber", "subrun", "time", "elapsed_time", "events", "azimuth", "altitude",
    "num_contained_mu_rings", "mu_effi_mean", "mu_effi_stddev", "mu_width_mean", "mu_width_stddev",
    "mu_radius_mean", "mu_radius_stddev", "mu_intensity_mean", "mu_hg_peak_sample", "mu_hg_peak_sample_stddev",
]
COLS_CIS_SRWISE_DCHECKS = [
    "corrected_elapsed_time", "ra_tel", "dec_tel",
    "picture_thresh", "boundary_thresh", "diffuse_nsb_std",
    "cosmics_rate", "cosmics_cleaned_rate",
    "intensity_at_half_peak_rate", "cosmics_peak_rate",
    "cosmics_rate_at_422_pe", "delta_cosmics_rate_at_422_pe",
    "cosmics_spectral_index", "delta_cosmics_spectral_index",
    "ZD_corrected_intensity_at_half_peak_rate", "ZD_corrected_cosmics_peak_rate",
    "ZD_corrected_cosmics_rate_at_422_pe", "ZD_corrected_delta_cosmics_rate_at_422_pe",
    "ZD_corrected_cosmics_spectral_index",
    "intensity_spectrum_fit_p_value", "intensity_at_reference_rate", "light_yield",
]
COLS_FF_SRWISE_DCHECKS = [
    "events", "charge_mean", "charge_stddev", "rel_time_mean", "rel_time_stddev",
]  # -> prefixed "ff_"
COLS_PED_SRWISE_DCHECKS = [
    "events", "charge_mean", "charge_stddev", "fraction_pulses_above10", "fraction_pulses_above30",
]  # -> prefixed "pedestal_"

# FINAL wanted order of columns
DCHECK_COLUMN_ORDER = [
    "obs_id", "subrun", "time", "elapsed_time", "corrected_elapsed_time", "events",
    "az", "zd", "alt", "ra", "dec", 
    
    "picture_thresh", "boundary_thresh", "diffuse_nsb_std",
    
    "ff_events", "ff_charge_mean", "ff_charge_stddev", "ff_rel_time_mean", "ff_rel_time_stddev",
    
    "pedestal_events", "pedestal_charge_mean", "pedestal_charge_stddev",
    "pedestal_fraction_pulses_above10", "pedestal_fraction_pulses_above30",
    
    "cosmics_rate", "cosmics_cleaned_rate", "intensity_at_half_peak_rate", "cosmics_peak_rate",
    "cosmics_rate_at_422_pe", "delta_cosmics_rate_at_422_pe", "cosmics_spectral_index",
    "delta_cosmics_spectral_index",
    
    "ZD_corrected_intensity_at_half_peak_rate", "ZD_corrected_cosmics_peak_rate",
    "ZD_corrected_cosmics_rate_at_422_pe", "ZD_corrected_delta_cosmics_rate_at_422_pe",
    "ZD_corrected_cosmics_spectral_index",
    
    "intensity_spectrum_fit_p_value", "intensity_at_reference_rate", "light_yield",
    
    
    "num_contained_mu_rings", "mu_effi_mean", "mu_effi_stddev",
    "mu_width_mean", "mu_width_stddev", "mu_radius_mean", "mu_radius_stddev",
    "mu_intensity_mean", "mu_hg_peak_sample", "mu_hg_peak_sample_stddev",
    
    "dcheck_fname", "dl1_srunwise_fname", "dl2_fname", "dl3_fname",
]


def _select(store: pd.HDFStore, key: str, cols: list[str], required: bool) -> pd.DataFrame | None:
    """Read one key from an open HDFStore, keeping BASE_COLS_DCHECK + requested cols that exist."""
    try:
        df = store.get(key)
    except KeyError:
        if required:
            raise
        return None

    wanted = BASE_COLS_DCHECK + [c for c in cols if c not in BASE_COLS_DCHECK]
    present = [c for c in wanted if c in df.columns]
    missing = set(wanted) - set(present)
    if missing:
        logger.warning("%s missing columns: %s", key, sorted(missing))

    if not set(BASE_COLS_DCHECK).issubset(present):
        if required:
            raise KeyError(f"{key} lacks runnumber/subrun")
        return None

    return df[present].copy()


def read_dcheck_file(path: Path) -> pd.DataFrame | None:
    """Read the cosmics/cosmics_intensity_spectrum/flatfield/pedestals tables of one
    DL1 datacheck HDF5 file and merge them into a single subrun-wise DataFrame."""
    try:
        with pd.HDFStore(path, mode="r") as store:
            d_cosmics = _select(store, "/cosmics/table", COLS_COSMICS_SRWISE_DCHECKS, required=True)
            d_cis = _select(store, "/cosmics_intensity_spectrum", COLS_CIS_SRWISE_DCHECKS, required=False)
            d_ff = _select(store, "/flatfield/table", COLS_FF_SRWISE_DCHECKS, required=False)
            d_ped = _select(store, "/pedestals/table", COLS_PED_SRWISE_DCHECKS, required=False)
    except Exception as exc:
        logger.warning("skipping %s: %s", path.name, exc)
        return None

    # Converting angles to degrees
    for col in ("azimuth", "altitude"):
        d_cosmics[col] = np.rad2deg(d_cosmics[col])

    if d_ff is not None:
        d_ff = d_ff.rename(columns={c: f"ff_{c}" for c in d_ff.columns if c not in BASE_COLS_DCHECK})
    if d_ped is not None:
        d_ped = d_ped.rename(columns={c: f"pedestal_{c}" for c in d_ped.columns if c not in BASE_COLS_DCHECK})

    merged = d_cosmics
    for extra in (d_cis, d_ff, d_ped):
        if extra is not None:
            merged = merged.merge(extra, on=BASE_COLS_DCHECK, how="left")

    merged["dcheck_fname"] = path.name
    return merged


def fix_dcheck_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw unix timestamps into (naive, UTC) datetimes and rename to the project's short column names."""
    # Explicit UTC: datetime.fromtimestamp would silently use the host's local timezone.
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df["zd"] = 90.0 - df["altitude"]
    return df.rename(columns={"azimuth": "az", "altitude": "alt", "ra_tel": "ra", "dec_tel": "dec"})


def order_dcheck_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns per DCHECK_COLUMN_ORDER, appending any unlisted extras at the end."""
    front = [c for c in DCHECK_COLUMN_ORDER if c in df.columns]
    return df[front + [c for c in df.columns if c not in front]]


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write `df` atomically (temp file + rename): a crash mid-write can't corrupt `path`."""
    tmp = Path(path).with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# =============================================================================
# Weather-station (WS) day-file parsing
# =============================================================================

WS_COL_NAMES = [
    "Time", "Date", "TE", "DR", "WR", "FE", "WG", "WS", "WD", "WV", "TK", "TD", "TS", "RA", "RS", "ST",
]
WS_STRIP_RE = r"[A-Za-z]*([+\-]?\d*\.?\d+)"  # strips starting letter prefixes, e.g. "T12.3" -> "12.3"

WS_COL_MAP = {
    "TE": "temperature",         # °C
    "DR": "pressure",            # mmHg
    "FE": "humidity",            # %
    "WG": "wind_speed",          # km/h
    "WS": "wind_gust",           # km/h
    "WD": "wind_speed_average",  # km/h
    "TD": "tng_dust",            # µg/m³
    "TS": "tng_seeing",          # arcsec
    "ST": "rain",
}


WS_NO_DATA_IS_MINUS_ONE = ("TD", "TS")  # raw columns where -1 is a "no data" sentinel, not a measurement


def load_ws_day(day: pd.Timestamp, path_ws: Path) -> pd.DataFrame | None:
    """Parse one WS day file (`<path_ws>/<YYYY_MM>/WSalldata_<YYMMDD>.txt`).
    Returns a DataFrame indexed by Datetime, or None if the file is missing/empty."""
    fpath = path_ws / day.strftime("%Y_%m") / day.strftime("WSalldata_%y%m%d.txt")
    if not fpath.exists():
        return None

    df = pd.read_csv(
        fpath, sep=r",\s*", skiprows=1, header=None, names=WS_COL_NAMES,
        dtype=str, engine="python", on_bad_lines="skip",
    )
    if df.empty:
        return None

    df.index = pd.to_datetime(
        df["Date"].str.strip() + " " + df["Time"].str.strip(), format="%d.%m.%y %H:%M:%S", errors="coerce"
    )
    df.index.name = "Datetime"
    df = df.drop(columns=["Date", "Time"])

    df = (
        df.stack(future_stack=True)
        .str.extract(WS_STRIP_RE, expand=False)
        .unstack()
        .astype(float)
    )
    # The TNG dust (TD) and seeing (TS) monitors write -1 when they have no valid reading
    for col in WS_NO_DATA_IS_MINUS_ONE:
        if col in df.columns:
            df[col] = df[col].mask(df[col] == -1)
    return df


# =============================================================================
# SLURM batch submission with on-disk caching
# =============================================================================

def is_job_complete(out_path: Path) -> bool:
    """A batch is done if either a `.done` sentinel exists (inline runs) or the
    Slurm `.out` file exists and contains 'Finished' — both modes share one cache."""
    if out_path.with_suffix(".done").exists():
        return True
    return out_path.exists() and "Finished" in out_path.read_text(errors="replace")

def queued_job_names() -> set[str]:
    """Names of this user's Slurm jobs that are pending or running (empty if squeue fails)."""
    result = subprocess.run(
        ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"],
        capture_output=True, text=True, check=False,
    )
    return set(result.stdout.split()) if result.returncode == 0 else set()

def wait_for_jobs(prefixes, poll: int = 60) -> None:
    """Block until none of this user's Slurm jobs has a name starting with `prefixes`
    (a string or a list of them), so a notebook can chain dependent stages."""
    prefixes = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
    t0 = time.time()
    while True:
        result = subprocess.run(
            ["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"],
            capture_output=True, text=True, check=False,
        )
        njobs = sum(name.startswith(prefixes) for name in result.stdout.split())
        if njobs == 0:
            break
        print(f"Waiting for {njobs} jobs {prefixes} ... {(time.time() - t0) / 60:.0f} min", end="\r")
        time.sleep(poll)
    print(f"\nNo jobs {prefixes} left in the queue ({(time.time() - t0) / 60:.0f} min)")

def run_batches(
    items, job_name_fn, cmd_fn, out_dir: Path, *,
    process_inline: bool, resume_from: int = 0, overwrite: bool = False,
    slurm_opts: str = "-p short", part_file_fn=None,
) -> tuple[int, int]:
    """Submit (or run inline) one job per item in `items`, skipping already-completed
    batches. Shared by the WS-run-relation, intensity-cut and PSF-query stages.
    job_name_fn(idx, item) -> str      unique job name, also used for the .out/.done cache
    cmd_fn(item)           -> str      the python/bash command line to execute
    part_file_fn(idx, item) -> Path    optional; if given, a batch is only treated as
                                        complete when this file also exists on disk
                                        (guards against stale .out/.done pointing at
                                        deleted/missing data). Callers that don't pass
                                        this behave exactly as before.
    Returns (n_processed, n_skipped).
    """
    processed = skipped = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    queued = set() if process_inline else queued_job_names()
    for idx, item in enumerate(items[resume_from:], start=resume_from):
        job_name = job_name_fn(idx, item)
        out_path = out_dir / f"{job_name}.out"
        part_file = part_file_fn(idx, item) if part_file_fn else None

        # A job with the same name still in the queue would write the same outputs (and
        # the same .out), so never submit a duplicate, nor clear its files on overwrite.
        if job_name in queued:
            skipped += 1
            logger.info("[QUEUED SKIP] batch %d (%s) is already pending/running.", idx, job_name)
            continue

        if overwrite:
            # Clear stale cache/data for this batch so a rerun can't be falsely
            # certified "complete" by leftover files from a previous run.
            out_path.unlink(missing_ok=True)
            out_path.with_suffix(".done").unlink(missing_ok=True)
            if part_file is not None:
                part_file.unlink(missing_ok=True)
        else:
            complete = is_job_complete(out_path)  # <-- unchanged, untouched
            if complete and part_file is not None and not part_file.exists():
                logger.warning(
                    "[CACHE MISMATCH] batch %d (%s) marked complete by log but "
                    "part-file %s is missing — rerunning.", idx, job_name, part_file
                )
                complete = False
            if complete:
                skipped += 1
                logger.info("[CACHE SKIP] batch %d (%s) already complete.", idx, job_name)
                continue

        processed += 1
        cmd = cmd_fn(item)
        if process_inline:
            logger.info("[inline] batch %d: %s", idx, job_name)
            result = subprocess.run(cmd, shell=True, text=True, check=False)
            if result.returncode == 0:
                out_path.with_suffix(".done").touch()
            else:
                logger.warning("batch %d failed (rc=%d)", idx, result.returncode)
        else:
            # shlex.quote so commands that contain their own single quotes survive the --wrap
            slurm_cmd = f"sbatch {slurm_opts} -J {job_name} -o {out_path} --wrap={shlex.quote(cmd)}"
            result = subprocess.run(slurm_cmd, shell=True, text=True, check=False)
            if result.returncode == 0:
                logger.info("Submitted batch %d: %s", idx, job_name)
            else:
                logger.warning("sbatch failed for batch %d", idx)
    return processed, skipped


def chunk_row_batches(n_total: int, batch_size: int) -> list[tuple[int, int]]:
    """Split `range(n_total)` into inclusive (i1, i2) index batches of `batch_size` rows."""
    return [(i, min(i + batch_size - 1, n_total - 1)) for i in range(0, n_total, batch_size)]


def chunk_list(items: list, batch_size: int) -> list[list]:
    """Split a list into consecutive chunks of at most `batch_size` items."""
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def create_catb(dl1_path, output_path):
    """
    Extracts catB tables from a DL1 file and saves them in the structure
    expected by lstchain_dl1ab. Written to a temporary file and renamed when
    complete, so an interrupted call never leaves a partial output behind.
    """
    import tables
    from ctapipe.io import read_table, write_table

    tmp_path = output_path + ".tmp"
    with tables.open_file(dl1_path, 'r') as f_in:
        with tables.open_file(tmp_path, 'w') as f_out:
            # Create the /tel_1 group required by the script
            f_out.create_group("/", "tel_1")
            
            # Map the internal monitoring tables
            for name in ['calibration', 'pedestal', 'flatfield']:
                data = read_table(f_in, f"/dl1/monitoring/telescope/catB/{name}")
                write_table(data, f_out, f"/tel_1/{name}")
    os.replace(tmp_path, output_path)

    print(f"CatB file created at: {output_path}")
    return output_path

# =============================================================================
# JSON helpers
# =============================================================================


def modify_json_data(target_dict: dict, change_dict: dict) -> dict:
    """Recursively update `target_dict` in place with values from `change_dict`."""
    for key, value in change_dict.items():
        if isinstance(value, dict):
            target_dict.setdefault(key, {})
            modify_json_data(target_dict[key], value)
        else:
            target_dict[key] = value
    return target_dict


def write_json_file(data, output_file) -> None:
    """Write JSON data to a file, pretty-printed."""
    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)


# =============================================================================
# Stats and fit helpers
# =============================================================================

def calc_light_yield(p0_fit, p1_fit, sigma_p0_fit, sigma_p1_fit, p0_ref):
    """Light yield from the cosmics intensity-spectrum power-law fit,
    LY = (p0 / p0_ref) ** (-1 / (1 + p1)), with its error propagated linearly
    from the (assumed uncorrelated) uncertainties on p0 and p1.

    Parameters:
    p0_fit, sigma_p0_fit : fitted rate normalisation (e.g. rate at 422 p.e.) and its error
    p1_fit, sigma_p1_fit : fitted spectral index and its error
    p0_ref               : reference normalisation (LY = 1)

    Returns: (ly, delta_ly)
    """
    ratio = p0_fit / p0_ref
    power_factor = -1 / (1 + p1_fit)
    ly = ratio ** power_factor

    dly_dp0 = -ly / ((1 + p1_fit) * p0_fit)
    dly_dp1 = ly * np.log(ratio) / (1 + p1_fit) ** 2

    # The datacheck does not store the p0-p1 covariance, so it can't be included here.
    # p0 is the rate at the 422 p.e. pivot, which keeps that correlation small.
    delta_ly = np.sqrt(dly_dp0 ** 2 * sigma_p0_fit ** 2 + dly_dp1 ** 2 * sigma_p1_fit ** 2)
    return ly, delta_ly


def weighted_mean(x, w):
    """NaN-safe weighted mean; falls back to a plain nanmean if weights are unusable."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    good = ~(np.isnan(x) | np.isnan(w))
    if good.sum() == 0 or np.nansum(w[good]) <= 0:
        return np.nanmean(x)
    return np.average(x[good], weights=w[good])


def circular_weighted_mean_deg(angle_deg, w):
    """Weighted mean of angles in degrees, in [0, 360) -- correct across the 0/360 wrap."""
    a = np.deg2rad(np.asarray(angle_deg, dtype=float))
    w = np.asarray(w, dtype=float)
    good = np.isfinite(a) & np.isfinite(w)
    if not good.any():
        return np.nan
    return np.rad2deg(np.arctan2(np.sum(w[good] * np.sin(a[good])), np.sum(w[good] * np.cos(a[good])))) % 360


def fit_drdi(x, y, y_err, *, min_value=None, max_value=None, trim_edges=False, min_points=3):
    """Straight-line fit: y = p0 + p1*x. Nothing implicit here -- `x` is used
    exactly as given (no cumsum, no re-derived axis). It must already be the
    x-axis you plan to evaluate/plot the fit against, e.g. real elapsed
    wall-clock time in seconds.

    Which points are used:
      1. x and y must both be finite.
      2. If min_value/max_value are given, y must fall within [min_value,
         max_value] -- this is the *only* outlier rejection: an explicit,
         inspectable range cut, nothing fancier.
      3. If trim_edges=True and more than min_points points survive steps
         1-2, the first and last of those points are also dropped from the
         fit itself (kept in `good`, just not used to compute p0/p1).

    Weighting -- kept binary on purpose, no partial/imputed weighting:
      - If EVERY surviving point has a finite, positive y_err: weighted
        least squares. If the scatter is larger than the errors
        (chi2/ndf > 1), the covariance is inflated by chi2/ndf (PDG scale
        factor), so u_p0/u_p1 are never smaller than the real scatter allows.
        chi2/pvalue are kept unscaled: they still tell how well a line with
        these errors describes the data.
      - Otherwise (any point missing an error, e.g. an upstream error
        column that's all-NaN): plain unweighted least squares. u_p0/u_p1
        still come out finite, just derived from scatter around the line
        rather than from errors you don't have yet.

    Returns: p0, p1, u_p0, u_p1, chi2, pvalue, ndf, error_flag, cov
    `cov` is the 2x2 covariance matrix of (p0, p1).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_err = np.asarray(y_err, dtype=float)

    good = np.isfinite(x) & np.isfinite(y)
    if min_value is not None:
        good &= y >= min_value
    if max_value is not None:
        good &= y <= max_value

    fit_mask = good.copy()
    if trim_edges:
        idx_good = np.flatnonzero(fit_mask)
        if len(idx_good) > min_points:
            fit_mask[idx_good[0]] = False
            fit_mask[idx_good[-1]] = False

    xf, yf, ef = x[fit_mask], y[fit_mask], y_err[fit_mask]
    n = len(xf)
    nan_cov = np.full((2, 2), np.nan)
    if n <= 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n, True, nan_cov

    weighted = np.isfinite(ef).all() and (ef > 0).all()
    ndf = n - 2
    try:
        if weighted:
            # w = 1/sigma is what np.polyfit expects; cov='unscaled' keeps the
            # covariance on the absolute scale set by the given errors.
            (p1, p0), cov = np.polyfit(xf, yf, 1, w=1.0 / ef, cov='unscaled')
            chi2_val = float(np.sum(((yf - (p0 + p1 * xf)) / ef) ** 2))
            pval = 1 - chi2.cdf(chi2_val, ndf)
            cov = cov * max(1.0, chi2_val / ndf)
        else:
            # No (or incomplete) error info -> plain unweighted OLS (covariance
            # from the scatter). chi2/pval aren't meaningful without real
            # uncertainties, so leave them NaN.
            (p1, p0), cov = np.polyfit(xf, yf, 1, cov=True)
            chi2_val, pval = np.nan, np.nan
        cov = cov[::-1, ::-1]  # polyfit gives (p1, p0) order -> (p0, p1)
        u_p0, u_p1 = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
        return p0, p1, u_p0, u_p1, chi2_val, pval, ndf, False, cov
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n, True, nan_cov


def straight_line(x, intercept, slope):
    return intercept + slope * x


def group_constant_values(t, dur, y, ye, span_singles=False):
    """Collapse consecutive subruns sharing the same (value, error) into one plot point.

    Some quantities (notably LY_b3) are computed as averages over groups of subruns, so the
    table repeats one value over N subruns. Each such block is returned as a single point at
    the block centre, with an x half-width covering all its subruns (block = [first start,
    last start + last duration]).

    A block made of a single subrun (i.e. real subrunwise values) is by default returned as a plain
    point: x = its start time, x half-width = 0. With span_singles=True it is treated as any other
    block (centre and half-width of its own duration).

    t   : start time of each subrun [s]
    dur : duration of each subrun [s] (or None)
    y, ye : value and its error per subrun
    Returns (x_center, x_halfwidth, y, yerr) as numpy arrays, one entry per block.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ye = np.asarray(ye, dtype=float)
    dur = np.zeros_like(t) if dur is None else np.nan_to_num(np.asarray(dur, dtype=float))

    same = np.zeros(len(y), dtype=bool)
    same[1:] = (np.isclose(y[1:], y[:-1], rtol=0, atol=1e-12, equal_nan=True)
                & np.isclose(ye[1:], ye[:-1], rtol=0, atol=1e-12, equal_nan=True))
    block = np.cumsum(~same)

    xc, xh, yy, yye = [], [], [], []
    for b in np.unique(block):
        m = block == b
        if m.sum() == 1 and not span_singles:
            xc.append(t[m][0]); xh.append(0.0)
        else:
            start, end = t[m].min(), (t[m] + dur[m]).max()
            xc.append((start + end) / 2); xh.append((end - start) / 2)
        yy.append(y[m][0]); yye.append(ye[m][0])
    return np.array(xc), np.array(xh), np.array(yy), np.array(yye)


# ──────────────────────────────────────────────────────────────────────────
# Automatic run-quality metrics (used by 2_data_sel.ipynb)
# ──────────────────────────────────────────────────────────────────────────
def _rolling_median(x, window):
    if window <= 1:
        return np.asarray(x, dtype=float)
    return pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()


def ly_fit_quality(tab, row, source, *, rel_err_max=0.05, sys_floor=0.01,
                   pull_clip=3.0, smooth_window=None, trim_edges=None, min_pts_scatter=5,
                   partial_group_frac=0.75):
    """How well does the stored straight-line fit describe the subrun-wise LY of ONE run?

    `tab`: the subrun rows of the run (flat table); `row`: its run-wise row (holds
    `{source}_fit_p0/p1`). Uses exactly the points the upstream fit used (LY_b3: one
    point per group of subruns; LY_i: subruns with the first/last one dropped) and the
    same x-axis (seconds since the first subrun). Nothing is re-fitted.

    Why not the plain chi2/ndf?  (1) Quoted errors underestimate the real scatter (median
    LY_i chi2/ndf ~ 2), so a fixed chi2/ndf limit is badly calibrated; (2) a point with a
    huge error bar (e.g. the short last LY_b3 group) has ~0 weight, so a wild point
    passes with chi2/ndf < 1; (3) a single isolated outlier among 150 subruns blows up
    chi2/ndf while being harmless for the line. So here:
      * "reliable" points only: relative error <= `rel_err_max` (junk tail points out);
        for LY_b3 the last group is also left out when it averages fewer than
        `partial_group_frac` x the typical number of subruns (a short tail group is
        legitimately noisier; the same reason LY_i drops its edge subruns);
      * `dev_max`   = max |data - fit| / fit of the (rolling-median smoothed) residual:
                       the size of the worst SUSTAINED deviation (step / dip), scale-free
                       and independent of the quoted errors. Isolated outliers are
                       suppressed by the smoothing (`smooth_window` subruns; 1 for LY_b3
                       whose points are already group averages, 7 for LY_i);
      * `scatter`   = 1.4826*MAD of the relative residual (robust noise level);
      * `chi2_red`  = chi2/ndf with a systematic floor `sys_floor`*y added in quadrature to
                       the errors and pulls clipped at `pull_clip` sigma (robust chi2/ndf).
    Returns a dict of floats (NaN when not computable).
    """
    out = dict(n_pts=0, n_unreliable=0, dev_max=np.nan, scatter=np.nan, chi2_red=np.nan)
    p0, p1 = row.get(f"{source}_fit_p0", np.nan), row.get(f"{source}_fit_p1", np.nan)
    if not (np.isfinite(p0) and np.isfinite(p1)):
        return out
    if smooth_window is None:
        smooth_window = 1 if source == "ly_b3" else 7
    if trim_edges is None:
        trim_edges = source == "ly_i"           # mirrors the upstream fit

    tab = tab.sort_values("subrun")
    t_all = (pd.to_datetime(tab["time"]) - pd.to_datetime(tab["time"]).min()).dt.total_seconds().to_numpy()
    y = tab[source].to_numpy(dtype=float)
    e = tab[f"{source}_err"].to_numpy(dtype=float)
    if source == "ly_b3" and "ly_b3_subrun_ini" in tab.columns:
        d = pd.DataFrame({"k": tab["ly_b3_subrun_ini"].to_numpy(), "t": t_all, "y": y, "e": e}).dropna(subset=["k", "y"])
        d = d.groupby("k").agg(t=("t", "mean"), y=("y", "first"), e=("e", "first"), n=("y", "size"))
        t, y, e = d["t"].to_numpy(), d["y"].to_numpy(), d["e"].to_numpy()
        partial = np.zeros(len(d), dtype=bool)
        if len(d) > 2 and d["n"].iloc[-1] < partial_group_frac * d["n"].median():
            partial[-1] = True
    else:
        m = np.isfinite(y)
        t, y, e = t_all[m], y[m], e[m]
        partial = np.zeros(len(t), dtype=bool)
    if trim_edges and len(t) > 3:
        t, y, e, partial = t[1:-1], y[1:-1], e[1:-1], partial[1:-1]

    fit = p0 + p1 * t
    ok = np.isfinite(y) & np.isfinite(fit) & (np.abs(fit) > 0)
    rel_err = np.where(ok, e / np.where(y != 0, y, np.nan), np.nan)
    reliable = ok & ~partial & (np.isnan(rel_err) | (rel_err <= rel_err_max))    # no error given -> keep
    out["n_pts"] = int(reliable.sum())
    out["n_unreliable"] = int((ok & ~reliable).sum())
    if reliable.sum() < 2:
        return out

    rel = ((y - fit) / fit)[reliable]
    out["dev_max"] = float(np.abs(_rolling_median(rel, smooth_window)).max())
    if len(rel) >= min_pts_scatter:
        out["scatter"] = float(1.4826 * np.median(np.abs(rel - np.median(rel))))
    ndf = len(rel) - 2
    if ndf > 0:
        sig = np.sqrt(np.nan_to_num(e[reliable]) ** 2 + (sys_floor * y[reliable]) ** 2)
        pull = np.clip((y[reliable] - fit[reliable]) / sig, -pull_clip, pull_clip)
        out["chi2_red"] = float(np.sum(pull ** 2) / ndf)
    return out


def rate_stability(tab, col="ZD_corrected_cosmics_rate_at_422_pe", smooth_window=7, min_pts=8):
    """LY-independent stability probe: the ZD-corrected cosmic rate within ONE run.
    Returns `rate_sust` (largest |rolling-median rate / run median - 1|: sustained dip or
    jump, e.g. a cloud passing; isolated glitches are suppressed) and `rate_drift`
    (|linear trend| x run length / median: slow monotonic drift)."""
    out = dict(rate_sust=np.nan, rate_drift=np.nan)
    if col not in tab.columns:
        return out
    tab = tab.sort_values("subrun")
    t = (pd.to_datetime(tab["time"]) - pd.to_datetime(tab["time"]).min()).dt.total_seconds().to_numpy()
    r = tab[col].to_numpy(dtype=float)
    m = np.isfinite(r) & np.isfinite(t)
    if m.sum() < min_pts:
        return out
    t, r = t[m], r[m]
    med = np.median(r)
    if not med > 0:
        return out
    out["rate_sust"] = float(np.abs(_rolling_median(r / med - 1.0, smooth_window)).max())
    slope = np.polyfit(t, r, 1)[0]
    out["rate_drift"] = float(abs(slope) * (t.max() - t.min()) / med)
    return out
