"""Run-wise Crab light curve over the full LST-1 Crab sample.

Called from tests/test_crab_all_lc.ipynb as `python script_crab_lc.py <function> <args...>`
(same convention as script_datachecks.py), usually through SLURM:

* copy_dl3      : sequentially copy the onsite DL3 files listed in the runs table to a local
                  directory and build the HDU/obs index files there.
* reduce_runs   : for a batch of runs, build the ON/OFF spectrum dataset (cached as FITS) and
                  fit the run-wise flux in one energy band, writing one ECSV part-file per batch.
                  Other bands can be fitted later from the cached datasets (only the fit is redone).
"""
import os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

# ── Analysis configuration (kept identical to 4_analysis.ipynb) ─────────────
SOURCE_COORD = SkyCoord(83.63308, 22.01450, unit="deg")  # Crab (SIMBAD)
E_RECO_MIN, E_RECO_MAX, E_RECO_BINS = 0.1, 20, 4    # TeV, bins per decade
E_TRUE_MIN, E_TRUE_MAX, E_TRUE_BINS = 0.05, 40, 6   # TeV, bins per decade
N_OFF_REGIONS = 1
AEFF_PERCENT  = 5
E_LC_MIN, E_LC_MAX = 1.26, 12.56  # TeV, default LC band (nominal, see snap_band)


def copy_dl3(runs_csv, dst_dir, index_tool=None):
    """Copy every `dl3_src` of `runs_csv` into `dst_dir`, one file at a time.
    Files already present with the same size are skipped, so the job can be resubmitted."""
    df = pd.read_csv(runs_csv)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    n_copied = n_skipped = n_missing = 0
    t0 = time.time()
    for i, src in enumerate(df["dl3_src"]):
        src = Path(src)
        dst = dst_dir / src.name
        if not src.exists():
            print(f"[{i+1}/{len(df)}] MISSING source {src}", flush=True)
            n_missing += 1
            continue
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            n_skipped += 1
            continue
        # per-job temporary name, so two concurrent copies never share (and rename) the same file
        tmp = dst.with_name(f"{dst.name}.part.{os.environ.get('SLURM_JOB_ID', os.getpid())}")
        shutil.copy2(src, tmp)
        tmp.rename(dst)  # atomic, so an interrupted copy never looks complete
        n_copied += 1
        print(f"[{i+1}/{len(df)}] copied {src.name}  ({time.time()-t0:.0f} s)", flush=True)

    print(f"copied: {n_copied}  already there: {n_skipped}  missing source: {n_missing}", flush=True)

    if index_tool is not None:
        print("Creating DL3 index files...", flush=True)
        subprocess.run(
            [index_tool, "--input-dl3-dir", str(dst_dir), "--file-pattern", "dl3*.fits", "--overwrite"],
            check=True,
        )
    print("Finished", flush=True)


def reco_energy_edges():
    """Reconstructed-energy bin edges of the reduced datasets [TeV]."""
    from gammapy.maps import MapAxis
    return MapAxis.from_energy_bounds(
        E_RECO_MIN, E_RECO_MAX, nbin=E_RECO_BINS, per_decade=True, unit="TeV", name="energy",
    ).edges.to_value("TeV")


def snap_band(e_min, e_max):
    """Band actually used by the LightCurveEstimator: it does not interpolate, each requested edge
    is moved to the closest (in log) reco-energy bin edge. E.g. 1.26-12.56 TeV -> 1.414-11.77 TeV."""
    edges = reco_energy_edges()
    snap = lambda e: edges[np.argmin(np.abs(np.log(edges / e)))]
    return float(snap(float(e_min))), float(snap(float(e_max)))


def crab_model():
    """Crab reference spectrum (MCP Performance paper), same as 4_analysis.ipynb."""
    from gammapy.modeling.models import LogParabolaSpectralModel
    return LogParabolaSpectralModel(
        amplitude = 3.48e-11 * u.Unit("cm-2 s-1 TeV-1"),
        reference = 1.0 * u.TeV,
        alpha     = 2.49 * u.Unit(""),
        beta      = 0.117 * u.Unit(""),
    )


def crab_integral_flux(e_min, e_max):
    """Integral flux of the Crab reference between e_min and e_max [TeV], in cm-2 s-1."""
    return crab_model().integral(float(e_min) * u.TeV, float(e_max) * u.TeV).to_value("cm-2 s-1")


def _make_reducers():
    from regions import PointSkyRegion
    from gammapy.maps import MapAxis, RegionGeom
    from gammapy.makers import (
        ReflectedRegionsBackgroundMaker, SafeMaskMaker, SpectrumDatasetMaker, WobbleRegionsFinder,
    )
    from gammapy.datasets import SpectrumDataset

    energy_axis = MapAxis.from_energy_bounds(
        E_RECO_MIN, E_RECO_MAX, nbin=E_RECO_BINS, per_decade=True, unit="TeV", name="energy",
    )
    energy_axis_true = MapAxis.from_energy_bounds(
        E_TRUE_MIN, E_TRUE_MAX, nbin=E_TRUE_BINS, per_decade=True, unit="TeV", name="energy_true",
    )
    on_geom = RegionGeom.create(region=PointSkyRegion(center=SOURCE_COORD), axes=[energy_axis])
    maker = SpectrumDatasetMaker(
        containment_correction=False,   # must be False with point-like (RAD_MAX) IRF
        selection=["counts", "exposure", "edisp"],
    )
    maker_bkg       = ReflectedRegionsBackgroundMaker(region_finder=WobbleRegionsFinder(n_off_regions=N_OFF_REGIONS))
    maker_safe_mask = SafeMaskMaker(methods=["aeff-max"], aeff_percent=AEFF_PERCENT)
    dataset_empty   = SpectrumDataset.create(geom=on_geom, energy_axis_true=energy_axis_true)
    return dataset_empty, maker, maker_bkg, maker_safe_mask


def _lc_estimator(e_min=E_LC_MIN, e_max=E_LC_MAX):
    from gammapy.estimators import LightCurveEstimator
    from gammapy.modeling.models import SkyModel

    # Crab reference shape, only amplitude free per run
    lc_spec = crab_model()
    lc_spec.alpha.frozen  = True
    lc_spec.beta.frozen   = True
    lc_spec.amplitude.min = 1e-26
    lc_spec.amplitude.max = 1e-8
    model = SkyModel(spectral_model=lc_spec, name="Crab")

    lc_estimator = LightCurveEstimator(
        energy_edges = [float(e_min), float(e_max)] * u.TeV,
        reoptimize = False,
        selection_optional = "all",
    )
    return model, lc_estimator


def reduce_runs(runs_csv, i1, i2, dl3_dir, datasets_dir, parts_dir, overwrite="False",
                e_min=E_LC_MIN, e_max=E_LC_MAX):
    """Process rows [i1, i2] (inclusive) of `runs_csv`, fitting the flux in [e_min, e_max] TeV.
    The reduced dataset of each run is cached in `datasets_dir`, so re-running only redoes the fit."""
    from gammapy.data import Observation
    from gammapy.datasets import Datasets, SpectrumDatasetOnOff

    i1, i2 = int(i1), int(i2)
    overwrite = overwrite == "True"
    df = pd.read_csv(runs_csv).iloc[i1 : i2 + 1]
    datasets_dir, parts_dir = Path(datasets_dir), Path(parts_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    dataset_empty, maker, maker_bkg, maker_safe_mask = _make_reducers()
    model, lc_estimator = _lc_estimator(e_min, e_max)

    rows = []
    for run, src in zip(df["obs_id"], df["dl3_src"]):
        row = {"obs_id": int(run), "status": "ok"}
        fname_ds = datasets_dir / f"dataset_{run:05d}.fits.gz"
        try:
            if fname_ds.exists() and not overwrite:
                dataset = SpectrumDatasetOnOff.read(fname_ds)
            else:
                obs = Observation.read(Path(dl3_dir) / Path(src).name)
                dataset = maker.run(dataset_empty.copy(name=str(run)), obs)
                dataset = maker_bkg.run(dataset=dataset, observation=obs)
                if dataset.counts_off is None:
                    raise RuntimeError("background estimation failed")
                dataset = maker_safe_mask.run(dataset, obs)
                if dataset.mask_safe.data.mean() == 0.0:
                    raise RuntimeError("safe mask is all False")
                dataset.write(fname_ds, overwrite=True)

            info = dataset.info_dict()
            row.update(
                tstart=dataset.gti.time_start[0].mjd, tstop=dataset.gti.time_stop[-1].mjd,
                livetime_s=info["livetime"].to_value("s"), counts=info["counts"],
                counts_off=info["counts_off"], alpha=info["alpha"], excess=info["excess"],
                sqrt_ts_total=info["sqrt_ts"],
            )

            datasets = Datasets([dataset])
            datasets.models = model.copy(name="Crab")
            lc = lc_estimator.run(datasets).to_table(sed_type="flux", format="lightcurve")
            for col in ["e_min", "e_max", "flux", "flux_err", "flux_errn", "flux_errp", "flux_ul",
                        "sqrt_ts", "ts", "is_ul"]:
                row[col] = float(np.ravel(lc[col])[0])
            print(f"Run {run}: flux = {row['flux']:.3e} +/- {row['flux_err']:.3e} cm-2 s-1", flush=True)
        except Exception as e:
            row["status"] = f"failed: {e}"
            print(f"Run {run}: FAILED ({e})", flush=True)
        rows.append(row)

    out = pd.DataFrame(rows)
    out["status"] = out["status"].astype(str)
    Table.from_pandas(out).write(parts_dir / f"lc_part_{i1:05d}_{i2:05d}.ecsv", overwrite=True)
    print("Finished", flush=True)


if __name__ == "__main__":
    func_name = sys.argv[1]
    func_args = sys.argv[2:]
    globals()[func_name](*func_args)
