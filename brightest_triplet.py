"""Brightest-triplet (B3) light yield, computed from the DL1 images.

B3 of an event = mean charge of the 3 brightest *touching* pixels that survived the image cleaning
(`image_mask`). Any connected triplet has a pixel touching the other two (path a-c-b or triangle), so
B3 = max over pixels c of (q_c + two largest neighbour charges) / 3, with the pixels outside the
mask set to -inf. Events with no such triplet in the cleaned image (e.g. 2-pixel images) are dropped.

Method (reverse-engineered from the table of the colleague, see 0_brightest_triplet.ipynb, where
every constant below was checked against it):
1. Per subrun: histogram of B3 of the cosmic events (event_type 32) with
   leakage_intensity_width_2 < 0.15, in 99 log bins from 1 to 5e4 p.e.
2. Groups of up to 10 consecutive subruns are stacked: dR/dI = counts / sum(elapsed_time) / bin width
   [Hz / p.e.], with Poisson errors.
3. Power law A (I / I0)^k fitted (chi2, scipy curve_fit) on bins 41..51, I0 = centre of bin 46.
4. ZD correction to cos(ZD) = 1 (cos ZD = plain mean over the group's subruns):
       k_ZA = k + P_k(cos ZD),   A_ZA = A / P_A(cos ZD)
5. Cleaning-level correction: A_corr = A_ZA + offset[tailcut] (0 for tailcut84).
6. LY = (A_corr / A_REF) ** (-1 / (1 + k_ZA)), error propagated from A and k (uncorrelated).

The CLI is the SLURM worker:  python brightest_triplet.py compute <manifest.jsonl> <first> <n>
processes lines first..first+n-1 of the manifest (one line = one block of subruns of one run).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# ── Histogram definition ──────────────────────────────────────────────────────
EDGES = np.geomspace(1.0, 5e4, 100)          # 99 bins, the binning of the reference table
SUBDIV = 4                                   # stored hist is SUBDIV x finer (rebinnable to EDGES)
EDGES_FINE = np.geomspace(1.0, 5e4, (len(EDGES) - 1) * SUBDIV + 1)
CENTERS = np.sqrt(EDGES[1:] * EDGES[:-1])
WIDTHS = np.diff(EDGES)

# ── Event selection ───────────────────────────────────────────────────────────
EVENT_TYPE_COSMICS = 32
LEAKAGE2_MAX = 0.15

# ── Spectrum fit / LY constants ───────────────────────────────────────────────
GROUP_SIZE = 10                              # subruns stacked per spectrum
PL_FIT_BINS = slice(41, 52)                  # bins 41..51 (both included)
PIVOT_BIN = 46
PIVOT = CENTERS[PIVOT_BIN]                   # ~161.3 p.e.
# polyfit-style coefficients (highest power first), argument cos(ZD); P_k(1) = 0, P_A(1) = 1
ZA_SLOPE_POLY = np.array([0.78596226, -4.39987783, 7.76730971, -4.79104077, 0.63764663])
ZA_AMPL_POLY = np.array([12.386553960696341, -38.14115577446065, 47.09845595028941,
                         -30.75414553879106, 11.812041472141964, -1.4017500698759915])
TAILCUT_AMPL_OFFSET = {"tailcut84": 0.0, "tailcut1005": -0.00119463, "tailcut1206": -0.00406213,
                       "tailcut1407": -0.00539883, "tailcut1608": -0.0078451}
A_REF = 0.11845927

CODE_VERSION = "b3-v1"                       # stored in every output; bump if step 1 changes
TAILCUT_RE = r"/(tailcut\d+)/"               # the tailcut is read from the DL1 path


# =============================================================================
# Step 1 - per-event B3 and per-subrun histograms
# =============================================================================

def pixel_neighbors(pix_x, pix_y, max_neighbors: int = 6) -> np.ndarray:
    """(npix, max_neighbors) neighbour indices of a hexagonal camera, padded with `npix`.
    Neighbours = pixels closer than 1.4 x the minimum pixel spacing."""
    from scipy.spatial import cKDTree
    xy = np.column_stack([np.asarray(pix_x, float), np.asarray(pix_y, float)])
    npix = len(xy)
    tree = cKDTree(xy)
    dmin = tree.query(xy, k=2)[0][:, 1].min()
    neigh = np.full((npix, max_neighbors), npix, dtype=np.int64)
    fill = np.zeros(npix, dtype=int)
    for i, j in tree.query_pairs(1.4 * dmin, output_type="ndarray"):
        neigh[i, fill[i]] = j; fill[i] += 1
        neigh[j, fill[j]] = i; fill[j] += 1
    if fill.max() > max_neighbors:
        raise ValueError(f"a pixel has {fill.max()} neighbours")
    return neigh


def brightest_triplet(images: np.ndarray, neigh: np.ndarray) -> np.ndarray:
    """B3 [p.e.] of each image (n_events, npix): max_c (q_c + top-2 neighbour charges) / 3.
    Pixels set to -inf can't be part of a triplet; -inf is returned if no triplet exists."""
    n, npix = images.shape
    pad = np.concatenate([images, np.full((n, 1), -np.inf, images.dtype)], axis=1)
    m1 = np.full((n, npix), -np.inf, images.dtype)
    m2 = np.full((n, npix), -np.inf, images.dtype)
    for j in range(neigh.shape[1]):                      # running top-2 over the neighbours
        v = pad[:, neigh[:, j]]
        m2 = np.maximum(m2, np.minimum(m1, v))
        m1 = np.maximum(m1, v)
    return (images + m1 + m2).max(axis=1) / 3.0


def subrun_histograms(dl1_path, chunk: int = 4000) -> dict:
    """B3 histograms (fine binning EDGES_FINE) of one DL1 subrun file.
    Returns counts for the cosmics passing the leakage cut ('hist_sel') and for all cosmics
    ('hist_all'), both from the cleaned image, plus event counts ('n_sel' = events in hist_sel)."""
    import tables
    with tables.open_file(str(dl1_path)) as h:
        geom = h.root.configuration.instrument.telescope.camera.geometry_0.read()
        neigh = pixel_neighbors(geom["pix_x"], geom["pix_y"])
        par = h.root.dl1.event.telescope.parameters.LST_LSTCam
        img_tab = h.root.dl1.event.telescope.image.LST_LSTCam
        if par.nrows != img_tab.nrows:
            raise ValueError(f"parameters ({par.nrows}) and images ({img_tab.nrows}) differ in length")
        evt = par.read(field="event_type")
        lk2 = par.read(field="leakage_intensity_width_2")
        is_cosmic = evt == EVENT_TYPE_COSMICS
        sel = is_cosmic & (lk2 < LEAKAGE2_MAX)          # NaN leakage -> rejected

        hist_sel = np.zeros(len(EDGES_FINE) - 1, np.int64)
        hist_all = np.zeros(len(EDGES_FINE) - 1, np.int64)
        for start in range(0, img_tab.nrows, chunk):
            stop = min(start + chunk, img_tab.nrows)
            m = is_cosmic[start:stop]
            if not m.any():
                continue
            rows = img_tab.read(start, stop)[m]
            images = np.where(rows["image_mask"], rows["image"], -np.inf).astype(np.float32)
            b3 = brightest_triplet(images, neigh)
            ok = np.isfinite(b3)                         # no triplet in the cleaned image -> dropped
            hist_all += np.histogram(b3[ok], EDGES_FINE)[0]
            hist_sel += np.histogram(b3[ok & sel[start:stop][m]], EDGES_FINE)[0]
    return {"hist_sel": hist_sel, "hist_all": hist_all, "n_events": int(len(evt)),
            "n_cosmics": int(is_cosmic.sum()), "n_sel": int(hist_sel.sum())}


def rebin(hist_fine: np.ndarray) -> np.ndarray:
    """Fine histogram(s) (..., 99*SUBDIV) -> the 99 reference bins."""
    h = np.asarray(hist_fine)
    return h.reshape(*h.shape[:-1], len(EDGES) - 1, SUBDIV).sum(-1)


# =============================================================================
# Steps 2-6 - spectrum, fit, corrections, light yield
# =============================================================================

def spectrum(counts: np.ndarray, livetime_s: float):
    """dR/dI [Hz/p.e.] and its Poisson error from summed counts (99 bins) and live time."""
    counts = np.asarray(counts, float)
    return counts / livetime_s / WIDTHS, np.sqrt(counts) / livetime_s / WIDTHS


def fit_power_law(y: np.ndarray, yerr: np.ndarray) -> dict:
    """chi2 fit of A (I / PIVOT)^k on PL_FIT_BINS. NaNs if impossible (empty bins)."""
    from scipy.optimize import curve_fit
    from scipy.stats import chi2 as chi2_dist
    out = dict(pl_ampl=np.nan, pl_slope=np.nan, pl_ampl_err=np.nan, pl_slope_err=np.nan,
               pl_chi2=np.nan, pl_ndf=np.nan, pl_p_value=np.nan)
    x, yy, ee = CENTERS[PL_FIT_BINS], y[PL_FIT_BINS], yerr[PL_FIT_BINS]
    if not (np.all(ee > 0) and np.all(np.isfinite(yy))):
        return out
    f = lambda x, a, k: a * (x / PIVOT) ** k
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, c = curve_fit(f, x, yy, sigma=ee, absolute_sigma=True, p0=[y[PIVOT_BIN], -2.4])
    except (RuntimeError, ValueError):
        return out
    chi2 = float(np.sum(((yy - f(x, *p)) / ee) ** 2))
    ndf = len(x) - 2
    out.update(pl_ampl=p[0], pl_slope=p[1], pl_ampl_err=np.sqrt(c[0, 0]), pl_slope_err=np.sqrt(c[1, 1]),
               pl_chi2=chi2, pl_ndf=ndf, pl_p_value=chi2_dist.sf(chi2, ndf))
    return out


def correct_and_light_yield(ampl, slope, ampl_err, slope_err, cos_zd, tailcut):
    """ZD + cleaning corrections and LY (vectorised). Returns dict of arrays."""
    ampl, slope = np.asarray(ampl, float), np.asarray(slope, float)
    ampl_err, slope_err = np.asarray(ampl_err, float), np.asarray(slope_err, float)
    pa = np.polyval(ZA_AMPL_POLY, np.asarray(cos_zd, float))
    slope_c = slope + np.polyval(ZA_SLOPE_POLY, np.asarray(cos_zd, float))
    ampl_za = ampl / pa
    ampl_err_c = ampl_err / pa
    offset = np.array([TAILCUT_AMPL_OFFSET.get(str(t), np.nan) for t in np.atleast_1d(tailcut)])
    ampl_c = ampl_za + (offset if np.ndim(ampl) else offset[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = ampl_c / A_REF
        ly = ratio ** (-1.0 / (1.0 + slope_c))
        d_a = -ly / ((1.0 + slope_c) * ampl_c)
        d_k = ly * np.log(ratio) / (1.0 + slope_c) ** 2
        ly_err = np.sqrt((d_a * ampl_err_c) ** 2 + (d_k * slope_err) ** 2)
    return dict(pl_ampl_ZAcorr=ampl_za, pl_ampl_corr=ampl_c, pl_slope_corr=slope_c,
                pl_ampl_err_corr=ampl_err_c, pl_ly=ly, pl_ly_err=ly_err)


def group_ids(subruns: np.ndarray, size: int = GROUP_SIZE) -> np.ndarray:
    """Group of each subrun: blocks [0..9], [10..19], ... (the grouping of the reference table)."""
    return np.asarray(subruns) // size


# =============================================================================
# SLURM worker
# =============================================================================

def block_output_path(out_dir, run: int, block: int) -> Path:
    return Path(out_dir) / f"{run // 100:03d}xx" / f"b3_Run{run:05d}.{block:03d}.npz"


def compute_block(task: dict) -> None:
    """One manifest line: {"run", "block", "out", "subruns": [...], "files": [...]}.
    Writes one npz with one row per subrun. A subrun that fails gets status != 'ok' (and zero
    counts); the file is still written so the notebook can tell 'failed' from 'not run'."""
    run, out = task["run"], Path(task["out"])
    n = len(task["subruns"])
    nb = len(EDGES_FINE) - 1
    res = dict(subrun=np.array(task["subruns"], np.int32), hist_sel=np.zeros((n, nb), np.int32),
               hist_all=np.zeros((n, nb), np.int32), n_events=np.zeros(n, np.int64),
               n_cosmics=np.zeros(n, np.int64), n_sel=np.zeros(n, np.int64),
               status=np.array(["not_run"] * n, dtype="U200"), dl1_fname=np.array(task["files"], dtype="U300"),
               dl1_mtime=np.zeros(n, np.int64))
    for i, (sr, fn) in enumerate(zip(task["subruns"], task["files"])):
        t0 = time.time()
        try:
            res["dl1_mtime"][i] = os.stat(fn).st_mtime_ns
            r = subrun_histograms(fn)
            for k in ("hist_sel", "hist_all", "n_events", "n_cosmics", "n_sel"):
                res[k][i] = r[k]
            res["status"][i] = "ok"
            print(f"Run {run}.{sr:04d}: {r['n_sel']:,}/{r['n_events']:,} events  {time.time() - t0:.1f} s",
                  flush=True)
        except Exception as e:  # keep going with the other subruns
            res["status"][i] = f"error: {type(e).__name__}: {e}"[:200]
            print(f"Run {run}.{sr:04d}: FAILED {type(e).__name__}: {e}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, run=run, block=task["block"], code_version=CODE_VERSION,
                        edges_fine=EDGES_FINE, **res)
    os.replace(tmp, out)                      # atomic: a half-written file is never seen


# =============================================================================
# Pipeline helpers used by the notebook: what to run, submission, gathering, LY per group
# =============================================================================

def _tailcut_of(path) -> str | None:
    m = re.search(TAILCUT_RE, str(path))
    return m.group(1) if m else None


def _files_signature(files) -> str:
    import hashlib
    return hashlib.md5("\n".join(map(str, files)).encode()).hexdigest()


def expected_blocks(df_subruns, out_dir) -> list[dict]:
    """One task per (run, group of GROUP_SIZE subruns) from a table with obs_id, subrun,
    dl1_srunwise_fname. Each task is one manifest line, and one output file."""
    d = df_subruns.dropna(subset=["dl1_srunwise_fname"]).sort_values(["obs_id", "subrun"])
    d = d.assign(block=group_ids(d["subrun"]))
    tasks = []
    for (run, block), g in d.groupby(["obs_id", "block"], sort=True):
        files = [str(f) for f in g["dl1_srunwise_fname"]]
        tasks.append({"run": int(run), "block": int(block),
                      "out": str(block_output_path(out_dir, int(run), int(block))),
                      "subruns": [int(s) for s in g["subrun"]], "files": files,
                      "sig": _files_signature(files)})
    return tasks


def _read_block(path: Path) -> dict:
    """Summary of one output file: group-summed 99-bin counts of the ok subruns + bookkeeping."""
    with np.load(path) as z:
        ok = z["status"] == "ok"
        return {"out": str(path), "mtime_ns": path.stat().st_mtime_ns, "obs_id": int(z["run"]),
                "block": int(z["block"]), "code_version": str(z["code_version"]),
                "sig": _files_signature(z["dl1_fname"]),
                "subruns": z["subrun"].tolist(), "subruns_ok": z["subrun"][ok].tolist(),
                "n_subruns": int(len(ok)), "n_subruns_ok": int(ok.sum()),
                "errors": "; ".join(sorted(set(z["status"][~ok].tolist()))),
                "tailcut_path": _tailcut_of(z["dl1_fname"][0]),
                "n_events": int(z["n_events"][ok].sum()), "n_cosmics": int(z["n_cosmics"][ok].sum()),
                "n_sel": int(z["n_sel"][ok].sum()),
                "counts": rebin(z["hist_sel"][ok].sum(0)).astype(np.int64).tolist(),
                "counts_all": rebin(z["hist_all"][ok].sum(0)).astype(np.int64).tolist()}


def update_index(out_dir, index_path) -> "pd.DataFrame":
    """Incremental index of all output files (re-reads only new or modified ones)."""
    import pandas as pd
    out_dir, index_path = Path(out_dir), Path(index_path)
    old = pd.read_parquet(index_path) if index_path.exists() else pd.DataFrame(columns=["out", "mtime_ns"])
    known = dict(zip(old["out"], old["mtime_ns"]))
    on_disk = {}
    for sub in sorted(out_dir.glob("*xx")):
        with os.scandir(sub) as it:
            for e in it:
                if e.name.endswith(".npz") and ".tmp" not in e.name:
                    on_disk[e.path] = e.stat().st_mtime_ns
    new = [p for p, m in on_disk.items() if known.get(p) != m]
    rows = []
    for i, p in enumerate(new, 1):
        if i % 500 == 0 or i == len(new):
            print(f"  reading output {i:,}/{len(new):,}", end="\r")
        try:
            rows.append(_read_block(Path(p)))
        except Exception as e:                   # truncated / unreadable -> recomputed
            print(f"\n  [WARN] unreadable {p}: {e}")
    keep = old[old["out"].isin(on_disk) & ~old["out"].isin(new)]
    idx = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True) if rows else keep.reset_index(drop=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    idx.to_parquet(index_path)
    print(f"\nIndex: {len(idx):,} output files ({len(new):,} (re)read now)")
    return idx


def pending_tasks(tasks: list[dict], index, retry_failed: bool = True) -> list[dict]:
    """Tasks without an up-to-date output: missing, other DL1 files, other code version,
    or (retry_failed) with failed subruns."""
    done = {r.out: r for r in index.itertuples()} if len(index) else {}
    out = []
    for t in tasks:
        r = done.get(t["out"])
        if (r is None or r.sig != t["sig"] or r.code_version != CODE_VERSION
                or (retry_failed and r.n_subruns_ok < r.n_subruns)):
            out.append(t)
    return out


def write_manifest(tasks: list[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps({k: t[k] for k in ("run", "block", "out", "subruns", "files")}) + "\n")
    return path


def submit_arrays(manifest, n_tasks: int, *, blocks_per_job: int, max_concurrent: int, log_dir,
                  job_name: str = "b3", slurm_opts: str = "-p short --mem=4000",
                  max_array: int = 5000, dry_run: bool = False) -> list[str]:
    """Submit the manifest as SLURM job arrays: each array element runs `blocks_per_job` lines;
    several arrays if more than `max_array` elements are needed. Returns the sbatch commands."""
    import shlex, subprocess
    script = Path(__file__).resolve()
    log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    n_elem = -(-n_tasks // blocks_per_job)
    cmds = []
    for a, first_elem in enumerate(range(0, n_elem, max_array)):
        m = min(max_array, n_elem - first_elem)
        first_line = first_elem * blocks_per_job
        wrap = f"python -W ignore {script} compute {manifest} {first_line} {blocks_per_job}"
        cmd = (f"sbatch {slurm_opts} -J {job_name} --array=0-{m - 1}%{max_concurrent} "
               f"-o {log_dir}/{Path(manifest).stem}_{a}_%a.out --wrap={shlex.quote(wrap)}")
        cmds.append(cmd)
        if not dry_run:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            print(r.stdout.strip() or r.stderr.strip())
    return cmds


def group_light_yield(index, df_subruns) -> "pd.DataFrame":
    """One row per group (output file): stacked spectrum of its ok subruns, PL fit, corrections, LY.
    `df_subruns` (datacheck table) gives elapsed_time and zd [deg] of every subrun."""
    import pandas as pd
    meta = df_subruns.set_index(["obs_id", "subrun"])[["elapsed_time", "zd"]]
    rows = []
    for i, r in enumerate(index.itertuples(), 1):
        if i % 2000 == 0 or i == len(index):
            print(f"  fitting group {i:,}/{len(index):,}", end="\r")
        keys = [(r.obs_id, s) for s in r.subruns_ok]
        m = meta.reindex(keys)
        livetime = m["elapsed_time"].sum()
        cos_zd = np.cos(np.radians(m["zd"])).mean()
        out = {"obs_id": r.obs_id, "subrun_ini": min(r.subruns), "subrun_end": max(r.subruns),
               "n_subruns": r.n_subruns, "n_subruns_ok": r.n_subruns_ok, "livetime": livetime,
               "cos_zenith": cos_zd, "tailcut": r.tailcut_path, "n_sel": r.n_sel}
        if r.n_subruns_ok and livetime > 0:
            y, e = spectrum(np.asarray(r.counts), livetime)
            out.update(fit_power_law(y, e))
        rows.append(out)
    print()
    tab = pd.DataFrame(rows)
    if "pl_ampl" not in tab:
        return tab
    corr = correct_and_light_yield(tab["pl_ampl"], tab["pl_slope"], tab["pl_ampl_err"], tab["pl_slope_err"],
                                   tab["cos_zenith"], tab["tailcut"])
    for k, v in corr.items():
        tab[k] = v
    return tab.sort_values(["obs_id", "subrun_ini"], ignore_index=True)


def main(argv):
    if len(argv) != 5 or argv[1] != "compute":
        sys.exit("usage: python brightest_triplet.py compute <manifest.jsonl> <first_line> <n_lines>")
    manifest, first, n = Path(argv[2]), int(argv[3]), int(argv[4])
    # SLURM array: line offset = first + SLURM_ARRAY_TASK_ID * n
    first += int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) * n
    with open(manifest) as f:
        lines = f.readlines()[first:first + n]
    for line in lines:
        compute_block(json.loads(line))
    print("Finished", flush=True)


if __name__ == "__main__":
    main(sys.argv)
