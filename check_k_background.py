"""
Transfer exponent k of the light scaling on the Crab data, split by event origin.

Question (notebook 5, section 8.1): the data give k_E ~ 0.6 for the reconstructed energy,
the gamma-only MC gives ~0.95. Is the data k diluted by background (hadrons) that the
notebook-4 transfer (16.3) does not separate from gamma-like events?

Same event-matched transfer as notebook 4 (16.3): DL2scale1 (reference) vs DL2scaled,
matched by event_id, per-run median ratios, k = slope of ln(ratio) vs ln(scale applied).
The only addition is the event origin, from the reconstructed direction:
  ALL : every event (the notebook-4 sample)
  ON  : within THETA_CUT of the Crab (signal + background)
  OFF : within THETA_CUT of the wobble OFF position (1 OFF region, mirror of the ON
        region with respect to the pointing), i.e. background only
Gammaness cut GH_LIST is applied on the reference production (scale1), as in notebook 4.

Check 1: k_OFF vs k_ON vs k_ALL  (background response vs source response).
Check 2: k vs the gammaness cut.

Outputs: data/tmp/k_bkg_runs/run_<obs_id>.parquet (one per run), data/tmp/k_background_check.parquet
(merged cache), data/tmp/k_background_check_summary.csv, plots/k_background_check.png

The two DL2 productions are ~220 GB, so the per-run step is I/O bound. Run it as a SLURM array
(one run per task) and then the summary on the login node:
    sbatch check_k_background.sh          # per-run step, writes data/tmp/k_bkg_runs/
    python3 check_k_background.py         # merges the per-run files, fits k, makes the plot
    python3 check_k_background.py --run 21816   # per-run step for a single run (what each task does)
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tables
import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from scipy import stats
import matplotlib.pyplot as plt

REPO_DIR = "/fefs/aswg/workspace/juan.jimenez/lstreco/cherenkov-corrections"
os.chdir(REPO_DIR)

# ── Configuration ───────────────────────────────────────────────────────────
DL3_PROD      = "/fefs/aswg/workspace/juan.jimenez/data/real/mono/Crab/v0.12.0/Gamma/prod_standard"
DL2_REF_DIR   = os.path.join(DL3_PROD, "DL2scale1")
DL2_SCA_DIR   = os.path.join(DL3_PROD, "DL2scaled")
DL2_NODE      = "/dl2/event/telescope/parameters/LST_LSTCam"
TRANSFER_CACHE = Path("./data/tmp/scaling_transfer.parquet")   # notebook 4 (runs and scale per run)
OUT_CACHE      = Path("./data/tmp/k_background_check.parquet")
RUN_DIR        = Path("./data/tmp/k_bkg_runs")                  # per-run results (SLURM tasks)
PLOTS          = Path("plots")
CRAB_RA, CRAB_DEC = 83.6324, 22.0174          # deg, as in notebook 4 (SkyCoord.from_name("Crab"))
LST_LOC   = dict(lat=28.761792, lon=-17.890529, height=2200.0)   # LST-1
THETA_CUT = 0.1                                # deg, ON radius (notebook 4, THETA_CUT)
GH_LIST   = [0.3, 0.5, 0.7, 0.9]
INT_RANGE = (200, 5000)                        # p.e., as in notebook 4 (16.3)
MIN_EVENTS = 30                                # per run and sample, as in notebook 5
READ_CHUNK = 1_000_000                         # rows per read: keeps memory ~0.5 GB per chunk
SAMPLES   = ["ALL", "ON", "OFF"]

COLS = ["event_id", "intensity", "reco_energy", "gammaness", "reco_alt", "reco_az",
        "alt_tel", "az_tel", "dragon_time"]


def read_dl2(path):
    """Only the needed columns, read in row chunks (the full table is ~2.5 GB in memory)."""
    out = {c: [] for c in COLS}
    with tables.open_file(path) as f:
        t = f.get_node(DL2_NODE)
        for start in range(0, t.nrows, READ_CHUNK):
            a = t.read(start, min(start + READ_CHUNK, t.nrows))
            for c in COLS:
                out[c].append(np.array(a[c]))
            del a
    return pd.DataFrame({c: np.concatenate(v) for c, v in out.items()})


def haversine_deg(alt1, az1, alt2, az2):
    """Angular distance [deg] between horizontal directions [rad] (same formula as notebook 5)."""
    h = np.sin((alt2 - alt1) / 2)**2 + np.cos(alt1) * np.cos(alt2) * np.sin((az2 - az1) / 2)**2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def crab_altaz(dragon_time, n_grid=50):
    """Crab alt/az [rad] at each event time. The astropy transform is evaluated on a grid of
    n_grid times spanning the run and linearly interpolated (the Crab moves < 0.5 deg per run)."""
    loc = EarthLocation(lat=LST_LOC["lat"] * u.deg, lon=LST_LOC["lon"] * u.deg, height=LST_LOC["height"] * u.m)
    c = SkyCoord(ra=CRAB_RA * u.deg, dec=CRAB_DEC * u.deg, frame="icrs")
    t0, t1 = float(np.min(dragon_time)), float(np.max(dragon_time))
    tg = np.linspace(t0, max(t1, t0 + 1.0), n_grid)
    aa = c.transform_to(AltAz(obstime=Time(tg, format="unix"), location=loc))
    alt_g = aa.alt.to_value("rad")
    az_g = np.unwrap(aa.az.to_value("rad"))
    alt = np.interp(dragon_time, tg, alt_g)
    az = np.interp(dragon_time, tg, az_g) % (2 * np.pi)
    return alt, az


def event_origin(df):
    """theta to the Crab and to the wobble OFF position (1 OFF region = 180 deg rotation about the pointing)."""
    calt, caz = crab_altaz(df["dragon_time"].values)
    palt, paz = df["alt_tel"].values, df["az_tel"].values
    dalt = calt - palt
    daz = np.angle(np.exp(1j * (caz - paz)))              # wrapped to [-pi, pi)
    oalt, oaz = palt - dalt, paz - daz
    ralt, raz = df["reco_alt"].values, df["reco_az"].values
    th_on = haversine_deg(ralt, raz, calt, caz)
    th_off = haversine_deg(ralt, raz, oalt, oaz)
    return th_on, th_off


def run_one(obs_id):
    name = f"dl2_LST-1.Run{obs_id:05d}.h5"
    a = read_dl2(os.path.join(DL2_REF_DIR, name))
    b = read_dl2(os.path.join(DL2_SCA_DIR, name))
    th_on, th_off = event_origin(a)
    a = a.assign(th_on=th_on, th_off=th_off)
    m = a.merge(b[["event_id", "intensity", "reco_energy"]], on="event_id", suffixes=("_1", "_s"))
    rows = []
    for samp in SAMPLES:
        if samp == "ALL":
            in_samp = np.ones(len(m), bool)
        elif samp == "ON":
            in_samp = m["th_on"].values < THETA_CUT
        else:
            in_samp = m["th_off"].values < THETA_CUT
        for gh in GH_LIST:
            s = in_samp & (m["gammaness"].values > gh)
            hi = s & m["intensity_1"].between(*INT_RANGE).values
            r = {"obs_id": obs_id, "sample": samp, "gh": gh,
                 "n_ref": int(s.sum()), "n_hi": int(hi.sum())}
            if hi.sum() >= MIN_EVENTS:
                r["ratio_E"] = float(np.median(m["reco_energy_s"].values[hi] / m["reco_energy_1"].values[hi]))
                r["ratio_I"] = float(np.median(m["intensity_s"].values[hi] / m["intensity_1"].values[hi]))
            rows.append(r)
    return pd.DataFrame(rows)


def fit_k(df, col):
    """ln(ratio) = c + k ln(scale): slope k, its error and the offset at scale 1 [%]."""
    d = df.dropna(subset=[col])
    if len(d) < 3:
        return np.nan, np.nan, np.nan
    f = stats.linregress(np.log(d["scale_applied"]), np.log(d[col]))
    return f.slope, f.stderr, 100 * (np.exp(f.intercept) - 1)


def main():
    tr = pd.read_parquet(TRANSFER_CACHE)[["obs_id", "scale_applied", "reco_energy_ratio", "intensity_ratio"]]
    obs_ids = sorted(int(o) for o in tr["obs_id"])
    print(f"{len(obs_ids)} runs from the notebook-4 transfer cache")

    files = {int(f.stem.split("_")[1]): f for f in RUN_DIR.glob("run_*.parquet")}
    missing = [o for o in obs_ids if o not in files]
    if missing:
        print(f"WARNING: {len(missing)} runs have no per-run result (failed or not yet run): {missing}")
        print("         Re-run them with `sbatch check_k_background.sh` (finished runs are skipped).")
    res = pd.concat([pd.read_parquet(files[o]) for o in obs_ids if o in files], ignore_index=True)
    res.to_parquet(OUT_CACHE)
    print(f"Merged {res['obs_id'].nunique()} runs -> {OUT_CACHE}")

    res = res.merge(tr, on="obs_id")
    res = res.rename(columns={"reco_energy_ratio": "E_nb4", "intensity_ratio": "I_nb4"})

    # Sanity: the ALL / gh 0.5 sample must reproduce notebook 4 (small differences: scaled-side gammaness cut)
    chk = res[(res["sample"] == "ALL") & (res["gh"] == 0.5)].set_index("obs_id")
    print(f"Sanity, ALL gh>0.5 per-run E ratio vs notebook 4: median |diff| = "
          f"{np.nanmedian(np.abs(chk['ratio_E'] - chk['E_nb4'])):.4f}")

    rows = []
    for (samp, gh), d in res.groupby(["sample", "gh"]):
        kE, eE, oE = fit_k(d, "ratio_E")
        kI, eI, oI = fit_k(d, "ratio_I")
        rows.append({"sample": samp, "gh": gh, "n_runs": int(d["ratio_E"].notna().sum()),
                     "events_ref_per_run": float(d["n_ref"].median()),
                     "k_E": kE, "err_E": eE, "offset_E_%": oE,
                     "k_I": kI, "err_I": eI})
    K = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nTransfer exponent k (data), by event origin and gammaness cut on scale1")
    print(K.round(3).to_string(index=False))
    K.to_csv(Path("data/tmp") / "k_background_check_summary.csv", index=False)

    PLOTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {"ALL": "k", "ON": "C0", "OFF": "C3"}
    for samp in SAMPLES:
        d = K[K["sample"] == samp]
        ax[0].errorbar(d["gh"], d["k_E"], yerr=d["err_E"], fmt="o-", color=colors[samp], capsize=3,
                       label=f"{samp}")
        ax[1].errorbar(d["gh"], d["k_I"], yerr=d["err_I"], fmt="o-", color=colors[samp], capsize=3,
                       label=f"{samp}")
    for a_, lab, ref in [(ax[0], "k_E", 0.60), (ax[1], "k_I", 0.93)]:
        a_.axhline(1, color="0.5", ls="--", lw=1)
        a_.axhline(ref, color="C1", ls=":", lw=1, label=f"data (notebook 4) {ref}")
        a_.set(xlabel="gammaness cut on scale1", ylabel=lab, ylim=(0.2, 1.3))
        a_.grid(alpha=0.3); a_.legend(fontsize=8)
    ax[0].set_title("Reconstructed energy")
    ax[1].set_title("Intensity")
    plt.tight_layout()
    fig.savefig(PLOTS / "k_background_check.png", dpi=120, bbox_inches="tight")
    print(f"\nFigure: {(PLOTS / 'k_background_check.png').resolve()}")


def run_task(obs_id):
    """Per-run step (one SLURM task): writes RUN_DIR/run_<obs_id>.parquet, skipped if it exists."""
    out = RUN_DIR / f"run_{obs_id}.parquet"
    if out.exists():
        print(f"run {obs_id}: already done")
        return
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    df = run_one(obs_id)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(out)                       # atomic: a half-written file never counts as done
    print(f"run {obs_id}: done, {len(df)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, help="per-run step for this obs_id")
    ap.add_argument("--task-index", type=int, help="per-run step for the N-th run of the transfer cache")
    args = ap.parse_args()
    if args.run is not None:
        run_task(args.run)
    elif args.task_index is not None:
        ids = sorted(int(o) for o in pd.read_parquet(TRANSFER_CACHE)["obs_id"])
        run_task(ids[args.task_index])
    else:
        main()
