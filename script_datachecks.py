import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from datetime import datetime
import pickle, json, sys, os, glob, tables, pymongo
import pandas as pd
from pathlib import Path
import lst1_mongodb_tcu

def get_intensity_cut(fname, run=None, cuts_dir=None):
    from lstchain.reco.utils import get_intensity_cut as lst_get_intensity_cut

    base_name = os.path.basename(fname)
    run_label = f"Run {run}" if run is not None else "Unknown Run"
    
    print(f"--- [{run_label}] Processing started ---", flush=True)
    print(f"[{run_label}] File path: {fname}", flush=True)

    try:
        print(f"[{run_label}] Attempting to read 'intensity' column from HDF5...", flush=True)
        dl2_df = pd.read_hdf(fname, key="/dl2/event/telescope/parameters/LST_LSTCam", columns=["intensity"])
        print(f"[{run_label}] Successfully loaded {len(dl2_df):,} events into data frame.", flush=True)
        
        print(f"[{run_label}] Computing intensity cut value via lstchain...", flush=True)
        cut_value = lst_get_intensity_cut(dl2_df)
        int_cut = cut_value
        print(f"[{run_label}] Success! Calculated intensity cut: {int_cut}", flush=True)
        
    except KeyError:
        print(f"[{run_label}] [SKIPPED] Critical key missing in HDF5 file.", flush=True)
        int_cut = np.nan
    except Exception as e:
        print(f"[{run_label}] [ERROR] Process failed with exception: {e}", flush=True)
        int_cut = np.nan

    # Save to text file if running in batch mode
    if run is not None and cuts_dir is not None:
        save_path = Path(cuts_dir, f"{run}.txt")
        print(f"[{run_label}] Exporting result to text file: {save_path}", flush=True)
        save_path.write_text(str(int_cut))
        print(f"[{run_label}] Text file saved successfully.", flush=True)
        
    print(f"--- [{run_label}] Processing finished ---\n", flush=True)
    return int_cut

def query_psf_batch(tstart_iso, tstop_iso, var_name, out_file):
    print(f"--- [Query] Starting {var_name} from {tstart_iso} to {tstop_iso} ---", flush=True)

    try:
        os.makedirs(os.path.dirname(out_file), exist_ok=True)  # <-- fixes Errno 2

        tstart = datetime.fromisoformat(tstart_iso)
        tstop  = datetime.fromisoformat(tstop_iso)
        print(f"[Query] Connecting to MongoDB at lst101-int:27017...", flush=True)
        client = pymongo.MongoClient("lst101-int:27017")

        print(f"[Query] Fetching data for {var_name}...", flush=True)
        out = lst1_mongodb_tcu.get_entries(client, var_name, astropy_time=False, tstart=tstart, tstop=tstop)
        client.close()

        dates, values = out["time"], out["value"]

        print(f"[Query] Writing {len(values)} entries to {out_file}...", flush=True)
        with open(out_file, "w") as f:
            for t, v in zip(dates, values):
                f.write(f"{pd.Timestamp(t).isoformat()},{v}\n")
        print(f"[Query] Successfully wrote data to {os.path.basename(out_file)}", flush=True)

        print("Finished", flush=True)

    except Exception as e:
        print(f"[Query] [ERROR] Failed to query or write data: {e}", flush=True)
        sys.exit(1)   # <-- non-zero exit: inline mode won't touch .done,
                       #     and this line never prints "Finished" anyway


# def get_and_write_intensities(im, iM, fname, lengroups=100):
#     im, iM = int(im), int(iM)
#     str_dchecks = "datacheck_"
#     dl1_root = "/fefs/aswg/data/real/DL1/*/v0.*/tailcut84/"
#     main_name = f"{str_dchecks}dl1_LST-1.Run?????"

#     total_dl1a_runwise = np.sort(glob.glob(dl1_root + "*/" + f"{main_name}.h5") + glob.glob(dl1_root + f"{main_name}.h5"))

#     counts, intensity_points = [], []
#     tab = tables.open_file(total_dl1a_runwise[0])
#     _bin_edges = tab.root.dl1datacheck.histogram_binning.col("hist_intensity")[0]
#     tab.close()

#     binning = list((_bin_edges[1:] + _bin_edges[:-1]) / 2)

#     for i, srun_dcheck in enumerate(total_dl1a_runwise[im:iM]):
#         if i % 10 == 0:
#             print(f"Analysing... {i:3}/{lengroups}")
#         tab = tables.open_file(srun_dcheck)
#         for inte, time  in zip(tab.root.dl1datacheck.cosmics.col("hist_intensity"),
#                                tab.root.dl1datacheck.cosmics.col("elapsed_time")):
#             counts += list(np.array(inte) / time)
#             intensity_points += binning
#         tab.close()

#     print("Writing...")
#     with open(fname, "wb") as f:
#         pickle.dump([intensity_points, counts], f, pickle.HIGHEST_PROTOCOL)
#     print("Finished\n")


def write_ws_run_relation(init, end, fname_dcheck_flat, fname_ws_reduced, fname_ws_run_relation):
    """
    Matches datacheck subruns to the nearest Weather Station (WS) entries.
    """
    init, end = int(init), int(end)

    # 1. Read datacheck flat table (now Parquet, not Pickle)
    # We only load the columns we need to save memory in the SLURM worker
    df_dcheck = pd.read_parquet(
        fname_dcheck_flat, 
        columns=["obs_id", "subrun", "time"]
    )
    
    # Slice the dataframe for the specific SLURM batch
    df_batch = df_dcheck.iloc[init : end + 1]

    # 2. Read WS reduced data
    with open(fname_ws_reduced, "rb") as f:
        df_ws, dates_ws = pickle.load(f)

    dates_ws = np.asarray(dates_ws, dtype="datetime64[ns]")
    keep = ~np.isnat(dates_ws)
    dates_ws, ws_index = dates_ws[keep], df_ws.index[keep]
    order = np.argsort(dates_ws, kind="stable")
    dates_ws, ws_index = dates_ws[order], ws_index[order]
    maxdate_ws = dates_ws[-1]

    print(f"Iterating over batch [{init}:{end}] ({len(df_batch)} rows)...")
    run = df_batch["obs_id"].to_numpy()
    srun = df_batch["subrun"].to_numpy()
    targets = df_batch["time"].to_numpy(dtype="datetime64[ns]")

    # 3. Nearest WS time per subrun via binary search (O(log M) instead of a full
    #    argmin over all M WS rows per subrun). Ties go to the earlier entry, as before.
    if len(dates_ws) == 1:
        idx = np.zeros(len(targets), dtype=int)
    else:
        right = np.clip(np.searchsorted(dates_ws, targets), 1, len(dates_ws) - 1)
        left = right - 1
        d_left = np.abs(targets - dates_ws[left])
        d_right = np.abs(dates_ws[right] - targets)
        idx = np.where(d_left <= d_right, left, right)

    ws_entry = [
        np.nan if t > maxdate_ws else str(ws_index[i])
        for t, i in zip(targets, idx)
    ]

    print("Writing...")
    with open(fname_ws_run_relation, "a") as f:
        for r, s, e in zip(run, srun, ws_entry):
            f.write(f"{r}-{s},{e}\n")
    print("Finished\n")


if __name__ == "__main__":
    func_name = sys.argv[1]
    func_args = sys.argv[2:]
    globals()[func_name](*func_args)