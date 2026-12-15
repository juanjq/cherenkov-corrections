"""Paths shared by all the notebooks (1_create_dcheck -> 4_analysis), so they can't drift apart."""
from pathlib import Path

ROOT          = Path(__file__).resolve().parent
ROOT_DATA     = ROOT / "data"
DCHECK_DIR    = ROOT_DATA / "datachecks"
SLURM_OUT_DIR = ROOT_DATA / "slurm_output"

# Outputs of notebook 1, inputs of notebooks 2-4
FNAME_DCHECK_FLAT_SRUNWISE = DCHECK_DIR / "datachecks_flat.parquet"
FNAME_DCHECK_FLAT_RUNWISE  = DCHECK_DIR / "datachecks_flat_runwise.parquet"

# Output of notebook 2 (automatic run selection), input of notebooks 3-7
SELECTION_DIR       = ROOT_DATA / "selection"
FNAME_SELECTED_RUNS = SELECTION_DIR / "selected_runs.csv"
FNAME_QC_REPORT     = SELECTION_DIR / "qc_report.csv"


def load_selected_runs(exclude=(), as_table=False):
    """obs_ids (sorted ints) of the runs accepted by the automatic selection of notebook 2.

    This is the single source of truth for 'which runs to use': never copy the list into a notebook,
    re-run notebook 2 instead. `exclude` drops extra obs_ids; `as_table=True` returns the whole CSV."""
    import pandas as pd
    if not FNAME_SELECTED_RUNS.exists():
        raise FileNotFoundError(f"{FNAME_SELECTED_RUNS} not found: run 2_data_sel.ipynb first")
    table = pd.read_csv(FNAME_SELECTED_RUNS)
    table = table[~table["obs_id"].isin(set(map(int, exclude)))]
    if as_table:
        return table.reset_index(drop=True)
    return sorted(int(o) for o in table["obs_id"])
