"""Paths shared by all the notebooks (1_create_dcheck -> 4_analysis), so they can't drift apart."""
from pathlib import Path

ROOT          = Path(__file__).resolve().parent
ROOT_DATA     = ROOT / "data"
DCHECK_DIR    = ROOT_DATA / "datachecks"
SLURM_OUT_DIR = ROOT_DATA / "slurm_output"

# Outputs of notebook 1, inputs of notebooks 2-4
FNAME_DCHECK_FLAT_SRUNWISE = DCHECK_DIR / "datachecks_flat.parquet"
FNAME_DCHECK_FLAT_RUNWISE  = DCHECK_DIR / "datachecks_flat_runwise.parquet"
