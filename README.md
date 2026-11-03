# cherenkov-corrections

Pipeline (run in order): `1_create_dcheck` -> `2_data_sel` -> `3_correct_data` -> `4_analysis`.

- `config.py`: shared paths
- `utils.py`: helpers used by the notebooks
- `script_datachecks.py`, `lst1_mongodb_tcu.py`: SLURM/MongoDB helpers for notebook 1
- `script_crab_lc.py`: SLURM helper for `tests/test_crab_all_lc.ipynb`
- `data/`: inputs/outputs (mostly git-ignored); `_old/`: archived, untouched
