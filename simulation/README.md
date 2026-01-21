# Simulation

## Quick start

From this directory:

```bash
python make_all.py
```

That single command produces all 4 `.pkl` files and all 3 `.png` figures.

## Individual steps

```bash
python run_grid.py      # -> grid_pct.pkl, grid_diff.pkl
python run_np2sls.py    # -> np2sls_pct.pkl, np2sls_diff.pkl
python plot_figures.py  # -> the three PNGs (reads the four PKLs)
```

## Notes

- `np2sls_policy.py` is *pure data* (the final hyperparameter policies).
- If you want to reduce runtime for testing, lower `n_sims` in `run_grid.py` and `run_np2sls.py`.
