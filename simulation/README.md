# NP2SLS + Grid baselines (clean reproduction)

This folder contains a minimal, self-contained reproduction pipeline that:

1. Simulates the **baseline/parametric grid** methods and writes:
   - `grid_pct.pkl`
   - `grid_diff.pkl`
2. Simulates **NP2SLS** and writes:
   - `np2sls_pct.pkl`
   - `np2sls_diff.pkl`
3. Creates the **three final figures**:
   - `cate_pct_bin_np2sls.png`
   - `cate_pct_cont_np2sls.png`
   - `cate_diff_A2_np2sls.png`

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

- Default settings match the originals used for the attached plots:
  - `N = 1000`, `n_sims = 500`, `seed = 20251017`, `mnar_scale = 2.0`.
- `np2sls_policy.py` is *pure data* (the final hyperparameter policies).
- If you want to reduce runtime for testing, lower `n_sims` in `run_grid.py` and `run_np2sls.py`.
