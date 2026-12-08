# Reproduction code

Zuo and Yang, *Identification and estimation of the conditional average treatment effect with
nonignorable missing covariates, treatment, and outcome*.

The code is in Python (3.10 or newer). Install the packages with
`pip install -r requirements.txt`.

## Tables and figures from the stored results

```bash
cd simulation/code
python make_tables.py                      # Table 2, Figure 3, Tables S1-S3
python identification.py                   # Figures S1-S3
python misspecification.py --figure-only   # Figure S4
cd ../../njcs
python run_njcs.py --figures-only          # Figures 4-5
```

The tables and figures are written to `Tab/`.

## Recomputing everything

```bash
bash run_all.sh 8        # 8 parallel processes
```

This takes about 260 core-hours.

## Contents

- `simulation/`: code and stored results of the simulation study (Sections 5 and S5) and of
  the examples in Section S1
- `njcs/`: data, code and stored results of the NJCS analysis (Section 6)
- `Tab/`: tables and figures

## NJCS data

`njcs/Jobcorpdata.csv` has one row per applicant: `Z` program assignment, `M` credential
attainment (the treatment), `Y` earnings in the fourth year after randomization, on an annual
scale (the analysis uses weekly earnings), `x1`-`x7` gender, age group, race, parenthood,
arrest history, education and prior earnings, and `R_m`, `R_y` the response indicators of `M`
and `Y`. A missing covariate value is coded 2 for `x5`, 4 for `x6` and 5 for `x7`.
