"""NP2SLS simulations (percent bias + difference).
Run: python run_np2sls.py
Writes: np2sls_pct.pkl, np2sls_diff.pkl
"""


from __future__ import annotations

import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import np2sls_core as core
from np2sls_policy import POLICY_DIFF_N1000, POLICY_PCT_N1000



# Settings

N = 1000
N_SIMS = 500
SEED = 20251017
MNAR_SCALE = 2.0
N_JOBS = 8

WEIGHT_PROJ_WMIN_DEFAULT = 1.0

OUT_PCT = "np2sls_pct.pkl"
OUT_DIFF = "np2sls_diff.pkl"



# Helpers

def _hp(step2_cfg: dict, out_cfg: dict) -> core.HyperParams:
    step2 = core.Step2HP(
        J=int(step2_cfg["J"]),
        J_w=int(step2_cfg.get("J_w", 1)),
        B=float(step2_cfg["B"]),
        bw_mult=float(step2_cfg["bw_mult"]),
        lam_spline_h=float(step2_cfg.get("lam_spline_h", 0.0)),
        pi_min=float(step2_cfg.get("pi_min", 1e-3)),
        penalty_order=int(step2_cfg.get("penalty_order", 2)),
        bin_z_eval=str(step2_cfg.get("bin_z_eval", "uniform")),
        bin_h_method=str(step2_cfg.get("bin_h_method", "local_linear")),
        wproj_wmin=step2_cfg.get("wproj_wmin"),
    )
    out = core.OutcomeHP(lam_outcome=float(out_cfg["lam_outcome"]))
    return core.HyperParams(step2=step2, outcome=out)


def _cate_hat(data: dict, design: core.Design, hp: core.HyperParams) -> float:
    Xo, To, Yo = data["X_obs"], data["T_obs"], data["Y_obs"]
    RX, RT, RY = data["RX"], data["RT"], data["RY"]

    cc = (RX == 1) & (RT == 1) & (RY == 1) & np.isfinite(Xo) & np.isfinite(To) & np.isfinite(Yo)

    if design.dag == "A1":
        w = np.ones(int(np.sum(cc)), float)
        return float(core.cate_from_data(Xo[cc], To[cc], Yo[cc], w, design, hp.outcome))

    model = core.fit_step2_model(data, design, hp.step2)
    w_raw, cc2 = core.compute_weights_raw(model, data, design)

    wmin = float(WEIGHT_PROJ_WMIN_DEFAULT if hp.step2.wproj_wmin is None else hp.step2.wproj_wmin)
    w = core.project_weights(w_raw, cc2, pi_min=hp.step2.pi_min, wmin=wmin)

    return float(core.cate_from_data(Xo[cc2], To[cc2], Yo[cc2], w[cc2], design, hp.outcome))


def _one_sim(args) -> float:
    seed, design, hp, dgp, metric = args
    data = core.simulate_dataset(design, N=N, seed=int(seed), dgp=dgp)
    cate_tr = float(core.true_cate(design, dgp))
    cate_hat = _cate_hat(data, design, hp)

    if metric == "pct_bias":
        return float(100.0 * (cate_hat - cate_tr) / cate_tr)
    return float(cate_hat - cate_tr)


def _run_policy(policy: dict, dgp: core.DGP, metric: str) -> dict:
    results = {
        "meta": {"N": N, "n_sims": N_SIMS, "seed": SEED, "mnar_scale": float(dgp.mnar_scale), "metric": metric},
        "bias": {},
    }
    base_seed = int(SEED) + 11

    if int(N_JOBS) <= 1:
        for (dag, xtype, ttype, ytype), cfg in policy.items():
            design = core.Design(dag=dag, xtype=xtype, ttype=ttype, ytype=ytype)
            hp = _hp(cfg["step2"], cfg["outcome"])
            out = [_one_sim((base_seed + k, design, hp, dgp, metric)) for k in range(int(N_SIMS))]
            arr = np.asarray(out, float)
            results["bias"][(dag, xtype, ttype, ytype)] = arr[np.isfinite(arr)]
        return results

    with ProcessPoolExecutor(max_workers=int(N_JOBS)) as ex:
        for (dag, xtype, ttype, ytype), cfg in policy.items():
            design = core.Design(dag=dag, xtype=xtype, ttype=ttype, ytype=ytype)
            hp = _hp(cfg["step2"], cfg["outcome"])
            tasks = [(base_seed + k, design, hp, dgp, metric) for k in range(int(N_SIMS))]
            arr = np.asarray(list(ex.map(_one_sim, tasks)), float)
            results["bias"][(dag, xtype, ttype, ytype)] = arr[np.isfinite(arr)]

    return results



# Run

def main() -> None:
    dgp_alt = core.DGP(
        mnar_scale=float(MNAR_SCALE),
        beta_t_bin=1.1,
        beta_tx_bin=0.5,
        beta_t_cont=1.0,
        beta_tx_cont=0.5,
    )
    pct = _run_policy(POLICY_PCT_N1000, dgp_alt, metric="pct_bias")

    dgp_null = core.DGP(mnar_scale=float(MNAR_SCALE))
    diff = _run_policy(POLICY_DIFF_N1000, dgp_null, metric="cate_diff")

    with open(OUT_PCT, "wb") as f:
        pickle.dump(pct, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT_DIFF, "wb") as f:
        pickle.dump(diff, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        main()