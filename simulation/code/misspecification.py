"""Para (full) with a misspecified model (Section S5.3, Figure S4).

    python misspecification.py --n-sims 1000 --n-jobs 8   # simulate, then draw Figure S4
    python misspecification.py --figure-only               # Figure S4 from the stored results
"""

import run_simulation as rs  # imported before numpy, so each worker process uses one thread

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm

import fit
from dgp import DGP, TARGET_RESPONSE_RATE, Design, _calibrate_intercept, expit, true_cate
from figstyle import GRID, INK, ORANGE, TAB_DIR, pyplot, save

XTYPE, TTYPE, YTYPE = "cont", "bin", "bin"           # design C/B/B
X_VALUES = (-1.0, 0.0, 1.0)
DAGS = ("A1", "A2", "A3")
METHODS = ("Para", "Para (full)")
SEED = 20251115
OUTPUT = "misspec.csv.gz"
FIELDS = ["dag", "component", "amount", "rep", "method", "x", "true", "estimate"]
DEPARTURES = {            # component: (amounts, axis label)
    "P(X)": (tuple(np.linspace(0, 2, 9)), "Skewness of $X$"),
    "P(T | X)": (tuple(np.linspace(0, 1, 9)), r"Coefficient of $(X{-}\mu_X)^2$"),
    "P(R^X | X, T)": (tuple(np.linspace(0, 1, 9)), r"Coefficient of ${-}(X{-}\mu_X)^2$"),
    "P(R^T | X, T, R^X)": (tuple(np.linspace(0, 2, 9)), r"Coefficient of $XT$"),
}
TITLES = {"P(X)": r"$\mathbb{P}(X)$", "P(T | X)": r"$\mathbb{P}(T\mid X)$",
          "P(R^X | X, T)": r"$\mathbb{P}(R^X\mid X,T)$",
          "P(R^T | X, T, R^X)": r"$\mathbb{P}(R^T\mid X,T,R^X)$"}


def points():
    """(component, amount) of every fit: all models correct first, then each departure."""
    return [("none", 0.0)] + [(comp, float(a)) for comp, (amounts, _) in DEPARTURES.items()
                              for a in amounts if a > 0]


def _respond(eta, u):
    return (u < expit(eta + _calibrate_intercept(eta, TARGET_RESPONSE_RATE))).astype(int)


def simulate(dag, component, amount, u, dgp=DGP()):
    """Design C/B/B with one component departing by amount, from the random numbers u."""
    a = float(amount)
    ux, ut, uy, urx, urt, ury = u
    if component == "P(X)" and a > 0:
        k = 4.0 / a ** 2                                    # gamma shape with skewness a
        X = dgp.mu_x + dgp.sigma_x * (gamma.ppf(ux, k) - k) / np.sqrt(k)
    else:
        X = dgp.mu_x + dgp.sigma_x * norm.ppf(ux)

    eta_t = dgp.alpha0_bin + dgp.alpha_x * X
    if component == "P(T | X)":
        eta_t = eta_t + a * (X - dgp.mu_x) ** 2
    T = (ut < expit(eta_t)).astype(float)
    eta_y = dgp.beta0_bin + dgp.beta_t_bin * T + dgp.beta_x_bin * X + dgp.beta_tx_bin * T * X
    Y = (uy < expit(eta_y)).astype(float)

    eta_rx = dgp.gamma0_cont + dgp.gamma_x_cont * X + dgp.gamma_t_cont * T
    if component == "P(R^X | X, T)":
        eta_rx = eta_rx - a * (X - dgp.mu_x) ** 2
    RX = _respond(eta_rx, urx)
    eta_rt = dgp.eta0_bin + dgp.eta_x_bin * X + dgp.eta_t_bin * T + dgp.eta_r * RX
    if component == "P(R^T | X, T, R^X)":
        eta_rt = eta_rt + a * X * T
    RT = _respond(eta_rt, urt)
    eta_ry = dgp.phi0_bin + dgp.phi_rx * RX + dgp.phi_rt * RT
    if dag == "A1":
        eta_ry = eta_ry + dgp.phi_x_bin * X + dgp.phi_t_bin * T
    elif dag == "A2":
        eta_ry = eta_ry + dgp.phi_x_bin * X + dgp.phi_y_bin * Y
    else:
        eta_ry = eta_ry + dgp.phi_t_bin * T + dgp.phi_y_bin * Y
    RY = _respond(eta_ry, ury)

    X_obs, T_obs, Y_obs = X.copy(), T.copy(), Y.copy()
    X_obs[RX == 0] = np.nan
    T_obs[RT == 0] = np.nan
    Y_obs[RY == 0] = np.nan
    return {"X": X, "T": T, "Y": Y, "X_obs": X_obs, "T_obs": T_obs, "Y_obs": Y_obs,
            "RX": RX, "RT": RT, "RY": RY}


def build_tasks(n_sims, n_obs):
    """One task per assumption and replicate."""
    return [(dag, rep, seed, int(n_obs)) for d, dag in enumerate(DAGS)
            for rep, seed in enumerate(rs.replicate_seeds(SEED, (d,), n_sims))]


def one_replicate(task):
    """Para and Para (full) at every point of one assumption on one replicate."""
    dag, rep, seed, n_obs = task
    u = np.random.default_rng(int(seed)).random((6, n_obs))  # the same for every point
    truth = [true_cate(Design(dag, XTYPE, TTYPE, YTYPE, x_ref=x), DGP()) for x in X_VALUES]
    rows = []
    for comp, a in points():
        est = fit.fit_methods(simulate(dag, comp, a, u), dag, XTYPE, TTYPE, YTYPE, X_VALUES,
                              METHODS)
        for m in METHODS:
            for j, x in enumerate(X_VALUES):
                rows.append({"dag": dag, "component": comp, "amount": a, "rep": rep,
                             "method": m, "x": x, "true": truth[j],
                             "estimate": float(est[m][j])})
    return rows


# Figure S4

def summarize(df):
    """Monte Carlo percent bias, its standard error and the number of estimates at each point."""
    base = df[df["component"] == "none"]
    parts = [df[df["component"] != "none"]]
    parts += [base.assign(component=comp) for comp in DEPARTURES]
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(["dag", "component", "amount", "method", "x"])
    out = g.agg(true=("true", "first"), mean=("estimate", "mean"), sd=("estimate", "std"),
                n=("estimate", "count")).reset_index()
    out["pb"] = 100 * (out["mean"] - out["true"]) / out["true"]
    out["se"] = 100 * out["sd"] / np.sqrt(out["n"]) / out["true"].abs()
    return out


def largest(s, dag, comp, a, method):
    """The largest |percent bias| over the covariate values at one point."""
    r = s[(s["dag"] == dag) & (s["component"] == comp) & np.isclose(s["amount"], a)
          & (s["method"] == method)]
    return float(r["pb"].abs().max())


def figure(s):
    """Figure S4."""
    plt = pyplot()
    from matplotlib.lines import Line2D
    style = {"A1": dict(ls="-"), "A2": dict(ls=(0, (4, 2))), "A3": dict(ls=(0, (1, 1.5)))}
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.15), sharey=True)
    top = 0.0
    for ax, (comp, (amounts, label)) in zip(axes, DEPARTURES.items()):
        for dag in DAGS:
            vals = [largest(s, dag, comp, a, "Para (full)") for a in amounts]
            top = max(top, max(vals))
            ax.plot(amounts, vals, color=ORANGE, lw=1.1, marker="D", ms=3.2, mfc="white",
                    mew=0.9, clip_on=False, zorder=3, markevery=2, **style[dag])
        para = [max(largest(s, dag, comp, a, "Para") for dag in DAGS) for a in amounts]
        top = max(top, max(para))
        ax.plot(amounts, para, color=ORANGE, lw=1.1, marker="s", ms=3.4, mec="white", mew=0.4,
                clip_on=False, zorder=4, markevery=2)
        ax.set_title(TITLES[comp], color=INK)
        ax.set_xlabel(label, color=INK)
        ax.set_xticks(amounts[::2])
        ax.set_xlim(amounts[0], amounts[-1])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(0, 1.08 * top)
    axes[0].set_ylabel("Largest |percent bias|", color=INK)
    keys = [Line2D([], [], color=ORANGE, lw=1.1, marker="s", ms=3.4, mec="white", mew=0.4,
                   label="Para")]
    keys += [Line2D([], [], color=ORANGE, lw=1.1, marker="D", ms=3.2, mfc="white", mew=0.9,
                    label=f"Para (full), Assumption {d[1]}", **style[d]) for d in DAGS]
    fig.legend(handles=keys, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=0.8,
               handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    save(fig, "misspec_bias.pdf")


def numbers(s):
    """The percent biases behind Figure S4 (misspec_numbers.txt)."""
    lines = []
    for dag in DAGS:
        for comp, (amounts, _) in DEPARTURES.items():
            for a in amounts:
                parts = []
                for m in METHODS:
                    r = s[(s["dag"] == dag) & (s["component"] == comp)
                          & np.isclose(s["amount"], a) & (s["method"] == m)].sort_values("x")
                    parts.append(f"{m} PB at x=-1,0,1: "
                                 + ", ".join(f"{v:+.2f}" for v in r["pb"])
                                 + f" (largest |PB| {r['pb'].abs().max():.2f}; Monte Carlo SE "
                                 + f"up to {r['se'].max():.2f}; finite estimates "
                                 + f"{int(r['n'].min())})")
                lines.append(f"Assumption {dag[1]}, {comp}, amount {a:g}: " + "; ".join(parts))
    top = {(dag, comp): largest(s, dag, comp, amounts[-1], "Para (full)")
           for dag in DAGS for comp, (amounts, _) in DEPARTURES.items()}
    lines.append("Para (full), largest |PB| at the largest amount, by component and assumption: "
                 + "; ".join(f"{comp} A{dag[1]} {v:.1f}" for (dag, comp), v in top.items()))
    lines.append(f"Para (full), range of these: {min(top.values()):.1f} to "
                 f"{max(top.values()):.1f}")
    para = max(largest(s, dag, comp, a, "Para") for dag in DAGS
               for comp, (amounts, _) in DEPARTURES.items() for a in amounts)
    lines.append(f"Para, largest |PB| over all points: {para:.1f}")
    base = max(largest(s, dag, comp, 0.0, "Para (full)") for dag in DAGS for comp in DEPARTURES)
    lines.append(f"Para (full) with every model correct (a = 0), largest |PB|: {base:.1f}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sims", type=int, default=1000)
    parser.add_argument("--n-obs", type=int, default=rs.N)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--figure-only", action="store_true",
                        help="build Figure S4 from the stored results")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if not args.figure_only:
        tasks = build_tasks(args.n_sims, args.n_obs)
        print(f"[run] misspecification: {len(tasks)} replicates of {len(points())} points, "
              f"n={args.n_obs}, jobs={args.n_jobs}", flush=True)
        rs.write_rows(OUTPUT, rs.run_tasks(one_replicate, tasks, args.n_jobs), fields=FIELDS)
    s = summarize(pd.read_csv(rs.RESULT_DIR / OUTPUT))
    figure(s)
    lines = numbers(s)
    path = TAB_DIR / "misspec_numbers.txt"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-4:]))
    print(f"[write] {path}")


if __name__ == "__main__":
    main()
