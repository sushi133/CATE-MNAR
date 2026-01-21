"""Make the three figures used in the paper.
Run: python plot_figures.py
Reads: grid_pct.pkl, grid_diff.pkl, np2sls_pct.pkl, np2sls_diff.pkl
Writes: cate_pct_bin_np2sls.png, cate_pct_cont_np2sls.png, cate_diff_A2_np2sls.png
"""


from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt



# Plot config

METHODS = [
    "Oracle",
    "CCA",
    "X-miss-ind + CCA",
    "MI (restricted)",
    "MI (all)",
    "Para",
    "Para (full)",
]

COLORS = {
    "Oracle": "#1f77b4",
    "CCA": "#ff7f0e",
    "X-miss-ind + CCA": "#17becf",
    "MI (restricted)": "#2ca02c",
    "MI (all)": "#9467bd",
    "Para": "#8c564b",
    "Para (full)": "#e377c2",
    "NP": "#d62728",
}



# Pickle loader (compat across numpy versions)

class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_pkl(path: str):
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()



# Helpers

def _scenario(xtype: str, ttype: str, ytype: str) -> str:
    return f"X:{xtype} T:{ttype} Y:{ytype}"


def _x_ref(meta: dict | None, scenario: str):
    if not isinstance(meta, dict):
        return None
    if "X:BIN" in scenario:
        return meta.get("x_ref_bin")
    if "X:CONT" in scenario:
        return meta.get("x_ref_cont")
    return None


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if np.isfinite(fv) and abs(fv - round(fv)) < 1e-12:
            return str(int(round(fv)))
        return f"{fv:g}" if np.isfinite(fv) else str(v)
    return str(v)


def _tau_label(meta: dict | None, scenario: str) -> str:
    if not isinstance(meta, dict):
        return "CATE"
    t0 = _fmt(meta.get("t0", 0)) or "t0"
    t1 = _fmt(meta.get("t1", 1)) or "t1"
    x = _x_ref(meta, scenario)
    x = _fmt(x) or "x"
    return rf"$\tau_{{{t1},{t0}}}({x})$"


def _group_rows(rows: list[dict], value_key: str) -> dict[tuple[str, str, str], np.ndarray]:
    out: dict[tuple[str, str, str], list[float]] = {}
    for r in rows:
        v = r.get(value_key)
        if v is None:
            continue
        v = float(v)
        if not np.isfinite(v):
            continue
        k = (r.get("scenario"), r.get("dag"), r.get("method"))
        out.setdefault(k, []).append(v)
    return {k: np.asarray(v, float) for k, v in out.items()}


def _np_lookup(np2obj: dict, ytype: str) -> dict[tuple[str, str], np.ndarray]:
    out: dict[tuple[str, str], np.ndarray] = {}
    bias = np2obj.get("bias", {})
    best = np2obj.get("best", {})

    for (dag, xtype, ttype, yt), v in bias.items():
        if str(yt).upper() != str(ytype).upper():
            continue

        scen = _scenario(str(xtype).upper(), str(ttype).upper(), str(yt).upper())

        if isinstance(v, dict):
            pick = best.get((dag, xtype, ttype, yt))
            if pick not in v:
                pick = "base" if "base" in v else next(iter(v))
            arr = np.asarray(v[pick], float)
        else:
            arr = np.asarray(v, float)

        arr = arr[np.isfinite(arr)]
        out[(scen, str(dag))] = arr

    return out


def _draw_boxplot(ax, series: list[np.ndarray], labels: list[str]):
    bp = ax.boxplot(series, showfliers=False, patch_artist=True)
    for patch, med, lab in zip(bp["boxes"], bp["medians"], labels):
        patch.set_facecolor(COLORS.get(lab, "#333333"))
        patch.set_alpha(0.55)
        med.set_color("#000000")
        med.set_linewidth(1.5)



# Plotters

def plot_pct(grid_rows: list[dict], np_lookup: dict, ytype: str, meta: dict | None, out_png: str):
    dag_list = ["A1", "A2", "A3"]
    scenarios = [
        _scenario("BIN", "BIN", ytype),
        _scenario("BIN", "CONT", ytype),
        _scenario("CONT", "BIN", ytype),
        _scenario("CONT", "CONT", ytype),
    ]

    groups = _group_rows(grid_rows, "pct_bias_cate")

    fig, axes = plt.subplots(4, 3, figsize=(16, 18), sharey=False)

    for i, scen in enumerate(scenarios):
        for j, dag in enumerate(dag_list):
            ax = axes[i, j]

            data, labels = [], []
            for m in METHODS:
                arr = groups.get((scen, dag, m))
                if arr is None or arr.size == 0:
                    continue
                data.append(arr)
                labels.append(m)

            arr = np_lookup.get((scen, dag))
            if arr is not None and arr.size:
                data.append(arr)
                labels.append("NP")

            if data:
                _draw_boxplot(ax, data, labels)
                ax.axhline(0, ls="--", lw=1.0, color="#444444")
                ax.set_xticks(range(1, len(labels) + 1))
                ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=10)

                y_min = min(float(np.min(d)) for d in data)
                y_max = max(float(np.max(d)) for d in data)
                span = max(y_max - y_min, 1e-3)
                ax.set_ylim(y_min - 0.05 * span, y_max + 0.15 * span)

            ax.set_title(f"{scen} – {dag}")
            if j == 0:
                ax.set_ylabel(f"Percent bias in {_tau_label(meta, scen)} (%)")

    fig.tight_layout()
    Path(out_png).unlink(missing_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_diff(grid_rows: list[dict], np_lookup_bin: dict, np_lookup_cont: dict, meta: dict | None, out_png: str):
    xt_pairs = [("BIN", "BIN"), ("BIN", "CONT"), ("CONT", "BIN"), ("CONT", "CONT")]
    ytypes = ["BIN", "CONT"]

    groups = _group_rows(grid_rows, "cate_diff")

    rc = {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "figure.titlesize": 16,
    }

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=False)

        for i, ytype in enumerate(ytypes):
            lookup = np_lookup_bin if ytype == "BIN" else np_lookup_cont
            for j, (xtype, ttype) in enumerate(xt_pairs):
                ax = axes[i, j]
                scen = _scenario(xtype, ttype, ytype)

                data, labels = [], []

                para = groups.get((scen, "A2", "Para"))
                if para is not None and para.size:
                    data.append(para)
                    labels.append("Para")

                arr = lookup.get((scen, "A2"))
                if arr is not None and arr.size:
                    data.append(arr)
                    labels.append("NP")

                if data:
                    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.45)
                    for patch, med, lab in zip(bp["boxes"], bp["medians"], labels):
                        patch.set_facecolor(COLORS.get(lab, "#333333"))
                        patch.set_alpha(0.60)
                        med.set_color("#000000")
                        med.set_linewidth(1.8)

                    ax.axhline(0, ls="--", lw=1.2, color="#444444")
                    ax.set_xticks(range(1, len(labels) + 1))
                    ax.set_xticklabels(labels)

                    y_min = min(float(np.min(d)) for d in data)
                    y_max = max(float(np.max(d)) for d in data)
                    span = max(y_max - y_min, 1e-3)
                    ax.set_ylim(y_min - 0.06 * span, y_max + 0.12 * span)

                ax.set_title(f"X:{xtype} T:{ttype} Y: {ytype}", pad=6)
                ax.set_ylabel(f"Difference in {_tau_label(meta, scen)}")

        fig.tight_layout(rect=[0.02, 0.03, 0.995, 0.94], pad=0.45, w_pad=0.55, h_pad=0.70)
        Path(out_png).unlink(missing_ok=True)
        fig.savefig(out_png, dpi=200)
        plt.close(fig)



# Entry point

def main() -> None:
    grid_pct = load_pkl("grid_pct.pkl")
    grid_diff = load_pkl("grid_diff.pkl")
    np2_pct = load_pkl("np2sls_pct.pkl")
    np2_diff = load_pkl("np2sls_diff.pkl")

    pct_rows = grid_pct["rows"]
    diff_rows = grid_diff["rows"]
    pct_meta = grid_pct.get("meta", {}) or {}
    diff_meta = grid_diff.get("meta", {}) or {}

    np2_pct_bin = _np_lookup(np2_pct, "BIN")
    np2_pct_cont = _np_lookup(np2_pct, "CONT")
    np2_diff_bin = _np_lookup(np2_diff, "BIN")
    np2_diff_cont = _np_lookup(np2_diff, "CONT")

    plot_pct(pct_rows, np2_pct_bin, "BIN", pct_meta, "cate_pct_bin_np2sls.png")
    plot_pct(pct_rows, np2_pct_cont, "CONT", pct_meta, "cate_pct_cont_np2sls.png")
    plot_diff(diff_rows, np2_diff_bin, np2_diff_cont, diff_meta, "cate_diff_A2_np2sls.png")


if __name__ == "__main__":
    main()
