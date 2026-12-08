"""Ranges of effect values compatible with the observed data (Section S1, Figures S1-S3).

    python identification.py
"""

from fractions import Fraction as F
from itertools import combinations

from figstyle import GRID, INK, MUTED, TAB_DIR, pyplot, save

# Section S1.1: P(X=x, T=t, Y=y, R^X=1) by (x, t, y), and P(Y=y, R^X=0) by y.
ATE_OBSERVED = {(0, 0, 1): F(1, 16), (0, 0, 0): F(1, 8), (0, 1, 1): F(1, 8), (0, 1, 0): F(1, 16),
                (1, 0, 1): F(1, 8), (1, 0, 0): F(1, 16), (1, 1, 1): F(1, 16), (1, 1, 0): F(1, 8)}
ATE_MISSING = {1: F(1, 8), 0: F(1, 8)}

# Section S1.2, at one value x: P(Y=y, R^Y=1 | x, t) by t and y, and P(R^Y=0 | x, t) by t.
GENERAL_OBSERVED = {0: {1: F(3, 8), 0: F(3, 8)}, 1: {1: F(1, 2), 0: F(1, 4)}}
GENERAL_MISSING = {0: F(1, 4), 1: F(1, 4)}

# Section S1.3: 32 times (P(Y=y, R^Y=1 | x, t) for y = 0, 1, 2, and P(R^Y=0 | x, t)) by (x, t).
DENOM = 32
COMPLETENESS_OBSERVED = {(0, 0): (12, 4, 4, 12), (0, 1): (6, 4, 8, 14), (1, 0): (9, 4, 6, 13),
                         (1, 1): (3, 2, 12, 15)}
# (panel title, assumption)
CASES = [("Assumption 2", 2), ("Assumption 3", 3)]

CELLS = [(0, 0), (0, 1), (1, 0), (1, 1)]     # values (x, t)


def vertices(A, b):
    """Vertices of {v >= 0 : A v = b} for two equations: the solutions with at most two nonzero
    entries."""
    k = len(A[0])
    out = []
    for i, j in combinations(range(k), 2):
        det = A[0][i] * A[1][j] - A[0][j] * A[1][i]
        if det == 0:
            continue
        vi = (b[0] * A[1][j] - A[0][j] * b[1]) / det
        vj = (A[0][i] * b[1] - b[0] * A[1][i]) / det
        if vi >= 0 and vj >= 0:
            v = [F(0)] * k
            v[i], v[j] = vi, vj
            out.append(v)
    if not out:
        raise ValueError("no parameter values reproduce the observed-data probabilities")
    return out


def _range(points, f):
    values = [f(p) for p in points]
    return min(values), max(values)


# Section S1.1

def ate_example():
    """Section S1.1: the identified CATE and the range of the ATE."""
    c = {xt: ATE_OBSERVED[xt + (1,)] + ATE_OBSERVED[xt + (0,)] for xt in CELLS}
    theta_y = {xt: ATE_OBSERVED[xt + (1,)] / c[xt] for xt in CELLS}
    tau = {x: theta_y[(x, 1)] - theta_y[(x, 0)] for x in (0, 1)}
    A = [[theta_y[xt] for xt in CELLS], [1 - theta_y[xt] for xt in CELLS]]
    b = [ATE_MISSING[1], ATE_MISSING[0]]

    def p_x1(m):
        return sum(c[xt] + m[i] for i, xt in enumerate(CELLS) if xt[0] == 1)

    def ate(m):
        return tau[0] * (1 - p_x1(m)) + tau[1] * p_x1(m)

    verts = vertices(A, b)
    for m in verts:
        _certify_ate(m, c, theta_y)
    return {"tau0": tau[0], "tau1": tau[1], "p_x1": _range(verts, p_x1),
            "ate": _range(verts, ate)}


def _certify_ate(m, c, theta_y):
    theta = {xt: c[xt] + m[i] for i, xt in enumerate(CELLS)}
    theta_r = {xt: c[xt] / theta[xt] for xt in CELLS}
    assert sum(theta.values()) == 1 and all(0 <= r <= 1 for r in theta_r.values())
    for xt in CELLS:
        for y in (0, 1):
            py = theta_y[xt] if y == 1 else 1 - theta_y[xt]
            assert theta[xt] * py * theta_r[xt] == ATE_OBSERVED[xt + (y,)]
    for y in (0, 1):
        assert sum(theta[xt] * (theta_y[xt] if y == 1 else 1 - theta_y[xt])
                   * (1 - theta_r[xt]) for xt in CELLS) == ATE_MISSING[y]


# Section S1.2

def general_example():
    """Section S1.2: the range of tau(x)."""
    lo = {t: GENERAL_OBSERVED[t][1] for t in (0, 1)}
    hi = {t: 1 - GENERAL_OBSERVED[t][0] for t in (0, 1)}
    for t in (0, 1):
        for theta in (lo[t], hi[t]):
            _certify_general(t, theta)
    return {"theta_y": {t: (lo[t], hi[t]) for t in (0, 1)},
            "tau": (lo[1] - hi[0], hi[1] - lo[0])}


def _certify_general(t, theta):
    p1, p0 = GENERAL_OBSERVED[t][1], GENERAL_OBSERVED[t][0]
    r1, r0 = p1 / theta, p0 / (1 - theta)
    assert 0 <= r1 <= 1 and 0 <= r0 <= 1
    assert theta * r1 == p1 and (1 - theta) * r0 == p0
    assert theta * (1 - r1) + (1 - theta) * (1 - r0) == GENERAL_MISSING[t]


# Section S1.3

def _cell(data, x, t):
    """Observed-data probabilities of cell (x, t)."""
    *observed, missing = (F(v, DENOM) for v in data[(x, t)])
    assert sum(observed) + missing == 1
    return observed, missing


def odds_segment(cells):
    """Vertices of the nonresponse odds shared by two cells that differ in the shadow variable;
    each vertex is checked against the observed data of both cells."""
    verts = vertices([c[0] for c in cells], [c[1] for c in cells])
    for zeta in verts:
        for observed, missing in cells:
            theta = [p * (1 + z) for p, z in zip(observed, zeta)]
            theta_r = [1 / (1 + z) for z in zeta]
            assert sum(theta) == 1
            assert all(th * r == p for th, r, p in zip(theta, theta_r, observed))
            assert sum(th * (1 - r) for th, r in zip(theta, theta_r)) == missing
    return verts


def _mean(cell, zeta):
    return sum(y * p * (1 + z) for y, (p, z) in enumerate(zip(cell[0], zeta)))


def cate_ranges(data, assumption):
    """Range of tau_{t,0}(x) at each x under Assumption 2 or 3, as rows ((t, x), (lo, hi))."""
    xs = sorted({x for x, _ in data})
    ts = sorted({t for _, t in data})
    rows = []
    if assumption == 2:
        for x in xs:
            c0, c1 = _cell(data, x, 0), _cell(data, x, 1)
            rows.append(((1, x), _range(odds_segment([c0, c1]),
                                        lambda z: _mean(c1, z) - _mean(c0, z))))
    else:
        arm = {t: odds_segment([_cell(data, 0, t), _cell(data, 1, t)]) for t in ts}
        for t in ts[1:]:
            for x in xs:
                lo1, hi1 = _range(arm[t], lambda z: _mean(_cell(data, x, t), z))
                lo0, hi0 = _range(arm[0], lambda z: _mean(_cell(data, x, 0), z))
                rows.append(((t, x), (lo1 - hi0, hi1 - lo0)))
    return rows


def completeness_example():
    """Section S1.3: the ranges under Assumptions 2 and 3."""
    return [(title, cate_ranges(COMPLETENESS_OBSERVED, a)) for title, a in CASES]


# Figures

RANGE = "#b3b1a8"              # compatible values
# Fixed layout in inches, shared by Figures S1-S3.
WIDTH, LABEL, GAP, RIGHT = 6.3, 0.8, 0.75, 0.15       # figure width, margins and column gap
ROW, BOTTOM, TOP = 0.3, 0.44, 0.1                     # row pitch and margins
TITLE = 0.26
EFFECT_LIM = (-0.5, 0.75)


def _tick(v, _):
    return f"{v:g}".replace("-", "−")


def _panel(ax, rows, slots, xlim, xlabel=True, title=None):
    """One panel, one row per effect: a gray bar for a range, a dot for an identified value;
    rows are (label, lo, hi)."""
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    k = len(rows)
    yy = [(slots - k) / 2 + i for i in range(k)][::-1]
    ax.axvline(0.0, color=MUTED, lw=0.8, zorder=1)
    for y, (_, lo, hi) in zip(yy, rows):
        if lo == hi:
            ax.plot([float(lo)], [y], "o", ms=5, color=INK, mec="white", mew=0.6, zorder=4)
        else:
            ax.plot([float(lo), float(hi)], [y, y], color=RANGE, lw=6, solid_capstyle="butt",
                    zorder=2)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_ylim(-0.6, slots - 0.4)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(FuncFormatter(_tick))
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    if xlabel:
        ax.set_xlabel("Treatment effect", color=INK)
    if title:
        ax.set_title(title, color=INK, fontsize=8, pad=6)


def _single(rows, name):
    """Figures S1 and S2: one panel across the width."""
    plt = pyplot(yticks=False)
    height = BOTTOM + ROW * len(rows) + TOP
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((LABEL / WIDTH, BOTTOM / height, (WIDTH - LABEL - RIGHT) / WIDTH,
                       ROW * len(rows) / height))
    _panel(ax, rows, len(rows), EFFECT_LIM)
    save(fig, name)


def _tau(x, t=1):
    return rf"$\tau_{{{t},0}}({x})$"


def figure_ate(res):
    """Figure S1: the identified CATE and the range of the ATE."""
    _single([(_tau(0), res["tau0"], res["tau0"]), (_tau(1), res["tau1"], res["tau1"]),
             (r"$\mathrm{ATE}_{1,0}$", *res["ate"])], "ident_ate.pdf")


def figure_general(res):
    """Figure S2: the range of tau(x)."""
    _single([(_tau("x"), *res["tau"])], "ident_cate_general.pdf")


def figure_completeness(res):
    """Figure S3: the range of tau_{1,0}(x) under Assumptions 2 and 3."""
    plt = pyplot(yticks=False)
    panels = [[(_tau(x, t), *r) for (t, x), r in rows] for _, rows in res]
    assert all(EFFECT_LIM[0] < lo and hi < EFFECT_LIM[1] for p in panels for _, lo, hi in p)
    slots = max(len(p) for p in panels)
    height = BOTTOM + ROW * slots + TITLE + TOP
    width = (WIDTH - LABEL - GAP - RIGHT) / 2
    fig = plt.figure(figsize=(WIDTH, height))
    for c, ((title, _), rows) in enumerate(zip(res, panels)):
        ax = fig.add_axes(((LABEL + c * (width + GAP)) / WIDTH, BOTTOM / height, width / WIDTH,
                           ROW * slots / height))
        _panel(ax, rows, slots, EFFECT_LIM, title=title)
    save(fig, "ident_cate_completeness.pdf")


def main():
    ate = ate_example()
    gen = general_example()
    comp = completeness_example()

    def iv(r):
        return f"[{r[0]}, {r[1]}]"

    lines = [
        f"S1.1 tau(0) = {ate['tau0']}, tau(1) = {ate['tau1']}; P(X=1) in {iv(ate['p_x1'])}; "
        f"ATE in {iv(ate['ate'])}",
        f"S1.2 P(Y=1 | X=x, T=0) in {iv(gen['theta_y'][0])}, "
        f"P(Y=1 | X=x, T=1) in {iv(gen['theta_y'][1])}; tau(x) in {iv(gen['tau'])}",
    ]
    for title, rows in comp:
        lines.append(f"S1.3 {title.replace('$', '')}: " + "; ".join(
            f"tau_{t}0({x}) in {iv(r)} ~ [{float(r[0]):.3f}, {float(r[1]):.3f}]"
            for (t, x), r in rows))
    lines.append("every endpoint certified: parameter values that attain it reproduce the "
                 "observed-data probabilities exactly")
    figure_ate(ate)
    figure_general(gen)
    figure_completeness(comp)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "ident_numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[write] {TAB_DIR / 'ident_numbers.txt'}")


if __name__ == "__main__":
    main()
