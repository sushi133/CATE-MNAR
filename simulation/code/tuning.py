"""Fixed NP/2SLS tuning for the simulation (Section S4, Table S1).

The tuning is fixed in advance and held across bootstrap resamples. The sieve dimensions
J_y and J_w and the compactness bound B each take the smallest value inside their insensitive
range, screened by run_sieve_screen.py. The remaining two are the first-stage bandwidth b_w
and the final-regression smoothing b_out, left at their defaults rather than tuned. The one
exception, pre-specified in Section S4, is b_out = 2 on the binary-outcome cells with X and T
both continuous, where the two-dimensional final regression is too noisy at the default.

W is the conditioning variable: X under Assumption 2, T under Assumption 3. A variable
with finite support is solved exactly, so its dimension is not tuned and Table S1 shows a
dash. Assumption 1 needs no response-odds correction, so only b_out is used there.
"""

from np2sls import Step2HP

# (assumption, X, T, Y) -> (b_out, J_y, J_w, B, b_w)
# Assumption 1 needs no response-odds correction, so J_y, J_w, B and b_w never enter and
# are set to the values of the matching Assumption 2 cell.
_POLICY_ROWS = [
    ("A1", "bin",  "bin",  "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A1", "bin",  "bin",  "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A1", "bin",  "cont", "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A1", "bin",  "cont", "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A1", "cont", "bin",  "bin",  1.0, 2, 3, 200.0, 1.0),
    ("A1", "cont", "bin",  "cont", 1.0, 5, 3, 200.0, 1.0),
    ("A1", "cont", "cont", "bin",  2.0, 2, 3, 200.0, 1.0),
    ("A1", "cont", "cont", "cont", 1.0, 5, 3, 200.0, 1.0),

    ("A2", "bin",  "bin",  "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A2", "bin",  "bin",  "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A2", "bin",  "cont", "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A2", "bin",  "cont", "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A2", "cont", "bin",  "bin",  1.0, 2, 3, 200.0, 1.0),
    ("A2", "cont", "bin",  "cont", 1.0, 5, 3, 200.0, 1.0),
    ("A2", "cont", "cont", "bin",  2.0, 2, 3, 200.0, 1.0),
    ("A2", "cont", "cont", "cont", 1.0, 5, 3, 200.0, 1.0),

    ("A3", "bin",  "bin",  "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A3", "bin",  "bin",  "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A3", "bin",  "cont", "bin",  1.0, 2, 3, 400.0, 1.0),
    ("A3", "bin",  "cont", "cont", 1.0, 5, 3, 200.0, 1.0),
    ("A3", "cont", "bin",  "bin",  1.0, 2, 1, 200.0, 1.0),
    ("A3", "cont", "bin",  "cont", 1.0, 5, 1, 400.0, 1.0),
    ("A3", "cont", "cont", "bin",  2.0, 2, 3, 400.0, 1.0),
    ("A3", "cont", "cont", "cont", 1.0, 5, 3, 200.0, 1.0),
]

# Each cell maps to the response-odds tuning and the final-regression smoothing.
POLICY = {
    (dag, xtype, ttype, ytype): (
        Step2HP(J=int(J_y), J_w=int(J_w), B=float(B), bw_mult=float(b_w)),
        float(b_out),
    )
    for dag, xtype, ttype, ytype, b_out, J_y, J_w, B, b_w in _POLICY_ROWS
}


def conditioning_type(dag, xtype, ttype):
    """The type of W: X under Assumption 2 and T under Assumption 3."""
    return xtype if dag == "A2" else ttype if dag == "A3" else ""


def uses_outcome_sieve(ytype):
    """A sieve in y is needed only when the outcome is continuous."""
    return ytype == "cont"


def uses_conditioning_sieve(dag, xtype, ttype):
    """A second sieve in w is needed only when W is continuous."""
    return conditioning_type(dag, xtype, ttype) == "cont"


def uses_compactness_bound(dag, xtype, ttype, ytype):
    """B regularizes the sieve solve, so it enters whenever either sieve is active. It does
    not apply to the exact finite-support system, where Y and W are both discrete."""
    return uses_outcome_sieve(ytype) or uses_conditioning_sieve(dag, xtype, ttype)


def uses_first_stage_bandwidth(dag, xtype, ttype):
    """A bandwidth enters only when W or the shadow variable is continuous; otherwise the
    first-stage moments are cell proportions."""
    if dag == "A1":
        return False
    wtype, ztype = (xtype, ttype) if dag == "A2" else (ttype, xtype)
    return wtype == "cont" or ztype == "cont"


def uses_outcome_smoothing(xtype, ttype):
    """The final regression is a weighted cell mean when X and T are both discrete."""
    return xtype == "cont" or ttype == "cont"
