"""Nested-core control variates for CCS (Eqs. 19-20 of arXiv:2612.17283).

For one circuit, the q-qubit core estimate y uses H Sobol histories. A nested core (the first q_s labels of
the same core) is run on the SAME histories: its bath is the outer bath plus clusters made from the core
labels it leaves out, and the outer clusters reuse the same Sobol coordinates. Its value x is strongly
correlated with y. The nested core is cheap (2^(q - q_s) times smaller), so its mean m is estimated with
many more histories. The corrected estimate is

    y_cv = y - beta (x - m),

with beta the history-level regression slope pooled over the other circuits of the family (leave-one-out),
so no circuit sets its own beta.
"""
import numpy as np
from scipy.stats import qmc
from ccs import select_core, clusters, ccs_problem


def nested_pair(P, q, q_s, H, H_s, cmax=4, seed=0, backend="fp32", threads=0, precision="single", **kw):
    """Return dict(y, x, m, ys, xs) for one circuit: big-core mean y, nested-core mean x on the same
    histories, and the nested-core mean m from H_s fresh histories."""
    core, _ = select_core(P.ops, P.n, P.probe, P.bflys, q)
    small = core[:q_s]
    outer = clusters(P.ops, [a for a in range(P.n) if a not in core], cmax)
    extra = clusters(P.ops, core[q_s:], cmax)
    d = len(outer) + len(extra)
    R = qmc.Sobol(d=max(d, 1), scramble=True, seed=seed).random(H)
    common = dict(backend=backend, threads=threads, precision=precision, **kw)
    y, ys, _ = ccs_problem(P, q, core=core, cls=outer, sobol=R[:, :len(outer)], **common)
    # nested core: outer clusters first (same coordinates), then the clusters of the left-out core labels
    x, xs, _ = ccs_problem(P, q_s, core=small, cls=outer + extra, sobol=R, **common)
    R2 = qmc.Sobol(d=max(d, 1), scramble=True, seed=10_000 + seed).random(H_s)
    m, _, _ = ccs_problem(P, q_s, core=small, cls=outer + extra, sobol=R2, **common)
    return dict(y=y, x=x, m=m, ys=list(map(float, ys)), xs=list(map(float, xs)))


def combine(recs):
    """Leave-one-out control-variate estimates for a family. recs: list of nested_pair outputs.

    beta is the pooled within-circuit regression of big-core history values on nested-core history values
    (sum of covariances over sum of variances), taken over the other circuits only."""
    y = np.array([r["y"] for r in recs]); dx = np.array([r["x"] - r["m"] for r in recs])
    cov = np.array([np.cov(r["ys"], r["xs"])[0, 1] if len(r["ys"]) > 1 else 0.0 for r in recs])
    var = np.array([np.var(r["xs"], ddof=1) if len(r["xs"]) > 1 else 0.0 for r in recs])
    out, betas = [], []
    for i in range(len(recs)):
        k = np.arange(len(recs)) != i
        b = cov[k].sum() / var[k].sum() if var[k].sum() > 0 else 0.0
        betas.append(b); out.append(y[i] - b * dx[i])
    return np.array(out), np.array(betas)
