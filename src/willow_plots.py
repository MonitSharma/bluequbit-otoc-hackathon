"""Figures for the Willow benchmarks -> docs/figures/*.png

python src/willow_plots.py
Reads the result files in results/willow/ and Google's reference values in data/willow_raw/.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from blog_plots import plt, BLUE, ORANGE, AQUA, INK, INK2, MUTED, note  # also sets rcParams
from willow_io import reference
from willow_report import load as load_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = f"{ROOT}/results/willow", f"{ROOT}/docs/figures"
os.makedirs(OUT, exist_ok=True)
DIAG = "diag_D16384_k4_p16384_s2"


def values(name, tag):
    return {i: r["value"] for i, r in load_path(f"{RES}/{name}__{tag}.jsonl").items()}


def stats(x, y):
    """SNR = 1/sqrt(2(1-r)) and RMSE of prediction x against reference y."""
    r = np.corrcoef(x, y)[0, 1]
    return 1 / np.sqrt(2 * (1 - r)), float(np.sqrt(np.mean((x - y) ** 2)))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", name)


def fig_profiles():
    """40-qubit predictions and references, circuit by circuit."""
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.8), gridspec_kw=dict(hspace=0.5))
    R = np.asarray(reference("40q_otoc1")); v = values("40q_otoc1", "ccs_otoc1_q29_H4")
    R2 = np.asarray(reference("40q_otoc2")); full = values("40q_otoc2", "ccs_otoc2_q29_H4"); D = values("40q_otoc2", DIAG)
    off = {i: full[i] - D[i] for i in full if i in D}
    for ax, ref, d, lab, title in [(axs[0], R, v, "Exact (Google)", "First order, 29-qubit core"),
                                   (axs[1], R2, off, "Google's classical reference", "Second order, off-diagonal, 29-qubit core")]:
        ids = np.array(sorted(d)); y = np.array([d[i] for i in ids]); snr, rmse = stats(y, ref[ids])
        ax.plot(range(len(ref)), ref * 1e3, "--", color=INK, lw=1.4, label=lab)
        ax.plot(ids, y * 1e3, "o", color=BLUE, ms=6.5, mec="white", mew=1, label="This work")
        n = "" if len(ids) == len(ref) else f" ({len(ids)} of {len(ref)} circuits run)"
        ax.set_title(f"{title}: SNR {snr:.2f}{n}", pad=26)
        ax.set_ylabel("OTOC (×10⁻³)"); ax.set_xlim(-1, len(ref))
        ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncol=2, fontsize=10)
    axs[1].set_xlabel("circuit")
    note(fig, "40-qubit Willow circuits, 4 bath histories. No rescaling of the predictions.", y=0.03)
    save(fig, "01_40q_profiles")


def fig_core_rule():
    """Same circuits, same core size: max-over-paths against sum-over-paths."""
    R = np.asarray(reference("40q_otoc1"))
    old, new = values("40q_otoc1", "ccs_otoc1_q28_H4_imax"), values("40q_otoc1", "ccs_otoc1_q28_H4")
    ids = sorted(set(old) & set(new)); x = R[ids]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.5), sharex=True, sharey=True)
    lo, hi = -1.2, 13.2
    for ax, d, col, title in [(axs[0], old, ORANGE, "Strongest single path"), (axs[1], new, BLUE, "Sum over all paths")]:
        y = np.array([d[i] for i in ids]); snr, rmse = stats(y, x)
        ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=1.2, zorder=1)
        ax.plot(x * 1e3, y * 1e3, "o", color=col, ms=8, mec="white", mew=1.2, zorder=3)
        ax.set_title(title); ax.set_xlabel("exact OTOC (×10⁻³)"); ax.set_aspect("equal"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.text(0.05, 0.95, f"SNR {snr:.1f}\nRMSE {rmse * 1e3:.2f}×10⁻³", transform=ax.transAxes, va="top", color=INK2)
    axs[0].set_ylabel("predicted OTOC (×10⁻³)")
    note(fig, f"First-order OTOC, 40 qubits, 28-qubit core, 4 histories, the same {len(ids)} circuits in both panels. Dashed: exact.")
    save(fig, "02_core_rule")


def fig_refinements():
    """27-qubit RMSE of each refinement."""
    ex = values("fig4b_27q", "exact_otoc2")
    rows = [("Plain, 4 histories", "H4_call_imax"), ("Plain, 16 histories", "H16_call_imax"), ("Plain, 64 histories", "H64_call_imax"),
            ("Exact sum over histories", "H1_call_enum_imax"), ("Conditional averaging, 16", "H16_call_cond_imax"),
            ("Coherent contacts (causal), 64", "H64_call_L2d4caus_imax"), ("Coherent contacts (connected), 64", "H64_call_L2d4conn_imax"),
            ("Contacts (connected), exact sum", "H1_call_enum_L2d4conn_imax"), ("Same, new core rule", "H1_call_enum_L2d4conn")]
    ys = []
    for _, t in rows:
        d = values("fig4b_27q", f"ccs_otoc2_q21_{t}"); ids = sorted(d)
        ys.append(stats(np.array([d[i] for i in ids]), np.array([ex[i] for i in ids]))[1] * 1e3)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    best = int(np.argmin(ys))
    ax.barh(range(len(rows)), ys, height=0.58, color=[BLUE if i == best else "#b9b8b2" for i in range(len(rows))])
    for i, y in enumerate(ys):
        ax.text(y + 0.02, i, f"{y:.2f}", va="center", fontsize=10, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
    ax.set_xlabel("RMSE against exact (×10⁻³), lower is better"); ax.set_xlim(0, max(ys) * 1.12)
    ax.set_title("Coherent contacts plus an exact history sum reach the paper's 27-qubit result")
    note(fig, "Full second-order OTOC, 50 circuits, 21-qubit core, whole bath as one cluster. Earlier core rule except the last bar. Paper: RMSE 0.23.", y=-0.04)
    save(fig, "03_27q_refinements")


if __name__ == "__main__":
    fig_profiles(); fig_core_rule(); fig_refinements()
