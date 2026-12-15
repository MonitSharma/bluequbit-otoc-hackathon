"""Figures for the coherent-core simulation post -> blog/ccs_figures/*.png

python src/ccs_plots.py
Uses only finished result files; a sweep point with fewer than all circuits is skipped (and reported).
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
sys.path.insert(0, os.path.dirname(__file__))
from blog_plots import BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, INK, INK2, MUTED, GRID, note  # also sets rcParams
from compare import load, exact
from synth import fsim_grid, snake_index
from ccs import moving_frame, select_core, clusters, influence
from ccs_bench import metrics, FAMILIES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/blog/ccs_figures"; os.makedirs(OUT, exist_ok=True)
PP = "gpu_1e-5_2e-5_3e-5_5e-5_1e-4"  # best all-30 Pauli-path run on P4 (corr2 0.76)
NQ = {"Y4": 25, "P4": 30}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", name)


def full(C, tag):
    """Result dict for a tag if it covers every circuit, else None."""
    p = f"{ROOT}/results/{C}__{tag}.jsonl"
    if not os.path.exists(p):
        return None
    d = load(C, tag)
    if len(d) < NQ[C]:
        print(f"  skip {C} {tag}: {len(d)}/{NQ[C]} circuits")
        return None
    return d


def score(C, d):
    ex = exact(C); ks = sorted(d)
    return metrics([d[k] for k in ks], [ex[k] for k in ks])


def walls(C, tag):
    return [json.loads(l)["wall"] for l in open(f"{ROOT}/results/{C}__{tag}.jsonl")]


# 0. Cover ---------------------------------------------------------------------
def fig_cover():
    fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set_axis_off(); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2)
    U = fsim_grid(5, 6, 10, seed=1); ops, loc = moving_frame(U)
    p = 9; core, _ = select_core(ops, 30, p, loc[14], 24, mode="influence_max")
    for s in range(30):
        r, c = divmod(s, 6); c = c if r % 2 == 0 else 5 - c
        x, y = 8.9 + c * 0.7, 4.3 - r * 0.7
        col = ORANGE if s == p else (VIOLET if s == loc[14] else (BLUE if s in core else "#d9d8d2"))
        ax.add_patch(plt.Circle((x, y), 0.24, color=col, zorder=3))
    ax.text(0.3, 3.7, "Simulating 30 qubits", fontsize=28, fontweight="bold", color=INK)
    ax.text(0.3, 2.95, "keeping only 24 of them quantum", fontsize=28, fontweight="bold", color=BLUE)
    ax.text(0.3, 2.0, "Coherent-core simulation of out-of-time-order correlators,\nrevisiting the hardest hackathon problem on a laptop",
            fontsize=14, color=INK2, va="top")
    for x, (lab, col) in zip([8.8, 9.8, 11.1, 12.0], [("probe", ORANGE), ("butterfly", VIOLET), ("core", BLUE), ("bath", "#bdbcb6")]):
        ax.add_patch(plt.Circle((x, 0.75), 0.09, color=col)); ax.text(x + 0.16, 0.75, lab, va="center", fontsize=11, color=INK2)
    save(fig, "00_cover")


# 1. The SWAP trick ----------------------------------------------------------------
def fig_frame():
    fig, ax = plt.subplots(figsize=(11, 3.3)); ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(-0.5, 3.0)

    def box(x, y0, y1, w, lab, col):
        ax.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="white", lw=2))
        ax.text(x + w / 2, (y0 + y1) / 2, lab, ha="center", va="center", color="white", fontsize=13, fontweight="bold")

    for y in (0.6, 2.0):
        ax.plot([0.2, 2.6], [y, y], color=MUTED, lw=1.3, zorder=0)
    box(0.8, 0.35, 2.25, 1.2, "fSim", INK2)
    ax.text(3.1, 1.3, "=", fontsize=26, ha="center", va="center", color=INK)
    for y in (0.6, 2.0):
        ax.plot([3.6, 7.2], [y, y], color=MUTED, lw=1.3, zorder=0)
    box(4.0, 0.35, 2.25, 1.2, "ZZ\nphase", BLUE)
    ax.plot([5.7, 6.9], [2.0, 0.6], color=ORANGE, lw=3); ax.plot([5.7, 6.9], [0.6, 2.0], color=ORANGE, lw=3)
    ax.text(6.3, -0.15, "SWAP", ha="center", color=ORANGE, fontsize=11, fontweight="bold")
    ax.text(4.6, -0.15, "diagonal", ha="center", color=BLUE, fontsize=11, fontweight="bold")
    ax.text(7.7, 2.2, "The SWAP is free:", fontsize=12, fontweight="bold", color=INK)
    ax.text(7.7, 1.9, "don't move the state, just\nrename the qubits.\n\nWhat is left is a circuit of\nsingle-qubit gates and ZZ phases\nbetween labels, which need not\nbe neighbours on the chip.",
            fontsize=11, color=INK2, va="top")
    ax.set_title("Step 1: an iSWAP-like fSim gate is a SWAP times a diagonal gate (exact)", pad=4)
    save(fig, "01_swap_trick")


# 2. Core and bath on the grid -------------------------------------------------
def fig_core():
    U = fsim_grid(5, 6, 10, seed=1); ops, loc = moving_frame(U)
    p, bl, q = 9, loc[14], 20
    core, I = select_core(ops, 30, p, bl, q, mode="influence_max")
    bath = [a for a in range(30) if a not in core]
    cls = clusters(ops, bath, 4)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    pos = {}
    for s in range(30):
        r, c = divmod(s, 6); c = c if r % 2 == 0 else 5 - c
        pos[s] = (c, -r)
    ax = axs[0]
    v = np.log10(I + 1e-12)
    sc = ax.scatter([pos[a][0] for a in range(30)], [pos[a][1] for a in range(30)], c=v, s=520, cmap="Blues", vmin=v.max() - 4, vmax=v.max(), edgecolor="white", zorder=3)
    for a in range(30):
        ax.text(*pos[a], str(a), ha="center", va="center", fontsize=8, color=INK if v[a] < v.max() - 2 else "white", zorder=4)
    ax.set_title("Influence score I_a (log scale)"); ax.set_axis_off(); ax.set_aspect("equal")
    ax = axs[1]
    cmap = plt.get_cmap("tab10")
    for a in range(30):
        if a == p:
            col = ORANGE
        elif a == bl:
            col = VIOLET
        elif a in core:
            col = BLUE
        else:
            j = next(j for j, c in enumerate(cls) if a in c); col = ["#bfe6d6", "#f6dc9a", "#d3ccf2", "#f3c3b0", "#cfcec8"][j % 5]
        ax.scatter(*pos[a], s=520, color=col, edgecolor="white", zorder=3)
        ax.text(*pos[a], str(a), ha="center", va="center", fontsize=8, color="white" if a in core else INK, zorder=4)
    ax.set_title(f"Core of {q} (blue), bath clusters (pastels)"); ax.set_axis_off(); ax.set_aspect("equal")
    for x, (lab, col) in zip([0, 1.6, 3.4], [("probe", ORANGE), ("butterfly", VIOLET), ("core", BLUE)]):
        ax.scatter(x, -5.0, s=90, color=col); ax.text(x + 0.25, -5.0, lab, va="center", fontsize=10, color=INK2)
    note(fig, f"P4 circuit with probe qubit {p}. Labels are qubits at the start of the circuit; with SWAPs absorbed, "
              f"the butterfly on site 14 ends up on label {bl}.\nPastels: {len(cls)} bath clusters of at most 4 qubits, "
              "each simulated exactly and coupled to the core only through sampled Z fields.", y=0.02)
    save(fig, "02_core_and_bath")


# 3. corr2 vs core size and histories -----------------------------------------------
def fig_sweep():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, C, qs in [(axs[0], "Y4", [12, 16, 20]), (axs[1], "P4", [20, 24])]:
        for H, col in [(1, MUTED), (8, BLUE), (32, ORANGE)]:
            xs, ys = [], []
            for q in qs:
                d = full(C, f"ccs_q{q}_H{H}")
                if d:
                    xs.append(q); ys.append(score(C, d)["corr2"])
            if xs:
                ax.plot(xs, ys, "-o", color=col, lw=2, ms=7, label=f"CCS, {H} histor{'y' if H == 1 else 'ies'}")
                dx, dy, ha = {1: (0.3, -0.07, "left"), 8: (-0.25, 0.03, "right"), 32: (0.35, -0.0, "left")}[H]
                for x, y in zip(xs, ys):
                    if H == 8:  # label the main series only; the others are in the post text
                        ax.text(x + dx * (qs[-1] - qs[0]) / 8, y + dy, f"{y:.2f}", ha=ha, fontsize=9, color=col)
        d = full(C, PP) if C == "P4" else None
        if C == "Y4":
            d = load(C, "gpu_1e-5_2e-5_3e-5"); lab = "Pauli-path GPU, tightest δ (12 circuits)"
        else:
            lab = "Pauli-path GPU, tightest δ (all 30)"
        if d:
            ex = exact(C); ks = sorted(d)
            y = metrics([d[k] for k in ks], [ex[k] for k in ks])["corr2"]
            ax.axhline(y, color=RED, ls="--", lw=1.5, label=lab)
        ax.set_title(f"{C}: {NQ[C]} qubits, {FAMILIES[C]['shape'][2]} cycles")
        ax.set_xlabel("core size q (qubits kept quantum)"); ax.set_xticks(qs); ax.set_ylim(0, 1.08)
        ax.legend(loc="lower right", fontsize=9)
    axs[0].set_ylabel("corr² against exact (hackathon metric)")
    save(fig, "03_sweep")


# 4. Bath matters ------------------------------------------------------------------
def fig_bath():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labs, ys = [], []
    for tag, lab in [("ccs_q20_H1_nobath", "no bath"), ("ccs_q20_H1", "1 history"), ("ccs_q20_H8", "8 histories"), ("ccs_q20_H32", "32 histories")]:
        d = full("P4", tag)
        if d:
            labs.append(lab); ys.append(score("P4", d)["corr2"])
    cols = [MUTED] + [BLUE] * (len(ys) - 1)
    ax.bar(labs, ys, color=cols, width=0.6)
    for i, y in enumerate(ys):
        ax.text(i, y - 0.06, f"{y:.2f}", ha="center", fontsize=11, color="white", fontweight="bold")
    d = full("P4", PP)
    if d:
        y = score("P4", d)["corr2"]; ax.axhline(y, color=RED, ls="--", lw=1.5, label=f"Pauli-path GPU ({y:.2f})"); ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, 1.15); ax.grid(axis="x", visible=False); ax.set_ylabel("corr² against exact")
    ax.set_title("P4, core of 20: the random bath is worth having")
    note(fig, "'No bath' keeps the 20-qubit core and drops every core-bath interaction. Same core in all four bars.")
    save(fig, "04_bath_effect")


# 5. Parity: CCS vs Pauli-path ----------------------------------------------------------
def best_ccs(C="P4"):
    """The configuration the post's headline numbers use."""
    tag = "ccs_q24_H8"; d = full(C, tag)
    return tag, d, score(C, d)


def fig_parity():
    ex = exact("P4"); tag, dc, mc = best_ccs(); dp = full("P4", PP); mp = score("P4", dp)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    lim = max(abs(v) for v in ex.values()) * 1.15
    for ax, d, m, col, ttl in [(axs[0], dp, mp, RED, "Pauli-path (GPU, cloud)"), (axs[1], dc, mc, BLUE, f"CCS ({tag.split('_')[1][1:]}-qubit core, {tag.split('_')[2][1:]} histories, laptop)")]:
        ks = sorted(d)
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls=":")
        ax.scatter([ex[k] for k in ks], [d[k] for k in ks], s=40, color=col, alpha=0.85, edgecolor="white", zorder=3)
        ax.set_title(ttl, fontsize=12); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.text(0.04, 0.95, f"corr² {m['corr2']:.3f}\nslope {m['slope']:.2f}\nRMSE {m['rmse']:.4f}", transform=ax.transAxes, va="top", fontsize=10, color=INK)
        ax.set_xlabel("exact ⟨Z⟩")
    axs[0].set_ylabel("predicted ⟨Z⟩")
    note(fig, "P4: 30 qubits, 5×6 fSim grid, 10 cycles, 30 circuits (one per probe qubit). Dotted line: perfect prediction. "
              "Slope < 1 means values shrunk toward zero.", y=-0.01)
    save(fig, "05_parity")


# 6. Per-circuit profile ---------------------------------------------------------------
def fig_profile():
    ex = exact("P4"); tag, dc, _ = best_ccs(); dp = full("P4", PP)
    ks = sorted(ex)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(ks, [ex[k] for k in ks], color=INK, lw=1.4, ls="--", label="exact", zorder=2)
    ax.plot(ks, [dc[k] for k in ks], "-o", color=BLUE, lw=1.8, ms=5, label="CCS", zorder=3)
    ax.plot(ks, [dp[k] for k in ks], "s", color=RED, ms=5, mfc="none", label="Pauli-path", zorder=4)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("probe qubit (circuit index)"); ax.set_ylabel("⟨Z⟩"); ax.legend(ncol=3, loc="lower left")
    ax.set_title("Every P4 circuit: CCS tracks the exact curve, Pauli-path flattens it")
    save(fig, "06_profile")


# 7. Core selection ablation --------------------------------------------------------------
def fig_ablation():
    rows = []
    for C, q in [("Y4", 16), ("Y4", 20), ("P4", 20)]:
        r = []
        for mode, suf in [("influence score (paper)", ""), ("nearest to probe", "_distance"), ("random", "_random")]:
            d = full(C, f"ccs_q{q}_H8{suf}")
            r.append(score(C, d)["corr2"] if d else np.nan)
        rows.append((f"{C}, core {q}", r))
    if all(np.isnan(r).all() for _, r in rows[:]):
        return
    fig, ax = plt.subplots(figsize=(9, 3.9))
    w = 0.26; x = np.arange(len(rows))
    for j, (lab, col) in enumerate([("influence score (paper)", BLUE), ("nearest to probe on the chip", AQUA), ("random qubits", MUTED)]):
        ys = [r[j] for _, r in rows]
        ax.bar(x + (j - 1) * w, ys, w, color=col, label=lab)
        for xi, y in zip(x, ys):
            if not np.isnan(y):
                ax.text(xi + (j - 1) * w, y + 0.015, f"{y:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 1.25); ax.grid(axis="x", visible=False)
    ax.set_ylabel("corr² against exact"); ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_title("Which qubits you keep matters as much as how many")
    note(fig, "All runs use 8 bath histories. Probe and butterfly are always in the core; the rule only picks the rest.")
    save(fig, "07_core_selection")


# 8. Cost vs accuracy -----------------------------------------------------------------
def fig_cost():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pts = []
    for tag in sorted(os.path.basename(p).split("__")[1][:-6] for p in glob.glob(f"{ROOT}/results/P4__ccs_q*_H*.jsonl")):
        if any(s in tag for s in ("random", "distance", "nobath", "_c")):
            continue
        d = full("P4", tag)
        if d:
            pts.append((np.median(walls("P4", tag)), score("P4", d)["corr2"], tag))
    for t, c, tag in pts:
        ax.scatter(t, c, s=70, color=BLUE, zorder=3)
        q, H = tag.split("_")[1][1:], tag.split("_")[2][1:]
        ax.annotate(f"core {q}, H={H}", (t, c), xytext=(6, -12), textcoords="offset points", fontsize=9, color=INK2)
    d = full("P4", PP)
    if d:
        t, c = np.median(walls("P4", PP)), score("P4", d)["corr2"]
        ax.scatter(t, c, s=90, marker="s", color=RED, zorder=3)
        ax.annotate("Pauli-path, cloud A100\n(incl. queue/overhead)", (t, c), xytext=(6, -22), textcoords="offset points", fontsize=9, color=RED)
    ax.set_xscale("log"); ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("median wall time per circuit (s)"); ax.set_ylabel("corr² against exact")
    ax.set_title("P4: accuracy per second")
    note(fig, "CCS: 12-core MacBook CPU, Qiskit Aer single precision, while other jobs were sometimes running. "
              "Pauli-path: BlueQubit job wall time, which includes queueing.", y=-0.03)
    save(fig, "08_cost")


# 9. When does the core hold the whole path? ------------------------------------------
def fig_onpath():
    U = fsim_grid(5, 6, 10, seed=1); ops, loc = moving_frame(U)
    rel = np.array([int((influence(ops, 30, p, loc[14]) > 0).sum()) for p in range(30)])
    ex = exact("P4"); dp = full("P4", PP)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (tag, q) in zip(axs, [("ccs_q20_H8", 20), ("ccs_q24_H8", 24)]):
        d = full("P4", tag)
        if not d:
            continue
        jit = rng.uniform(-0.18, 0.18, 30)
        ax.axvspan(q + 0.5, 29, color="#f3f2ee", zorder=0)
        ax.axvline(q + 0.5, color=MUTED, lw=1, ls=":")
        ax.text(q + 0.7, 1.01, "some on-path qubits in the bath", transform=ax.get_xaxis_transform(), va="bottom", fontsize=9, color=INK2)
        ax.text(q + 0.3, 1.01, "core holds the whole path", transform=ax.get_xaxis_transform(), va="bottom", ha="right", fontsize=9, color=INK2)
        ax.scatter(rel - 0.2 + jit * 0.3, [abs(dp[k] - ex[k]) for k in range(30)], s=34, marker="s", facecolor="none", edgecolor=RED, label="Pauli-path", zorder=3)
        ax.scatter(rel + 0.2 + jit * 0.3, [abs(d[k] - ex[k]) for k in range(30)], s=34, color=BLUE, label="CCS", zorder=4)
        ax.set_yscale("log"); ax.set_xlim(16, 29); ax.set_xlabel("qubits on a probe→butterfly path (influence score > 0)")
        ax.set_title(f"Core of {q} (8 histories)", pad=22)
    axs[0].set_ylabel("|prediction − exact|")
    axs[1].legend(loc="upper right", bbox_to_anchor=(1.0, -0.16), ncol=2, fontsize=10)
    note(fig, "P4, one point per circuit. Each circuit has its own set of qubits on a time-ordered path from probe to butterfly.", y=-0.01)
    save(fig, "09_on_path")


if __name__ == "__main__":
    for f in [fig_cover, fig_frame, fig_core, fig_sweep, fig_bath, fig_parity, fig_profile, fig_ablation, fig_cost, fig_onpath]:
        f()
