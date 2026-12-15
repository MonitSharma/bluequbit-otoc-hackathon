"""Benchmark CCS on the fSim look-alikes against exact values.

python src/ccs_bench.py Y4 q=20 H=8 [cmax=4] [nobath] [core=influence_max|influence|random|distance] [threads=N] [qs=0,1,2]
The default core rule here is influence_max (max over paths), which produced the existing Y4/P4 results and
the figures in blog/ccs_followup.md; core=influence selects the sum-over-paths rule now used for the Willow runs.
Appends one line per circuit to results/<C>__ccs_q<q>_H<H>[...].jsonl (resumable) and prints corr2/SNR/RMSE.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from synth import fsim_grid, snake_index
from ccs import ccs
from compare import exact, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = {"Y4": dict(shape=(5, 5, 8), bfly=12), "P4": dict(shape=(5, 6, 10), bfly=14)}


def metrics(pred, ref):
    pred, ref = np.asarray(pred), np.asarray(ref)
    rho = np.corrcoef(pred, ref)[0, 1]
    return dict(corr2=rho ** 2, snr=1 / np.sqrt(2 * (1 - rho)), rmse=float(np.sqrt(np.mean((pred - ref) ** 2))),
                slope=float(np.polyfit(ref, pred, 1)[0]))


def main():
    C = sys.argv[1]
    kw = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    q, H, cmax = int(kw.get("q", 20)), int(kw.get("H", 4)), int(kw.get("cmax", 4))
    nobath = "nobath" in sys.argv
    mode, threads = kw.get("core", "influence_max"), int(kw.get("threads", 0))
    fam = FAMILIES[C]
    U = fsim_grid(*fam["shape"], seed=1)
    n = U.num_qubits
    qs = [int(x) for x in kw["qs"].split(",")] if "qs" in kw else list(range(n))
    tag = f"ccs_q{q}_H{H}" + (f"_c{cmax}" if cmax != 4 else "") + ("_nobath" if nobath else "") + ("" if mode == "influence_max" else f"_{mode}")
    path = f"{ROOT}/results/{C}__{tag}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["q"] for l in open(path)}
    R, Cc, _ = fam["shape"]
    rc = {snake_index(r, c, Cc): (r, c) for r in range(R) for c in range(Cc)}
    for p in qs:
        dist = [abs(rc[a][0] - rc[p][0]) + abs(rc[a][1] - rc[p][1]) for a in range(n)]
        if p in done:
            continue
        t = time.time()
        v, hist, info = ccs(U, fam["bfly"], p, q=q, H=H, cmax=cmax, seed=p, no_bath=nobath,
                           core_mode=mode, dist=dist, threads=threads)
        rec = dict(q=p, value=v, hist=hist, wall=round(time.time() - t, 1), core=info["core"])
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(p, round(v, 4), f"{rec['wall']}s", flush=True)
    ex = exact(C)
    d = load(C, tag)
    ks = sorted(k for k in d if k in ex)
    m = metrics([d[k] for k in ks], [ex[k] for k in ks])
    print(tag, f"n={len(ks)}", {k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
