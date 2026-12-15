"""Run exact references or CCS on Google's Willow OTOC circuits.

python src/willow_bench.py DATASET exact [kind=otoc2] [ids=0-49] [precision=double]
python src/willow_bench.py DATASET ccs q=21 H=8 [cmax=4|all] [enum] [L=2 dE=4 presc=connected] [cond]
                                       [kind=otoc2] [ids=0-49] [noroute] [threads=N] [backend=fp32|int8|aer]
                                       [core=influence|influence_max]  (influence = sum over paths)
                                       [seedoff=N]  independent bath histories, to pool with seedoff=0

python src/willow_bench.py DATASET diag [D=4096] [kmax=2] [pool=2048] [seeds=1]       diagonal part of C4 (Eqs. 23-26)
python src/willow_bench.py DATASET blocks [n=65536] [kmax=3] [kcone=16]   OTOC1 from coherent blocks (Methods E)
python src/willow_bench.py DATASET nested q=24 qs=20 H=4 Hs=64 [cond]     nested-core control-variate record

DATASET: fig4b_18q ... fig4b_36q, 40q_otoc1, 40q_otoc2, 65q_otoc2, 95q_otoc1
kind:    otoc1 | otoc2 (full C4). Default: otoc1 for *_otoc1 sets, otoc2 otherwise.
Writes results/willow/<DATASET>__<tag>.jsonl, one line per circuit (resumable).
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from willow import circuits, echo_otoc1, echo_otoc2, run_exact
from ccs import Problem, ccs_problem
from willow import cut
from otoc_diag import diag_estimate, otoc1_blocks
from ccs_refine import nested_pair

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/willow"; os.makedirs(OUT, exist_ok=True)


def ids_arg(s, n):
    if s is None:
        return list(range(n))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = map(int, part.split("-")); out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return [i for i in out if i < n]


def tag_of(mode, kw, flags, kind):
    if mode == "exact":
        return f"exact_{kind}"
    if mode == "diag":
        t = f"diag_D{kw.get('D', 4096)}_k{kw.get('kmax', 2)}"
        if kw.get("pool", "2048") != "2048": t += f"_p{kw['pool']}"
        if kw.get("seeds", "1") != "1": t += f"_s{kw['seeds']}"
        return t
    if mode == "blocks":
        return f"blocks_n{kw.get('n', 65536)}_k{kw.get('kmax', 3)}_c{kw.get('kcone', 16)}"
    if mode == "nested":
        return f"nested_{kind}_q{kw['q']}_qs{kw['qs']}_H{kw.get('H', 4)}_Hs{kw.get('Hs', 64)}" + ("_cond" if "cond" in flags else "")
    t = f"ccs_{kind}_q{kw.get('q', 20)}_H{kw.get('H', 4)}"
    if "cmax" in kw: t += f"_c{kw['cmax']}"
    if "enum" in flags: t += "_enum"
    if "L" in kw: t += f"_L{kw['L']}d{kw.get('dE', 4)}{kw.get('presc', 'connected')[:4]}"
    if "cond" in flags: t += "_cond"
    if "noroute" in flags: t += "_noroute"
    if kw.get("backend", "fp32") != "fp32": t += f"_{kw['backend']}"
    if kw.get("seedoff", "0") != "0": t += f"_sd{kw['seedoff']}"
    if kw.get("core", "influence") != "influence": t += "_imax" if kw["core"] == "influence_max" else f"_{kw['core']}"
    return t


def load_results(name, tag):
    p = f"{OUT}/{name}__{tag}.jsonl"
    if not os.path.exists(p):
        return {}
    return {json.loads(l)["i"]: json.loads(l)["value"] for l in open(p)}


def main():
    name, mode = sys.argv[1], sys.argv[2]
    kw = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    flags = {a for a in sys.argv[3:] if "=" not in a}
    kind = kw.get("kind", "otoc1" if name.endswith("otoc1") else "otoc2")
    W = circuits(name)
    ids = ids_arg(kw.get("ids"), len(W))
    tag = tag_of(mode, kw, flags, kind)
    path = f"{OUT}/{name}__{tag}.jsonl"
    done = set(load_results(name, tag))
    threads = int(kw.get("threads", 0))
    for i in ids:
        if i in done:
            continue
        w = W[i]
        t = time.time()
        if mode == "exact":
            qc = echo_otoc1(w) if kind == "otoc1" else echo_otoc2(w)
            v = run_exact([qc], kw.get("precision", "double"), threads)[0]
            rec = dict(i=i, value=v)
        elif mode == "diag":
            vs = []
            for s in range(int(kw.get("seeds", 1))):   # independent pools; the spread across seeds is the honest error
                v, f, inf = diag_estimate(w, cut(name, w.depth), D=int(kw.get("D", 4096)), n_pool=int(kw.get("pool", 2048)),
                                          kmax=int(kw.get("kmax", 2)), seed=i + 1000 * s, return_all=True)
                vs.append(v)
            v = float(np.mean(vs))
            rec = dict(i=i, value=v, seeds=vs, sem=float(np.std(f) / np.sqrt(len(f))), **inf)
        elif mode == "blocks":
            v, inf = otoc1_blocks(w, n=int(kw.get("n", 65536)), kmax=int(kw.get("kmax", 3)),
                                  kcone=int(kw.get("kcone", 16)), seed=i)
            rec = dict(i=i, value=v, **inf)
        elif mode == "nested":
            P = Problem(w.U(), w.bfly, w.probe, kind)
            r = nested_pair(P, int(kw["q"]), int(kw["qs"]), int(kw.get("H", 4)), int(kw.get("Hs", 64)),
                            cmax=int(kw.get("cmax", 4)), seed=i, backend=kw.get("backend", "fp32"),
                            threads=threads, cond_avg="cond" in flags)
            v = r["y"]; rec = dict(i=i, value=v, **r)
        else:
            P = Problem(w.U(), w.bfly, w.probe, kind)
            cmax = kw.get("cmax", "4")
            v, hist, info = ccs_problem(
                P, q=int(kw.get("q", 20)), H=int(kw.get("H", 4)), cmax=None if cmax == "all" else int(cmax),
                seed=i + 100000 * int(kw.get("seedoff", 0)), enumerate_all="enum" in flags, L=int(kw.get("L", 0)), dE=int(kw.get("dE", 4)),
                prescription=kw.get("presc", "connected"), cond_avg="cond" in flags,
                use_route="noroute" not in flags, core_mode=kw.get("core", "influence"), threads=threads, precision=kw.get("precision", "single"),
                backend=kw.get("backend", "fp32"))
            rec = dict(i=i, value=v, hist=hist, core=info["core"], n_clusters=len(info["clusters"]),
                       coherent=info.get("coherent"), n_hist=len(hist))
        rec["wall"] = round(time.time() - t, 1)
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(i, round(v, 6), f"{rec['wall']}s", flush=True)


if __name__ == "__main__":
    main()
