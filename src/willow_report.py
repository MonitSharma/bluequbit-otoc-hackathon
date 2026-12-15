"""Summarize Willow benchmark runs: SNR, Pearson r, RMSE against the reference of each dataset.

python src/willow_report.py            (prints a markdown table, writes results/willow/summary.json)

References: 27q -> our exact full C4 (results/willow/fig4b_27q__exact_otoc2.jsonl), minus nothing (full C4);
40q OTOC1 -> Google's exact values; 40q / 65q OTOC2 -> off-diagonal (full minus diagonal) against Google's
20-pair reference (40q) or experiment (65q); 95q OTOC1 -> experiment.
SNR = 1/sqrt(2(1-r)) (paper Eq. 10).
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from willow_io import reference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/willow"


def load(path):
    return {json.loads(l)["i"]: json.loads(l) for l in open(path)}


def metrics(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    return dict(n=len(x), r=round(r, 4), snr=round(1 / np.sqrt(2 * max(1 - r, 1e-12)), 2),
                rmse=float(f"{np.sqrt(np.mean((np.asarray(x) - np.asarray(y)) ** 2)):.3g}"))


def combine_cv(recs):
    from ccs_refine import combine
    est, _ = combine([recs[i] for i in sorted(recs)])
    return dict(zip(sorted(recs), est))


def emit(rows, name, tag, vals, recs):
    if name == "fig4b_27q":
        ref = {i: r["value"] for i, r in load(f"{OUT}/fig4b_27q__exact_otoc2.jsonl").items()}
        variants = [(vals, "full C4 vs exact")]
    else:
        R = np.asarray(reference(name)); ref = dict(enumerate(R))
        label = "vs " + {"40q_otoc1": "exact", "40q_otoc2": "Google 20-pair", "65q_otoc2": "experiment",
                         "95q_otoc1": "experiment"}.get(name, "reference")
        variants = [(vals, label)]
        if name.endswith("otoc2"):
            # one row per diagonal estimate: off-diagonal = full C4 - diagonal
            variants = []
            for dg in sorted(glob.glob(f"{OUT}/{name}__diag_*.jsonl")):
                D = {i: r["value"] for i, r in load(dg).items()}
                variants.append(({i: v - D[i] for i, v in vals.items() if i in D},
                                 "off-diag " + label + f" ({os.path.basename(dg).split('__')[1][:-6]})"))
    for v2, label in variants:
        ids = sorted(set(v2) & set(ref))
        if len(ids) < 5:
            continue
        m = metrics([v2[i] for i in ids], [ref[i] for i in ids])
        wall = [recs[i].get("wall", 0) for i in ids if i in recs]
        rows.append(dict(dataset=name, run=tag, against=label, median_s=float(np.median(wall)) if wall else None, **m))


def main():
    rows, extra = [], []
    files = sorted(glob.glob(f"{OUT}/*.jsonl"))
    for path in files:
        name, tag = os.path.basename(path)[:-6].split("__")
        if tag.startswith(("exact", "diag")):
            continue
        recs = load(path)
        vals = {i: r["value"] for i, r in recs.items()}
        if tag.startswith("nested"):
            vals = combine_cv(recs) if len(recs) > 2 else vals
        if "_sd" in tag:
            continue
        sib = sorted(glob.glob(path[:-6] + "_sd*.jsonl"))
        if sib:   # pool independent history batches (seedoff runs) with this one, circuit by circuit
            parts = [recs] + [load(f) for f in sib]
            common = set.intersection(*[set(p) for p in parts])
            if len(common) >= 5:
                hs = sum(len(p[min(common)].get("hist", [0])) for p in parts)
                pooled = {i: float(np.mean([p[i]["value"] for p in parts])) for i in common}
                extra.append((name, tag + f"+sd(H={hs})", pooled, recs))
        emit(rows, name, tag, vals, recs)
    for name, tag, vals, recs in extra:
        emit(rows, name, tag, vals, recs)
    print("| dataset | run | against | n | r | SNR | RMSE | median s |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['dataset']} | {r['run']} | {r['against']} | {r['n']} | {r['r']} | {r['snr']} | {r['rmse']} | {r['median_s']} |")
    json.dump(rows, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
