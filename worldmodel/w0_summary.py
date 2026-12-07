"""Summarize a W0 run (w0.py summary.json): PSNR and timing by horizon / variant / camera / label, and the
PSNR-vs-time curve. Spike only, nothing here is reported."""
import json, sys
from collections import defaultdict
import numpy as np

s = json.load(open(sys.argv[1]))
rows = s["rows"]
print(f"device {s['device']}  ctx {s['ctx']}  peak GPU memory {s['peak_MB']} MB  compile s {s['compile_s']}")
print(f"clips {len({r['attempt'] for r in rows})}  recon PSNR {np.mean([r['psnr_recon'] for r in rows if r['G'] == s['gens'][0] and r['variant'] == 'zero']):.2f}")


def table(keyf, title):
    g = defaultdict(list)
    for r in rows: g[keyf(r)].append(r)
    print(f"\n{title}")
    for k in sorted(g):
        v = g[k]
        print(" ", k, f"n={len(v)} psnr={np.mean([r['psnr'] for r in v]):.2f} last={np.mean([r['psnr_curve'][-1] for r in v]):.2f} "
                      f"sec={np.median([r['sec'] for r in v]):.2f}")


table(lambda r: (r["G"], r["variant"]), "by horizon, variant")
G = s["gens"][-1]
for key in ["cam", "label"]:
    table(lambda r, key=key: (r["variant"], r[key]) if r["G"] == G else ("-",), f"G={G} by variant, {key}")

print(f"\nG={G}: PSNR by future second (convert - zero)")
cur = {v: np.mean([r["psnr_curve"] for r in rows if r["G"] == G and r["variant"] == v], 0) for v in ["convert", "zero"]}
for t in range(4, G, 5):
    print(f"  +{(t + 1) / 5:.1f}s  convert {cur['convert'][t]:.2f}  zero {cur['zero'][t]:.2f}  diff {cur['convert'][t] - cur['zero'][t]:+.2f}")
pair = [(a["psnr"] - b["psnr"]) for a in rows for b in rows if a["G"] == b["G"] == G and a["attempt"] == b["attempt"]
        and a["cam"] == b["cam"] and a["variant"] == "convert" and b["variant"] == "zero"]
print(f"  convert > zero in {sum(p > 0 for p in pair)}/{len(pair)} clip-cams, mean diff {np.mean(pair):+.2f}")
