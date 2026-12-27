#!/usr/bin/env python3
"""analyze_llama_cpp.py LLAMA_CPP.csv ANSWERS.csv: prints the tables of results/llama_cpp.md, with the Basalt answers to the same 40 tasks beside them. Unfinished answers count as 8,192 tokens."""
import csv, math, sys
import numpy as np
def read(p): return [dict(r, tokens=min(8192, int(r["tokens"])), right=r["right"] == "yes", finished=r["finished"] == "yes") for r in csv.DictReader(open(p)) if r["dataset"] == "gsm8k"]
L, B = read(sys.argv[1]), read(sys.argv[2]); rng = np.random.default_rng(1)
def ci(v): v = np.array(v, float); m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return v.mean(), *np.percentile(m, [2.5, 97.5])
def get(R, s, run): return {r["task_number"]: r for r in R if r["setting"] == s and r["run"] == run}
rows = [("llama.cpp", L, "1"), ("Basalt, run 1", B, "1"), ("Basalt, run 2", B, "2")]
print("| Program | Loops run | Told | Right | Unfinished | Tokens, geometric mean | Median |\n|---|---|---|---|---|---|---|")
for n in "12":
    for name, R, run in rows:
        for t in dict.fromkeys((n, "4")):
            X = get(R, f"run{n}_told{t}", run).values()
            if X: print(f"| {name} | {n} | {t}{' (true)' if t == n else ''} | {sum(r['right'] for r in X)}/{len(X)} | {sum(not r['finished'] for r in X)} | {math.exp(np.mean([math.log(r['tokens']) for r in X])):,.0f} | {np.median([r['tokens'] for r in X]):,.0f} |")
print("\n| Comparison | Program | Length, all 40 pairs | Length, only pairs where both finished | Right answers, points | Became right / wrong |\n|---|---|---|---|---|---|")
for n in "12":
    for name, R, run in rows:
        a, b = get(R, f"run{n}_told4", run), get(R, f"run{n}_told{n}", run); K = sorted(b)
        if not a: continue
        f = lambda K: "{:.2f} [{:.2f}, {:.2f}]".format(*(math.exp(x) for x in ci([math.log(a[k]["tokens"] / b[k]["tokens"]) for k in K]))); E = [k for k in K if a[k]["finished"] and b[k]["finished"]]
        print(f"| {n} told 4 / {n} | {name} | {f(K)} | {f(E)} ({len(E)}) | " + "{:+.1f} [{:+.1f}, {:+.1f}]".format(*ci([100 * (a[k]["right"] - b[k]["right"]) for k in K])) + f" | {sum(a[k]['right'] and not b[k]['right'] for k in K)} / {sum(b[k]['right'] and not a[k]['right'] for k in K)} |")
