#!/usr/bin/env python3
"""analyze.py ANSWERS.csv: prints the tables of results/tables.md. Tasks are the unit of the bootstrap: a task with two runs counts once, with its mean."""
import collections, csv, math, sys
import numpy as np
G = {}
for r in csv.DictReader(open(sys.argv[1])): r["tokens"] = min(8192, int(r["tokens"])); r["right"] = r["right"] == "yes"; r["finished"] = r["finished"] == "yes"; r["id"] = f"{r['dataset']}/{r['task_number']}"; G[r["setting"], f"{r['id']}#{r['run']}"] = r
S = [("1", "1 (true)", "run1_told1"), ("1", "2", "run1_told2"), ("1", "3", "run1_told3"), ("1", "4", "run1_told4"), ("2", "2 (true)", "run2_told2"), ("2", "4", "run2_told4"), ("2", "4, output block only", "run2_output_told4"), ("4", "4 (true)", "run4_told4")]
rng = np.random.default_rng(1); sets = ("gsm8k", "math", "humaneval"); n = lambda X: f"{sum(r['right'] for r in X)}/{len(X)}"
def ci(v): v = np.array(v, float); m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return v.mean(), *np.percentile(m, [2.5, 97.5])
def pairs(a, b, runs): return [(G[a, k], G[b, k]) for (s, k) in sorted(G) if s == a and (b, k) in G and k[-1] in runs]
def by_task(P, f): d = collections.defaultdict(list); [d[x["id"]].append(f(x, y)) for x, y in P]; return [np.mean(v) for _, v in sorted(d.items())]
length = lambda x, y: math.log(x["tokens"] / y["tokens"]); right = lambda x, y: 100 * (x["right"] - y["right"])
print("| Loops run | Told | Run | GSM8K | MATH-500 | HumanEval | All | Right | Unfinished at 8,192 tokens (GSM8K, MATH-500, HumanEval) |\n|---|---|---|---|---|---|---|---|---|")
for run, told, s in S:
    for i in "12":
        X = [r for (a, k), r in G.items() if a == s and k[-1] == i]
        if X: U = [r for r in X if not r["finished"]]; print(f"| {run} | {told} | {i} | " + " | ".join(n([r for r in X if r["dataset"] == g]) for g in sets) + f" | {n(X)} | {100 * sum(r['right'] for r in X) / len(X):.1f}% | {len(U)} ({', '.join(str(sum(r['dataset'] == g for r in U)) for g in sets)}) |")
print("\n| Comparison | Runs | Length, all pairs (unfinished = 8,192) | Length, only pairs where both finished | Pairs | Right answers, points |\n|---|---|---|---|---|---|")
f = lambda c, u=1: "{:.2f} [{:.2f}, {:.2f}]".format(*(math.exp(x) for x in c)) if u else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*c)
for name, a, b, runs in (("1 told 2 / 1", "run1_told2", "run1_told1", "1"), ("1 told 3 / 1", "run1_told3", "run1_told1", "1"), ("1 told 4 / 1", "run1_told4", "run1_told1", "1"), ("2 told 4 / 2", "run2_told4", "run2_told2", "12"), ("2 told 4 / 2", "run2_told4", "run2_told2", "1"), ("2 told 4 / 2", "run2_told4", "run2_told2", "2"), ("2, output block only told 4 / 2", "run2_output_told4", "run2_told2", "1"), ("true 4 / true 2", "run4_told4", "run2_told2", "1"), ("true 4 / true 1", "run4_told4", "run1_told1", "1"), ("true 2 / true 1", "run2_told2", "run1_told1", "1")):
    P = pairs(a, b, runs)
    if P: E = [(x, y) for x, y in P if x["finished"] and y["finished"]]; print(f"| {name} | {' and '.join(runs)} | {f(ci(by_task(P, length)))} | {f(ci(by_task(E, length)))} | {len(E)} of {len(P)} | {f(ci(by_task(P, right)), 0)} |")
