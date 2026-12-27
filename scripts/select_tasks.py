#!/usr/bin/env python3
"""select_tasks.py DATA: draws the 140 tasks and writes tasks.json (prompts and right answers; not for publishing, it holds text of the test sets).
DATA holds gsm8k-test.jsonl, math500-test.jsonl and HumanEval.jsonl.gz, see REPRODUCE.md. A task's number is its row in that file, counted from 0."""
import gzip, json, random, sys
D = sys.argv[1]; SEED = 20261226
BOX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
RAW = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"   # the model's chat template with thinking on
load = lambda f: [json.loads(x) for x in (gzip.open if f.endswith(".gz") else open)(f"{D}/{f}", "rt") if x.strip()]
code = lambda r: "Complete the following Python function. Answer with one Python code block that holds the complete function, with the imports it needs.\n\n```python\n" + r["prompt"].rstrip() + "\n```"
SETS = [("gsm8k", "gsm8k-test.jsonl", 40, lambda r: r["question"].strip() + BOX, lambda r: r["answer"].split("####")[-1].strip()),
        ("math", "math500-test.jsonl", 60, lambda r: r["problem"].strip() + BOX, lambda r: r["answer"]),
        ("humaneval", "HumanEval.jsonl.gz", 40, code, lambda r: dict(prompt=r["prompt"], test=r["test"], entry=r["entry_point"]))]
rnd = random.Random(SEED); out = {}   # one generator for the three draws, in this order
for name, f, n, ask, want in SETS:
    rows = load(f)
    for i in sorted(rnd.sample(range(len(rows)), n)): out[f"{name}/{i}"] = dict(prompt=RAW.format(ask(rows[i])), answer=want(rows[i]))
json.dump(out, open("tasks.json", "w"), indent=1); print(len(out), "tasks")
