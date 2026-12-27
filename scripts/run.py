#!/usr/bin/env python3
"""run.py URL SETTING RUN CHATS: sends every task to a running server (OpenAI-style /v1/completions) and appends the answers to answers/SETTING.jsonl.
SETTING is only the name in the results, for example run2_told4; which loops run and which number is told is set where the server is started. RUN 1 uses request seed 9001, RUN 2 uses 9002.
Finished answers are skipped. This is a short version of the runner used for the results, with the same requests."""
import concurrent.futures, json, os, sys, threading, urllib.request
url, setting, run, chats = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); T = json.load(open("tasks.json")); os.makedirs("answers", exist_ok=True)
F = f"answers/{setting}.jsonl"; done = {(r["task"], r["run"]) for r in map(json.loads, open(F))} if os.path.exists(F) else set(); lock = threading.Lock()
def post(path, b): return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(b).encode(), {"content-type": "application/json"}), timeout=7200))
def ask(k):
    d = post("/v1/completions", dict(model=os.environ.get("MODEL", "dory"), prompt=T[k]["prompt"], max_tokens=8192, seed=9000 + run, temperature=1.0, top_p=0.95, top_k=0, min_p=0)); c = d["choices"][0]
    with lock, open(F, "a") as f: f.write(json.dumps(dict(task=k, run=run, seed=9000 + run, tokens=d["usage"]["completion_tokens"], finished=c["finish_reason"] == "stop", text=c["text"])) + "\n")
def mix(ids):   # the three sets spread evenly, so that a run that is cut short holds all of them
    g = {}
    for i in ids: g.setdefault(i.split("/")[0], []).append(i)
    return [x for _, _, x in sorted(((k + .5) / len(v), n, x) for n, v in enumerate(g.values()) for k, x in enumerate(v))]
with concurrent.futures.ThreadPoolExecutor(chats) as ex: list(ex.map(ask, [k for k in mix(T) if (k, run) not in done]))
print("done:", F)
