#!/usr/bin/env python3
"""grade.py: grades answers/*.jsonl against tasks.json and writes answers.csv, one row an answer, without any text.
Only what follows </think> is graded; an answer that never got there counts as wrong. HumanEval code runs in bubblewrap (bwrap): no network, no access to your files."""
import csv, glob, json, os, re, shutil, subprocess, tempfile
BW = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc/alternatives", "/etc/alternatives", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
      "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work", "--setenv", "LANG", "C.UTF-8"]
def sandbox(root, cmd, timeout=60):
    try: p = subprocess.run(BW + ["--bind", root, "/work", "--chdir", "/work", "/bin/bash", "-c", "ulimit -v 4000000 -t 60 -f 200000; " + cmd], capture_output=True, timeout=timeout); return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired: return 124, "timed out"
def boxed(t):
    i = t.rfind("\\boxed")
    if i < 0: return None
    j = t.find("{", i)
    if j < 0: m = re.match(r"\s+(-?[\w.,/]*\w)", t[i + 6:]); return m[1] if m else None
    d = 0
    if t[i + 6:j].strip():   # \boxed 5
        m = re.match(r"\s+(-?[\w.,/]*\w)", t[i + 6:]); return m[1] if m else None
    for k in range(j, len(t)):
        d += {"{": 1, "}": -1}.get(t[k], 0)
        if d == 0: return t[j + 1:k]
    return None
def norm(s):
    s = str(s).strip().strip("$").strip().replace("{,}", ",")
    s = re.sub(r"\\(?:text|mbox|mathrm|textbf|mathbf)\s*\{([^{}]*)\}", r"\1", s); s = re.sub(r"\\[dtc]frac", r"\\frac", s); s = re.sub(r"\\left|\\right|\\[!,;: ]|\\displaystyle|\\\$|\$|\\%|%|~|\\cdot(?=\s*$)", "", s)
    s = re.sub(r"\\frac\s*(\w)\s*(\w)", r"\\frac{\1}{\2}", s); s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*(\w)", r"\\frac{\1}{\2}", s); s = re.sub(r"\\sqrt\s*(\w)", r"\\sqrt{\1}", s); s = re.sub(r"\^\{?\\circ\}?|\\circ|\\degree", "", s)
    s = re.sub(r"(?<=\d)[,](?=\d{3}(?!\d))(?![^(\[]*[)\]])", "", s); s = re.sub(r"^\s*[a-zA-Z]\w?\s*(?:=|\\in)\s*", "", s); s = re.sub(r"\s+", "", s).rstrip("."); s = re.sub(r"(?<!\d)\.(\d)", r"0.\1", s); return re.sub(r"(\d+\.\d*?)0+$", r"\1", s).rstrip(".")
def value(s):   # numbers, fractions and roots only
    x = norm(s)
    for _ in range(4): x = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", x); x = re.sub(r"\\sqrt\{([^{}]*)\}", r"((\1)**0.5)", x)
    x = x.replace("\\pi", "(3.141592653589793)").replace("^", "**").replace("{", "(").replace("}", ")"); x = re.sub(r"(?<=[\d)])\(", "*(", x)
    if not re.fullmatch(r"[\d.+\-*/() ]+", x) or len(x) > 120 or re.search(r"\*\*\(?\d{3,}", x) or x.count("**") > 6: return None
    try: v = eval(x, {"__builtins__": {}}); return float(v) if isinstance(v, (int, float)) else None
    except Exception: return None
def same(g, w):
    if re.search(r"\d,\s+-?\d", str(w)) and str(w).strip()[:1] not in "([\\":   # several numbers in any order; "200,100" must not become 200100
        W, A = re.split(r",\s*", str(w)), re.split(r",\s*", str(g).strip().strip("$")); return len(A) == len(W) and all(any(same(x, y) for x in A) for y in W)
    a, b = norm(g), norm(w)
    if a == b or a.lower() == b.lower(): return True
    u, v = value(g), value(w)
    if u is None and v is not None: u = value(re.sub(r"\s*\\?(?:text|mbox|mathrm)\s*\{[^{}]*\}(?:\^\{?\d\}?)?\s*$|(?<=\d)\s+[A-Za-z][A-Za-z ]*$", "", str(g).strip().strip("$")))   # a unit after the number
    if u is not None and v is not None: return abs(u - v) <= 1e-6 * max(1, abs(v))
    if "," in b and b[:1] not in "([": return sorted(a.split(",")) == sorted(b.split(","))   # several solutions in any order
    return False
def humaneval(k, text):
    bl = re.findall(r"^[ \t]*```[a-zA-Z0-9]*[ \t]*\n(.*?)^[ \t]*```[ \t]*$", text + "\n", re.S | re.M); c = [b for b in bl if f"def {k['entry']}" in b]
    if not c: return None
    pre = k["prompt"][:k["prompt"].rindex(f"def {k['entry']}")]; d = tempfile.mkdtemp(prefix="dory-he-")   # imports and helper functions the task itself gives
    try:
        open(d + "/t.py", "w").write(pre + "\n" + c[-1] + "\n" + k["test"] + f"\ncheck({k['entry']})\nprint('@@PASS')\n"); rc, o = sandbox(d, "timeout 15 python3 t.py", 25); return rc == 0 and "@@PASS" in o
    finally: shutil.rmtree(d)
def right(id, text, k):   # k: the right answer from tasks.json
    if id.startswith("humaneval/"): return humaneval(k, text)
    b = boxed(text)
    if b is None and id.startswith("gsm8k/"): n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text); b = n[-1] if n else None
    if b is not None and id.startswith("gsm8k/"): n = re.findall(r"-?\d[\d,]*(?:\.\d+)?", b.replace("\\!", "").replace("{,}", ",")); b = n[0] if len(n) == 1 else b
    return None if b is None else same(b, k)
def main():
    T = json.load(open("tasks.json"))
    with open("answers.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow("setting run dataset task_number request_seed tokens finished right".split())
        for p in sorted(glob.glob("answers/*.jsonl")):
            for r in map(json.loads, open(p)):
                _, end, text = r["text"].partition("</think>"); d, n = r["task"].split("/"); w.writerow([os.path.basename(p)[:-6], r["run"], d, n, r["seed"], r["tokens"], "yes" if r["finished"] else "no", "yes" if right(r["task"], text if end else "", T[r["task"]]["answer"]) is True else "no"])
if __name__ == "__main__": main()
