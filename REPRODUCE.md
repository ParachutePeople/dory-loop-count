# How to repeat it

Needs Python 3 with numpy, and `bwrap` (bubblewrap) for grading the code tasks. Run everything from one folder.

## 1. Tasks
Download these three files into `data/`. They are not in this repository.

| Save as | Source, pinned | SHA-256 |
|---|---|---|
| `gsm8k-test.jsonl` | [openai/grade-school-math](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| `math500-test.jsonl` | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl) | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| `HumanEval.jsonl.gz` | [openai/human-eval](https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |

`python3 scripts/select_tasks.py data` draws the same 140 tasks (seed 20261226) and writes `tasks.json`. The numbers drawn are in `results/answers.csv`.

## 2. Basalt, all settings
1. Take [Basalt pull request 4612](https://github.com/jesdga95/basalt/pull/4612) at commit `6f4b55b5f`, `git apply patch/label.patch`, and build it as Basalt describes. We ran it merged with main at `7f694055b`; on the pull request alone we only checked that the patch applies.
2. Convert [the NVFP4 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) with Basalt's `tools/convert/convert.py`.
3. Start a server for each setting with `basalt serve --config config.json`. In the config: `"loops"` 1, 2 or 4, `"max-context"` 11520, and `"max-running"` 36, 18 or 11 (for 1, 2 or 4 loops; on 16 GB cards). In the environment: nothing for the true number, `BASALT_DORY_LOOP_LABEL=4` for "told 4", or `BASALT_DORY_OUT_LABEL=4` for "output block only". The engine log says which number is told.
4. `python3 scripts/run.py http://127.0.0.1:PORT run2_told4 1 18` (server, name of the setting, run 1 or 2, chats at once).

Sampling: temperature 1.0, top-p 0.95, nothing else; at most 8,192 tokens; request seed 9001 for run 1 and 9002 for run 2. The same seed does not give the same text again when the other chats beside it differ.

## 3. Grading and tables
`python3 scripts/grade.py` writes `answers.csv`; `python3 scripts/analyze.py answers.csv` prints the tables. With `results/answers.csv` it prints `results/tables.md`.

## 4. Without a patch, in llama.cpp
[NVIDIA's model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) links to a [llama.cpp fork](https://github.com/shan18/llama.cpp) (branch `nemotron-academia`, we used `c7a200958`; MIT license). It computes the budget as min(loops, max_loops) / max_loops, so lowering `max_loops` tells the model 4:

| Setting | Add to the command |
|---|---|
| 1 loop, true | `--override-kv dory2.num_loops=int:1,dory2.loop_conditioning.max_loops=int:4` |
| 1 loop told 4 | `--override-kv dory2.num_loops=int:1,dory2.loop_conditioning.max_loops=int:1` |
| 1 loop told 2 | `--override-kv dory2.num_loops=int:1,dory2.loop_conditioning.max_loops=int:2` |
| 2 loops, true | `--override-kv dory2.num_loops=int:2,dory2.loop_conditioning.max_loops=int:4` |
| 2 loops told 4 | `--override-kv dory2.num_loops=int:2,dory2.loop_conditioning.max_loops=int:2` |

"1 loop told 3" and "output block only" need a code change. We ran four of the rows, all but "1 loop told 2", and read the progress and the budget back from the running model: they were the intended ones in all four.

`scripts/dorycpu.cpp` sets the same two values through llama.cpp's public interface, answers many tasks side by side on the processor, and prints the progress and budget it reads back from the running model. It contains no llama.cpp code. Build it against the fork:

```
g++ -O3 -march=native -fopenmp -std=c++17 -I llama.cpp/include -I llama.cpp/ggml/include scripts/dorycpu.cpp -o dorycpu -L llama.cpp/build/bin -lllama -lggml -lggml-base -Wl,-rpath,llama.cpp/build/bin
./dorycpu MODEL.gguf LOOPS MAX_LOOPS TASKDIR OUTDIR 40 8 8192 9001
```

`TASKDIR` holds `list.txt` (one name a line) and one `NAME.txt` with the raw prompt for each. We ran 40 GSM8K tasks this way, with LOOPS and MAX_LOOPS 1 1, 1 4, 2 2 and 2 4: about 3 hours for the four on 8 processor cores. `python3 scripts/analyze_llama_cpp.py results/llama_cpp.csv results/answers.csv` prints the tables of `results/llama_cpp.md`.
