# The same test in llama.cpp

160 answers in `llama_cpp.csv`, made with [NVIDIA's linked llama.cpp fork](https://github.com/shan18/llama.cpp) (`c7a200958`), unpatched, on a processor, with the BF16 GGUF. The false number is set with `max_loops` alone. The program reads the progress and the budget back from the running model; they were the intended ones in all four settings. The 40 GSM8K tasks are the same as in Basalt, one answer for each task and setting. The rules were written before the run: `criteria.md`, last part.

- **1 loop told 4: repeated.** Longer, and fewer right answers.
- **2 loops told 4: half repeated.** Longer, but no fewer right answers. With 40 tasks a small loss cannot be ruled out.

Both programs ran the same model in different number formats, so this speaks for the model and not for one program. It says nothing about other models. GSM8K shows more extra length than all 140 tasks together (`tables.md`), so do not read 3.56 as the general size.

Made by `scripts/analyze_llama_cpp.py`:

| Program | Loops run | Told | Right | Unfinished | Tokens, geometric mean | Median |
|---|---|---|---|---|---|---|
| llama.cpp | 1 | 1 (true) | 37/40 | 2 | 1,028 | 888 |
| llama.cpp | 1 | 4 | 21/40 | 5 | 3,658 | 4,080 |
| Basalt, run 1 | 1 | 1 (true) | 35/40 | 3 | 1,136 | 805 |
| Basalt, run 1 | 1 | 4 | 23/40 | 8 | 2,920 | 3,138 |
| llama.cpp | 2 | 2 (true) | 36/40 | 0 | 919 | 706 |
| llama.cpp | 2 | 4 | 37/40 | 1 | 1,504 | 1,332 |
| Basalt, run 1 | 2 | 2 (true) | 36/40 | 1 | 901 | 686 |
| Basalt, run 1 | 2 | 4 | 35/40 | 0 | 1,538 | 1,454 |
| Basalt, run 2 | 2 | 2 (true) | 37/40 | 2 | 995 | 769 |
| Basalt, run 2 | 2 | 4 | 34/40 | 2 | 1,433 | 1,296 |

| Comparison | Program | Length, all 40 pairs | Length, only pairs where both finished | Right answers, points | Became right / wrong |
|---|---|---|---|---|---|
| 1 told 4 / 1 | llama.cpp | 3.56 [2.59, 4.86] | 3.57 [2.67, 4.84] (33) | -40.0 [-55.0, -25.0] | 0 / 16 |
| 1 told 4 / 1 | Basalt, run 1 | 2.57 [1.93, 3.39] | 2.99 [2.35, 3.78] (30) | -30.0 [-47.5, -12.5] | 2 / 14 |
| 2 told 4 / 2 | llama.cpp | 1.64 [1.37, 1.96] | 1.64 [1.38, 1.97] (39) | +2.5 [-5.0, +10.0] | 2 / 1 |
| 2 told 4 / 2 | Basalt, run 1 | 1.71 [1.49, 1.96] | 1.73 [1.51, 2.00] (39) | -2.5 [-12.5, +7.5] | 2 / 3 |
| 2 told 4 / 2 | Basalt, run 2 | 1.44 [1.14, 1.82] | 1.44 [1.14, 1.78] (36) | -7.5 [-20.0, +5.0] | 2 / 5 |
