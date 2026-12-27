# Results

- `answers.csv`: one row an answer, 1,511 in all, without the text. `task_number` is the row in the source file, counted from 0. `finished` is "no" when the answer reached the limit of 8,192 tokens, thinking included; no such answer was right.
- `tables.md`: made from it by `scripts/analyze.py`.
- `llama_cpp.csv` and `llama_cpp.md`: the same test in an unpatched llama.cpp, 160 answers, 40 GSM8K tasks. Same columns and names of settings.

| Setting in the CSV | Loops run | Number told | Loops get (progress, budget) | Output block gets |
|---|---|---|---|---|
| run1_told1 | 1 | 1 (true) | (1, 0.25) | (1, 0.25) |
| run1_told2 | 1 | 2 | (1, 0.5) | (1, 0.5) |
| run1_told3 | 1 | 3 | (1, 0.75) | (1, 0.75) |
| run1_told4 | 1 | 4 | (1, 1) | (1, 1) |
| run2_told2 | 2 | 2 (true) | (0.5, 0.5), (1, 0.5) | (1, 0.5) |
| run2_told4 | 2 | 4 | (0.5, 1), (1, 1) | (1, 1) |
| run2_output_told4 | 2 | 4, output block only | (0.5, 0.5), (1, 0.5) | (1, 1) |
| run4_told4 | 4 | 4 (true) | (0.25, 1), (0.5, 1), (0.75, 1), (1, 1) | (1, 1) |

The second run of run4_told4 was cut short by time: 111 of 140 tasks. It is in the CSV and in the first table, but in no comparison.
