# Dory 2.0 gets worse when it is told it has more loops than it runs

NVIDIA's looped language model Dory 2.0 4B is told, on every pass, how many loops it has in total. I changed only that number and left the real loop count alone. The model thought longer and got more answers wrong, and the damage grew with the size of the lie. Running one loop while saying four cost 41 points of accuracy on 140 tasks. That one-loop effect repeated in a second program whose code I did not change, but the smaller accuracy loss at two loops did not.

This is a small experiment: one model, 140 fairly easy tasks, mostly one run per setting. I think it is still useful to anyone who serves or speeds up looped models.

## What the label is

Dory runs a shared block of layers 1 to 4 times per token, then 14 output layers. According to NVIDIA, loop i of k is conditioned on two values: progress = i/k and budget = k/K, with K = 4. The output block gets (1, k/4).

I changed only the budget. The number of loops that really run and the progress value stay true. "Runs 2, told 4" means budget 4/4 instead of 2/4, in the loop block and in the output block.

| Setting | Loop block (progress, budget) | Output block |
|---|---|---|
| 1 true | (1, .25) | (1, .25) |
| 1 told 2 | (1, .5) | (1, .5) |
| 1 told 3 | (1, .75) | (1, .75) |
| 1 told 4 | (1, 1) | (1, 1) |
| 2 true | (.5, .5), (1, .5) | (1, .5) |
| 2 told 4 | (.5, 1), (1, 1) | (1, 1) |

One consequence of this design needs saying. "1 told 4" gives the loop the same two values as the last loop of a true 4-loop run, but without the three loops before it. So that setting is not only a wrong number. It may be asking the model to finish work it never started.

## What I expected

NVIDIA reports 34% fewer output tokens at two loops and 44% fewer at four, compared with one loop. I hoped a higher budget alone would give some of those shorter answers at the lower compute cost. I wrote the criteria down before running anything: length counts as unchanged if the 95% interval of the ratio lies within 0.90 to 1.11.

The opposite happened.

## Results

Length is total tokens including thinking, as a ratio against the same real loop count with the true label. Unfinished answers count as 8,192 tokens in the first column.

| Setting | Length, all pairs | Length, both finished | Correct answers, points |
|---|---|---|---|
| 1 told 2 | 1.30 [1.18, 1.42] | 1.37 [1.24, 1.53] | -10.7 [-17.1, -4.3] |
| 1 told 3 | 1.56 [1.35, 1.81] | 1.60 [1.36, 1.86] | -36.4 [-45.0, -27.9] |
| 1 told 4 | 1.60 [1.36, 1.87] | 1.65 [1.37, 1.99] | -41.4 [-50.0, -32.9] |
| 2 told 4 (two runs) | 1.37 [1.28, 1.47] | 1.39 [1.30, 1.49] | -6.8 [-12.1, -1.8] |
| 2, only output block told 4 | 1.07 [1.01, 1.14] | 1.05 [0.98, 1.12] | -3.6 [-7.9, +0.7] |

The last row is not decided either way.

| Setting | Correct of 140 | Unfinished at the limit |
|---|---|---|
| 1 true | 115 | 20 |
| 1 told 2 | 100 | 24 |
| 1 told 3 | 64 | 38 |
| 1 told 4 | 57 | 36 |
| 2 true (two runs) | 124, 126 | 9, 9 |
| 2 told 4 (two runs) | 116, 115 | 14, 17 |
| 2, only output block told 4 | 119 | 15 |
| 4 true | 126 | 9 |

By dataset, for one real loop:

| Setting | GSM8K (40) | MATH-500 (60) | HumanEval (40) |
|---|---|---|---|
| 1 true | 35 | 48 | 32 |
| 1 told 2 | 33 | 42 | 25 |
| 1 told 3 | 27 | 28 | 9 |
| 1 told 4 | 23 | 26 | 8 |

The extra length is thinking, not the final answer. On HumanEval the extra length is not reliable, but the accuracy drop is. There, 5 of 40 answers (told 3) and 8 of 40 (told 4) only copied the empty function back. That happened 0 times in every other setting.

With true labels, 2 loops and 4 loops were close in the first run: 88.6% against 90.0% correct, +1.4 points [-2.1, +5.0], length ratio 0.98 [0.92, 1.04]. That shows no clear difference on these fairly easy tasks.

## The same test in llama.cpp

The numbers above come from an engine I patched, so I repeated two settings in NVIDIA's linked [llama.cpp fork](https://github.com/shan18/llama.cpp) (commit c7a200958), code unchanged, on a CPU with BF16 weights (Basalt: NVFP4). The false number was set with the max_loops setting only. Progress and budget, read back from the running model, were as intended in all four settings.

I used the same 40 GSM8K tasks, one answer per task and setting. The rule was written before the run: "repeated" needs a length interval above 1.0 and fewer right answers when told 4, "half repeated" only one of the two.

| Setting | Program | Right of 40, true | Right of 40, told 4 | Length, all pairs |
|---|---|---|---|---|
| 1 told 4 | llama.cpp | 37 | 21 | 3.56 [2.59, 4.86] |
| 1 told 4 | Basalt, same tasks | 35 | 23 | 2.57 [1.93, 3.39] |
| 2 told 4 | llama.cpp | 36 | 37 | 1.64 [1.37, 1.96] |
| 2 told 4 | Basalt, same tasks, two runs | 36, 37 | 35, 34 | 1.71 [1.49, 1.96], 1.44 [1.14, 1.82] |

- 1 told 4: repeated. Right answers: -40.0 points [-55.0, -25.0]. 16 tasks went from right to wrong, none the other way.
- 2 told 4: half repeated. Longer, but not fewer right: +2.5 points [-5.0, +10.0].

The 3.56 is for GSM8K only, not the general size (1.60 on all 140 tasks). The accuracy loss at 2 loops (-6.8 points on 140 tasks, two runs) has only been seen in Basalt, and 40 tasks are too few to settle it.

The first llama.cpp start was stopped after 41 minutes for a speed problem. All runs restarted from nothing, with the 11 finished answers set aside unread.

## Why it may matter

This is an implication, not something I tested in real software. Anything that runs fewer loops than the budget says, such as early exit, skipping loops to save time, or drafting with fewer loops, should pass the count it really runs. NVIDIA's method paper also notes that budget conditioning complicates per-token adaptive depth. The budget value is also not a free knob for shorter answers.

## Setup

Main test, in Basalt:

- NVFP4 release, on two consumer 16 GB GPUs.
- Basalt inference engine with an open community pull request for Dory (PR 4612) plus a small patch for the label.
- 140 public tasks drawn with a fixed seed: 40 GSM8K test, 60 MATH-500, 40 HumanEval.
- Same request seeds in every setting. Temperature 1.0, top-p 0.95, thinking on, limit 8,192 tokens including thinking.
- 95% intervals from 10,000 bootstrap draws over tasks.
- One run per setting, except "2 true" and "2 told 4" with two runs each. A second run of "4 true" was cut off at 111 of 140 tasks and is not used in any comparison.

## Checks and limits

Checked: with the true label, the patched conditioning table is byte-identical to the unmodified one. All rows match NVIDIA's published formula to 8e-7. The engine logged the label at each start.

Not checked: I did not compare the patched Basalt build token by token with the unmodified one on a GPU. The llama.cpp run makes it unlikely that the patch causes the one-loop effect.

My written prediction was the reverse of what happened. By the rules written in advance, "longer" was only to be reported as "what the unusual combination does". The wider reading, that the model relies on a true loop count, was made after seeing the results. To generalize, this needs a second conditioned looped model, more repeats and harder tasks.

## Repeating it

The llama.cpp fork computes budget as min(loops, max_loops)/max_loops, so lowering max_loops tells the model 4. The four settings I tested:

| Setting | Add to the command |
|---|---|
| 1 true | `--override-kv dory2.num_loops=int:1,dory2.loop_conditioning.max_loops=int:4` |
| 1 told 4 | `--override-kv dory2.num_loops=int:1,dory2.loop_conditioning.max_loops=int:1` |
| 2 true | `--override-kv dory2.num_loops=int:2,dory2.loop_conditioning.max_loops=int:4` |
| 2 told 4 | `--override-kv dory2.num_loops=int:2,dory2.loop_conditioning.max_loops=int:2` |

My check set the same two values through llama.cpp's public interface (`scripts/dorycpu.cpp`), so the command-line form itself was not run. Details: [REPRODUCE.md](REPRODUCE.md).

## What's in this repository

- `results/`: graded answers without their texts, and the tables.
- `criteria.md`: the rules written before the tests, shortened.
- `patch/label.patch`: the label patch for Basalt.
- `scripts/`: task selection, running, grading, analysis.
- `REPRODUCE.md`: how to repeat it.

License: MIT. The patch applies to Basalt, which is also MIT.

## Related work

I didn't find a published test of a mismatched budget label.

- NVIDIA's method paper, [arXiv 2610.12582](https://arxiv.org/abs/2610.12582), reports that conditioning lowers loss at every additional loop. I found no mismatch test in it.
- NVIDIA's [Dory 2.0 page](https://research.nvidia.com/labs/nemotron/dory2.0/).
- ["Loop Behind"](https://xijiegong.com/blog/loop-behind) separates the loops run at the current token from the cache depth it reads, on Dory-4B. That is a different mismatch.
- LoopFormer, [arXiv 2602.11451](https://arxiv.org/abs/2602.11451), conditions on time and step size and varies step sizes at a fixed loop count.
- [arXiv 2610.15218](https://arxiv.org/abs/2610.15218) finds that running fewer loops weakens refusals in recurrent-depth models.

The tests were run and this text was written with AI help. I approved the plan and the text.
