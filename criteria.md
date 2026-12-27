> **Shortened copy of the criteria written before the results.** Removed or changed, and nothing else:
> - the time of day, the word "local branch", a file path of ours, and the name of the reviewer (an AI model that was given the plan);
> - a section on four other tests made the same day: an alarm for wrong values in documents, choosing the loop count by the length of the answer, many answers with few loops against few with many, and contrasting two loop counts. They are not about the wrong loop number.
>
> The rules for the repeat in llama.cpp are the last part. They were written later, and what was left out there is said there.
>
> N1 is the test this repository is about. N2 and N3 were made the same day on the same tasks; their criteria are kept, their results are not in this repository.
> No criterion or expectation was changed. The result was the opposite of the expected direction: longer, not shorter. By these rules "longer" is only "what the unusual combination does", so any wider reading was made after the results.

# Written before any result, 26 Dec 2026 (changed after an outside review, still before any result, see the end)

Model: Dory 2.0 4B NVFP4 in Basalt (PR 4612 on main). Tasks: 140 public ones, drawn once with a fixed seed: 40 GSM8K, 60 MATH-500, 40 HumanEval (sources: `REPRODUCE.md`).
One answer per task and setting (two for "run 2 told 2" and "run 2 told 4"), temperature 1.0, top-p 0.95, the same request seeds in every setting, at most 8,192 tokens, no thinking limit.
Paired by task; 95% intervals from 10,000 bootstrap draws over the tasks. Same seed does not mean the same random choices once two texts differ.
An answer that reaches 8,192 tokens counts as 8,192 (so differences in length are underestimated) and is reported; beside it the ratio among pairs that both ended by themselves, for thinking and answer apart.
Everywhere: **"nothing there" needs an interval inside the stated margin.** An interval that includes 0 but is wider is "not decided".

## N1: the 4-loop conditioning without the 4 loops
Each loop is told its progress (k+1)/n and the total n/4; the output block is told progress 1 and the total. The makers' reading of the shorter texts is that loops replace written reasoning. The other reading: the total works as a style signal.
Only what is told changes; the loops really run, the progress and the first loop's exit +1 stay true. What the model met in training:
- 1 loop told 2, 3 or 4: the last loop's inputs of a 2-, 3- or 4-loop run (trained), but without the loops before it.
- 2 loops told 4: the inputs of loops 2 and 4 of a 4-loop run (trained), with loops 1 and 3 left out.
- 2 loops, only the output block told 4: trained loop inputs, and the output block's trained 4-loop input.
So the claim is about "4-loop conditioning at lower compute", not "the model obeys a budget".
- Main measure: output tokens, geometric mean of the ratio per task. Main pair: run 2 told 4 / run 2 (two seeds). Expected if the label matters: shorter.
- **Nothing there:** the whole interval lies between 0.90 and 1.11. **Shorter:** ratio under 0.90 and the interval leaves out 1. It counts as "brevity without the compute" only if the interval of right answers stays above -10 points; else it may be plain damage.
- **Longer** (over 1.11): no evidence for the style signal; reported as what the unusual combination does.
- Beside it: how much of the native 2-to-4 difference the label alone gives; the steps 1 told 1, 2, 3, 4 (a style signal should give a steady trend); output block alone (where it sits).
- Right answers: with 140 tasks only differences of about 10 points or more can be seen.
- Six pairs are tested, one is the main one; the others alone, just outside their limit, are weak evidence. A setting with fewer than 133 answers of 140 is not used for length: a time limit removes the longest first.

## N3: runaway rescue
Runaway: 1-loop thinking (native 1) still going after 4,096 tokens. All get: 4 loops go on from the 4,096 tokens; 1 loop goes on again with a new seed (control for plain luck);
thinking closed there and answered at 1 or at 4 loops; restart at 4 loops (= native 4 on the same task); and native 1's own ending. At most 4,096 more tokens; the restart may use 8,192.
- Main measure: right answers, 4 loops going on against 1 loop going on again. Margin 10 points.
- Going on at 4 about as good as restarting at 4, both above going on at 1: a runaway lacks depth, so escalate in place. Going on at 4 no better than at 1, both below the restart: the text itself holds the model, so restart.
- Under 20 runaways: "too few to say", whatever the numbers.

## N2: think at one loop count, answer at another
Thinking comes from the native 1 and 4 runs of N1; all four answers are written after a re-read, so the comparison is fair. Answers at most 2,048 tokens. Only tasks where both thinkings ended, so it speaks for the easier tasks only.
- Main measure: right answers. Two costs beside it: layer passes (do not depend on card, batch width or a stage's end, but count a token read like a token written, which makes the re-read look too dear) and GPU-seconds (the re-read at its measured speed). The re-read is counted for the mixed settings.
- The four direct differences, margin 5 points. Expected: the thinking decides nearly everything. If the answer's loop count lies inside the margin, that is the finding: answer at 1 loop.
- The straight line between 1-to-1 and 4-to-4 is only tested if these two are clearly apart and the mixed setting costs something between them.
- Close to known work ("Loop Behind": the deeper cache gives most of the gain); small news value.

[Removed here: the section on four other tests, see the top.]

A stage whose server does not report the right label, or where the two routes read prompts of different length, is not run. A poor score stops nothing.

## Changed after the review (no answer existed)
"Run 4 told 2" left out: it gives progress 1/4 and 3/4 with total 2/4, which training never had. New: run 1 told 2 and 3, output block alone, second seed of the main pair, a direction for "effect", margins for N2 and N3, layer passes as main cost, thinking and answer length apart, checks that stop a stage.

# The repeat in llama.cpp: rules written the same day, after the Basalt results and before any llama.cpp answer existed

[Shortened: paths of ours, the layout of the machine, the speed test and the limits that protected other work on it, except where they could end a run.]

**Question:** does the effect found in Basalt also appear in a program we did not change?

- Program: the llama.cpp fork NVIDIA's model card links to (shan18/llama.cpp, c7a2009), unpatched, on the processor only. Our `dorycpu.cpp` only feeds prompts and draws tokens through its public interface.
- Model: Dory 2.0 4B, BF16 GGUF from NVIDIA (Basalt test: NVFP4).
- The number told: the setting `dory2.loop_conditioning.max_loops`. Budget = min(loops, max) / max. Loops 1, max 1 = told 4; loops 1, max 4 = true; loops 2, max 2 = told 4; loops 2, max 4 = true. The program reads progress and budget back from the running graph and logs them. A run whose log does not show budget 1 (told 4), 0.25 (1 true) or 0.5 (2 true) does not count.
- Tasks: the 40 GSM8K tasks drawn before, the same prompts. One answer per task and setting, temperature 1.0, top-p 0.95, at most 8,192 tokens, the same seeds in the settings of a pair. Same grading.
- Measures as before: geometric mean of the length ratio per task (unfinished = 8,192), right answers; 95% bootstrap over tasks, 10,000 draws.

**Comparison 1 (the test): 1 loop told 4 against 1 loop told the truth.**
- Repeated: the interval of the length ratio lies above 1.0 AND fewer right answers when told 4.
- Half repeated: only one of the two. Not repeated: neither.
- Said beside it in any case: whether the interval of right answers leaves out 0.

**Comparison 2 (after it, judged on its own): 2 loops told 4 against 2 loops told the truth.** Same rule. Its effect on right answers was small in Basalt, so with 40 tasks a "half repeated" says little.

No task is left out, no setting is stopped or added because of its results. All four runs are done unless [a limit of the machine is reached] or 6 hours have passed; a pair that is then incomplete is not judged. Nothing is looked at as a result before both settings of a pair are done.

## Changed before any answer had been read or graded
The first start was stopped after 41 minutes, in run 1 (1 loop told 4, 11 of 40 answers finished). Reason: speed only. llama.cpp gives each group of neighbouring sequences a pass of its own, so every finished answer slowed the rest down (145 to 25 tokens/s). `dorycpu.cpp` now feeds idle slots between running answers a dummy token; answers do not see each other.
All four runs started again from nothing; the 11 finished answers were set aside unread, because keeping them would favour short answers. Known before the restart: only how many had finished. The 6 hours count from the new start. Nothing else was changed. All four runs finished, after about 3 hours.
