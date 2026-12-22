# Code2LoRA revision plan

## Recommendation

Reframe the paper now around a testable question. **When a model trained on many repositories transfers to a new one, how much does it benefit from the correct repository at inference?** Make RepoPeftBench, the matched comparisons and the intervention study the main contributions. Keep Code2LoRA as a method under study. Decide whether to lead with a method improvement only after the validation experiments below.

The central distinction is between **learning a useful task adapter**, **benefiting from conditioning during training**, and **needing the right repository at inference**. Each requires a different control. A shared LoRA also needs no per-repository training and adds no prompt tokens. Any extra cost of Code2LoRA needs a measured benefit.

## Evidence available on December 19

I recomputed the following from the saved evolution evaluations. EM is item-weighted. Differences are Evo minus the three-epoch shared LoRA in percentage points. The last column weights each repository equally.

| Split | Evo | Shared LoRA | Item difference [95% CI] | Repository difference [95% CI] |
|---|---:|---:|---:|---:|
| Cross-repository, 51 repos | 60.29 | 57.45 | +2.84 [1.81, 3.91] | +1.85 [0.74, 2.98] |
| In-repository, 389 repos | 64.49 | 70.99 | −6.50 [−7.49, −5.52] | −5.41 [−6.39, −4.43] |
| Temporal OOD, 92 repos | 74.10 | 68.06 | +6.04 [5.18, 6.93] | +6.02 [4.56, 7.52] |

Evo beats shared LoRA on 66 of the 92 OOD repositories, ties on 19 and loses on 7. The pattern is worth investigating. **These are comparisons of existing checkpoints with different training exposure.** The paired bootstrap resamples repositories 5,000 times for fixed models. The script checks commit IDs and task counts per commit. Verify individual task IDs and decoding parity before publication.

- Job 14168429 selected Evo at the lowest recorded CR validation loss, after **96,265 logged examples from 160 of 400 repositories** in epoch one. The run later ran out of memory. The 215,129 tasks are the eligible pool per epoch. Shared LoRA trained for three epochs on that pool. Among IR test repositories only 154 of 389 appear in the selected Evo training prefix. Shared LoRA leads by 5.53 pp on those 154 and by 7.27 on the remaining 235. This exploratory split cannot isolate exposure effects.
- On evolution CR / IR / OOD, using another repository's state gives 60.36 / 64.54 / 74.18 EM. Freezing at the first commit gives 60.42 / 64.68 on CR / IR. Updating the state did not improve aggregate EM for this checkpoint. Small differences can be detectable even when practically tiny.
- On static CR, own minus the mean over four random donor assignments is −0.07 pp [−0.21, +0.05]. Donors are other repositories' generated adapters, **not random weights**. Each seed changes the donor assignment for one trained model. The interval is conditional on those assignments. Array 29035677 still lacks CR seed 4, IR seeds 0–4 and the matching IR own run at last check. Report all completed seeds and missing runs explicitly.
- The saved EOS-corrected static scores put shared LoRA at 64.6 / 67.4 and FFT+RAG (256 tokens, k=5) at 66.7 / 70.2 versus Static at 63.8 / 66.2. Treat these as planning numbers pending a common evaluation. Retire the old ranking and recompute all dependent tables, subset analyses and significance tests.

Reproduce the evolution table from the repository root with `python3 analysis/rebuttal/evo_transfer_check.py`. See also `analysis/rebuttal/adapter_swap_random_summary.py`, `EXPERIMENT_LOG.md` (Nov 26–27), `slurm_logs/train_c2l_gru_v2_14168429.out`, `rebuttal/response_7269.md` and `rebuttal/rd4i_final.md`. The November 29 job log in `/project/6095632/lhotsko/C2L_V2/jobs.log` records cancellations of Static on evolution data, FFT and the v2 grid. Do not count these as completed.

## Run order

### 1. Audit and cheap tests first

1. **Freeze the protocol.** Save ordered task IDs, training repo/commit IDs, example and target-token counts, optimizer steps, code revision, checkpoint, seed, and selection rule per run. Verify that test files, future changes and targets cannot enter production embeddings, diffs or retrieval. Exclude old FFT job 14169531 because it included IR validation/test commits. Check EOS supervision, prompt template, truncation side, generation limit, banned tokens, normalization and split hashes. Re-score the same saved outputs with one scorer. Use 4,096 tokens for matched fine-tuning where feasible, report actual truncation per track, and document any exceptions. Give retrieval the same test prefix and report its extra budget.
2. **Run the strongest cheap challenge to Evo.** Evaluate the existing shared checkpoints under `/project/6095632/lhotsko/SLORA_V2_MATCHED/h100_v2_irtrain_3ep/` on the same CR validation IDs as Evo. Start with adapter-2000, -4000, -6000, -8000 and ep0/ep1/ep2. Use the same validation criterion and comparable number of selection opportunities for both methods. At accumulation 16, step 6000 is approximately 96k examples, but the shuffled data differ. Plot validation CR and IR against examples seen. Lock the checkpoint before scoring CR, IR and OOD. Keep the three-epoch endpoint visible. If early stopping closes the gap, report that finding.
3. **Finish the intervention table.** Check remaining tasks before requeuing to avoid duplication. Add one constant computed exclusively from training repositories for Static and Evo, with no target-repository input. Existing Static mean factors and Evo mean hidden context are different operations and use evaluation inputs. Label them as diagnostics. Check own/swap donor IDs, injection and resets, and confirm removing the adapter changes scores. Repeat random donors on Evo CR and OOD if making a general conditioning claim. Report paired EM, target log loss, changed predictions and correct-to-wrong / wrong-to-correct counts. A drop in log loss alone supports a distributional effect only.
4. **Check whether the task can reward using the right repo.** Evaluate the same trained per-repository LoRAs with their own and wrong repositories on held-out IR examples, plus a shared LoRA. Enforce the same access to training files and targets. Include a controlled subset where a target identifier is defined in production code outside the test file and absent from the prefix. Define the subset without model outcomes, audit duplicates, and report counts and full-set results alongside it. A positive control helps distinguish task limitations from model limitations.

### 2. Run the comparisons that decide the paper

Start with one training seed on validation for debugging. Then run the predetermined primary comparisons with three distinct training seeds, for example 3407, 1234 and 5678. Use a full pass over all eligible repositories for the common exposure endpoint and record earlier checkpoints, including the exact first 160 repositories for the legacy replay. Use a common order within paired runs and preserve time order within each repository. Keep a standard shuffled shared LoRA as a strong baseline. Report both equal exposure and validation-selected results. Equal examples need not imply equal optimizer updates or compute.

| Comparison | Hold fixed or change | Question answered |
|---|---|---|
| Direct shared LoRA vs Evo | Same examples, rank, projections, backbone, context, validation rule and tuning budget | Does the extra machinery improve transfer? |
| Constant-input hypernetwork trained from scratch vs Evo | Same head, schedule and batching, one fixed input throughout | Can the parameterization alone explain the result? |
| Shuffled conditioning during training vs correct conditioning | Reassign unrelated donor histories independently across training passes, preserving the context distribution and avoiding self-pairs | Does training benefit from the correct pairing? |
| Static trained on commit tasks vs Evo | Same 215,129 eligible tasks, fresh snapshot at each commit | How much remains after matching data? Input representation still differs. |
| Evo with GRU reset before every commit vs usual Evo, both retrained | Same diff inputs and head, only history removed | Does carrying history help? Run before claiming a recurrence benefit. |
| FFT and FFT+RAG | Train once per seed on eligible evolution rows, reuse weights with the same per-commit index as RAG | Is the method competitive with strong supervised and hybrid baselines? |

For the static table repeat the corrected shared LoRA, FFT, FFT+RAG, Static and retained trained baselines under the verified protocol. Include shared LoRA+RAG as a low-cost hybrid on both tracks. Separate unsupervised context-only methods from supervised ones. The difference to a frozen backbone with retrieval includes task supervision. For efficiency, report GPU-hours, preprocessing, adapter generation, storage, retrieval, and latency at one and many queries per repository. Compare to loading a single shared adapter.

Useful entry points under `scripts/slurm/` include `train_code2lora_static_v2.sh`, `train_slora_v2.sh`, `c2l_v2/fft_evo.sh`, `adapter_swap_static.sh` and `submit_adapter_swap_evo.sh`. Inspect overrides and run short smoke tests first. The training controls and exact exposure replay require changes. Budget roughly 23 GPU-hours for one FFT training run plus 2–4 hours per evaluation configuration per the November estimate. Prioritize validation checkpoint scoring and matched shared/constant controls before architecture sweeps.

### 3. Decide whether a model change is justified

The cross-file pilot (T1) is a better place to test a new method. On the clean 40-repository IR validation set, per-repo LoRA scored 27.2% versus shared LoRA 21.7%. The former used CE and the latter CE+KL. The 5.5 pp gap is provisional. The original prompt-based pilot missed its target, and the first token-encoder pilot also produced nearly identical adapters.

1. Finish shared CE-only training and repeat own/wrong per-repo LoRA under comparable access on T1. Check whether deployment on unseen repos would require labels or files unavailable at inference. Use this as a diagnostic of headroom, not an upper bound. If there is no meaningful headroom, stop model development for this revision.
2. If there is headroom, try **one** change. Train a strong shared LoRA, freeze it, and let the hypernetwork generate a small residual from production code. Start with CE. Compare residual enabled, zeroed and swapped on the same validation items. If trying a ranking loss, keep ordinary CE and verify that correct-context performance rises over the frozen baseline. Making wrong-context predictions worse is insufficient.
3. Suggested decision rule to set before new runs: require at least +1 pp validation EM over both shared and swapped on the full chosen task, consistent across training seeds, with positive paired repository intervals, then confirm on untouched repositories. Choose a practically meaningful threshold based on serving cost. Treat previously examined test results as exploratory for new hypotheses. If only T1 passes, scope the method claim to T1 and present assertion completion as the counterexample. Avoid selecting architectures by test-set swap gaps.

## How the results determine the rewrite

| Outcome | Defensible lead |
|---|---|
| Early-stopped shared LoRA catches Evo | Benchmark and training study showing how checkpoint selection changes unseen-repo transfer and why adapter swaps matter. |
| Evo and a constant-input hypernetwork beat direct LoRA | Test whether the training parameterization helps. Evaluate a single exported adapter on unseen repositories and measure cost saved. |
| Correctly conditioned training beats shuffled and constant training, but inference swaps remain flat | Repository information helps during training. Test deployment with a fixed training-derived adapter before claiming that inference can be simplified. |
| Own beats wrong but fails to beat shared | Conditioning affects predictions, with no demonstrated advantage over the simpler baseline. |
| Own beats both controls on fresh data | Lead with the demonstrated conditioning gain for that task. Attribute gains to history only if the reset comparison also supports it. |

**Main paper layout.** Open with the question and benchmark. Show a training-exposure table, the common-protocol accuracy and cost table, then the own/wrong/constant/frozen intervention figure with confidence intervals. Put the validation learning curves beside the transfer results. Report all splits, training-seed mean and SD separately from paired repository intervals. For a practical equivalence claim, choose a margin before confirmation and require the whole interval to lie within it. Report per-assertion-family EM, target length/type, repository size and duplicate sensitivity. Use existing long-context results as a secondary baseline after verifying comparability.

**Corrections for the reviewers.** For m9as, include exposure, swaps, FFT+RAG and assertion families. For Rd4i, describe detaching at each supervised commit and the 16-step bound for unsupervised stretches, fresh Static snapshots, seeds and matched histories. Reconcile the one-run and three-run drafts with run IDs and distinct seeds. For Sa3q, scope conclusions to the tested Python tasks and backbone. Report the OOD selection differences and avoid treating creation date as proof of no contamination. If resources remain, repeat the decisive shared/own/wrong comparison on another backbone before scaling the encoder.

Remove claims that t-SNE demonstrates useful specialization, that backbone failure proves repository knowledge is necessary, that a per-repo LoRA is an upper bound, and that Static is stale. Describe dependency-resolved context by name. Keep the original scope visible even if a new task succeeds.

**Working title**  
*Does the Right Repository Matter? Testing Adapter Conditioning for Python Assertion Completion*

**Opening result, subject to the matched runs**  
“On RepoPeftBench, a model can transfer to unseen repositories while gaining little from the identity of the repository supplied at inference. We measure these effects separately by controlling training exposure and exchanging generated adapters across repositories.”
