# Code2LoRA minimum reviewer experiments

Submitted on Nibi on December 19, 2026 with `--account=rrg-yuntian`. At 16:11 EST, jobs 30753946–30753949 (15 tasks covering the constant control, early shared LoRA and matched Static training and evaluation) moved in place to `def-yuntian_gpu`. Jobs 30753950–30753956 stayed on `rrg-yuntian_gpu`. Slurm retained the original submission times and the evaluation dependency on 30753948. All 11 submissions (34 individual one-H100 tasks) were pending at the queue check. Independent jobs await priority. Dependent jobs require successful completion of their parent. No new GPU metrics are available yet.

| Reviewer concern | Experiment | Nibi IDs | Output under the run directory |
|---|---|---|---|
| m9as, Rd4i • constant embedding | Generate one Static adapter from the mean of 409 normalized training repository embeddings. Evaluate it unchanged on CR and IR. Compare with own and existing swapped predictions. | 30753946 | `train_mean_*_test.json` |
| m9as, Rd4i • training volume | Evaluate the existing step-6000 shared LoRA on evolution CR, IR and temporal OOD. This fixed early checkpoint saw about 96,000 examples drawn from the full pool. | 30753947 | `slora6k/` |
| Rd4i • snapshot model on the same commit tasks | Train Static on the first 160 repositories in Evo's original order, with fresh production snapshots. Evaluate on evolution CR, IR and OOD. | 30753948 → 30753949 | `replay/`, `replay_eval/` |
| m9as • full fine-tuning on evolution data | Train FFT for three epochs, using 215,129 eligible examples per epoch from IR training commits only. Evaluate on CR, IR and OOD. | 30753950 → 30753951 → 30753952 → 30753953 | `fft_train/`, `fft_eval/` |
| m9as • trained retrieval baseline | Use the same FFT checkpoint with retrieval on all three evolution splits. | 30753952 → 30753954 | `fft_rag/` |
| Rd4i • matched static context | Retrain shared rank-16 LoRA and FFT with EOS and an 8,192-token training limit. Score static CR and IR. | 30753955 tasks 0 and 1 | `static8k/results/` |
| Matched static hybrid baseline | Reuse the new static FFT with the existing 256-token chunk, top-5 retrieval setup on CR and IR. | 30753955_1 → 30753956 | `static8k/results/` |

## Analysis that needs no new GPU run

- See [per-family exact match and run variation](reviewer_breakdowns.md). The tables cover all 6,414 CR and 5,222 IR static test items. Use the recorded dataset family labels consistently when updating the appendix. The prior prefix heuristic grouped some helper assertions with bare assertions.
- The four existing evolution reruns include two with seed 3407. One selected checkpoint had seen only 80 repositories. Report run IDs and exposure. This batch uses one training seed per new model and does not establish a controlled multi-seed advantage.
- The saved fixed-partner Static and Evo swaps, mean controls and first-commit freeze are already available. Four random CR assignments completed under 29035677. Slurm recorded cancellation of tasks 14–20 from the user account at 11:29. They were not duplicated in the new batch. Do not report a five-seed result.
- For Sa3q, narrow the claims to Python assertion completion and the evaluated backbone. Discuss repository selection and the temporal holdout. No new architecture, language, encoder or task sweep is included.
- Correct the BPTT description and fresh Static conditioning. Rename the backbone-unsolved subset. Avoid inferring a recurrence benefit from the Static comparison alone. Avoid claiming that changing the inference embedding tests whether correct conditioning was necessary during training.

## Checks and interpretation

- The reference log is `slurm_logs/train_c2l_gru_v2_14168429.out`. All 160 logged per-repository counts matched independent counts from the training parquet, totaling 96,265 examples. The Static replay retains the three-epoch learning rate schedule and stops after these repositories. It uses a microbatch of one to mitigate the earlier OOM. Its input representation differs from Evo.
- The full shared LoRA and FFT have a larger realized exposure than Evo. Show the early and final shared LoRA checkpoints side by side. The early checkpoint is close in volume but differs in repository mix. It was specified before evaluating it. No validation sweep is included.
- Training limits are 4,096 on the evolution track and 8,192 for the primary static comparison. The generation settings are track-specific. No new Text2LoRA or per-repo LoRA runs are included. Disclose unmatched settings for any historical rows retained.
- The retrieval cache contains files for all 6,618 CR, 6,179 IR and 1,950 OOD scored commits. CR and IR use the AST hybrid index. OOD uses the separate available legacy index. Verify nonempty retrieval and report the difference.
- Check finalization and item counts before scoring. Evolution totals should be 44,732 CR, 42,061 IR and 14,813 OOD. Aggregate by item and report paired repository bootstrap intervals. Each evolution evaluation has two shards per split.
- Run `python3 analysis/rebuttal/reviewer_breakdowns.py` after the static jobs finish for updated per-family scores. It checks the ordered repository and expected-target pairs and refuses partial or misaligned results.

## Storage and provenance

The output root is `/project/6095632/lhotsko/C2L_REVISION_20261219` in the existing Code2LoRA project storage. Scratch was over quota. The submission script records the original RRG submission. The account changes above were made afterward with `scontrol update`. The output root contains `jobs.tsv`, `exposure.json` and `logs/`. See [submission script](../scripts/slurm/revision/submit.sh) and [job definitions](../scripts/slurm/revision/run.sh). The submission script deliberately refuses to reuse an existing run directory.
