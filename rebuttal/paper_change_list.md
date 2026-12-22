# Code2LoRA paper: list of needed changes

Status as of Oct 10, 2026. `[x]` = done in the paper source, `[ ]` = still to do.
Paper source: `RepoPeft_Paper/`. Reviews: `rebuttal/z_rebuttal.md`.

## 1. Blocked on the static EOS retraining (SLURM job 23671441)

The static sLoRA, FFT and per-repo LoRA trainers never learned to emit EOS, so
their outputs run on past the target. Retrained checkpoints and results go to
`/project/6095632/lhotsko/STATIC_EOS`.

- [ ] Collect new EM / EditSim / CodeBLEU for sLoRA, FFT (CR + IR) and per-repo LoRA
      (IR; aggregate the per-repo `lora_results.json` files, since the chunks overwrite
      `aggregate_ir_test.json`). Check the run-on rate dropped.
- [ ] Main static table (`table-main_results.tex`) and macros in `numbers-headline.tex`:
      `cr-em-fft`, `ir-em-fft`, `cr-em-slora`, `ir-em-slora`, `ir-em-plora`.
- [ ] Significance table (FFT, sLoRA rows) and the "+12.4 pp, 1,016 vs 221 discordant
      pairs" sentence in the appendix.
- [ ] Strict-EM table and the EM-rule paragraph. The "the relaxation rescues the
      baselines / FFT falls to 14.8, sLoRA to 7.5" argument will mostly disappear;
      rewrite it around the new numbers.
- [ ] Local-solvability table (FFT and sLoRA rows; the "sLoRA loses ~34 pp" sentence).
- [ ] Leakage table (FFT and sLoRA rows) and the "above FFT (42.2)" sentence.
- [ ] Repo-size table (FFT and sLoRA columns, Pearson r) and the "leads every bin" claim.
- [ ] Repo-count scaling text: "above FFT trained on the full data (51.4%)".
- [ ] "Matching the per-repo LoRA upper bound" (abstract, intro, results) if 64.0 moves.
- [ ] Per-repo variance section and violin / data-sparsity figures if per-repo LoRA changes.
- [ ] Efficiency table and compute section training times. Measured on H100 in the
      retraining: FFT about 1.5 h (3 epochs), sLoRA about 4 h (5 epochs). The table
      says FFT ~4 h / sLoRA ~2 h; the compute section says FFT ~6 h / sLoRA ~10 h.
- [ ] FFT+RAG (53.9 / 56.8, the +9.9 headline comparator) uses the old FFT checkpoint.
      Re-run it on the EOS checkpoint, ideally with the calibrated RAG configuration
      (512-token chunks, k=3, sentinel ban, native layout). Currently kept as is by choice.
- [ ] Check which trainer produced the evolution-track per-repo LoRA (64.2) and whether
      it appends EOS.

## 2. Reviewer concerns still open or only partly addressed

- [ ] **FFT+RAG is uncalibrated** (v1i3 W1). It is the strongest static baseline and the
      +9.9 headline, but it uses the naive layout, no sentinel ban, and 256-token chunks
      with k=5. The paper says RAG uses 512 / k=3 and that the main-table context rows are
      calibrated. At minimum, add a note on the FFT+RAG row stating its configuration.
- [ ] **Missing significance tests** (v1i3 W3). Add Code2LoRA-Static vs FFT+RAG and vs
      Text2LoRA on static; Code2LoRA-Evo vs sLoRA / Code2LoRA-Static on evolution (the
      +5.2 is in the abstract); and Code2LoRA-Evo vs sLoRA on OOD (+1.8). Per-instance
      outputs exist; use a CPU SLURM job.
- [ ] **Per-target-type and per-length breakdown** (v1i3 W2). Shown in the rebuttal but not
      in the paper. Data in `analysis/rebuttal/outputs/target_type_analysis.md`.
- [ ] **Evolution-track training budget** (yeRc S2, matched budgets). Code2LoRA-Evo trains
      3 epochs on 215,129 tasks; evolution sLoRA / FFT train 1 epoch on 44,149 tasks
      (script defaults in `train_slora_v2.sh` / `train_fft_v2.sh`; verify the actual runs).
      State this in the setup or training-details section.
- [ ] **Execution-based evaluation** (yeRc post-discussion). Not done. The Limitations claim
      of a "pytest-based execution probe" was removed (see section 4). Optionally run
      `evaluation/exec_pilot.py` on `scripts/exec_pilot_slice.json` and report it.
- Acknowledged as limitations, no change needed: long-context LLMs, hybrid/routing systems,
  hierarchical/graph encoders, adversarial memorization tests, developer-workflow studies.

## 2b. Findings from Oct 10 (follow-up questions)

- [ ] **Calibrated FFT+RAG rerun is invalid.** `/project/6095632/lhotsko/FFT_RAG_FIM_BAN`
      (job 21679338) gives 41.7-43.3 CR / 43.9-45.1 IR because `baselines/rag/test_rag.py`
      never appends the `\n### Target:\n` marker FFT was trained with, so FFT just keeps
      writing code. Add a target-marker option to `test_rag.py` and rerun, on the EOS FFT
      checkpoint (`/project/6095632/lhotsko/STATIC_EOS/FFT_EOS/final`).
- [ ] **Target-type / length table.** Pretrained, Code2LoRA-Static and calibrated RAG/DRC
      are ready: `/project/6095632/lhotsko/TARGET_TYPE_CALIB/target_type_analysis_calibrated.md`.
      FFT and sLoRA columns wait for the EOS retraining. The old
      `analysis/rebuttal/outputs/target_type_analysis.md` uses the naive RAG/DRC.
- [ ] **Evolution training data.** Reported evolution sLoRA (55.1 / 61.3) = `SLORA_V2/h100_v2_anchor`:
      1 epoch on the 44,149 snapshot tasks. Code2LoRA-Evo: 3 epochs on 215,129 commit-derived
      IR-train tasks. An unreported sLoRA trained on the full commit parquet
      (`SLORA_V2/h100_v2`, 1.19M rows) reaches 59.0 CR, but its IR (88.6) is contaminated:
      `train_slora_v2.py` / `train_fft_v2.py` do not filter `in_repo_split == "train"`, and the
      parquet holds 437K IR-val and 535K IR-test rows. Fix the loaders, then train a
      matched sLoRA on the 215,129 rows.
- [ ] **Ban control checkpoint.** The appendix's "sLoRA bit-identical, 57.444 EM" control is the
      `h100_v2` step-24000 checkpoint (trained on the contaminated parquet), not the reported
      sLoRA. Re-run on the reported `h100_v2_anchor` (job 23676587): identical per-commit EM
      on all 12 CR / IR / OOD shards. Replace the sentence: the reported sLoRA is unchanged
      by the ban (55.1 / 61.3 / 72.3).
- [ ] **LoRA diversity.** Mean-centred pairwise cosines are almost all at -1 or +1
      (`analysis/figures/lora_sim_histogram.png`): the 52 CR adapters vary along essentially
      one direction. "Mean 0.01" is forced by the centring. Remove the claim, or replace it
      with PCA explained variance plus an adapter-swap test (own vs other repo's vs mean
      adapter). The t-SNE "semantic manifold" claim rests on the same near-1-D data. Also
      confirm `HYPERNET/full_repos/hypernet_best.pt` is the reported checkpoint.
- [ ] **Text2LoRA static row is not the matched baseline.** 45.8 / 46.7 comes from the
      reconstruction-trained checkpoint (`text2lora/train_outputs/recon/...`, March); 69% of
      its CR outputs are identical to pretrained. The paper says data/loss/budget match
      Code2LoRA. The SFT-trained 7-module Text2LoRA used for the evolution and OOD rows
      (`text2lora_train_outputs/sft/hyper_lora/code_sft_v2_full7_14789268`, trained on the
      44,149 snapshot tasks) has never been evaluated on the static track. Evaluate it; also
      disclose 20 epochs and `inp_max_len` 1024 (vs 3 epochs, 8,192 for Code2LoRA-Static).
- [ ] **Text2LoRA SFT is also evaluated off-format on evolution / OOD.** `train_code_sft.py`
      trains on `prefix\n### Target:\ntarget` with no EOS and right-truncates at 1,024 tokens
      (4.6% of rows lose marker + target and are then trained on the whole prefix), but
      `run_baselines_v2.py` and `evaluate_text2lora_code.py` feed the bare prefix. So the
      41.7 / 43.5 / 60.4 evolution / OOD rows are off-format too. Fixed in code (see section 6).
- [ ] **EOS-retrained FFT matches Code2LoRA-Static.** `STATIC_EOS/results/fft_eos_*`: CR
      63.6 EM / 0.792 / 0.781, IR 68.5 / 0.826 / 0.816 (was 51.4 / 55.9). Paired vs
      Code2LoRA-Static: CR +0.6 pp for Code2LoRA (n.s., McNemar p = 0.23), IR -2.0 pp
      (FFT significantly better, p = 1e-5). Code2LoRA-Static / Evo already trained with EOS
      (`prepare_tokens_and_labels(add_eos=True)`), so this is the fair comparison. The static
      headline ("beats FFT", "+9.9 over FFT+RAG", "matches pLoRA") must be re-framed around
      efficiency (one forward pass, no per-repo / backbone storage) unless sLoRA / FFT+RAG
      results change the picture. Needs a decision before any paper edit.
- [ ] **Code2LoRA-Static ignores its conditioning (adapter swap, job 23676787).** Same decoding
      as the reported eval (own reproduces 63.81 exactly). CR EM: own 63.81, another repo's
      adapter 63.94, adapter from the mean embedding 63.92, mean adapter 63.92. IR: own 66.24,
      swap 66.24, mean adapter 66.28. Exact weight-update geometry over all 461 CR+IR repos
      (`ADAPTER_SWAP_STATIC/geometry_cr_ir.json`): uncentred cosine between any two repos'
      dW >= 0.9994 (mean 0.9999); 99.99% of dW's squared norm is the shared mean update.
      Code2LoRA-Static therefore behaves as one shared LoRA. Every claim that it generates
      repo-specific adapters (method, t-SNE / LoRA-structure appendix, "not a collapsed mean",
      CR generalisation via repo conditioning) is unsupported and must go or be re-framed.
      The same swap test is still needed for Code2LoRA-Evo (swap the GRU state across repos).
- [ ] **Per-layer Code2LoRA-Static pilot** (job 23678369 train, 23678370 CR/IR eval):
      `hypernetwork_sampled.py --per-layer`, otherwise the reported settings. Adds capacity,
      but does not by itself address the conditioning collapse above.
- [ ] **Evolution per-repo LoRA (64.2).** Trained by `train_prlora_gru_chunks.sh` from
      `REPO_DATASET_GRU/train.json` (= `gru_train.json`, April; IR val/test are separate files,
      so no test leakage), but with the pre-EOS `train_lora.py`. Retraining it with
      `--append-eos` is 8 chunks x up to 24 h; not submitted yet.

## 3. Paper inconsistencies still to fix

- [ ] **Anonymity.** `main.tex` uses `\usepackage[preprint]{acl}` with author names, and the
      acknowledgments name people and grant numbers. For ARR, switch to `[review]` and
      hide the acknowledgments.
- [ ] **Repo-count scaling table** (`table-ablation_data.tex`). Rows for 500 and 623
      training repositories, with 623 = 100% and 409 = 66%. The benchmark has 409 training
      repositories and 604 in total. Find out what these runs were; fix or drop the rows.
- [ ] **LoRA diversity statistic.** "Pairwise cosines ... mean 0.01, std 0.94" means most
      pairs are near +1 or -1, i.e. nearly collinear adapters, which contradicts "not a
      collapsed mean". Recompute and check.
- [ ] **Qualitative examples use naive RAG/DRC outputs.** The apscheduler and beartype cases
      describe RAG/DRC emitting `<|fim_suffix|>`, impossible under the sentinel ban. In the
      apscheduler figure all prediction rows are commented out, so only the reference
      shows. Regenerate RAG/DRC predictions from the calibrated runs, or drop those cases.
- [ ] **Per-repo variance section mixes tracks.** It cites the evolution table, but the
      data-sparsity caption uses the static pretrained score (46.8), and the "below
      pretrained" fractions use the unbanned evolution pretrained score.
- [ ] **LoRA heatmap figure** compares against an FFT checkpoint trained with DRC (from the
      removed ablation). Text now says so; better to regenerate with the plain FFT.
- [ ] **Commit-position figure text** names FFT among the plotted methods, but the figure
      (`plot_commit_pct_trend.py`) has no FFT curve. Drop "FFT" from `appendix.tex` line 512.
- [ ] **Text2LoRA on static** is essentially the pretrained model (45.8 vs 45.7, EditSim
      0.606 vs 0.605). A reviewer may call it broken, as with RAG. Check whether its
      generated adapters are near zero before claiming it "isolates the head".
- [ ] **Strip comments before packaging source** (`package-source.sh`). Comments contain
      "submitted (naive-prepend)", old FIM-failure text, and the removed ablation; they
      would be visible in an arXiv source upload. Use `arxiv_latex_cleaner` or similar.

## 4. Done

Earlier this week:
- [x] Pretrained re-run with the sentinel ban; evolution 35.7 / 35.9, OOD 51.9.
- [x] Calibration table rewritten (pretrained with and without ban; naive vs calibrated);
      caption does not refer to a previous version.
- [x] Calibration text: ban applied to Pretrained; ranges 1.1-3.3 / 3.7-4.8 / 0.8-1.5 pp.
- [x] Parameter counts (~340M / ~713M), adapter size (0.66M, 1.3 MB), storage
      (0.7 / 1.4 GB), Evo head d_h=1024.
- [x] Compute-budget and efficiency tables (input tokens, latency points, update 21-247 s).
- [x] Conclusion OOD sentence; repo-size and DRC-coverage wording; RAG-k sweep caveat.

Oct 10:
- [x] Related work: replaced the red `\Fix{cite: ...}` with a SHINE citation
      (`liu2026shine` added to `bib.bib`).
- [x] Discussion (printed at the end of the appendix): Evo head no longer described as
      reused; "gaps to pLoRA on CR" removed; Q3 attribution softened.
- [x] Method: Evo head described as "a projection head of the same design", not "the
      shared head".
- [x] Removed DRC-training-ablation leftovers: "+DRC" column and "Max DRC tokens" row in the
      training table, "with and without training-time DRC", "DRC training requires 8K",
      "Code2LoRA-Static+DRC ~18 h".
- [x] Training table: per-repo LoRA dropout 0.0 -> 0.05 (matches `train_lora.py`).
- [x] Efficiency: FFT 3.1 GB moved to shared storage (it is one model, not per repo);
      RAG extra tokens <=1,536; DRC footnote (static median-mean vs evolution 4,096 cap);
      text no longer says "500-2,000 for both".
- [x] Significance: 5,000 resamples (was "10^4"), continuity-corrected McNemar (was
      "exact"); results text now lists the tested comparisons instead of "every headline gap".
- [x] Limitations: removed the unsupported "pytest-based execution probe" clause.
- [x] Compute-budget table no longer runs 55 pt into the margin (first cell split over
      two lines). Paper compiles cleanly; the only remaining overfull box (10 pt,
      appendix lines 1119-1126) predates these edits.

## 5. Response letter (`rebuttal/response_letter.md`) is out of date

- [ ] Remove "the ban leaves pretrained -0.13 pp / only benefits the context baselines";
      give the pretrained-with-ban numbers (35.7 / 35.9 evolution, 51.9 OOD).
- [ ] Pretrained numbers in the calibration bullets (31.5 / 29.3, 44.6).
- [ ] "Context injection improves over pretrained by 5-8 pp" -> about 1 pp on evolution.
- [ ] Storage: adapter 0.66M params (1.3 MB), not 18.5M; hypernetwork 0.7 / 1.4 GB, not
      1.4 / 1.5 GB; efficiency-table correction paragraph likewise.
- [ ] Incremental update 21-247 s (not 21-23 s).
- [ ] Significance: 5,000 resamples and continuity-corrected McNemar.
- [ ] Mention the new static EOS-retrained numbers once available.
- [ ] Note any of sections 2-3 that get fixed (target-type table, extra significance tests,
      training-budget disclosure).

## 6. Follow-up SLURM jobs (submitted Oct 10)

All outputs under `/project/6095632/lhotsko`, account def-yuntian.
Re-run `sbatch scripts/slurm/significance_followups.sh` any time; missing inputs are listed.

| Job | What | Output | Depends on |
|---|---|---|---|
| 23676479 [0-7] | FFT+RAG with `### Target:` marker + ban, old FFT checkpoint (256/k5 and 512/k3, plain and `repo_fim`, CR/IR) | `FFT_RAG_FIM_BAN_MARKER/fft_orig/` | - |
| 23676480 [0-7] | Same on the EOS FFT checkpoint | `FFT_RAG_FIM_BAN_MARKER/fft_eos/` | 23671441_1 |
| 23676501 [0-3] | FFT(EOS) / sLoRA(EOS) + naive RAG 256/k5 (RAG-budget table rows) | `STATIC_EOS/results/*_rag256_k5_*` | 23671441_0, _1 |
| 23676513 | Matched evolution sLoRA: 3 epochs on the 215,129 IR-train commit rows (~38 h) | `SLORA_V2_MATCHED/h100_v2_irtrain_3ep/` | - |
| 23676586 [0-11] | Its CR / IR / OOD sharded eval | `BASELINES_V2/slora_irtrain_3ep/` | 23676513 |
| 23676587 [0-11] | Ban control: reported sLoRA anchor re-scored with the ban, CR / IR / OOD | `BASELINES_V2/slora_anchor_banned/` | - |
| 23676719 [0-11] | Existing Text2LoRA SFT, evolution / OOD, with marker | `BASELINES_V2/text2lora_full7_marker/` | - |
| 23676720 [0-1] | Existing Text2LoRA SFT, static CR / IR, marker + ban | `T2L_FAIR/static_eval/full7_marker/` | - |
| 23676723 | Text2LoRA SFT retrain with EOS + left truncation (same config, ~7 h) | `T2L_FAIR/sft/code_sft_v2_full7_eos_23676723/` | - |
| 23676724 [0-11] / 23676725 [0-1] | Retrained Text2LoRA: evolution / OOD and static evals | `BASELINES_V2/text2lora_full7_eos_marker/`, `T2L_FAIR/static_eval/full7_eos_marker/` | 23676723 |
| 23676787 [0-5] | Code2LoRA-Static adapter swap (CR own / swap / mean-emb / mean-adapter, IR swap / mean-adapter) + exact dW Gram / PCA over CR+IR repos | `ADAPTER_SWAP_STATIC/` | - |
| 23676995 | Significance tables (CPU) | `SIGNIFICANCE_FOLLOWUPS/significance_followups.{md,json}` | all of the above except training |

Code changes behind these jobs (all opt-in; defaults unchanged):
`baselines/rag/test_rag.py --target-marker`; `evaluation/run_baselines_v2.py --target-marker`
(+ `TARGET_MARKER`, `OUT_DIR` in `eval_baselines_v2_sharded.sh`, and `TEXT2LORA_DIR` now
defaults to `baselines/text2lora_moved`); `evaluate_text2lora_code.py --target-marker --fim-ban`;
`train_code_sft.py` `T2L_EOS_LEFT_TRUNC`, `T2L_DIR`, `T2L_SAVE_ROOT`;
`load_train_qnas(in_repo_split=, max_qna_per_commit=)` + `train_slora_v2.py --in-repo-split`
(+ `IN_REPO_SPLIT`, `OUT_DIR` in `train_slora_v2.sh`). New: `analysis/rebuttal/adapter_swap_static.py`,
`analysis/rebuttal/significance_followups.py`, `scripts/slurm/{eval_trained_rag_eos,
train_text2lora_code_sft_v2_full7_eos,eval_text2lora_static_fair,adapter_swap_static,
significance_followups}.sh`. Static Text2LoRA uses
`T2L_FAIR/code_embeddings_v2_with_ood_v1fallback.pt` (v2 embeddings; the 12 static repos v2
missed fall back to v1, same-repo v1/v2 cosine 0.93).

## 7. Code2LoRA improvement round (Oct 10, later)

Diagnosis that drove it:
- **Static repo embeddings barely differ.** Over the 461 CR+IR test repos, mean pairwise
  cosine is 0.91 (min 0.66), and the mean vector carries 95% of each embedding's norm.
  Centred, they are diverse (mean |cos| 0.15, 214 PCA dims for 90% variance). The hypernet
  feeds the raw L2-normalised vector to its trunk, so the shared part dominates. This is
  consistent with the swap / mean-adapter collapse above. The split JSONs carry no per-file
  embeddings (`file_embeddings` is null).
- **The reported Evo checkpoint saw < 0.4 epoch.** `CODE2LORA_GRU/h100_v2_gru_3ep` crashed
  with CUDA OOM at repo 322/400 of epoch 0 (`slurm_logs/train_c2l_gru_v2_14168429.err`);
  `gru_head.best.pt` is the 160-repo eval. The paper describes it as 3 epochs. Cause:
  `loss.backward(retain_graph=True)` per micro-batch kept every micro-batch's LLM
  activations alive until the commit ended.

Code (all opt-in; old checkpoints load unchanged):
- `hypernetwork_sampled.py`: `--base-rank` (learned per-layer base LoRA concatenated with
  the generated one along the rank axis), `--ctx-standardize` (z-score with training-repo
  stats, stored as buffers), `--constant-ctx` (conditioning ablation), `--target-marker`.
  The checkpoint config stores `lora_rank`, `alpha`, `target_marker` and `base_model`, which
  `hypernetwork_sampled_test.py` and `adapter_swap_static.py` now read (geometry adds a
  `generated_only` block when there is a base LoRA).
- `code2lora_core.Code2LoRAHead`: `n_layers`, `per_layer`, `base_rank`; `inject_lora_weights`
  handles per-layer outputs; `train_code2lora_gru_v2.py --per-layer-head --base-rank`.
- `train_code2lora_gru_v2.py` memory fix: the LLM backpropagates into detached leaf copies of
  (A, B), and their grads go through head + GRU once per task group (identical gradients).
  A task group that still OOMs is dropped whole and counted (`[oom-skip #n]` in the log).
- `train_code2lora_gru_v2.sh`: `OUT_DIR`, `HEAD_ARGS`. `train_prlora_gru_chunks.sh`: `APPEND_EOS`.

| Job | What | Output (`/project/6095632/lhotsko/`) | Depends on |
|---|---|---|---|
| 23679149 | Static v2 GPU smoke (FFT backbone, 4 repos) | `HYPERNET_V2/_smoke_fft` | - |
| 23679160 / 61 / 62 | Static v2 `pt`: per-layer r16 + base r16 + standardised ctx, pretrained backbone; CR/IR eval; swap + geometry | `HYPERNET_V2/pt{,_results,_swap}` | 23679149 |
| 23679163 / 64 / 65 | Static v2 `fft`: same on the EOS FFT backbone with the FFT prompt (`\n### Target:\n`) | `HYPERNET_V2/fft{,_results,_swap}` | 23679149 |
| 23679166 / 68 | Control `pt_const`: `pt` with conditioning removed | `HYPERNET_V2/pt_const{,_results}` | 23679149 |
| 23679169 / 70 | Control `fft_const`: `fft` with conditioning removed (= FFT + extra shared LoRA) | `HYPERNET_V2/fft_const{,_results}` | 23679149 |
| 23679191 [0-7] | Evolution per-repo LoRA retrained with `--append-eos` (+ per-repo IR-test eval) | `EVO_EOS/PER_REPO_LORA_GRU_EOS/` | - |
| 23679398 | Evo smoke (3 repos, 1 epoch, per-layer + base head) | `EVO_V2/_smoke` | - |
| 23679399 / 400 / 401 | Evo, reported architecture, full 3 epochs (memory fix only); CR+IR / OOD eval | `EVO_V2/full3ep{,_eval,_ood}` | 23679398 |
| 23679402 / 403 / 404 | Evo v2: per-layer head + base r16 (alpha 64), 3 epochs; CR+IR / OOD eval | `EVO_V2/v2_pl_base16{,_eval,_ood}` | 23679398 |

Every variant goes in the paper's ablation table, including those that lose. The `*_const`
controls decide whether a gain is due to repo conditioning or just extra capacity / training.

Results in so far (Oct 10, 8:50; EM %, CR / IR [/ OOD]):
- Static: sLoRA EOS 64.6 / 67.4; FFT EOS 63.6 / 68.5; pLoRA EOS IR 65.1 (409 repos,
  5,222 QnAs); FFT EOS + RAG 256/k5 66.7 / 70.2 (repo_fim 66.1 / 70.0; k3 CR 66.2, IR
  pending); old FFT + RAG with marker 53.1-54.1 / 54.6-57.1. Code2LoRA-Static 63.8 / 66.2
  is now below sLoRA, FFT, pLoRA and FFT+RAG on IR, and below sLoRA and FFT+RAG on CR.
- Evolution: ban control on the reported sLoRA anchor 55.07 / 61.33 / 72.26 (identical to
  the reported 55.1 / 61.3 / 72.3). Text2LoRA with the `### Target:` marker 53.1 / 56.7 /
  70.1 (reported, off-format: 41.7 / 43.5 / 60.4). Code2LoRA-Evo 60.3 / 64.5 / 74.1 still
  leads every evolution baseline measured so far (matched sLoRA and EOS pLoRA pending).
- The static target for Code2LoRA is now FFT EOS + RAG; the fair comparison for it is
  Code2LoRA + the same RAG context (to add once the v2 checkpoints exist).

Commit-position figure on current runs: `analysis/rebuttal/commit_pct_trend_new.py` ->
`/project/6095632/lhotsko/FIGS_NEW/commit_pct_trend{,_noband}.{pdf,png,json,md}`. The paper's
`plot_commit_pct_trend.py` reads stale inputs (unbanned pretrained/RAG/DRC at 31.5/23.6/31.1,
off-format Text2LoRA). With the table's runs, the linear slope over the timeline is -5.5 to
-4.7 pp per 100% for pretrained/RAG/DRC, about 0 for sLoRA (+0.3) and Text2LoRA (-0.4),
+1.5 for Code2LoRA-Static and +3.9 for Evo. So `appendix.tex` line 512 ("snapshot-based
methods ... steepest downward drift ... Evo stays flattest") and `discussion.tex` line 24
("shallowest staleness drift") are not supported: no trained adapter drifts down, and Evo is
the only one that rises clearly. Evo's lead per bin: +3.3 to +7.8 over sLoRA, +3.0 to +6.6
over Static.

Not submitted (need a decision): evolution FFT.
There is no evolution FFT result anywhere in the paper: `FFT_V2/h100_v2` (checkpoints to
64000, May) was trained on the full commit parquet (contains IR val/test commits) and never
evaluated, and `plot_commit_pct_trend.py` plots no FFT curve. Fix the appendix sentence
"the snapshot-based methods (Code2LoRA-Static, sLoRA, FFT)" (`appendix.tex` line 512) by
dropping FFT; execution pilot (`exec_pilot.py` builds venvs
and likely needs network, which compute nodes lack).
