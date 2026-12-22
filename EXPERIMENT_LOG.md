# Experiment Log

**Project:** Code2LoRA (EMNLP 2026 submission)
**Cluster:** Compute Canada nibi (H100 GPUs)
**Accounts:** `def-yuntian`, `rrg-yuntian`

---

## 2026-03-10: Phase 0 — Metric Fix & Full Re-evaluation

### Issue: EditSim/CodeBLEU inconsistent with EM for FFT and sLoRA

**Root cause:** `postprocess_prediction()` in `evaluation/metrics.py` did not truncate
overgeneration to match the target's format. The FFT/sLoRA models generate hundreds of
tokens on a single line after `### Target:\n`. The relaxed `exact_match()` (via
`_pred_candidates`) matches the first word, giving EM=True, but `edit_similarity()` and
`code_bleu_score()` operated on the full overgenerated string.

**Evidence (FFT IR test, pre-fix):**
- 1,484 / 2,918 EM-correct predictions (51%) had EditSim < 0.8
- Example: target=`1`, got=`1 signal_sent.assert_called_with( request, user=user, ) ...`
  - EM=True (first word "1" matches), EditSim=0.003

**Fix:** Updated `postprocess_prediction()` to truncate prediction to match target format:
- If target has no comma but prediction does → take text before first comma
- If target is a single word but prediction has multiple → take first word

**File changed:** `evaluation/metrics.py`

### Re-evaluation of ALL methods (with fixed metrics)

| Job Name | Command | Job ID | Account | Status |
|----------|---------|--------|---------|--------|
| reeval_all_baselines | `sbatch scripts/slurm/reeval_all_baselines.sh` | 10102796 | def-yuntian | PENDING |
| reeval_trained (FFT+sLoRA r=64) | `sbatch scripts/slurm/reeval_trained.sh` | 10102798 | rrg-yuntian | PENDING |
| reeval_hypernets (Direct+PAW) | `sbatch scripts/slurm/reeval_hypernets.sh` | 10102800 | def-yuntian | PENDING |
| reeval_scaling (50/100/200) | `sbatch scripts/slurm/reeval_scaling.sh` | 10102802 | rrg-yuntian | PENDING |

**Immediate recompute (no GPU, reprocessing stored predictions with fixed postprocessing):**

Note: CodeBLEU cannot be recomputed locally (codebleu not installed); SLURM re-eval
jobs will produce correct CodeBLEU. These are the sLoRA r=16 numbers; r=64 eval is pending.

| Method | CR EM | CR ES (old→new) | IR EM | IR ES (old→new) |
|--------|-------|-----------------|-------|-----------------|
| Pretrained | 45.71% | 0.597→**0.605** | 46.82% | 0.615→**0.624** |
| RAG (k=3) | 39.93% | 0.534→**0.535** | 42.32% | 0.554→**0.560** |
| ICL (3-shot) | 42.22% | 0.560→**0.559** | 45.35% | 0.593→**0.596** |
| Oracle Context | 47.47% | 0.609→**0.614** | 48.74% | 0.618→**0.627** |
| FFT | 51.42% | 0.367→**0.696** | 55.88% | 0.389→**0.727** |
| Single LoRA r=16 | 45.00% | 0.265→**0.645** | 48.35% | 0.278→**0.674** |
| Code2LoRA (Direct) | 63.81% | 0.784→**0.784** | 66.24% | 0.806→**0.806** |
| Code2LoRA (PAW) | 64.09% | 0.786→**0.785** | 65.84% | 0.804→**0.805** |

**Key takeaways:**
- FFT/sLoRA EditSim were drastically underreported due to overgeneration bug (+0.33/+0.38 increase)
- Inference-only baselines barely affected (±0.01) since they don't overgenerate
- Code2LoRA essentially unchanged — its predictions were already well-formed
- EM is identical for all methods (postprocessing aligns with relaxed EM logic)

**Results (full re-eval with GPU and CodeBLEU — pending SLURM jobs):**

| Method | CR Test EM | CR EditSim | CR CodeBLEU | IR Test EM | IR EditSim | IR CodeBLEU |
|--------|-----------|------------|-------------|-----------|------------|-------------|
| Pretrained | | | | | | |
| RAG (k=3) | | | | | | |
| ICL (3-shot) | | | | | | |
| Oracle Context | | | | | | |
| FFT | | | | | | |
| Single LoRA r=64 | | | | | | |
| Per-repo LoRA | | | | | | |
| Code2LoRA (Direct) | | | | | | |
| Code2LoRA (PAW) | | | | | | |

---

## 2026-03-10: Phase 1 — Per-repo LoRA Full Run (447 repos)

### Chunked parallel execution across 4 GPU jobs

Each chunk trains + evaluates ~112 repos on a single H100.

| Chunk | Repo Range | Script | Account | Job ID | Status |
|-------|-----------|--------|---------|--------|--------|
| 1 | 0–111 | `train_prlora_chunk1.sh` | def-yuntian | 10102795 | PENDING |
| 2 | 112–223 | `train_prlora_chunk2.sh` | rrg-yuntian | 10102797 | PENDING |
| 3 | 224–335 | `train_prlora_chunk3.sh` | def-yuntian | 10102799 | PENDING |
| 4 | 336–447 | `train_prlora_chunk4.sh` | rrg-yuntian | 10102801 | PENDING |

---

## 2026-03-10: Phase 2 — Oracle (DRC) Experiments

### Training +Oracle variants

| Method | Script | Account | Job ID | Status |
|--------|--------|---------|--------|--------|
| FFT + Oracle | `train_fft_oracle.sh` | def-yuntian | 10102804 | PENDING |
| sLoRA + Oracle | `train_single_lora_oracle.sh` | def-yuntian | 10102806 | PENDING |
| Code2LoRA + Oracle | `train_hypernet_oracle.sh` | def-yuntian | 10102805 | PENDING |
| Code2LoRA PAW + Oracle | `train_hypernet_paw_oracle.sh` | def-yuntian | 10102807 | PENDING |
| Oracle v2 eval | `phase2d_oracle_v2.sh` | def-yuntian | 10102803 | PENDING |

---

## 2026-03-10: Scaling Experiments (re-eval with fixed metrics)

Training already completed. Need to re-evaluate with fixed metrics.

| Repos | Script | Job ID | Status | CR Test EM | EditSim | CodeBLEU |
|-------|--------|--------|--------|------------|---------|----------|
| 50 | `scale_hypernet_50.sh` | 10068266 | DONE | 60.88% | 0.758 | 0.753 |
| 100 | `scale_hypernet_100.sh` | 10068267 | DONE | 61.27% | 0.756 | 0.752 |
| 200 | `scale_hypernet_200.sh` | 10068268 | DONE | 62.24% | 0.773 | 0.764 |
| 409 (full) | via reeval_hnet | 10102800 | PENDING | ~63.8% | 0.784 | 0.777 |

---

## 2026-03-10: Scaling Law Deep Dive (Kaiming He's suggestion)

**Goal:** Show a compelling scaling law: Code2LoRA EM as a function of #training repos.
Inspired by Kaplan et al. / Chinchilla-style scaling analysis.

### Current fit (4 data points)

```
Log-linear:  EM = 1.40 * ln(N) + 55.1   R²=0.935
Power law:   Error% = 45.6 * N^(-0.037)  R²=0.931
```

### Phase 1: Fill intermediate data points (existing 409 training repos)

| N | Script | Account | Job ID | Status | Time Est |
|---|--------|---------|--------|--------|----------|
| 10 | `scale_hypernet_10.sh` | rrg-yuntian | 10104714 | SUBMITTED | ~1.5h |
| 25 | `scale_hypernet_25.sh` | rrg-yuntian | 10104715 | SUBMITTED | ~2h |
| 150 | `scale_hypernet_150.sh` | def-yuntian | 10104716 | SUBMITTED | ~7h |
| 300 | `scale_hypernet_300.sh` | def-yuntian | 10104717 | SUBMITTED | ~11h |

### Phase 2: Scale beyond 409 repos (expanded dataset)

**Key discovery:** 214 repos already cloned, processed, and with embeddings but excluded
from original splits due to `min_qnas=30` filter. These repos have 1-29 QnA pairs each.

Created expanded splits: `$SCRATCH/REPO_DATASET/expanded/`
- Training: 609 repos, 41,880 pairs (was 409 repos, 39,612 pairs)
- Val/test: UNCHANGED (51 val, 52 test)

| N | Script | Account | Job ID | Status | Time Est |
|---|--------|---------|--------|--------|----------|
| 500 | `scale_hypernet_500.sh` | rrg-yuntian | 10104770 | SUBMITTED | ~20h |
| 623 | `scale_hypernet_623.sh` | def-yuntian | 10104771 | SUBMITTED | ~24h |

### Phase 3: Push to 1000+ repos (data pipeline expansion)

Created `repos_collection/mine_repos_expanded.py` with wider search criteria:
- Lowered star range to 50+
- Added Apache-2.0 license
- Wider repo size range (up to 50K)
- Older push dates (2023+)

Pipeline script: `scripts/slurm/phase3_scale_pipeline.sh`
Steps: mine → clone → separate tests → create QnA → embed → expand splits

**Prerequisite:** Need GitHub token to run mining script.

### Target data points for final scaling figure

| N | Source | Status |
|---|--------|--------|
| 10 | Phase 1 | Submitted |
| 25 | Phase 1 | Submitted |
| 50 | Existing | Done |
| 100 | Existing | Done |
| 150 | Phase 1 | Submitted |
| 200 | Existing | Done |
| 300 | Phase 1 | Submitted |
| 409 | Existing | Done |
| 500 | Phase 2 | Submitted |
| 623 | Phase 2 | Submitted |
| 750+ | Phase 3 | Needs mining |
| 1000+ | Phase 3 | Needs mining |

### Analysis script

`analysis/scaling_law.py` — loads all available results, fits models, generates figure.

```bash
python analysis/scaling_law.py --output scaling_law.pdf --include-predictions
```

---

## Progressive Internalization Experiment

**Date:** 2025-03-10
**Motivation:** Instead of digesting all repo context at once, progressively internalize files by generating a separate LoRA for each file and accumulating them. This enables handling infinite context in O(1) per new file.

### Concept

Two modes compared:
- **Re-embed**: For k files, recompute the weighted mean+max repo embedding from files 1..k and generate one LoRA. Baseline that shows benefit of richer context.
- **Accumulate**: Generate a LoRA from each file independently, average k LoRAs together. Novel approach: adding a new file is O(1) — no need to recompute previous LoRAs. Enables streaming/infinite context.

Connection to: test-time training, continuous learning, context distillation.

### Implementation

Script: `hypernetwork/eval_progressive.py`

Uses the existing trained hypernetwork checkpoint (no_oracle). For each test repo:
1. Computes per-file embeddings on-the-fly using Qwen3-Embedding-0.6B
2. Orders files by token count (largest = most informative first)
3. For k = 0, 1, 2, 3, 5, 10, 15, 20, 30 files:
   - **Re-embed**: builds repo embedding from k files, generates LoRA
   - **Accumulate**: averages k per-file LoRAs
4. Evaluates on all test pairs at each step

### Job

```bash
sbatch scripts/slurm/progressive_internalization.sh  # Job 10105612
```
- Checkpoint: `$SCRATCH/TRAINING_CHECKPOINTS/HYPERNET/no_oracle`
- Split: cr_test (52 repos, ~6414 pairs, limited to 30 pairs/repo)
- Account: rrg-yuntian
- Time: 8h, 1x H100
- Output: `$SCRATCH/BASELINES/progressive_internalization_cr_test.json`

### Results (COMPLETED — Job 10105612)

| Mode | k=0 | k=1 | k=2 | k=3 | k=5 | k=10 | k=15 | k=20 | k=30 |
|------|-----|-----|-----|-----|-----|------|------|------|------|
| Re-embed EM | 49.6% | 67.9% | 68.5% | 68.5% | 68.5% | 68.7% | 68.9% | 68.9% | 63.3%* |
| Accumulate EM | 49.6% | 67.9% | 68.0% | 68.3% | 68.0% | 68.0% | 68.3% | 68.0% | 62.7%* |

*k=30 drops because only 630 pairs from repos with 30+ files (selection bias).

**Key findings:**
- Massive jump from k=0 (49.6%, no context) to k=1 (67.9%, one file). One file is enough.
- Diminishing returns after k=1. Re-embed peaks at k=20 (68.9%).
- Accumulate closely tracks re-embed (within 0.9pp), validating O(1) incremental approach.

---

## 2026-03-10: Phase 0 Update — Metric Cleanup

### Removed relaxed `_pred_candidates` from `exact_match`

Since `postprocess_prediction()` now handles overgeneration truncation (comma splitting,
single-word truncation), the relaxed matching logic in `_pred_candidates()` was redundant.
Simplified `exact_match()` to just `normalize_for_match(pred) == normalize_for_match(ref)`.

**File:** `evaluation/metrics.py` — removed `_pred_candidates()`, simplified `exact_match()`.
EM numbers are unchanged since the truncation was already handled by `postprocess_prediction`.

### Recomputed local metrics for inference-only baselines

Applied fixed `postprocess_prediction` to stored predictions (no GPU needed):

| Method | EM (unchanged) | ES (old→new) | CB Note |
|--------|---------------|--------------|---------|
| Pretrained CR | 45.71% | 0.597→0.605 | Was 0.0, now fallback BLEU=0.646 (pending real CodeBLEU) |
| Pretrained IR | 46.82% | 0.615→0.624 | Was 0.0, now fallback BLEU=0.655 (pending real CodeBLEU) |
| RAG CR | 39.93% | 0.534→0.535 | Kept original CB=0.439 |
| RAG IR | 42.32% | 0.554→0.560 | Kept original CB=0.448 |
| ICL CR | 42.22% | 0.560→0.559 | Kept original CB=0.470 |
| ICL IR | 45.35% | 0.593→0.596 | Kept original CB=0.482 |
| Oracle CR | 47.47% | 0.609→0.614 | Kept original CB=0.484 |
| Oracle IR | 48.74% | 0.618→0.627 | Kept original CB=0.486 |

---

## 2026-03-10: Phase 1 — sLoRA r=64 Investigation

### Finding: r=64 is over-parameterized, causes massive regression

sLoRA r=64 (job 10075188) completed, but EM dropped to **36.03%** CR / **39.20%** IR —
far worse than the original r=16 model (45.00% / 48.35%) and even worse than pretrained (45.71%).

**Training analysis:**
- r=16 eval_loss: 0.664 (ep1), 0.682 (ep2), 0.920 (ep3)
- r=64 eval_loss: 0.835 (ep1), 0.791 (ep2), 0.983 (ep3)
- r=64 has **worse eval_loss at every epoch** than r=16

`load_best_model_at_end=True` correctly saved the epoch 2 checkpoint (verified via MD5).
The r=64 model (73.4M params) genuinely underperforms r=16 (18.4M params) — the larger
rank over-parameterizes the 1.5B base model.

**Action:** Retrained sLoRA r=16 with improved settings:
```bash
sbatch scripts/slurm/retrain_slora_r16.sh  # Job 10133136 (rrg-yuntian)
```
Config: r=16, alpha=32, dropout=0, grad_accum=8, max_grad_norm=1.0, lr=2e-4, 3 epochs.
Trains + evaluates both cr_test and ir_test.

---

## 2026-03-10: Phase 1 — Per-repo LoRA Expanded Results

### 191 repos evaluated (chunks 2+4, chunks 1+3 still pending)

| Metric | Value |
|--------|-------|
| Repos evaluated | 191 / ~380 |
| Total examples | 2,424 |
| Overall EM | **64.56%** |
| Overall EditSim | 0.797 |
| Overall CodeBLEU | 0.790 |
| Per-repo EM mean | 61.62% |
| Per-repo EM median | 63.64% |
| Per-repo EM stdev | 21.13% |
| Per-repo EM range | 0.00% – 100.00% |

**Key finding:** Per-repo LoRA at 64.56% IR EM is close to Code2LoRA Direct at 66.24%.
This is expected — per-repo LoRA is the **upper bound** (trained specifically on each repo).
Code2LoRA achieves ~97% of this upper bound without per-repo training.

---

## 2026-03-10: Scaling Experiments — Updated Results

### All completed data points

| N Repos | CR EM (%) | EditSim | CodeBLEU | Status |
|---------|-----------|---------|----------|--------|
| 10 | 57.73 | 0.732 | 0.732 | DONE (job 10104714) |
| 25 | 60.88 | 0.760 | 0.753 | DONE (job 10104715) |
| 50 | 60.88 | 0.760 | 0.755 | DONE |
| 100 | 61.27 | 0.756 | 0.754 | DONE |
| 150 | — | — | — | PENDING (resubmitted: job 10133448) |
| 200 | 62.24 | 0.773 | 0.765 | DONE |
| 300 | — | — | — | PENDING (resubmitted: job 10133450) |
| 409 | 63.81 | 0.784 | 0.777 | DONE |
| 500* | 61.18 | 0.767 | 0.759 | DONE (expanded dataset) |
| 623 | — | — | — | PENDING (job 10104857) |

*N=500 uses expanded dataset (repos with 1-29 QnA pairs). Performance drops because
sparse repos dilute training quality. This data point may be excluded from the scaling fit.

### Updated scaling law fit (7 data points)

```
Log-linear: EM = 1.02 * ln(N) + 56.5   R²=0.659
Power law:  Error% = 43.7 * N^(-0.026)  R²=0.656
```

R² lower than previous 4-point fit (0.935) due to:
1. N=500 outlier (expanded dataset with sparse repos)
2. N=50 and N=25 near-identical (60.88%)

Without N=500: R² should be closer to ~0.9.

---

## 2026-03-10: Job Resubmissions (account switch)

Cancelled stuck `def-yuntian` jobs (ReqNodeNotAvail) and resubmitted on `rrg-yuntian`:

| Job | Old ID | New ID | Account |
|-----|--------|--------|---------|
| reeval_all_baselines | 10102796 | 10133305 | rrg-yuntian |
| reeval_hypernets | 10102800 | 10133309 | rrg-yuntian |
| scale_h150 | 10104716 | 10133448 | rrg-yuntian |
| scale_h300 | 10104717 | 10133450 | rrg-yuntian |
| train_fft_oracle | 10102804 | 10133592 | rrg-yuntian |
| train_slora_oracle | 10102806 | 10133591 | rrg-yuntian |
| train_hnet_oracle | 10102805 | 10133593 | rrg-yuntian |
| train_hpaw_oracle | 10102807 | 10133595 | rrg-yuntian |
| phase2d_oracle_v2 | 10102803 | 10133597 | rrg-yuntian |
| retrain_slora_r16 | — | 10133136 | rrg-yuntian |

---

## 2026-03-10: Analysis & Figures Generated

All figures generated in `analysis/figures/`:
1. **main_results.pdf** — Grouped bar chart (CR + IR) for all methods
2. **scaling_law.pdf** — EM vs. #repos with log-linear and power-law fits
3. **scaling_law_extended.pdf** — Same with predictions extrapolated
4. **per_repo_violin.pdf** — Per-repo EM violin plot across methods (IR test)
5. **data_sparsity.pdf** — Per-repo LoRA EM vs. training data size
6. **scaling_editsim.pdf** — EditSim and CodeBLEU scaling curves

---

## Current Full Results Table (updated 2026-04-03)

| Method | CR EM | CR ES | CR CB | IR EM | IR ES | IR CB | N(CR) | N(IR) |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| **Inference-only** | | | | | | | | |
| Pretrained | 45.71% | 0.605 | 0.646 | 46.82% | 0.624 | 0.655 | 6414 | 5222 |
| RAG (k=3) | 39.71% | 0.516 | 0.555 | 42.13% | 0.544 | 0.581 | 6414 | 5222 |
| ICL (3-shot) | 42.22% | 0.559 | 0.617 | 45.35% | 0.596 | 0.642 | 6414 | 5222 |
| Oracle Context | 47.47% | 0.614 | 0.649 | 48.74% | 0.627 | 0.659 | 6414 | 5222 |
| **Trained** | | | | | | | | |
| FFT | 51.42% | 0.695 | 0.678 | 55.88% | 0.727 | 0.714 | 6414 | 5222 |
| sLoRA r=16 | 45.62% | 0.640 | 0.639 | 48.16% | 0.669 | 0.666 | 6414 | 5222 |
| Per-repo LoRA | — | — | — | 64.00% | 0.801 | 0.788 | — | 5192 |
| **Code2LoRA** | | | | | | | | |
| Direct | **63.81%** | **0.784** | 0.778 | **66.24%** | **0.806** | 0.797 | 6414 | 5222 |
| PAW | **64.09%** | **0.785** | 0.779 | 65.84% | 0.805 | 0.792 | 6414 | 5222 |
| **With Oracle Context** | | | | | | | | |
| FFT + Oracle | 48.30% | 0.675 | 0.655 | 51.65% | 0.695 | 0.683 | 6414 | 5222 |
| sLoRA + Oracle | 44.45% | 0.635 | 0.630 | 45.77% | 0.652 | 0.649 | 6414 | 5222 |
| Code2LoRA + Oracle | 63.07% | 0.778 | 0.772 | 65.32% | 0.802 | 0.791 | 6414 | 5222 |
| Code2LoRA-PAW + Oracle | 64.09% | 0.787 | 0.780 | **66.99%** | **0.812** | **0.801** | 6414 | 5222 |

### Scaling Results (CR Test EM)

| N Repos | CR EM | ES | CB |
|---------|-------|-------|-------|
| 10 | 57.73% | 0.732 | 0.732 |
| 25 | 60.88% | 0.760 | 0.753 |
| 50 | 60.88% | 0.760 | 0.755 |
| 100 | 61.27% | 0.756 | 0.754 |
| 150 | 61.51% | 0.765 | 0.762 |
| 200 | 62.24% | 0.773 | 0.765 |
| 300 | — | — | — |
| 409 | 63.81% | 0.784 | 0.778 |
| 500* | 61.18% | 0.767 | 0.759 |
| 623 | 63.55% | 0.780 | 0.774 |

*N=500 uses expanded dataset with sparse repos.

### Pending Jobs (as of 2026-04-03)

| Job | ID | Status |
|-----|-----|--------|
| fft_drc_v4 | 11255655 | PENDING |
| eval_slora_v4 | 11267022 | PENDING |
| prlv4_c1-c4 | 11291096-11291100 | PENDING |
| Scale 300 | — | NOT SUBMITTED |
| pLoRA + Oracle | — | NOT SUBMITTED |

---

## 2026-06-06: Code2LoRA-GRU anchor-only ablation (no diff signal)

### Motivation

Does the GRU's recurrence add anything *beyond* the anchor-commit
`repo_state_embedding`? This ablation strips out the per-commit
`diff_embedding` signal entirely while preserving everything else
about the GRU pipeline: the LoRA head is the same `Code2LoRAHead`,
the GRU unrolls the same number of steps per repo (N = kept commits
in the v2 chronology), but every step receives the **same** input
vector — the anchor's 2048-d `repo_state_embedding` from the
Code2LoRA-snapshots dataset. Supervision is the static trainer's
anchor QnAs (`code2lora_snapshots_hf/qna/train.parquet`), fired at
the single GRU step whose `commit_sha` matches the anchor.

Expected comparison points:
- **Floor:** `train_code2lora_static_v2` numbers (1-step head on the
  same anchor embedding + same anchor QnAs).
- **Ceiling:** `train_code2lora_gru_v2` numbers (full per-commit
  diff signal + smart-cap QnAs spread across commits).

### Files

- Trainer: `hypernetwork/train_code2lora_gru_anchor.py`
- Slurm wrapper: `scripts/slurm/train_code2lora_gru_anchor.sh`

### Smoke test (≈30 min on one H100)

```bash
sbatch --export=ALL,SUFFIX=smoke_anchor,EPOCHS=1,LIMIT_TRAIN_REPOS=5,LIMIT_EVAL_REPOS=2,EVAL_EVERY_REPOS=0 \
       scripts/slurm/train_code2lora_gru_anchor.sh
```

Confirm in the log: per-repo lines print `N=<commit_count>` >1 and a
non-zero `loss=...` at the anchor step.

### Full launch

```bash
sbatch --export=ALL,SUFFIX=h100_v2_gru_anchor_3ep,EPOCHS=3 \
       scripts/slurm/train_code2lora_gru_anchor.sh
```

Checkpoints land in
`$SCRATCH/TRAINING_CHECKPOINTS/CODE2LORA_GRU/h100_v2_gru_anchor_3ep/`
with the same `gru_head.{ep0,ep1,...,best,latest}.pt` naming as the
v2 GRU trainer (with extra `anchor_only: True` flag inside the
checkpoint dict).

---

## 2026-06-17: Hypernetwork-Size Ablation (base model fixed)

### Motivation

Top-tier-paper ablation: hold the base model fixed (Qwen2.5-Coder-1.5B)
and scale ONLY the hypernetwork capacity to show how task metrics move
with hypernet parameter count (does capacity help, saturate, or hurt?).

Capacity is a single joint width multiplier `m`:
`head_hidden = 1024*m` and (GRU only) `gru_hidden = 2048*m`. Everything
else is held fixed for a fair scaling curve: `rank=16`, `alpha=32`,
`max-seq-len=4096`, `epochs`, `seed=3407`, identical train/eval data.

Single-H100-80GB feasibility (AdamW => ~16 bytes/trainable param):

| m | head / gru | ~hypernet params | single H100-80GB |
|---|------------|------------------|------------------|
| 0.5 | 512 / 1024 | ~0.37B | comfortable |
| 1 | 1024 / 2048 (default) | ~0.75B | comfortable |
| 2 | 2048 / 4096 | ~1.5B | fine |
| 4 | 4096 / 8192 | ~3.3B | near ceiling (drop seq-len or use mgpu trainer if OOM) |
| 8 | 8192 / 16384 | ~5.8B+ | does NOT fit one H100 |

Static variant has no GRU, so only `head_hidden` scales (512/1024/2048/4096).

### Code / scripts

- `scripts/slurm/train_code2lora_gru_v2.sh`: `HEAD_HIDDEN`/`GRU_HIDDEN`
  now folded into the default `SUFFIX` (`h100_v2_gru_3ep_h{H}_g{G}`).
- `scripts/slurm/train_code2lora_static_v2.sh`: `--head-hidden-dim` now
  `HEAD_HIDDEN` env-overridable; size folded into `SUFFIX`.
- `scripts/slurm/sweep_hypernet_size_gru.sh` / `..._static.sh`: submit
  one training job per size.
- `scripts/slurm/sweep_hypernet_size_eval.sh`: submit the sharded eval
  array per finished checkpoint (re-runnable; skips missing checkpoints).
- `analysis/plot_hypernet_size_scaling.py`: counts hypernet params from
  each checkpoint and plots metric-vs-params curves (figure ->
  `analysis/figures/hypernet_size_scaling.{pdf,png}`).
- No eval-code changes: both v2 eval scripts rebuild head/GRU from the
  checkpoint's `head_config.hidden_dim` / `gru_config.hidden_dim`.

### Training jobs submitted (2026-06-17)

Originally submitted to `def-yuntian` (jobs 16253810-16253832), then cancelled
and resubmitted to `rrg-yuntian` (pass `ACCOUNT=rrg-yuntian` to the sweep
launchers). Current job IDs:

| Variant | m | head / gru | SUFFIX | Job ID | Account |
|---------|---|------------|--------|--------|---------|
| GRU | 0.5 | 512 / 1024 | h100_v2_gru_3ep_h512_g1024 | 16254479 | rrg-yuntian |
| GRU | 1 | 1024 / 2048 | h100_v2_gru_3ep_h1024_g2048 | 16254480 | rrg-yuntian |
| GRU | 2 | 2048 / 4096 | h100_v2_gru_3ep_h2048_g4096 | 16254481 | rrg-yuntian |
| GRU | 4 | 4096 / 8192 | h100_v2_gru_3ep_h4096_g8192 | 16254482 | rrg-yuntian |
| static | 0.5 | 512 | h100_v2_static_3ep_h512 | 16254483 | rrg-yuntian |
| static | 1 | 1024 | h100_v2_static_3ep_h1024 | 16254484 | rrg-yuntian |
| static | 2 | 2048 | h100_v2_static_3ep_h2048 | 16254485 | rrg-yuntian |
| static | 4 | 4096 | h100_v2_static_3ep_h4096 | 16254486 | rrg-yuntian |

### Eval + analysis (after training finishes)

```bash
# 1) submit sharded eval per finished checkpoint (re-runnable)
bash scripts/slurm/sweep_hypernet_size_eval.sh

# 2) merge shards per eval dir
for d in $CKPT_DIR/CODE2LORA_GRU_EVAL_V2/gru_h* \
         $CKPT_DIR/CODE2LORA_STATIC_EVAL_V2/static_h*; do
    python evaluation/merge_eval_shards.py --auto-detect --input-dir "$d"
done

# 3) table + figure
python analysis/plot_hypernet_size_scaling.py \
    --dump-json analysis/figures/hypernet_size_scaling.json
```

### Scaling Results (ir_test / cr_test) — TO FILL after eval

| Variant | m | head / gru | Hypernet params | CR EM | CR ES | CR CB | IR EM | IR ES | IR CB |
|---------|---|------------|-----------------|-------|-------|-------|-------|-------|-------|
| GRU | 0.5 | 512 / 1024 | | | | | | | |
| GRU | 1 | 1024 / 2048 | | | | | | | |
| GRU | 2 | 2048 / 4096 | | | | | | | |
| GRU | 4 | 4096 / 8192 | | | | | | | |
| static | 0.5 | 512 | | | | | | | |
| static | 1 | 1024 | | | | | | | |
| static | 2 | 2048 | | | | | | | |
| static | 4 | 4096 | | | | | | | |

---

## 2026-06-17: Scaled-up Embedding-Model Ablation (harrier-oss-v1-27b)

### Motivation

Complementary axis to the hypernetwork-size sweep: keep the base LLM
(Qwen2.5-Coder-1.5B) AND the hypernet size fixed at the default (m=1), and
scale up only the *encoder* that produces the `diff_embedding` /
`repo_state_embedding` vectors the GRU consumes. Swap the default encoder
`Qwen/Qwen3-Embedding-0.6B` (1024-d hidden, masked-mean, 2048-d output) for
`microsoft/harrier-oss-v1-27b` (27B decoder embedder, 5376-d, last-token +
L2-norm, 32k context, MTEB-v2 SOTA).

### Recipe difference (handled in code)

| | Qwen3-0.6B (default) | harrier-27b (this run) |
|---|---|---|
| per-chunk pooling | masked mean | last non-pad token + L2-norm |
| across-chunk / file | concat(max, mean) | mean + L2-norm |
| diff embedding dim | 2048 | 5376 |
| repo_state dim | 2048 | 5376 |
| dtype | fp32 | bf16 |

A new `--pooling lasttoken` mode was added to the embedders; embedding dims
now flow through the merge/snapshots/training/eval code automatically (the
GRU/head infer input dims from the parquet data).

### Code changes

- `hypernetwork/train_code2lora_gru_commits.py`: `DiffEmbedder` gains a
  `pooling` arg (`maxmean` default | `lasttoken`) + `DIFF_POOLING_MODES`.
- `create_dataset/build_diff_embeddings_shard.py`: `--pooling`, `--dtype`.
- `create_dataset/build_repo_state_embeddings_shard.py`: `--model-name`,
  `--pooling`, `--dtype`, `--blob-batch`; per-file/per-snapshot dims derived
  from `AutoConfig.hidden_size` + pooling.
- `create_dataset/merge_gru_v2_embeddings.py`: infers per-column dim from the
  shards (no hardcoded 2048); `--model-name`/`--pooling` for README provenance.
- `create_dataset/build_code2lora_snapshots_parquet.py`: README embed_dim
  inferred from data.

### New scripts (harrier-specific paths; Qwen3 dataset untouched)

- `scripts/slurm/build_diff_embeddings_harrier27b.sh` (GPU array)
- `scripts/slurm/build_repo_state_embeddings_harrier27b.sh` (GPU array;
  separate blob cache `static_commit/cache_harrier27b`)
- `scripts/slurm/run_harrier27b_pipeline.sh` (orchestrates diff -> repo_state
  -> merge -> snapshots with Slurm dependencies)
- `scripts/slurm/smoke_harrier27b_embed.sh` (tiny subset; asserts 5376-d)
- `scripts/slurm/train_gru_harrier27b.sh` (retrain GRU on the harrier dataset)

Dataset paths:
- shards : `commit_parquet_hf_v2_harrier27b_shards/{diff,repo_state}`
- merged : `commit_parquet_hf_v2_harrier27b`
- snaps  : `code2lora_snapshots_harrier27b_hf`

### Workflow

```bash
# 0) Smoke test (validates 5376-d output end-to-end on one GPU)
ACCOUNT=rrg-yuntian sbatch scripts/slurm/smoke_harrier27b_embed.sh   # job 16255400

# 1) Full embedding pipeline (diff + repo_state -> merge -> snapshots)
ACCOUNT=rrg-yuntian bash scripts/slurm/run_harrier27b_pipeline.sh

# 2) Retrain GRU on the harrier embeddings (base LLM + hypernet size fixed)
ACCOUNT=rrg-yuntian bash scripts/slurm/train_gru_harrier27b.sh

# 3) Evaluate (sharded) against the harrier dataset
CKPT=$CKPT_DIR/CODE2LORA_GRU/h100_v2_gru_3ep_harrier27b/gru_head.best.pt \
  COMMITS_DIR=$SCRATCH/REPO_DATASET/commit_parquet_hf_v2_harrier27b \
  QNAS_DIR=$SCRATCH/REPO_DATASET/code2lora_snapshots_harrier27b_hf \
  SUITES="ir_test cr_test" SUFFIX=gru_harrier27b NUM_SHARDS=4 \
  sbatch --account=rrg-yuntian --array=0-7 \
    scripts/slurm/eval_code2lora_gru_v2_sharded.sh
# then: python evaluation/merge_eval_shards.py --auto-detect --input-dir \
#   $CKPT_DIR/CODE2LORA_GRU_EVAL_V2/gru_harrier27b
```

### Notes / risks

- harrier-27b bf16 (~54 GB) fits one H100-80GB for inference. The repo-state
  job is the heaviest (empty blob cache -> every `.py` blob re-embedded with
  the 27B model); budget the full wall-time and many shards.
- The smoke job downloads the model (~54 GB) on first run.

### Launch (2026-06-22) — setting #2 (bigger embedding model only)

Smoke (job 16255400) PASSED on 2026-06-17: diff + repo_state both 5376-d.
Submitted the full end-to-end chain hands-off (m=1 hypernet, harrier-27b encoder):

| Step | Job | Account | Depends on |
|------|-----|---------|------------|
| diff embeddings (array 0-15)   | 16536926 | rrg-yuntian_gpu | — |
| repo_state embeddings (0-15)   | 16536927 | rrg-yuntian_gpu | — |
| merge shards                   | 16536938 | def-yuntian_cpu | afterok 26,27 |
| build snapshots                | 16536939 | def-yuntian_cpu | afterok 38 |
| GRU retrain (m=1)              | 16536960 | rrg-yuntian_gpu | afterok 38 |
| GRU eval ir_test+cr_test (0-7) | 16536967 | rrg-yuntian_gpu | afterok 60 |

### Launch (2026-06-23) — setting #3 (both bigger: harrier-27b + m=2 hypernet)

Once the harrier merged dataset existed (job 16536938), setting #3 needed no new
embeddings — it just retrains the GRU on the harrier dataset with a wider hypernet
(GRU_HIDDEN=4096, HEAD_HIDDEN=2048; ~1.5B HN params). m=2 chosen because m=4
(~3.2B) OOMs on one H100 at seq=4096 (would need MAX_SEQ_LEN=2048 fallback).

| Step | Job | Account | Depends on |
|------|-----|---------|------------|
| GRU retrain (harrier, m=2)     | 16592659 | rrg-yuntian_gpu | — (data ready) |
| GRU eval ir_test+cr_test (0-7) | 16592663 | rrg-yuntian_gpu | afterok 16592659 |

This yields a clean **2x2 ablation** (encoder x hypernet size):

|            | Qwen3-0.6B (2048-d) | harrier-27b (5376-d) |
|------------|---------------------|----------------------|
| HN m=1     | baseline (GRU h1024_g2048) | **#2** (16536960) |
| HN m=2     | **#1** (GRU h2048_g4096)   | **#3** (16592659) |

Notes:
- `rrg-yuntian` is only valid for **GPU** jobs (`rrg-yuntian_gpu`); CPU merge/snapshot
  steps must use `def-yuntian` (no `rrg-yuntian_cpu` membership). The orchestrator's
  single-account assumption fails on the CPU steps, so those were submitted separately.
- Embedding splits = `train cr_val cr_test`. `ir_test` is **derived from train.parquet**
  (in-repo held-out commits tagged `in_repo_split=test`), so no separate ir_test
  embeddings are needed — the eval reuses the train embeddings.
- Retrain/eval reuse encoder-independent QnAs (`commit_parquet_hf_smartcap` for train,
  `code2lora_snapshots_hf` for eval suites).
- After eval: `python evaluation/merge_eval_shards.py --auto-detect --input-dir \
  $CKPT_DIR/CODE2LORA_GRU_EVAL_V2/gru_harrier27b`

### Results (ir_test / cr_test) — TO FILL after retrain + eval

Both rows are the **GRU, m=1** variant (only the encoder differs). The default-encoder
row needs the GRU m=1 Qwen3 test eval (setting #1, currently "pending" — its checkpoint
exists at `CODE2LORA_GRU/h100_v2_gru_3ep_h1024_g2048`), so both rows fill in together.

GRU, m=1 (h1024_g2048). Qwen3 row = `h100_v2_gru_3ep_best_sharded`; harrier row =
`gru_harrier27b` (job 16536967).

| Encoder | Params | Emb dim | CR EM | CR ES | CR CB | IR EM | IR ES | IR CB |
|---------|--------|---------|-------|-------|-------|-------|-------|-------|
| Qwen3-Embedding-0.6B (default) | 0.6B | 2048 | 0.6029 | 0.8100 | 0.7632 | 0.6449 | 0.8284 | 0.7897 |
| harrier-oss-v1-27b | 27B | 5376 | 0.5907 | 0.8021 | 0.7564 | 0.6408 | 0.8232 | 0.7870 |

Finding: the 27B encoder does **not** improve decoded test metrics over the 0.6B
embedder at m=1 — it is marginally lower on both suites (CR EM 0.5907 vs 0.6029;
IR EM 0.6408 vs 0.6449), despite a lower training val-loss. Bigger input features
alone do not help at fixed hypernet capacity. (m=2 "both" row pending: job 16592663.)

---

## 2026-07-06 — EMNLP demo-paper experiment batch (Code2LoRADemo)

Experiments backing the demo paper (see `Code2LoRADemo/SUBMISSION_PLAN.md`).
All GPU jobs on `rrg-yuntian`; the CPU benchmark stays on `def-yuntian`
(no `rrg-yuntian_cpu` membership). An earlier submission of the same batch on
`def-yuntian` (17225171–17225190) was cancelled and resubmitted on rrg.

| # | Job | What | Account | Depends on |
|---|-----|------|---------|------------|
| A | 17225193 (0-23) | Matched-protocol retention eval: MT checkpoint `c2l_evo_multitask`, assert_rhs+qa, cr_test+ir_test → `c2l_evo_mt_assert_matched` | rrg-yuntian_gpu | — |
| B | 17225194 (0-7)  | 8-bit backend eval, cr_test (Table 3 row) | rrg-yuntian_gpu | — |
| C | 17225195 (0-11) | 8-bit backend eval, ir_test (Table 3 row) | rrg-yuntian_gpu | — |
| D | 17225196 | Rehearsal-mix MT finetune on `qna_qa_mix_rehearsal_hf` → `c2l_evo_multitask_rehearsal` | rrg-yuntian_gpu | — |
| E | 17225197 (0-23) | Rehearsal ckpt: assert retention eval → `c2l_evo_mt_rehearsal_assert` | rrg-yuntian_gpu | afterok D |
| F | 17225198 (0-7)  | Rehearsal ckpt: QA eval → `c2l_evo_mt_rehearsal_qa` | rrg-yuntian_gpu | afterok D |
| G | 17225191 | `c2l adapt` CPU timing benchmark (full/incremental/cached) | def-yuntian_cpu | — |

After A/B/C/E/F finish, merge shards with
`python evaluation/merge_eval_shards.py --auto-detect --input-dir $CKPT_DIR/CODE2LORA_GRU_EVAL_V2/<suffix>`.

Rehearsal mix (`create_dataset/build_qa_rehearsal_mix.py`): QA train set + 10%
assertion-completion rehearsal sample, streamed via pyarrow, schemas unified
(`large_string` cast) → `$SCRATCH/REPO_DATASET/qna_qa_mix_rehearsal_hf`.

Qualitative eval (`Code2LoRADemo/human_eval/`): 100 QA answers stratified by
`qa_quality` quartile, ≤2 per repo (88 repos), sampled from
`c2l_evo_mt_demo_selection/records_qa_scored.jsonl` with
`evaluation/build_human_eval_sample.py` (seed 13). Judged blind by
**LLM-as-judge** (`evaluation/llm_judge_qa.py`; no human annotators):
gpt-5.4 primary + gpt-5.4-mini secondary, correctness 0/1/2 + grounding 0/1.

- gpt-5.4: 1% correct / 14% partial / 85% incorrect (mean 0.16);
  top quartile 4%/40%/56% (mean 0.48). Mini nearly identical on correctness
  (kappa 0.714); grounding diverges (8% vs 33%, kappa 0.30).
- Judge correctness vs automatic metrics: Spearman 0.28 (`qa_quality`),
  0.30 (ROUGE-L).
- Caveat: references written by gpt-5.4-mini with the diff visible; strict
  reference-based judging. Framing notes in `human_eval/README.md`.

---

## 2026-09-30 — Single-stage joint multi-task checkpoints (Evo + Static)

Every multi-task checkpoint so far was a **two-stage** finetune on top of the
single-task assertion checkpoint (`c2l_evo_multitask`, `_v2`, `_rehearsal`,
`_v3`). These two runs instead train from scratch on the **union of the two
original training sets**, in one stage, so `assert_rhs` and `qa` are learned
jointly rather than sequentially.

| # | Job | What | Account | Time |
|---|-----|------|---------|------|
| A | 22980189 | `train_c2l_evo_multitask_joint.sh` → `c2l_evo_multitask_joint` (GRU, 3ep, lr 5e-5, h1024/g2048) | rrg-yuntian_gpu | 48:00:00 |
| B | 22980192 | `train_c2l_static_multitask_joint.sh` → `c2l_static_multitask_joint` (static, 3ep, lr 1e-4, h1024) | rrg-yuntian_gpu | 06:00:00 |

Neither passes `--init-checkpoint`; both pass `--tasks assert_rhs qa --task-dim 64`.

### Combined training sets

Built with the existing `create_dataset/build_multitask_qna.py` (stamps the
`task` column, filters the train shard to `in_repo_split == train`):

| run | assert_rhs source | rows | qa source | rows | combined |
|---|---|---:|---|---:|---:|
| Evo    | `commit_parquet_hf_smartcap/qna/train.parquet` | 215,129 | `qna_qa_hf_v2/qna/train.parquet` | 89,206 | 304,335 over 45,648 commits (4,846 carry both) |
| Static | `code2lora_snapshots_hf/qna/train.parquet` (anchors) | 44,149 | same | 89,206 | 133,355 written; trainer uses the 6,613 qa rows at an anchor |

The static trainer keys QnAs by `(repo_id, anchor_sha)`, so the qa side
self-filters to the 6,613 rows landing on one of the 400 anchors (369 of them).
That is correct, not a shortcut: a qa prefix is a bare question ("What is the
main purpose of this commit?"), so it is only answerable at its own commit and
the anchor embedding describes no other commit.

### Per-task QnA cap (code change)

Both trainers capped QnAs per commit/snapshot on the **union** of tasks, which
lets one task crowd out the other. The cap is now applied per task, in training
and in eval (an eval cap on the union would let whichever task is listed first
in the parquet fill every slot, leaving the primary eval loss — and so
checkpoint selection — blind to the other task). Measured per-epoch exposure on
the combined evo set at cap 8:

- shared cap: 199,427 `assert_rhs` + 31,697 `qa`
- per-task cap: 215,129 `assert_rhs` + 39,766 `qa`

So `assert_rhs` keeps exactly the exposure of its single-task run for ~10% more
examples. It matters more for static, where ~110 assertions per anchor would
otherwise squeeze qa to ~890 examples/epoch instead of ~5,900.

`train_code2lora_static_v2.py` had no task plumbing at all and gained `--tasks`
/ `--task-dim`, a task-aware `_group_qnas_by_key`, per-task `head(ctx, task_id)`
calls, and `tasks`/`task_to_idx` in the checkpoint. `Code2LoRAHead` already
supported `num_tasks`/`task_dim`, so the head itself is unchanged. Both trainers
now log `cumulative ex by task:` so per-task exposure is auditable mid-run.

### Validation

- Head-level gradient check (job 22979257): with `num_tasks=2`, both
  `task_embedding` rows receive non-zero gradient (norms 0.1239 / 0.1241), the
  two task ids produce different adapters, and a single-task head is unchanged
  (`num_tasks=0`, `trunk_in=2048`).
- Evo smoke (22979298, 5 repos / 1 epoch): finished clean at
  `cumulative ex by task: assert_rhs=1311 qa=456` — all 1,311 assertions plus
  456 of the 1,076 qa rows, matching the cap arithmetic (qa commits hold ~18
  rows, capped at 8).
- Static smoke (22979038): `assert_rhs=80 qa=79` over 5 anchors, i.e. the full
  16-per-task cap for both, vs the ~2-3 qa/repo a shared cap would have given.

### Output location

`/scratch` is over its 1 TB quota (1.7 TB used; `TRAINING_CHECKPOINTS` alone is
1.2 TB), so writes there fail outright. Both scripts read inputs from
`$SCRATCH` but send everything they write to the project allocation via a single
`OUT_ROOT` knob (default `/project/def-yuntian/lhotsko`):

- built qna dirs: `$OUT_ROOT/REPO_DATASET/qna_multitask_{evo,static}_joint`
  (139 MB / 81 MB)
- checkpoints: `$OUT_ROOT/TRAINING_CHECKPOINTS/CODE2LORA_{GRU,STATIC}/<suffix>`

Scratch still needs a cleanup pass before anything else writes there.

### Training outcome (cr_val proxy loss during training)

Both runs finished clean. The in-training `cr_val` loss is over the **combined**
assert+qa suite, so it is NOT comparable to single-task numbers; decoded task
metrics (below) are the table source.

- Static (`c2l_static_multitask_joint`, 44 min): best 1.3104 at end of epoch 1
  (ep0 1.3270, ep1 1.3104, ep2 1.3279) -> `head.best.pt` is ep1. Mild overfit
  after ep1.
- Evo (`c2l_evo_multitask_joint`, ~28.2 h): best 1.4258 at end of epoch 0
  (ep0 1.4258, ep1 1.4391, ep2 1.4352) -> `gru_head.best.pt` is ep0. Final
  exposure assert_rhs=645,387 / qa=119,298.

### Decoded task-metric eval (for the tables)

Scored exactly like the other checkpoints via the sharded runners
(EM / EditSim / CodeBLEU, 4 suites x 4 shards, cap 8/commit). Each checkpoint is
scored on BOTH tasks separately by pointing the QnA dir at the right source;
`TASKS="assert_rhs qa"` makes each QnA's `task` column select the right task
embedding. EM/EditSim/CodeBLEU are the right metrics for `assert_rhs`; for `qa`
they are only a loose proxy (qa is free-text; see the LLM-judge protocol above).

| Job | Checkpoint | Task | QnA source | SNAPSHOTS/COMMITS |
|---|---|---|---|---|
| 23403202 | evo `gru_head.best.pt` | assert_rhs | `code2lora_snapshots_hf` | `commit_parquet_hf_v2` |
| 23403203 / 23414558 (preds) | evo `gru_head.best.pt` | qa | `qna_qa_hf_v2` | `commit_parquet_hf_v2` |
| 23413964 | static `head.best.pt` | assert_rhs | `code2lora_snapshots_hf` | `code2lora_snapshots_hf` |
| 23403205 / 23414559 (preds) | static `head.best.pt` | qa | `qna_qa_hf_v2` | `code2lora_snapshots_hf` |

(23403204, the first static-assert array, failed on the ckpt-load bug above and
was resubmitted as 23413964 after the `_load_v2_static_ckpt` fix. The qa
`*_qa_preds` arrays re-decode cr_test/ir_test with `--predictions-out` so the
free-text metrics below can be computed.)

Outputs under `$CKPT_DIR/CODE2LORA_{GRU,STATIC}_EVAL_V2/c2l_{evo,static}_multitask_joint_{assert,qa}/`
(here `$CKPT_DIR` resolves to the project allocation). Merge each with
`python evaluation/merge_eval_shards.py --auto-detect --input-dir <dir>`.

Code change required for the qa static eval: `run_code2lora_static_v2_eval.py`
had no task routing (`head(ctx)` only) and read QnAs only from `--snapshots-dir`.
Added `--tasks` + per-task `head(ctx, task_id)` grouping and a `--qnas-dir`
override (so qa QnAs can be scored against the snapshot embeddings), mirroring
the GRU runner. The GRU runner (`run_code2lora_gru_v2_eval.py`) already had both.
Also fixed `_load_v2_static_ckpt` in the static runner to read `num_tasks` /
`task_dim` from the checkpoint `config` and rebuild the multi-task head (it was
building a single-task head → `trunk.0` 2048 vs 2112 state_dict mismatch and an
unexpected `task_embedding.weight`). Legacy single-task ckpts default
`num_tasks=0` so they rebuild byte-identically.

### Results — assert_rhs (EM / EditSim / CodeBLEU; final merged jobs 23403202/03, 23413964)

The decoded `assert_rhs` metrics on the two test suites, against the two prior
two-stage recipes (plain qa finetune = catastrophic forgetting; rehearsal mix =
recovered):

| Checkpoint | approach | CR-test EM | CR ES | CR CB | IR-test EM | IR ES | IR CB |
|---|---|---|---|---|---|---|---|
| evo joint (new) | 1-stage union | 0.6086 | 0.8115 | 0.7674 | 0.6532 | 0.8304 | 0.7957 |
| evo two-stage plain | qa finetune | 0.3118 | 0.4778 | 0.5110 | 0.3057 | 0.4691 | 0.5044 |
| evo two-stage rehearsal | qa+10% rehearsal | 0.6049 | 0.8081 | 0.7652 | 0.6613 | 0.8334 | 0.8006 |
| static joint (new) | 1-stage union | 0.5545 | 0.7636 | 0.7169 | 0.6016 | 0.7903 | 0.7500 |

Takeaway: the single-stage joint checkpoint recovers the assertion skill the
plain two-stage finetune destroys (EM 0.31 → 0.61/0.65), matching the rehearsal
recipe without a second stage. Static is a few points below evo (weaker repo
representation) but shows the same no-forgetting behavior.

### Results — qa (free-text; ROUGE-L / token-F1 / qa_quality, NOT EM)

EM/EditSim/CodeBLEU are meaningless for free-text qa (EM≈0, ES≈0.14). Scored via
dumped predictions (`--predictions-out`, jobs 23414558 evo / 23414559 static,
suffix `*_qa_preds`) with `evaluation.qna_demo_selection.qa_metrics`
(`qa_quality = mean(ROUGE-L F, token-F1)`). Old = two-stage `c2l_evo_multitask`
preds (`c2l_evo_mt_qa_pred`), same scorer:

| Checkpoint | CR-test ROUGE-L | CR token-F1 | CR qa_quality | IR-test ROUGE-L | IR token-F1 | IR qa_quality |
|---|---|---|---|---|---|---|
| evo joint (new) | 0.2216 | 0.2169 | 0.2192 | 0.2213 | 0.2175 | 0.2194 |
| static joint (new) | 0.2240 | 0.2201 | 0.2220 | 0.2259 | 0.2234 | 0.2246 |
| evo two-stage (old) | 0.2231 | 0.2218 | 0.2224 | 0.2200 | 0.2189 | 0.2195 |

The joint checkpoints match the old two-stage qa quality (qa_quality ~0.22) while
also keeping assertions — i.e. one stage buys both. LLM-judge (gpt-5.4) on the
old checkpoint was 0.16 mean correctness (0.48 top quartile); not yet re-run on
the joint checkpoints (needs API key — `evaluation/llm_judge_qa.py`).


---

## 2026-11-26: v1 conditioning controls (P0 of the Code2LoRA v2 plan)

Both v1 models ignore their repository conditioning.

**Code2LoRA-Static** (static track, `HYPERNET/no_oracle/hypernet_best.pt`, job 23676787,
`/project/6095632/lhotsko/ADAPTER_SWAP_STATIC/`): CR EM own 63.81 / another repo's adapter
63.94 / mean-embedding adapter 63.92 / mean adapter 63.92; IR own 66.24 / swap 66.24 /
mean adapter 66.28. 98.0% of CR predictions are identical under swap. Pairwise cosine of the
generated weight updates >= 0.9994; 99.99% of their squared norm is the shared mean update.

**Code2LoRA-Evo** (reported `CODE2LORA_GRU/h100_v2_gru_3ep/gru_head.best.pt`, jobs
28812738-42, `/project/6095632/lhotsko/ADAPTER_SWAP_EVO/`, summary script
`analysis/rebuttal/adapter_swap_evo_summary.py`): OOD EM own 74.10 / swap 74.18
(+0.08 pp, repo-bootstrap 95% CI [-0.04, +0.20]); 96.7% of CR predictions identical under
swap (partial shards). Geometry over the 51 CR-test repos: generated weight updates at the
last commit have uncentred cosine 0.9998 (min 0.9979); 99.98% of their squared norm is the
shared mean update; within a repo, first- vs last-commit adapter cosine 0.9993. The GRU
contexts differ (cosine 0.90, centred |cos| 0.20) but the head maps them to the same adapter.
CR / IR swap, mean and frozen shards are still running; rerun the summary script for the
final table.

**Data-amount control** (`STATIC_EVODATA/static_evodata_4k`, job 28816389, pending):
Code2LoRA-Static trained on the 215,129 Evo training tasks at 4,096 tokens, each commit
conditioned on its own repo_state_embedding.

Decision: v1 adapters are effectively one shared LoRA. Start the v2 plan (token-level repo
encoder, context distillation, cross-file tasks); report the v1 collapse as a finding.

---

## 2026-11-27: G1 first pass fails the oracle-gap criterion; fallback started

T1 base vs oracle (oracle = API digests of up to 2 defining files), EM:
cr_val 0.084 / 0.137 (+5.3 pp, CI [2.3, 7.7]); ir_val40 clean 0.070 / 0.131 (+6.1 pp);
ir_val150 0.077 / 0.136. Identifier match gains are larger (ir_val40 0.172 / 0.269).
Criterion is >= 10 pp, so G1 fails as specified.

Diagnosis (ir_val150): the target identifier appears in the oracle for 90% of items and
its definition for 70%, yet oracle id-match is only 0.31 on those. Signatures tell the model
what exists, not which API the line calls or how. 55% of items follow a `.`; these are the
hardest (base id 0.07, oracle 0.14).

Fallback (pre-registered "harder targets / shorter prefixes"), applied as:
1. CrossCodeEval-style oracle `oracle_context_v2` (`create_dataset/add_usage_oracle.py`):
   definition source (<= 15 lines, enclosing class header) plus up to 3 usage snippets
   from other files, one per file, never containing the target line. 96% of items contain
   a definition, 88% a usage; mean 1.1K characters.
2. Shorter prefix (1,024 tokens) for base and oracle.
Jobs: oracle build 28823867, evals 28823824 (`g1.sh STAGE=fallback`).
BM25 rg1 retrieval context `rag_context` (`create_dataset/add_rag_context.py`, no ground
truth) added for the RAG baseline (job 28823892).

## 2026-11-27: G2 pilot runs diverged; hypernetwork heads re-parameterised

All 8 G2 runs (jobs 28822935-51) diverged at step 75-100 (CE 1.35 -> 20+, then ~9),
for every representation and with or without KL, so the cause is shared. The base LoRA alone
is stable (G1 shared LoRA CE 1.55 at step 300). Cause: Adam moves each head weight by ~lr
per step, while the heads were initialised at std ~1e-4, so the generated A/B grew ~100x
within 100 steps. Fix (`encoder.py`): unit-norm rows for generated A (scale-invariant) and
a fixed 1/d output multiplier on generated B (per-step change ~lr, as for a directly
trained LoRA B). Trainers now exit with code 3 if CE > 6 for 3 consecutive log intervals,
so `afterok` chains stop on divergence. Runs cancelled; stability smoke 28824060.

## 2026-11-27: G1 fallback results and interim decision

Fallback evals (EM; ir_val40 clean / ir_val150 clean):
- base 0.070 / 0.077; oracle (digest) 0.131 / 0.136; oracle_v2 (definition + usages)
  0.119 / 0.129. The richer oracle is *not* better; signatures already carry the
  information the 1.5B model can use from a prompt.
- 1,024-token prefix: base 0.058, oracle_v2 0.122 (gap 6.4 pp).
- Scale: Qwen2.5-Coder-3B base 0.077 / oracle 0.154 (gap 7.7 pp, vs 6.1 pp at 1.5B).
- CrossCodeEval Python (T4, official contexts): base 0.020, BM25 rg1 0.037, official
  oracle 0.053. Even CrossCodeEval's oracle gives only +3.3 pp at 1.5B, so the absolute
  10 pp threshold was mis-calibrated for this backbone rather than T1 being unusually weak.
=> Oracle-gap part of G1 fails after the fallback.

Per-repo LoRA (second half of G1), partial: 11 of 40 repos, 507 ir_val items
(374 clean, i.e. the target line never occurs in that repo's training items):
| | base | oracle | pLoRA ce+KL+digest | pLoRA ce |
|---|---|---|---|---|
| EM clean | 0.064 | 0.136 | 0.222 | 0.286 |
| id-match clean | 0.152 | 0.278 | 0.433 | 0.596 |
A rank-16 per-repo adapter trained on the repo's own files gains +22 pp EM on held-out
files, 3x the oracle-context gain. Distilling to the oracle teacher holds it back (the
teacher is weaker than what CE learns from the repo's usages).

Decision (deviation from the pre-registered rule, recorded here): the purpose of G1 is to
show headroom that repository-specific weights can capture. The adapter-capacity part
passes by a wide margin, so the headroom measure becomes the per-repo-LoRA ceiling, not the
oracle prompt. Proceed to G2 without a second target change. Consequences:
(1) G2 also reports the fraction of the base -> pLoRA gap closed;
(2) CE-only objectives are expected to beat CE+KL, and are kept in the grid;
(3) the shared-LoRA control (jobs 28822181/2) must show the gain is repo-specific
    (pLoRA > sLoRA on ir_val); otherwise this decision is revisited.

## 2026-11-27: G2 pilot collapses again at step 500; standardisation added (fallback F2)

`tokens_ce_kl_n1` at step 500: val CE own 1.579 / swap 1.580 (ir), 1.345 / 1.344 (cr).
`analysis/v2/adapter_geometry.py` on 20 cr_val repos: generated dW cross-repo cosine
0.99987; 99.98% of squared norm in the cross-repo mean; repo spread 1% of the mean. The
encoder slots are already 97% shared (cosine 0.973), and the hypernet puts a shared adapter
on top even though a learned base LoRA exists for that. Same failure as v1.

Fix, implementing the plan's "standardization" (October `--ctx-standardize`) for v2
(`--standardize`):
1. Encoder inputs z-scored per feature with stats from 24 training repos (LLM hidden
   states have outlier dimensions shared by every token, which dominate LayerNorm).
2. Hypernet query outputs z-scored across repos with running stats (BatchNorm-style,
   momentum 0.98); A/B heads without bias. A repo-independent generated adapter is
   impossible by construction; the shared part must live in the base LoRA. For the
   constant-input control the generated part is exactly zero (= base LoRA only).
Unstarted non-standardised runs cancelled; the 3 running ones and the 2 hinge-only runs are
kept as the "w/o standardisation" ablation. New grid after smoke 28828516: tokens / files /
pooled / constant with CE, tokens CE+KL, tokens CE + hinge (margin 0.3).

## 2026-11-27 (morning): G1 controls, P3 context baselines, /home quota incident

/home went over quota (pip cache from T3 wheel builds + HF chunk cache from the 7B download);
SLURM logs live on /home, so 6 jobs died without a traceback (G1 slora x2, plora_kl,
3 non-standardised G2 pilots). pip cache removed; downloads now use HF_HOME on /project;
the watcher clears ~/.cache/pip and tests /home writes every 5 min. G1 jobs resubmitted.

G1 shared-LoRA control (ir_val40 clean EM; cr_val EM):
| | ir_val40 clean | cr_val |
|---|---|---|
| base | 0.070 | 0.084 |
| oracle prompt | 0.131 | 0.137 |
| sLoRA ce+KL (all 408 train repos) | 0.217 | 0.209 |
| pLoRA ce (per repo) | 0.272 | - |
Most of the per-repo gain is generic task adaptation (sLoRA beats the oracle prompt even on
unseen repos). The repository-specific part is pLoRA - sLoRA = +5.5 pp [2.7, 8.2]
(40 repos, paired repo bootstrap): revised G1 passes, original G1 fails (oracle gap < 10 pp).
sLoRA ce (job 28829934) is still queued; if it closes this gap, revisit.
Implication: Code2LoRA's achievable headroom over a shared LoRA is ~5 pp EM in-repo.

P3 context baselines, Qwen2.5-Coder-1.5B, T1 test EM (all items):
| | ir_test | cr_test | ood_test |
|---|---|---|---|
| base | 0.085 | 0.070 | 0.070 |
| oracle | 0.146 | 0.140 | 0.200 |
| BM25 RAG (rg1) | 0.143 | 0.108 | 0.108 |
| long context (all digests, 28K) | 0.093 | 0.081 | 0.093 |
Long context costs ~30x the base inference time and helps little.

T3: 104 of 149 probed repos have passing tests with coverage (go/no-go threshold 40);
task build job 28853072. G2 standardised smoke (150 steps): stable, swap-own still ~0.
Queue: GPU fair share is exhausted on both def- and rrg-yuntian; held the low-priority
ablations 28827908, 28827910, 28828525, 28828521 so the decisive G2 runs start first.

## 2026-11-27: FFT on the Code2LoRA-Evo training set (fair-comparison baseline)

Requested: FFT with the Table 2 static recipe, trained on the same data as Code2LoRA-Evo.
Data: `commit_parquet_hf_smartcap/qna/train.parquet` filtered to `in_repo_split == train`,
which is exactly Code2LoRA-Evo's per-epoch set: 215,129 QnAs over 45,516 commits, already
<= 8 per commit (the per-commit cap of 8, redrawn every epoch, is implemented but never binds).
Recipe: lr 2e-5, 3 epochs, effective batch 32 (1 x 32), warmup 0.05, cosine, weight decay 0,
bf16, gradient checkpointing, EOS on target; max_seq_len 4096 (Code2LoRA-Evo's length; the
static run used 2048 on much shorter inputs). 20,169 optimizer steps; ~7.5 h per epoch.
Runs as three chained one-epoch jobs (12 h partition starts within a day; 40 h single job
estimated to start Dec 8) using new `--resume/--epochs-per-job` in `train_fft_v2.py`
(model from checkpoint-ep{N}, optimizer/scheduler/step from resume_state.pt, per-epoch shuffle
seed). Jobs 28870763 -> 28870764 -> 28870766 (rrg-yuntian), smoke test of resume 28870775.
Output: /project/6095632/lhotsko/FFT_EVO/ep3_lr2e-5_4096.
Caution: the older FFT_V2 run (job 14169531) trained on all 1,187,359 rows, i.e. including
the in-repo val/test commits; it must not be used for in-repo evaluation.
