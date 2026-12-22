# Code2LoRA rebuttal, round 2: draft from current data (Nov 29)

Notes for us are in [brackets]; remove before sending. Every number below exists on disk
(paths at the end). Nothing here relies on runs still in the queue.

---

## Reviewer v1i3

### Training data behind the evolution-track table (Table 3)

We re-checked the training data of every row in Table 3. Code2LoRA-Evo is trained on the
215,129 commit-derived tasks of the in-repo training split; the Single LoRA, Text2LoRA and
Code2LoRA-Static rows were trained on the 44,149 snapshot tasks of the static track. To
separate the method from the data, we retrained Single LoRA on exactly Code2LoRA-Evo's
215,129 tasks for 3 epochs:

| EM (%) | CR | IR | OOD |
|---|---|---|---|
| Single LoRA, 44,149 snapshot tasks (reported) | 55.1 | 61.3 | 72.3 |
| Single LoRA, Code2LoRA-Evo's 215,129 tasks, 3 epochs | 57.5 | 71.0 | 68.1 |
| Code2LoRA-Evo | 60.3 | 64.5 | 74.1 |

With matched data, Code2LoRA-Evo remains ahead on cross-repo (+2.8 pp) and on the post-cutoff
OOD holdout (+6.0 pp), i.e. on repositories never seen in training, while the matched Single
LoRA is stronger on in-repo test (+6.5 pp), where it is trained on the same repositories'
earlier commits. We will add this row and state the training data of every row in the table.
FFT and Code2LoRA-Static trained on the same 215,129 tasks are running and will be added.

Correction: the reported Code2LoRA-Evo checkpoint is the best validation checkpoint after
160 of the 400 training repositories of the first epoch (training stopped there with an
out-of-memory error), not after 3 epochs as Appendix E states. We will correct this.
[Required correction. It also means Evo used less training than the matched baseline.]

### Swapping in another repository's adapter

[Supervisor's criterion "correct LoRA slightly better than wrong LoRA" is NOT met on any
split. The 5-random-donor run (job 29035677) is queued; report all 5 seeds whatever they show.
Two options below. Option A is accurate; option B is not and should not be used.]

Option A (recommended):

We evaluated every test repository with the adapter generated for a different repository
(a fixed partner per repo; the evolution variant uses the partner's state at the same relative
point of its history), with one adapter averaged over all repositories, and, for
Code2LoRA-Evo, with the adapter frozen at the first commit:

| EM (%) | Own | Other repo's | Mean adapter | Frozen at first commit |
|---|---|---|---|---|
| Static, CR | 63.81 | 63.94 | 63.92 | - |
| Static, IR | 66.24 | 66.24 | 66.28 | - |
| Evo, CR | 60.29 | 60.36 | 60.34 | 60.42 |
| Evo, IR | 64.49 | 64.54 | 64.55 | 64.68 |
| Evo, OOD | 74.10 | 74.18 | - | - |

The differences are within ±0.2 pp, and 96–98% of predictions are unchanged. The generated
weight updates share a dominant common component (pairwise cosine >= 0.998). We therefore
read Code2LoRA's gains as coming from a strong repository-level adaptation that is largely
shared across repositories, rather than from per-repository differences between adapters.
This is consistent with the benchmark itself: a LoRA trained separately on each repository
does not beat a single shared LoRA on the static track (65.1 vs. 67.4 EM after EOS
retraining), so assertion completion leaves little headroom for repository-specific
adapters. We will report this analysis, remove the claims that rely on adapter diversity
(the t-SNE "semantic manifold" and "not a collapsed mean" statements), and list
repository-specific conditioning on tasks with cross-file headroom as future work.

### FFT and FFT+RAG on the evolution track

FFT on Code2LoRA-Evo's 215,129 training tasks (3 epochs, the static FFT recipe) is ~23 GPU-hours
of training plus ~2–4 hours of evaluation per configuration; it is queued and will be added to
Table 3, with FFT+RAG using the same per-commit retrieval index as the RAG row.
[Do not quote numbers until the run finishes.]

### "Oracle" wording

The term "oracle" in the submitted version referred to the dependency-resolved context
(DRC). DRC is computed only from the repository's own code at the prefix's commit (import
analysis), never from the test target, so it is not a test-time oracle. The revision calls it
"Dependency-Resolved Context" throughout and no longer describes it as an oracle or an upper
bound. [Also remove the leftover `sec:benchmark:oracle` label in `experiments.tex`.]

### Locality of the task

See Appendix D.4 (locally solvable vs. repository-knowledge-required): 45.7% / 46.8% of CR / IR
test instances are solved by the backbone without any repository information; on the
remainder, context injection recovers about 10% and Code2LoRA-Static 38.1% / 41.5%.

---

## Reviewer yeRc

### OOD: another repository's adapter

As above (Evo, OOD row): 74.10 with the own adapter vs. 74.18 with another repository's;
same conclusion and same planned revision.

### Training-set size and context windows

Training data per row: see the first response to v1i3 (matched-data Single LoRA). On context
windows, the hypernetwork and the fine-tuned baselines see different inputs, so their
lengths are not directly comparable:

- The hypernetwork reads the whole repository, but only through precomputed per-file
  embeddings (Qwen3-Embedding-0.6B), pooled into one vector (Static) or one vector per commit
  diff (Evo). This is how repository knowledge enters; it uses no prompt tokens.
- The language model, for every method, sees only the test-file prefix. Static-track prefixes
  average 354 tokens, so the 2,048-token training limit of FFT / Single LoRA and the
  8,192-token limit of Code2LoRA-Static truncate almost nothing [verify: share of prefixes
  > 2,048 tokens not yet measured]; the evolution track uses
  4,096 tokens for Code2LoRA-Evo and the matched Single LoRA.
- Context-injection baselines add retrieved code to that prefix (RAG at most 1,536 tokens;
  long-context runs below up to 28,672).

[Text2LoRA was trained with a 1,024-token input limit; disclose it in Appendix E.]

### Long-context baseline

We filled the same backbone's context window with repository code ranked by the RAG
retriever, in the backbone's native repository layout: 16K tokens gives 47.4 / 48.5 EM
(CR / IR) and 32K gives 46.6 / 48.0, vs. 45.7 / 46.8 without context and 63.8 / 66.2 for
Code2LoRA-Static. More in-context repository code barely helps this backbone on this task.
[Existing runs, LONG_CONTEXT_STATIC. Strong evidence for the parametric argument.]

### Memorisation / benchmark bias

We use the same locally-solvable analysis as for v1i3 (Appendix D.4), together with the
answer-leakage, template-frequency and repository-similarity analyses of Appendix D.6.

### Truncated BPTT

Verified in the released code: the GRU state is detached every K=16 commits
(`bptt_window=16` in `train_code2lora_gru_v2.py`, `BPTT_WINDOW=16` in the training script),
as stated in Section 3 and Appendix E.

### Variability

All tables now report 95% bootstrap confidence intervals (5,000 resamples), and the headline
comparisons are tested with paired, repository-clustered bootstrap and McNemar tests
(Appendix D.3). Each configuration was trained once; we report this explicitly.
[Do not write "several rounds": every main result is a single training run.]

---

## Other baselines and scope (argument, no new experiments)

- **Cost.** Each additional trained baseline on the evolution track costs about one GPU-day
  of training plus evaluation over 101K test instances; we prioritised the data-matched
  baselines above, which address the fairness question directly.
- **Static-track standing.** [Decide. The printed Table 2 baselines (FFT 51.4, Single LoRA
  47.4, FFT+RAG 54.1) come from runs that never learned to stop generating. Retrained with EOS
  they are FFT 63.6 / 68.5, Single LoRA 64.6 / 67.4, FFT+RAG 66.7 / 70.2, vs. Code2LoRA-Static
  63.8 / 66.2. An accurate sentence:] "On the static track, Code2LoRA-Static is on par with
  full fine-tuning and a shared LoRA, without any per-repository training and with zero
  additional prompt tokens; its advantages are on the evolution track and on repositories
  created after the training cutoff."
- **Other languages and tasks.** Nothing in Code2LoRA is Python-specific: the repository
  encoder and the backbone are multilingual code models, and the hypernetwork only sees
  embeddings. Only benchmark construction (assertion extraction from Python test files) is
  language-specific. We state the evaluated scope (Python, assertion completion, one
  backbone) in the Limitations and do not claim results beyond it.
- **Hybrid / routing systems and stronger retrievers.** Out of scope for this revision;
  already acknowledged in Limitations ("Coverage of the baseline space").

---

## Sources

- Swap / mean / frozen: `/project/6095632/lhotsko/ADAPTER_SWAP_STATIC/`,
  `/project/6095632/lhotsko/ADAPTER_SWAP_EVO/` (`analysis/rebuttal/adapter_swap_evo_summary.py`;
  per-item counts `analysis/rebuttal/ood_swap_examples.py --suite cr_test|ir_test|ood_test`).
- Random donors (queued, job 29035677): `analysis/rebuttal/adapter_swap_random_summary.py`.
- Matched Single LoRA: `/project/6095632/lhotsko/BASELINES_V2/slora_irtrain_3ep/`.
- EOS-retrained static baselines: `/project/6095632/lhotsko/STATIC_EOS/results/`,
  `/project/6095632/lhotsko/FFT_RAG_FIM_BAN_MARKER/fft_eos/`.
- Long context: `/project/6095632/lhotsko/LONG_CONTEXT_STATIC/`.
- Evo checkpoint history: `slurm_logs/train_c2l_gru_v2_14168429.{out,err}`.
