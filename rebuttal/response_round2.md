# Response to Reviewer v1i3

We thank the reviewer for the careful review and for the questions on training data, the
role of repository conditioning, and the locality of the task. Answering them led us to
re-run several controls, and some of the results change our conclusions. We report all of
them below, including those unfavorable to our method, and describe how the paper's claims
will change. All CIs are 95% (5,000 bootstrap resamples); "repo-clustered" CIs resample whole
repositories.

**Training data behind the evolution-track results (Table 3).** Code2LoRA-Evo trains on the
215,129 commit-derived tasks of the in-repo training split. The submitted Single LoRA,
Text2LoRA and Code2LoRA-Static rows used the 44,149 static snapshot tasks. To separate method
from data, we retrained Single LoRA on exactly Code2LoRA-Evo's 215,129 tasks for 3 epochs:

| EM (%) | CR | IR | OOD |
|---|---|---|---|
| Single LoRA, 44,149 snapshot tasks (submitted) | 55.1 | 61.3 | 72.3 |
| Single LoRA, Code2LoRA-Evo's 215,129 tasks, 3 epochs | 57.5 | 71.0 | 68.1 |
| Code2LoRA-Evo | 60.3 | 64.5 | 74.1 |
| Code2LoRA-Evo − matched Single LoRA (repo-clustered CI) | +2.8 [+1.8, +4.0] | −6.5 [−7.5, −5.5] | +6.0 [+5.2, +7.0] |

With identical training data, Code2LoRA-Evo is significantly better on repositories unseen in
training (CR) and on repositories created after the training cutoff (OOD). The matched Single
LoRA is better on in-repo test, where it is trained on earlier commits of the same
repositories. We will add this row and state the training data of every row in the table.

We also found that the reported Code2LoRA-Evo checkpoint is the best validation checkpoint
after 160 of the 400 training repositories of the first epoch, not after 3 epochs as stated.
We will correct this. In the matched comparison above, Code2LoRA-Evo therefore had less
training than the baseline.

**Using the adapter of a different repository.** We evaluated each test repository with the
adapter generated for a different repository, with one adapter averaged over all
repositories, and, for Code2LoRA-Evo, with the adapter frozen at the repository's first
commit:

| EM (%) | Own | Other repo's | Mean adapter | Frozen at first commit |
|---|---|---|---|---|
| Static, CR | 63.81 | 63.94 | 63.92 | – |
| Static, IR | 66.24 | 66.24 | 66.28 | – |
| Evo, CR | 60.29 | 60.36 | 60.34 | 60.42 |
| Evo, IR | 64.49 | 64.54 | 64.55 | 64.68 |
| Evo, OOD | 74.10 | 74.18 | – | – |

All differences are within 0.2 pp, and 96–98% of predictions are unchanged. The generated
weight updates of different repositories are nearly collinear (pairwise cosine ≥ 0.998).
Code2LoRA's gains over the pretrained backbone are therefore not explained by differences
between per-repository adapters. Repository-conditioned training produces a strong adaptation
that is largely shared across repositories. This matches a property of the task: even a LoRA
trained separately on each repository does not beat a single shared LoRA on the static track
(65.1 vs. 67.4 EM). Assertion completion thus leaves little room for repository-specific
adapters. We will report this analysis in the paper and remove the claims that relied on
adapter diversity (the t-SNE "semantic manifold" and "not a collapsed mean" statements).
Repository-specific conditioning on tasks that need cross-file knowledge is future work.

**FFT and FFT+RAG on the evolution track.** Training FFT on Code2LoRA-Evo's 215,129 tasks with
the static-track FFT recipe takes about one GPU-day, plus 2–4 hours of evaluation per
configuration. We prioritized the data-matched Single LoRA above, which answers the same
fairness question at lower cost. FFT and FFT+RAG, with the same per-commit retrieval index as
the RAG row, will be added to the evolution and OOD tables in the next version.

**"Oracle".** The submitted version used "oracle" for the dependency-resolved context (DRC).
DRC is built only from the repository's own code at the prefix's commit, by import analysis,
and never sees the target. It is not a test-time oracle. The revision calls it
"Dependency-Resolved Context" throughout and no longer describes it as an oracle or an upper
bound.

**Locality of the task and instances that need repository knowledge.** Appendix D.4 splits
test instances by whether the no-context backbone solves them. 45.7% / 46.8% of CR / IR
instances are locally solvable. On the remaining instances, calibrated RAG recovers
10.1% / 9.7% and DRC 9.6% / 9.5%, against 38.1% / 41.5% for Code2LoRA-Static. The revision adds
the retrained fine-tuned baselines to this table. The exact-match rule is stated verbatim in
Appendix D.2.

**Statistical support and the static-track claims.** The submitted FFT, Single LoRA and
per-repo LoRA baselines were trained without an end-of-sequence token, so their outputs ran
past the target. Retrained correctly, they are much stronger. Paired tests of
Code2LoRA-Static minus each baseline, with repo-clustered CIs:

| | CR EM | Δ CR | IR EM | Δ IR |
|---|---|---|---|---|
| FFT | 63.6 | +0.2 [−0.6, +1.0] | 68.5 | −2.2 [−3.1, −1.4] |
| Single LoRA | 64.6 | −0.7 [−1.4, −0.1] | 67.4 | −1.1 [−1.9, −0.4] |
| FFT + RAG | 66.7 | −2.8 [−4.0, −1.7] | 70.2 | −4.0 [−5.0, −3.0] |
| Code2LoRA-Static | 63.8 | | 66.2 | |

On the static track, Code2LoRA-Static is on par with full fine-tuning and a shared LoRA, and
below fine-tuning combined with retrieval. It still beats every context-injection baseline by
14–16 pp, and it needs no per-repository training and no extra prompt tokens. We revise the
abstract, Section 6.1 and the conclusion accordingly. The accuracy advantage of the method is
on the evolution track and the OOD holdout. Against the matched-data baseline it is
+2.8 pp CR and +6.0 pp OOD (above). Against the submitted Single LoRA it is +5.2 / +3.2 /
+1.8 pp on CR / IR / OOD, with all repo-clustered CIs above zero (Appendix D.3).

**Other corrections.**
- The submitted Text2LoRA evolution and OOD rows were evaluated without the target marker the
  model was trained with. Evaluated correctly, they are 53.1 / 56.7 / 70.1, up from
  41.7 / 43.5 / 60.4. Code2LoRA-Evo remains ahead by +7.2 / +7.8 / +4.0 pp, with
  repo-clustered CIs above zero.
- The static-track Text2LoRA row came from a reconstruction-trained checkpoint. The revision
  uses the SFT-trained one or removes the row.
- All static-track fine-tuned rows, including per-repo LoRA (65.1 IR) and FFT + RAG, and the
  analyses that depend on them (strict EM, D.4–D.6) are recomputed with the retrained models.

We are grateful to the reviewer. These questions led us to controls that make the paper's
claims more accurate.

---

# Response to Reviewer yeRc

We thank the reviewer for the thorough review and the detailed post-discussion summary. Below
we answer each concern with the results we have. Some of them change our conclusions, and we
report those too, including the ones unfavorable to our method. All CIs are 95% (5,000
bootstrap resamples); "repo-clustered" CIs resample whole repositories.

**Inference cost.** "Zero overhead" refers to prompt tokens at query time, not to end-to-end
computation. A merged adapter is latency-identical to the backbone (197.1 vs. 198.3 ms at 64
output tokens). Adapter generation is a one-time cost per repository state: under 10 ms for
the hypernetwork forward pass, plus 34–257 s for a cold repository encoding and 21–247 s per
incremental update on the repositories we measured. Storage is 0.7 GB (Static) / 1.4 GB (Evo)
shared across all repositories, plus about 8 KB of state per repository.

**Long-context and stronger context baselines.** We filled the same backbone's context window
with repository code ranked by the RAG retriever, in the backbone's native repository layout:

| EM (%) | CR | IR |
|---|---|---|
| Pretrained, no context | 45.7 | 46.8 |
| RAG, k=3 (1.5K tokens) | 47.6 | 48.0 |
| Long context, 16K tokens | 47.4 | 48.5 |
| Long context, 32K tokens | 46.6 | 48.0 |
| Code2LoRA-Static | 63.8 | 66.2 |

Going from 1.5K to 32K tokens of repository code adds at most 0.5 pp for this backbone.
Hybrid retrieval and routing systems remain outside the scope of this work, as the
Limitations section states. Additional baselines of this kind are costly to train and
evaluate at the scale of our benchmark (101K evolution-track test instances), so we
prioritized the matched-budget comparisons below.

**Fair comparison under matched budgets.** The submitted evolution-track baselines were
trained on the 44,149 static snapshot tasks, while Code2LoRA-Evo trains on 215,129
commit-derived tasks. We retrained Single LoRA on exactly Code2LoRA-Evo's data for 3 epochs:

| EM (%) | CR | IR | OOD |
|---|---|---|---|
| Single LoRA, 44,149 snapshot tasks (submitted) | 55.1 | 61.3 | 72.3 |
| Single LoRA, Code2LoRA-Evo's 215,129 tasks, 3 epochs | 57.5 | 71.0 | 68.1 |
| Code2LoRA-Evo | 60.3 | 64.5 | 74.1 |
| Code2LoRA-Evo − matched Single LoRA (repo-clustered CI) | +2.8 [+1.8, +4.0] | −6.5 [−7.5, −5.5] | +6.0 [+5.2, +7.0] |

With identical data, Code2LoRA-Evo remains significantly better on unseen and post-cutoff
repositories. The matched Single LoRA is better in-repo, where it has trained on earlier
commits of the same repositories. FFT trained on the same data will be added in the next
version. We also correct one training detail. The reported Code2LoRA-Evo checkpoint comes from
160 of the 400 training repositories of the first epoch, not from 3 epochs, so in this
comparison it had less training than the baseline.

On the static track, the fine-tuned baselines were also retrained, because the submitted
versions lacked an end-of-sequence token. With the fix, Code2LoRA-Static (63.8 / 66.2 CR / IR)
is on par with FFT (63.6 / 68.5) and Single LoRA (64.6 / 67.4), and below FFT + RAG
(66.7 / 70.2). We revise the static-track claims to parity with fine-tuning, without
per-repository training and without extra prompt tokens. We keep per-repo LoRA as an in-repo
reference (65.1 IR after retraining) and do not use it as an upper bound.

**Training-set size and context windows.** The hypernetwork and the fine-tuned baselines read
different inputs, so their context windows are not directly comparable. The hypernetwork
reads the whole repository through precomputed per-file embeddings, pooled into one vector
(Static) or one vector per commit (Evo), and this uses no prompt tokens. For every method, the
language model sees only the test-file prefix. On the static track this prefix averages 354
tokens, under training limits of 2,048 tokens for FFT / Single LoRA and 8,192 for
Code2LoRA-Static; the evolution track uses 4,096 tokens. Context-injection baselines add
retrieved code to that prefix. The revised Appendix E lists all limits and the training data
of every method.

**Scalability of the repository representation.** Appendix D.5 bins test instances by
repository size, up to about 3.0M tokens. We see no degradation in that range, but we do not
claim the pooled representation preserves fine-grained structure at larger scales. We name
hierarchical and graph encoders as future work.

**Memorisation and genuine adaptation.** We evaluated every test repository with the adapter
generated for a different repository, and with the adapter frozen at the first commit:

| EM (%) | Own | Other repo's | Mean adapter | Frozen at first commit |
|---|---|---|---|---|
| Static, CR | 63.81 | 63.94 | 63.92 | – |
| Static, IR | 66.24 | 66.24 | 66.28 | – |
| Evo, CR | 60.29 | 60.36 | 60.34 | 60.42 |
| Evo, IR | 64.49 | 64.54 | 64.55 | 64.68 |
| Evo, OOD | 74.10 | 74.18 | – | – |

Accuracy is unchanged within 0.2 pp, including on the post-cutoff OOD repositories, and
96–98% of predictions are identical. The generated adapters share a dominant common component
(pairwise cosine ≥ 0.998). This has two implications. First, the gains are not explained by
per-repository memorisation in the adapters: a repository's own adapter carries no advantage
over another repository's. Second, the gains come from a strong repository-conditioned
adaptation that is largely shared across repositories, rather than from repository-specific
adapters. This is consistent with the task: a LoRA trained separately on each repository does
not beat a single shared LoRA (65.1 vs. 67.4). We will report this analysis, remove the claims
that relied on adapter diversity, and state repository-specific conditioning as future work.
Together with the answer-leakage, template-frequency and repository-similarity analyses of
Appendix D.6, this bounds the memorisation explanation. We did not run adversarial
evaluations.

**Benchmark bias toward parametric methods.** We apply the same locally-solvable analysis
used for Reviewer v1i3 (Appendix D.4). 45.7% / 46.8% of CR / IR instances are solved by the
backbone without any repository information. On the remaining instances, retrieval recovers
about 10%, against 38.1% / 41.5% for Code2LoRA-Static. Retrieval baselines index the same
non-test code that Code2LoRA encodes, and the long-context results above show that more
retrieved code does not close this gap for the backbone.

**Truncated backpropagation through time.** We verified this in the released code: the GRU
state is detached every K=16 commits, as stated in Section 3 and Appendix E.

**Variability.** Each configuration was trained once. All tables report 95% bootstrap CIs,
and the headline comparisons use paired, repository-clustered bootstrap and McNemar tests
(Appendix D.3).

**Scope and real-world applicability.** Nothing in Code2LoRA is specific to Python: the
repository encoder and the backbone are multilingual code models, and the hypernetwork only
sees embeddings. Only benchmark construction (assertion extraction from Python test files) is
language-specific. Extending to further languages, execution-based tasks and developer-facing
studies is costly, and we leave it to future work. The Limitations and Conclusion state the
evaluated scope (Python, assertion completion, one backbone) and do not claim results beyond
it.

**Other corrections.** The Text2LoRA evolution and OOD rows were evaluated without the target
marker the model was trained with. Evaluated correctly, they are 53.1 / 56.7 / 70.1, up from
41.7 / 43.5 / 60.4, and Code2LoRA-Evo remains ahead by +7.2 / +7.8 / +4.0 pp. All static-track
fine-tuned rows and their dependent analyses are recomputed with the retrained models.

We are grateful to the reviewer. These questions led us to controls that make the paper's
claims more accurate.
