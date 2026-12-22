# Response to Reviewer v1i3

We thank the reviewer for the careful reading and for pushing us on the fairness of the
context baselines, the locality of the task, and the strength of our claims. We answer each
point below and say where the revision changes the paper.

**Context baselines.** The original failure of RAG was a formatting artifact. When retrieved
code precedes the prefix, Qwen2.5-Coder can switch to its fill-in-the-middle mode and emit
control tokens instead of completing the assertion. After calibration (un-truncated prefix,
sentinels banned at decoding, and the stronger of plain and native repository layout per
method), every context baseline improves over the pretrained model on every track (Appendix
D.1). The comparison against context injection is therefore fair. Against these calibrated
baselines, Code2LoRA-Static leads by 14.7 / 16.2 pp on the static track and Code2LoRA-Evo by
23–27 pp on the evolution track. A larger retrieval budget does not change this (Appendix
C.1). Neither does filling the backbone's full 32K window with retrieved repository code,
which stays within about one point of k=3 retrieval.

**Is the task too local?** Appendix D.4 answers this directly. About 46% of test instances are
solved by the backbone without any repository information; these are the "local" cases. On
the other 54%, the calibrated context baselines recover only about 10% of instances, while
Code2LoRA-Static recovers 38.1% (CR) and 41.5% (IR). So the benchmark is not dominated by
local cases, and the instances that need repository knowledge are exactly where parametric
adaptation differs from context injection. Targets are short because the task is
assertion right-hand-side completion. The target-length breakdown in Appendix D.4 shows
that Code2LoRA's lead over the context baselines holds on longer targets too.

**Exact-match rule.** Appendix D.2 states the rule verbatim: strip control sentinels and
trailing comments, keep the leading segment of the generation, normalize whitespace and
delimiters identically on both sides, and require exact equality. There is no fuzzy matching.
Code2LoRA-Static's EM is the same under strict string equality.

**"Oracle".** The submitted version used "oracle" for the dependency-resolved context (DRC).
DRC is built only from the repository's own code at the prefix's commit, by import analysis,
and never sees the target. It is not a test-time oracle. The revision calls it
"Dependency-Resolved Context" throughout and no longer describes it as an oracle or an upper
bound.

**Training data of the evolution-track rows.** We agree this must be stated. Code2LoRA-Evo
trains on the 215,129 commit-derived tasks of the in-repo training split. The other trained
rows used the 44,149 static snapshot tasks. The revision states the training data of every
row. We checked that the advantage is not an artifact of data volume: a single LoRA trained
on exactly Code2LoRA-Evo's data still trails it on unseen repositories and on the post-cutoff
OOD repositories, while doing better in-repo, where it trains on earlier commits of the same
repositories. We will add this row and an FFT row trained on the same data. We also correct
one detail in Appendix E: the reported Code2LoRA-Evo checkpoint is the best validation
checkpoint from its first training epoch, not from 3 epochs.

**Statistical support and the strength of the claims.** For the comparisons against context
injection and on the evolution track, Appendix D.3 gives paired per-instance tests,
repository-clustered bootstrap intervals and McNemar tests, and all are significant. We have
also narrowed the claims. The conclusion no longer says repository knowledge is "best
injected parametrically" in general. It now says that, within one task, one language and one
backbone, parametric adaptation outperforms the evaluated context-injection methods. On the
static track, we found that our fine-tuned baselines had been trained without an
end-of-sequence token. Retrained correctly, they come close to Code2LoRA-Static. The revision
reports the corrected numbers. For the static setting, it frames Code2LoRA's contribution as
matching fine-tuning while needing no training for a new repository and no extra prompt tokens,
and it puts the accuracy claims on the evolution track and the OOD holdout.

We are grateful for these comments. They made the paper's claims more precise.

---

# Response to Reviewer yeRc

We thank the reviewer for the thorough review and the detailed post-discussion summary. We
address each concern below and say what the revision changes.

**"Zero inference cost".** The claim concerns prompt tokens at query time, not end-to-end
computation, and Appendix G.8 now says so explicitly. Once merged, the adapter adds no
latency: generation with the adapter is as fast as the bare backbone. Context-injection
baselines must process thousands of extra input tokens on every query. Adapter generation is
real work, but it is paid once per repository state, not per query. The hypernetwork forward
pass takes milliseconds. The repository encoding is offline, parse-bound work, done at commit
time for Code2LoRA-Evo, and it also runs on CPU. The efficiency table reports these costs
separately.

**Strength and fairness of the baselines.** Retrieval was calibrated to the backbone, and
larger budgets (k up to 10) were tested in Appendix C.1. They change EM by about one point.
Beyond that, we filled the backbone's full 32K context window with retrieved repository code.
This still stays within about a point of k=3 retrieval and far below Code2LoRA. For a model of
this size, more repository text in the prompt does not substitute for adaptation. We keep the
backbone fixed across all methods, because the question is how to inject repository
knowledge, not which LLM is strongest. Long-context frontier models and hybrid
routing/caching systems are a different comparison, and the Limitations section says so.
Training budgets are now stated for every row. A single LoRA trained on exactly
Code2LoRA-Evo's training data still trails Code2LoRA-Evo on unseen and post-cutoff
repositories. Per-repo LoRA requires per-repository training data, which exists only in-repo.
We present it as an in-repo reference, not as an upper bound.

**Context windows.** The hypernetwork and the fine-tuned baselines read different inputs, so
their context windows are not directly comparable. The hypernetwork reads the whole
repository, but only through precomputed per-file embeddings, which it compresses into one
vector (Static) or one vector per commit (Evo). This is how repository knowledge enters, and it
uses no prompt tokens. For every method, the language model itself sees only the test-file
prefix, which is short on the static track (a few hundred tokens on average) and well within
all methods' training limits. Context-injection baselines add retrieved code to that same
prefix. Appendix E lists all limits.

**Scalability of the repository representation.** Appendix D.5 bins test instances by
repository size, up to about 3M tokens. Code2LoRA's accuracy does not decrease with size:
per-repository EM against log size is flat to slightly positive. We do not claim that the pooled
representation preserves fine-grained structure beyond the tested range, and we name
hierarchical and graph encoders as future work.

**Memorisation and genuine generalisation.** We use the same analysis as in our answer to
Reviewer v1i3 (Appendix D.4). On instances the backbone cannot solve from the prefix,
retrieval recovers about 10% and Code2LoRA about 40%. The evaluation spans three levels of
exposure: in-repo, cross-repo (52 repositories never seen in training), and OOD (repositories
created after the training cutoff). Appendix D.6 adds three further probes:
- Answers. Half of the cross-repo answers never occur among training targets, and Code2LoRA
  scores 50.5% EM on exactly those. Among its correct predictions, the share of answers seen in
  training is lower than for the never-trained pretrained model.
- Templates. Code2LoRA improves over the backbone even on assertion templates that never occur
  in training.
- Repository similarity. On the OOD holdout, Code2LoRA-Evo's gain over the single LoRA is
  largest on the third of repositories least similar to any training repository.

We have also revisited what the adapters encode. Our analysis indicates that the adaptation
the hypernetwork learns is largely shared across repositories, rather than distinct per
repository. We will therefore remove the claims based on adapter diversity (the t-SNE
"semantic manifold" discussion). This also speaks against per-repository memorisation as the
source of the gains. We did not run adversarial evaluations.

**Benchmark bias toward parametric methods.** Retrieval baselines index the same non-test code
that Code2LoRA encodes, so neither side has privileged access. The locally-solvable split
(Appendix D.4) shows that the context baselines are near-perfect on instances solvable from
the prefix. The gap appears only on instances that need repository knowledge, where retrieved
snippets rarely contain what the assertion needs. The long-context result above shows this is
not a matter of retrieval budget. We state the scope (one task, one language, one backbone)
in the Limitations and Conclusion.

**Truncated backpropagation.** We verified the released code against the paper: the GRU state
is detached every K=16 commits, as stated in Section 3 and Appendix E.

**Variability.** All tables report 95% bootstrap confidence intervals, and the headline
comparisons use paired, repository-clustered tests (Appendix D.3). Each configuration was
trained once, and the revision states this.

**Real-world applicability and other languages.** Nothing in Code2LoRA is specific to Python.
The repository encoder and the backbone are multilingual code models, and the hypernetwork
only sees embeddings. Only the benchmark construction (assertion extraction from Python test
files) is language-specific, so the pipeline transfers to other languages by rebuilding the
benchmark. For deployment, the shared hypernetwork serves any number of repositories from a
few kilobytes of state each, and it can produce an adapter for a repository it has never
seen. Per-repository fine-tuning cannot do either. Developer-facing and execution-based
studies are future work, and the Limitations state this.

We are grateful for these comments. They made the paper's claims more precise.
