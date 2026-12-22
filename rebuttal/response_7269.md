# General response to all reviewers

We thank all three reviewers for their careful and constructive reviews. Several comments
identify claims that the submission states more strongly than its experiments support. We
revise the paper accordingly.

**Revised claims.**
- **Role of the repository embedding (m9as, Rd4i).** The t-SNE analysis shows that the
  generated adapters differ across repositories, but not that those differences matter for
  accuracy. We therefore restate the contribution. Code2LoRA learns, from
  repository-conditioned training, an adaptation that transfers to unseen repositories without
  per-repository training.
- **Evolution-track gain (m9as, Rd4i).** Code2LoRA-Evo trains on 215,129 commit-derived tasks,
  while the snapshot-trained baselines see 44,149. Table 3 therefore compares complete systems
  and does not isolate the recurrent architecture from the training exposure. Until a matched
  comparison is in place, we present the evolution-track gain as a system-level result.
- **Scope (Sa3q).** The revised Conclusion and Limitations scope the claims to Python and to
  assertion completion. Other languages, tasks, encoders and backbones are listed as future
  work.

**Changes in the revision.**
- Conditioning controls (another repository's embedding and a constant embedding), with the
  outcome reported as a finding about hypernetwork-generated adapters.
- A data-matched baseline: Single LoRA trained on the same 215,129 tasks.
- FFT and FFT+RAG on the evolution track.
- All fine-tuned baselines rerun under one re-verified configuration with matched context
  limits, and every comparison with them reported from those runs. The different limits affect
  very few examples: only 1.39% of static-track training prefixes exceed the 2,048-token limit
  of FFT and Single LoRA.
- An exact description of the BPTT procedure used in the released trainer (Section 3.4 and
  Appendix E), and a corrected explanation of how Code2LoRA-Static is conditioned on the
  evolution track (Section 6.2 and Discussion Q2).
- The Appendix D.4 split renamed to "solved / not solved by the backbone without context",
  and per-family EM added.

**Why the work is worth publishing.**
- **RepoPeftBench.** It covers 604 whole repositories with full commit history, a static
  track, an evolution track, and a temporal OOD holdout of 92 repositories created after the
  training cutoff.
- **Context injection vs. parametric adaptation.** Calibrated retrieval and dependency
  resolution add only 1–3 pp over the backbone on the static track and 5–8 pp on the evolution
  track. Code2LoRA adds 18–20 pp and 29–35 pp respectively (Tables 1 and 3). On instances the
  backbone cannot solve, context injection recovers about 10%, against 38.1 / 41.5% for
  Code2LoRA-Static (Table 12).
- **Adaptation without per-repository training.** Code2LoRA produces an adapter for an unseen
  repository in one forward pass, with no per-repository training and no prompt tokens. On the
  post-cutoff repositories it reaches 74.1 EM, against 55.6 for retrieval and 56.7 for
  dependency-resolved context (Table 4).

We address each reviewer's points in detail in the individual responses.

---

# Response to Reviewer m9as

We thank the reviewer for the precise questions on training exposure, on the role of the
repository embedding, and on the evaluation metric. Each one identified a claim that the
submission states more strongly than its experiments support, and we revise the paper
accordingly.

**Training exposure on the evolution track (Tables 1 and 3).** We agree with the reviewer.
Code2LoRA-Evo trains on 215,129 commit-derived tasks, while the snapshot-trained baselines see
44,149. Table 3 therefore compares complete systems, each trained on the data its formulation
uses, and does not isolate the recurrent architecture from the training exposure. The
revision states this confound explicitly in Section 6.2 and adds a data-matched baseline:
Single LoRA trained on the same 215,129 tasks. Until then, we present the evolution-track gain
as a system-level result.

**Is the correct repository embedding necessary?** The reviewer is right that the submission
does not test this. The t-SNE analysis shows that the generated adapters differ across
repositories, but not that those differences matter for accuracy, so we no longer use it as
evidence. We therefore restate the contribution. Code2LoRA learns, from repository-conditioned
training, an adaptation that transfers to unseen repositories without per-repository training.
We do not claim that this adaptation is repository-specific. The revision adds the control the
reviewer asks for (conditioning on another repository's embedding, and on a constant
embedding) and reports its outcome as a finding about hypernetwork-generated adapters.

**FFT+RAG on the evolution track.** One FFT configuration on the 215,129 evolution tasks costs
about one GPU-day of training plus evaluation over 101K test instances, so we could not add it
within the response period. Table 3 indicates how much retrieval itself contributes on this
track: it adds 5–8 pp over the backbone (36.8 / 37.4 vs. 31.5 / 29.3 EM), against 29–35 pp for
Code2LoRA-Evo. The revision adds FFT and FFT+RAG on the evolution track. It also reruns all
fine-tuned baselines under one re-verified configuration with matched context limits, and
reports every comparison with them from those runs.

**Different assertion families.** In every family, the masked span is the expression the
developer wrote as the expected value or condition of the assertion: the right-hand side of
`assert x == y`, the expected argument of `assertEqual`, or the condition of `assertTrue`. The
task is to reproduce that span, so a textual comparison is the intended metric. EM uses the
same normalization for every family (Appendix D.2), and we complement it with Edit Similarity
and CodeBLEU. Family and target-type proportions differ by at most about 2 pp between training
and test splits (Appendix B), so the mix does not favor any split or method. Appendix D.4
(Table 14) reports EM per target type. The revision adds per-family EM.

**What the paper contributes on the revised claims.** We believe the work remains worth
publishing on the claims the evidence supports:
- **RepoPeftBench.** It covers 604 whole repositories with full commit history, a static
  track, an evolution track, and a temporal OOD holdout of 92 repositories created after the
  training cutoff.
- **Context injection vs. parametric adaptation.** Calibrated retrieval and dependency
  resolution add only 1–3 pp over the backbone on the static track and 5–8 pp on the
  evolution track. Code2LoRA adds 18–20 pp and 29–35 pp respectively (Tables 1 and 3). On
  instances the backbone cannot solve, context injection recovers about 10%, against
  38.1 / 41.5% for Code2LoRA-Static (Table 12).
- **Adaptation without per-repository training.** Code2LoRA produces an adapter for an unseen
  repository in one forward pass, with no per-repository training and no prompt tokens. On the
  post-cutoff repositories it reaches 74.1 EM, against 55.6 for retrieval and 56.7 for
  dependency-resolved context (Table 4).

We thank the reviewer again. The questions made the paper's claims more accurate.

---

# Response to Reviewer Rd4i

We thank the reviewer for the detailed review and especially for checking the released code.
Both implementation observations are correct, and we address them first.

**BPTT.** The reviewer is right. In the released trainer, which produced the reported results,
an optimizer step is taken after every commit that carries training tasks, and the GRU state
is detached there. The 16-step window only bounds runs of commits without training tasks. The
revision describes this exact procedure in Section 3.4 and Appendix E.

**Static on the evolution track.** The reviewer is right again: the evaluator regenerates
Code2LoRA-Static's adapter from each commit's own snapshot embedding, so Code2LoRA-Static is
not stale on the evolution track. The staleness explanation in Section 6.2 and Discussion Q2 is
wrong, and we remove it. The gap between Code2LoRA-Evo and Code2LoRA-Static (60.3 vs. 55.7 CR,
64.5 vs. 60.6 IR) therefore reflects Evo's training on commit-derived tasks together with its
recurrence. As the reviewer notes, the submission does not separate the two, and the revision
says so.

**Matched data.** We agree that a snapshot-trained model on the same commit-derived tasks is
the right comparison for isolating recurrence, and the revision adds it (Single LoRA on the
same 215,129 tasks). Until the matched
comparison is in place, the revision presents the evolution-track gain as a system-level
result and makes no claim about recurrence.

**Matched context limits.** The different limits affect very few examples. Static-track
training prefixes average 352 tokens (median 216). Only 1.39% exceed the 2,048-token limit of
FFT and Single LoRA, and 0.09% exceed Code2LoRA's 8,192. All methods truncate from the left, so
for that 1.4% only the earliest lines of the test file are lost, and the most distant context
at that. Even so, the revision reruns all fine-tuned baselines under one re-verified
configuration with matched context limits, and reports the comparisons with Code2LoRA-Static
from those runs.

**Repository dependence (Appendix D.4).** We agree with both points:
- "The pretrained model fails" does not prove the prefix is insufficient. The revision renames
  the split to "solved / not solved by the backbone without context" and drops the term
  "repository-knowledge-required". The split still separates the methods (Table 12). On
  instances the backbone does not solve, RAG and dependency-resolved context recover about 10%
  (10.1 / 9.7 and 9.6 / 9.5), while Code2LoRA-Static recovers 38.1 / 41.5.
- This shows that parametric adaptation helps where context injection does not. It does not
  show that the help comes from the correct repository, and we no longer claim it does. The
  revision adds the constant and shuffled conditioning controls the reviewer suggests and
  reports their outcome.

**Training-seed variation.** Each configuration was trained once, and the revision states
this. The paper tests the significance of the main comparisons (Appendix D.3). The claims we
keep rest on large differences, such as 14–16 pp between Code2LoRA-Static and every
context-injection method. Differences between Code2LoRA and the fine-tuned baselines need
seed variation before they can support a claim, so the revision does not make claims based on
them.

**What the paper contributes on the revised claims.** We believe the work remains worth
publishing on the claims the evidence supports:
- **RepoPeftBench.** It covers 604 whole repositories with full commit history, a static
  track, an evolution track, and a temporal OOD holdout of 92 repositories created after the
  training cutoff.
- **Context injection vs. parametric adaptation.** Calibrated retrieval and dependency
  resolution add only 1–3 pp over the backbone on the static track and 5–8 pp on the
  evolution track. Code2LoRA adds 18–20 pp and 29–35 pp respectively (Tables 1 and 3).
- **Adaptation without per-repository training.** Code2LoRA produces an adapter for an unseen
  repository in one forward pass, with no per-repository training and no prompt tokens. On the
  post-cutoff repositories it reaches 74.1 EM, against 55.6 for retrieval and 56.7 for
  dependency-resolved context (Table 4).

We thank the reviewer again. The careful check of the code improved the paper substantially.

---

# Response to Reviewer Sa3q

We thank the reviewer for the positive assessment of the approach and of the supporting
analyses, and for the clear discussion of generality.

**Revised claims.** Following the reviews, we narrow two claims:
- The submission does not test whether the gains depend on the correct repository's
  conditioning, so we no longer claim that the adapters encode repository-specific knowledge.
- Code2LoRA-Evo trains on more tasks (215,129 commit-derived vs. 44,149 snapshot tasks), so we
  no longer attribute the evolution-track gain to recurrence alone.

The revision adds the corresponding controls. It also reruns all fine-tuned baselines under
one re-verified configuration with matched context limits, and reports every comparison with
them from those runs.

**Programming languages.** We agree that only Python is evaluated, and the revised Conclusion
and Limitations scope every claim to it. Nothing in Code2LoRA itself is Python-specific: the
repository encoder (Qwen3-Embedding) and the backbone (Qwen2.5-Coder) are multilingual code
models, and the hypernetwork only sees embeddings. Only the benchmark construction, which
extracts assertions from Python test files, is language-specific. Porting it to typed
languages with xUnit-style assertions (e.g., Java/JUnit) is direct, and we release the
pipeline to make this possible.

**Selection bias.** The temporal OOD holdout addresses this concern directly:
- Its 92 repositories pass the same quality filters but are not subject to the ≥300-star
  requirement (Appendix B).
- All of them were created after the training cutoff, so they differ from the training
  population in popularity, age and maturity.
- Code2LoRA-Evo reaches 74.1 EM there (Table 4), far above retrieval (55.6) and
  dependency-resolved context (56.7).
- Across repository sizes up to about 3M tokens, accuracy does not decrease (Appendix D.5).

Appendix B reports the size and composition statistics. We agree that industrial codebases are
a different population and list them as future work.

**Encoder and backbone families.** We hold the encoder and backbone fixed so that every method
is compared on the same model and only the way repository knowledge is injected varies. The
central comparison, parametric adaptation versus context injection, is made within that fixed
setting. Code2LoRA only assumes an embedding of the repository and a backbone with
LoRA-adaptable projections, so the formulation applies to other families. Evaluating several
encoders and backbones of different sizes is the most important extension, and we state it as
such.

**Task coverage.** Assertion completion was chosen because it isolates whether a model uses
repository information:
- Targets are short and exactly checkable.
- They frequently name repository-defined values, attributes and functions.
- Each instance comes with a natural cross-repository and temporal split.

The same mechanism applies without change to other completion-style tasks, since only the
training targets differ. We scope the claims to assertion completion, and we name
repository-level code completion and test generation as the next tasks.

**What the paper contributes on the revised claims.** Within this scope, the paper offers:
- **RepoPeftBench.** It covers 604 whole repositories with full commit history, a static
  track, an evolution track and a temporal OOD holdout.
- **Context injection vs. parametric adaptation.** Context injection adds only 1–3 pp over the
  backbone on the static track, against 18–20 pp for Code2LoRA.
- **Adaptation without per-repository training.** Code2LoRA generates an adapter for an unseen
  repository in one forward pass, with no per-repository training and no prompt tokens.

We thank the reviewer again for the encouraging and constructive review.
