# **Response Letter to Reviewers: Code2LoRA (Submission 9808)**

We thank the reviewers and the action editor for their careful and constructive feedback. Below we summarize, for each reviewer concern, what we changed in the revised manuscript and where it appears. Where a concern is only partially addressed, or not addressed in this revision, we say so explicitly. All numbers below are those reported in the revised manuscript; they supersede the corresponding numbers in the submitted version.

## **Summary of changes in this revision**

1. Recalibrated the context-injection baselines (RAG, DRC) to the backbone, which fixes a decoding/prompt-format artifact. Every calibrated context baseline now improves over the pretrained model on every track, and all main-table rows use the calibrated configuration (Appendix D.1).
2. Added statistical significance tests for the headline comparisons on the static track, the evolution track, and the OOD holdout: paired bootstrap, repository-clustered bootstrap, and McNemar with continuity correction (Appendix D.3).
3. Stated the exact-match rule verbatim and added a strict-EM comparison (Appendix D.2).
4. Added a split into locally-solvable vs. repository-knowledge-required instances, and EM breakdowns by target length and target type (Appendix D.4).
5. Added a repository-size analysis for Code2LoRA-Static and Code2LoRA-Evo (Appendix D.5).
6. Added memorization analyses at the level of answers, assertion templates, and repository similarity (Appendix D.6).
7. Clarified what "zero inference-time token overhead" does and does not claim, and added per-query latency/FLOPs, adapter-generation latency, and storage analyses (Appendix G.8).
8. Narrowed the central claim to the evaluated setting (Conclusion, Limitations), and added Limitations paragraphs on baseline coverage and on the bounds of the memorization analysis.
9. Corrected several numbers and descriptions from the submitted version (see "Other changes and corrections" at the end).

## **Reviewer v1i3**

### **Proposed:** The context (RAG) baseline is broken: it falls below the no-context pretrained model on every track. Provide a properly formatted, FIM/repo-aware in-context baseline that at least improves over pretrained.

**Addressed.** We traced the failure to a decoding/format artifact. When retrieved code precedes the test prefix, Qwen2.5-Coder can switch onto its fill-in-the-middle path and emit its own control sentinels (`<|fim_suffix|>`, `<|file_sep|>`, `<|repo_name|>`) instead of continuing the assertion. Holding the retriever, index, k=3, and context budget fixed, both context baselines now keep the test prefix un-truncated and ban these sentinels at decode time (Appendix D.1). On top of this we consider two layouts for the retrieved code: plain prepending, and the backbone's native repository-completion layout (`<|repo_name|>` / `<|file_sep|>`-delimited files). We tune each baseline in its own favor and report the stronger layout per method. The native layout is stronger for RAG (47.6 / 48.0 vs. 44.6 / 46.1 plain on the static track, CR / IR); plain prepending is stronger for DRC (49.1 / 50.0 vs. 48.2 / 48.6 native). On the static track retrieval uses 512-token windows; on the evolution track, where the index is rebuilt per commit, chunks are aligned to AST boundaries.

EM of the context baselines in the submitted version → the revision:

- Static (CR / IR): RAG 39.7 / 42.1 → **47.6 / 48.0**; DRC 48.2 / 49.5 → **49.1 / 50.0**. Pretrained is 45.7 / 46.8.
- Evolution (CR / IR): RAG 23.6 / 23.0 → **36.8 / 37.4**; DRC 31.1 / 31.6 → **36.5 / 36.9**. Pretrained is 31.5 / 29.3.
- OOD: RAG 32.6 → **55.6**; DRC 45.5 → **56.7**. Pretrained is 44.6.
- Static FFT+RAG (CR / IR): 53.9 / 56.8 → **54.1 / 56.8**. Code2LoRA-Static's CR margin over it, the strongest baseline, goes from +9.9 to **+9.7** pp.

Every calibrated context baseline now improves over the pretrained model, by 1.2–3.4 pp on the static track. Against the calibrated baselines, the strongest context baseline still trails Code2LoRA-Static by 14.7 / 16.2 pp on the static track and Code2LoRA-Evo by 23.5 / 27.1 pp on the evolution track. The main tables (static, evolution, OOD) now report the calibrated numbers, the static and evolution captions point to the calibration appendix, and the Experimental Setup describes the calibration.

### **Proposed:** Benchmark validity is unclear because the task is very local and the targets are very short.

**Addressed in part.** Targets are short (median ≈3 tokens), which is inherent to assertion right-hand-side completion. The revision adds a locally-solvable vs. repository-knowledge-required split (Appendix D.4, see the next response). It shows that most instances are not solvable from the local prefix alone, and that Code2LoRA's advantage is concentrated on the instances that are not. The existing composition table (Appendix B, "Composition by Assertion Family and Target Type") shows that target-type fractions differ by at most ≈2 pp across train, CR test, and IR test.

The revision also adds an EM breakdown by target length (Appendix D.4, five bins from under 3 to 20+ characters, with the calibrated RAG and DRC). Every method degrades as targets get longer, but Code2LoRA-Static's gains are not confined to the shortest targets: its margin over the strongest other method is largest on 6–19-character targets (+14.4 / +15.9 pp on CR, +13.7 / +11.7 pp on IR). It leads every bin except the longest IR bin, where FFT is level (27.4 vs. 27.2); on CR targets of 20+ characters its margin narrows to +4.0 pp. The context baselines stay within ≈4 pp of the no-context backbone in every bin. A second table in Appendix D.4 breaks EM down by target type (the eight types of Appendix B). Code2LoRA-Static leads on variables (77.3 / 80.9 vs. at most 58.4 / 60.3 for any other method), collections, and complex expressions on both splits. Where another method leads, the margin is at most 4.6 pp (DRC on CR numeric literals, 74.9 vs. 70.3). On numeric literals, which the backbone largely solves from the prefix, the fine-tuned baselines lose 20–30 pp while Code2LoRA-Static stays within 1.1 pp of the backbone.

### **Proposed:** The headline results are oversold relative to their statistical support.

**Addressed; claims narrowed.** Appendix D.3 reports, for Code2LoRA-Static against each baseline, the paired per-instance ΔEM with a 95% bootstrap CI (5,000 resamples), a repository-clustered bootstrap CI that resamples whole repositories, and a McNemar test with continuity correction. The table covers every main-table baseline except Per-Repo LoRA, and every comparison is significant. The smallest gap is vs. FFT+RAG, the strongest baseline: +9.7 pp on CR, CI [+8.6, +10.7], clustered CI [+7.6, +11.7], and +9.4 pp on IR, CI [+8.2, +10.7], clustered [+7.9, +10.9]. Against DRC the gap is +14.7 pp on CR, CI [+13.6, +15.9], clustered [+12.2, +17.4], and +16.2 pp on IR, CI [+14.9, +17.5], clustered [+14.6, +18.0]. McNemar gives p < 10^−47 for every comparison. Per-Repo LoRA is excluded from these tests: it is marked in the tables as an in-repo upper bound that does not apply to cross-repo evaluation.

A second table in Appendix D.3 applies the same three tests to Code2LoRA-Evo on the evolution track and the OOD holdout, against sLoRA (the strongest non-Code2LoRA baseline there) and against Code2LoRA-Static:

- Evolution CR (n = 44,732): vs. sLoRA +5.2 pp, CI [+4.9, +5.6], clustered [+3.6, +6.9]; vs. Code2LoRA-Static +4.6 pp, CI [+4.3, +5.0], clustered [+3.3, +6.3].
- Evolution IR (n = 42,061): vs. sLoRA +3.2 pp, CI [+2.8, +3.5], clustered [+2.3, +4.0]; vs. Code2LoRA-Static +3.9 pp, CI [+3.6, +4.3], clustered [+3.2, +4.7].
- OOD (n = 14,813): vs. sLoRA +1.8 pp, CI [+1.3, +2.4], clustered [+0.8, +3.0]; vs. Code2LoRA-Static +1.9 pp, CI [+1.4, +2.4], clustered [+1.2, +2.9].

McNemar gives p < 10^−10 for every comparison in that table. The OOD margin is narrower than on the evolution track, but its repository-clustered interval stays above zero. We also note that OOD targets are shorter than in-distribution ones (median 7 vs. 12–13 characters), which inflates EM uniformly on that split (Section 6.3, Appendix F, Limitations).

On claims: the Conclusion no longer states that "repository knowledge is best injected parametrically." It now says that, within one task, one language, and one frozen backbone, parametric adaptation outperforms the evaluated retrieve-and-prepend and dependency-resolved baselines. The Limitations section states the same scope.

### **Proposed:** What fraction of RepoPeftBench is solvable from the local prefix alone; how does the gap look on instances that require repository knowledge; specify the exact "relaxed" EM rule.

**Addressed.** Defining "locally solvable" as "the no-context pretrained model solves it," 45.7% of CR-test and 46.8% of IR-test instances are locally solvable (Appendix D.4).

- **Repository-knowledge-required subset (CR / IR):** Code2LoRA-Static 38.1 / 41.5, FFT 33.7 / 40.4, sLoRA 32.1 / 36.5, calibrated RAG 10.1 / 9.7, calibrated DRC 9.6 / 9.5.
- **Locally-solvable subset:** Code2LoRA-Static 94.3 / 94.3, RAG 92.2 / 91.5, DRC 96.0 / 96.1, FFT 72.5 / 73.5, sLoRA 65.6 / 66.2.

Code2LoRA therefore recovers repository-knowledge instances without losing local competence, while the context baselines stay near-perfect on the locally-solvable subset but recover only ≈10% of the rest.

Appendix D.2 states the EM rule verbatim:

1. Strip Qwen FIM sentinels and drop trailing comments.
2. Keep the leading segment of the generation: the first line, up to the first comma or first token.
3. Apply identical normalization to both strings: strip surrounding/trailing whitespace and `{ : , }`, collapse internal whitespace.
4. Require exact equality. There is no fuzzy or semantic matching.

We also added a strict-EM comparison (exact string equality, no truncation). Under strict EM, Code2LoRA-Static is unchanged (63.8 / 66.2), while FFT falls from 51.4 to 14.8 and sLoRA from 47.4 to 7.5 on CR. The ranking is unchanged, so no conclusion depends on the relaxation.

## **Reviewer yeRc**

### **Proposed:** The "zero inference cost" claim is overstated: it shifts computation (repo embedding, hypernetwork inference, per-commit updates) rather than eliminating it. Report end-to-end latency.

**Addressed.** The abstract, introduction, and method section use the phrase "zero inference-time token overhead," which was also the wording in the submitted abstract. We added a paragraph (Appendix G.8, "What 'zero inference-time token overhead' does and does not claim") stating that the claim concerns additional context tokens at query time, not end-to-end computation, and that adapter generation is real work paid once per repository state.

**Per-query cost** (new compute-budget table; H100, greedy decoding, ≈2,048-token prefix):

- The merged adapter is latency-identical to the bare backbone (197.1 vs. 198.3 ms at 64 output tokens).
- RAG and DRC queries are ≈3.6K and ≈4.1K input tokens, costing +24% / +48% latency at 8 output tokens and +4% / +9% at 64.
- Approximate forward-pass FLOPs put RAG and DRC at ≈1.7–2.3× the per-query compute of Code2LoRA.

**Adapter-generation cost**, measured with the released CLI on three repositories of 188–1,073 commits:

- A full cold build takes 34–257 s on one H100.
- An incremental per-commit update takes 21–23 s on two of the repositories and 247 s on the third (`python-saml`). An invocation with no new commit takes the same time, so the cost is fixed per-invocation overhead (checkout and parsing), not diff size.
- Generating the adapter from the encoding is a single forward pass of under 10 ms.
- The step is CPU- and parse-bound and also runs without a GPU: on 8 CPU threads, 344–1,079 s cold and 30–297 s incremental.

The efficiency table now lists encoding time and adapter-generation time separately.

For Code2LoRA-Evo, the per-commit update is offline work performed at commit time, not per query. It is still a recurring cost under frequent commits, which the revised efficiency table reports explicitly.

### **Proposed:** Limited or potentially biased comparison with baselines: shallow retrieval (k=3), no long-context or hybrid baselines, and per-repo LoRA as an upper bound only in IR advantages the method.

**Addressed in part.**

- **Context baselines.** We recalibrated both context baselines (see Reviewer v1i3, first response). The comparison set otherwise matches the submitted version. It already included DRC and a trained+retrieval combination (FFT+RAG, now 54.1 / 56.8 under the calibrated configuration vs. FFT 51.4 / 55.9), which remains the strongest non-Code2LoRA baseline on CR on the static track (Code2LoRA-Static +9.7 pp). We did not add new hybrid systems.
- **Retrieval depth.** We reran the k and chunk-size sweep (Appendix C.1) under the calibrated configuration. The main tables keep k=3 with 512-token chunks, which caps retrieved context at 1,536 tokens, about the same as the context DRC adds (median 517, mean 1,900 tokens). Larger budgets help only slightly: k=10 (up to 5,120 tokens) adds 0.6 / 0.9 pp EM on CR / IR, and EM varies by at most 1.3 pp across the five settings. The best setting (48.2 / 48.9) is still below DRC (49.1 / 50.0) and Code2LoRA-Static (63.8 / 66.2). Retrieval also helps the trained baselines: FFT gains 2.7 / 0.9 pp and sLoRA 4.1 / 2.7 pp.
- **Long-context LLMs.** We hold the backbone fixed across all methods to isolate the injection mechanism, so we do not compare against long-context LLMs. A new Limitations paragraph ("Coverage of the baseline space") states this. It also states that retrieval quality is sensitive to how context is presented to the backbone (Appendix D.1; on the evolution track calibration alone moved RAG from 23.6 to 36.8 CR EM), so a stronger retriever, reranker, or agentic search loop could narrow the gap further than the configurations we tested.
- **Per-repo LoRA.** Per-repo LoRA requires per-repository training data, which exists only for IR repositories. The tables mark it as an in-repo upper bound that does not apply to the cross-repo setting, and it is excluded from the significance tests. On IR, Code2LoRA-Static reaches 66.2 vs. 64.0 for Per-Repo LoRA, without per-repository training.

### **Proposed:** Concerns about scalability: a single fixed-size pooled embedding may not summarize million-token repositories. Validate across repository sizes; consider richer (hierarchical/graph) encoders.

**Addressed within the tested range.** Appendix D.5 bins test instances by total non-test source size (<25K to >300K tokens) for the static-track methods (with the calibrated DRC) and, on the evolution track, for Code2LoRA-Evo.

- Repository sizes span median 165K, mean 285K, p95 ≈1.03M, p99 ≈1.87M, and max ≈3.0M tokens.
- Code2LoRA-Static leads every bin on both splits.
- Its EM dips in the largest IR bin, as do all other methods.
- Per-repository EM vs. log10(size) is flat to slightly positive: Code2LoRA-Static +0.24 CR / +0.08 IR; Code2LoRA-Evo +0.105 CR / −0.046 IR.

We do not claim the pooled representation scales indefinitely, and we did not evaluate hierarchical or graph-structured encoders; the appendix names them as future work for repositories larger than those tested.

### **Proposed:** Potential memorization-driven overfitting in the ~700M hypernetwork. Provide stronger OOD / leakage analyses.

**Addressed in part.** First, a correction: the static-track hypernetwork has ≈340M parameters, not the ≈720M our method section stated (see "Hypernetwork width typo corrected" below). The evaluation design spans three levels of training exposure:

- **IR:** repository seen in training, scored completions held out.
- **CR:** 52 repositories absent from training.
- **OOD:** repositories created after the training cutoff.

Appendix D.6 adds an answer-leakage analysis. We collect the 20,861 unique normalized training targets: 50.5% of CR-test answers never appear among them. On these never-seen answers, Code2LoRA-Static scores 50.5% EM vs. FFT 42.2 and pretrained 32.8. Among correct predictions, 60.0% of Code2LoRA-Static's answers were seen in training, below the never-trained pretrained control (63.7%).

Appendix D.6 also adds two probes beyond verbatim answers:

- **Template memorization.** We abstract each assertion statement into a template (identifiers, numbers, and strings replaced by placeholders) and count its occurrences among the 44,149 training statements. On CR test, Code2LoRA-Static leads every frequency bin, including the 20.3% of instances whose template never occurs in training (39.6 vs. 31.7 for FFT and 26.7 for pretrained). Its margin is largest on templates seen 100+ times (+13.9 pp) and smaller on rarer ones (+3.2 to +7.9 pp), so template familiarity accounts for part of the advantage. On IR, the 5.5% of instances with unseen templates show Code2LoRA-Static level with FFT (38.5 vs. 38.1).
- **Domain shift by repository similarity.** We bin test repositories into terciles by embedding similarity to their nearest training repository. On CR test, Code2LoRA-Static's margin over the strongest other method does not shrink on the least similar third (+9.5 pp, vs. +8.3 / +10.7), and its per-repository gain over FFT+RAG is uncorrelated with similarity (Pearson +0.04). On OOD, which spans a wider similarity range, Code2LoRA-Evo's gain over sLoRA is largest on the least similar third (+2.6 pp, vs. +1.8 / +0.8; Pearson −0.02).

The Limitations paragraph ("Bound of the memorization analysis") now summarizes these results and states that we did not run adversarial evaluations with perturbed inputs, so reliance on transferable templates or idiom statistics is bounded but not excluded.

### **Proposed:** Potential benchmark bias toward the proposed method: full-repo access with assertion completion favors parametric methods over retrieval.

**Addressed in part.** RepoPeftBench releases each repository whole, so retrieval baselines index the same non-test code that Code2LoRA encodes. The locally-solvable / repository-knowledge-required split (Appendix D.4) shows that on instances requiring repository knowledge, calibrated retrieval recovers ≈10% while parametric adaptation recovers ≈38–42%. The task follows the code-execution task of LiveCodeBench (Jain et al., 2024). We state the scope (one task, one language, one backbone) in the Limitations and Conclusion. We do not claim the conclusion transfers to other tasks.

### **Proposed:** Limited evaluation of real-world applicability: integration, adapter-generation latency, and storage overhead for many repositories.

**Addressed in part.** Adapter-generation latency and per-query cost are quantified in Appendix G.8 (see the first response to this reviewer).

On storage, the generated adapter is the same size as a per-repo LoRA (18.5M parameters, ≈37 MB in bf16). However, Code2LoRA does not need to store it. Any adapter is regenerated in one forward pass from the shared hypernetwork (≈679 MB in bf16 for Code2LoRA-Static and ≈1.4 GB for Code2LoRA-Evo, independent of repository count) plus an ≈8 KB per-repository state. Per-repo LoRA instead needs ≈37 MB per repository and cannot produce adapters for unseen repositories.

We did not evaluate integration into developer workflows or run user-facing studies.

### **Response to the post-discussion summary**

We thank the reviewer for the detailed post-discussion summary. We address each point by stating what the revision does and does not establish:

- **Narrow setting, broad conclusion:** the conclusion is now explicitly restricted to one task, one language, one backbone, and the evaluated baselines (Conclusion, Limitations: "Scope of evaluation").
- **Sensitivity of RAG to implementation choices:** we agree, and the Limitations now say so ("Coverage of the baseline space"), including that stronger retrieval systems could narrow the gap.
- **Repository-size ablation vs. fine-grained structure in large industrial repositories:** the analysis covers repositories up to ≈3.0M tokens. It shows no degradation in that range but does not establish that fine-grained structure is preserved at larger scales (Appendix D.5).
- **Template-level memorization and stronger OOD evaluation:** the revision adds a template-frequency probe and a repository-similarity analysis (Appendix D.6). The advantage persists on unseen templates and on the least similar repositories, though part of the static margin concentrates on frequent templates. Adversarial evaluation is not included (Limitations: "Bound of the memorization analysis").
- **Practical utility beyond offline metrics:** the revision adds cost and latency measurements but no developer-facing or execution-based evaluation. This remains a limitation of the current work.

## **Other changes and corrections**

- **Efficiency table corrected.** The submitted table listed 65 MB of shared storage for Code2LoRA-Evo, 32 MB per LoRA adapter, and "<10 ms/repo" adaptation time. The revised table lists ≈1.4 GB shared storage for Code2LoRA-Evo (Code2LoRA-Static's 679 MB is unchanged), 37 MB per LoRA adapter, ≈8 KB per-repository state, and adaptation time split into encoding (Code2LoRA-Evo: 34–257 s cold build, 21–247 s per update) and adapter generation (<10 ms).
- **DRC-coverage analysis recomputed** (Appendix G.7) and extended to IR test. With corrected numbers, DRC adds +4.7 / +5.1 pp (CR / IR) over pretrained where imports resolve and is indistinguishable from pretrained where they do not (+0.2 / −0.4 pp). Code2LoRA-Static leads on both partitions (CR 65.7 / 59.3). This replaces the submitted statements that DRC was destructive on the unresolvable subset and that Code2LoRA was flat across partitions.
- **Evolution-track narrative updated.** Section 6.2 previously stated that both context methods collapse. With calibrated baselines, it now states that context injection improves over pretrained by 5–8 pp but remains 23–27 pp below Code2LoRA-Evo.
- **Hypernetwork width typo corrected.** The submitted method section stated a trunk width of 1,024 for Code2LoRA-Static. This was a typo: the static-track model uses 512, as Appendix E and the architecture figure state. The parameter counts derived from it are corrected as well:
  - Code2LoRA-Static (static track): ≈340M parameters (submitted: ≈720M).
  - Code2LoRA-Evo: a head of the same design with a wider trunk (1,024), plus ≈34M for the GRU and initial-state projector, ≈713M in total (submitted: ≈25M and ≈745M).
  - The Code2LoRA-Static reference on the evolution track uses the same 1,024-wide head as Code2LoRA-Evo, so the two differ only by the recurrence; Appendix E and the Discussion now say so.

  All reported results come from these configurations and are unchanged.
- **RAG sweep rerun** (Appendix C.1) under the calibrated configuration. This reverses its submitted conclusions. Pretrained RAG no longer degrades with k (k=10 is 0.6 / 0.9 pp above k=3 on CR / IR), 256-token chunks are no longer uniformly worse, and retrieval now helps sLoRA (+4.1 / +2.7 pp) as well as FFT. We therefore no longer call k=3 the best configuration. The main tables keep it as the setting whose retrieval budget is matched to DRC's context, and the larger budgets are reported in the sweep table.
- **DRC terminology:** DRC is no longer described as an "oracle" or an upper bound on what import analysis can recover.
- **Training-time DRC ablation removed** from the appendix.
- **Licensing wording** in the Limitations changed from "MIT-licensed" to "permissively licensed," because the OOD holdout may include Apache-2.0 repositories.
- **Discussion Q1** now grounds the parameters-vs-context argument in the locally-solvable / repository-knowledge-required split.
- **Bursty-commit figure caption** now states that the figure shows five randomly selected repositories.
- **Architecture figures** were redrawn.

We thank the reviewers again for feedback that improved the empirical support and the scoping of our claims.
